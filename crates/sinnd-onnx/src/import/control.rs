//! Control flow (interop §3.2 backwards): `If` becomes `cond` (a nested `If` that is all of an
//! `else` branch becomes `else cond`), `Scan` becomes `scan`, `Loop` becomes `while`. Values a
//! subgraph reads from the graphs around it are extra inputs of the node, so liveness and
//! rebinding see them. A `Loop` condition is the expression of the body's condition output over
//! the carried values (spec §12.7); the condition given to the `Loop` must be the same expression
//! over the initial values.

use super::build::Scope;
use super::emit::{DefinitionCx, EmitState};
use super::fold::Item;
use super::ir::{Body, Kind, Node, Origin, ValueIx};
use super::names::base_name;
use super::{Importer, Lower};
use crate::onnx::{AttributeProto, GraphProto, NodeProto};
use sinnd::ast::*;
use sinnd::diag::Code;
use sinnd::statics::{Int, ShapeValue};
use std::collections::{BTreeMap, BTreeSet};

fn graph_attribute<'p>(proto: &'p NodeProto, name: &str) -> Option<&'p GraphProto> {
	proto.attribute.iter().find(|a| a.name == name).and_then(|a| a.g.as_deref())
}

fn ints_attribute(proto: &NodeProto, name: &str) -> Option<Vec<i64>> {
	proto.attribute.iter().find(|a| a.name == name).map(|a: &AttributeProto| a.ints.clone())
}

fn int_attribute(proto: &NodeProto, name: &str) -> Option<i64> {
	proto.attribute.iter().find(|a| a.name == name).map(|a| a.i)
}

/// `[..., dims]` merged dim by dim (spec §12.3): equal dims stay, others become `_`.
fn merge_shapes(a: &ShapeValue, b: &ShapeValue) -> ShapeValue {
	match (a.dims(), b.dims()) {
		(Some(x), Some(y)) if x.len() == y.len() => ShapeValue::Ranked(
			x.iter().zip(y).map(|(p, q)| if p == q { p.clone() } else { Int::Unknown }).collect(),
		),
		_ => ShapeValue::unknown(),
	}
}

fn without_axis(shape: &ShapeValue, axis: i64) -> ShapeValue {
	let Some(dims) = shape.dims() else { return ShapeValue::unknown() };
	let Some(axis) = super::fold::normalize_axis(axis, dims.len()) else {
		return ShapeValue::unknown();
	};
	let mut dims = dims.to_vec();
	dims.remove(axis);
	ShapeValue::Ranked(dims)
}

fn with_axis(shape: &ShapeValue, axis: i64, dim: Int) -> ShapeValue {
	let Some(dims) = shape.dims() else { return ShapeValue::unknown() };
	let Some(axis) = super::fold::normalize_axis(axis, dims.len() + 1) else {
		return ShapeValue::unknown();
	};
	let mut dims = dims.to_vec();
	dims.insert(axis, dim);
	ShapeValue::Ranked(dims)
}

impl Importer<'_> {
	fn value_shape(body: &Body, value: Option<ValueIx>) -> ShapeValue {
		value.and_then(|v| body.value(v)).map_or_else(ShapeValue::unknown, |d| d.shape.clone())
	}

	/// Builds a subgraph and adds the values it reads from outside as inputs of the node.
	fn subgraph(
		&mut self,
		body: &mut Body,
		node_index: usize,
		graph: &GraphProto,
		scope: &Scope<'_>,
		shapes: &[ShapeValue],
	) -> Lower<Body> {
		let mut outer = scope.outer.clone();
		let sub = {
			let current: &Body = body;
			outer.push(current);
			self.build_graph(graph, &Scope { outer }, false, shapes)?
		};
		// only values the body reads as tensors are inputs; static ones are folded
		let live = super::build::live_nodes(&sub);
		let consumers = sub.consumers();
		let captured: Vec<String> = sub
			.values
			.iter()
			.enumerate()
			.filter(|(index, data)| {
				data.origin == Origin::Outer
					&& (sub.outputs.contains(index)
						|| consumers.get(*index).is_some_and(|readers| {
							readers.iter().any(|&(reader, position)| {
								live.get(reader).copied().unwrap_or(false)
									&& sub.nodes.get(reader).is_some_and(|n| {
										super::build::value_use(&sub, n, position)
											!= super::build::InputUse::Static
									})
							})
						}))
			})
			.map(|(_, data)| data.onnx.clone())
			.collect();
		let params: Vec<String> =
			sub.outer_params.iter().filter_map(|&v| sub.value(v)).map(|d| d.onnx.clone()).collect();
		for name in captured {
			let value = match body.find(&name) {
				Some(value) => value,
				None => self.capture(body, &name, scope)?,
			};
			if let Some(node) = body.nodes.get_mut(node_index) {
				let position = match node.inputs.iter().position(|input| *input == Some(value)) {
					Some(position) if position >= node.onnx_inputs => position,
					Some(_) if !params.contains(&name) => continue,
					_ => {
						node.inputs.push(Some(value));
						node.inputs.len() - 1
					}
				};
				// an op in the body owns it as `param` (spec §12.4: one shared body)
				if params.contains(&name) && !node.param_inputs.contains(&position) {
					node.param_inputs.push(position);
				}
			}
		}
		Ok(sub)
	}

	fn capture(&mut self, body: &mut Body, name: &str, scope: &Scope<'_>) -> Lower<ValueIx> {
		let Some(outer) =
			scope.outer.iter().rev().find_map(|b| b.find(name).and_then(|i| b.value(i)))
		else {
			return Err(self.error(Code::InvalidOnnx, format!("the value `{name}` is not defined")));
		};
		let mut data = outer.clone();
		data.origin = Origin::Outer;
		body.values.push(data);
		Ok(body.values.len() - 1)
	}

	/// `If`, `Scan` and `Loop`.
	pub fn control(
		&mut self,
		body: &mut Body,
		node_index: usize,
		proto: &NodeProto,
		scope: &Scope<'_>,
	) -> Lower<Kind> {
		let unsupported = |importer: &mut Self, why: &str| {
			importer.error(
				Code::ImportUnsupported,
				format!("node `{}` ({}) cannot be imported: {why}", proto.name, proto.op_type),
			)
		};
		let inputs: Vec<Option<ValueIx>> =
			body.nodes.get(node_index).map(|n| n.inputs.clone()).unwrap_or_default();
		match proto.op_type.as_str() {
			"If" => {
				let (Some(then_graph), Some(else_graph)) =
					(graph_attribute(proto, "then_branch"), graph_attribute(proto, "else_branch"))
				else {
					return Err(unsupported(self, "a branch is missing"));
				};
				let then_body = self.subgraph(body, node_index, then_graph, scope, &[])?;
				let else_body = self.subgraph(body, node_index, else_graph, scope, &[])?;
				let shapes: Vec<ShapeValue> = then_body
					.outputs
					.iter()
					.zip(&else_body.outputs)
					.map(|(&a, &b)| {
						merge_shapes(
							&Self::value_shape(&then_body, Some(a)),
							&Self::value_shape(&else_body, Some(b)),
						)
					})
					.collect();
				if then_body.outputs.len() != proto.output.len()
					|| else_body.outputs.len() != proto.output.len()
				{
					return Err(unsupported(self, "the branches give other numbers of values"));
				}
				self.set_shapes(body, node_index, &shapes);
				Ok(Kind::Cond { branches: vec![then_body, else_body] })
			}
			"Scan" => {
				let Some(graph) = graph_attribute(proto, "body") else {
					return Err(unsupported(self, "the body is missing"));
				};
				let scans = int_attribute(proto, "num_scan_inputs").unwrap_or(0).max(0) as usize;
				let carried = inputs
					.len()
					.checked_sub(scans)
					.ok_or_else(|| unsupported(self, "too few inputs"))?;
				let uniform = |values: Option<Vec<i64>>, count: usize| -> Option<i64> {
					let values = values.unwrap_or_else(|| vec![0; count]);
					match values.split_first() {
						None => Some(0),
						Some((first, rest)) => rest.iter().all(|v| v == first).then_some(*first),
					}
				};
				let outputs = proto.output.len().saturating_sub(carried);
				let in_axis = uniform(ints_attribute(proto, "scan_input_axes"), scans);
				let out_axis = uniform(ints_attribute(proto, "scan_output_axes"), outputs);
				let in_dir = uniform(ints_attribute(proto, "scan_input_directions"), scans);
				let out_dir = uniform(ints_attribute(proto, "scan_output_directions"), outputs);
				let (Some(axis), Some(out_axis), Some(direction), Some(out_direction)) =
					(in_axis, out_axis, in_dir, out_dir)
				else {
					return Err(unsupported(
						self,
						"SiNND scans every sequence along one axis in one direction",
					));
				};
				if (outputs > 0 && out_axis != axis)
					|| (outputs > 0 && scans > 0 && direction != out_direction)
				{
					return Err(unsupported(
						self,
						"the stacked values use another axis or direction than the sequences",
					));
				}
				if scans == 0 {
					return Err(unsupported(self, "a scan needs a sequence"));
				}
				let mut shapes: Vec<ShapeValue> =
					inputs.iter().take(carried).map(|v| Self::value_shape(body, *v)).collect();
				let sequences: Vec<ShapeValue> =
					inputs.iter().skip(carried).map(|v| Self::value_shape(body, *v)).collect();
				shapes.extend(sequences.iter().map(|shape| without_axis(shape, axis)));
				let sub = self.subgraph(body, node_index, graph, scope, &shapes)?;
				let length = sequences
					.first()
					.and_then(|shape| shape.dims())
					.and_then(|dims| {
						super::fold::normalize_axis(axis, dims.len()).and_then(|a| dims.get(a))
					})
					.cloned()
					.unwrap_or(Int::Unknown);
				let mut results: Vec<ShapeValue> = shapes.iter().take(carried).cloned().collect();
				for &output in sub.outputs.iter().skip(carried) {
					results.push(with_axis(
						&Self::value_shape(&sub, Some(output)),
						axis,
						length.clone(),
					));
				}
				self.set_shapes(body, node_index, &results);
				Ok(Kind::Scan { body: Box::new(sub), carried, axis, reverse: direction == 1 })
			}
			"Loop" => {
				let Some(graph) = graph_attribute(proto, "body") else {
					return Err(unsupported(self, "the body is missing"));
				};
				let carried = inputs.len().saturating_sub(2);
				let max = match inputs.first().copied().flatten() {
					None => None,
					Some(value) => {
						let folded = body
							.value(value)
							.and_then(|d| d.folded.as_ref())
							.and_then(|f| f.single().cloned());
						match folded {
							Some(Item::Int(int)) if !int.is_unknown() => {
								Some(sinnd::statics::Value::Int(int))
							}
							_ => {
								return Err(unsupported(
									self,
									"the trip count must be known at import time (`max`)",
								));
							}
						}
					}
				};
				let mut shapes =
					vec![ShapeValue::Ranked(Vec::new()), ShapeValue::Ranked(Vec::new())];
				shapes.extend(inputs.iter().skip(2).map(|v| Self::value_shape(body, *v)));
				let sub = self.subgraph(body, node_index, graph, scope, &shapes)?;
				let mut results: Vec<ShapeValue> = shapes.iter().skip(2).cloned().collect();
				for &output in sub.outputs.iter().skip(1 + carried) {
					results.push(with_axis(
						&Self::value_shape(&sub, Some(output)),
						0,
						Int::Unknown,
					));
				}
				self.set_shapes(body, node_index, &results);
				Ok(Kind::While { body: Box::new(sub), max, carried, axis: 0 })
			}
			_ => Err(unsupported(self, "unknown control flow")),
		}
	}

	fn set_shapes(&self, body: &mut Body, node_index: usize, shapes: &[ShapeValue]) {
		let outputs = body.nodes.get(node_index).map(|n| n.outputs.clone()).unwrap_or_default();
		for (output, shape) in outputs.into_iter().zip(shapes) {
			if let Some(data) = output.and_then(|v| body.values.get_mut(v)) {
				data.shape = shape.clone();
			}
		}
	}

	/// The expressions of the values of a body by ONNX name, for the subgraphs it contains.
	fn outer_map(body: &Body, state: &EmitState) -> BTreeMap<String, Expr> {
		state
			.names
			.exprs
			.iter()
			.filter_map(|(value, expr)| body.value(*value).map(|d| (d.onnx.clone(), expr.clone())))
			.collect()
	}

	/// The statements of a control-flow node; binds its results.
	pub fn control_stmts(
		&mut self,
		body: &Body,
		node: &Node,
		state: &mut EmitState,
		cx: &mut DefinitionCx,
	) -> Lower<Vec<Stmt>> {
		match &node.kind {
			Kind::Cond { branches } => self.cond_stmts(body, node, branches, state, cx),
			Kind::Scan { body: sub, carried, axis, reverse } => self.loop_stmts(
				body,
				node,
				sub,
				*carried,
				LoopShape::Scan { axis: *axis, reverse: *reverse },
				state,
				cx,
			),
			Kind::While { body: sub, max, carried, axis } => self.loop_stmts(
				body,
				node,
				sub,
				*carried,
				LoopShape::While { max: max.clone(), axis: *axis },
				state,
				cx,
			),
			_ => Ok(Vec::new()),
		}
	}

	fn cond_stmts(
		&mut self,
		body: &Body,
		node: &Node,
		branches: &[Body],
		state: &mut EmitState,
		cx: &mut DefinitionCx,
	) -> Lower<Vec<Stmt>> {
		let condition = node
			.inputs
			.first()
			.copied()
			.flatten()
			.and_then(|v| state.names.exprs.get(&v).cloned())
			.ok_or_else(|| {
				self.error(
					Code::ImportUnsupported,
					format!("node `{}` has no condition", node.name),
				)
			})?;
		let outer = Self::outer_map(body, state);
		// the results: used outputs get names, the others are not bound in the branches
		let mut targets = Vec::with_capacity(node.outputs.len());
		for (position, output) in node.outputs.iter().enumerate() {
			targets.push(match output {
				Some(output) => self.target(body, *output, position, state, cx, *output),
				None => "_".to_owned(),
			});
		}
		let conditional = self.conditional(condition, branches, &targets, &outer, cx)?;
		Ok(vec![self.ast().stmt(StmtKind::Cond(conditional))])
	}

	/// One `cond` with its lanes; `targets` name the results (`_`: not needed).
	fn conditional(
		&mut self,
		condition: Expr,
		branches: &[Body],
		targets: &[String],
		outer: &BTreeMap<String, Expr>,
		cx: &mut DefinitionCx,
	) -> Lower<Conditional> {
		let ast = self.ast();
		let [then_body, else_body] = branches else {
			return Err(self.error(Code::ImportUnsupported, "an `If` needs two branches"));
		};
		let then_block = self.branch(then_body, targets, outer, cx)?;
		// an `else` branch that is one `If` giving the results is `else cond`
		let live = super::build::live_nodes(else_body);
		let live_nodes: Vec<&Node> =
			else_body.nodes.iter().zip(&live).filter(|(_, l)| **l).map(|(n, _)| n).collect();
		let chained = match live_nodes.as_slice() {
			[inner] => match &inner.kind {
				Kind::Cond { branches }
					if inner.outputs.iter().copied().collect::<Option<Vec<_>>>()
						== Some(else_body.outputs.clone()) =>
				{
					let condition = inner
						.inputs
						.first()
						.copied()
						.flatten()
						.and_then(|v| else_body.value(v))
						.filter(|d| d.origin == Origin::Outer)
						.and_then(|d| outer.get(&d.onnx).cloned());
					condition.map(|c| (c, branches))
				}
				_ => None,
			},
			_ => None,
		};
		let else_branch =
			match chained {
				Some((inner_condition, inner_branches)) => Else::Chain(Box::new(
					self.conditional(inner_condition, inner_branches, targets, outer, cx)?,
				)),
				None => Else::Block(self.branch(else_body, targets, outer, cx)?),
			};
		let _ = &ast;
		Ok(Conditional { condition, then_body: then_block, else_branch: Some(else_branch) })
	}

	/// The block of one branch: its statements, then bindings of the results not bound by name.
	fn branch(
		&mut self,
		branch: &Body,
		targets: &[String],
		outer: &BTreeMap<String, Expr>,
		cx: &mut DefinitionCx,
	) -> Lower<Block> {
		let ast = self.ast();
		let mut kept = branch.clone();
		let mut names = Vec::new();
		kept.outputs.clear();
		for (value, target) in branch.outputs.iter().zip(targets) {
			if target != "_" {
				kept.outputs.push(*value);
				names.push(target.clone());
			}
		}
		let saved = std::mem::replace(&mut cx.own, names.iter().cloned().collect());
		let result = self.emit_body(&kept, cx, outer, &[], &names);
		cx.own = saved;
		let (mut stmts, emitted) = result?;
		self.output_fixups(&kept, &emitted, &names, &mut stmts)?;
		Ok(ast.block(stmts))
	}

	#[allow(clippy::too_many_arguments)]
	fn loop_stmts(
		&mut self,
		body: &Body,
		node: &Node,
		sub: &Body,
		carried: usize,
		shape: LoopShape,
		state: &mut EmitState,
		cx: &mut DefinitionCx,
	) -> Lower<Vec<Stmt>> {
		let ast = self.ast();
		let is_while = matches!(shape, LoopShape::While { .. });
		let first_carried_input = if is_while { 2 } else { 0 };
		let first_carried_output = usize::from(is_while);
		let unsupported = |importer: &mut Self, why: &str| {
			importer.error(
				Code::ImportUnsupported,
				format!("node `{}` ({}) cannot be imported: {why}", node.name, node.op_type),
			)
		};
		let mut stmts = Vec::new();
		// carried values: a name bound before the loop and rebound in the body (spec §12.4)
		let mut carried_names = Vec::with_capacity(carried);
		for k in 0..carried {
			let Some(initial) = node.inputs.get(first_carried_input + k).copied().flatten() else {
				return Err(unsupported(self, "a carried value has no initial value"));
			};
			let expr = state.names.exprs.get(&initial).cloned();
			let reusable = match &expr {
				Some(Expr { kind: ExprKind::Name(name), .. }) => {
					state.holder.get(name) == Some(&initial)
						&& state.remaining.get(initial).copied().unwrap_or(1) == 0
						&& !cx.fixed.contains(name)
						&& !carried_names.contains(name)
				}
				_ => false,
			};
			let name = match (&expr, reusable) {
				(Some(Expr { kind: ExprKind::Name(name), .. }), true) => name.clone(),
				(Some(expr), false) => {
					let hint = sub
						.inputs
						.get(first_carried_input + k)
						.and_then(|v| sub.value(*v))
						.map_or("carried".to_owned(), |d| base_name(&d.onnx, "carried"));
					let name = self.binding_name(cx, &hint, &state.holder, &state.remaining);
					let value = match expr.kind {
						ExprKind::Name(_) => expr.clone(),
						_ => ast.call("Identity", vec![expr.clone()], Vec::new()),
					};
					stmts.push(ast.assign(vec![name.clone()], value));
					name
				}
				_ => return Err(unsupported(self, "a carried value has no SiNND expression")),
			};
			carried_names.push(name);
		}
		// the final carried values keep the names
		for (k, name) in carried_names.iter().enumerate() {
			if let Some(Some(output)) = node.outputs.get(k) {
				state.holder.insert(name.clone(), *output);
				state.names.exprs.insert(*output, ast.name(name));
				state.names.vars.insert(*output, name.clone());
			}
		}
		// the body: carried inputs by their names, scanned elements by new names
		let mut bound: Vec<(ValueIx, String)> = Vec::new();
		for (k, name) in carried_names.iter().enumerate() {
			if let Some(&input) = sub.inputs.get(first_carried_input + k) {
				bound.push((input, name.clone()));
			}
		}
		let mut elements = Vec::new();
		if !is_while {
			for &input in sub.inputs.iter().skip(carried) {
				let hint = sub
					.value(input)
					.map_or("element".to_owned(), |d| base_name(&d.onnx, "element"));
				let name = cx.names.claim(&hint);
				bound.push((input, name.clone()));
				elements.push(name);
			}
		}
		if is_while {
			let iteration = sub.inputs.first().copied();
			let consumers = sub.consumers();
			let live = super::build::live_nodes(sub);
			if iteration.and_then(|v| consumers.get(v)).is_some_and(|readers| {
				readers.iter().any(|(n, _)| live.get(*n).copied().unwrap_or(false))
			}) {
				return Err(unsupported(
					self,
					"the body reads the iteration number, which `while` has not",
				));
			}
		}
		let outer = Self::outer_map(body, state);
		let mut kept = sub.clone();
		kept.outputs = sub.outputs.iter().skip(first_carried_output).copied().collect();
		let names: Vec<String> = carried_names.clone();
		let saved = std::mem::replace(&mut cx.own, names.iter().cloned().collect());
		let result = self.emit_body(&kept, cx, &outer, &bound, &names);
		cx.own = saved;
		let (mut body_stmts, emitted) = result?;
		let carried_part = super::ir::Body {
			outputs: kept.outputs.iter().take(carried).copied().collect(),
			..kept.clone()
		};
		self.output_fixups(&carried_part, &emitted, &names, &mut body_stmts)?;
		let mut yields = Vec::new();
		for &output in kept.outputs.iter().skip(carried) {
			let Some(expr) = emitted.exprs.get(&output).cloned() else {
				return Err(unsupported(self, "a stacked value has no SiNND expression"));
			};
			yields.push(expr);
		}
		match yields.len() {
			0 => {}
			1 => body_stmts.push(ast.stmt(StmtKind::Yield(yields.remove(0)))),
			_ => body_stmts.push(ast.stmt(StmtKind::Yield(ast.expr(ExprKind::Tuple(yields))))),
		}
		let kind = match &shape {
			LoopShape::Scan { axis, reverse } => {
				let sequences: Vec<Expr> = node
					.inputs
					.iter()
					.skip(carried)
					.take(elements.len())
					.map(|v| v.and_then(|v| state.names.exprs.get(&v).cloned()))
					.collect::<Option<_>>()
					.ok_or_else(|| unsupported(self, "a sequence has no SiNND expression"))?;
				let (pattern, sequence) = match (elements.as_slice(), sequences.as_slice()) {
					([element], [sequence]) => {
						(Pattern::Name(ast.ident(element)), sequence.clone())
					}
					_ => (
						Pattern::Tuple(
							elements.iter().map(|e| Pattern::Name(ast.ident(e))).collect(),
							self.span,
						),
						ast.expr(ExprKind::Tuple(sequences)),
					),
				};
				let mut options = Vec::new();
				if *axis != 0 {
					options
						.push(LoopOption { name: ast.ident("axis"), value: self.int_expr(*axis) });
				}
				if *reverse {
					options.push(LoopOption {
						name: ast.ident("reverse"),
						value: ast.expr(ExprKind::Bool(true)),
					});
				}
				LoopKind::Scan { pattern, sequence, options }
			}
			LoopShape::While { max, axis } => {
				let condition =
					self.while_condition(body, node, sub, carried, &carried_names, state)?;
				let mut options = Vec::new();
				if let Some(max) = max {
					let Some(value) = self.value_expr(max) else {
						return Err(unsupported(self, "the trip count has no SiNND form"));
					};
					options.push(LoopOption { name: ast.ident("max"), value });
				}
				if *axis != 0 {
					options
						.push(LoopOption { name: ast.ident("axis"), value: self.int_expr(*axis) });
				}
				LoopKind::While { condition, options }
			}
		};
		let lp = Loop { kind, body: ast.block(body_stmts), span: self.span };
		let stacked: Vec<Option<ValueIx>> = node.outputs.iter().skip(carried).copied().collect();
		if stacked.is_empty() {
			stmts.push(ast.stmt(StmtKind::Loop(lp)));
		} else {
			let mut targets = Vec::with_capacity(stacked.len());
			for (position, output) in stacked.iter().enumerate() {
				targets.push(match output {
					Some(output) => {
						let name = self.target(body, *output, position, state, cx, *output);
						if name == "_" { cx.names.claim("unused") } else { name }
					}
					None => cx.names.claim("unused"),
				});
			}
			let parenthesized = targets.len() > 1;
			let names = targets.iter().map(|t| ast.ident(t)).collect();
			stmts.push(ast.stmt(StmtKind::Assign {
				targets: Targets { names, parenthesized },
				shape: None,
				value: sinnd::ast::Value::Loop(lp),
			}));
		}
		Ok(stmts)
	}

	fn int_expr(&mut self, value: i64) -> Expr {
		self.value_expr(&sinnd::statics::Value::Int(Int::Concrete(value)))
			.unwrap_or_else(|| self.ast().expr(ExprKind::Int(0)))
	}

	/// The `while` condition (interop §3.2): the body's condition output as an expression over the
	/// carried names; the condition given to the `Loop` must be the same over the initial values.
	fn while_condition(
		&mut self,
		body: &Body,
		node: &Node,
		sub: &Body,
		carried: usize,
		carried_names: &[String],
		state: &EmitState,
	) -> Lower<Expr> {
		let unsupported = |importer: &mut Self, why: &str| {
			importer.error(
				Code::ImportUnsupported,
				format!("node `{}` (Loop) cannot be imported: {why}", node.name),
			)
		};
		let outer = Self::outer_map(body, state);
		let Some(&condition_out) = sub.outputs.first() else {
			return Err(unsupported(self, "the body has no condition output"));
		};
		let mut leaves: BTreeMap<ValueIx, Expr> = BTreeMap::new();
		for (k, name) in carried_names.iter().enumerate() {
			if let Some(&next) = sub.outputs.get(1 + k) {
				leaves.insert(next, self.ast().name(name));
			}
		}
		let inside = self.cone_expr(sub, condition_out, &leaves, &outer, 0);
		let Some(inside) = inside else {
			return Err(unsupported(
				self,
				"the condition must be computed from the carried values",
			));
		};
		// the first test, before the first iteration (spec §12.7)
		let Some(initial) = node.inputs.get(1).copied().flatten() else {
			return Err(unsupported(
				self,
				"a `while` needs the condition before the first iteration",
			));
		};
		let mut initial_leaves: BTreeMap<ValueIx, Expr> = BTreeMap::new();
		for (k, name) in carried_names.iter().enumerate() {
			if let Some(Some(value)) = node.inputs.get(2 + k) {
				initial_leaves.insert(*value, self.ast().name(name));
			}
		}
		let before = self.cone_expr(body, initial, &initial_leaves, &BTreeMap::new(), 0);
		let same = before.as_ref().is_some_and(|before| {
			sinnd::format::format_expr(before) == sinnd::format::format_expr(&inside)
		});
		if !same {
			return Err(unsupported(
				self,
				"the first condition is not the body's condition of the initial values",
			));
		}
		let _ = carried;
		Ok(inside)
	}

	/// The expression of `value` from the nodes of `body`, with `leaves` for given values; `None`
	/// if it needs other values of the body.
	fn cone_expr(
		&mut self,
		body: &Body,
		value: ValueIx,
		leaves: &BTreeMap<ValueIx, Expr>,
		outer: &BTreeMap<String, Expr>,
		depth: usize,
	) -> Option<Expr> {
		if depth > 64 {
			return None;
		}
		if let Some(expr) = leaves.get(&value) {
			return Some(expr.clone());
		}
		let data = body.value(value)?;
		if let Some(literal) = self.literal(data.folded.as_ref()) {
			return Some(literal);
		}
		match &data.origin {
			Origin::Outer => outer.get(&data.onnx).cloned(),
			Origin::Node { node, .. } => {
				let producer = body.nodes.get(*node)?;
				if producer.kind == Kind::Alias {
					let input = producer.inputs.first().copied().flatten()?;
					return self.cone_expr(body, input, leaves, outer, depth + 1);
				}
				if !matches!(producer.kind, Kind::Std(_) | Kind::Index(_) | Kind::Generated { .. })
					|| producer.outputs.len() != 1
				{
					return None;
				}
				let mut names = super::emit::BodyNames::default();
				for (position, input) in producer.inputs.iter().enumerate() {
					let Some(input) = input else { continue };
					if super::build::value_use(body, producer, position)
						== super::build::InputUse::Static
					{
						continue;
					}
					let expr = self.cone_expr(body, *input, leaves, outer, depth + 1)?;
					names.exprs.insert(*input, expr);
				}
				// the formatter adds the parentheses that precedence needs
				self.node_expr(body, producer, &names, None).ok().flatten()
			}
			_ => None,
		}
	}
}

/// What kind of loop is emitted.
enum LoopShape {
	Scan { axis: i64, reverse: bool },
	While { max: Option<sinnd::statics::Value>, axis: i64 },
}

/// Registers the model-local functions as layers, emits their definitions and their calls
/// (interop §3.1 backwards): the function inputs are the layer's tensor inputs, its attributes
/// become hyper-parameters.
impl Importer<'_> {
	pub fn declare_layers(&mut self) {
		for function in self.functions.clone() {
			let name = self.namespace.claim(&super::names::sanitize(&function.name, "Layer"));
			self.layers.push(super::Layer {
				name,
				domain: function.domain.clone(),
				function: function.name.clone(),
			});
		}
	}

	/// The layer of a node that calls a model-local function.
	pub fn layer_of(&self, proto: &NodeProto) -> Option<usize> {
		self.layers
			.iter()
			.position(|layer| layer.domain == proto.domain && layer.function == proto.op_type)
	}

	pub fn layer_call(
		&mut self,
		body: &mut Body,
		node_index: usize,
		proto: &NodeProto,
		layer: usize,
	) -> Lower<Kind> {
		if !proto.attribute.is_empty() {
			return Err(self.error(
				Code::ImportUnsupported,
				format!(
					"the call `{}` of function `{}` has attributes, which layers cannot take",
					proto.name, proto.op_type
				),
			));
		}
		let shapes: Vec<ShapeValue> = body
			.nodes
			.get(node_index)
			.map(|n| n.inputs.iter().map(|v| Self::value_shape(body, *v)).collect())
			.unwrap_or_default();
		let outputs = self.layer_body(layer, &shapes)?;
		self.set_shapes(body, node_index, &outputs);
		Ok(Kind::Layer { layer, hparams: Vec::new() })
	}

	/// Builds the layer of a function on its first call; returns its output shapes.
	fn layer_body(&mut self, layer: usize, shapes: &[ShapeValue]) -> Lower<Vec<ShapeValue>> {
		let Some(info) = self.layers.get(layer).cloned() else { return Ok(Vec::new()) };
		let Some(function) = self
			.functions
			.iter()
			.find(|f| f.domain == info.domain && f.name == info.function)
			.cloned()
		else {
			return Ok(Vec::new());
		};
		if !function.attribute.is_empty() || !function.attribute_proto.is_empty() {
			return Err(self.error(
				Code::ImportUnsupported,
				format!("function `{}` has attributes, which layers cannot take", function.name),
			));
		}
		let graph = GraphProto {
			node: function.node.clone(),
			name: function.name.clone(),
			doc_string: function.doc_string.clone(),
			input: function
				.input
				.iter()
				.map(|name| crate::onnx::ValueInfoProto {
					name: name.clone(),
					..Default::default()
				})
				.collect(),
			output: function
				.output
				.iter()
				.map(|name| crate::onnx::ValueInfoProto {
					name: name.clone(),
					..Default::default()
				})
				.collect(),
			..GraphProto::default()
		};
		if self.layer_bodies.contains_key(&layer) {
			let body = self.layer_bodies.get(&layer).cloned().unwrap_or_default();
			return Ok(Self::call_shapes(&body, shapes));
		}
		let mut declared: BTreeMap<String, ShapeValue> = BTreeMap::new();
		for info in &function.value_info {
			let what = format!("the value `{}`", info.name);
			if let Ok((shape, _)) = self.type_of(info.r#type.as_ref(), &what) {
				declared.insert(info.name.clone(), shape);
			}
		}
		let inputs = self.layer_input_shapes(&function.input, &declared, shapes);
		// the body can only name the symbols its inputs bind
		let mut symbols = BTreeSet::new();
		for dim in inputs.iter().filter_map(ShapeValue::dims).flatten() {
			dim.collect_symbols(&mut symbols);
		}
		for shape in declared.values_mut() {
			*shape = super::output_shape(shape, &symbols);
		}
		// a function body sees no values around it (interop §3.1), and its value names are its own
		let outer = std::mem::replace(&mut self.declared_shapes, declared);
		let body = self.build_graph(&graph, &Scope { outer: Vec::new() }, false, &inputs);
		self.declared_shapes = outer;
		let body = body?;
		let outputs = Self::call_shapes(&body, shapes);
		self.layer_bodies.insert(layer, body);
		Ok(outputs)
	}

	/// The input shapes of a layer: the numbers and symbols the function declares, else those of
	/// its first call. Any other dim gets a symbol of its own, since only whole dims bind symbols
	/// (spec §7.2). Equal dims get the same one, dims `_` never.
	fn layer_input_shapes(
		&mut self,
		names: &[String],
		declared: &BTreeMap<String, ShapeValue>,
		shapes: &[ShapeValue],
	) -> Vec<ShapeValue> {
		let is_whole = |dim: &Int| dim.concrete().is_some() || dim.symbol_name().is_some();
		let mut known: Vec<(Int, Int)> = Vec::new();
		let mut inputs = Vec::with_capacity(names.len());
		for (index, name) in names.iter().enumerate() {
			let own = declared.get(name).and_then(ShapeValue::dims);
			let given = shapes.get(index).and_then(ShapeValue::dims);
			let Some(dims) = given.or(own) else {
				inputs.push(ShapeValue::unknown());
				continue;
			};
			let own = own.filter(|own| own.len() == dims.len());
			let base = base_name(name, "x");
			let mut local = Vec::with_capacity(dims.len());
			for (axis, dim) in dims.iter().enumerate() {
				let own = own.and_then(|own| own.get(axis)).filter(|dim| is_whole(dim));
				if let Some(whole) = own.or(Some(dim).filter(|dim| is_whole(dim))) {
					local.push(whole.clone());
					continue;
				}
				let found = known.iter().find(|(other, _)| !dim.is_unknown() && other == dim);
				if let Some((_, symbol)) = found {
					local.push(symbol.clone());
					continue;
				}
				let symbol = Int::symbol(&self.namespace.claim(&format!("{base}_dim{axis}")));
				known.push((dim.clone(), symbol.clone()));
				local.push(symbol);
			}
			inputs.push(ShapeValue::Ranked(local));
		}
		inputs
	}

	/// The output shapes of a layer for a call with the input shapes `shapes`: the symbols of its
	/// inputs are the dims of the call, unknown if the call does not know them.
	fn call_shapes(body: &Body, shapes: &[ShapeValue]) -> Vec<ShapeValue> {
		let mut bound: BTreeMap<String, Int> = BTreeMap::new();
		for (&input, shape) in body.inputs.iter().zip(shapes) {
			let declared = Self::value_shape(body, Some(input));
			let (Some(declared), Some(actual)) = (declared.dims(), shape.dims()) else { continue };
			for (dim, actual) in declared.iter().zip(actual) {
				if let Some(name) = dim.symbol_name() {
					bound.entry(name.to_owned()).or_insert_with(|| actual.clone());
				}
			}
		}
		let of_call = |dim: &Int| {
			let value = |name: &str| Some(bound.get(name).cloned().unwrap_or(Int::Unknown));
			dim.substitute(&value).unwrap_or(Int::Unknown)
		};
		let outputs = body.outputs.iter().map(|&value| Self::value_shape(body, Some(value)));
		outputs
			.map(|shape| match shape {
				ShapeValue::Ranked(dims) => ShapeValue::Ranked(dims.iter().map(of_call).collect()),
				ShapeValue::Unranked { head, tail } => ShapeValue::Unranked {
					head: head.iter().map(of_call).collect(),
					tail: tail.iter().map(of_call).collect(),
				},
			})
			.collect()
	}

	pub fn layer_definitions(&mut self) -> Lower<Vec<Definition>> {
		let mut definitions = Vec::new();
		for (index, layer) in self.layers.clone().iter().enumerate() {
			let Some(body) = self.layer_bodies.get(&index).cloned() else { continue };
			let doc = self
				.functions
				.iter()
				.find(|f| f.domain == layer.domain && f.name == layer.function)
				.map(|f| f.doc_string.clone())
				.unwrap_or_default();
			definitions.push(self.body_definition(
				DefinitionKind::Layer,
				&layer.name,
				&body,
				&doc,
			)?);
		}
		Ok(definitions)
	}
}
