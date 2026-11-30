//! Application of a signature for a call (spec §7.2, §9): arguments bind to inputs and
//! hyper-parameters (spec §9.1), the argument shapes unify with the input shapes of the callee,
//! hyper-parameters not given are inferred from the shapes (spec §5.1) or take their defaults,
//! the static statements of the body run, and the declared output shapes give the results.

use super::walker::{Walker, pattern_names};
use super::{InstanceState, MAX_APPLICATION_DEPTH, conflict};
use crate::ast::DefinitionKind;
use crate::ast::{Block, Dim, Else, Expr, ExprKind, LoopKind, Shape, StmtKind, Value as AstValue};
use crate::diag::{Code, Diagnostic};
use crate::elaborate::MAX_ELABORATION_DEPTH;
use crate::format::format_shape;
use crate::modules::DefinitionId;
use crate::semantics::types::TypeSpec;
use crate::source::Span;
use crate::statics::{CallArg, Int, LayerRef, ShapeValue, Value};
use std::collections::{BTreeMap, BTreeSet};

/// The argument of one tensor input.
#[derive(Debug, Clone)]
pub(crate) enum InputArg {
	Single(Value, Span),
	/// The elements of a variadic input; `open` if a splat of unknown length was among them.
	Variadic {
		items: Vec<(Value, Span)>,
		open: bool,
	},
}

/// The arguments of the inputs, and the hyper-parameters by name.
pub(crate) type BoundArguments = (Vec<Option<InputArg>>, BTreeMap<String, (Value, Span)>);

/// Where an input dim is checked, for messages.
struct DimSite<'a> {
	input: &'a str,
	element: Option<usize>,
	pattern: &'a Shape,
	span: Span,
}

impl DimSite<'_> {
	fn what(&self) -> String {
		match self.element {
			Some(index) => format!("element {index} of input `{}`", self.input),
			None => format!("input `{}`", self.input),
		}
	}
}

impl<'c, 'p> Walker<'c, 'p> {
	/// Applies definition `id` to `args` and returns its outputs: a tensor, a tuple of tensors for
	/// several outputs or a variadic output, or [`Value::Unknown`].
	///
	/// @param[in] id - the callee
	/// @param[in] layer - the layer value called, which gives the hyper-parameters
	/// @param[in] args - evaluated arguments
	/// @param[in] span - span of the call
	pub fn apply(
		&mut self,
		id: DefinitionId,
		layer: Option<LayerRef>,
		args: Vec<CallArg>,
		span: Span,
	) -> Value {
		let elaborating = self.elaborating();
		if elaborating && self.depth >= MAX_ELABORATION_DEPTH {
			self.recursion_too_deep(id, span);
			return Value::Unknown;
		}
		if !elaborating && self.depth >= MAX_APPLICATION_DEPTH {
			return Value::Unknown;
		}
		let info = layer.and_then(|layer| self.store.layers.get(layer.0 as usize).cloned());
		let is_op = self.ctx.program.definition(id).is_some_and(|d| d.kind == DefinitionKind::Op);
		// spec §2: elaboration runs the bodies of layers; ops are applied through their signatures
		let opened = match elaborating && !is_op {
			true => self.open_layer(id, info.as_ref(), span),
			false => None,
		};
		if elaborating && !is_op && opened.is_none() {
			return Value::Unknown;
		}
		let depth = self.depth + 1;
		let Some(mut callee) = Walker::new(self.ctx, &mut *self.store, id, Some(span), depth)
		else {
			return Value::Unknown;
		};
		callee.full_body = opened.is_some();
		if callee.full_body {
			// the guard rails compare the shape symbols of the model (spec §8.1)
			callee.shape_symbols = self.shape_symbols.clone();
		}
		let mut given: Vec<CallArg> =
			info.as_ref().map(|info| info.hparams.clone()).unwrap_or_default();
		given.extend(args);
		if let Some(state) = info.as_ref().and_then(|info| info.state.as_ref()) {
			// spec §9.2: later applications of a shared instance unify with the first one
			callee.frames = vec![state.names.clone()];
		}
		let (inputs, hparams) = callee.bind_arguments(given);
		let outputs = callee.instantiate(inputs, hparams);
		let applied = elaborating.then(|| callee.applied());
		let diagnostics = std::mem::take(&mut callee.diagnostics);
		let state = InstanceState {
			names: callee.frames.first().cloned().unwrap_or_default(),
			params: std::mem::take(&mut callee.params),
		};
		drop(callee);
		for diagnostic in diagnostics {
			self.forward(diagnostic);
		}
		let outputs = match applied {
			Some(applied) => match opened {
				Some(node) => self.close_layer(node, applied, outputs),
				None => self.op_node(id, info.as_ref(), applied, outputs, span),
			},
			None => outputs,
		};
		if let Some(layer) = layer
			&& let Some(info) = self.store.layers.get_mut(layer.0 as usize)
			&& info.shared
			&& info.state.is_none()
		{
			info.state = Some(state);
		}
		outputs
	}

	/// The members of a layer value (spec §9.2): its `param`s and `state`s with their shapes, and
	/// its `let`-bound instances.
	pub fn member_of(&mut self, layer: LayerRef, name: &str, span: Span) -> Value {
		let Some(info) = self.store.layers.get(layer.0 as usize).cloned() else {
			return Value::Unknown;
		};
		let Some(id) = info.definition else { return Value::Unknown };
		let state = match info.state.clone() {
			Some(state) => state,
			None => {
				// not applied yet: the shapes that need no input shapes are known; the dry run
				// builds no graph
				let graph = self.store.graph.take();
				let Some(mut callee) =
					Walker::new(self.ctx, &mut *self.store, id, Some(span), self.depth + 1)
				else {
					self.store.graph = graph;
					return Value::Unknown;
				};
				let (inputs, hparams) = callee.bind_arguments(info.hparams.clone());
				callee.suppressed += 1;
				let inputs = inputs.into_iter().map(|_| None).collect();
				callee.instantiate(inputs, hparams);
				let state = InstanceState {
					names: callee.frames.first().cloned().unwrap_or_default(),
					params: std::mem::take(&mut callee.params),
				};
				drop(callee);
				self.store.graph = graph;
				state
			}
		};
		if let Some(value) = self.member_param(&info, name, state.params.get(name)) {
			return value;
		}
		match state.params.get(name) {
			Some(shape) => self.new_tensor(shape.clone()),
			None => state.names.get(name).cloned().unwrap_or(Value::Unknown),
		}
	}

	/// Binds call arguments to inputs and hyper-parameters (spec §9.1). The static semantics
	/// checked the binding; what does not bind is ignored.
	pub(crate) fn bind_arguments(&mut self, args: Vec<CallArg>) -> BoundArguments {
		let signature = self.signature;
		let mut inputs: Vec<Option<InputArg>> = vec![None; signature.inputs.len()];
		let mut hparams = BTreeMap::new();
		let mut position = 0;
		let mut uncertain = false;
		for arg in args {
			if let Some(name) = &arg.name {
				if let Some((index, input)) = signature.input(&name.name) {
					let value = if input.variadic {
						match arg.value {
							Value::Tuple(items) => InputArg::Variadic {
								items: items.into_iter().map(|item| (item, arg.span)).collect(),
								open: false,
							},
							_ => InputArg::Variadic { items: Vec::new(), open: true },
						}
					} else {
						InputArg::Single(arg.value, arg.span)
					};
					if let Some(slot) = inputs.get_mut(index) {
						*slot = Some(value);
					}
				} else if signature.hparam(&name.name).is_some() {
					hparams.insert(name.name.clone(), (arg.value, arg.span));
				}
				continue;
			}
			if uncertain {
				continue;
			}
			match signature.inputs.get(position) {
				Some(input) if input.variadic => {
					let slot = inputs.get_mut(position);
					if let Some(slot) = slot {
						let entry = slot
							.get_or_insert(InputArg::Variadic { items: Vec::new(), open: false });
						if let InputArg::Variadic { items, open } = entry {
							if arg.splat {
								*open = true;
							} else {
								items.push((arg.value, arg.span));
							}
						}
					}
				}
				Some(_) if arg.splat => uncertain = true,
				Some(_) => {
					if let Some(slot) = inputs.get_mut(position) {
						*slot = Some(InputArg::Single(arg.value, arg.span));
					}
					position += 1;
				}
				None if arg.splat => uncertain = true,
				None => {
					let index = position - signature.inputs.len();
					if let Some(hparam) = signature.hparams.get(index) {
						hparams.insert(hparam.name.clone(), (arg.value, arg.span));
					}
					position += 1;
				}
			}
		}
		(inputs, hparams)
	}

	/// Unifies the inputs, binds the hyper-parameters, runs the static statements of the body and
	/// returns the outputs.
	pub(crate) fn instantiate(
		&mut self,
		inputs: Vec<Option<InputArg>>,
		mut hparams: BTreeMap<String, (Value, Span)>,
	) -> Value {
		let definition = self.definition;
		let signature = self.signature;
		self.locals = local_names(definition);
		for (hparam, info) in definition.signature.hparams.iter().zip(&signature.hparams) {
			let name = &hparam.name.name;
			if self.lookup(name).is_some() {
				continue;
			}
			if let Some((value, _)) = hparams.remove(name) {
				let value = convert(value, &info.ty);
				self.bind(name, value);
			} else if info.optional {
				self.bind(name, Value::Nothing);
			} else if let Some(default) = &hparam.default {
				self.pending.insert(name.clone(), default);
			}
		}
		for (input, arg) in definition.signature.inputs.iter().zip(inputs) {
			let name = input.name.name.as_str();
			match arg {
				None => {
					let value = if input.optional { Value::Nothing } else { Value::Unknown };
					self.bind(name, value);
				}
				Some(InputArg::Single(value, span)) => {
					let tensor = match value {
						Value::Nothing => {
							self.bind(name, Value::Nothing);
							continue;
						}
						Value::Tensor(_) | Value::Unknown => value,
						scalar => self.constant(&scalar, span),
					};
					if let Some(pattern) = &input.shape {
						let shape = self.shape_of_value(&tensor);
						let site = DimSite { input: name, element: None, pattern, span };
						self.unify(&site, &shape);
					}
					self.bind(name, tensor);
				}
				Some(InputArg::Variadic { items, open }) => {
					let mut tensors = Vec::with_capacity(items.len());
					for (index, (value, span)) in items.into_iter().enumerate() {
						let shape = self.shape_of_value(&value);
						if let Some(pattern) = &input.shape {
							let site = DimSite { input: name, element: Some(index), pattern, span };
							self.unify(&site, &shape);
						}
						let tensor = match value {
							Value::Tensor(_) | Value::Unknown => value,
							scalar => self.constant(&scalar, span),
						};
						tensors.push(tensor);
					}
					let value = if open { Value::Unknown } else { Value::Tuple(tensors) };
					self.bind(name, value);
				}
			}
		}
		for (hparam, info) in definition.signature.hparams.iter().zip(&signature.hparams) {
			let name = &hparam.name.name;
			if let Some(default) = self.pending.remove(name) {
				let value = self.default_value(name, default);
				self.bind_root(name, value);
			} else if self.lookup(name).is_none() {
				let value = typed_unknown(&info.ty);
				self.bind_root(name, value);
			}
		}
		if self.elaborating() {
			self.capture_inputs();
		}
		if self.full_body {
			self.count_inputs();
		}
		if let Some(body) = &definition.body {
			self.block(&body.stmts);
		}
		if self.full_body { self.layer_outputs() } else { self.outputs() }
	}

	pub(crate) fn bind_root(&mut self, name: &str, value: Value) {
		if let Some(frame) = self.frames.first_mut() {
			frame.insert(name.to_owned(), value);
		}
	}

	/// Evaluates the default of a hyper-parameter in the callee (spec §5.1).
	pub fn default_value(&mut self, name: &str, default: &Expr) -> Value {
		let value = self.eval(default);
		let spec = self.signature.hparam(name).map(|(_, info)| info.ty.clone());
		let value = match spec {
			Some(spec) => convert(value, &spec),
			None => value,
		};
		self.bind_root(name, value.clone());
		value
	}

	/// The values of the outputs after the body ran.
	pub(crate) fn outputs(&mut self) -> Value {
		let definition = self.definition;
		let mut values = Vec::with_capacity(definition.signature.outputs.len());
		for output in &definition.signature.outputs {
			if output.variadic {
				let value = match self.variadic_shapes.clone() {
					Some(Value::Tuple(shapes)) => {
						let mut tensors = Vec::with_capacity(shapes.len());
						for shape in shapes {
							let shape = match shape {
								Value::Shape(shape) => shape,
								_ => ShapeValue::unknown(),
							};
							tensors.push(self.new_tensor(shape));
						}
						Value::Tuple(tensors)
					}
					_ => Value::Unknown,
				};
				values.push(value);
				continue;
			}
			let declared = self.declared_outputs.get(&output.name.name).cloned();
			let shape = match (declared, &output.shape) {
				(Some(shape), _) => shape,
				(None, Some(shape)) => self.eval_shape(shape),
				(None, None) => ShapeValue::unknown(),
			};
			values.push(self.new_tensor(shape));
		}
		match <[Value; 1]>::try_from(values) {
			Ok([single]) => single,
			Err(values) => {
				if let Some(Value::Tensor(first)) = values.first() {
					let names = definition.signature.outputs.iter().map(|o| o.name.name.clone());
					self.store.outputs.insert(*first, names.collect());
				}
				Value::Tuple(values)
			}
		}
	}

	// --- unification (spec §7.2) ---

	fn shape_error(&mut self, site: &DimSite<'_>, message: String) {
		let callee = &self.signature.name;
		let note = format!("`{callee}` declares `{}: {}`", site.input, format_shape(site.pattern));
		self.report(Diagnostic::new(Code::InputShapeMismatch, site.span, message).with_note(note));
	}

	/// Unifies the shape of an argument with the input shape of the callee: whole dims bind shape
	/// symbols at their first occurrence or infer hyper-parameters, every other dim must agree.
	fn unify(&mut self, site: &DimSite<'_>, actual: &ShapeValue) {
		let pattern = site.pattern;
		let count = pattern.dims.len();
		let gap = pattern.dims.iter().position(|dim| matches!(dim, Dim::Any(_) | Dim::Variadic(_)));
		let callee = self.signature.name.clone();
		let rank_error = |walker: &mut Self, needs: String| {
			let message =
				format!("{} of `{callee}` has shape {actual}, but must have {needs}", site.what());
			walker.shape_error(site, message);
		};
		let unknown = Int::Unknown;
		let mut pairs: Vec<(&Dim, Int, i64)> = Vec::with_capacity(count);
		let mut middle = ShapeValue::unknown();
		match (gap, actual) {
			(None, ShapeValue::Ranked(dims)) => {
				if dims.len() != count {
					return rank_error(self, format!("rank {count}"));
				}
				for (index, (dim, actual)) in pattern.dims.iter().zip(dims).enumerate() {
					pairs.push((dim, actual.clone(), super::axis(index)));
				}
			}
			(None, ShapeValue::Unranked { head, tail }) => {
				if head.len() + tail.len() > count {
					return rank_error(self, format!("rank {count}"));
				}
				for (index, dim) in pattern.dims.iter().enumerate() {
					let actual = if index < head.len() {
						head.get(index)
					} else {
						(index + tail.len()).checked_sub(count).and_then(|i| tail.get(i))
					};
					pairs.push((dim, actual.unwrap_or(&unknown).clone(), super::axis(index)));
				}
			}
			(Some(gap), ShapeValue::Ranked(dims)) => {
				let after = count - gap - 1;
				if dims.len() < gap + after {
					return rank_error(self, format!("rank {} or more", gap + after));
				}
				for (index, dim) in pattern.dims[..gap].iter().enumerate() {
					pairs.push((dim, dims[index].clone(), super::axis(index)));
				}
				let offset = dims.len() - after;
				for (k, dim) in pattern.dims[gap + 1..].iter().enumerate() {
					pairs.push((dim, dims[offset + k].clone(), super::axis(offset + k)));
				}
				middle = ShapeValue::Ranked(dims[gap..offset].to_vec());
			}
			(Some(gap), ShapeValue::Unranked { head, tail }) => {
				let after = count - gap - 1;
				for (index, dim) in pattern.dims[..gap].iter().enumerate() {
					pairs.push((
						dim,
						head.get(index).unwrap_or(&unknown).clone(),
						super::axis(index),
					));
				}
				for (k, dim) in pattern.dims[gap + 1..].iter().enumerate() {
					let from_end = after - k;
					let actual = tail.len().checked_sub(from_end).and_then(|i| tail.get(i));
					pairs.push((
						dim,
						actual.unwrap_or(&unknown).clone(),
						super::axis_from_end(from_end),
					));
				}
				if gap <= head.len() && after <= tail.len() {
					middle = ShapeValue::Unranked {
						head: head[gap..].to_vec(),
						tail: tail[..tail.len() - after].to_vec(),
					};
				}
			}
		}
		for (dim, actual, axis) in pairs {
			self.unify_dim(site, dim, &actual, axis);
		}
		if let Some(gap) = gap
			&& let Some(Dim::Variadic(ident)) = pattern.dims.get(gap)
		{
			self.unify_splat(site, &ident.name, middle);
		}
	}

	/// The value a name of an input shape refers to: bound, or a hyper-parameter whose default is
	/// evaluated now. `None` if the name is not bound yet.
	pub(crate) fn dim_reference(&mut self, name: &str) -> Option<Value> {
		if let Some(value) = self.lookup(name) {
			return Some(value.clone());
		}
		let default = self.pending.remove(name)?;
		Some(self.default_value(name, default))
	}

	fn unify_dim(&mut self, site: &DimSite<'_>, dim: &Dim, actual: &Int, axis: i64) {
		let (expected, name) = match dim {
			Dim::Expr(Expr { kind: ExprKind::Name(name), .. }) => match self.dim_reference(name) {
				Some(Value::Int(expected)) => (expected, Some(name)),
				Some(_) => return,
				None => {
					// spec §7.2: the first occurrence binds the symbol or infers the hyper-parameter
					self.bind_root(name, Value::Int(actual.clone()));
					return;
				}
			},
			Dim::Expr(expr) => match self.eval(expr) {
				Value::Int(expected) => (expected, None),
				_ => return,
			},
			Dim::Unknown(_) | Dim::Any(_) | Dim::Variadic(_) => return,
		};
		if actual.equals(&expected) != Some(false) {
			return;
		}
		let expected_text = match name {
			Some(name) if *name != expected.to_string() => format!("`{name}` = {expected}"),
			_ => expected.to_string(),
		};
		let message = format!(
			"dim {axis} of {} of `{}` must be {expected_text}, found {actual}",
			site.what(),
			self.signature.name
		);
		self.shape_error(site, message);
	}

	fn unify_splat(&mut self, site: &DimSite<'_>, name: &str, actual: ShapeValue) {
		let expected = match self.dim_reference(name) {
			Some(Value::Shape(shape)) => shape,
			Some(Value::Tuple(items)) => ShapeValue::Ranked(
				items
					.into_iter()
					.map(|item| match item {
						Value::Int(dim) => dim,
						_ => Int::Unknown,
					})
					.collect(),
			),
			Some(_) => return,
			None => {
				self.bind_root(name, Value::Shape(actual));
				return;
			}
		};
		if let Some(problem) = conflict(&actual, &expected) {
			let message = format!(
				"the dims `{name}...` of {} of `{}` are {actual}, but `{name}` is {expected}",
				site.what(),
				self.signature.name
			);
			self.shape_error(site, format!("{message} ({})", problem.describe()));
		}
	}
}

/// Converts a hyper-parameter value to its declared type (spec §5.2): int-to-float and
/// scalar-to-tuple promotion.
pub(crate) fn convert(value: Value, spec: &TypeSpec) -> Value {
	let is_scalar = |value: &Value| {
		matches!(
			value,
			Value::Int(_) | Value::Float(_) | Value::Bool(_) | Value::Str(_) | Value::Symbol(_)
		)
	};
	match (spec, value) {
		(TypeSpec::Float, Value::Int(Int::Concrete(value))) => Value::Float(Some(value as f64)),
		(TypeSpec::Float, Value::Int(_)) => Value::Float(None),
		(TypeSpec::Tuple(items), Value::Tuple(values)) if items.len() == values.len() => {
			Value::Tuple(
				items.iter().zip(values).map(|(item, value)| convert(value, item)).collect(),
			)
		}
		(TypeSpec::Tuple(items), value) if is_scalar(&value) => {
			Value::Tuple(items.iter().map(|item| convert(value.clone(), item)).collect())
		}
		(TypeSpec::Variadic(item), Value::Tuple(values)) => {
			Value::Tuple(values.into_iter().map(|value| convert(value, item)).collect())
		}
		(TypeSpec::Variadic(item), value) if is_scalar(&value) => {
			Value::Tuple(vec![convert(value, item)])
		}
		(TypeSpec::Union(members), value) => {
			// a member of the kind of the value keeps it; otherwise the first tuple promotes it
			let keeps = members.iter().any(|member| {
				matches!(
					(member, &value),
					(TypeSpec::Int, Value::Int(_))
						| (TypeSpec::Float, Value::Float(_) | Value::Int(_))
						| (TypeSpec::Bool, Value::Bool(_))
						| (TypeSpec::String, Value::Str(_))
						| (TypeSpec::Enum(_), Value::Symbol(_))
						| (TypeSpec::Tuple(_) | TypeSpec::Variadic(_), Value::Tuple(_))
				)
			});
			match members.iter().find(|m| matches!(m, TypeSpec::Tuple(_) | TypeSpec::Variadic(_))) {
				Some(member) if !keeps => convert(value, member),
				_ => value,
			}
		}
		(_, value) => value,
	}
}

/// A value of a hyper-parameter that is neither given nor inferred.
fn typed_unknown(spec: &TypeSpec) -> Value {
	match spec {
		TypeSpec::Int => Value::Int(Int::Unknown),
		TypeSpec::Float => Value::Float(None),
		TypeSpec::Bool => Value::Bool(None),
		_ => Value::Unknown,
	}
}

/// The names of a definition: inputs, hyper-parameters, shape symbols and every name its body
/// binds. While applying its signature, those not bound yet are unknown, not globals.
pub(crate) fn local_names(definition: &crate::ast::Definition) -> BTreeSet<String> {
	let mut names = BTreeSet::new();
	let signature = &definition.signature;
	for input in &signature.inputs {
		names.insert(input.name.name.clone());
		for dim in input.shape.iter().flat_map(|shape| &shape.dims) {
			match dim {
				Dim::Expr(Expr { kind: ExprKind::Name(name), .. }) => {
					names.insert(name.clone());
				}
				Dim::Variadic(ident) => {
					names.insert(ident.name.clone());
				}
				_ => {}
			}
		}
	}
	for hparam in &signature.hparams {
		names.insert(hparam.name.name.clone());
	}
	if let Some(body) = &definition.body {
		block_names(body, &mut names);
	}
	names
}

fn block_names(block: &Block, names: &mut BTreeSet<String>) {
	for stmt in &block.stmts {
		match &stmt.kind {
			StmtKind::Let { pattern, value } => {
				let mut bound = Vec::new();
				pattern_names(pattern, &mut bound);
				names.extend(bound);
				if let AstValue::Loop(lp) = value {
					loop_names(lp, names);
				}
			}
			StmtKind::Param { name, .. } => {
				names.insert(name.name.clone());
			}
			StmtKind::Assign { targets, value, .. } => {
				names.extend(targets.names.iter().map(|target| target.name.clone()));
				if let AstValue::Loop(lp) = value {
					loop_names(lp, names);
				}
			}
			StmtKind::If(conditional) | StmtKind::Cond(conditional) => {
				let mut current = conditional;
				loop {
					block_names(&current.then_body, names);
					match &current.else_branch {
						None => break,
						Some(Else::Block(block)) => {
							block_names(block, names);
							break;
						}
						Some(Else::Chain(next)) => current = next,
					}
				}
			}
			StmtKind::Loop(lp) => loop_names(lp, names),
			StmtKind::Group { body, .. } => block_names(body, names),
			_ => {}
		}
	}
}

fn loop_names(lp: &crate::ast::Loop, names: &mut BTreeSet<String>) {
	let mut bound = Vec::new();
	match &lp.kind {
		LoopKind::For { pattern, .. } | LoopKind::Scan { pattern, .. } => {
			pattern_names(pattern, &mut bound)
		}
		LoopKind::While { .. } => {}
	}
	names.extend(bound);
	block_names(&lp.body, names);
}
