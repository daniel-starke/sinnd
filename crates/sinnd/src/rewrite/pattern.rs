//! Matching a rule body against a graph body (spec §15.3): the statements are walked backwards
//! from the anchor, the producer of the first output of the rule. Every statement binds its target
//! to the value the statements after it need, so rebinding chains (`y = x * weight`,
//! `y = y .+ bias`) resolve on their own; static `if`s try each branch. Operators, calls and
//! indexing must meet nodes of the same op, layer or index in the same body; static operands and
//! arguments are unified with the constants and hyper-parameters of the nodes, and the declared
//! shapes with the shapes of the values ([`crate::solve`]). The other outputs of the rule are
//! searched among the values of the body.

use super::Found;
use crate::ast::{
	Arg, Args, BinaryOp, Definition, Dim, Else, Expr, ExprKind, Index, ParamKind, Shape, Stmt,
	StmtKind, UnaryOp, Value as AstValue,
};
use crate::graph::{Graph, NodeId, NodeKind, Producer, ValueId};
use crate::modules::{
	DefinitionId, Lookup, ModuleId, ModuleKey, Program, QualifiedLookup, StdModule,
};
use crate::rearrange::{PatternDim, SizedDim};
use crate::solve::Solver;
use crate::statics::{Int, MathFunction, ShapeValue, TensorIndex, Value};
use std::collections::{BTreeMap, BTreeSet};

/// Deepest expression nesting the matcher follows.
const MAX_DEPTH: usize = 64;

/// The lanes of a static `if`: the conditions that select a lane, and its statements.
type Lanes<'s> = Vec<(Vec<(&'s Expr, bool)>, &'s [Stmt])>;

/// The state of matching one rule body.
#[derive(Clone)]
struct Matcher<'a> {
	program: &'a Program,
	module: ModuleId,
	graph: &'a Graph,
	body: Option<NodeId>,
	solver: Solver<'a>,
	/// The value each name must have where the statements processed so far read it.
	required: BTreeMap<String, ValueId>,
	params: BTreeMap<String, (ValueId, ParamKind)>,
	outputs: BTreeMap<String, ValueId>,
	nodes: BTreeSet<NodeId>,
	/// The tensor names of the rule body (spec §6.1).
	tensors: BTreeSet<String>,
	output_names: Vec<String>,
}

fn tensor_names(stmts: &[Stmt], names: &mut BTreeSet<String>) {
	for stmt in stmts {
		match &stmt.kind {
			StmtKind::Assign { targets, .. } => {
				names.extend(targets.names.iter().map(|n| n.name.clone()));
			}
			StmtKind::Param { name, .. } => {
				names.insert(name.name.clone());
			}
			StmtKind::If(conditional) => {
				let mut current = Some(conditional);
				while let Some(branch) = current {
					tensor_names(&branch.then_body.stmts, names);
					current = match &branch.else_branch {
						Some(Else::Block(block)) => {
							tensor_names(&block.stmts, names);
							None
						}
						Some(Else::Chain(chain)) => Some(chain),
						None => None,
					};
				}
			}
			_ => {}
		}
	}
}

/// The `std.core` op of an operator (spec §8.1, §8.5), by the kinds of its operands.
fn operator_op(op: BinaryOp, static_a: bool, static_b: bool) -> &'static str {
	match op {
		// spec §8.1: tensor * tensor is MatMul, scaling with a static scalar is Mul
		BinaryOp::Mul if !static_a && !static_b => "MatMul",
		BinaryOp::Mul | BinaryOp::DotMul(_) => "Mul",
		BinaryOp::Add | BinaryOp::DotAdd => "Add",
		BinaryOp::Sub | BinaryOp::DotSub => "Sub",
		BinaryOp::Div | BinaryOp::DotDiv | BinaryOp::FloorDiv | BinaryOp::Rem => "Div",
		BinaryOp::DotPow | BinaryOp::Pow => "Pow",
		BinaryOp::DotEq | BinaryOp::Eq => "Equal",
		BinaryOp::DotNotEq(_) | BinaryOp::NotEq(_) => "NotEqual",
		BinaryOp::DotLess | BinaryOp::Less => "Less",
		BinaryOp::DotLessEq(_) | BinaryOp::LessEq(_) => "LessEqual",
		BinaryOp::DotGreater | BinaryOp::Greater => "Greater",
		BinaryOp::DotGreaterEq(_) | BinaryOp::GreaterEq(_) => "GreaterEqual",
		BinaryOp::DotAnd | BinaryOp::And => "And",
		BinaryOp::DotOr | BinaryOp::Or => "Or",
	}
}

/// The values a node reads for its tensor input `name`, element by element.
pub(super) fn input_values(graph: &Graph, node: NodeId, name: &str) -> Vec<Option<ValueId>> {
	graph.node(node).map_or_else(Vec::new, |node| {
		node.inputs.iter().filter(|input| input.name == name).map(|input| input.value).collect()
	})
}

impl<'a> Matcher<'a> {
	fn resolve(&self, callee: &Expr) -> Option<DefinitionId> {
		match &callee.kind {
			ExprKind::Name(name) => match self.program.lookup(self.module, name) {
				Lookup::Found(id) => Some(id),
				_ => None,
			},
			ExprKind::Member { base, name } => {
				let ExprKind::Name(alias) = &base.kind else { return None };
				match self.program.lookup_qualified(self.module, alias, &name.name) {
					QualifiedLookup::Found(id) => Some(id),
					_ => None,
				}
			}
			_ => None,
		}
	}

	fn is_math(&self, id: DefinitionId) -> bool {
		let core = self
			.program
			.module(id.module)
			.is_some_and(|m| m.key == ModuleKey::Std(StdModule::Core));
		core && self
			.program
			.definition(id)
			.is_some_and(|d| MathFunction::from_name(&d.name.name).is_some())
	}

	/// Returns `true` if `expr` computes a tensor (spec §6.1).
	fn is_tensor(&self, expr: &Expr) -> bool {
		match &expr.kind {
			ExprKind::Name(name) => self.tensors.contains(name),
			ExprKind::Paren(inner) | ExprKind::Transpose(inner) => self.is_tensor(inner),
			ExprKind::Unary { operand, .. } => self.is_tensor(operand),
			ExprKind::Binary { lhs, rhs, .. } => self.is_tensor(lhs) || self.is_tensor(rhs),
			ExprKind::Juxtapose { operand, .. } => self.is_tensor(operand),
			ExprKind::Index { base, .. } => self.is_tensor(base),
			ExprKind::Call { callee, args } => match self.resolve(callee) {
				Some(id) if !self.is_math(id) => true,
				_ => args.items.iter().any(|arg| match arg {
					Arg::Positional(e) | Arg::Named { value: e, .. } => self.is_tensor(e),
				}),
			},
			_ => false,
		}
	}

	fn require(&mut self, name: &str, value: ValueId) -> bool {
		match self.required.get(name) {
			Some(&known) => known == value,
			None => {
				self.required.insert(name.to_owned(), value);
				true
			}
		}
	}

	/// The node of this body that computes `value` as its only output: its producer, or the layer
	/// node of this body around it.
	fn producer(&self, value: ValueId) -> Option<NodeId> {
		let Producer::Node { mut node, .. } = self.graph.value(value)?.producer else {
			return None;
		};
		for _ in 0..=self.graph.nodes.len() {
			let found = self.graph.node(node)?;
			if found.parent == self.body {
				return (found.outputs.as_slice() == [value]).then_some(node);
			}
			node = found.parent?;
		}
		None
	}

	/// The op or layer node of this body that computes `value` with the definition `id`.
	fn call_node(&mut self, value: ValueId, id: DefinitionId) -> Option<NodeId> {
		let node = self.producer(value)?;
		let called = match &self.graph.node(node)?.kind {
			NodeKind::Op { definition, .. } | NodeKind::Layer { definition, .. } => *definition,
			_ => return None,
		};
		if called != id || self.nodes.contains(&node) {
			return None;
		}
		self.nodes.insert(node);
		Some(node)
	}

	fn core_node(&mut self, value: ValueId, name: &str) -> Option<NodeId> {
		let id = self.program.std_definition(StdModule::Core, name)?;
		self.call_node(value, id)
	}

	fn single_input(&self, node: NodeId, name: &str) -> Option<ValueId> {
		match input_values(self.graph, node, name).as_slice() {
			[Some(value)] => Some(*value),
			_ => None,
		}
	}

	/// A static operand: a constant node of this body (spec §8.5).
	fn match_static(&mut self, expr: &Expr, value: ValueId) -> bool {
		let Some(node) = self.producer(value) else { return false };
		let Some(NodeKind::Const { value: constant }) = self.graph.node(node).map(|n| &n.kind)
		else {
			return false;
		};
		if !self.nodes.insert(node) {
			return false;
		}
		self.solver.unify(expr, constant)
	}

	fn match_expr(&mut self, expr: &Expr, value: ValueId, depth: usize) -> bool {
		if depth > MAX_DEPTH {
			return false;
		}
		let depth = depth + 1;
		if !self.is_tensor(expr) {
			return self.match_static(expr, value);
		}
		match &expr.kind {
			ExprKind::Paren(inner) => self.match_expr(inner, value, depth),
			ExprKind::Name(name) => self.require(name, value),
			ExprKind::Binary { op, lhs, rhs } => {
				let name = operator_op(*op, !self.is_tensor(lhs), !self.is_tensor(rhs));
				self.match_operands(name, &[("a", lhs), ("b", rhs)], value, depth)
			}
			ExprKind::Juxtapose { coefficient, operand } => {
				self.match_operands("Mul", &[("a", coefficient), ("b", operand)], value, depth)
			}
			ExprKind::Unary { op, operand } => {
				let name = match op {
					UnaryOp::Neg => "Neg",
					UnaryOp::Not => "Not",
					UnaryOp::Sqrt => "sqrt",
					UnaryOp::Plus => return self.match_expr(operand, value, depth),
				};
				self.match_operands(name, &[("x", operand)], value, depth)
			}
			ExprKind::Transpose(inner) => {
				self.match_operands("Transpose", &[("x", inner)], value, depth)
			}
			ExprKind::Call { callee, args } => self.match_call(callee, args, value, depth),
			ExprKind::Index { base, indices } => self.match_index(base, indices, value, depth),
			_ => false,
		}
	}

	/// An operator: the node of the core op `name` with the operands as its inputs.
	fn match_operands(
		&mut self,
		name: &str,
		operands: &[(&str, &Expr)],
		value: ValueId,
		depth: usize,
	) -> bool {
		let Some(node) = self.core_node(value, name) else { return false };
		for (input, operand) in operands {
			let Some(actual) = self.single_input(node, input) else { return false };
			if !self.match_expr(operand, actual, depth) {
				return false;
			}
		}
		true
	}

	fn match_call(&mut self, callee: &Expr, args: &Args, value: ValueId, depth: usize) -> bool {
		let Some(id) = self.resolve(callee) else {
			return match &callee.kind {
				ExprKind::Name(name) if name == crate::rearrange::NAME => {
					self.match_rearrange(args, value, depth)
				}
				_ => false,
			};
		};
		let program = self.program;
		let Some(definition) = program.definition(id) else { return false };
		if definition.signature.inputs.iter().any(|input| input.variadic) {
			return false;
		}
		let Some(node) = self.call_node(value, id) else { return false };
		// spec §9.1: positional arguments go to the tensor inputs, then to the hyper-parameters
		let inputs: Vec<&str> =
			definition.signature.inputs.iter().map(|input| input.name.name.as_str()).collect();
		let hparams: Vec<&str> =
			definition.signature.hparams.iter().map(|h| h.name.name.as_str()).collect();
		let mut given: BTreeMap<&str, &Expr> = BTreeMap::new();
		let mut position = 0;
		for arg in &args.items {
			match arg {
				Arg::Positional(expr) => {
					if matches!(expr.kind, ExprKind::Splat(_)) {
						return false;
					}
					let Some(slot) = inputs.iter().chain(&hparams).nth(position) else {
						return false;
					};
					given.insert(slot, expr);
					position += 1;
				}
				Arg::Named { name, value, .. } => {
					given.insert(name.name.as_str(), value);
				}
			}
		}
		for input in &inputs {
			let actual = input_values(self.graph, node, input);
			let ok = match (given.get(input), actual.as_slice()) {
				(None, [] | [None]) => true,
				(Some(expr), [] | [None]) => matches!(expr.kind, ExprKind::Nothing),
				(Some(expr), [Some(single)]) => self.match_expr(expr, *single, depth),
				_ => false,
			};
			if !ok {
				return false;
			}
		}
		let actual_hparams = match self.graph.node(node).map(|n| &n.kind) {
			Some(NodeKind::Op { hparams, .. } | NodeKind::Layer { hparams, .. }) => hparams,
			_ => return false,
		};
		for hparam in &hparams {
			let Some(expr) = given.get(hparam) else { continue };
			let Some((_, actual)) = actual_hparams.iter().find(|(name, _)| name == hparam) else {
				return false;
			};
			if !self.solver.unify(expr, actual) {
				return false;
			}
		}
		true
	}

	/// `Rearrange(x, from, to)` (spec §7.5): a node with patterns of the same structure; the names
	/// of the rule unify with the sizes of the axes they meet.
	fn match_rearrange(&mut self, args: &Args, value: ValueId, depth: usize) -> bool {
		let [Arg::Positional(x), Arg::Positional(from), Arg::Positional(to)] =
			args.items.as_slice()
		else {
			return false;
		};
		let Ok(patterns) = crate::rearrange::Patterns::parse(from, to) else { return false };
		let Some(node) = self.producer(value) else { return false };
		let Some(NodeKind::Rearrange { from: actual_from, to: actual_to }) =
			self.graph.node(node).map(|n| &n.kind)
		else {
			return false;
		};
		if patterns.from.len() != actual_from.len() || patterns.to.len() != actual_to.len() {
			return false;
		}
		if !self.nodes.insert(node) {
			return false;
		}
		// the names of the rule and of the node of the same axes
		let mut names: BTreeMap<&str, &str> = BTreeMap::new();
		for (dim, actual) in patterns.from.iter().zip(actual_from) {
			let ok = match (dim, actual) {
				(PatternDim::Axis(ident), SizedDim::Axis { name, size }) => {
					names.insert(&ident.name, name);
					self.unify_name(&ident.name, ident.span, size)
				}
				(PatternDim::Group { axes, .. }, SizedDim::Group(sizes)) => {
					axes.len() == sizes.len()
						&& axes.iter().zip(sizes).all(|(ident, (name, size))| {
							names.insert(&ident.name, name);
							self.unify_name(&ident.name, ident.span, size)
						})
				}
				(PatternDim::One(_), SizedDim::One) => true,
				(PatternDim::Splat(ident), SizedDim::Splat { name, .. }) => {
					names.insert(&ident.name, name);
					true
				}
				_ => false,
			};
			if !ok {
				return false;
			}
		}
		let same =
			|ident: &crate::ast::Ident, name: &str| names.get(ident.name.as_str()) == Some(&name);
		let same_to = patterns.to.iter().zip(actual_to).all(|(dim, actual)| match (dim, actual) {
			(PatternDim::Axis(ident), SizedDim::Axis { name, .. }) => same(ident, name),
			(PatternDim::Group { axes, .. }, SizedDim::Group(sizes)) => {
				axes.len() == sizes.len()
					&& axes.iter().zip(sizes).all(|(ident, (name, _))| same(ident, name))
			}
			(PatternDim::One(_), SizedDim::One) => true,
			(PatternDim::Splat(ident), SizedDim::Splat { name, .. }) => same(ident, name),
			_ => false,
		});
		if !same_to {
			return false;
		}
		let Some(input) =
			self.graph.node(node).and_then(|n| n.inputs.first()).and_then(|input| input.value)
		else {
			return false;
		};
		self.match_expr(x, input, depth)
	}

	/// Unifies a name of a pattern with the size of the axis it meets; the other names of the rule
	/// are checked when the rule is elaborated for the match.
	fn unify_name(&mut self, name: &str, span: crate::source::Span, size: &Int) -> bool {
		if !self.solver.solves(name) {
			return true;
		}
		let expr = Expr { kind: ExprKind::Name(name.to_owned()), span };
		self.solver.unify(&expr, &Value::Int(size.clone()))
	}

	fn match_index(
		&mut self,
		base: &Expr,
		indices: &[Index],
		value: ValueId,
		depth: usize,
	) -> bool {
		let Some(node) = self.producer(value) else { return false };
		let Some(NodeKind::Index { indices: actual }) = self.graph.node(node).map(|n| &n.kind)
		else {
			return false;
		};
		if !self.nodes.insert(node) {
			return false;
		}
		let mut pattern: Vec<&Index> = indices.iter().collect();
		let mut actual: Vec<&TensorIndex> = actual.iter().collect();
		while matches!(pattern.last(), Some(Index::Full(_))) {
			pattern.pop();
		}
		while matches!(actual.last(), Some(TensorIndex::Full)) {
			actual.pop();
		}
		if pattern.len() != actual.len() {
			return false;
		}
		for (index, actual) in pattern.iter().zip(actual) {
			let ok = match (index, actual) {
				(Index::Full(_), TensorIndex::Full) | (Index::Rest(_), TensorIndex::Rest) => true,
				(
					Index::Expr(Expr { kind: ExprKind::Range { start, step, stop }, .. }),
					TensorIndex::Slice { range, to_end },
				) => {
					let step_ok = match step {
						Some(step) => self.solver.unify(step, &Value::Int(range.step.clone())),
						None => range.step == Int::Concrete(1),
					};
					let stop_ok = match &stop.kind {
						ExprKind::End => *to_end,
						_ => self.solver.unify(stop, &Value::Int(range.stop.clone())),
					};
					step_ok && stop_ok && self.solver.unify(start, &Value::Int(range.start.clone()))
				}
				(Index::Expr(expr), TensorIndex::Single(single)) => self.solver.unify(expr, single),
				_ => false,
			};
			if !ok {
				return false;
			}
		}
		let Some(input) =
			self.graph.node(node).and_then(|n| n.inputs.first()).and_then(|input| input.value)
		else {
			return false;
		};
		self.match_expr(base, input, depth)
	}

	fn match_stmts(&mut self, stmts: &[Stmt]) -> bool {
		stmts.iter().rev().all(|stmt| self.match_stmt(stmt))
	}

	fn match_stmt(&mut self, stmt: &Stmt) -> bool {
		match &stmt.kind {
			StmtKind::Doc(_)
			| StmtKind::Let { .. }
			| StmtKind::Assert { .. }
			| StmtKind::ShapeDecl { .. }
			| StmtKind::OutputShapes { .. } => true,
			StmtKind::Param { kind, name, shape } => {
				// an unused parameter needs no node
				let Some(value) = self.required.remove(&name.name) else { return true };
				let Some(node) = self.producer(value) else { return false };
				let Some(NodeKind::Param { kind: actual, .. }) =
					self.graph.node(node).map(|n| &n.kind)
				else {
					return false;
				};
				if actual != kind {
					return false;
				}
				if let Some(shape) = shape {
					let actual = self.shape_of(value);
					if !unify_shape(&mut self.solver, shape, &actual) {
						return false;
					}
				}
				self.params.insert(name.name.clone(), (value, *kind));
				true
			}
			StmtKind::Assign { targets, shape, value: AstValue::Expr(expr) } => {
				let [target] = targets.names.as_slice() else { return false };
				let name = &target.name;
				let value = match self.required.remove(name) {
					Some(value) => value,
					None if self.output_names.contains(name)
						&& !self.outputs.contains_key(name) =>
					{
						return self.match_free_output(name, expr);
					}
					// a binding nothing after it reads
					None => return true,
				};
				if self.output_names.contains(name) && !self.outputs.contains_key(name) {
					self.outputs.insert(name.clone(), value);
				}
				if let Some(shape) = shape {
					let actual = self.shape_of(value);
					if !unify_shape(&mut self.solver, shape, &actual) {
						return false;
					}
				}
				self.match_expr(expr, value, 0)
			}
			StmtKind::If(conditional) => {
				// every lane with the conditions that select it
				let mut lanes: Lanes<'_> = Vec::new();
				let mut negated: Vec<(&Expr, bool)> = Vec::new();
				let mut current = Some(conditional);
				while let Some(branch) = current {
					let mut conditions = negated.clone();
					conditions.push((&branch.condition, true));
					lanes.push((conditions, &branch.then_body.stmts));
					negated.push((&branch.condition, false));
					current = match &branch.else_branch {
						Some(Else::Block(block)) => {
							lanes.push((negated.clone(), &block.stmts));
							None
						}
						Some(Else::Chain(chain)) => Some(chain),
						None => {
							lanes.push((negated.clone(), &[]));
							None
						}
					};
				}
				for (conditions, stmts) in lanes {
					let mut attempt = self.clone();
					let selected = conditions.iter().all(|(condition, flag)| {
						attempt.solver.unify(condition, &Value::Bool(Some(*flag)))
					});
					if selected && attempt.match_stmts(stmts) {
						*self = attempt;
						return true;
					}
				}
				false
			}
			_ => false,
		}
	}

	/// The last binding of an output that is not the first one: its value is searched among the
	/// values of the body, from the last node to the first.
	fn match_free_output(&mut self, name: &str, expr: &Expr) -> bool {
		let candidates: Vec<ValueId> = self
			.graph
			.children(self.body)
			.iter()
			.rev()
			.filter(|node| !self.nodes.contains(node))
			.filter_map(|&node| self.graph.node(node)?.outputs.first().copied())
			.collect();
		for candidate in candidates {
			if self.outputs.values().any(|&known| known == candidate) {
				continue;
			}
			let mut attempt = self.clone();
			attempt.outputs.insert(name.to_owned(), candidate);
			if attempt.match_expr(expr, candidate, 0) {
				*self = attempt;
				return true;
			}
		}
		false
	}

	fn shape_of(&self, value: ValueId) -> ShapeValue {
		self.graph.value(value).map_or_else(ShapeValue::unknown, |info| info.shape.clone())
	}
}

/// Unifies a declared shape with an actual one; dims of `X...` are skipped, the dims around it
/// align with the start and the end.
fn unify_shape(solver: &mut Solver<'_>, declared: &Shape, actual: &ShapeValue) -> bool {
	let Some(dims) = actual.dims() else { return true };
	let split = declared.dims.iter().position(|d| matches!(d, Dim::Variadic(_) | Dim::Any(_)));
	let pairs: Vec<(&Dim, &Int)> = match split {
		None if declared.dims.len() != dims.len() => return false,
		None => declared.dims.iter().zip(dims).collect(),
		Some(at) => {
			let tail = declared.dims.get(at + 1..).unwrap_or_default();
			let Some(tail_start) = dims.len().checked_sub(tail.len()) else { return false };
			if at > tail_start {
				return false;
			}
			let head = declared.dims.get(..at).unwrap_or_default();
			let mut pairs: Vec<(&Dim, &Int)> = head.iter().zip(dims).collect();
			pairs.extend(tail.iter().zip(dims.get(tail_start..).unwrap_or_default()));
			pairs
		}
	};
	pairs.into_iter().all(|(dim, actual)| match dim {
		Dim::Expr(expr) if !actual.is_unknown() => solver.unify(expr, &Value::Int(actual.clone())),
		_ => true,
	})
}

fn has_layer_value(value: &Value) -> bool {
	match value {
		Value::Layer(_) => true,
		Value::Tuple(items) => items.iter().any(has_layer_value),
		_ => false,
	}
}

/// Matches the body of the rule `rule` backwards from `anchor`, a value of the graph body
/// `body`; returns what the match found with the solved hyper-parameters, or `None`.
pub(super) fn match_rule(
	program: &Program,
	rule: DefinitionId,
	definition: &Definition,
	graph: &Graph,
	body: Option<NodeId>,
	anchor: ValueId,
) -> Option<Found> {
	let statements = &definition.body.as_ref()?.stmts;
	let mut tensors: BTreeSet<String> =
		definition.signature.inputs.iter().map(|i| i.name.name.clone()).collect();
	tensor_names(statements, &mut tensors);
	let output_names: Vec<String> =
		definition.signature.outputs.iter().map(|o| o.name.name.clone()).collect();
	let first = output_names.first()?.clone();
	let mut matcher = Matcher {
		program,
		module: rule.module,
		graph,
		body,
		solver: Solver::new(program, rule.module, definition).for_graph_values(),
		required: BTreeMap::new(),
		params: BTreeMap::new(),
		outputs: BTreeMap::new(),
		nodes: BTreeSet::new(),
		tensors,
		output_names: output_names.clone(),
	};
	matcher.required.insert(first, anchor);
	if !matcher.match_stmts(statements) {
		return None;
	}
	let input_names: BTreeSet<&str> =
		definition.signature.inputs.iter().map(|i| i.name.name.as_str()).collect();
	if matcher.required.keys().any(|name| !input_names.contains(name.as_str())) {
		return None;
	}
	if output_names.iter().any(|name| !matcher.outputs.contains_key(name)) {
		return None;
	}
	let inputs = std::mem::take(&mut matcher.required);
	for input in &definition.signature.inputs {
		match (&input.shape, inputs.get(&input.name.name)) {
			(Some(shape), Some(&value)) => {
				let actual = matcher.shape_of(value);
				if !unify_shape(&mut matcher.solver, shape, &actual) {
					return None;
				}
			}
			// an input the match does not read must be optional
			(_, None) if !input.optional => return None,
			_ => {}
		}
	}
	for output in &definition.signature.outputs {
		if let (Some(shape), Some(&value)) = (&output.shape, matcher.outputs.get(&output.name.name))
		{
			let actual = matcher.shape_of(value);
			if !unify_shape(&mut matcher.solver, shape, &actual) {
				return None;
			}
		}
	}
	let defaults: BTreeMap<&str, bool> = definition
		.signature
		.hparams
		.iter()
		.map(|h| (h.name.name.as_str(), h.default.is_some()))
		.collect();
	let solved = matcher.solver.clone().finish(&defaults)?;
	// the values for the elaboration of the rule (solved, else the default) and those of the new
	// node. Layer values (spec §9.3) refer to the layer values of the graph, not of the
	// elaborated rule: the elaboration gives these hyper-parameters their defaults, and the
	// comparison checks them against the graph.
	let mut given: Vec<(String, Value)> = Vec::with_capacity(definition.signature.hparams.len());
	let mut hparams: Vec<(String, Value)> = Vec::with_capacity(definition.signature.hparams.len());
	for hparam in &definition.signature.hparams {
		let name = &hparam.name.name;
		match solved.iter().find(|(solved, _)| solved == name).map(|(_, value)| value) {
			Some(value) if has_layer_value(value) => {
				hparam.default.as_ref()?;
				hparams.push((name.clone(), value.clone()));
			}
			Some(value) => {
				given.push((name.clone(), value.clone()));
				hparams.push((name.clone(), value.clone()));
			}
			None => {
				let default = hparam.default.as_ref()?;
				// a default the static evaluator cannot give (a layer value) is left to the
				// elaboration
				if let Ok(value) = crate::interop::evaluate(program, rule.module, &given, default) {
					given.push((name.clone(), value.clone()));
					hparams.push((name.clone(), value));
				}
			}
		}
	}
	Some(Found {
		inputs,
		params: matcher.params,
		outputs: matcher.outputs,
		nodes: matcher.nodes,
		given,
		hparams,
	})
}
