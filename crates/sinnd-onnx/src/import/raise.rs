//! Raising (interop §5.3): a subgraph that equals the elaborated decomposition of a std op
//! (interop §4.4) is replaced by a call of the op, marked `@note("raised")`. The decomposition
//! layers of `std/decomp/` are the patterns; no pattern is written in Rust.
//!
//! A layer body is matched backwards from an anchor node, the producer of the layer's first
//! output: every statement binds its target to the value the statements after it need, so
//! rebinding chains (`y = x * weight`, `y = y .+ bias`) resolve on their own; static `if`s try
//! each branch. Operators and calls must meet std op nodes of the same op, static operands and
//! arguments are unified with the literals and hyper-parameters of the nodes ([`super::solve`]).
//! The match only proposes: the layer is then elaborated with the solved hyper-parameters and
//! the input shapes, and its graph must equal the matched nodes node by node, with no inner value
//! used outside them. An `axis` the match leaves open is found by comparing with every axis.
//! Anchors are tried from the last node to the first, so a larger pattern takes its nodes before a
//! smaller one inside it; passes repeat until nothing changes, so a pattern that calls a raised op
//! (`ScaledDotProductAttention` calls `CausalMask`) matches in a later pass.

use super::Importer;
use super::catalog::{Mapped, Use, std_module};
use super::ir::{Body, Kind, Node, Origin, ValueIx};
use sinnd::ast::{
	Arg, BinaryOp, Definition, Dim, Else, Expr, ExprKind, Index, ParamKind, Stmt, StmtKind,
	UnaryOp, Value as AstValue,
};
use sinnd::diag::Diagnostics;
use sinnd::elaborate::{LayerInput, elaborate_layer};
use sinnd::graph::{Graph, NodeKind, Producer, ValueId};
use sinnd::modules::{
	DefinitionId, Lookup, ModuleId, ModuleKey, Program, QualifiedLookup, StdModule,
};
use sinnd::semantics::Semantics;
use sinnd::solve::{Solver, loose_eq};
use sinnd::statics::{Int, MathFunction, ShapeValue, TensorIndex, Value};
use std::collections::{BTreeMap, BTreeSet};

/// Most passes over a body.
const MAX_PASSES: usize = 8;

/// Deepest expression nesting the matcher follows.
const MAX_DEPTH: usize = 64;

/// The decomposition programs with their layers, largest first.
pub(crate) struct Decompositions {
	units: Vec<(Program, Semantics, StdModule, Vec<DefinitionId>)>,
}

fn statement_count(stmts: &[Stmt]) -> usize {
	stmts
		.iter()
		.map(|stmt| match &stmt.kind {
			StmtKind::If(conditional) => {
				1 + statement_count(&conditional.then_body.stmts)
					+ match &conditional.else_branch {
						Some(Else::Block(block)) => statement_count(&block.stmts),
						_ => 0,
					}
			}
			_ => 1,
		})
		.sum()
}

impl Decompositions {
	fn load(map: &mut sinnd::source::SourceMap) -> Decompositions {
		let mut units = Vec::new();
		for file in sinnd::modules::STD_DECOMPOSITIONS {
			let mut diagnostics = Diagnostics::new();
			let program = sinnd::modules::load_decomposition(file, map, &mut diagnostics);
			let semantics = sinnd::semantics::check_program(&program, &mut diagnostics);
			if diagnostics.has_errors() {
				continue;
			}
			let module =
				if file.file_name.contains("core") { StdModule::Core } else { StdModule::Nn };
			let mut layers: Vec<DefinitionId> = program
				.definition_ids()
				.filter(|id| id.module == program.root())
				.filter(|id| program.definition(*id).is_some_and(|d| d.body.is_some()))
				.collect();
			layers.sort_by_key(|id| {
				let size = program
					.definition(*id)
					.and_then(|d| d.body.as_ref())
					.map_or(0, |b| statement_count(&b.stmts));
				std::cmp::Reverse(size)
			});
			units.push((program, semantics, module, layers));
		}
		Decompositions { units }
	}
}

/// The lanes of a static `if`: the conditions that select a lane, and its statements.
type Lanes<'s> = Vec<(Vec<(&'s Expr, bool)>, &'s [Stmt])>;

/// The state of matching one layer body.
#[derive(Clone)]
struct Matcher<'a> {
	program: &'a Program,
	module: ModuleId,
	body: &'a Body,
	solver: Solver<'a>,
	/// The value each name must have where the statements processed so far read it.
	required: BTreeMap<String, ValueIx>,
	params: BTreeMap<String, (ValueIx, ParamKind)>,
	outputs: BTreeMap<String, ValueIx>,
	/// Optional inputs the matched nodes do not have.
	absent: BTreeSet<String>,
	nodes: BTreeSet<usize>,
	tensors: BTreeSet<String>,
	output_names: Vec<String>,
}

fn assigned_names(stmts: &[Stmt], names: &mut BTreeSet<String>) {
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
					assigned_names(&branch.then_body.stmts, names);
					current = match &branch.else_branch {
						Some(Else::Block(block)) => {
							assigned_names(&block.stmts, names);
							None
						}
						Some(Else::Chain(chain)) => Some(chain),
						None => None,
					};
				}
			}
			StmtKind::Group { body, .. } => assigned_names(&body.stmts, names),
			_ => {}
		}
	}
}

/// The core op of an operator (spec §8.5), by the kinds of its operands.
fn operator_op(op: BinaryOp, static_a: bool, static_b: bool) -> Option<&'static str> {
	Some(match op {
		BinaryOp::Add | BinaryOp::DotAdd => "Add",
		BinaryOp::Sub | BinaryOp::DotSub => "Sub",
		BinaryOp::Mul if !static_a && !static_b => "MatMul",
		BinaryOp::Mul | BinaryOp::DotMul(_) => "Mul",
		BinaryOp::Div | BinaryOp::DotDiv => "Div",
		BinaryOp::DotPow => "Pow",
		BinaryOp::DotEq => "Equal",
		BinaryOp::DotNotEq(_) => "NotEqual",
		BinaryOp::DotLess => "Less",
		BinaryOp::DotLessEq(_) => "LessEqual",
		BinaryOp::DotGreater => "Greater",
		BinaryOp::DotGreaterEq(_) => "GreaterEqual",
		BinaryOp::DotAnd => "And",
		BinaryOp::DotOr => "Or",
		_ => return None,
	})
}

/// The value of an ONNX `Constant` node's output, of any rank.
fn constant_value(body: &Body, value: ValueIx) -> Option<Value> {
	let data = body.value(value)?;
	let Origin::Node { node, output: 0 } = data.origin else { return None };
	if body.nodes.get(node)?.op_type != "Constant" {
		return None;
	}
	data.folded.as_ref()?.to_value()
}

fn literal_value(body: &Body, value: ValueIx) -> Option<Value> {
	let data = body.value(value)?;
	if !super::build::is_literal(data) {
		return None;
	}
	data.folded.as_ref()?.to_value()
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

	fn require(&mut self, name: &str, value: ValueIx) -> bool {
		match self.required.get(name) {
			Some(&known) => known == value,
			None => {
				self.required.insert(name.to_owned(), value);
				true
			}
		}
	}

	/// The std op node computing `value` (its output `output`), if it is the op `module.name`.
	fn std_node(
		&mut self,
		value: ValueIx,
		module: StdModule,
		name: &str,
	) -> Option<(&'a Node, &'a Mapped)> {
		let body = self.body;
		let value = through_casts(body, value, &mut self.nodes);
		let Origin::Node { node, output: 0 } = body.value(value)?.origin else { return None };
		let found = body.nodes.get(node)?;
		let Kind::Std(mapped) = &found.kind else { return None };
		if mapped.module != module
			|| mapped.name != name
			|| found.outputs.len() > 1 && mapped.outputs.len() > 1
		{
			return None;
		}
		self.nodes.insert(node);
		Some((found, mapped))
	}

	/// The node inputs of tensor input `name`.
	fn tensor_inputs(node: &Node, mapped: &Mapped, name: &str) -> Vec<ValueIx> {
		mapped
			.uses
			.iter()
			.enumerate()
			.filter(|(_, used)| matches!(used, Use::Tensor(n) if n == name))
			.filter_map(|(position, _)| node.inputs.get(position).copied().flatten())
			.collect()
	}

	fn match_static(&mut self, expr: &Expr, value: ValueIx) -> bool {
		match literal_value(self.body, value) {
			Some(literal) => self.solver.unify(expr, &literal),
			None => false,
		}
	}

	fn match_expr(&mut self, expr: &Expr, value: ValueIx, depth: usize) -> bool {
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
				let (static_a, static_b) = (!self.is_tensor(lhs), !self.is_tensor(rhs));
				let Some(name) = operator_op(*op, static_a, static_b) else { return false };
				let Some((node, mapped)) = self.std_node(value, StdModule::Core, name) else {
					return false;
				};
				let (Some(a), Some(b)) = (
					Self::tensor_inputs(node, mapped, "a").first().copied(),
					Self::tensor_inputs(node, mapped, "b").first().copied(),
				) else {
					return false;
				};
				// static operands first, as in `match_call`
				if static_b {
					return self.match_expr(rhs, b, depth) && self.match_expr(lhs, a, depth);
				}
				self.match_expr(lhs, a, depth) && self.match_expr(rhs, b, depth)
			}
			ExprKind::Juxtapose { coefficient, operand } => {
				let Some((node, mapped)) = self.std_node(value, StdModule::Core, "Mul") else {
					return false;
				};
				let (Some(a), Some(b)) = (
					Self::tensor_inputs(node, mapped, "a").first().copied(),
					Self::tensor_inputs(node, mapped, "b").first().copied(),
				) else {
					return false;
				};
				self.match_expr(coefficient, a, depth) && self.match_expr(operand, b, depth)
			}
			ExprKind::Unary { op, operand } => {
				let name = match op {
					UnaryOp::Neg => "Neg",
					UnaryOp::Not => "Not",
					UnaryOp::Sqrt => "sqrt",
					UnaryOp::Plus => return self.match_expr(operand, value, depth),
				};
				let Some((node, mapped)) = self.std_node(value, StdModule::Core, name) else {
					return false;
				};
				let Some(input) = Self::tensor_inputs(node, mapped, "x").first().copied() else {
					return false;
				};
				self.match_expr(operand, input, depth)
			}
			ExprKind::Transpose(inner) => {
				let Some((node, mapped)) = self.std_node(value, StdModule::Core, "Transpose")
				else {
					return false;
				};
				let Some(input) = Self::tensor_inputs(node, mapped, "x").first().copied() else {
					return false;
				};
				self.match_expr(inner, input, depth)
			}
			ExprKind::Call { callee, args } => self.match_call(callee, args, value, depth),
			ExprKind::Index { base, indices } => self.match_index(base, indices, value, depth),
			_ => false,
		}
	}

	fn match_call(
		&mut self,
		callee: &Expr,
		args: &sinnd::ast::Args,
		value: ValueIx,
		depth: usize,
	) -> bool {
		let Some(id) = self.resolve(callee) else { return false };
		let program = self.program;
		let Some(definition) = program.definition(id) else { return false };
		let Some(ModuleKey::Std(module)) = program.module(id.module).map(|m| m.key.clone()) else {
			return false;
		};
		if is_const(module, definition) {
			return self.match_const(args, value);
		}
		let Some((node, mapped)) = self.std_node(value, module, &definition.name.name) else {
			return false;
		};
		// spec §9.1: positional arguments go to the tensor inputs, then to the hyper-parameters
		let inputs: Vec<&str> = definition
			.signature
			.inputs
			.iter()
			.filter(|input| !input.variadic)
			.map(|input| input.name.name.as_str())
			.collect();
		let variadic = definition.signature.inputs.iter().find(|input| input.variadic);
		let hparams: Vec<&str> =
			definition.signature.hparams.iter().map(|h| h.name.name.as_str()).collect();
		let mut given: BTreeMap<&str, &Expr> = BTreeMap::new();
		let mut elements: Vec<&Expr> = Vec::new();
		let mut position = 0;
		for arg in &args.items {
			match arg {
				Arg::Positional(expr) => {
					if matches!(expr.kind, ExprKind::Splat(_)) {
						return false;
					}
					// spec §5.1: a variadic input takes all further positional arguments
					if variadic.is_some() && position >= inputs.len() {
						elements.push(expr);
						continue;
					}
					let slot = inputs.iter().chain(&hparams).nth(position);
					let Some(slot) = slot else { return false };
					given.insert(slot, expr);
					position += 1;
				}
				Arg::Named { name, value, .. } => {
					given.insert(name.name.as_str(), value);
				}
			}
		}
		// the hyper-parameters first: they bind what static inputs such as `const(slopes)` need
		for hparam in &hparams {
			let Some(expr) = given.get(hparam) else { continue };
			let Some((_, actual)) = mapped.all.iter().find(|(name, _)| name == hparam) else {
				return false;
			};
			if !self.solver.unify(expr, actual) {
				return false;
			}
		}
		if let Some(variadic) = variadic {
			let actual = Self::tensor_inputs(node, mapped, &variadic.name.name);
			if actual.len() != elements.len()
				|| !elements
					.iter()
					.zip(actual)
					.all(|(element, value)| self.match_expr(element, value, depth))
			{
				return false;
			}
		}
		// static inputs next, for the same reason (`Mod(positions, L)` tells `L`)
		let mut inputs = inputs;
		inputs.sort_by_key(|input| given.get(input).is_some_and(|expr| self.is_tensor(expr)));
		for input in &inputs {
			let actual = Self::tensor_inputs(node, mapped, input);
			match (given.get(input), actual.as_slice()) {
				(None, []) => {}
				(Some(expr), []) => match &expr.kind {
					ExprKind::Nothing => {}
					ExprKind::Name(name) if self.tensors.contains(name) => {
						self.absent.insert(name.clone());
					}
					_ => return false,
				},
				(Some(expr), [single]) => {
					if !self.match_expr(expr, *single, depth) {
						return false;
					}
				}
				_ => return false,
			}
		}
		true
	}

	/// `const(v)` against an imported ONNX `Constant`: `v` unifies with its folded value.
	fn match_const(&mut self, args: &sinnd::ast::Args, value: ValueIx) -> bool {
		let Some(literal) = constant_value(self.body, value) else { return false };
		let expr = match args.items.as_slice() {
			[Arg::Positional(expr)] => expr,
			[Arg::Named { name, value, .. }] if name.name == "value" => value,
			_ => return false,
		};
		self.solver.unify(expr, &literal)
	}

	fn match_index(
		&mut self,
		base: &Expr,
		indices: &[Index],
		value: ValueIx,
		depth: usize,
	) -> bool {
		let body = self.body;
		let Some(Origin::Node { node, output: 0 }) = body.value(value).map(|d| d.origin.clone())
		else {
			return false;
		};
		let Some(found) = body.nodes.get(node) else { return false };
		let Kind::Index(actual) = &found.kind else { return false };
		self.nodes.insert(node);
		let mut pattern: Vec<&Index> = indices.iter().collect();
		while matches!(pattern.last(), Some(Index::Full(_))) {
			pattern.pop();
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
		let Some(input) = found.inputs.first().copied().flatten() else { return false };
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
				let Some(value) = self.required.remove(&name.name) else { return false };
				if let (Some(shape), Some(dims)) = (
					shape,
					self.body.value(value).and_then(|d| d.shape.dims().map(<[Int]>::to_vec)),
				) {
					if shape.dims.len() != dims.len() {
						return false;
					}
					for (dim, actual) in shape.dims.iter().zip(&dims) {
						if let Dim::Expr(expr) = dim
							&& !actual.is_unknown()
							&& !self.solver.unify(expr, &Value::Int(actual.clone()))
						{
							return false;
						}
					}
				}
				self.params.insert(name.name.clone(), (value, *kind));
				true
			}
			StmtKind::Assign { targets, shape: None, value: AstValue::Expr(expr) } => {
				let [target] = targets.names.as_slice() else { return false };
				let name = &target.name;
				let Some(value) = self.required.remove(name) else { return false };
				if self.output_names.contains(name) && !self.outputs.contains_key(name) {
					self.outputs.insert(name.clone(), value);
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
			StmtKind::Group { body, .. } => self.match_stmts(&body.stmts),
			_ => false,
		}
	}
}

/// Unifies a declared shape with an actual one; dims of `X...` are skipped, the dims around it
/// align with the start and the end.
fn unify_shape(solver: &mut Solver<'_>, declared: &sinnd::ast::Shape, actual: &ShapeValue) -> bool {
	let Some(dims) = actual.dims() else { return true };
	let split = declared.dims.iter().position(|d| matches!(d, Dim::Variadic(_) | Dim::Any(_)));
	let pairs: Vec<(&Dim, &Int)> = match split {
		None if declared.dims.len() != dims.len() => return false,
		None => declared.dims.iter().zip(dims).collect(),
		Some(at) => {
			let tail = &declared.dims[at + 1..];
			if at + tail.len() > dims.len() {
				return false;
			}
			let mut pairs: Vec<(&Dim, &Int)> = declared.dims[..at].iter().zip(dims).collect();
			pairs.extend(tail.iter().zip(&dims[dims.len() - tail.len()..]));
			pairs
		}
	};
	pairs.into_iter().all(|(dim, actual)| match dim {
		Dim::Expr(expr) if !actual.is_unknown() => solver.unify(expr, &Value::Int(actual.clone())),
		_ => true,
	})
}

/// Compares the elaborated decomposition with the matched nodes.
struct Comparison<'a> {
	graph: &'a Graph,
	program: &'a Program,
	body: &'a Body,
	inputs: &'a BTreeMap<String, ValueIx>,
	params: &'a BTreeMap<String, (ValueIx, ParamKind)>,
	memo: BTreeMap<ValueId, ValueIx>,
	visited: BTreeSet<usize>,
}

impl Comparison<'_> {
	fn same(&mut self, ours: ValueId, theirs: ValueIx, depth: usize) -> bool {
		if depth > MAX_DEPTH {
			return false;
		}
		if let Some(&known) = self.memo.get(&ours) {
			return known == theirs;
		}
		self.memo.insert(ours, theirs);
		let Some(Producer::Node { node, output }) = self.graph.value(ours).map(|v| v.producer)
		else {
			return false;
		};
		let Some(node) = self.graph.node(node) else { return false };
		match &node.kind {
			NodeKind::Input { name } => self.inputs.get(name) == Some(&theirs),
			NodeKind::Param { name, .. } => self.params.get(name).map(|(v, _)| *v) == Some(theirs),
			NodeKind::Const { value } => {
				literal_value(self.body, theirs).is_some_and(|literal| loose_eq(value, &literal))
			}
			NodeKind::Op { definition, hparams, .. }
				if std_module_of(self.program, *definition).is_some_and(|module| {
					self.program.definition(*definition).is_some_and(|d| is_const(module, d))
				}) =>
			{
				let value = hparams.iter().find(|(name, _)| name == "value").map(|(_, v)| v);
				match (value, constant_value(self.body, theirs)) {
					(Some(value), Some(literal)) => loose_eq(value, &literal),
					_ => false,
				}
			}
			NodeKind::Op { definition, hparams, .. } => {
				let theirs = through_casts(self.body, theirs, &mut self.visited);
				let Some(Origin::Node { node: index, output: their_output }) =
					self.body.value(theirs).map(|d| d.origin.clone())
				else {
					return false;
				};
				let Some(found) = self.body.nodes.get(index) else { return false };
				let Kind::Std(mapped) = &found.kind else { return false };
				let name = self.program.definition(*definition).map(|d| d.name.name.as_str());
				let module = std_module_of(self.program, *definition);
				if Some(mapped.name.as_str()) != name
					|| Some(mapped.module) != module
					|| output != their_output
				{
					return false;
				}
				for (hparam, value) in hparams {
					let actual = mapped.all.iter().find(|(n, _)| n == hparam).map(|(_, v)| v);
					if !actual.is_some_and(|actual| loose_eq(value, actual)) {
						return false;
					}
				}
				self.visited.insert(index);
				// the inputs by name, element by element
				let mut seen: BTreeMap<&str, usize> = BTreeMap::new();
				for input in &node.inputs {
					let occurrence = seen.entry(input.name.as_str()).or_insert(0);
					let theirs = Matcher::tensor_inputs(found, mapped, &input.name)
						.get(*occurrence)
						.copied();
					*occurrence += 1;
					match (input.value, theirs) {
						(None, None) => {}
						(Some(ours), Some(theirs)) => {
							if !self.same(ours, theirs, depth + 1) {
								return false;
							}
						}
						_ => return false,
					}
				}
				let count = mapped.uses.iter().filter(|u| matches!(u, Use::Tensor(_))).count();
				count == node.inputs.iter().filter(|i| i.value.is_some()).count()
			}
			NodeKind::Index { indices } => {
				let Some(Origin::Node { node: index, .. }) =
					self.body.value(theirs).map(|d| d.origin.clone())
				else {
					return false;
				};
				let Some(found) = self.body.nodes.get(index) else { return false };
				let Kind::Index(actual) = &found.kind else { return false };
				if !same_indices(indices, actual) {
					return false;
				}
				self.visited.insert(index);
				match (
					node.inputs.first().and_then(|i| i.value),
					found.inputs.first().copied().flatten(),
				) {
					(Some(ours), Some(theirs)) => self.same(ours, theirs, depth + 1),
					_ => false,
				}
			}
			_ => false,
		}
	}
}

/// The constructor `const` of `std.core`, exported as an ONNX `Constant` (interop §4.2).
fn is_const(module: StdModule, definition: &Definition) -> bool {
	module == StdModule::Core && definition.name.name == "const"
}

/// interop §2.3: the exporter casts values a decomposition computes where an op needs another
/// element type (`arange` distances times float slopes); without element types such a cast is
/// the identity. Skips the casts that produce `value`, adding their nodes to `nodes`.
fn through_casts(body: &Body, mut value: ValueIx, nodes: &mut BTreeSet<usize>) -> ValueIx {
	for _ in 0..MAX_DEPTH {
		let Some(Origin::Node { node, output: 0 }) = body.value(value).map(|d| &d.origin) else {
			break;
		};
		let Some(found) = body.nodes.get(*node) else { break };
		if found.op_type != "Cast" || found.kind != Kind::Alias {
			break;
		}
		let Some(input) = found.inputs.first().copied().flatten() else { break };
		nodes.insert(*node);
		value = input;
	}
	value
}

fn same_indices(ours: &[TensorIndex], theirs: &[TensorIndex]) -> bool {
	let mut ours: Vec<&TensorIndex> = ours.iter().collect();
	while ours.last() == Some(&&TensorIndex::Full) {
		ours.pop();
	}
	ours.len() == theirs.len()
		&& ours.iter().zip(theirs).all(|(a, b)| match (a, b) {
			(TensorIndex::Single(x), TensorIndex::Single(y)) => loose_eq(x, y),
			(
				TensorIndex::Slice { range: x, to_end: a },
				TensorIndex::Slice { range: y, to_end: b },
			) => x.start == y.start && x.step == y.step && (a == b || x.stop == y.stop),
			(a, b) => **a == *b,
		})
}

fn std_module_of(program: &Program, id: DefinitionId) -> Option<StdModule> {
	match program.module(id.module)?.key {
		ModuleKey::Std(module) => Some(module),
		ModuleKey::File(_) => None,
	}
}

impl Importer<'_> {
	/// Raises the subgraphs of `body` that equal std decompositions.
	pub fn raise(&mut self, body: &mut Body) {
		if self.decompositions.is_none() {
			self.decompositions = Some(Decompositions::load(self.map));
		}
		let Some(decompositions) = self.decompositions.take() else { return };
		for _ in 0..MAX_PASSES {
			let mut changed = false;
			for anchor in (0..body.nodes.len()).rev() {
				let Some(node) = body.nodes.get(anchor) else { continue };
				if !matches!(node.kind, Kind::Std(_) | Kind::Index(_)) {
					continue;
				}
				'layers: for (program, semantics, module, layers) in &decompositions.units {
					for &layer in layers {
						if self.raise_at(body, anchor, program, semantics, *module, layer) {
							changed = true;
							break 'layers;
						}
					}
				}
			}
			if !changed {
				break;
			}
		}
		self.decompositions = Some(decompositions);
	}

	fn raise_at(
		&mut self,
		body: &mut Body,
		anchor: usize,
		program: &Program,
		semantics: &Semantics,
		module: StdModule,
		layer: DefinitionId,
	) -> bool {
		let Some(definition) = program.definition(layer) else { return false };
		let Some(statements) = definition.body.as_ref().map(|b| &b.stmts) else { return false };
		let name = definition.name.name.clone();
		if let Some(Kind::Std(mapped)) = body.nodes.get(anchor).map(|n| &n.kind)
			&& mapped.name == name
		{
			return false;
		}
		let Some(anchor_value) =
			body.nodes.get(anchor).and_then(|n| n.outputs.first().copied().flatten())
		else {
			return false;
		};
		let Some(found) =
			self.match_layer(body, program, layer, definition, statements, anchor_value)
		else {
			return false;
		};
		let MatchResult { inputs, params, outputs, absent, nodes, hparams } = found;
		// the call of the std op, then the decomposition elaborated with its hyper-parameters
		let layer_inputs: Vec<LayerInput> = definition
			.signature
			.inputs
			.iter()
			.map(|input| match inputs.get(&input.name.name) {
				Some(&value) => LayerInput::Tensor(
					body.value(value).map_or_else(ShapeValue::unknown, |d| d.shape.clone()),
				),
				None => LayerInput::Absent,
			})
			.collect();
		if definition.signature.inputs.iter().any(|input| {
			!input.optional
				&& !inputs.contains_key(&input.name.name)
				&& !absent.contains(&input.name.name)
		}) {
			return false;
		}
		if matches!(name.as_str(), "All" | "Any") && !cast_reduction(body, anchor) {
			return false;
		}
		let mut raised = None;
		for hparams in with_open_axis(definition, &layer_inputs, hparams) {
			let Some(mapped) = self.catalog.call(module, &name, &layer_inputs, &hparams) else {
				continue;
			};
			let mut diagnostics = Diagnostics::new();
			let Some(graph) = elaborate_layer(
				program,
				semantics,
				layer,
				&layer_inputs,
				&mapped.all,
				&mut diagnostics,
			) else {
				continue;
			};
			if diagnostics.has_errors() || graph.outputs.len() != definition.signature.outputs.len()
			{
				continue;
			}
			let mut comparison = Comparison {
				graph: &graph,
				program,
				body,
				inputs: &inputs,
				params: &params,
				memo: BTreeMap::new(),
				visited: BTreeSet::new(),
			};
			let output_values: Option<Vec<ValueIx>> = graph
				.outputs
				.iter()
				.map(|(output, value)| {
					let theirs = *outputs.get(output)?;
					comparison.same(*value, theirs, 0).then_some(theirs)
				})
				.collect();
			if let Some(output_values) = output_values
				&& comparison.visited == nodes
			{
				raised = Some((mapped, output_values));
				break;
			}
		}
		let Some((mapped, output_values)) = raised else { return false };
		if !self.exclusive(body, &nodes, &output_values, &params) {
			return false;
		}
		self.rewrite(body, &nodes, &output_values, &inputs, &params, definition, mapped);
		true
	}

	fn match_layer(
		&self,
		body: &Body,
		program: &Program,
		layer: DefinitionId,
		definition: &Definition,
		statements: &[Stmt],
		anchor: ValueIx,
	) -> Option<MatchResult> {
		let mut tensors: BTreeSet<String> =
			definition.signature.inputs.iter().map(|i| i.name.name.clone()).collect();
		assigned_names(statements, &mut tensors);
		let output_names: Vec<String> =
			definition.signature.outputs.iter().map(|o| o.name.name.clone()).collect();
		let mut matcher = Matcher {
			program,
			module: layer.module,
			body,
			solver: Solver::new(program, layer.module, definition),
			required: BTreeMap::new(),
			params: BTreeMap::new(),
			outputs: BTreeMap::new(),
			absent: BTreeSet::new(),
			nodes: BTreeSet::new(),
			tensors,
			output_names: output_names.clone(),
		};
		matcher.required.insert(output_names.first()?.clone(), anchor);
		if !matcher.match_stmts(statements) {
			return None;
		}
		let input_names: BTreeSet<&str> =
			definition.signature.inputs.iter().map(|i| i.name.name.as_str()).collect();
		if matcher.required.keys().any(|name| !input_names.contains(name.as_str())) {
			return None;
		}
		let inputs = std::mem::take(&mut matcher.required);
		for input in &definition.signature.inputs {
			if let (Some(shape), Some(&value)) = (&input.shape, inputs.get(&input.name.name)) {
				let actual =
					body.value(value).map_or_else(ShapeValue::unknown, |d| d.shape.clone());
				if !unify_shape(&mut matcher.solver, shape, &actual) {
					return None;
				}
			}
		}
		for output in &definition.signature.outputs {
			if let (Some(shape), Some(&value)) =
				(&output.shape, matcher.outputs.get(&output.name.name))
			{
				let actual =
					body.value(value).map_or_else(ShapeValue::unknown, |d| d.shape.clone());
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
		let hparams: Vec<(String, Value)> = matcher
			.solver
			.clone()
			.finish(&defaults)?
			.into_iter()
			.filter(|(name, _)| defaults.contains_key(name.as_str()))
			.collect();
		Some(MatchResult {
			inputs,
			params: matcher.params,
			outputs: matcher.outputs,
			absent: matcher.absent,
			nodes: matcher.nodes,
			hparams,
		})
	}

	/// The matched nodes compute nothing else, and the params are free weights only they read.
	fn exclusive(
		&self,
		body: &Body,
		nodes: &BTreeSet<usize>,
		outputs: &[ValueIx],
		params: &BTreeMap<String, (ValueIx, ParamKind)>,
	) -> bool {
		let consumers = body.consumers();
		let inside = |value: ValueIx| {
			!body.outputs.contains(&value)
				&& consumers
					.get(value)
					.is_none_or(|readers| readers.iter().all(|(reader, _)| nodes.contains(reader)))
		};
		for &index in nodes {
			let Some(node) = body.nodes.get(index) else { return false };
			for output in node.outputs.iter().flatten() {
				if !outputs.contains(output) && !inside(*output) {
					return false;
				}
			}
		}
		let mut seen = BTreeSet::new();
		for (value, _) in params.values() {
			let free =
				body.value(*value).is_some_and(|d| d.free && !self.excluded.contains(&d.onnx));
			if !free || !inside(*value) || !seen.insert(*value) {
				return false;
			}
		}
		// the op stands at its last node: no reader of a result may come before it
		let host = outputs
			.iter()
			.filter_map(|v| match body.value(*v).map(|d| &d.origin) {
				Some(Origin::Node { node, .. }) => Some(*node),
				_ => None,
			})
			.max();
		let Some(host) = host else { return false };
		outputs.iter().all(|value| {
			consumers.get(*value).is_none_or(|readers| {
				readers.iter().all(|(reader, _)| nodes.contains(reader) || *reader > host)
			})
		})
	}

	#[allow(clippy::too_many_arguments)]
	fn rewrite(
		&mut self,
		body: &mut Body,
		nodes: &BTreeSet<usize>,
		outputs: &[ValueIx],
		inputs: &BTreeMap<String, ValueIx>,
		params: &BTreeMap<String, (ValueIx, ParamKind)>,
		definition: &Definition,
		mapped: Mapped,
	) {
		let host = outputs
			.iter()
			.filter_map(|v| match body.value(*v).map(|d| &d.origin) {
				Some(Origin::Node { node, .. }) => Some(*node),
				_ => None,
			})
			.max()
			.unwrap_or(0);
		let mut node_inputs = Vec::new();
		let mut uses = Vec::new();
		for input in &definition.signature.inputs {
			if let Some(&value) = inputs.get(&input.name.name) {
				node_inputs.push(Some(value));
				uses.push(Use::Tensor(input.name.name.clone()));
			}
		}
		// params in declaration order of the op
		let op_params = self
			.catalog
			.program
			.definition(mapped.op)
			.and_then(|d| d.body.as_ref())
			.map(|b| {
				let mut names = BTreeSet::new();
				assigned_names(&b.stmts, &mut names);
				let mut order = Vec::new();
				collect_params(&b.stmts, &mut order);
				order
			})
			.unwrap_or_default();
		for name in op_params {
			if let Some((value, kind)) = params.get(&name) {
				node_inputs.push(Some(*value));
				uses.push(Use::Param(name.clone(), *kind));
			}
		}
		for &index in nodes {
			if index != host
				&& let Some(node) = body.nodes.get_mut(index)
			{
				node.kind = Kind::Raised;
			}
		}
		for (position, &value) in outputs.iter().enumerate() {
			if let Some(data) = body.values.get_mut(value) {
				data.origin = Origin::Node { node: host, output: position };
			}
		}
		if let Some(node) = body.nodes.get_mut(host) {
			node.inputs = node_inputs;
			node.onnx_inputs = node.inputs.len();
			node.param_inputs.clear();
			node.outputs = outputs.iter().map(|&v| Some(v)).collect();
			node.kind = Kind::Std(Mapped { uses, ..mapped });
			node.raised = true;
		}
		let _ = std_module;
	}
}

/// The hyper-parameters to compare with the matched nodes: those the match solved and, if it left
/// an `axis` open (nodes of a `Reshape`d input show it only in their shapes), the same with every
/// axis of the first input. Equal nodes compute the same, whichever axis gives them.
fn with_open_axis(
	definition: &Definition,
	inputs: &[LayerInput],
	solved: Vec<(String, Value)>,
) -> Vec<Vec<(String, Value)>> {
	let axis = "axis";
	let open = definition.signature.hparams.iter().any(|hparam| hparam.name.name == axis)
		&& !solved.iter().any(|(name, _)| name == axis);
	let rank = match inputs.first() {
		Some(LayerInput::Tensor(shape)) if open => shape.dims().map_or(0, <[Int]>::len),
		_ => 0,
	};
	let mut candidates = vec![solved.clone()];
	candidates.extend((0..rank as i64).map(|position| {
		let mut hparams = solved.clone();
		hparams.push((axis.to_owned(), Value::Int(Int::Concrete(position))));
		hparams
	}));
	candidates
}

/// interop §2.3 backwards: the boolean reductions `All` and `Any` equal `Min` and `Max` without
/// element types; the exporter casts their input to a number and their result back to `bool`,
/// and only these casts tell them apart.
fn cast_reduction(body: &Body, anchor: usize) -> bool {
	let is_cast = |node: &Node| node.op_type == "Cast" && node.kind == Kind::Alias;
	let Some(node) = body.nodes.get(anchor) else { return false };
	let input_cast = node
		.inputs
		.first()
		.copied()
		.flatten()
		.and_then(|v| match body.value(v).map(|d| &d.origin) {
			Some(Origin::Node { node, .. }) => body.nodes.get(*node),
			_ => None,
		})
		.is_some_and(is_cast);
	let Some(output) = node.outputs.first().copied().flatten() else { return false };
	let to_bool = |node: &Node| {
		is_cast(node)
			&& node
				.attributes
				.iter()
				.any(|a| a.name == "to" && a.i == i64::from(crate::onnx::DataType::BOOL.0))
	};
	let readers = body.consumers();
	let output_cast = readers.get(output).is_some_and(|readers| {
		!readers.is_empty()
			&& readers.iter().all(|(reader, _)| body.nodes.get(*reader).is_some_and(to_bool))
	});
	input_cast && output_cast
}

fn collect_params(stmts: &[Stmt], order: &mut Vec<String>) {
	for stmt in stmts {
		match &stmt.kind {
			StmtKind::Param { name, .. } => order.push(name.name.clone()),
			StmtKind::If(conditional) => {
				let mut current = Some(conditional);
				while let Some(branch) = current {
					collect_params(&branch.then_body.stmts, order);
					current = match &branch.else_branch {
						Some(Else::Block(block)) => {
							collect_params(&block.stmts, order);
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

/// What a match of a layer body found.
struct MatchResult {
	inputs: BTreeMap<String, ValueIx>,
	params: BTreeMap<String, (ValueIx, ParamKind)>,
	outputs: BTreeMap<String, ValueIx>,
	absent: BTreeSet<String>,
	nodes: BTreeSet<usize>,
	hparams: Vec<(String, Value)>,
}
