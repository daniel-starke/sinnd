//! Solving hyper-parameters by unification: static expressions of a definition are unified with
//! known values, which binds the hyper-parameters they mention. `kernel_shape=kernel` binds
//! `kernel`, `pads=(pad[0], pad[1], pad[0], pad[1])` the elements of `pad`,
//! `ceil_mode=ifelse(ceil, 1, 0)` the bool `ceil`; `let` values of the body are unified through
//! their definitions. Solving only proposes values: callers elaborate the definition with them and
//! compare the result. The ONNX importer reads interop annotations backwards with it (interop
//! §2.2, §5.3), the graph rewriting of [`crate::rewrite`] the arguments of a pattern (spec §15.3).

use crate::ast::{BinaryOp, Definition, Dim, Else, Expr, ExprKind, Index, Stmt, StmtKind, UnaryOp};
use crate::modules::{ModuleId, Program};
use crate::semantics::types::TypeSpec;
use crate::statics::{FloatExpr, FloatValue, Int, ShapeValue, Value};
use std::collections::{BTreeMap, BTreeSet};

/// Deepest nesting of expressions and `let` definitions the solver follows.
const MAX_DEPTH: usize = 32;

/// The hyper-parameters of a candidate op being solved.
#[derive(Clone)]
pub struct Solver<'a> {
	program: &'a Program,
	module: ModuleId,
	types: BTreeMap<&'a str, TypeSpec>,
	/// The definitions of the `let` names of the body, in every branch.
	lets: BTreeMap<&'a str, Vec<&'a Expr>>,
	bound: BTreeMap<String, Value>,
	/// Elements of tuple hyper-parameters bound one by one (`pad[0]`).
	partial: BTreeMap<String, BTreeMap<usize, Value>>,
	/// The ints that `let` names were unified with: a name has one value in the whole body.
	let_ints: BTreeMap<String, Value>,
	/// Hyper-parameters that are not `nothing`, whatever their value.
	given: BTreeSet<String>,
	/// The values come from an elaborated graph: see [`Solver::for_graph_values`].
	graph_values: bool,
}

#[derive(Clone)]
struct Snapshot {
	bound: BTreeMap<String, Value>,
	partial: BTreeMap<String, BTreeMap<usize, Value>>,
	let_ints: BTreeMap<String, Value>,
	given: BTreeSet<String>,
}

fn collect_lets<'a>(stmts: &'a [Stmt], lets: &mut BTreeMap<&'a str, Vec<&'a Expr>>) {
	for stmt in stmts {
		match &stmt.kind {
			StmtKind::Let {
				pattern: crate::ast::Pattern::Name(name),
				value: crate::ast::Value::Expr(expr),
			} => lets.entry(name.name.as_str()).or_default().push(expr),
			StmtKind::If(conditional) => {
				let mut current = Some(conditional);
				while let Some(branch) = current {
					collect_lets(&branch.then_body.stmts, lets);
					current = match &branch.else_branch {
						Some(Else::Block(block)) => {
							collect_lets(&block.stmts, lets);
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

/// Floats compare as `f32`, the type of ONNX float attributes.
pub fn same_float(a: f64, b: f64) -> bool {
	let (a, b) = (a as f32, b as f32);
	a == b || (a.is_nan() && b.is_nan())
}

/// Equality of floats of symbolic dims (spec §7.4): the same operations on the same dims, with
/// constants that compare as `f32`.
fn same_float_expr(a: &FloatExpr, b: &FloatExpr) -> bool {
	match (a, b) {
		(FloatExpr::Constant(x), FloatExpr::Constant(y)) => same_float(*x, *y),
		(FloatExpr::Neg(x), FloatExpr::Neg(y)) => same_float_expr(x, y),
		(FloatExpr::Binary(op, x1, x2), FloatExpr::Binary(other, y1, y2)) => {
			op == other && same_float_expr(x1, y1) && same_float_expr(x2, y2)
		}
		(FloatExpr::Call(function, x), FloatExpr::Call(other, y)) => {
			function == other
				&& x.len() == y.len()
				&& x.iter().zip(y).all(|(x, y)| same_float_expr(x, y))
		}
		(x, y) => x == y,
	}
}

/// Equality of static values up to the conversions ONNX loses: ints and integral floats, floats
/// as `f32`, strings and symbols, one-element tuples and scalars, bools and `0`/`1`, shapes and
/// tuples of ints.
pub fn loose_eq(a: &Value, b: &Value) -> bool {
	match (a, b) {
		(Value::Int(x), Value::Int(y)) => x == y || x.equals(y) == Some(true),
		(Value::Int(x), Value::Float(FloatValue::Concrete(y)))
		| (Value::Float(FloatValue::Concrete(y)), Value::Int(x)) => {
			x.concrete().is_some_and(|x| x as f64 == *y)
		}
		(Value::Float(FloatValue::Concrete(x)), Value::Float(FloatValue::Concrete(y))) => {
			same_float(*x, *y)
		}
		(Value::Float(FloatValue::Symbolic(x)), Value::Float(FloatValue::Symbolic(y))) => {
			same_float_expr(x, y)
		}
		(Value::Bool(Some(x)), Value::Int(y)) | (Value::Int(y), Value::Bool(Some(x))) => {
			y.concrete() == Some(i64::from(*x))
		}
		(Value::Str(x) | Value::Symbol(x), Value::Str(y) | Value::Symbol(y)) => x == y,
		(Value::Tuple(x), Value::Tuple(y)) => {
			x.len() == y.len() && x.iter().zip(y).all(|(x, y)| loose_eq(x, y))
		}
		(Value::Tuple(items), single) | (single, Value::Tuple(items))
			if items.len() == 1 && !matches!(single, Value::Tuple(_) | Value::Shape(_)) =>
		{
			loose_eq(&items[0], single)
		}
		(Value::Shape(shape), other) | (other, Value::Shape(shape)) => match shape.dims() {
			Some(dims) => {
				let items: Vec<Value> = dims.iter().cloned().map(Value::Int).collect();
				match other {
					Value::Shape(other) => shape == other,
					other => loose_eq(&Value::Tuple(items), other),
				}
			}
			None => false,
		},
		(x, y) => x == y,
	}
}

fn number(value: &Value) -> Option<f64> {
	match value {
		Value::Int(int) => int.concrete().map(|v| v as f64),
		Value::Float(FloatValue::Concrete(float)) => Some(*float),
		_ => None,
	}
}

fn integral(value: f64) -> Option<i64> {
	(value.fract() == 0.0 && value.abs() < 9.0e15).then_some(value as i64)
}

/// Converts a value to a declared type: the conversions ONNX attributes need (ints for bools,
/// strings for symbols, lists for shapes and tuples, a one-element list for a scalar).
pub fn coerce(value: Value, spec: &TypeSpec) -> Value {
	match (spec, value) {
		(TypeSpec::Int, Value::Float(FloatValue::Concrete(f))) => match integral(f) {
			Some(int) => Value::Int(Int::Concrete(int)),
			None => Value::Float(FloatValue::Concrete(f)),
		},
		(TypeSpec::Int, Value::Bool(Some(flag))) => Value::Int(Int::Concrete(i64::from(flag))),
		(TypeSpec::Float, Value::Int(Int::Concrete(int))) => {
			Value::Float(FloatValue::Concrete(int as f64))
		}
		(TypeSpec::Bool, Value::Int(Int::Concrete(int @ (0 | 1)))) => Value::Bool(Some(int == 1)),
		(TypeSpec::Enum(_), Value::Str(text)) => Value::Symbol(text),
		(TypeSpec::String, Value::Symbol(text)) => Value::Str(text),
		(TypeSpec::Shape, Value::Tuple(items)) => {
			let dims: Option<Vec<Int>> = items
				.iter()
				.map(|item| match item {
					Value::Int(Int::Concrete(-1)) => Some(Int::Unknown),
					Value::Int(int) => Some(int.clone()),
					_ => None,
				})
				.collect();
			match dims {
				Some(dims) => Value::Shape(ShapeValue::Ranked(dims)),
				None => Value::Tuple(items),
			}
		}
		(TypeSpec::Tuple(specs), Value::Tuple(items)) if specs.len() == items.len() => {
			Value::Tuple(
				items.into_iter().zip(specs).map(|(item, spec)| coerce(item, spec)).collect(),
			)
		}
		(TypeSpec::Variadic(spec), Value::Tuple(items)) => {
			Value::Tuple(items.into_iter().map(|item| coerce(item, spec)).collect())
		}
		// a member the value fits as it is, else the first that converts it
		(TypeSpec::Union(members), value) if members.iter().any(|m| fits(&value, m)) => value,
		(TypeSpec::Union(members), value) => members
			.iter()
			.map(|member| coerce(value.clone(), member))
			.find(|converted| *converted != value)
			.unwrap_or(value),
		(spec, Value::Tuple(mut items))
			if items.len() == 1
				&& matches!(spec, TypeSpec::Int | TypeSpec::Float | TypeSpec::Bool) =>
		{
			coerce(items.remove(0), spec)
		}
		(_, value) => value,
	}
}

/// The element of a tuple of equal elements: the value a scalar promoted to a tuple had (spec
/// §5.2).
fn promoted_element(value: &Value) -> Option<&Value> {
	let Value::Tuple(items) = value else { return None };
	let (first, rest) = items.split_first()?;
	rest.iter().all(|item| loose_eq(item, first)).then_some(first)
}

fn fits(value: &Value, spec: &TypeSpec) -> bool {
	matches!(
		(spec, value),
		(TypeSpec::Int, Value::Int(_))
			| (TypeSpec::Float, Value::Float(_))
			| (TypeSpec::Bool, Value::Bool(_))
	)
}

impl<'a> Solver<'a> {
	pub fn new(program: &'a Program, module: ModuleId, op: &'a Definition) -> Self {
		let types = op
			.signature
			.hparams
			.iter()
			.map(|hparam| {
				let spec = match (&hparam.ty, &hparam.default) {
					(Some(ty), _) => TypeSpec::from_ast(ty),
					(None, Some(default)) => TypeSpec::from_literal(default),
					(None, None) => TypeSpec::Any,
				};
				(hparam.name.name.as_str(), spec)
			})
			.collect();
		let mut lets = BTreeMap::new();
		if let Some(body) = &op.body {
			collect_lets(&body.stmts, &mut lets);
		}
		Solver {
			program,
			module,
			types,
			lets,
			bound: BTreeMap::new(),
			partial: BTreeMap::new(),
			let_ints: BTreeMap::new(),
			given: BTreeSet::new(),
			graph_values: false,
		}
	}

	/// Unifies with the values of an elaborated graph (spec §15.3): a tuple of equal elements
	/// may be a scalar promoted to a tuple (spec §5.2), and shape literals unify dim by dim. The
	/// ONNX importer does not use them, so that it raises only what it did before.
	pub fn for_graph_values(mut self) -> Self {
		self.graph_values = true;
		self
	}

	fn snapshot(&self) -> Snapshot {
		Snapshot {
			bound: self.bound.clone(),
			partial: self.partial.clone(),
			let_ints: self.let_ints.clone(),
			given: self.given.clone(),
		}
	}

	fn restore(&mut self, snapshot: Snapshot) {
		self.bound = snapshot.bound;
		self.partial = snapshot.partial;
		self.let_ints = snapshot.let_ints;
		self.given = snapshot.given;
	}

	fn is_hparam(&self, name: &str) -> bool {
		self.types.contains_key(name)
	}

	/// The value of `expr` with the names bound so far; `None` if it mentions unbound names.
	fn evaluate(&self, expr: &Expr) -> Option<Value> {
		let known = self.bound.iter().chain(&self.let_ints);
		let names: Vec<(String, Value)> =
			known.map(|(name, value)| (name.clone(), value.clone())).collect();
		let mut used = Vec::new();
		crate::ast::collect_names(expr, &mut used);
		if used.iter().any(|name| {
			(self.is_hparam(name) || self.lets.contains_key(name.as_str()))
				&& !self.bound.contains_key(name)
				&& !self.let_ints.contains_key(name)
		}) {
			return None;
		}
		crate::interop::evaluate(self.program, self.module, &names, expr).ok()
	}

	fn bind(&mut self, name: &str, value: &Value) -> bool {
		if let Some(known) = self.bound.get(name) {
			return loose_eq(known, value);
		}
		if *value == Value::Nothing && self.given.contains(name) {
			return false;
		}
		let spec = self.types.get(name).cloned().unwrap_or(TypeSpec::Any);
		// spec §5.2 backwards: a scalar hyper-parameter given where a tuple is declared
		let value = match (&spec, promoted_element(value)) {
			(TypeSpec::Int | TypeSpec::Float | TypeSpec::Bool, Some(element))
				if self.graph_values =>
			{
				element
			}
			_ => value,
		};
		self.bound.insert(name.to_owned(), coerce(value.clone(), &spec));
		true
	}

	/// Unifies `expr` with `value`; `false` if they cannot agree. Expressions it cannot invert
	/// agree without binding anything.
	/// Returns `true` if `name` is a hyper-parameter or a `let` name of the body, which
	/// [`Solver::unify`] solves.
	pub fn solves(&self, name: &str) -> bool {
		self.is_hparam(name) || self.lets.contains_key(name)
	}

	pub fn unify(&mut self, expr: &Expr, value: &Value) -> bool {
		self.unify_at(expr, value, 0)
	}

	fn unify_at(&mut self, expr: &Expr, value: &Value, depth: usize) -> bool {
		if depth > MAX_DEPTH {
			return true;
		}
		let depth = depth + 1;
		match &expr.kind {
			ExprKind::Paren(inner) => self.unify_at(inner, value, depth),
			ExprKind::Name(name) if self.is_hparam(name) => self.bind(name, value),
			ExprKind::Name(name) if self.lets.contains_key(name.as_str()) => {
				if let Some(known) = self.let_ints.get(name) {
					return loose_eq(known, value);
				}
				let definitions = self.lets.get(name.as_str()).cloned().unwrap_or_default();
				for definition in definitions {
					let snapshot = self.snapshot();
					if self.unify_at(definition, value, depth) {
						if matches!(value, Value::Int(int) if !int.is_unknown()) {
							self.let_ints.insert(name.clone(), value.clone());
						}
						return true;
					}
					self.restore(snapshot);
				}
				false
			}
			ExprKind::Index { base, indices } => {
				let (ExprKind::Name(name), [Index::Expr(index)]) = (&base.kind, indices.as_slice())
				else {
					return self.compare(expr, value);
				};
				let (true, ExprKind::Int(at)) = (self.is_hparam(name), &index.kind) else {
					return self.compare(expr, value);
				};
				let Ok(at) = usize::try_from(*at) else { return false };
				if let Some(known) = self.bound.get(name) {
					return match known {
						Value::Tuple(items) => {
							items.get(at).is_some_and(|item| loose_eq(item, value))
						}
						scalar => loose_eq(scalar, value),
					};
				}
				let entry = self.partial.entry(name.clone()).or_default();
				match entry.get(&at) {
					Some(known) => loose_eq(known, value),
					None => {
						entry.insert(at, value.clone());
						true
					}
				}
			}
			ExprKind::Tuple(items) => match value {
				Value::Tuple(values) if values.len() == items.len() => {
					items.iter().zip(values).all(|(item, value)| self.unify_at(item, value, depth))
				}
				Value::Shape(ShapeValue::Ranked(dims)) if dims.len() == items.len() => items
					.iter()
					.zip(dims)
					.all(|(item, dim)| self.unify_at(item, &Value::Int(dim.clone()), depth)),
				single if items.len() == 1 => self.unify_at(&items[0], single, depth),
				_ => false,
			},
			// a shape literal `[N, heads, Dh]`: dim by dim, unless it splats
			ExprKind::Shape(shape) => match value {
				Value::Shape(ShapeValue::Ranked(dims))
					if self.graph_values
						&& dims.len() == shape.dims.len()
						&& shape.dims.iter().all(|dim| matches!(dim, Dim::Expr(_))) =>
				{
					shape.dims.iter().zip(dims).all(|(dim, actual)| match dim {
						Dim::Expr(item) if !actual.is_unknown() => {
							self.unify_at(item, &Value::Int(actual.clone()), depth)
						}
						_ => true,
					})
				}
				// `[N, C, R...]`: the dims around the one splat dim by dim, the splat as a tuple
				Value::Shape(ShapeValue::Ranked(dims))
					if shape.dims.iter().filter(|dim| matches!(dim, Dim::Variadic(_))).count()
						== 1
						&& shape
							.dims
							.iter()
							.all(|dim| matches!(dim, Dim::Expr(_) | Dim::Variadic(_)))
						&& dims.len() + 1 >= shape.dims.len() =>
				{
					let at = shape
						.dims
						.iter()
						.position(|dim| matches!(dim, Dim::Variadic(_)))
						.unwrap_or(0);
					let after = shape.dims.len() - at - 1;
					let middle = dims[at..dims.len() - after].to_vec();
					let edges = shape.dims[..at]
						.iter()
						.zip(&dims[..at])
						.chain(shape.dims[at + 1..].iter().zip(&dims[dims.len() - after..]));
					for (dim, actual) in edges {
						if let Dim::Expr(item) = dim
							&& !actual.is_unknown()
							&& !self.unify_at(item, &Value::Int(actual.clone()), depth)
						{
							return false;
						}
					}
					match &shape.dims[at] {
						Dim::Variadic(name) if middle.iter().all(|dim| !dim.is_unknown()) => {
							let tuple = Value::Tuple(middle.into_iter().map(Value::Int).collect());
							let splat =
								Expr { kind: ExprKind::Name(name.name.clone()), span: expr.span };
							self.unify_at(&splat, &tuple, depth)
						}
						_ => true,
					}
				}
				_ => self.compare(expr, value),
			},
			ExprKind::Call { callee, args } => {
				let ExprKind::Name(function) = &callee.kind else {
					return self.compare(expr, value);
				};
				let positional: Vec<&Expr> = args
					.items
					.iter()
					.filter_map(|arg| match arg {
						crate::ast::Arg::Positional(expr) => Some(expr),
						crate::ast::Arg::Named { .. } => None,
					})
					.collect();
				match (function.as_str(), positional.as_slice()) {
					("ifelse", [condition, then_value, else_value]) => {
						for (branch, flag) in [(then_value, true), (else_value, false)] {
							let snapshot = self.snapshot();
							if self.unify_at(branch, value, depth)
								&& self.unify_at(condition, &Value::Bool(Some(flag)), depth)
							{
								return true;
							}
							self.restore(snapshot);
						}
						false
					}
					// spec §6.4: the full tuple is a valid argument of `spread`
					("spread", [operand, _]) => self.unify_at(operand, value, depth),
					("isnothing", [operand]) => match value {
						Value::Bool(Some(true)) => self.unify_at(operand, &Value::Nothing, depth),
						Value::Bool(Some(false)) => match &operand.kind {
							ExprKind::Name(name) if self.is_hparam(name) => {
								self.given.insert(name.clone());
								self.bound.get(name) != Some(&Value::Nothing)
							}
							_ => true,
						},
						_ => true,
					},
					_ => self.compare(expr, value),
				}
			}
			ExprKind::Unary { op: UnaryOp::Not, operand } => match value {
				Value::Bool(Some(flag)) => self.unify_at(operand, &Value::Bool(Some(!flag)), depth),
				_ => self.compare(expr, value),
			},
			ExprKind::Unary { op: UnaryOp::Neg, operand } => match value {
				Value::Int(Int::Concrete(int)) => match int.checked_neg() {
					Some(negated) => {
						self.unify_at(operand, &Value::Int(Int::Concrete(negated)), depth)
					}
					None => false,
				},
				Value::Float(FloatValue::Concrete(float)) => {
					self.unify_at(operand, &Value::Float(FloatValue::Concrete(-float)), depth)
				}
				_ => self.compare(expr, value),
			},
			ExprKind::Binary { op: op @ (BinaryOp::Eq | BinaryOp::NotEq(_)), lhs, rhs } => {
				let Value::Bool(Some(flag)) = value else { return self.compare(expr, value) };
				let equal = *flag == matches!(op, BinaryOp::Eq);
				let (name, literal) = match (&lhs.kind, &rhs.kind) {
					(ExprKind::Name(name), _) if self.is_hparam(name) => (name, rhs),
					(_, ExprKind::Name(name)) if self.is_hparam(name) => (name, lhs),
					_ => return self.compare(expr, value),
				};
				let Some(literal) = self.evaluate(literal) else { return true };
				if equal {
					return self.bind(name, &literal);
				}
				// the other members of an enum
				match self.types.get(name.as_str()).cloned() {
					Some(TypeSpec::Enum(members)) => {
						let other = members.iter().find(
							|member| !matches!(&literal, Value::Symbol(symbol) if symbol == *member),
						);
						match other {
							Some(member) => self.bind(name, &Value::Symbol(member.clone())),
							None => false,
						}
					}
					_ => true,
				}
			}
			ExprKind::Binary {
				op: op @ (BinaryOp::Mul | BinaryOp::Add | BinaryOp::Sub | BinaryOp::Div),
				lhs,
				rhs,
			} if number(value).is_some() => self.invert(*op, lhs, rhs, value, depth),
			ExprKind::Juxtapose { coefficient, operand } if number(value).is_some() => {
				self.invert(BinaryOp::Mul, coefficient, operand, value, depth)
			}
			_ => self.compare(expr, value),
		}
	}

	/// Inverts arithmetic with one known operand: `1.0 * scale[0]` unifies `scale[0]` with the
	/// value.
	fn invert(
		&mut self,
		op: BinaryOp,
		lhs: &Expr,
		rhs: &Expr,
		value: &Value,
		depth: usize,
	) -> bool {
		let (left, right) = (self.evaluate(lhs), self.evaluate(rhs));
		let Some(target) = number(value) else {
			return self.compare_binary(left, right, op, value);
		};
		let integer = matches!(value, Value::Int(_));
		let make = |result: f64| match (integer, integral(result)) {
			(true, Some(int)) => Value::Int(Int::Concrete(int)),
			_ => Value::Float(FloatValue::Concrete(result)),
		};
		match (left.as_ref().and_then(number), right.as_ref().and_then(number)) {
			(Some(_), Some(_)) => self.compare_binary(left, right, op, value),
			(Some(known), None) => {
				let other = match op {
					BinaryOp::Mul if known != 0.0 => target / known,
					BinaryOp::Add => target - known,
					BinaryOp::Sub => known - target,
					_ => return true,
				};
				self.unify_at(rhs, &make(other), depth)
			}
			(None, Some(known)) => {
				let other = match op {
					BinaryOp::Mul if known != 0.0 => target / known,
					BinaryOp::Add => target - known,
					BinaryOp::Sub => target + known,
					BinaryOp::Div => target * known,
					_ => return true,
				};
				self.unify_at(lhs, &make(other), depth)
			}
			(None, None) => true,
		}
	}

	fn compare_binary(
		&self,
		left: Option<Value>,
		right: Option<Value>,
		op: BinaryOp,
		value: &Value,
	) -> bool {
		let (Some(left), Some(right)) =
			(left.as_ref().and_then(number), right.as_ref().and_then(number))
		else {
			return true;
		};
		let result = match op {
			BinaryOp::Mul => left * right,
			BinaryOp::Add => left + right,
			BinaryOp::Sub => left - right,
			BinaryOp::Div => left / right,
			_ => return true,
		};
		number(value).is_some_and(|target| same_float(result, target))
	}

	/// Expressions the solver does not invert agree if their value is not known yet.
	fn compare(&self, expr: &Expr, value: &Value) -> bool {
		match self.evaluate(expr) {
			// spec §5.2: a scalar promoted to a tuple of its value
			Some(known) => {
				loose_eq(&known, value)
					|| self.graph_values
						&& promoted_element(value).is_some_and(|element| loose_eq(&known, element))
			}
			None => true,
		}
	}

	/// The solved hyper-parameters: bound values, and tuples whose elements were all bound;
	/// `None` if a tuple hyper-parameter without default lacks elements.
	pub fn finish(mut self, defaults: &BTreeMap<&str, bool>) -> Option<Vec<(String, Value)>> {
		for (name, elements) in std::mem::take(&mut self.partial) {
			if self.bound.contains_key(&name) {
				continue;
			}
			let arity = match self.types.get(name.as_str()) {
				Some(TypeSpec::Tuple(items)) => items.len(),
				_ => elements.keys().max().map_or(0, |max| max + 1),
			};
			let items: Option<Vec<Value>> = (0..arity).map(|i| elements.get(&i).cloned()).collect();
			match items {
				Some(items) => {
					let spec = self.types.get(name.as_str()).cloned().unwrap_or(TypeSpec::Any);
					self.bound.insert(name, coerce(Value::Tuple(items), &spec));
				}
				None if defaults.get(name.as_str()).copied().unwrap_or(false) => {}
				None => return None,
			}
		}
		Some(self.bound.into_iter().collect())
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::diag::Diagnostics;
	use crate::modules::{MemoryLoader, load_program};
	use crate::source::SourceMap;

	fn solve(text: &str, pairs: &[(&str, Value)]) -> Option<String> {
		let mut map = SourceMap::new();
		let mut diagnostics = Diagnostics::new();
		let program = load_program(
			"t.sinnd",
			text.as_bytes().to_vec(),
			&mut MemoryLoader::new(),
			&mut map,
			&mut diagnostics,
		);
		let crate::modules::Lookup::Found(id) = program.lookup(program.root(), "F") else {
			return None;
		};
		let op = program.definition(id)?;
		let mut solver = Solver::new(&program, id.module, op);
		let attrs = crate::interop::annotation(op, "onnx_attr")?;
		for (name, expr) in crate::interop::arguments(attrs) {
			let (_, value) = pairs.iter().find(|(known, _)| Some(*known) == name)?;
			if !solver.unify(expr, value) {
				return None;
			}
		}
		let defaults = op
			.signature
			.hparams
			.iter()
			.map(|h| (h.name.name.as_str(), h.default.is_some()))
			.collect();
		let solved = solver.finish(&defaults)?;
		Some(solved.iter().map(|(n, v)| format!("{n}={v}")).collect::<Vec<_>>().join(" "))
	}

	fn ints(values: &[i64]) -> Value {
		Value::Tuple(values.iter().map(|&v| Value::Int(v.into())).collect())
	}

	/// interop §2.2: attribute expressions are inverted to bind hyper-parameters
	#[test]
	fn solves_annotation_expressions_2_2() {
		let text = "@onnx_attr(kernel_shape=kernel, pads=(pad[0], pad[1], pad[0], pad[1]), ceil_mode=ifelse(ceil, 1, 0), mode=mode)\nop F(x; kernel: (int, int), pad: (int, int) = 0, ceil: bool = false, mode: enum(:a, :b) = :a) -> (y) {\n}\n";
		let solved = solve(
			text,
			&[
				("kernel_shape", ints(&[3, 3])),
				("pads", ints(&[1, 2, 1, 2])),
				("ceil_mode", Value::Int(1.into())),
				("mode", Value::Str("b".into())),
			],
		);
		assert_eq!(solved.as_deref(), Some("ceil=true kernel=(3, 3) mode=:b pad=(1, 2)"));
		let conflict = solve(
			text,
			&[
				("kernel_shape", ints(&[3, 3])),
				("pads", ints(&[1, 2, 2, 2])),
				("ceil_mode", Value::Int(0.into())),
				("mode", Value::Str("a".into())),
			],
		);
		assert_eq!(conflict, None);
	}

	/// spec §15.3: values of an elaborated graph hold scalars promoted to tuples (spec §5.2) and
	/// shapes; the solver inverts both only when asked to
	#[test]
	fn solves_graph_values_15_3() {
		let text = "layer F(x; kernel: int, heads: int) -> (y) {
    y = x
}
";
		let mut map = SourceMap::new();
		let mut diagnostics = Diagnostics::new();
		let program = load_program(
			"t.sinnd",
			text.as_bytes().to_vec(),
			&mut MemoryLoader::new(),
			&mut map,
			&mut diagnostics,
		);
		let crate::modules::Lookup::Found(id) = program.lookup(program.root(), "F") else {
			panic!("no layer F");
		};
		let layer = program.definition(id).expect("layer");
		let mut expression = |text: &str| {
			let source = map.add("e", text);
			crate::parser::parse_expression(source, map.text(source), 0, &mut Diagnostics::new())
				.expect("an expression")
		};
		let kernel = expression("kernel");
		let shape = expression("[N, heads]");
		let three = expression("3");
		let shape_value = Value::Shape(ShapeValue::Ranked(vec![Int::Unknown, Int::Concrete(8)]));
		let promoted = ints(&[3, 3]);
		let mut solver = Solver::new(&program, id.module, layer).for_graph_values();
		assert!(solver.unify(&kernel, &promoted));
		assert!(solver.unify(&shape, &shape_value));
		assert!(solver.unify(&three, &promoted));
		let solved = solver.finish(&BTreeMap::new()).expect("solved");
		assert_eq!(
			solved,
			[
				("heads".to_owned(), Value::Int(8.into())),
				("kernel".to_owned(), Value::Int(3.into()))
			]
		);
		// the ONNX importer keeps the values as they are
		let mut solver = Solver::new(&program, id.module, layer);
		assert!(!solver.unify(&three, &promoted));
		assert!(solver.unify(&shape, &shape_value));
		assert!(solver.finish(&BTreeMap::new()).expect("solved").is_empty());
	}

	#[test]
	fn solves_through_lets_and_comparisons() {
		let text = "@onnx_attr(scales=scales, act=ifelse(act == :tanh, (\"Tanh\",), (\"Relu\",)))\nop F(x: [N, C]; scale: (int, int) = nothing, act: enum(:tanh, :relu) = :tanh) -> (y) {\n    let scales = (1.0, 1.0 * scale[0], 1.0 * scale[1])\n}\n";
		let solved = solve(
			text,
			&[
				(
					"scales",
					Value::Tuple(vec![
						Value::Float(FloatValue::Concrete(1.0)),
						Value::Float(FloatValue::Concrete(2.0)),
						Value::Float(FloatValue::Concrete(3.0)),
					]),
				),
				("act", Value::Tuple(vec![Value::Str("Relu".into())])),
			],
		);
		assert_eq!(solved.as_deref(), Some("act=:relu scale=(2, 3)"));
	}

	/// a `let` name has one value: `size`, told by one attribute, decides the branch of `bins`, and
	/// a `length` that is given is not `nothing`
	#[test]
	fn solves_with_known_lets() {
		let text = "@onnx_attr(cut=ifelse(!isnothing(length), 1, 0), size=size, bins=bins)
op F(x: [N, C]; length: int = nothing, half: bool = false) -> (y) {
    let size = ifelse(isnothing(length), C, length)
    let bins = ifelse(!half, size, size ÷ 2 + 1)
}
";
		let ints = |cut: i64, size: Int, bins: Int| {
			solve(
				text,
				&[
					("cut", Value::Int(cut.into())),
					("size", Value::Int(size)),
					("bins", Value::Int(bins)),
				],
			)
		};
		assert_eq!(ints(1, 10.into(), 6.into()).as_deref(), Some("half=true length=10"));
		assert_eq!(ints(1, 10.into(), 10.into()).as_deref(), Some("half=false length=10"));
		assert_eq!(ints(0, 10.into(), 10.into()).as_deref(), Some("half=false length=nothing"));
		assert_eq!(ints(1, 10.into(), 7.into()), None);
		let symbol = Int::symbol("T");
		let half = symbol.floor_div(&2.into()).and_then(|half| half.add(&1.into())).expect("bins");
		assert_eq!(ints(1, symbol.clone(), half).as_deref(), Some("half=true length=T"));
		assert_eq!(ints(1, symbol, Int::symbol("K")), None);
	}

	/// spec §7.4: floats of symbolic dims compare their constants as `f32`, too
	#[test]
	fn symbolic_floats_compare_loosely() {
		let turn = |full: f64, dim: &str| {
			let dim = FloatExpr::Dim(Int::symbol(dim).to_poly().expect("a symbol"));
			let full = Box::new(FloatExpr::Constant(full));
			Value::Float(FloatValue::Symbolic(FloatExpr::Binary(BinaryOp::Div, full, dim.into())))
		};
		assert!(loose_eq(&turn(std::f64::consts::TAU, "T"), &turn(6.2831855, "T")));
		assert!(!loose_eq(&turn(std::f64::consts::TAU, "T"), &turn(6.25, "T")));
		assert!(!loose_eq(&turn(1.0, "T"), &turn(1.0, "N")));
	}

	#[test]
	fn solves_through_negation() {
		let text = "@onnx_attr(low=-window, high=-(-cap))
op F(x: [N, C]; window: int, cap: float) -> (y) {
}
";
		let solved = solve(
			text,
			&[("low", Value::Int(3.into())), ("high", Value::Float(FloatValue::Concrete(2.5)))],
		);
		assert_eq!(solved.as_deref(), Some("cap=2.5 window=-3"));
	}
}
