//! The evaluator of static expressions and of the static statements of `let ... = for` bodies
//! (spec §6.4, §12.5, §12.9) over an [`Env`] that knows everything else: the names of the
//! definition, the shapes of tensors, the calls of definitions and the operators on tensors.

use super::ops::{self, IndexArg, not_concrete, type_mismatch};
use super::{
	EvalError, EvalErrorKind, EvalWarning, FloatValue, Int, LayerRef, RangeValue, ShapeValue,
	TensorRef, Value,
};
use crate::ast::{
	Arg, Args, BinaryOp, Conditional, Dim, Else, Expr, ExprKind, Ident, Index, Loop, LoopKind,
	Pattern, Shape, Stmt, StmtKind, StrLit, UnaryOp, Value as AstValue,
};
use crate::format::format_expr;
use crate::modules::DefinitionId;
use crate::rearrange::Patterns;
use crate::semantics::builtins::Builtin;
use crate::source::Span;
use std::collections::BTreeMap;

/// Most evaluation steps (expressions and loop iterations) of one [`Evaluator`]; bounds the time
/// of nested static loops.
pub const MAX_STEPS: u64 = 1 << 22;

/// The math functions of `std.core` that compute static results for static arguments
/// (spec §6.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MathFunction {
	Abs,
	Sqrt,
	Exp,
	Log,
	Sin,
	Cos,
	Tanh,
	Sigmoid,
	Atan,
	Atan2,
	Floor,
	Ceil,
	/// Half to even, like ONNX `Round`.
	Round,
	Sign,
	Min,
	Max,
}

impl MathFunction {
	pub const ALL: &'static [MathFunction] = &[
		MathFunction::Abs,
		MathFunction::Sqrt,
		MathFunction::Exp,
		MathFunction::Log,
		MathFunction::Sin,
		MathFunction::Cos,
		MathFunction::Tanh,
		MathFunction::Sigmoid,
		MathFunction::Atan,
		MathFunction::Atan2,
		MathFunction::Floor,
		MathFunction::Ceil,
		MathFunction::Round,
		MathFunction::Sign,
		MathFunction::Min,
		MathFunction::Max,
	];

	/// Returns the name of the `std.core` op.
	pub fn name(self) -> &'static str {
		match self {
			MathFunction::Abs => "abs",
			MathFunction::Sqrt => "sqrt",
			MathFunction::Exp => "exp",
			MathFunction::Log => "log",
			MathFunction::Sin => "sin",
			MathFunction::Cos => "cos",
			MathFunction::Tanh => "tanh",
			MathFunction::Sigmoid => "sigmoid",
			MathFunction::Atan => "atan",
			MathFunction::Atan2 => "atan2",
			MathFunction::Floor => "floor",
			MathFunction::Ceil => "ceil",
			MathFunction::Round => "round",
			MathFunction::Sign => "sign",
			MathFunction::Min => "min",
			MathFunction::Max => "max",
		}
	}

	/// Returns the function of the `std.core` op called `name`.
	///
	/// @param[in] name - op name
	pub fn from_name(name: &str) -> Option<MathFunction> {
		MathFunction::ALL.iter().copied().find(|function| function.name() == name)
	}

	/// Returns the number of arguments.
	pub fn arity(self) -> usize {
		match self {
			MathFunction::Min | MathFunction::Max | MathFunction::Atan2 => 2,
			_ => 1,
		}
	}
}

/// A function the evaluator computes itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Function {
	Builtin(Builtin),
	/// A `std.core` math op; static for static arguments.
	Math(MathFunction),
}

/// What a name means to the environment.
#[derive(Debug, Clone, PartialEq)]
pub enum Resolved {
	Value(Value),
	Function(Function),
	/// An `op`, `layer` or `model`.
	Definition(DefinitionId),
	NotFound,
}

/// How a definition is called.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallKind {
	/// `Name(args)`: applies the definition.
	Apply,
	/// `Name(; hparams)`: makes a layer value (spec §9.2).
	LayerValue,
	/// The bare name `Name`: the layer value with default hyper-parameters (spec §9.2).
	Bare,
}

/// An evaluated argument of a call of a definition; splats of tuples are expanded.
#[derive(Debug, Clone, PartialEq)]
pub struct CallArg {
	pub name: Option<Ident>,
	pub value: Value,
	pub span: Span,
	/// A splat of an unknown value: any number of positional arguments.
	pub splat: bool,
}

/// An operator applied to at least one tensor (spec §8.1, §8.2), or a math function of
/// `std.core` with a tensor argument (spec §6.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorOperator {
	/// A binary operator; numeric juxtaposition `2x` is `Mul`.
	Binary(BinaryOp),
	Unary(UnaryOp),
	/// `x'`
	Transpose,
	Math(MathFunction),
}

/// One evaluated index of a tensor (spec §11).
#[derive(Debug, Clone, PartialEq)]
pub enum TensorIndex {
	/// An index; removes the axis.
	Single(Value),
	/// A range; `to_end` if its stop is written `end`.
	Slice { range: RangeValue, to_end: bool },
	/// `:`
	Full,
	/// `...`
	Rest,
}

/// Everything outside static expressions.
pub trait Env {
	/// Resolves a name the evaluator has not bound itself.
	fn resolve(&mut self, name: &str) -> Resolved;

	/// Resolves `alias.name`; `None` if `alias` is no module alias.
	fn resolve_qualified(&mut self, _alias: &str, _name: &str) -> Option<Resolved> {
		None
	}

	/// Returns the shape of a tensor.
	fn shape_of(&mut self, _tensor: TensorRef) -> ShapeValue {
		ShapeValue::unknown()
	}

	/// While elaborating: makes the unknown dim `axis` of a tensor a run-time dim (spec §7.4) and
	/// returns it; `None` elsewhere.
	fn runtime_size(&mut self, _tensor: TensorRef, _axis: i64) -> Option<Int> {
		None
	}

	/// Calls a definition with static arguments, e.g. `Encoder(; dim=256)`.
	fn call(
		&mut self,
		_definition: DefinitionId,
		_kind: CallKind,
		_args: Vec<CallArg>,
		span: Span,
	) -> Result<Value, EvalError> {
		Err(EvalError::new(EvalErrorKind::NotStatic { what: "a call".to_owned() }, span))
	}

	/// Accesses a member of a layer value (spec §9.2), or selects an output of a call (spec §9.1).
	fn member(&mut self, _base: &Value, name: &Ident, span: Span) -> Result<Value, EvalError> {
		let what = format!("the member `{}`", name.name);
		Err(EvalError::new(EvalErrorKind::NotStatic { what }, span))
	}

	/// Applies an operator to operands of which at least one is a tensor.
	fn tensor_operator(
		&mut self,
		operator: TensorOperator,
		_operands: &[Value],
		span: Span,
	) -> Result<Value, EvalError> {
		let what = match operator {
			TensorOperator::Binary(op) => format!("`{}` of a tensor", op.as_str()),
			TensorOperator::Unary(op) => format!("`{}` of a tensor", op.as_str()),
			TensorOperator::Transpose => "a transpose `'`".to_owned(),
			TensorOperator::Math(math) => format!("`{}` of a tensor", math.name()),
		};
		Err(EvalError::new(EvalErrorKind::NotStatic { what }, span))
	}

	/// Indexes a tensor (spec §11).
	fn tensor_index(
		&mut self,
		_tensor: TensorRef,
		_indices: Vec<TensorIndex>,
		span: Span,
	) -> Result<Value, EvalError> {
		let what = "indexing a tensor".to_owned();
		Err(EvalError::new(EvalErrorKind::NotStatic { what }, span))
	}

	/// Applies `Rearrange` to a tensor (spec §7.5); binds the names of `from` not bound before.
	fn rearrange(
		&mut self,
		_tensor: TensorRef,
		_patterns: Patterns,
		span: Span,
	) -> Result<Value, EvalError> {
		let what = "`Rearrange` of a tensor".to_owned();
		Err(EvalError::new(EvalErrorKind::NotStatic { what }, span))
	}

	/// Calls a layer value with tensor arguments (spec §9.3).
	fn call_layer(
		&mut self,
		_layer: LayerRef,
		_args: Vec<CallArg>,
		span: Span,
	) -> Result<Value, EvalError> {
		let what = "a call of a layer value".to_owned();
		Err(EvalError::new(EvalErrorKind::NotStatic { what }, span))
	}
}

/// The results of a `let`-bound `for` loop: one tuple per yielded value (spec §12.4, §12.5).
#[derive(Debug, Clone, PartialEq)]
pub struct LoopResult {
	pub results: Vec<Value>,
}

/// Evaluates static expressions and statements.
pub struct Evaluator<'env> {
	// dynamic, so that the evaluator is compiled once for all environments
	env: &'env mut dyn Env,
	frames: Vec<BTreeMap<String, Value>>,
	/// The values of `end` in the enclosing indices (spec §11).
	ends: Vec<Int>,
	/// The yielded values of the iteration of the innermost `for` loop.
	yields: Vec<Option<Vec<Value>>>,
	warnings: Vec<EvalWarning>,
	steps: u64,
	lenient: bool,
	/// The number of the next opaque dim; `None` if dims of unknown value stay `_`.
	next_opaque: Option<u32>,
}

impl<'env> Evaluator<'env> {
	pub fn new(env: &'env mut dyn Env) -> Self {
		Evaluator {
			env,
			frames: vec![BTreeMap::new()],
			ends: Vec::new(),
			yields: Vec::new(),
			warnings: Vec::new(),
			steps: 0,
			lenient: false,
			next_opaque: None,
		}
	}

	/// In lenient mode, a computation that needs a concrete or decidable value but finds a
	/// symbolic or unknown one gives [`Value::Unknown`] instead of an error. Definitions checked
	/// on their own (symbolic hyper-parameters) use it.
	///
	/// @param[in] lenient - lenient mode on or off
	pub fn set_lenient(&mut self, lenient: bool) {
		self.lenient = lenient;
	}

	/// Lets a written dim whose static value is unknown become an opaque dim numbered from
	/// `next` (spec §7.4: the definition view), or `_` with `None`.
	///
	/// @param[in] next - the number of the next opaque dim
	pub fn set_opaque_dims(&mut self, next: Option<u32>) {
		self.next_opaque = next;
	}

	/// The number of the next opaque dim, see [`Evaluator::set_opaque_dims`].
	pub fn next_opaque_dim(&self) -> Option<u32> {
		self.next_opaque
	}

	pub fn env(&mut self) -> &mut dyn Env {
		self.env
	}

	/// Opens a scope for `let` bindings.
	pub fn push_frame(&mut self) {
		self.frames.push(BTreeMap::new());
	}

	/// Closes the innermost scope; the outermost one stays.
	pub fn pop_frame(&mut self) {
		if self.frames.len() > 1 {
			self.frames.pop();
		}
	}

	/// Binds a static name in the innermost scope.
	pub fn bind(&mut self, name: &str, value: Value) {
		if let Some(frame) = self.frames.last_mut() {
			frame.insert(name.to_owned(), value);
		}
	}

	/// Returns the value of a name bound by the evaluator.
	pub fn lookup(&self, name: &str) -> Option<&Value> {
		self.frames.iter().rev().find_map(|frame| frame.get(name))
	}

	/// Returns and clears the warnings found so far.
	pub fn take_warnings(&mut self) -> Vec<EvalWarning> {
		std::mem::take(&mut self.warnings)
	}

	fn step(&mut self, span: Span) -> Result<(), EvalError> {
		self.steps += 1;
		if self.steps > super::MAX_STEPS {
			return Err(EvalError::new(EvalErrorKind::TooManySteps, span));
		}
		Ok(())
	}

	// --- expressions ---

	/// Evaluates a static expression, or a tensor expression through the hooks of the
	/// environment.
	///
	/// @param[in] expr - expression
	pub fn eval(&mut self, expr: &Expr) -> Result<Value, EvalError> {
		match self.eval_kind(expr) {
			Err(EvalError {
				kind: EvalErrorKind::NotConcrete { .. } | EvalErrorKind::Undecidable { .. },
				..
			}) if self.lenient => Ok(Value::Unknown),
			result => result,
		}
	}

	fn eval_kind(&mut self, expr: &Expr) -> Result<Value, EvalError> {
		self.step(expr.span)?;
		let span = expr.span;
		let at = |kind: EvalErrorKind| EvalError::new(kind, span);
		match &expr.kind {
			ExprKind::Int(value) => Ok(Value::Int(Int::Concrete(*value))),
			ExprKind::Float(value) => Ok(Value::Float(FloatValue::Concrete(*value))),
			ExprKind::Str(literal) => Ok(Value::Str(literal.value.clone())),
			ExprKind::Symbol(name) => Ok(Value::Symbol(name.clone())),
			ExprKind::Bool(value) => Ok(Value::Bool(Some(*value))),
			ExprKind::Nothing => Ok(Value::Nothing),
			ExprKind::End => match self.ends.last() {
				Some(end) => Ok(Value::Int(end.clone())),
				None => Err(at(EvalErrorKind::NotStatic { what: "`end` outside an index".into() })),
			},
			ExprKind::Name(name) => self.name(name, span),
			ExprKind::Paren(inner) => self.eval(inner),
			ExprKind::Tuple(items) => {
				items.iter().map(|item| self.eval(item)).collect::<Result<_, _>>().map(Value::Tuple)
			}
			ExprKind::Shape(shape) => self.eval_shape(shape).map(Value::Shape),
			ExprKind::Unary { op, operand } => {
				let value = self.eval(operand)?;
				if let Value::Tensor(_) = value {
					return self.env.tensor_operator(TensorOperator::Unary(*op), &[value], span);
				}
				ops::unary(*op, &value).map_err(at)
			}
			ExprKind::Binary { op: op @ (BinaryOp::And | BinaryOp::Or), lhs, rhs } => {
				// short-circuit like Julia: the right side of `false && ...` is not evaluated
				let left = self.eval(lhs)?;
				let and = *op == BinaryOp::And;
				if left == Value::Bool(Some(!and)) {
					return Ok(left);
				}
				let right = self.eval(rhs)?;
				self.binary(*op, left, right, span)
			}
			ExprKind::Binary { op, lhs, rhs } => {
				let left = self.eval(lhs)?;
				let right = self.eval(rhs)?;
				self.binary(*op, left, right, span)
			}
			ExprKind::Juxtapose { coefficient, operand } => {
				let left = self.eval(coefficient)?;
				let right = self.eval(operand)?;
				self.binary(BinaryOp::Mul, left, right, span)
			}
			ExprKind::Range { start, step, stop } => {
				let start = self.int(start, "a range bound")?;
				let step = match step {
					Some(step) => self.int(step, "the step of a range")?,
					None => Int::Concrete(1),
				};
				let stop = self.int(stop, "a range bound")?;
				Ok(Value::Range(RangeValue { start, step, stop }))
			}
			ExprKind::Call { callee, args } => self.call(callee, args, span),
			ExprKind::Index { base, indices } => self.index(base, indices, span),
			ExprKind::Member { base, name } => self.member(base, name, span),
			ExprKind::Transpose(inner) => match self.eval(inner)? {
				value @ Value::Tensor(_) => {
					self.env.tensor_operator(TensorOperator::Transpose, &[value], span)
				}
				Value::Unknown if self.lenient => Ok(Value::Unknown),
				_ => Err(at(EvalErrorKind::NotStatic { what: "a transpose `'`".to_owned() })),
			},
			ExprKind::Splat(_) => Err(at(EvalErrorKind::NotStatic { what: "a splat".to_owned() })),
		}
	}

	/// Applies a binary operator; with a tensor operand through the environment.
	fn binary(
		&mut self,
		op: BinaryOp,
		left: Value,
		right: Value,
		span: Span,
	) -> Result<Value, EvalError> {
		if matches!(left, Value::Tensor(_)) || matches!(right, Value::Tensor(_)) {
			return self.env.tensor_operator(TensorOperator::Binary(op), &[left, right], span);
		}
		ops::binary(op, &left, &right).map_err(|kind| EvalError::new(kind, span))
	}

	/// Evaluates a static expression inside an index, where `end` is `end`.
	///
	/// @param[in] expr - index expression
	/// @param[in] end - size of the indexed axis
	pub fn eval_with_end(&mut self, expr: &Expr, end: Int) -> Result<Value, EvalError> {
		self.ends.push(end);
		let result = self.eval(expr);
		self.ends.pop();
		result
	}

	fn int(&mut self, expr: &Expr, context: &str) -> Result<Int, EvalError> {
		match self.eval(expr)? {
			Value::Int(value) => Ok(value),
			Value::Unknown => Ok(Int::Unknown),
			other => Err(EvalError::new(type_mismatch(context, "an `int`", &other), expr.span)),
		}
	}

	fn name(&mut self, name: &str, span: Span) -> Result<Value, EvalError> {
		if let Some(value) = self.lookup(name) {
			return Ok(value.clone());
		}
		if name == "_" {
			return Err(EvalError::new(EvalErrorKind::NotStatic { what: "`_`".into() }, span));
		}
		let resolved = self.env.resolve(name);
		self.resolved_value(resolved, name, span)
	}

	fn resolved_value(
		&mut self,
		resolved: Resolved,
		name: &str,
		span: Span,
	) -> Result<Value, EvalError> {
		match resolved {
			Resolved::Value(value) => Ok(value),
			Resolved::Function(Function::Builtin(Builtin::Inf)) => {
				Ok(Value::Float(FloatValue::Concrete(f64::INFINITY)))
			}
			Resolved::Function(_) => {
				let what = format!("the function `{name}` without a call");
				Err(EvalError::new(EvalErrorKind::NotStatic { what }, span))
			}
			Resolved::Definition(id) => self.env.call(id, CallKind::Bare, Vec::new(), span),
			Resolved::NotFound => {
				Err(EvalError::new(EvalErrorKind::UnknownName { name: name.to_owned() }, span))
			}
		}
	}

	/// Resolves `alias.name` if `base` is a module alias.
	fn qualified(&mut self, base: &Expr, name: &Ident) -> Option<Resolved> {
		match &base.kind {
			ExprKind::Name(alias) if self.lookup(alias).is_none() => {
				self.env.resolve_qualified(alias, &name.name)
			}
			_ => None,
		}
	}

	fn member(&mut self, base: &Expr, name: &Ident, span: Span) -> Result<Value, EvalError> {
		if let Some(resolved) = self.qualified(base, name) {
			return self.resolved_value(resolved, &name.name, span);
		}
		let value = self.eval(base)?;
		self.env.member(&value, name, span)
	}

	/// Evaluates a shape literal (spec §7.1); splats of shapes and of tuples of ints are expanded.
	///
	/// @param[in] shape - shape literal
	pub fn eval_shape(&mut self, shape: &Shape) -> Result<ShapeValue, EvalError> {
		let mut head: Option<Vec<Int>> = None;
		let mut dims = Vec::with_capacity(shape.dims.len());
		// a second gap of unknown length loses the dims between the gaps
		let gap = |head: &mut Option<Vec<Int>>, dims: &mut Vec<Int>| {
			if head.is_none() {
				*head = Some(std::mem::take(dims));
			} else {
				dims.clear();
			}
		};
		for dim in &shape.dims {
			match dim {
				Dim::Expr(expr) => match self.eval(expr)? {
					// spec §7.4: in the definition view a dim whose static value is unknown is
					// opaque, so that only `_` dims count as unknown (`Reshape` fills one of them)
					Value::Unknown | Value::Int(Int::Unknown) => match self.next_opaque {
						Some(id) => {
							self.next_opaque = Some(id.saturating_add(1));
							dims.push(Int::opaque(id, &format_expr(expr)))
						}
						None => dims.push(Int::Unknown),
					},
					Value::Int(value) => dims.push(value),
					other => {
						let kind = type_mismatch("a dim", "an `int`", &other);
						return Err(EvalError::new(kind, expr.span));
					}
				},
				Dim::Unknown(_) => dims.push(Int::Unknown),
				Dim::Any(_) => gap(&mut head, &mut dims),
				Dim::Variadic(ident) => {
					let value = self.name(&ident.name, ident.span)?;
					let splat = ops::as_dims(&value, &format!("the splat `{}...`", ident.name))
						.map_err(|kind| EvalError::new(kind, ident.span))?;
					match splat {
						ShapeValue::Ranked(more) => dims.extend(more),
						ShapeValue::Unranked { head: before, tail } => {
							dims.extend(before);
							gap(&mut head, &mut dims);
							dims.extend(tail);
						}
					}
				}
			}
		}
		Ok(match head {
			Some(head) => ShapeValue::Unranked { head, tail: dims },
			None => ShapeValue::Ranked(dims),
		})
	}

	fn index(&mut self, base: &Expr, indices: &[Index], span: Span) -> Result<Value, EvalError> {
		let value = self.eval(base)?;
		let end = match &value {
			Value::Tuple(items) => Int::Concrete(i64::try_from(items.len()).unwrap_or(i64::MAX)),
			Value::Shape(ShapeValue::Ranked(dims)) => {
				Int::Concrete(i64::try_from(dims.len()).unwrap_or(i64::MAX))
			}
			Value::Shape(ShapeValue::Unranked { .. }) | Value::Unknown => Int::Unknown,
			Value::Tensor(tensor) => return self.tensor_index(*tensor, indices, span),
			other => {
				let kind = type_mismatch("indexing", "a tuple or a shape", other);
				return Err(EvalError::new(kind, base.span));
			}
		};
		let [Index::Expr(index)] = indices else {
			let kind = type_mismatch("indexing", "one index", &value);
			return Err(EvalError::new(kind, span));
		};
		let argument = match self.eval_with_end(index, end)? {
			Value::Range(range) => IndexArg::Slice { range, to_end: stops_at_end(index) },
			other => IndexArg::Single(other),
		};
		match ops::index(&value, &argument) {
			Err(EvalErrorKind::NotConcrete { .. }) if self.lenient => Ok(Value::Unknown),
			result => result.map_err(|kind| EvalError::new(kind, index.span)),
		}
	}

	/// Evaluates the indices of a tensor, with `end` the size of the indexed axis (spec §11).
	fn tensor_index(
		&mut self,
		tensor: TensorRef,
		indices: &[Index],
		span: Span,
	) -> Result<Value, EvalError> {
		let shape = self.env.shape_of(tensor);
		let rest = indices.iter().position(|index| matches!(index, Index::Rest(_)));
		let mut evaluated = Vec::with_capacity(indices.len());
		for (position, index) in indices.iter().enumerate() {
			let expr = match index {
				Index::Full(_) => {
					evaluated.push(TensorIndex::Full);
					continue;
				}
				Index::Rest(_) => {
					evaluated.push(TensorIndex::Rest);
					continue;
				}
				Index::Expr(expr) => expr,
			};
			// axes after `...` count from the end
			let end = match rest {
				Some(rest) if position > rest => {
					let from_end = indices.len() - position;
					dim_from_end(&shape, from_end)
				}
				_ => dim_from_start(&shape, position),
			};
			let index = match self.eval_with_end(expr, end)? {
				Value::Range(range) => TensorIndex::Slice { range, to_end: stops_at_end(expr) },
				other => TensorIndex::Single(other),
			};
			evaluated.push(index);
		}
		self.env.tensor_index(tensor, evaluated, span)
	}

	// --- calls ---

	fn call(&mut self, callee: &Expr, args: &Args, span: Span) -> Result<Value, EvalError> {
		let resolved = match &callee.kind {
			ExprKind::Name(name) => match self.lookup(name) {
				Some(value) => Resolved::Value(value.clone()),
				None => self.env.resolve(name),
			},
			ExprKind::Paren(inner) => return self.call(inner, args, span),
			ExprKind::Member { base, name } => match self.qualified(base, name) {
				Some(resolved) => resolved,
				None => Resolved::Value(self.eval(callee)?),
			},
			_ => Resolved::Value(self.eval(callee)?),
		};
		match resolved {
			Resolved::Function(function) => self.function(function, args, span),
			Resolved::Definition(id) => {
				let kind =
					if args.semicolon == Some(0) { CallKind::LayerValue } else { CallKind::Apply };
				let args = self.call_args(args)?;
				self.env.call(id, kind, args, span)
			}
			Resolved::Value(Value::Layer(layer)) => {
				let args = self.call_args(args)?;
				self.env.call_layer(layer, args, span)
			}
			Resolved::Value(Value::Unknown) if self.lenient => {
				self.call_args(args)?;
				Ok(Value::Unknown)
			}
			Resolved::Value(other) => {
				let kind = type_mismatch("a call", "a function or a definition", &other);
				Err(EvalError::new(kind, callee.span))
			}
			Resolved::NotFound => {
				let name = match &callee.kind {
					ExprKind::Name(name) => name.clone(),
					_ => String::new(),
				};
				Err(EvalError::new(EvalErrorKind::UnknownName { name }, callee.span))
			}
		}
	}

	fn call_args(&mut self, args: &Args) -> Result<Vec<CallArg>, EvalError> {
		let mut values = Vec::with_capacity(args.items.len());
		for arg in &args.items {
			match arg {
				Arg::Positional(Expr { kind: ExprKind::Splat(inner), span }) => {
					match self.eval(inner)? {
						Value::Tuple(items) => {
							values.extend(items.into_iter().map(|value| CallArg {
								name: None,
								value,
								span: *span,
								splat: false,
							}))
						}
						Value::Unknown if self.lenient => values.push(CallArg {
							name: None,
							value: Value::Unknown,
							span: *span,
							splat: true,
						}),
						other => {
							let kind = type_mismatch("a splat", "a tuple", &other);
							return Err(EvalError::new(kind, *span));
						}
					}
				}
				Arg::Positional(expr) => {
					let value = self.eval(expr)?;
					values.push(CallArg { name: None, value, span: expr.span, splat: false });
				}
				Arg::Named { name, value, .. } => {
					let evaluated = self.eval(value)?;
					values.push(CallArg {
						name: Some(name.clone()),
						value: evaluated,
						span: name.span.to(value.span),
						splat: false,
					});
				}
			}
		}
		Ok(values)
	}

	/// Evaluates the positional arguments of a builtin or math function.
	fn function_args(
		&mut self,
		name: &str,
		args: &Args,
		(min, max): (usize, usize),
		span: Span,
	) -> Result<Vec<Value>, EvalError> {
		let mut values = Vec::with_capacity(args.items.len());
		for arg in &args.items {
			match arg {
				Arg::Positional(expr) if !matches!(expr.kind, ExprKind::Splat(_)) => {
					values.push(self.eval(expr)?);
				}
				other => {
					let kind = EvalErrorKind::TypeMismatch {
						context: format!("`{name}`"),
						expected: "positional arguments".to_owned(),
						found: "a named or splatted argument".to_owned(),
					};
					return Err(EvalError::new(kind, other.span()));
				}
			}
		}
		if values.len() < min || values.len() > max {
			let kind = EvalErrorKind::TypeMismatch {
				context: format!("`{name}`"),
				expected: if min == max {
					format!("{min} arguments")
				} else {
					format!("at least {min} arguments")
				},
				found: values.len().to_string(),
			};
			return Err(EvalError::new(kind, span));
		}
		Ok(values)
	}

	fn function(
		&mut self,
		function: Function,
		args: &Args,
		span: Span,
	) -> Result<Value, EvalError> {
		let at = |kind: EvalErrorKind| EvalError::new(kind, span);
		let builtin = match function {
			Function::Math(math) => {
				let arity = (math.arity(), math.arity());
				let values = self.function_args(math.name(), args, arity, span)?;
				if values.iter().any(|value| matches!(value, Value::Tensor(_))) {
					return self.env.tensor_operator(TensorOperator::Math(math), &values, span);
				}
				return ops::math_function(math, &values).map_err(at);
			}
			Function::Builtin(Builtin::Rearrange) => return self.rearrange(args, span),
			Function::Builtin(builtin) => builtin,
		};
		let Some(arity) = builtin.arity() else {
			let what = format!("the call of the constant `{}`", builtin.name());
			return Err(at(EvalErrorKind::NotStatic { what }));
		};
		let values = self.function_args(builtin.name(), args, arity, span)?;
		let arg = |index: usize| values.get(index).cloned().unwrap_or(Value::Nothing);
		match builtin {
			Builtin::Len => ops::len(&arg(0)),
			Builtin::Size => match arg(0) {
				Value::Tensor(tensor) => {
					let shape = self.env.shape_of(tensor);
					match (ops::size(&shape, &arg(1)), arg(1)) {
						(Ok(Value::Int(Int::Unknown)), Value::Int(Int::Concrete(axis))) => Ok(self
							.env
							.runtime_size(tensor, axis)
							.map_or(Value::Int(Int::Unknown), Value::Int)),
						(size, _) => size,
					}
				}
				Value::Unknown => Ok(Value::Unknown),
				other => Err(type_mismatch("`size`", "a tensor", &other)),
			},
			Builtin::IsNothing => Ok(Value::Bool(match arg(0) {
				Value::Unknown => None,
				value => Some(value == Value::Nothing),
			})),
			Builtin::IfElse => ops::if_else(&arg(0), &arg(1), &arg(2)),
			Builtin::Zip => ops::zip(&values),
			Builtin::Enumerate => ops::enumerate(&arg(0)),
			Builtin::Prod => ops::reduce(&arg(0), true),
			Builtin::Sum => ops::reduce(&arg(0), false),
			Builtin::Known => ops::known(&arg(0)),
			Builtin::Fill => ops::fill(&arg(0), &arg(1)),
			Builtin::Broadcast => ops::broadcast(&values),
			Builtin::Dims => match arg(0) {
				Value::Tensor(tensor) => Ok(Value::Shape(self.env.shape_of(tensor))),
				other => ops::array_dims(&other).map(Value::Shape),
			},
			Builtin::Remove => ops::remove(&arg(0), &arg(1)),
			Builtin::Div => ops::binary(BinaryOp::FloorDiv, &arg(0), &arg(1)),
			Builtin::Cdiv => match (arg(0), arg(1)) {
				(Value::Int(a), Value::Int(b)) => a.ceil_div(&b).map(Value::Int).map_err(|error| {
					EvalErrorKind::Arith { error, operation: format!("`cdiv({a}, {b})`") }
				}),
				// `⌈a / b⌉` of floats is `-⌊-a / b⌋`
				(a, b) => ops::unary(UnaryOp::Neg, &a)
					.and_then(|a| ops::binary(BinaryOp::FloorDiv, &a, &b))
					.and_then(|quotient| ops::unary(UnaryOp::Neg, &quotient)),
			},
			Builtin::Spread => ops::spread(&arg(0), &arg(1)),
			Builtin::Inf => Ok(Value::Float(FloatValue::Concrete(f64::INFINITY))),
			Builtin::Rearrange => Ok(Value::Unknown),
		}
		.map_err(at)
	}

	/// `Rearrange(x, from, to)` (spec §7.5): the patterns are no values, the environment solves
	/// them for the shape of `x`.
	fn rearrange(&mut self, args: &Args, span: Span) -> Result<Value, EvalError> {
		// the static semantics report calls that break the rules of the patterns
		let [Arg::Positional(x), Arg::Positional(from), Arg::Positional(to)] =
			args.items.as_slice()
		else {
			return Ok(Value::Unknown);
		};
		let Ok(patterns) = Patterns::parse(from, to) else { return Ok(Value::Unknown) };
		match self.eval(x)? {
			Value::Tensor(tensor) => self.env.rearrange(tensor, patterns, span),
			Value::Unknown => Ok(Value::Unknown),
			other => Err(EvalError::new(type_mismatch("`Rearrange`", "a tensor", &other), x.span)),
		}
	}

	// --- statements ---

	/// Decides a static condition that must be concrete (static `if`, spec §7.4).
	///
	/// @param[in] condition - condition expression
	/// @param[in] context - what needs it, e.g. "the condition of `if`"
	pub fn condition(&mut self, condition: &Expr, context: &str) -> Result<bool, EvalError> {
		match self.eval(condition)? {
			Value::Bool(Some(value)) => Ok(value),
			Value::Bool(None) | Value::Unknown => Err(EvalError::new(
				EvalErrorKind::Undecidable { context: context.to_owned() },
				condition.span,
			)),
			other => {
				Err(EvalError::new(type_mismatch(context, "a `bool`", &other), condition.span))
			}
		}
	}

	/// Checks `assert condition, message` (spec §12.9): a false condition is an error, an
	/// undecidable one a warning.
	pub fn assert(
		&mut self,
		condition: &Expr,
		message: Option<&StrLit>,
		span: Span,
	) -> Result<(), EvalError> {
		let message = message.map(|literal| literal.value.clone());
		match self.eval(condition)? {
			Value::Bool(Some(true)) => Ok(()),
			Value::Bool(Some(false)) => {
				Err(EvalError::new(EvalErrorKind::AssertFailed { message }, condition.span))
			}
			Value::Bool(None) | Value::Unknown => {
				self.warnings.push(EvalWarning::UndecidableAssert { span, message });
				Ok(())
			}
			other => Err(EvalError::new(
				type_mismatch("the condition of `assert`", "a `bool`", &other),
				condition.span,
			)),
		}
	}

	/// Binds a `let` or `for` pattern, destructuring tuples and shapes of known rank.
	pub fn bind_pattern(&mut self, pattern: &Pattern, value: Value) -> Result<(), EvalError> {
		match pattern {
			Pattern::Name(ident) => {
				if ident.name != "_" {
					self.bind(&ident.name, value);
				}
				Ok(())
			}
			Pattern::Tuple(patterns, span) => {
				let items = match value {
					Value::Tuple(items) => items,
					Value::Shape(ShapeValue::Ranked(dims)) => {
						dims.into_iter().map(Value::Int).collect()
					}
					Value::Unknown if self.lenient => vec![Value::Unknown; patterns.len()],
					other => {
						let kind = EvalErrorKind::Destructure {
							names: patterns.len(),
							found: other.to_string(),
						};
						return Err(EvalError::new(kind, *span));
					}
				};
				if items.len() != patterns.len() {
					let kind = EvalErrorKind::Destructure {
						names: patterns.len(),
						found: Value::Tuple(items).to_string(),
					};
					return Err(EvalError::new(kind, *span));
				}
				for (pattern, item) in patterns.iter().zip(items) {
					self.bind_pattern(pattern, item)?;
				}
				Ok(())
			}
		}
	}

	/// Evaluates `let pattern = value`, with a static `for` loop as value (spec §12.5).
	pub fn let_stmt(&mut self, pattern: &Pattern, value: &AstValue) -> Result<(), EvalError> {
		match value {
			AstValue::Expr(expr) => {
				let value = self.eval(expr)?;
				self.bind_pattern(pattern, value)
			}
			AstValue::Loop(lp) => {
				// several results (`yield (a, b)`) destructure like a tuple
				let value = match <[Value; 1]>::try_from(self.for_loop(lp)?.results) {
					Ok([single]) => single,
					Err(results) => Value::Tuple(results),
				};
				self.bind_pattern(pattern, value)
			}
		}
	}

	/// Runs a static `for` loop with `yield` and collects its results (spec §12.4, §12.5).
	///
	/// @param[in] lp - loop of a `let`
	pub fn for_loop(&mut self, lp: &Loop) -> Result<LoopResult, EvalError> {
		let LoopKind::For { pattern, iterable } = &lp.kind else {
			let what = "a `scan` or `while` loop".to_owned();
			return Err(EvalError::new(EvalErrorKind::NotStatic { what }, lp.span));
		};
		let items = self.eval(iterable)?;
		let items =
			ops::elements(&items, "`for`").map_err(|kind| EvalError::new(kind, iterable.span))?;
		let mut columns: Vec<Vec<Value>> = Vec::new();
		for item in items {
			self.step(lp.span)?;
			self.push_frame();
			self.yields.push(None);
			let result = self.bind_pattern(pattern, item).and_then(|()| self.block(&lp.body.stmts));
			let yielded = self.yields.pop().flatten();
			self.pop_frame();
			result?;
			let yielded = yielded.unwrap_or_default();
			if columns.is_empty() {
				columns = vec![Vec::new(); yielded.len()];
			}
			for (column, value) in columns.iter_mut().zip(yielded) {
				column.push(value);
			}
		}
		if columns.is_empty() {
			columns = vec![Vec::new(); yield_count(&lp.body.stmts)];
		}
		Ok(LoopResult { results: columns.into_iter().map(Value::Tuple).collect() })
	}

	/// Runs static statements: docstrings, `let`, `assert`, static `if`, `group` and `yield`.
	///
	/// @param[in] stmts - statements of a `let`-bound `for` body
	pub fn block(&mut self, stmts: &[Stmt]) -> Result<(), EvalError> {
		for stmt in stmts {
			match &stmt.kind {
				StmtKind::Doc(_) => {}
				StmtKind::Let { pattern, value } => self.let_stmt(pattern, value)?,
				StmtKind::Assert { condition, message } => {
					self.assert(condition, message.as_ref(), stmt.span)?;
				}
				StmtKind::If(conditional) => self.static_if(conditional)?,
				StmtKind::Group { body, .. } => self.block(&body.stmts)?,
				StmtKind::Yield(expr) => {
					// spec §12.4: `yield (a, b)` gives two results
					let values = match &expr.kind {
						ExprKind::Tuple(items) => {
							items.iter().map(|item| self.eval(item)).collect::<Result<_, _>>()?
						}
						_ => vec![self.eval(expr)?],
					};
					if let Some(slot) = self.yields.last_mut() {
						*slot = Some(values);
					}
				}
				_ => {
					let what = "a tensor statement".to_owned();
					return Err(EvalError::new(EvalErrorKind::NotStatic { what }, stmt.span));
				}
			}
		}
		Ok(())
	}

	fn static_if(&mut self, conditional: &Conditional) -> Result<(), EvalError> {
		if self.condition(&conditional.condition, "the condition of `if`")? {
			return self.block(&conditional.then_body.stmts);
		}
		match &conditional.else_branch {
			Some(Else::Block(block)) => self.block(&block.stmts),
			Some(Else::Chain(chain)) => self.static_if(chain),
			None => Ok(()),
		}
	}
}

/// Returns `true` if a range index stops at `end` (spec §11).
fn stops_at_end(index: &Expr) -> bool {
	let mut expr = index;
	while let ExprKind::Paren(inner) = &expr.kind {
		expr = inner;
	}
	matches!(&expr.kind, ExprKind::Range { stop, .. } if stop.kind == ExprKind::End)
}

/// Dim `position` of a shape, `_` if not known.
fn dim_from_start(shape: &ShapeValue, position: usize) -> Int {
	let dims = match shape {
		ShapeValue::Ranked(dims) => dims,
		ShapeValue::Unranked { head, .. } => head,
	};
	dims.get(position).cloned().unwrap_or(Int::Unknown)
}

/// Dim `k` counted from the end (`1` is the last dim), `_` if not known.
fn dim_from_end(shape: &ShapeValue, k: usize) -> Int {
	let dims = match shape {
		ShapeValue::Ranked(dims) => dims,
		ShapeValue::Unranked { tail, .. } => tail,
	};
	dims.len().checked_sub(k).and_then(|i| dims.get(i)).cloned().unwrap_or(Int::Unknown)
}

/// Number of results of the `yield` at the top level of a loop body (a `group` is no nesting).
fn yield_count(stmts: &[Stmt]) -> usize {
	stmts
		.iter()
		.find_map(|stmt| match &stmt.kind {
			StmtKind::Yield(Expr { kind: ExprKind::Tuple(items), .. }) => Some(items.len()),
			StmtKind::Yield(_) => Some(1),
			StmtKind::Group { body, .. } => Some(yield_count(&body.stmts)).filter(|n| *n > 0),
			_ => None,
		})
		.unwrap_or(1)
}

/// Requires a concrete `int` (static control, spec §7.4).
///
/// @param[in] value - value
/// @param[in] context - what needs it, e.g. "the end of a range"
pub fn concrete_int(value: &Value, context: &str) -> Result<i64, EvalErrorKind> {
	match value {
		Value::Int(Int::Concrete(value)) => Ok(*value),
		Value::Int(other) => Err(not_concrete(context, other)),
		Value::Unknown => Err(not_concrete(context, value)),
		other => Err(type_mismatch(context, "an `int`", other)),
	}
}
