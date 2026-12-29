//! Expressions of the checker: name resolution (spec §4, §6.1), operator dispatch by value kind
//! with the guard rails of spec §8.1/§8.2, static typing of static expressions (spec §5.2, §6.4),
//! call binding (spec §9.1), layer values (spec §9.2, §9.3), member paths (spec §9.2), indexing
//! (spec §11) and the builtin static functions.

use super::builtins::{Builtin, STATIC_MATH};
use super::check::{Binding, Checker, Class, LayerValue, Value, join_values};
use super::members::{Member, members};
use super::signature::{HParamInfo, InputInfo, quoted_list};
use super::types::{Fit, Ty, TypeSpec, fits, join_types};
use crate::ast::{Arg, Args, BinaryOp, Expr, ExprKind, Ident, Index, UnaryOp};
use crate::diag::{Code, Diagnostic};
use crate::modules::{DefinitionId, Lookup, ModuleKey, QualifiedLookup, StdModule};
use crate::source::Span;
use crate::token::{Keyword, Spelling};

/// Result of a global lookup.
enum Global {
	Definition(DefinitionId),
	Builtin(Builtin),
	Alias,
	/// An error was reported.
	Reported,
	NotFound,
}

/// What a call calls.
enum Callee {
	Definition(DefinitionId),
	Builtin(Builtin),
	Layer(LayerValue),
	/// An error was reported, or the callee is not known.
	Unknown,
}

/// How a call to a definition binds its arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
	/// `Name(args)`: applies the definition.
	Apply,
	/// `Name(; hparams)`: makes a layer value (spec §9.2).
	Template,
	/// Calls a layer value: tensor arguments only (spec §9.3).
	Instance,
}

/// An evaluated call argument.
struct ArgValue<'e> {
	name: Option<&'e Ident>,
	value: Value,
	splat: bool,
	span: Span,
}

/// Result of a call.
struct CallResult {
	value: Value,
	/// The applied definition, for output selection with `.name`.
	definition: Option<DefinitionId>,
}

/// A step of a member path (spec §9.2).
enum PathNode {
	Instance(Option<DefinitionId>),
	InstanceTuple(Option<DefinitionId>),
	/// A `param` or `state`.
	Tensor,
	Unknown,
}

impl Checker<'_> {
	/// Checks an expression and returns its value.
	pub(super) fn expr(&mut self, expr: &Expr) -> Value {
		let span = expr.span;
		match &expr.kind {
			ExprKind::Int(_) => Value::Static(Ty::Int),
			ExprKind::Float(_) => Value::Static(Ty::Float),
			ExprKind::Str(_) => Value::Static(Ty::String),
			ExprKind::Symbol(name) => Value::Static(Ty::Symbol(Some(name.clone()))),
			ExprKind::Bool(_) => Value::Static(Ty::Bool),
			ExprKind::Nothing => Value::Static(Ty::Nothing),
			ExprKind::End => {
				if self.index_depth == 0 {
					self.error(
						Code::MisplacedPlaceholder,
						span,
						"`end` is only allowed inside an index",
					);
				}
				Value::Static(Ty::Int)
			}
			ExprKind::Name(name) => self.name_value(name, span),
			ExprKind::Paren(inner) => self.expr(inner),
			ExprKind::Tuple(items) => self.tuple(items, span),
			ExprKind::Shape(shape) => {
				self.shape_value(shape);
				Value::Static(Ty::Shape)
			}
			ExprKind::Unary { op, operand } => self.unary(*op, operand, span),
			ExprKind::Binary { op, lhs, rhs } => {
				let left = self.operand(lhs);
				let right = self.operand(rhs);
				self.binary(*op, &left, &right, span)
			}
			ExprKind::Juxtapose { coefficient, operand } => {
				let left = self.operand(coefficient);
				let right = self.operand(operand);
				self.binary(BinaryOp::Mul, &left, &right, span)
			}
			ExprKind::Range { start, step, stop } => {
				let bounds = [Some(start), step.as_ref(), Some(stop)];
				for bound in bounds.into_iter().flatten() {
					let value = self.operand(bound);
					self.expect_int(&value, bound.span, "a range bound");
				}
				Value::Static(Ty::Range)
			}
			ExprKind::Call { callee, args } => self.call(callee, args, span).value,
			ExprKind::Index { base, indices } => self.index(base, indices),
			ExprKind::Member { base, name } => self.member(expr, base, name),
			ExprKind::Transpose(inner) => {
				let value = self.operand(inner);
				match value {
					Value::Tensor | Value::Unknown => value,
					other => {
						self.error(
							Code::ExpectedTensor,
							span,
							format!("transpose `'` needs a tensor, found {}", other.describe()),
						);
						Value::Unknown
					}
				}
			}
			// the parser reports splats outside call arguments and shapes
			ExprKind::Splat(inner) => {
				self.expr(inner);
				Value::Unknown
			}
		}
	}

	/// Checks an expression that must give one value: reports several results (spec §9.1).
	pub(super) fn operand(&mut self, expr: &Expr) -> Value {
		let value = self.expr(expr);
		if let Value::Multi { .. } = value {
			self.multi_value(&value, expr.span);
			return Value::Unknown;
		}
		value
	}

	fn expect_int(&mut self, value: &Value, span: Span, what: &str) {
		match value {
			Value::Static(Ty::Int | Ty::Unknown) | Value::Unknown => {}
			Value::Static(ty) => {
				self.error(Code::TypeMismatch, span, format!("{what} must be `int`, found `{ty}`"))
			}
			other => self.error(
				Code::ExpectedStatic,
				span,
				format!("{what} must be a static `int`, found {}", other.describe()),
			),
		}
	}

	// --- names (spec §4, §6.1) ---

	/// Resolves a name used as a value.
	pub(super) fn name_value(&mut self, name: &str, span: Span) -> Value {
		if name == "_" {
			self.push(
				Diagnostic::new(Code::MisplacedPlaceholder, span, "`_` is not a value")
					.with_note("`_` discards an assignment target or marks an unknown dim"),
			);
			return Value::Unknown;
		}
		if let Some(value) = self.hidden_hparam(name, span) {
			return value;
		}
		if let Some(binding) = self.lookup(name) {
			return binding.value.clone();
		}
		if let Some(value) = self.annotation_value(name) {
			return value;
		}
		match self.global(name, span) {
			Global::Definition(id) => self.bare_layer_value(id, span),
			Global::Builtin(Builtin::Inf) => Value::Static(Ty::Float),
			Global::Builtin(builtin) => {
				self.push(
					Diagnostic::new(
						Code::NotAValue,
						span,
						format!("`{}` is a builtin function and must be called", builtin.name()),
					)
					.with_help(format!("call it: `{}(...)`", builtin.name())),
				);
				Value::Unknown
			}
			Global::Alias => {
				self.alias_not_value(name, span);
				Value::Unknown
			}
			Global::Reported => Value::Unknown,
			Global::NotFound => {
				self.unknown_name(name, span);
				Value::Unknown
			}
		}
	}

	/// spec §5.1: a default refers only to earlier hyper-parameters.
	fn hidden_hparam(&mut self, name: &str, span: Span) -> Option<Value> {
		let from = self.hidden_from?;
		let signature = self.own_signature()?;
		let (index, _) = signature.hparam(name)?;
		if index < from {
			return None;
		}
		let current = signature.hparams.get(from).map_or("", |h| h.name.as_str());
		let message = if index == from {
			format!("the default of `{current}` refers to itself")
		} else {
			format!("the default of `{current}` refers to the later hyper-parameter `{name}`")
		};
		self.push(Diagnostic::new(Code::ForwardDefault, span, message).with_note(
			"a default may refer to earlier hyper-parameters and to shape symbols of the inputs",
		));
		Some(Value::Unknown)
	}

	fn alias_not_value(&mut self, name: &str, span: Span) {
		self.push(
			Diagnostic::new(
				Code::NotAValue,
				span,
				format!("`{name}` is a module alias, not a value"),
			)
			.with_help(format!("use a definition of the module: `{name}.Name`")),
		);
	}

	/// Looks up a top-level name: definitions and imports, then builtins (spec §4, §6.4).
	fn global(&mut self, name: &str, span: Span) -> Global {
		let program = self.program;
		match program.lookup(self.id.module, name) {
			Lookup::Found(id) => Global::Definition(id),
			Lookup::Ambiguous(imports) => {
				let mut diagnostic = Diagnostic::new(
					Code::AmbiguousName,
					span,
					format!("`{name}` is ambiguous: several imports provide it"),
				);
				for imported in imports {
					let module = program
						.module(imported.definition.module)
						.map_or("", |module| module.key.display_name());
					diagnostic = diagnostic.with_label(imported.span, format!("from `{module}`"));
				}
				self.push(diagnostic.with_help(format!(
					"import `{name}` from one module only, or import a module `as` an alias and write `alias.{name}`"
				)));
				Global::Reported
			}
			Lookup::NotFound => {
				if let Some(builtin) = Builtin::from_name(name) {
					Global::Builtin(builtin)
				} else if self.is_alias(name) {
					Global::Alias
				} else {
					Global::NotFound
				}
			}
		}
	}

	fn is_alias(&self, name: &str) -> bool {
		self.program.module(self.id.module).is_some_and(|module| module.scope.alias(name).is_some())
	}

	/// Returns the alias if `base` is the alias of `alias.Name` (and no local value).
	fn alias_base<'e>(&self, base: &'e Expr) -> Option<&'e str> {
		match &base.kind {
			ExprKind::Name(name) if self.lookup(name).is_none() && self.is_alias(name) => {
				Some(name.as_str())
			}
			_ => None,
		}
	}

	/// Resolves `alias.name` (spec §4).
	fn qualified(&mut self, alias: &str, name: &Ident) -> Option<DefinitionId> {
		let program = self.program;
		let module_name = |id| {
			program.module(id).map_or(String::new(), |module| module.key.display_name().to_owned())
		};
		match program.lookup_qualified(self.id.module, alias, &name.name) {
			QualifiedLookup::Found(id) => Some(id),
			QualifiedLookup::Private(id) => {
				self.push(
					Diagnostic::new(
						Code::PrivateImportedName,
						name.span,
						format!("`{}` is private to `{}`", name.name, module_name(id.module)),
					)
					.with_note("names starting with `_` are visible only in their own file"),
				);
				None
			}
			QualifiedLookup::NotFound(module) => {
				self.error(
					Code::UnknownImportedName,
					name.span,
					format!("`{}` is not defined in `{}`", name.name, module_name(module)),
				);
				None
			}
			QualifiedLookup::UnknownAlias => {
				self.unknown_name(alias, name.span);
				None
			}
		}
	}

	/// The bare name of a definition: the layer value with default hyper-parameters (spec §9.2).
	fn bare_layer_value(&mut self, id: DefinitionId, span: Span) -> Value {
		if let Some(signature) = self.signatures.get(&id) {
			for hparam in signature.hparams.iter().filter(|hparam| hparam.required()) {
				self.push(
					Diagnostic::new(
						Code::MissingArgument,
						span,
						format!(
							"the layer value `{}` needs the hyper-parameter `{}`",
							signature.name, hparam.name
						),
					)
					.with_help(format!(
						"configure it: `{}(; {}=...)`",
						signature.name, hparam.name
					)),
				);
			}
		}
		Value::Layer(LayerValue { definition: Some(id), shared: false })
	}

	// --- tuples and operators (spec §8) ---

	fn tuple(&mut self, items: &[Expr], span: Span) -> Value {
		let values: Vec<Value> = items.iter().map(|item| self.operand(item)).collect();
		if values.iter().all(|value| matches!(value, Value::Static(_))) {
			let types = values
				.into_iter()
				.map(|value| match value {
					Value::Static(ty) => ty,
					_ => Ty::Unknown,
				})
				.collect();
			return Value::Static(Ty::Tuple(types));
		}
		let known: Vec<&Value> = values.iter().filter(|value| **value != Value::Unknown).collect();
		if known.iter().all(|value| **value == Value::Tensor) && !known.is_empty() {
			return Value::TensorTuple;
		}
		if let Some(Value::Layer(first)) = known.first() {
			let mut layer = Value::Layer(*first);
			let mut all_layers = true;
			for value in &known {
				all_layers &= matches!(value, Value::Layer(_));
				layer = join_values(&layer, value);
			}
			if all_layers && let Value::Layer(layer) = layer {
				return Value::LayerTuple(layer);
			}
		}
		if known.is_empty() {
			return Value::Unknown;
		}
		let kinds: Vec<String> = known.iter().map(|value| value.describe()).collect();
		self.push(
			Diagnostic::new(
				Code::MixedTuple,
				span,
				"a tuple cannot mix tensors, static values and layer values",
			)
			.with_note(format!("its elements are {}", kinds.join(", "))),
		);
		Value::Unknown
	}

	fn unary(&mut self, op: UnaryOp, operand: &Expr, span: Span) -> Value {
		let value = self.operand(operand);
		match value {
			Value::Tensor | Value::Unknown => value,
			Value::Static(Ty::Unknown) => value,
			Value::Static(ty) => {
				let result = match op {
					UnaryOp::Neg | UnaryOp::Plus if ty.is_number() => Some(ty.clone()),
					UnaryOp::Not if ty == Ty::Bool => Some(Ty::Bool),
					UnaryOp::Sqrt if ty.is_number() => Some(Ty::Float),
					_ => None,
				};
				result.map(Value::Static).unwrap_or_else(|| {
					self.error(
						Code::InvalidOperands,
						span,
						format!("`{}` cannot be applied to `{ty}`", op.as_str()),
					);
					Value::Unknown
				})
			}
			other => {
				self.error(
					Code::InvalidOperands,
					span,
					format!("`{}` cannot be applied to {}", op.as_str(), other.describe()),
				);
				Value::Unknown
			}
		}
	}

	/// Dispatches a binary operator by the kinds of its operands (spec §8.1, §8.2).
	fn binary(&mut self, op: BinaryOp, left: &Value, right: &Value, span: Span) -> Value {
		for value in [left, right] {
			if !matches!(value, Value::Tensor | Value::Static(_) | Value::Unknown) {
				self.error(
					Code::InvalidOperands,
					span,
					format!("`{}` cannot be applied to {}", op.as_str(), value.describe()),
				);
				return Value::Unknown;
			}
		}
		let tensor = *left == Value::Tensor || *right == Value::Tensor;
		let unknown = *left == Value::Unknown || *right == Value::Unknown;
		if let Some(undotted) = undotted(op) {
			if !tensor {
				if unknown {
					return Value::Unknown;
				}
				self.push(
					Diagnostic::new(
						Code::DottedStaticOperands,
						span,
						format!("`{}` needs a tensor operand", op.as_str()),
					)
					.with_help(format!("use `{undotted}` for static values")),
				);
				return Value::Unknown;
			}
			self.static_operands_of_tensor_op(op, left, right, span);
			return Value::Tensor;
		}
		if !tensor {
			return match (left, right) {
				(Value::Static(a), Value::Static(b)) => {
					Value::Static(self.static_binary(op, a, b, span))
				}
				_ => Value::Unknown,
			};
		}
		match op {
			BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul => {
				self.static_operands_of_tensor_op(op, left, right, span);
				Value::Tensor
			}
			BinaryOp::Div if *right != Value::Tensor => {
				self.static_operands_of_tensor_op(op, left, right, span);
				Value::Tensor
			}
			BinaryOp::Div => {
				self.push(
					Diagnostic::new(
						Code::TensorDivision,
						span,
						"`/` divides by a static scalar, but the divisor is a tensor",
					)
					.with_help("use `./` for elementwise division"),
				);
				Value::Tensor
			}
			_ => {
				let mut diagnostic = Diagnostic::new(
					Code::StaticOnlyOperator,
					span,
					format!("`{}` is defined for static values only, not for tensors", op.as_str()),
				);
				if let Some(dotted) = dotted(op) {
					diagnostic = diagnostic.with_help(format!("use `{dotted}` for tensors"));
				}
				self.push(diagnostic);
				Value::Tensor
			}
		}
	}

	/// spec §8.1: a static operand of a tensor operator is a scalar.
	fn static_operands_of_tensor_op(
		&mut self,
		op: BinaryOp,
		left: &Value,
		right: &Value,
		span: Span,
	) {
		for value in [left, right] {
			if let Value::Static(ty) = value
				&& !matches!(ty, Ty::Int | Ty::Float | Ty::Bool | Ty::Unknown)
			{
				self.error(
					Code::InvalidOperands,
					span,
					format!(
						"`{}` cannot combine a tensor with `{ty}`; a static operand must be a scalar",
						op.as_str()
					),
				);
			}
		}
	}

	/// Returns the type of a static binary operation (spec §6.4).
	fn static_binary(&mut self, op: BinaryOp, a: &Ty, b: &Ty, span: Span) -> Ty {
		let unknown = *a == Ty::Unknown || *b == Ty::Unknown;
		let numbers = (a.is_number() || *a == Ty::Unknown) && (b.is_number() || *b == Ty::Unknown);
		let result = match op {
			BinaryOp::Add
			| BinaryOp::Sub
			| BinaryOp::Mul
			| BinaryOp::Div
			| BinaryOp::FloorDiv
			| BinaryOp::Rem
			| BinaryOp::Pow
				if numbers =>
			{
				Some(if unknown {
					Ty::Unknown
				} else if *a == Ty::Int && *b == Ty::Int {
					Ty::Int
				} else {
					Ty::Float
				})
			}
			BinaryOp::Eq | BinaryOp::NotEq(_) if unknown || comparable(a, b) => Some(Ty::Bool),
			BinaryOp::Less | BinaryOp::LessEq(_) | BinaryOp::Greater | BinaryOp::GreaterEq(_)
				if numbers =>
			{
				Some(Ty::Bool)
			}
			BinaryOp::And | BinaryOp::Or
				if matches!(a, Ty::Bool | Ty::Unknown) && matches!(b, Ty::Bool | Ty::Unknown) =>
			{
				Some(Ty::Bool)
			}
			_ => None,
		};
		result.unwrap_or_else(|| {
			self.error(
				Code::InvalidOperands,
				span,
				format!("`{}` cannot be applied to `{a}` and `{b}`", op.as_str()),
			);
			Ty::Unknown
		})
	}

	// --- calls (spec §9) ---

	fn call(&mut self, callee: &Expr, args: &Args, span: Span) -> CallResult {
		let target = self.callee(callee);
		if let Callee::Builtin(Builtin::Rearrange) = target {
			let value = self.rearrange(args, span);
			return CallResult { value, definition: None };
		}
		let values = self.eval_args(args);
		let unknown = CallResult { value: Value::Unknown, definition: None };
		match target {
			Callee::Definition(id) => {
				if let Some(arity) = self.static_math_arity(id)
					&& !values.iter().any(|arg| arg.value.is_tensor())
				{
					let value = self.static_math(id, arity, &values, span);
					return CallResult { value, definition: None };
				}
				if args.semicolon == Some(0) {
					self.bind_call(id, &values, span, Mode::Template);
					let layer = LayerValue { definition: Some(id), shared: false };
					return CallResult { value: Value::Layer(layer), definition: None };
				}
				self.bind_call(id, &values, span, Mode::Apply);
				CallResult { value: self.outputs_of(id), definition: Some(id) }
			}
			Callee::Layer(layer) => {
				if args.semicolon.is_some() {
					self.push(
						Diagnostic::new(
							Code::LayerValueArgument,
							args.span,
							"a layer value is called with tensor arguments only",
						)
						.with_help("configure the layer where the value is created"),
					);
				}
				match layer.definition {
					Some(id) => {
						self.bind_call(id, &values, span, Mode::Instance);
						CallResult { value: self.outputs_of(id), definition: Some(id) }
					}
					None => {
						for arg in values.iter().filter(|arg| arg.name.is_none() && !arg.splat) {
							self.tensor_argument(
								&arg.value,
								arg.span,
								"an argument of a layer value",
							);
						}
						unknown
					}
				}
			}
			Callee::Builtin(builtin) => {
				let value = self.builtin_call(builtin, args, &values, span);
				CallResult { value, definition: None }
			}
			Callee::Unknown => unknown,
		}
	}

	/// `Rearrange(x, from, to)` (spec §7.5): the patterns are no values; the names of `from` that
	/// are not bound yet become shape symbols of the definition.
	fn rearrange(&mut self, args: &Args, span: Span) -> Value {
		let name = crate::rearrange::NAME;
		let mut positional = Vec::with_capacity(args.items.len());
		for arg in &args.items {
			match arg {
				Arg::Positional(expr) if !matches!(expr.kind, ExprKind::Splat(_)) => {
					positional.push(expr)
				}
				other => {
					self.error(
						Code::UnknownArgument,
						other.span(),
						format!("`{name}` takes positional arguments only"),
					);
					return Value::Unknown;
				}
			}
		}
		if args.semicolon.is_some() {
			self.error(
				Code::UnknownArgument,
				args.span,
				format!("`{name}` takes positional arguments only"),
			);
			return Value::Unknown;
		}
		let [x, from, to] = positional.as_slice() else {
			let code =
				if positional.len() < 3 { Code::MissingArgument } else { Code::TooManyArguments };
			let message = format!("`{name}` takes 3 arguments, found {}", positional.len());
			self.push(
				Diagnostic::new(code, span, message)
					.with_help("write `Rearrange(x, [N, C, H, W], [N, H, W, C])`"),
			);
			return Value::Unknown;
		};
		match self.operand(x) {
			Value::Tensor | Value::Unknown => {}
			other => self.error(
				Code::ExpectedTensor,
				x.span,
				format!("`{name}` needs a tensor, found {}", other.describe()),
			),
		}
		let patterns = match crate::rearrange::Patterns::parse(from, to) {
			Ok(patterns) => patterns,
			Err(diagnostic) => {
				self.push(*diagnostic);
				return Value::Tensor;
			}
		};
		for ident in patterns.names() {
			let splat = patterns.is_splat(&ident.name);
			let expected = if splat { Ty::Shape } else { Ty::Int };
			match self.lookup(&ident.name).map(|binding| binding.value.clone()) {
				// spec §7.5: a bound name names the axis and checks its size
				Some(Value::Static(ty)) if ty == expected || ty == Ty::Unknown => {}
				Some(Value::Unknown) => {}
				Some(other) => {
					let kind = if splat { "dims (`shape`)" } else { "a dim (`int`)" };
					self.error(
						if other.is_tensor() { Code::ExpectedStatic } else { Code::TypeMismatch },
						ident.span,
						format!(
							"`{}` is {}, but a pattern name is {kind}",
							ident.name,
							other.describe()
						),
					);
				}
				None => {
					let value = Value::Static(expected);
					let binding = Binding { class: Class::ShapeSymbol, value, span: ident.span };
					self.insert(&ident.name, binding);
				}
			}
		}
		Value::Tensor
	}

	fn callee(&mut self, callee: &Expr) -> Callee {
		match &callee.kind {
			ExprKind::Paren(inner) => self.callee(inner),
			ExprKind::Name(name) => {
				if let Some(binding) = self.lookup(name).cloned() {
					return self.callable(binding.value, &format!("`{name}`"), callee.span);
				}
				match self.global(name, callee.span) {
					Global::Definition(id) => Callee::Definition(id),
					Global::Builtin(Builtin::Inf) => {
						self.error(
							Code::NotCallable,
							callee.span,
							"`inf` is a constant, not a function",
						);
						Callee::Unknown
					}
					Global::Builtin(builtin) => Callee::Builtin(builtin),
					Global::Alias => {
						self.alias_not_value(name, callee.span);
						Callee::Unknown
					}
					Global::Reported => Callee::Unknown,
					Global::NotFound => {
						self.unknown_name(name, callee.span);
						Callee::Unknown
					}
				}
			}
			ExprKind::Member { base, name } if self.alias_base(base).is_some() => {
				let alias = self.alias_base(base).unwrap_or_default();
				self.qualified(alias, name).map_or(Callee::Unknown, Callee::Definition)
			}
			_ => {
				let value = self.operand(callee);
				self.callable(value, "this expression", callee.span)
			}
		}
	}

	fn callable(&mut self, value: Value, what: &str, span: Span) -> Callee {
		match value {
			Value::Layer(layer) => Callee::Layer(layer),
			Value::Unknown => Callee::Unknown,
			other => {
				self.error(
					Code::NotCallable,
					span,
					format!("{what} is {}, which cannot be called", other.describe()),
				);
				Callee::Unknown
			}
		}
	}

	fn eval_args<'e>(&mut self, args: &'e Args) -> Vec<ArgValue<'e>> {
		args.items
			.iter()
			.map(|item| match item {
				Arg::Positional(Expr { kind: ExprKind::Splat(inner), span }) => {
					ArgValue { name: None, value: self.operand(inner), splat: true, span: *span }
				}
				Arg::Positional(expr) => ArgValue {
					name: None,
					value: self.operand(expr),
					splat: false,
					span: expr.span,
				},
				Arg::Named { name, value, .. } => ArgValue {
					name: Some(name),
					value: self.operand(value),
					splat: false,
					span: name.span.to(value.span),
				},
			})
			.collect()
	}

	/// Returns the value of an application of `id`: one tensor, several outputs, or a tuple of
	/// tensors for a variadic output (spec §5.1, §9.1).
	fn outputs_of(&self, id: DefinitionId) -> Value {
		let Some(signature) = self.signatures.get(&id) else { return Value::Unknown };
		if signature.outputs.iter().any(|output| output.variadic) {
			return Value::TensorTuple;
		}
		match signature.outputs.len() {
			1 => Value::Tensor,
			count => Value::Multi {
				items: vec![Value::Tensor; count],
				names: signature.outputs.iter().map(|output| output.name.clone()).collect(),
				origin: Some(signature.name.clone()),
			},
		}
	}

	/// Binds the arguments of a call of `id` (spec §9.1).
	fn bind_call(&mut self, id: DefinitionId, args: &[ArgValue<'_>], span: Span, mode: Mode) {
		let signatures = self.signatures;
		let Some(signature) = signatures.get(&id) else { return };
		let callee = signature.name.as_str();
		let input_count = signature.inputs.len();
		let mut input_given = vec![false; input_count];
		let mut hparam_given = vec![false; signature.hparams.len()];
		let mut position = 0;
		// after a splat of unknown length, positions are only known at elaboration
		let mut uncertain = false;
		let mut first_named: Option<Span> = None;
		let mut too_many = false;
		// an argument that binds to nothing makes missing arguments follow-up errors
		let mut misplaced = false;
		for arg in args {
			if let Some(name) = arg.name {
				first_named.get_or_insert(arg.span);
				if Keyword::from_word(&name.name).is_some() {
					self.push(
						Diagnostic::new(
							Code::UnknownArgument,
							name.span,
							format!("keyword `{}` cannot name an argument of a call", name.name),
						)
						.with_note(
							"keywords name arguments only in annotations, e.g. `@onnx_attr(group=g)`",
						),
					);
				} else if let Some((index, input)) = signature.input(&name.name) {
					if mode == Mode::Template {
						self.push(
							Diagnostic::new(
								Code::LayerValueArgument,
								name.span,
								format!(
									"`{}` is a tensor input; a layer value `{callee}(; ...)` takes hyper-parameters only",
									name.name
								),
							)
							.with_help("pass tensors where the layer value is called"),
						);
					} else if self.given_twice(&mut input_given, index, name) {
						self.input_argument(callee, input, arg);
					}
				} else if let Some((index, hparam)) = signature.hparam(&name.name) {
					if mode == Mode::Instance {
						self.push(
							Diagnostic::new(
								Code::LayerValueArgument,
								name.span,
								format!(
									"`{}` is a hyper-parameter; a layer value is called with tensor arguments only",
									name.name
								),
							)
							.with_help(format!(
								"configure it where the value is created, e.g. `{callee}(; {}=...)`",
								name.name
							)),
						);
					} else if self.given_twice(&mut hparam_given, index, name) {
						self.hparam_argument(callee, hparam, arg);
					}
				} else {
					misplaced = true;
					self.unknown_argument(signature, name, mode);
				}
				continue;
			}
			if let Some(first_named) = first_named {
				misplaced = true;
				self.push(
					Diagnostic::new(
						Code::PositionalAfterNamed,
						arg.span,
						"positional argument after a named argument",
					)
					.with_label(first_named, "named argument")
					.with_help("pass positional arguments first"),
				);
				continue;
			}
			if uncertain {
				continue;
			}
			if arg.splat {
				// spec §9.1: a splat passes a tuple of tensors
				if !matches!(arg.value, Value::TensorTuple | Value::Unknown) {
					self.error(
						Code::InvalidSplat,
						arg.span,
						format!(
							"only a tuple of tensors can be splatted into a call, found {}",
							arg.value.describe()
						),
					);
					continue;
				}
				match signature.inputs.get(position) {
					Some(input) if input.variadic => {
						if let Some(given) = input_given.get_mut(position) {
							*given = true;
						}
					}
					_ => uncertain = true,
				}
				continue;
			}
			if let Some(input) = signature.inputs.get(position) {
				if let Some(given) = input_given.get_mut(position) {
					*given = true;
				}
				self.input_argument(callee, input, arg);
				// a variadic input takes all remaining positional arguments
				if !input.variadic {
					position += 1;
				}
				continue;
			}
			let hparam =
				signature.hparams.get(position - input_count).filter(|_| mode != Mode::Instance);
			let Some(hparam) = hparam else {
				if !too_many {
					too_many = true;
					let mut diagnostic = Diagnostic::new(
						Code::TooManyArguments,
						arg.span,
						format!("too many arguments for `{callee}`"),
					);
					diagnostic = if mode == Mode::Instance {
						diagnostic.with_note(format!(
							"a layer value of `{callee}` takes the tensor inputs {}",
							quoted_list(signature.inputs.iter().map(|input| input.name.as_str()))
						))
					} else {
						diagnostic.with_note(parameter_list(&signature.inputs, &signature.hparams))
					};
					self.push(diagnostic);
				}
				continue;
			};
			if let Some(given) = hparam_given.get_mut(position - input_count) {
				*given = true;
			}
			self.hparam_argument(callee, hparam, arg);
			position += 1;
		}
		if misplaced {
			return;
		}
		if mode != Mode::Template && !uncertain {
			for (input, given) in signature.inputs.iter().zip(&input_given) {
				if !given && !input.optional && !input.variadic {
					self.error(
						Code::MissingArgument,
						span,
						format!("`{callee}` needs the input `{}`", input.name),
					);
				}
			}
		}
		if mode != Mode::Instance {
			for (hparam, given) in signature.hparams.iter().zip(&hparam_given) {
				if !given && hparam.required() {
					self.error(
						Code::MissingArgument,
						span,
						format!("`{callee}` needs the hyper-parameter `{}`", hparam.name),
					);
				}
			}
		}
	}

	/// Marks argument `index` as given; reports it if it was given before.
	fn given_twice(&mut self, given: &mut [bool], index: usize, name: &Ident) -> bool {
		match given.get_mut(index) {
			Some(true) => {
				self.error(
					Code::DuplicateArgument,
					name.span,
					format!("`{}` is given twice", name.name),
				);
				false
			}
			Some(slot) => {
				*slot = true;
				true
			}
			None => false,
		}
	}

	fn unknown_argument(
		&mut self,
		signature: &super::signature::SignatureInfo,
		name: &Ident,
		mode: Mode,
	) {
		let what = match mode {
			Mode::Template => "hyper-parameter",
			Mode::Instance => "input",
			Mode::Apply => "input or hyper-parameter",
		};
		self.push(
			Diagnostic::new(
				Code::UnknownArgument,
				name.span,
				format!("`{}` has no {what} `{}`", signature.name, name.name),
			)
			.with_note(parameter_list(&signature.inputs, &signature.hparams)),
		);
	}

	/// Checks an argument of a tensor input; static scalars become constants (spec §6.1).
	fn input_argument(&mut self, callee: &str, input: &InputInfo, arg: &ArgValue<'_>) {
		let what = format!("input `{}` of `{callee}`", input.name);
		match &arg.value {
			Value::TensorTuple if input.variadic && arg.name.is_some() => {}
			Value::Static(Ty::Nothing) if input.optional => {}
			Value::Static(Ty::Nothing) => self.error(
				Code::ExpectedTensor,
				arg.span,
				format!("{what} is not optional, but `nothing` is given"),
			),
			Value::TensorTuple => {
				let mut diagnostic = Diagnostic::new(
					Code::ExpectedTensor,
					arg.span,
					format!("{what} needs one tensor, found a tuple of tensors"),
				);
				if input.variadic {
					diagnostic = diagnostic.with_help("splat the tuple: `xs...`");
				}
				self.push(diagnostic);
			}
			value => self.tensor_argument(value, arg.span, &what),
		}
	}

	fn tensor_argument(&mut self, value: &Value, span: Span, what: &str) {
		match value {
			Value::Tensor | Value::Unknown => {}
			Value::Static(Ty::Int | Ty::Float | Ty::Bool | Ty::Unknown) => {}
			other => self.error(
				Code::ExpectedTensor,
				span,
				format!("{what} needs a tensor, found {}", other.describe()),
			),
		}
	}

	/// Checks an argument of a hyper-parameter against its type (spec §5.2).
	fn hparam_argument(&mut self, callee: &str, hparam: &HParamInfo, arg: &ArgValue<'_>) {
		let what = format!("`{}` of `{callee}`", hparam.name);
		let spec = &hparam.ty;
		match &arg.value {
			Value::Unknown => {}
			Value::Layer(_) if spec.accepts_layer() => {}
			Value::Layer(_) => self.error(
				Code::TypeMismatch,
				arg.span,
				format!("{what} expects `{spec}`, found a layer value"),
			),
			Value::Static(Ty::Nothing) if hparam.optional || *spec == TypeSpec::Any => {}
			Value::Static(Ty::Nothing) => self.error(
				Code::TypeMismatch,
				arg.span,
				format!("{what} is not optional, but `nothing` is given"),
			),
			Value::Static(ty) if spec.is_layer() => self.error(
				Code::TypeMismatch,
				arg.span,
				format!("{what} expects a layer value, found `{ty}`"),
			),
			Value::Static(ty) => {
				if fits(spec, ty) == Fit::No {
					self.error(
						Code::TypeMismatch,
						arg.span,
						format!("{what} expects `{spec}`, found `{ty}`"),
					);
				}
			}
			other => self.error(
				Code::ExpectedStatic,
				arg.span,
				format!("{what} needs a static value, found {}", other.describe()),
			),
		}
	}

	fn static_math_arity(&self, id: DefinitionId) -> Option<usize> {
		let module = self.program.module(id.module)?;
		if module.key != ModuleKey::Std(StdModule::Core) {
			return None;
		}
		let name = &self.program.definition(id)?.name.name;
		STATIC_MATH.iter().find(|(math, _)| math == name).map(|&(_, arity)| arity)
	}

	/// A `std.core` math function applied to static values (spec §6.4).
	fn static_math(
		&mut self,
		id: DefinitionId,
		arity: usize,
		args: &[ArgValue<'_>],
		span: Span,
	) -> Value {
		let name = self.signatures.get(&id).map_or("", |signature| signature.name.as_str());
		if !self.builtin_arguments(name, args, (arity, arity), span) {
			return Value::Unknown;
		}
		let rounds = matches!(name, "floor" | "ceil" | "round");
		let mut result = Ty::Int;
		for arg in args {
			match &arg.value {
				Value::Static(ty) if ty.is_number() => result = join_types(&result, ty),
				Value::Static(Ty::Unknown) if rounds => {}
				Value::Static(Ty::Unknown) | Value::Unknown => return Value::Unknown,
				other => {
					self.error(
						Code::TypeMismatch,
						arg.span,
						format!("`{name}` expects a number, found {}", other.describe()),
					);
					return Value::Unknown;
				}
			}
		}
		Value::Static(match name {
			"abs" | "sign" | "min" | "max" => result,
			_ if rounds => Ty::Int,
			_ => Ty::Float,
		})
	}

	/// Checks the argument list of a builtin: positional, not splatted, `min..=max` arguments.
	fn builtin_arguments(
		&mut self,
		name: &str,
		args: &[ArgValue<'_>],
		(min, max): (usize, usize),
		span: Span,
	) -> bool {
		if let Some(arg) = args.iter().find(|arg| arg.name.is_some() || arg.splat) {
			let message = if arg.splat {
				format!("arguments of `{name}` cannot be splatted")
			} else {
				format!("`{name}` takes positional arguments only")
			};
			self.error(
				if arg.splat { Code::InvalidSplat } else { Code::UnknownArgument },
				arg.span,
				message,
			);
			return false;
		}
		let count = args.len();
		let expected = if min == max { min.to_string() } else { format!("at least {min}") };
		let plural = if min == 1 && max == min { "" } else { "s" };
		if count < min {
			self.error(
				Code::MissingArgument,
				span,
				format!("`{name}` takes {expected} argument{plural}, found {count}"),
			);
			return false;
		}
		if count > max {
			self.error(
				Code::TooManyArguments,
				span,
				format!("`{name}` takes {expected} argument{plural}, found {count}"),
			);
			return false;
		}
		true
	}

	/// The builtin static functions (spec §6.4).
	fn builtin_call(
		&mut self,
		builtin: Builtin,
		args: &Args,
		values: &[ArgValue<'_>],
		span: Span,
	) -> Value {
		let name = builtin.name();
		let Some(arity) = builtin.arity() else { return Value::Unknown };
		if args.semicolon.is_some() {
			self.error(
				Code::UnknownArgument,
				args.span,
				format!("`{name}` takes positional arguments only"),
			);
			return Value::Unknown;
		}
		if !self.builtin_arguments(name, values, arity, span) {
			return Value::Unknown;
		}
		let arg = |index: usize| values.get(index).map_or(&Value::Unknown, |arg| &arg.value);
		let arg_span = |index: usize| values.get(index).map_or(span, |arg| arg.span);
		match builtin {
			Builtin::Len => {
				match arg(0) {
					Value::TensorTuple
					| Value::LayerTuple(_)
					| Value::Zipped(_)
					| Value::Unknown => {}
					Value::Static(Ty::Tuple(_) | Ty::List(_) | Ty::Shape | Ty::Unknown) => {}
					other => {
						let mut diagnostic = Diagnostic::new(
							Code::TypeMismatch,
							arg_span(0),
							format!("`len` expects a tuple or a shape, found {}", other.describe()),
						);
						if *other == Value::Tensor {
							diagnostic = diagnostic.with_help(
								"use `size(x, axis)` for a dim of a tensor, or `len(dims(x))` for its rank",
							);
						}
						self.push(diagnostic);
					}
				}
				Value::Static(Ty::Int)
			}
			Builtin::Size => {
				if !matches!(arg(0), Value::Tensor | Value::Unknown) {
					self.error(
						Code::ExpectedTensor,
						arg_span(0),
						format!("`size` expects a tensor, found {}", arg(0).describe()),
					);
				}
				self.expect_int(arg(1), arg_span(1), "the axis of `size`");
				Value::Static(Ty::Int)
			}
			Builtin::IsNothing => Value::Static(Ty::Bool),
			Builtin::IfElse => {
				match arg(0) {
					Value::Static(Ty::Bool | Ty::Unknown) | Value::Unknown => {}
					other => self.error(
						Code::TypeMismatch,
						arg_span(0),
						format!(
							"the condition of `ifelse` must be a static `bool`, found {}",
							other.describe()
						),
					),
				}
				for index in [1, 2] {
					if !matches!(arg(index), Value::Static(_) | Value::Layer(_) | Value::Unknown) {
						self.push(
							Diagnostic::new(
								Code::ExpectedStatic,
								arg_span(index),
								format!(
									"`ifelse` selects static values, found {}",
									arg(index).describe()
								),
							)
							.with_help("use `Where` to select between tensors"),
						);
						return Value::Unknown;
					}
				}
				join_values(arg(1), arg(2))
			}
			Builtin::Zip => {
				let elements = values
					.iter()
					.map(|value| self.element_of(value.value.clone(), value.span, "zip"))
					.collect();
				Value::Zipped(elements)
			}
			Builtin::Enumerate => {
				let element = self.element_of(arg(0).clone(), arg_span(0), "enumerate");
				Value::Zipped(vec![Value::Static(Ty::Int), element])
			}
			Builtin::Prod | Builtin::Sum => match arg(0) {
				Value::Static(Ty::Shape) => Value::Static(Ty::Int),
				Value::Static(Ty::Tuple(items))
					if items.iter().all(|t| t.is_number() || *t == Ty::Unknown) =>
				{
					let mut result = Ty::Int;
					for item in items {
						result = join_types(&result, item);
					}
					Value::Static(result)
				}
				Value::Static(Ty::List(item)) if item.is_number() || **item == Ty::Unknown => {
					Value::Static((**item).clone())
				}
				Value::Static(Ty::Unknown) | Value::Unknown => Value::Unknown,
				other => {
					let mut diagnostic = Diagnostic::new(
						Code::TypeMismatch,
						arg_span(0),
						format!(
							"`{name}` expects a shape or a tuple of numbers, found {}",
							other.describe()
						),
					);
					if *other == Value::Tensor && builtin == Builtin::Sum {
						diagnostic =
							diagnostic.with_help("use `Sum(x)` to sum the elements of a tensor");
					}
					self.push(diagnostic);
					Value::Unknown
				}
			},
			Builtin::Known => {
				self.expect_dims(arg(0), arg_span(0), name);
				Value::Static(Ty::Shape)
			}
			Builtin::Fill => {
				self.expect_dims(arg(0), arg_span(0), name);
				self.expect_int(arg(1), arg_span(1), "the dim of `fill`");
				Value::Static(Ty::Shape)
			}
			Builtin::Broadcast => {
				for index in 0..values.len() {
					self.expect_dims(arg(index), arg_span(index), name);
				}
				Value::Static(Ty::Shape)
			}
			Builtin::Dims => {
				match arg(0) {
					Value::Tensor | Value::Unknown => {}
					Value::Static(ty) if fits(&TypeSpec::Array, ty) != Fit::No => {}
					other => self.error(
						Code::TypeMismatch,
						arg_span(0),
						format!("`dims` expects a tensor or an array, found {}", other.describe()),
					),
				}
				Value::Static(Ty::Shape)
			}
			Builtin::Remove => {
				self.expect_dims(arg(0), arg_span(0), name);
				let axes = TypeSpec::Variadic(Box::new(TypeSpec::Int));
				match arg(1) {
					Value::Unknown => {}
					Value::Static(ty) if fits(&axes, ty) != Fit::No => {}
					other => self.error(
						Code::TypeMismatch,
						arg_span(1),
						format!(
							"the axes of `remove` must be an `int` or a tuple of ints, found {}",
							other.describe()
						),
					),
				}
				Value::Static(Ty::Shape)
			}
			Builtin::Div | Builtin::Cdiv => {
				let mut result = Ty::Int;
				for index in [0, 1] {
					match arg(index) {
						Value::Static(Ty::Int) => {}
						Value::Static(Ty::Float) => result = Ty::Float,
						Value::Static(Ty::Unknown) | Value::Unknown => result = Ty::Unknown,
						other => {
							self.error(
								Code::TypeMismatch,
								arg_span(index),
								format!("`{name}` expects a number, found {}", other.describe()),
							);
							return Value::Unknown;
						}
					}
				}
				Value::Static(result)
			}
			Builtin::Spread => {
				self.expect_int(arg(1), arg_span(1), "the length of `spread`");
				match arg(0) {
					Value::Static(Ty::Tuple(items)) => {
						let mut element = items.first().cloned().unwrap_or(Ty::Unknown);
						for item in items.iter().skip(1) {
							element = join_types(&element, item);
						}
						Value::Static(Ty::List(Box::new(element)))
					}
					Value::Static(Ty::List(item)) => Value::Static(Ty::List(item.clone())),
					Value::Static(ty) if ty.is_number() || *ty == Ty::Bool => {
						Value::Static(Ty::List(Box::new(ty.clone())))
					}
					// `spread` always gives a tuple, also of a union-typed hyper-parameter
					Value::Static(Ty::Unknown) | Value::Unknown => {
						Value::Static(Ty::List(Box::new(Ty::Unknown)))
					}
					other => {
						self.error(
							Code::TypeMismatch,
							arg_span(0),
							format!(
								"`spread` expects a scalar or a tuple, found {}",
								other.describe()
							),
						);
						Value::Unknown
					}
				}
			}
			Builtin::Inf => Value::Static(Ty::Float),
			Builtin::Rearrange => Value::Unknown,
		}
	}

	fn expect_dims(&mut self, value: &Value, span: Span, function: &str) {
		match value {
			Value::Unknown => {}
			Value::Static(ty) if ty.is_dims() => {}
			other => self.error(
				Code::TypeMismatch,
				span,
				format!("`{function}` expects a shape, found {}", other.describe()),
			),
		}
	}

	// --- indexing (spec §11) and members (spec §9.1, §9.2) ---

	fn index(&mut self, base: &Expr, indices: &[Index]) -> Value {
		let value = self.operand(base);
		#[derive(PartialEq)]
		enum Kind {
			Single,
			Range,
			Axis,
		}
		self.index_depth += 1;
		let mut kinds = Vec::with_capacity(indices.len());
		for index in indices {
			kinds.push(match index {
				Index::Expr(expr) => match self.operand(expr) {
					Value::Static(Ty::Range) => Kind::Range,
					Value::Static(Ty::Int | Ty::Unknown) | Value::Unknown => Kind::Single,
					Value::Static(ty) => {
						self.error(
							Code::TypeMismatch,
							expr.span,
							format!("an index must be an `int` or a range, found `{ty}`"),
						);
						Kind::Single
					}
					other => {
						let mut diagnostic = Diagnostic::new(
							Code::ExpectedStatic,
							expr.span,
							format!("an index must be static, found {}", other.describe()),
						);
						if other.is_tensor() {
							diagnostic = diagnostic.with_help(
								"use `Gather` or `Slice` for indices from tensor values",
							);
						}
						self.push(diagnostic);
						Kind::Single
					}
				},
				Index::Full(_) | Index::Rest(_) => Kind::Axis,
			});
		}
		self.index_depth -= 1;
		if matches!(value, Value::Tensor | Value::Unknown) {
			return value;
		}
		let single = match kinds.as_slice() {
			[Kind::Single] => true,
			[Kind::Range] => false,
			_ => {
				self.push(
					Diagnostic::new(
						Code::InvalidIndex,
						base.span,
						format!(
							"{} takes exactly one index, an `int` or a range",
							value.describe()
						),
					)
					.with_note("`:` and `...` select axes of tensors only"),
				);
				return Value::Unknown;
			}
		};
		let literal = indices.first().and_then(|index| match index {
			Index::Expr(expr) => literal_int(expr),
			_ => None,
		});
		match value {
			Value::TensorTuple => {
				if single {
					Value::Tensor
				} else {
					Value::TensorTuple
				}
			}
			Value::LayerTuple(layer) => {
				if single {
					Value::Layer(layer)
				} else {
					Value::LayerTuple(layer)
				}
			}
			Value::Static(Ty::Shape) => Value::Static(if single { Ty::Int } else { Ty::Shape }),
			Value::Static(Ty::Tuple(items)) if single => match literal {
				Some(index) => {
					let length = i64::try_from(items.len()).unwrap_or(i64::MAX);
					let position = if index < 0 { index.checked_add(length) } else { Some(index) };
					match position.and_then(|p| usize::try_from(p).ok()).and_then(|p| items.get(p))
					{
						Some(item) => Value::Static(item.clone()),
						None => {
							self.error(
								Code::InvalidIndex,
								indices.first().map_or(base.span, Index::span),
								format!(
									"index {index} is out of range for a tuple of {} elements",
									items.len()
								),
							);
							Value::Unknown
						}
					}
				}
				None => {
					let mut element = items.first().cloned().unwrap_or(Ty::Unknown);
					for item in &items {
						element = join_types(&element, item);
					}
					Value::Static(element)
				}
			},
			Value::Static(Ty::Tuple(_) | Ty::Array | Ty::Unknown) => Value::Static(Ty::Unknown),
			Value::Static(Ty::List(item)) => {
				if single {
					Value::Static(*item)
				} else {
					Value::Static(Ty::List(item))
				}
			}
			other => {
				self.error(
					Code::InvalidIndex,
					base.span,
					format!("{} cannot be indexed", other.describe()),
				);
				Value::Unknown
			}
		}
	}

	/// `a.b`: a qualified name, the selection of an output, or a member path.
	fn member(&mut self, expr: &Expr, base: &Expr, name: &Ident) -> Value {
		if let Some(alias) = self.alias_base(base) {
			return match self.qualified(alias, name) {
				Some(id) => self.bare_layer_value(id, expr.span),
				None => Value::Unknown,
			};
		}
		if let ExprKind::Call { callee, args } = &strip_parens(base).kind {
			let result = self.call(callee, args, base.span);
			return self.select_output(result, name);
		}
		match self.path(expr) {
			PathNode::Tensor => Value::Tensor,
			PathNode::Unknown => Value::Unknown,
			PathNode::Instance(_) | PathNode::InstanceTuple(_) => {
				self.push(
					Diagnostic::new(
						Code::InvalidMemberPath,
						name.span,
						format!(
							"`{}` is a `let` instance; a member path ends at a `param` or `state`",
							name.name
						),
					)
					.with_note("only `let`-bound instances are steps of a member path"),
				);
				Value::Unknown
			}
		}
	}

	/// `call(...).name`: selects one output (spec §9.1).
	fn select_output(&mut self, result: CallResult, name: &Ident) -> Value {
		let Some(id) = result.definition else {
			if result.value != Value::Unknown {
				let mut diagnostic = Diagnostic::new(
					Code::InvalidMemberPath,
					name.span,
					format!("{} has no member `{}`", result.value.describe(), name.name),
				);
				if let Value::Layer(_) = result.value {
					diagnostic = diagnostic
						.with_help("bind the layer value with `let` to reach its members");
				}
				self.push(diagnostic);
			}
			return Value::Unknown;
		};
		let Some(signature) = self.signatures.get(&id) else { return Value::Unknown };
		match signature.outputs.iter().find(|output| output.name == name.name) {
			Some(output) if output.variadic => Value::TensorTuple,
			Some(_) => Value::Tensor,
			None => {
				self.push(
					Diagnostic::new(
						Code::UnknownOutput,
						name.span,
						format!("`{}` has no output `{}`", signature.name, name.name),
					)
					.with_note(format!("its outputs are {}", signature.output_list())),
				);
				Value::Unknown
			}
		}
	}

	/// Follows a member path through `let`-bound instances (spec §9.2).
	fn path(&mut self, expr: &Expr) -> PathNode {
		match &expr.kind {
			ExprKind::Paren(inner) => self.path(inner),
			ExprKind::Name(name) => match self.lookup(name).cloned() {
				Some(Binding {
					class: Class::Let | Class::ForVar,
					value: Value::Layer(layer),
					..
				}) if layer.shared => PathNode::Instance(layer.definition),
				Some(Binding { class: Class::Let, value: Value::LayerTuple(layer), .. }) => {
					PathNode::InstanceTuple(layer.definition)
				}
				Some(Binding { value: Value::Unknown, .. }) => PathNode::Unknown,
				Some(binding) => {
					self.push(
						Diagnostic::new(
							Code::InvalidMemberPath,
							expr.span,
							format!(
								"`{name}` is {}; a member path starts at a `let`-bound instance",
								binding.class.describe()
							),
						)
						.with_label(binding.span, "bound here"),
					);
					PathNode::Unknown
				}
				None => {
					match self.global(name, expr.span) {
						Global::Definition(_) => self.push(
							Diagnostic::new(
								Code::InvalidMemberPath,
								expr.span,
								format!(
									"`{name}` is a definition; a member path starts at a `let`-bound instance"
								),
							)
							.with_help(format!(
								"bind an instance first: `let {} = {name}(; ...)`",
								name.to_lowercase()
							)),
						),
						Global::NotFound => self.unknown_name(name, expr.span),
						Global::Alias => self.alias_not_value(name, expr.span),
						Global::Builtin(builtin) => self.error(
							Code::InvalidMemberPath,
							expr.span,
							format!("builtin `{}` has no members", builtin.name()),
						),
						Global::Reported => {}
					}
					PathNode::Unknown
				}
			},
			ExprKind::Index { base, indices } => match self.path(base) {
				PathNode::InstanceTuple(definition) => {
					self.index_depth += 1;
					for index in indices {
						if let Index::Expr(index) = index {
							let value = self.operand(index);
							self.expect_int(&value, index.span, "an index of an instance tuple");
						}
					}
					self.index_depth -= 1;
					PathNode::Instance(definition)
				}
				PathNode::Unknown => PathNode::Unknown,
				_ => {
					self.error(
						Code::InvalidMemberPath,
						expr.span,
						"only an instance tuple can be indexed in a member path",
					);
					PathNode::Unknown
				}
			},
			ExprKind::Member { base, name } => match self.path(base) {
				PathNode::Instance(Some(id)) => self.member_of(id, name),
				PathNode::Instance(None) | PathNode::Unknown => PathNode::Unknown,
				PathNode::InstanceTuple(_) => {
					self.push(
						Diagnostic::new(
							Code::InvalidMemberPath,
							name.span,
							"an instance tuple has no members; index it first",
						)
						.with_help(format!("select one instance, e.g. `blocks[0].{}`", name.name)),
					);
					PathNode::Unknown
				}
				PathNode::Tensor => {
					self.error(
						Code::InvalidMemberPath,
						name.span,
						format!("a `param` or `state` has no member `{}`", name.name),
					);
					PathNode::Unknown
				}
			},
			_ => {
				let value = self.operand(expr);
				if value != Value::Unknown {
					self.error(
						Code::InvalidMemberPath,
						expr.span,
						format!("{} has no members", value.describe()),
					);
				}
				PathNode::Unknown
			}
		}
	}

	fn member_of(&mut self, id: DefinitionId, name: &Ident) -> PathNode {
		let program = self.program;
		let found =
			self.members.entry(id).or_insert_with(|| members(program, id)).get(&name.name).copied();
		match found {
			Some(Member::Param(_)) => PathNode::Tensor,
			Some(Member::Instance(definition)) => PathNode::Instance(definition),
			Some(Member::InstanceTuple(definition)) => PathNode::InstanceTuple(definition),
			None => {
				let definition_name = program.definition(id).map_or("", |d| d.name.name.as_str());
				let names: Vec<String> =
					self.members.get(&id).map(|m| m.keys().cloned().collect()).unwrap_or_default();
				let mut diagnostic = Diagnostic::new(
					Code::InvalidMemberPath,
					name.span,
					format!(
						"`{definition_name}` has no `param`, `state` or `let` instance `{}`",
						name.name
					),
				);
				if !names.is_empty() {
					diagnostic = diagnostic.with_note(format!(
						"its members are {}",
						quoted_list(names.iter().map(String::as_str))
					));
				}
				self.push(diagnostic);
				PathNode::Unknown
			}
		}
	}
}

/// Lists inputs and hyper-parameters for notes.
fn parameter_list(inputs: &[InputInfo], hparams: &[HParamInfo]) -> String {
	let inputs = quoted_list(inputs.iter().map(|input| input.name.as_str()));
	let hparams = quoted_list(hparams.iter().map(|hparam| hparam.name.as_str()));
	let none = |list: String| if list.is_empty() { "none".to_owned() } else { list };
	format!("inputs: {}; hyper-parameters: {}", none(inputs), none(hparams))
}

fn strip_parens(expr: &Expr) -> &Expr {
	match &expr.kind {
		ExprKind::Paren(inner) => strip_parens(inner),
		_ => expr,
	}
}

/// Returns the value of an integer literal, also negated.
fn literal_int(expr: &Expr) -> Option<i64> {
	match &expr.kind {
		ExprKind::Int(value) => Some(*value),
		ExprKind::Paren(inner) => literal_int(inner),
		ExprKind::Unary { op: UnaryOp::Neg, operand } => literal_int(operand)?.checked_neg(),
		_ => None,
	}
}

/// Values that `==` and `!=` compare.
fn comparable(a: &Ty, b: &Ty) -> bool {
	(a.is_number() && b.is_number())
		|| matches!(
			(a, b),
			(Ty::Bool, Ty::Bool)
				| (Ty::String, Ty::String)
				| (Ty::Symbol(_), Ty::Symbol(_))
				| (Ty::Shape, Ty::Shape)
				| (Ty::Tuple(_) | Ty::List(_), Ty::Tuple(_) | Ty::List(_))
		)
}

/// Returns the static operator of a dotted operator (spec §8.1, §8.2).
fn undotted(op: BinaryOp) -> Option<&'static str> {
	use Spelling::{Ascii, Unicode};
	Some(match op {
		BinaryOp::DotAdd => "+",
		BinaryOp::DotSub => "-",
		BinaryOp::DotMul(_) => "*",
		BinaryOp::DotDiv => "/",
		BinaryOp::DotPow => "^",
		BinaryOp::DotEq => "==",
		BinaryOp::DotNotEq(Ascii) => "!=",
		BinaryOp::DotNotEq(Unicode) => "≠",
		BinaryOp::DotLess => "<",
		BinaryOp::DotLessEq(Ascii) => "<=",
		BinaryOp::DotLessEq(Unicode) => "≤",
		BinaryOp::DotGreater => ">",
		BinaryOp::DotGreaterEq(Ascii) => ">=",
		BinaryOp::DotGreaterEq(Unicode) => "≥",
		BinaryOp::DotAnd => "&&",
		BinaryOp::DotOr => "||",
		_ => return None,
	})
}

/// Returns the tensor operator of a static-only operator (spec §8.1, §8.2).
fn dotted(op: BinaryOp) -> Option<&'static str> {
	use Spelling::{Ascii, Unicode};
	Some(match op {
		BinaryOp::Pow => ".^",
		BinaryOp::Eq => ".==",
		BinaryOp::NotEq(Ascii) => ".!=",
		BinaryOp::NotEq(Unicode) => ".≠",
		BinaryOp::Less => ".<",
		BinaryOp::LessEq(Ascii) => ".<=",
		BinaryOp::LessEq(Unicode) => ".≤",
		BinaryOp::Greater => ".>",
		BinaryOp::GreaterEq(Ascii) => ".>=",
		BinaryOp::GreaterEq(Unicode) => ".≥",
		BinaryOp::And => ".&",
		BinaryOp::Or => ".|",
		_ => return None,
	})
}
