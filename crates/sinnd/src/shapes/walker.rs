//! The walker over one definition: its scopes, the statements of its body (spec §12) and the
//! environment of the static evaluator, which hands tensor operators, tensor indexing and calls
//! back to it. The same walker applies the signature of a callee for a call (see `apply`); then it
//! runs only the static statements of the callee's body.

use super::operators::{self, Operand};
use super::{
	Context, LayerInfo, MAX_PASSES, MAX_WORK, Store, UNROLL_LIMIT, eval_diagnostic, merge_shapes,
	ranks_differ,
};
use crate::ast::{
	Block, Conditional, Definition, Dim, Else, Expr, ExprKind, Ident, Loop, LoopKind, LoopOption,
	ParamKind, Pattern, Shape, Stmt, StmtKind, Targets, UnaryOp, Value as AstValue,
};
use crate::diag::{Code, Diagnostic, Severity};
use crate::graph::NodeId;
use crate::modules::{DefinitionId, Lookup, ModuleKey, QualifiedLookup, StdModule};
use crate::rearrange::{self, Patterns};
use crate::semantics::builtins::Builtin;
use crate::semantics::signature::SignatureInfo;
use crate::semantics::types::TypeSpec;
use crate::source::Span;

/// The largest axis of a tensor of unknown rank that `size` gives a run-time dim (spec §7.4);
/// beyond it the dim stays `_`, so absurd axes cannot grow the shape.
const MAX_RUNTIME_AXIS: u64 = 64;
use crate::statics::{
	CallArg, CallKind, Env, EvalError, EvalErrorKind, EvalWarning, Evaluator, FloatValue, Function,
	Int, LayerRef, MathFunction, Resolved, ShapeValue, TensorIndex, TensorOperator, TensorRef,
	Value, elements,
};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) type Frame = BTreeMap<String, Value>;

pub(crate) struct Walker<'c, 'p> {
	pub ctx: &'c Context<'p>,
	pub store: &'c mut Store,
	pub id: DefinitionId,
	pub definition: &'p Definition,
	pub signature: &'p SignatureInfo,
	pub frames: Vec<Frame>,
	/// While applying a signature: hyper-parameters whose defaults are evaluated when first used.
	pub pending: BTreeMap<String, &'p Expr>,
	/// Names of the callee that are not bound yet resolve to unknown values, not to globals.
	pub locals: BTreeSet<String>,
	/// While applying a signature: the span of the call, where errors of the callee are reported.
	pub call: Option<Span>,
	/// The names that a shared instance keeps from its first application (spec §9.2), without the
	/// hyper-parameters given where it was made.
	pub kept_names: BTreeSet<String>,
	pub params: BTreeMap<String, ShapeValue>,
	/// Output shapes declared in an `op` body (`y: shape`, spec §5.3).
	pub declared_outputs: BTreeMap<String, ShapeValue>,
	/// `ys: shapes` of a variadic output.
	pub variadic_shapes: Option<Value>,
	pub diagnostics: Vec<Diagnostic>,
	/// `> 0` inside branches of a static `if` that may never be active.
	pub suppressed: usize,
	/// The shape symbols bound by the input shapes of the definition (spec §7.2).
	pub shape_symbols: BTreeSet<String>,
	pub yields: Vec<Option<Vec<Value>>>,
	pub depth: usize,
	/// While elaborating: the walker runs the whole body of a layer call, not only its static
	/// statements.
	pub full_body: bool,
	/// While elaborating: the node of the last `param`, `state`, `let` or assignment, which a
	/// docstring after it documents (spec §14).
	pub last_item: Option<NodeId>,
	/// The kinds of the `param`s and `state`s of the body, in declaration order.
	pub param_kinds: Vec<(String, ParamKind)>,
	/// The number of the next opaque dim of the definition view (spec §7.4).
	pub next_opaque: u32,
	/// While elaborating: the tensors bound to the inputs, before the body rebinds them.
	pub input_tensors: Vec<(String, Vec<Option<TensorRef>>)>,
}

impl<'c, 'p> Walker<'c, 'p> {
	/// Creates the walker of a definition.
	pub fn new(
		ctx: &'c Context<'p>,
		store: &'c mut Store,
		id: DefinitionId,
		call: Option<Span>,
		depth: usize,
	) -> Option<Self> {
		let definition = ctx.program.definition(id)?;
		let signature = ctx.semantics.signatures.get(&id)?;
		Some(Walker {
			ctx,
			store,
			id,
			definition,
			signature,
			frames: vec![Frame::new()],
			pending: BTreeMap::new(),
			locals: BTreeSet::new(),
			call,
			kept_names: BTreeSet::new(),
			params: BTreeMap::new(),
			declared_outputs: BTreeMap::new(),
			variadic_shapes: None,
			diagnostics: Vec::new(),
			suppressed: 0,
			shape_symbols: BTreeSet::new(),
			yields: Vec::new(),
			depth,
			full_body: false,
			last_item: None,
			param_kinds: Vec::new(),
			input_tensors: Vec::new(),
			next_opaque: 0,
		})
	}

	/// Creates the walker that checks a definition on its own.
	pub fn definition(
		ctx: &'c Context<'p>,
		store: &'c mut Store,
		id: DefinitionId,
	) -> Option<Self> {
		Walker::new(ctx, store, id, None, 0)
	}

	pub fn into_diagnostics(self) -> Vec<Diagnostic> {
		self.diagnostics
	}

	/// Applying a signature: only the static statements of the body run.
	pub fn is_application(&self) -> bool {
		self.call.is_some() && !self.full_body
	}

	/// Elaborating (spec §2): concrete hyper-parameters, the graph is built.
	pub fn elaborating(&self) -> bool {
		self.store.graph.is_some()
	}

	/// Records the shape of a tensor binding of the definition for its definition view.
	fn record_binding(&mut self, span: Span, value: &Value) {
		if self.depth > 0 {
			return;
		}
		let shape = match value {
			Value::Tensor(tensor) => self.shape(*tensor),
			_ => return,
		};
		if let Some(view) = self.store.view.as_mut() {
			view.shapes.insert(span, shape);
		}
	}

	/// Records the callee of a call or operator of the definition for its definition view.
	fn record_callee(&mut self, span: Span, definition: DefinitionId) {
		if self.depth == 0
			&& let Some(view) = self.store.view.as_mut()
		{
			view.callees.insert(span, definition);
		}
	}

	pub fn has_errors(&self) -> bool {
		self.diagnostics.iter().any(|diagnostic| diagnostic.severity == Severity::Error)
	}

	// --- diagnostics ---

	pub fn report(&mut self, mut diagnostic: Diagnostic) {
		if self.suppressed > 0 {
			return;
		}
		if self.full_body && self.call.is_some() {
			// elaboration of a layer call: name the instance, the body is the same for all
			let path = self.store.graph.as_ref().map(|graph| graph.path()).unwrap_or_default();
			diagnostic = diagnostic.with_note(format!("in `{path}`"));
		}
		self.diagnostics.push(diagnostic);
	}

	/// Passes on a diagnostic of a callee. While elaborating a layer call, a diagnostic of an op
	/// called in its body gets the instance.
	pub fn forward(&mut self, mut diagnostic: Diagnostic) {
		if self.suppressed > 0 {
			return;
		}
		// the path of a recursion that is too deep only repeats the callee
		let named = diagnostic.code == Code::RecursionTooDeep
			|| diagnostic.notes.iter().any(|note| note.starts_with("in `"));
		if self.full_body && self.call.is_some() && !named {
			let path = self.store.graph.as_ref().map(|graph| graph.path()).unwrap_or_default();
			diagnostic = diagnostic.with_note(format!("in `{path}`"));
		}
		self.diagnostics.push(diagnostic);
	}

	/// Reports an evaluation error; while applying a signature at the call, with the place in the
	/// callee as label.
	pub fn report_eval(&mut self, error: &EvalError) {
		let elaborating = self.elaborating();
		let diagnostic = match self.call {
			Some(call) if !self.full_body => {
				eval_diagnostic(error, call, elaborating).map(|diagnostic| {
					let label = format!("in `{}`", self.signature.name);
					diagnostic.with_label(error.span, label)
				})
			}
			_ => eval_diagnostic(error, error.span, elaborating),
		};
		if let Some(diagnostic) = diagnostic {
			self.report(diagnostic);
		}
	}

	/// Reports the warnings of an evaluation while elaborating (spec §12.9); the definition view
	/// checks undecidable `assert`s again at elaboration.
	fn report_warnings(&mut self, warnings: Vec<EvalWarning>) {
		if !self.elaborating() {
			return;
		}
		for warning in warnings {
			let EvalWarning::UndecidableAssert { span, message } = warning;
			let text = "the condition of `assert` depends on symbolic dims and cannot be decided";
			let mut diagnostic = match self.call {
				Some(call) if !self.full_body => {
					Diagnostic::new(Code::UndecidableAssert, call, text)
						.with_label(span, format!("in `{}`", self.signature.name))
				}
				_ => Diagnostic::new(Code::UndecidableAssert, span, text),
			};
			if let Some(message) = message {
				diagnostic = diagnostic.with_note(format!("the assertion: {message}"));
			}
			self.report(
				diagnostic.with_help("symbolic dims are known only at run time (spec §7.4)"),
			);
		}
	}

	// --- values ---

	pub fn lookup(&self, name: &str) -> Option<&Value> {
		self.frames.iter().rev().find_map(|frame| frame.get(name))
	}

	pub fn bind(&mut self, name: &str, value: Value) {
		if name == "_" {
			return;
		}
		if let Some(frame) = self.frames.last_mut() {
			frame.insert(name.to_owned(), value);
		}
	}

	pub fn new_tensor(&mut self, shape: ShapeValue) -> Value {
		let handle = TensorRef(u32::try_from(self.store.tensors.len()).unwrap_or(u32::MAX));
		self.store.tensors.push(shape);
		Value::Tensor(handle)
	}

	pub fn shape(&self, tensor: TensorRef) -> ShapeValue {
		self.store.tensors.get(tensor.0 as usize).cloned().unwrap_or_else(ShapeValue::unknown)
	}

	/// The shape of a value used as a tensor; static scalars are constants of shape `[]`.
	pub fn shape_of_value(&self, value: &Value) -> ShapeValue {
		match value {
			Value::Tensor(tensor) => self.shape(*tensor),
			Value::Int(_) | Value::Float(_) | Value::Bool(_) => ShapeValue::Ranked(Vec::new()),
			_ => ShapeValue::unknown(),
		}
	}

	pub fn new_layer(&mut self, definition: Option<DefinitionId>, hparams: Vec<CallArg>) -> Value {
		let handle = LayerRef(u32::try_from(self.store.layers.len()).unwrap_or(u32::MAX));
		self.store.layers.push(LayerInfo {
			definition,
			hparams,
			shared: false,
			state: None,
			instance: None,
		});
		Value::Layer(handle)
	}

	/// spec §9.2: `let` binds shared instances; a copy keeps the template usable elsewhere. A
	/// shared instance stays the same instance. `name` is the `let` name (`blocks[3]` for an
	/// element of an instance tuple), which names the instance while elaborating.
	pub(crate) fn share(&mut self, value: Value, name: &str) -> Value {
		match value {
			Value::Layer(layer) => match self.store.layers.get(layer.0 as usize).cloned() {
				Some(info) if info.shared => Value::Layer(layer),
				Some(info) => {
					if self.elaborating() {
						return self.share_instance(info, name);
					}
					let handle =
						LayerRef(u32::try_from(self.store.layers.len()).unwrap_or(u32::MAX));
					self.store.layers.push(LayerInfo { shared: true, state: None, ..info });
					Value::Layer(handle)
				}
				None => Value::Layer(layer),
			},
			Value::Tuple(items) => Value::Tuple(
				items
					.into_iter()
					.enumerate()
					.map(|(index, item)| self.share(item, &format!("{name}[{index}]")))
					.collect(),
			),
			other => other,
		}
	}

	/// Merges the values of a name from two branches or iterations.
	pub(crate) fn merge_values(&mut self, a: &Value, b: &Value) -> Value {
		match (a, b) {
			_ if a == b => a.clone(),
			(Value::Tensor(x), Value::Tensor(y)) => {
				let shape = merge_shapes(&self.shape(*x), &self.shape(*y));
				self.new_tensor(shape)
			}
			(Value::Int(x), Value::Int(y)) => {
				Value::Int(if x.equals(y) == Some(true) { x.clone() } else { Int::Unknown })
			}
			(Value::Float(_), Value::Float(_)) => Value::Float(FloatValue::Unknown),
			(Value::Bool(_), Value::Bool(_)) => Value::Bool(None),
			(Value::Shape(x), Value::Shape(y)) => Value::Shape(merge_shapes(x, y)),
			(Value::Tuple(x), Value::Tuple(y)) if x.len() == y.len() => {
				Value::Tuple(x.iter().zip(y).map(|(x, y)| self.merge_values(x, y)).collect())
			}
			_ => Value::Unknown,
		}
	}

	/// Returns `true` if two values are the same for a fixpoint: tensors by shape.
	pub(crate) fn same(&self, a: &Value, b: &Value) -> bool {
		match (a, b) {
			(Value::Tensor(x), Value::Tensor(y)) => self.shape(*x) == self.shape(*y),
			(Value::Tuple(x), Value::Tuple(y)) => {
				x.len() == y.len() && x.iter().zip(y).all(|(x, y)| self.same(x, y))
			}
			_ => a == b,
		}
	}

	/// A value about which nothing is known, of the kind of `value`.
	pub(crate) fn generalize(&mut self, value: &Value) -> Value {
		match value {
			Value::Tensor(_) => self.new_tensor(ShapeValue::unknown()),
			Value::Int(_) => Value::Int(Int::Unknown),
			Value::Float(_) => Value::Float(FloatValue::Unknown),
			Value::Bool(_) => Value::Bool(None),
			_ => Value::Unknown,
		}
	}

	// --- evaluation ---

	/// Runs `f` with a static evaluator over this walker: lenient in the definition view, strict
	/// while elaborating (spec §7.4). Warnings of the evaluation are reported.
	pub fn evaluate<T>(&mut self, f: impl FnOnce(&mut Evaluator<'_>) -> T) -> T {
		let lenient = !self.elaborating();
		// spec §7.4: only the dims written in the definition itself become opaque, not those of
		// its callees
		let opaque = (lenient && self.depth == 0).then_some(self.next_opaque);
		let mut evaluator = Evaluator::new(self);
		evaluator.set_lenient(lenient);
		evaluator.set_opaque_dims(opaque);
		let result = f(&mut evaluator);
		let warnings = evaluator.take_warnings();
		let next_opaque = evaluator.next_opaque_dim();
		drop(evaluator);
		if let Some(next) = next_opaque {
			self.next_opaque = next;
		}
		self.report_warnings(warnings);
		result
	}

	/// Evaluates an expression; an error is reported and gives [`Value::Unknown`].
	pub fn eval(&mut self, expr: &Expr) -> Value {
		let result = self.evaluate(|evaluator| evaluator.eval(expr));
		result.unwrap_or_else(|error| {
			self.report_eval(&error);
			Value::Unknown
		})
	}

	/// Evaluates a shape; an error is reported and gives a shape about which nothing is known.
	pub fn eval_shape(&mut self, shape: &Shape) -> ShapeValue {
		let result = self.evaluate(|evaluator| evaluator.eval_shape(shape));
		result.unwrap_or_else(|error| {
			self.report_eval(&error);
			ShapeValue::unknown()
		})
	}

	/// Returns the value of a global name as seen from this definition.
	pub(crate) fn global(&self, name: &str) -> Resolved {
		match self.ctx.program.lookup(self.id.module, name) {
			Lookup::Found(id) => self.definition_value(id),
			Lookup::Ambiguous(_) => Resolved::Value(Value::Unknown),
			Lookup::NotFound => match Builtin::from_name(name) {
				Some(builtin) => Resolved::Function(Function::Builtin(builtin)),
				None => Resolved::NotFound,
			},
		}
	}

	/// spec §6.4: the math ops of `std.core` compute static values for static arguments.
	pub(crate) fn definition_value(&self, id: DefinitionId) -> Resolved {
		let program = self.ctx.program;
		let is_core = program
			.module(id.module)
			.is_some_and(|module| module.key == ModuleKey::Std(StdModule::Core));
		let math = program.definition(id).and_then(|d| MathFunction::from_name(&d.name.name));
		match math {
			Some(math) if is_core => Resolved::Function(Function::Math(math)),
			_ => Resolved::Definition(id),
		}
	}

	// --- the definition view ---

	/// Checks the definition on its own: symbolic hyper-parameters and input shapes, the body,
	/// and the declared output shapes.
	pub fn check_definition(&mut self) {
		let definition = self.definition;
		let signature = self.signature;
		for (hparam, info) in definition.signature.hparams.iter().zip(&signature.hparams) {
			let value = self.symbolic(&hparam.name.name, &info.ty, info.optional);
			self.bind(&hparam.name.name, value);
		}
		for input in &definition.signature.inputs {
			let shape = match &input.shape {
				Some(shape) => self.bind_input_shape(shape),
				None => ShapeValue::unknown(),
			};
			// a variadic input has an unknown number of elements, an optional one may be absent
			let value = if input.variadic || input.optional {
				Value::Unknown
			} else {
				self.new_tensor(shape)
			};
			self.record_binding(input.name.span, &value);
			self.bind(&input.name.name, value);
		}
		if let Some(body) = &definition.body {
			self.block(&body.stmts);
		}
		for output in &definition.signature.outputs {
			let Some(shape) = &output.shape else { continue };
			let declared = self.eval_shape(shape);
			if self.definition.kind == crate::ast::DefinitionKind::Op {
				continue;
			}
			if let Some(Value::Tensor(tensor)) = self.lookup(&output.name.name).cloned() {
				let found = self.shape(tensor);
				if let Some(conflict) = super::conflict(&found, &declared) {
					self.report(
						Diagnostic::new(
							Code::ShapeMismatch,
							output.name.span,
							format!(
								"output `{}` has shape {found}, but is declared {declared}",
								output.name.name
							),
						)
						.with_note(conflict.describe()),
					);
				}
			}
		}
	}

	/// The value of a hyper-parameter in the definition view: ints are symbols (spec §7.4),
	/// tuples of ints tuples of symbols, everything else unknown.
	pub(crate) fn symbolic(&mut self, name: &str, spec: &TypeSpec, optional: bool) -> Value {
		if optional {
			return Value::Unknown;
		}
		match spec {
			TypeSpec::Int => Value::Int(Int::parameter(name)),
			TypeSpec::Float => Value::Float(FloatValue::Unknown),
			TypeSpec::Bool => Value::Bool(None),
			TypeSpec::Shape => Value::Shape(ShapeValue::unknown()),
			TypeSpec::Layer => self.new_layer(None, Vec::new()),
			TypeSpec::Enum(symbols) if symbols.len() == 1 => {
				Value::Symbol(symbols.first().cloned().unwrap_or_default())
			}
			TypeSpec::Tuple(items) => Value::Tuple(
				items
					.iter()
					.enumerate()
					.map(|(i, item)| self.symbolic(&format!("{name}[{i}]"), item, false))
					.collect(),
			),
			_ => Value::Unknown,
		}
	}

	/// Evaluates an input shape of the definition view: its whole dims bind shape symbols
	/// (spec §7.2), which are symbolic.
	pub(crate) fn bind_input_shape(&mut self, shape: &Shape) -> ShapeValue {
		let mut head: Option<Vec<Int>> = None;
		let mut dims = Vec::new();
		for dim in &shape.dims {
			match dim {
				// a hyper-parameter with a default is evaluated when its name is first used
				Dim::Expr(Expr { kind: ExprKind::Name(name), .. }) => {
					match self.dim_reference(name) {
						Some(Value::Int(value)) => dims.push(value),
						Some(_) => dims.push(Int::Unknown),
						None => {
							let symbol = Int::symbol(name);
							self.shape_symbols.insert(name.clone());
							self.bind(name, Value::Int(symbol.clone()));
							dims.push(symbol);
						}
					}
				}
				Dim::Expr(expr) => match self.eval(expr) {
					Value::Int(value) => dims.push(value),
					_ => dims.push(Int::Unknown),
				},
				Dim::Unknown(_) => dims.push(Int::Unknown),
				Dim::Any(_) | Dim::Variadic(_) => {
					if let Dim::Variadic(ident) = dim
						&& self.lookup(&ident.name).is_none()
					{
						self.bind(&ident.name, Value::Shape(ShapeValue::unknown()));
					}
					head = Some(std::mem::take(&mut dims));
				}
			}
		}
		match head {
			Some(head) => ShapeValue::Unranked { head, tail: dims },
			None => ShapeValue::Ranked(dims),
		}
	}

	// --- statements ---

	pub fn block(&mut self, stmts: &[Stmt]) {
		let elaborating = self.elaborating();
		for stmt in stmts {
			self.store.work += 1;
			if elaborating {
				// a definite error ends the elaboration; everything after it would follow from it
				if self.has_errors() || !self.within_limits(stmt.span) {
					return;
				}
				self.elaborate_stmt(stmt);
				continue;
			}
			// a failed `assert` of a callee would only give follow-up errors
			if self.store.work > MAX_WORK || (self.is_application() && self.has_errors()) {
				return;
			}
			self.stmt(stmt);
		}
	}

	pub fn stmt(&mut self, stmt: &Stmt) {
		let application = self.is_application();
		match &stmt.kind {
			StmtKind::Doc(_) => {}
			StmtKind::Let { pattern, value } => self.let_stmt(pattern, value),
			StmtKind::Param { kind, name, shape } => {
				let shape = match shape {
					Some(shape) => self.eval_shape(shape),
					None => ShapeValue::unknown(),
				};
				self.params.insert(name.name.clone(), shape.clone());
				if !self.param_kinds.iter().any(|(param, _)| *param == name.name) {
					self.param_kinds.push((name.name.clone(), *kind));
				}
				let tensor = self.new_tensor(shape);
				if self.elaborating() {
					self.param_node(*kind, name, &tensor, stmt.span);
				}
				self.record_binding(name.span, &tensor);
				self.bind(&name.name, tensor);
			}
			StmtKind::Assign { .. }
			| StmtKind::Cond(_)
			| StmtKind::Loop(_)
			| StmtKind::Yield(_)
				if application => {}
			StmtKind::Assign { targets, shape, value } => {
				self.assign(targets, shape.as_ref(), value)
			}
			StmtKind::Group { title, body } if self.elaborating() => {
				self.group(&title.value, body, stmt.span)
			}
			StmtKind::ShapeDecl { name, shape } => self.shape_decl(name, shape),
			StmtKind::OutputShapes { shapes, .. } => {
				let value = self.eval(shapes);
				self.variadic_shapes = Some(value);
			}
			StmtKind::If(conditional) => self.static_if(conditional),
			StmtKind::Cond(conditional) => self.cond(conditional),
			StmtKind::Loop(lp) => {
				self.run_loop(lp);
			}
			StmtKind::Yield(expr) => {
				let values = match &expr.kind {
					ExprKind::Tuple(items) => items.iter().map(|item| self.eval(item)).collect(),
					_ => vec![self.eval(expr)],
				};
				if let Some(slot) = self.yields.last_mut() {
					*slot = Some(values);
				}
			}
			StmtKind::Group { body, .. } => self.block(&body.stmts),
			StmtKind::Assert { condition, message } => {
				let result = self
					.evaluate(|evaluator| evaluator.assert(condition, message.as_ref(), stmt.span));
				if let Err(error) = result {
					self.report_eval(&error);
				}
			}
		}
	}

	fn let_stmt(&mut self, pattern: &Pattern, value: &AstValue) {
		let mut names = Vec::new();
		pattern_names(pattern, &mut names);
		let (result, values) = self.evaluate(|evaluator| {
			let result = evaluator.let_stmt(pattern, value);
			let values: Vec<Option<Value>> =
				names.iter().map(|name| evaluator.lookup(name).cloned()).collect();
			(result, values)
		});
		if let Err(error) = result {
			self.report_eval(&error);
		}
		for (name, value) in names.iter().zip(values) {
			let value = value.unwrap_or(Value::Unknown);
			let value = self.share(value, name);
			self.bind(name, value);
		}
	}

	fn assign(&mut self, targets: &Targets, shape: Option<&Shape>, value: &AstValue) {
		let single = match targets.names.as_slice() {
			[target] if !targets.parenthesized => Some(target.name.as_str()),
			_ => None,
		};
		// spec §15.1: the node of the whole right side takes the binding name
		let mut named = false;
		let value = match value {
			AstValue::Expr(expr) => match single {
				Some(name) if self.elaborating() => {
					let (value, used) = self.eval_named(expr, name);
					named = used;
					value
				}
				_ => self.eval(expr),
			},
			AstValue::Loop(lp) => {
				let names: Vec<&str> = targets.names.iter().map(|t| t.name.as_str()).collect();
				self.run_loop_named(lp, &names)
			}
		};
		if self.elaborating() && !named {
			for target in &targets.names {
				self.count_binding(&target.name);
			}
		}
		match targets.names.as_slice() {
			[target] if !targets.parenthesized => {
				let value = match shape {
					Some(shape) => self.check_declared(target, value, shape),
					None => value,
				};
				self.record_binding(target.span, &value);
				self.bind(&target.name, value);
			}
			names => {
				let parts = match value {
					Value::Tuple(items) if items.len() == names.len() => items,
					_ => vec![Value::Unknown; names.len()],
				};
				for (target, part) in names.iter().zip(parts) {
					self.record_binding(target.span, &part);
					self.bind(&target.name, part);
				}
			}
		}
	}

	/// Checks a tensor against a declared shape (spec §6.3) and returns it with the declared
	/// dims filled in.
	pub(crate) fn check_declared(&mut self, name: &Ident, value: Value, shape: &Shape) -> Value {
		let declared = self.eval_shape(shape);
		let found = match &value {
			Value::Tensor(tensor) => self.shape(*tensor),
			Value::Unknown => ShapeValue::unknown(),
			_ => return value,
		};
		if let Some(conflict) = super::conflict(&found, &declared) {
			self.report(
				Diagnostic::new(
					Code::ShapeMismatch,
					name.span,
					format!("`{}` has shape {found}, but is declared {declared}", name.name),
				)
				.with_note(conflict.describe()),
			);
			return value;
		}
		let refined = super::refine(&found, &declared);
		let tensor = self.new_tensor(refined.clone());
		if let (Value::Tensor(old), Value::Tensor(new)) = (&value, &tensor) {
			self.same_value(*old, *new, refined);
		}
		tensor
	}

	fn shape_decl(&mut self, name: &Ident, shape: &Shape) {
		if self.definition.kind == crate::ast::DefinitionKind::Op {
			let declared = self.eval_shape(shape);
			self.declared_outputs.insert(name.name.clone(), declared);
			return;
		}
		let Some(value) = self.lookup(&name.name).cloned() else { return };
		let checked = self.check_declared(name, value, shape);
		self.bind(&name.name, checked);
	}

	// --- branches (spec §12.2, §12.3) ---

	/// Runs a block in its own frame and returns the frame.
	pub(crate) fn branch(&mut self, block: &Block) -> Frame {
		self.frames.push(Frame::new());
		self.block(&block.stmts);
		self.frames.pop().unwrap_or_default()
	}

	pub(crate) fn static_if(&mut self, conditional: &Conditional) {
		let mut branches: Vec<(Option<&Expr>, &Block)> = Vec::new();
		let mut current = conditional;
		loop {
			branches.push((Some(&current.condition), &current.then_body));
			match &current.else_branch {
				None => break,
				Some(Else::Block(block)) => {
					branches.push((None, block));
					break;
				}
				Some(Else::Chain(next)) => current = next,
			}
		}
		let has_else = branches.last().is_some_and(|(condition, _)| condition.is_none());
		for (index, (condition, block)) in branches.iter().enumerate() {
			let decided = match condition {
				None => Some(true),
				Some(condition) => {
					let result = self.evaluate(|evaluator| {
						evaluator.condition(condition, "the condition of `if`")
					});
					match result {
						Ok(value) => Some(value),
						Err(error) => {
							self.report_eval(&error);
							None
						}
					}
				}
			};
			match decided {
				// spec §7.4: elaboration needs a decidable condition; the error ends it
				None if self.elaborating() => return,
				Some(false) => continue,
				Some(true) => {
					let frame = self.branch(block);
					self.merge(vec![frame], true, None);
					return;
				}
				None => {
					// spec §2: the definition view has all branches whose condition is not known;
					// their errors are left to elaboration, where the active branch is known
					self.suppressed += 1;
					let frames: Vec<Frame> =
						branches[index..].iter().map(|(_, block)| self.branch(block)).collect();
					self.suppressed -= 1;
					self.merge(frames, has_else, None);
					return;
				}
			}
		}
	}

	fn cond(&mut self, conditional: &Conditional) {
		if self.elaborating() {
			return self.elaborate_cond(conditional);
		}
		let mut frames = Vec::new();
		let mut has_else = false;
		let mut current = conditional;
		loop {
			self.eval(&current.condition);
			frames.push(self.branch(&current.then_body));
			match &current.else_branch {
				None => break,
				Some(Else::Block(block)) => {
					frames.push(self.branch(block));
					has_else = true;
					break;
				}
				Some(Else::Chain(next)) => current = next,
			}
		}
		self.merge(frames, has_else, Some(conditional.condition.span));
	}

	/// Makes the names of branches visible that every branch binds or that were bound before
	/// (spec §12.3); a branch that does not bind a name passes the old value through. `cond`
	/// (with the span of its condition) reports names of different ranks.
	pub(crate) fn merge(&mut self, frames: Vec<Frame>, exhaustive: bool, cond: Option<Span>) {
		let names: BTreeSet<String> =
			frames.iter().flat_map(|frame| frame.keys().cloned()).collect();
		for name in names {
			let outer = self.lookup(&name).cloned();
			let mut values: Vec<Option<Value>> = frames
				.iter()
				.map(|frame| frame.get(&name).cloned().or_else(|| outer.clone()))
				.collect();
			if !exhaustive {
				values.push(outer.clone());
			}
			let Some(values) = values.into_iter().collect::<Option<Vec<Value>>>() else { continue };
			let Some((first, rest)) = values.split_first() else { continue };
			if let Some(span) = cond {
				self.check_branch_ranks(&name, &values, span);
			}
			let mut merged = first.clone();
			for value in rest {
				merged = self.merge_values(&merged, value);
			}
			self.bind(&name, merged);
		}
	}

	/// spec §12.3: after `cond`, different ranks of a name are an error.
	pub(crate) fn check_branch_ranks(&mut self, name: &str, values: &[Value], span: Span) {
		let shapes: Vec<ShapeValue> = values
			.iter()
			.filter_map(|value| match value {
				Value::Tensor(tensor) => Some(self.shape(*tensor)),
				_ => None,
			})
			.collect();
		let Some(first) = shapes.first() else { return };
		if let Some(other) = shapes.iter().find(|shape| ranks_differ(first, shape)) {
			self.report(
				Diagnostic::new(
					Code::BranchRankMismatch,
					span,
					format!(
						"`{name}` has shape {first} in one branch of `cond` and {other} in another"
					),
				)
				.with_note(
					"the branches of `cond` may give a name different dims, but not different ranks",
				),
			);
		}
	}

	// --- loops (spec §12.4 to §12.7) ---

	/// Runs a loop and returns its result: the collected `yield` values.
	fn run_loop(&mut self, lp: &Loop) -> Value {
		self.run_loop_named(lp, &[])
	}

	/// Runs a loop whose results are bound to `targets`.
	fn run_loop_named(&mut self, lp: &Loop, targets: &[&str]) -> Value {
		if self.elaborating() {
			return self.elaborate_loop(lp, targets);
		}
		match &lp.kind {
			LoopKind::For { pattern, iterable } => self.for_loop(pattern, iterable, &lp.body),
			LoopKind::Scan { pattern, sequence, options } => {
				self.scan(pattern, sequence, options, &lp.body)
			}
			LoopKind::While { condition, options } => self.while_loop(condition, options, &lp.body),
		}
	}

	fn for_loop(&mut self, pattern: &Pattern, iterable: &Expr, body: &Block) -> Value {
		let value = self.eval(iterable);
		let items = match elements(&value, "`for`") {
			Ok(items) => Some(items),
			Err(EvalErrorKind::NotConcrete { .. }) => None,
			Err(kind) => {
				self.report_eval(&EvalError::new(kind, iterable.span));
				None
			}
		};
		match items {
			Some(items) if items.len() <= UNROLL_LIMIT => self.unroll(pattern, items, body),
			items => {
				let element = match (items, &value) {
					(Some(items), _) => {
						let mut merged = items.first().cloned().unwrap_or(Value::Unknown);
						for item in items.iter().skip(1) {
							merged = self.merge_values(&merged, item);
						}
						merged
					}
					(None, Value::Range(_) | Value::Shape(_)) => Value::Int(Int::Unknown),
					(None, _) => Value::Unknown,
				};
				self.fixpoint(body, |walker| walker.bind_pattern(pattern, element.clone()), |_| {});
				// the number of iterations is not known, so neither is the tuple of results
				Value::Unknown
			}
		}
	}

	/// spec §12.5: one copy of the body per element; carried names take the value of the last
	/// iteration.
	fn unroll(&mut self, pattern: &Pattern, items: Vec<Value>, body: &Block) -> Value {
		let mut columns: Vec<Vec<Value>> = vec![Vec::new(); yield_count(&body.stmts)];
		for item in items {
			self.frames.push(Frame::new());
			self.yields.push(None);
			self.bind_pattern(pattern, item);
			self.block(&body.stmts);
			let yielded = self.yields.pop().flatten();
			let frame = self.frames.pop().unwrap_or_default();
			self.carry(frame);
			if let Some(yielded) = yielded {
				for (column, value) in columns.iter_mut().zip(yielded) {
					column.push(value);
				}
			}
		}
		match <[Vec<Value>; 1]>::try_from(columns) {
			Ok([single]) => Value::Tuple(single),
			Err(columns) => Value::Tuple(columns.into_iter().map(Value::Tuple).collect()),
		}
	}

	/// Names bound before the loop and rebound in the body are carried (spec §12.4).
	pub(crate) fn carry(&mut self, frame: Frame) {
		for (name, value) in frame {
			if self.lookup(&name).is_some() {
				self.bind(&name, value);
			}
		}
	}

	pub(crate) fn bind_pattern(&mut self, pattern: &Pattern, value: Value) {
		match pattern {
			Pattern::Name(ident) => self.bind(&ident.name, value),
			Pattern::Tuple(patterns, _) => {
				let parts = match value {
					Value::Tuple(items) if items.len() == patterns.len() => items,
					Value::Shape(ShapeValue::Ranked(dims)) if dims.len() == patterns.len() => {
						dims.into_iter().map(Value::Int).collect()
					}
					_ => vec![Value::Unknown; patterns.len()],
				};
				for (pattern, part) in patterns.iter().zip(parts) {
					self.bind_pattern(pattern, part);
				}
			}
		}
	}

	/// Runs a loop body until the carried values do not change any more: values that differ
	/// between iterations are merged (spec §12.3), so dims become `_`. Only the diagnostics of the
	/// last pass are kept. Returns the `yield` values of the last pass.
	fn fixpoint(
		&mut self,
		body: &Block,
		bind: impl Fn(&mut Self),
		before_body: impl Fn(&mut Self),
	) -> Option<Vec<Value>> {
		let mark = self.diagnostics.len();
		let mut generalized = false;
		for pass in 0..=MAX_PASSES {
			self.diagnostics.truncate(mark);
			self.frames.push(Frame::new());
			self.yields.push(None);
			bind(self);
			before_body(self);
			self.block(&body.stmts);
			let yielded = self.yields.pop().flatten();
			let frame = self.frames.pop().unwrap_or_default();
			let mut changed = false;
			for (name, value) in frame {
				let Some(outer) = self.lookup(&name).cloned() else { continue };
				let mut merged = self.merge_values(&outer, &value);
				if pass == MAX_PASSES - 1 && !self.same(&merged, &outer) {
					merged = self.generalize(&merged);
					generalized = true;
				}
				if !self.same(&merged, &outer) {
					self.bind(&name, merged);
					changed = true;
				}
			}
			if !changed || (generalized && pass == MAX_PASSES) {
				return yielded;
			}
		}
		None
	}

	/// The integer value of a loop option, if given and known.
	pub(crate) fn option(&mut self, options: &[LoopOption], name: &str) -> Option<Value> {
		let option = options.iter().find(|option| option.name.name == name)?;
		Some(self.eval(&option.value))
	}

	/// spec §12.6: the scanned axis is removed in the body and the yielded values are stacked
	/// along it.
	fn scan(
		&mut self,
		pattern: &Pattern,
		sequence: &Expr,
		options: &[LoopOption],
		body: &Block,
	) -> Value {
		let axis = match self.option(options, "axis") {
			Some(Value::Int(Int::Concrete(axis))) => Some(axis),
			Some(_) => None,
			None => Some(0),
		};
		self.option(options, "reverse");
		let value = self.eval(sequence);
		let sequences = match &value {
			Value::Tuple(items) => items.clone(),
			other => vec![other.clone()],
		};
		let mut length: Option<Int> = None;
		let mut elements = Vec::with_capacity(sequences.len());
		for sequence_value in &sequences {
			let Value::Tensor(tensor) = sequence_value else {
				elements.push(Value::Unknown);
				continue;
			};
			let shape = self.shape(*tensor);
			let (element, dim) = match axis {
				Some(axis) => match remove_axis(&shape, axis) {
					Ok(split) => split,
					Err(kind) => {
						self.report_eval(&EvalError::new(kind, sequence.span));
						(ShapeValue::unknown(), Int::Unknown)
					}
				},
				None => (ShapeValue::unknown(), Int::Unknown),
			};
			match &length {
				Some(first) if first.equals(&dim) == Some(false) => {
					self.report(
						Diagnostic::new(
							Code::SequenceLengths,
							sequence.span,
							format!(
								"the sequences of `scan` have the lengths {first} and {dim} along the scanned axis"
							),
						)
						.with_note("`scan` iterates over sequences of equal length"),
					);
				}
				Some(_) => {}
				None => length = Some(dim),
			}
			let element = self.new_tensor(element);
			elements.push(element);
		}
		let element = match <[Value; 1]>::try_from(elements) {
			Ok([single]) if !matches!(value, Value::Tuple(_)) => single,
			Ok([single]) => Value::Tuple(vec![single]),
			Err(elements) => Value::Tuple(elements),
		};
		let yielded =
			self.fixpoint(body, |walker| walker.bind_pattern(pattern, element.clone()), |_| {});
		self.stacked(yielded, axis, length.unwrap_or(Int::Unknown))
	}

	/// spec §12.7: the condition is evaluated before each iteration; the stacked dim is `_`.
	fn while_loop(&mut self, condition: &Expr, options: &[LoopOption], body: &Block) -> Value {
		self.option(options, "max");
		let axis = match self.option(options, "axis") {
			Some(Value::Int(Int::Concrete(axis))) => Some(axis),
			Some(_) => None,
			None => Some(0),
		};
		let yielded = self.fixpoint(
			body,
			|_| {},
			|walker| {
				walker.eval(condition);
			},
		);
		self.stacked(yielded, axis, Int::Unknown)
	}

	/// Stacks yielded tensors along `axis` with `length` elements.
	fn stacked(&mut self, yielded: Option<Vec<Value>>, axis: Option<i64>, length: Int) -> Value {
		let Some(yielded) = yielded else { return Value::Unknown };
		let mut results = Vec::with_capacity(yielded.len());
		for value in yielded {
			let shape = match (&value, axis) {
				(Value::Tensor(tensor), Some(axis)) => {
					insert_axis(&self.shape(*tensor), axis, length.clone())
				}
				_ => ShapeValue::unknown(),
			};
			results.push(self.new_tensor(shape));
		}
		match <[Value; 1]>::try_from(results) {
			Ok([single]) => single,
			Err(results) => Value::Tuple(results),
		}
	}
}

/// Collects the names a pattern binds.
pub(crate) fn pattern_names(pattern: &Pattern, names: &mut Vec<String>) {
	match pattern {
		Pattern::Name(ident) => {
			if ident.name != "_" {
				names.push(ident.name.clone());
			}
		}
		Pattern::Tuple(patterns, _) => {
			for pattern in patterns {
				pattern_names(pattern, names);
			}
		}
	}
}

/// Number of results of the `yield` at the top level of a loop body (a `group` is no nesting).
pub(crate) fn yield_count(stmts: &[Stmt]) -> usize {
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

/// Normalizes `axis` of a shape of `rank` dims; negative axes count from the end.
pub(crate) fn normalize_axis(axis: i64, rank: usize) -> Result<usize, EvalErrorKind> {
	let signed_rank = i64::try_from(rank).unwrap_or(i64::MAX);
	let normalized = if axis < 0 { axis.saturating_add(signed_rank) } else { axis };
	usize::try_from(normalized)
		.ok()
		.filter(|position| *position < rank)
		.ok_or(EvalErrorKind::AxisOutOfRange { axis, rank })
}

/// Splits a shape into the shape without `axis` and the dim at `axis`.
pub(crate) fn remove_axis(
	shape: &ShapeValue,
	axis: i64,
) -> Result<(ShapeValue, Int), EvalErrorKind> {
	match shape {
		ShapeValue::Ranked(dims) => {
			let position = normalize_axis(axis, dims.len())?;
			let mut rest = dims.clone();
			let dim = rest.remove(position);
			Ok((ShapeValue::Ranked(rest), dim))
		}
		ShapeValue::Unranked { head, tail } => {
			let mut head = head.clone();
			let mut tail = tail.clone();
			let dim = if axis >= 0 {
				match usize::try_from(axis).ok().filter(|p| *p < head.len()) {
					Some(position) => head.remove(position),
					None => return Ok((ShapeValue::unknown(), Int::Unknown)),
				}
			} else {
				match normalize_axis(axis, tail.len()) {
					Ok(position) => tail.remove(position),
					Err(_) => return Ok((ShapeValue::unknown(), Int::Unknown)),
				}
			};
			Ok((ShapeValue::Unranked { head, tail }, dim))
		}
	}
}

/// Inserts a dim at `axis` of the result; a negative axis counts from the end of the result.
pub(crate) fn insert_axis(shape: &ShapeValue, axis: i64, dim: Int) -> ShapeValue {
	match shape {
		ShapeValue::Ranked(dims) => match normalize_axis(axis, dims.len() + 1) {
			Ok(position) => {
				let mut dims = dims.clone();
				dims.insert(position, dim);
				ShapeValue::Ranked(dims)
			}
			Err(_) => ShapeValue::unknown(),
		},
		ShapeValue::Unranked { head, tail } => {
			let mut head = head.clone();
			let mut tail = tail.clone();
			if axis >= 0 {
				match usize::try_from(axis).ok().filter(|p| *p <= head.len()) {
					Some(position) => head.insert(position, dim),
					None => return ShapeValue::unknown(),
				}
			} else {
				match normalize_axis(axis, tail.len() + 1) {
					Ok(position) => tail.insert(position, dim),
					Err(_) => return ShapeValue::unknown(),
				}
			}
			ShapeValue::Unranked { head, tail }
		}
	}
}

impl Env for Walker<'_, '_> {
	fn resolve(&mut self, name: &str) -> Resolved {
		if let Some(value) = self.lookup(name) {
			return Resolved::Value(value.clone());
		}
		if let Some(default) = self.pending.remove(name) {
			let value = self.default_value(name, default);
			return Resolved::Value(value);
		}
		if self.locals.contains(name) {
			return Resolved::Value(Value::Unknown);
		}
		self.global(name)
	}

	fn resolve_qualified(&mut self, alias: &str, name: &str) -> Option<Resolved> {
		match self.ctx.program.lookup_qualified(self.id.module, alias, name) {
			QualifiedLookup::Found(id) => Some(self.definition_value(id)),
			QualifiedLookup::UnknownAlias => None,
			_ => Some(Resolved::Value(Value::Unknown)),
		}
	}

	fn shape_of(&mut self, tensor: TensorRef) -> ShapeValue {
		self.shape(tensor)
	}

	fn runtime_size(&mut self, tensor: TensorRef, axis: i64) -> Option<Int> {
		if axis.unsigned_abs() > MAX_RUNTIME_AXIS {
			return None;
		}
		let builder = self.store.graph.as_mut()?;
		let value = builder.value_of(tensor)?;
		let mut shape = self.store.tensors.get(tensor.0 as usize)?.clone();
		// spec §7.4: a dim of unknown rank the program reads exists, so the shape gets it
		let slot = match &mut shape {
			ShapeValue::Ranked(dims) => {
				let rank = i64::try_from(dims.len()).ok()?;
				dims.get_mut(usize::try_from(if axis < 0 { axis + rank } else { axis }).ok()?)?
			}
			ShapeValue::Unranked { head, .. } if axis >= 0 => {
				let at = usize::try_from(axis).ok()?;
				if head.len() <= at {
					head.resize(at + 1, Int::Unknown);
				}
				head.get_mut(at)?
			}
			ShapeValue::Unranked { tail, .. } => {
				let from_end = usize::try_from(axis.checked_neg()?).ok()?;
				if tail.len() < from_end {
					let missing = from_end - tail.len();
					tail.splice(0..0, std::iter::repeat_n(Int::Unknown, missing));
				}
				let at = tail.len() - from_end;
				tail.get_mut(at)?
			}
		};
		if *slot != Int::Unknown {
			return None;
		}
		let dim = builder.runtime_dim();
		*slot = dim.clone();
		builder.set_shape(value, shape.clone());
		if let Some(stored) = self.store.tensors.get_mut(tensor.0 as usize) {
			*stored = shape;
		}
		Some(dim)
	}

	fn call(
		&mut self,
		definition: DefinitionId,
		kind: CallKind,
		args: Vec<CallArg>,
		span: Span,
	) -> Result<Value, EvalError> {
		self.record_callee(span, definition);
		Ok(match kind {
			CallKind::Apply => self.apply(definition, None, args, span),
			CallKind::LayerValue | CallKind::Bare => self.new_layer(Some(definition), args),
		})
	}

	fn member(&mut self, base: &Value, name: &Ident, span: Span) -> Result<Value, EvalError> {
		Ok(match base {
			// spec §9.1: `.name` selects an output of a multi-output call
			Value::Tuple(items) => {
				let names = match items.first() {
					Some(Value::Tensor(first)) => self.store.outputs.get(first),
					_ => None,
				};
				names
					.and_then(|names| names.iter().position(|output| *output == name.name))
					.and_then(|position| items.get(position).cloned())
					.unwrap_or(Value::Unknown)
			}
			Value::Layer(layer) => self.member_of(*layer, &name.name, span),
			_ => Value::Unknown,
		})
	}

	fn tensor_operator(
		&mut self,
		operator: TensorOperator,
		operands: &[Value],
		span: Span,
	) -> Result<Value, EvalError> {
		if let (TensorOperator::Unary(UnaryOp::Plus), [operand]) = (operator, operands) {
			return Ok(operand.clone());
		}
		let values = operands;
		let operands: Vec<Operand> = operands
			.iter()
			.map(|value| match value {
				Value::Tensor(tensor) => Operand::Tensor(self.shape(*tensor)),
				Value::Int(_) | Value::Float(_) | Value::Bool(_) => Operand::Static,
				_ => Operand::Unknown,
			})
			.collect();
		let result = match (operator, operands.as_slice()) {
			(TensorOperator::Binary(op), [a, b]) => {
				operators::binary(op, a, b, &self.shape_symbols, span)
			}
			(TensorOperator::Unary(_), [Operand::Tensor(shape)]) => Ok(shape.clone()),
			(TensorOperator::Transpose, [Operand::Tensor(shape)]) => {
				operators::transpose(shape, span)
			}
			(TensorOperator::Math(function), operands) => operators::math(function, operands, span),
			_ => Ok(ShapeValue::unknown()),
		};
		let shape = result.unwrap_or_else(|diagnostic| {
			self.report(*diagnostic);
			ShapeValue::unknown()
		});
		let tensor = self.new_tensor(shape);
		if self.elaborating() {
			self.operator_node(operator, values, &tensor, span);
		} else if self.store.view.is_some()
			&& let Some(definition) = self.operator_definition(operator, values)
		{
			self.record_callee(span, definition);
		}
		Ok(tensor)
	}

	fn tensor_index(
		&mut self,
		tensor: TensorRef,
		indices: Vec<TensorIndex>,
		span: Span,
	) -> Result<Value, EvalError> {
		let shape =
			operators::index(&self.shape(tensor), &indices, span).unwrap_or_else(|diagnostic| {
				self.report(*diagnostic);
				ShapeValue::unknown()
			});
		let result = self.new_tensor(shape);
		if self.elaborating() {
			self.index_node(tensor, indices, &result, span);
		}
		Ok(result)
	}

	fn rearrange(
		&mut self,
		tensor: TensorRef,
		patterns: Patterns,
		span: Span,
	) -> Result<Value, EvalError> {
		// spec §7.5: names bound before name the axis and give its size
		let mut known = BTreeMap::new();
		for ident in patterns.names() {
			let value = match self.lookup(&ident.name) {
				Some(value) => Some(value.clone()),
				None => self
					.pending
					.remove(ident.name.as_str())
					.map(|default| self.default_value(&ident.name, default)),
			};
			if let Some(value) = value {
				known.insert(ident.name.clone(), value);
			}
		}
		let input = self.shape(tensor);
		let solution = match rearrange::solve(&patterns, &input, &known) {
			Ok(solution) => solution,
			Err(diagnostic) => {
				self.report(*diagnostic);
				// the names stay usable, of unknown value
				for ident in patterns.names() {
					if !known.contains_key(&ident.name) {
						let value = match patterns.is_splat(&ident.name) {
							true => Value::Shape(ShapeValue::unknown()),
							false => Value::Int(Int::Unknown),
						};
						self.bind(&ident.name, value);
					}
				}
				return Ok(self.new_tensor(ShapeValue::unknown()));
			}
		};
		for (name, value) in solution.bound {
			self.bind(&name, value);
		}
		let result = self.new_tensor(solution.output);
		if self.elaborating() {
			self.rearrange_node(tensor, solution.from, solution.to, &result, span);
		}
		Ok(result)
	}

	fn call_layer(
		&mut self,
		layer: LayerRef,
		args: Vec<CallArg>,
		span: Span,
	) -> Result<Value, EvalError> {
		let definition = self.store.layers.get(layer.0 as usize).and_then(|info| info.definition);
		if let Some(definition) = definition {
			self.record_callee(span, definition);
		}
		Ok(match definition {
			Some(definition) => self.apply(definition, Some(layer), args, span),
			None => Value::Unknown,
		})
	}
}
