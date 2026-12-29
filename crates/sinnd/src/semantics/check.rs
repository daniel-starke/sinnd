//! The checker of one definition: its signature (spec §5.1), scopes with one namespace for static
//! and tensor values (spec §6.1), rebinding (spec §6.2), statements and their scoping rules
//! (spec §12), `op` body restrictions (spec §5.3) and docstring placement (spec §14).
//! Expressions and calls are checked in [`super::expr`].

use super::members::Member;
use super::signature::{SignatureInfo, quoted_list};
use super::types::{Fit, Ty, TypeSpec, fits, join_types};
use super::{DefinitionInfo, TensorBinding};
use crate::ast::{
	Block, Conditional, Definition, DefinitionKind, Dim, Else, Expr, ExprKind, Ident, Loop,
	LoopKind, LoopOption, ParamKind, Pattern, Shape, Stmt, StmtKind, Targets, Value as AstValue,
};
use crate::diag::{Code, Diagnostic, Diagnostics};
use crate::modules::{DefinitionId, Program};
use crate::source::Span;
use std::collections::{BTreeMap, BTreeSet};

/// What an expression evaluates to, as far as it is known before elaboration.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Value {
	Tensor,
	/// A static tuple of tensors: a variadic input, a variadic output, the result of a `for`
	/// that yields tensors (spec §12.5).
	TensorTuple,
	Static(Ty),
	Layer(LayerValue),
	/// A tuple of layer values, e.g. the instance tuple of a `let`-bound `for` (spec §12.5).
	LayerTuple(LayerValue),
	/// Several results: the outputs of a call (`origin` names the callee) or the results of a
	/// loop with `yield (a, b)`. They must be destructured or selected (spec §9.1).
	Multi {
		items: Vec<Value>,
		names: Vec<String>,
		origin: Option<String>,
	},
	/// The result of `zip` or `enumerate`: the element values of one iteration.
	Zipped(Vec<Value>),
	/// Not known before elaboration, or an error was reported already; accepted everywhere.
	Unknown,
}

/// A layer value (spec §9.2, §9.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct LayerValue {
	/// `None` for a `layer` hyper-parameter, whose definition is chosen by the caller.
	pub definition: Option<DefinitionId>,
	/// A `let`-bound instance; otherwise a template.
	pub shared: bool,
}

impl Value {
	/// Returns `true` for values that are tensors at run time.
	pub fn is_tensor(&self) -> bool {
		matches!(self, Value::Tensor | Value::TensorTuple)
	}

	/// Describes the kind of the value for messages.
	pub fn describe(&self) -> String {
		match self {
			Value::Tensor => "a tensor".to_owned(),
			Value::TensorTuple => "a tuple of tensors".to_owned(),
			Value::Static(ty) => format!("`{ty}`"),
			Value::Layer(_) => "a layer value".to_owned(),
			Value::LayerTuple(_) => "a tuple of layer values".to_owned(),
			Value::Multi { .. } => "several results".to_owned(),
			Value::Zipped(_) => "the result of `zip`".to_owned(),
			Value::Unknown => "a value".to_owned(),
		}
	}
}

/// Returns the value of something that is either `a` or `b`.
pub(super) fn join_values(a: &Value, b: &Value) -> Value {
	match (a, b) {
		_ if a == b => a.clone(),
		(Value::Static(x), Value::Static(y)) => Value::Static(join_types(x, y)),
		(Value::Tensor, Value::Unknown) | (Value::Unknown, Value::Tensor) => Value::Tensor,
		(Value::Layer(x), Value::Layer(y)) => Value::Layer(LayerValue {
			definition: if x.definition == y.definition { x.definition } else { None },
			shared: x.shared && y.shared,
		}),
		_ => Value::Unknown,
	}
}

/// How a name was bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Class {
	Input,
	HParam,
	ShapeSymbol,
	Let,
	/// A `for` pattern variable: immutable, static or tensor.
	ForVar,
	/// Bound by `=` or a `scan` pattern.
	Tensor,
	Param(ParamKind),
}

impl Class {
	/// Returns `true` for names of tensors, which `=` may rebind.
	pub fn is_tensor(self) -> bool {
		matches!(self, Class::Input | Class::Tensor | Class::Param(_))
	}

	/// Describes the class for messages.
	pub fn describe(self) -> &'static str {
		match self {
			Class::Input => "an input",
			Class::HParam => "a hyper-parameter",
			Class::ShapeSymbol => "a shape symbol",
			Class::Let => "a `let` value",
			Class::ForVar => "a `for` loop variable",
			Class::Tensor => "a tensor",
			Class::Param(ParamKind::Param) => "a `param`",
			Class::Param(ParamKind::State) => "a `state`",
		}
	}
}

/// A name in scope.
#[derive(Debug, Clone)]
pub(super) struct Binding {
	pub class: Class,
	pub value: Value,
	pub span: Span,
}

impl Binding {
	/// Returns `true` if the binding holds a static value (as opposed to tensors), for the merge
	/// of branches.
	fn is_static(&self) -> bool {
		!self.class.is_tensor() && !self.value.is_tensor()
	}
}

/// Names bound in one block.
#[derive(Debug, Default)]
pub(super) struct Frame {
	names: BTreeMap<String, Binding>,
}

/// Why a name bound in a block is not visible after it.
#[derive(Debug, Clone, Copy)]
enum DropReason {
	SomeBranches,
	LoopBody,
}

/// Where a block stands, for docstrings (spec §14).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlockKind {
	Definition,
	Nested,
}

/// The `yield` of the innermost loop.
#[derive(Debug, Default)]
struct YieldSlot {
	span: Option<Span>,
	values: Option<Vec<Value>>,
	/// `yield_allowed` outside the loop.
	outer_allowed: bool,
}

/// Annotations whose arguments are static expressions over the definition (interop §2.2).
const EXPRESSION_ANNOTATIONS: &[&str] =
	&["onnx_attr", "onnx_inputs", "onnx_decompose_if", "nnef_attr"];

pub(super) struct Checker<'a> {
	pub program: &'a Program,
	pub signatures: &'a BTreeMap<DefinitionId, SignatureInfo>,
	pub members: &'a mut BTreeMap<DefinitionId, BTreeMap<String, Member>>,
	pub diagnostics: &'a mut Diagnostics,
	pub id: DefinitionId,
	pub definition: &'a Definition,
	frames: Vec<Frame>,
	/// Number of tensor bindings per name, for stable ids (spec §6.2).
	versions: BTreeMap<String, u32>,
	bindings: Vec<TensorBinding>,
	dropped: BTreeMap<String, (Span, DropReason)>,
	loop_depth: usize,
	cond_depth: usize,
	/// `> 0` inside `[...]` of an index, where `end` is allowed.
	pub index_depth: usize,
	yields: Vec<YieldSlot>,
	yield_allowed: bool,
	/// While the default of hyper-parameter `i` is checked: hyper-parameters `i..` are not
	/// visible (spec §5.1).
	pub hidden_from: Option<usize>,
	/// While dims of an input shape are checked (for the note on unbound symbols).
	pub in_input_shape: bool,
	/// While annotation arguments are checked: `param`s, `state`s and `let`s of every branch
	/// are visible (interop §2.2).
	pub annotation: bool,
	/// `param`s, `state`s and `let`s bound anywhere in the body.
	anywhere: BTreeMap<String, Value>,
	output_shapes_declared: bool,
}

impl<'a> Checker<'a> {
	pub fn new(
		program: &'a Program,
		signatures: &'a BTreeMap<DefinitionId, SignatureInfo>,
		members: &'a mut BTreeMap<DefinitionId, BTreeMap<String, Member>>,
		diagnostics: &'a mut Diagnostics,
		id: DefinitionId,
		definition: &'a Definition,
	) -> Self {
		Checker {
			program,
			signatures,
			members,
			diagnostics,
			id,
			definition,
			frames: vec![Frame::default()],
			versions: BTreeMap::new(),
			bindings: Vec::new(),
			dropped: BTreeMap::new(),
			loop_depth: 0,
			cond_depth: 0,
			index_depth: 0,
			yields: Vec::new(),
			yield_allowed: false,
			hidden_from: None,
			in_input_shape: false,
			annotation: false,
			anywhere: BTreeMap::new(),
			output_shapes_declared: false,
		}
	}

	/// Checks the definition and returns what later passes need.
	pub fn check(mut self) -> DefinitionInfo {
		self.signature();
		if let Some(body) = &self.definition.body {
			self.block(&body.stmts, BlockKind::Definition);
		}
		self.finish();
		DefinitionInfo { bindings: self.bindings }
	}

	// --- helpers ---

	pub fn push(&mut self, diagnostic: Diagnostic) {
		self.diagnostics.push(diagnostic);
	}

	pub fn error(&mut self, code: Code, span: Span, message: impl Into<String>) {
		self.diagnostics.push(Diagnostic::new(code, span, message));
	}

	pub fn is_op(&self) -> bool {
		self.definition.kind == DefinitionKind::Op
	}

	/// Returns the signature of this definition.
	pub fn own_signature(&self) -> Option<&'a SignatureInfo> {
		self.signatures.get(&self.id)
	}

	pub fn lookup(&self, name: &str) -> Option<&Binding> {
		self.frames.iter().rev().find_map(|frame| frame.names.get(name))
	}

	/// Returns a binding that annotations may see in addition to the scope.
	pub fn annotation_value(&self, name: &str) -> Option<Value> {
		if self.annotation { self.anywhere.get(name).cloned() } else { None }
	}

	pub(super) fn insert(&mut self, name: &str, binding: Binding) {
		self.dropped.remove(name);
		if let Some(frame) = self.frames.last_mut() {
			frame.names.insert(name.to_owned(), binding);
		}
	}

	/// Reports an unknown name, with a note if it was bound in a block that hides it.
	pub fn unknown_name(&mut self, name: &str, span: Span) {
		let mut diagnostic =
			Diagnostic::new(Code::UnknownName, span, format!("unknown name `{name}`"));
		match self.dropped.get(name) {
			Some(&(bound, DropReason::SomeBranches)) => {
				diagnostic =
					diagnostic.with_label(bound, "bound here, but not in every branch").with_note(
						"a name bound in a branch is visible after it only if every branch binds it, or \
					 if it was bound before",
					);
			}
			Some(&(bound, DropReason::LoopBody)) => {
				diagnostic = diagnostic
					.with_label(bound, "bound here, inside a loop body")
					.with_note("names first bound in a loop body are local to one iteration")
					.with_help("bind it before the loop to carry it out of the loop");
			}
			None if self.in_input_shape => {
				diagnostic = diagnostic.with_note(
					"a shape symbol is bound by its first use as a whole dim, such as `C` in `[N, C]`",
				);
			}
			None => {}
		}
		self.push(diagnostic);
	}

	// --- signature (spec §5.1) ---

	fn signature(&mut self) {
		let definition = self.definition;
		let signature = &definition.signature;
		let Some(info) = self.own_signature() else { return };
		let mut names: BTreeMap<&str, Span> = BTreeMap::new();
		for (name, what) in signature
			.inputs
			.iter()
			.map(|input| (&input.name, "input"))
			.chain(signature.hparams.iter().map(|hparam| (&hparam.name, "hyper-parameter")))
		{
			if let Some(&first) = names.get(name.name.as_str()) {
				self.push(
					Diagnostic::new(
						Code::DuplicateSignatureName,
						name.span,
						format!("{what} `{}` repeats a name of the signature", name.name),
					)
					.with_label(first, "first declared here"),
				);
			} else {
				names.insert(&name.name, name.span);
			}
		}
		let mut outputs: BTreeMap<&str, Span> = BTreeMap::new();
		for output in &signature.outputs {
			let name = &output.name;
			if let Some(&first) = outputs.get(name.name.as_str()) {
				self.push(
					Diagnostic::new(
						Code::DuplicateSignatureName,
						name.span,
						format!("output `{}` is declared twice", name.name),
					)
					.with_label(first, "first declared here"),
				);
			} else if let Some(hparam) = signature.hparams.iter().find(|h| h.name.name == name.name)
			{
				self.push(
					Diagnostic::new(
						Code::DuplicateSignatureName,
						name.span,
						format!("output `{}` has the name of a hyper-parameter", name.name),
					)
					.with_label(hparam.name.span, "hyper-parameter"),
				);
			}
			outputs.insert(&name.name, name.span);
		}
		self.input_order();
		self.variadic_outputs();
		// all hyper-parameters are visible in input shapes (spec §7.2)
		for (hparam, hparam_info) in signature.hparams.iter().zip(&info.hparams) {
			let value = hparam_value(&hparam_info.ty);
			let binding = Binding { class: Class::HParam, value, span: hparam.name.span };
			if self.lookup(&hparam.name.name).is_none() {
				self.insert(&hparam.name.name, binding);
			}
		}
		for input in &signature.inputs {
			let name = &input.name;
			if self.lookup(&name.name).is_some() {
				continue;
			}
			let value = if input.variadic { Value::TensorTuple } else { Value::Tensor };
			self.record_tensor_binding(name);
			self.insert(&name.name, Binding { class: Class::Input, value, span: name.span });
		}
		for input in &signature.inputs {
			if let Some(shape) = &input.shape {
				self.input_shape(shape);
			}
		}
		for (index, hparam) in signature.hparams.iter().enumerate() {
			let Some(default) = &hparam.default else { continue };
			self.hidden_from = Some(index);
			let value = self.expr(default);
			self.hidden_from = None;
			let declared = hparam.ty.as_ref().map(TypeSpec::from_ast);
			self.check_default(&hparam.name, declared.as_ref(), &value, default.span);
			// an untyped hyper-parameter has the type of its default (spec §5.1)
			if hparam.ty.is_none() && matches!(value, Value::Static(_) | Value::Layer(_)) {
				let value = match value {
					Value::Static(Ty::Nothing) => Value::Unknown,
					other => other,
				};
				if let Some(frame) = self.frames.first_mut()
					&& let Some(binding) = frame.names.get_mut(&hparam.name.name)
					&& binding.class == Class::HParam
				{
					binding.value = value;
				}
			}
		}
	}

	/// spec §5.1: required inputs, then optional inputs, then at most one variadic input.
	fn input_order(&mut self) {
		let inputs = &self.definition.signature.inputs;
		let mut optional: Option<&Ident> = None;
		let mut variadic: Option<&Ident> = None;
		for input in inputs {
			let name = &input.name;
			let problem = if let Some(previous) = variadic {
				Some((
					format!("input `{}` follows the variadic input `{}`", name.name, previous.name),
					previous.span,
					"a variadic input must come last",
				))
			} else if input.variadic && input.optional {
				Some((
					format!("variadic input `{}` cannot be optional", name.name),
					input.span,
					"it already takes any number of tensors, also none",
				))
			} else if !input.variadic && !input.optional {
				optional.map(|previous| {
					(
						format!(
							"required input `{}` follows the optional input `{}`",
							name.name, previous.name
						),
						previous.span,
						"required inputs come before optional ones",
					)
				})
			} else {
				None
			};
			if let Some((message, label_span, label)) = problem {
				self.push(
					Diagnostic::new(Code::InputOrder, name.span, message)
						.with_label(label_span, label),
				);
			}
			if input.variadic {
				variadic = variadic.or(Some(name));
			} else if input.optional {
				optional = optional.or(Some(name));
			}
		}
	}

	/// spec §5.1: one variadic output, only in an `op`, as the last output.
	fn variadic_outputs(&mut self) {
		let outputs = &self.definition.signature.outputs;
		let last = outputs.len().saturating_sub(1);
		let mut seen = false;
		for (index, output) in outputs.iter().enumerate() {
			if !output.variadic {
				continue;
			}
			let message = if !self.is_op() {
				Some("only an `op` can have a variadic output")
			} else if seen {
				Some("an `op` has at most one variadic output")
			} else if index != last {
				Some("a variadic output must be the last output")
			} else if output.shape.is_some() {
				Some("a variadic output has no shape; the body declares the shapes of its elements")
			} else {
				None
			};
			seen = true;
			if let Some(message) = message {
				self.error(Code::MisplacedVariadicOutput, output.name.span, message);
			}
		}
	}

	/// Binds the shape symbols of an input shape (spec §7.2) and checks its dims.
	fn input_shape(&mut self, shape: &Shape) {
		for dim in &shape.dims {
			match dim {
				Dim::Expr(Expr { kind: ExprKind::Name(name), span }) => {
					self.input_dim(name, *span, false);
				}
				Dim::Expr(expr) => {
					self.in_input_shape = true;
					let value = self.operand(expr);
					self.in_input_shape = false;
					self.expect_dim(&value, expr.span);
				}
				Dim::Variadic(ident) => self.input_dim(&ident.name, ident.span, true),
				Dim::Unknown(_) | Dim::Any(_) => {}
			}
		}
	}

	/// A whole dim `name` (or `name...` if `variadic`) of an input shape: binds a new shape symbol
	/// at its first occurrence, or refers to a hyper-parameter (spec §7.2).
	fn input_dim(&mut self, name: &str, span: Span, variadic: bool) {
		let Some(binding) = self.lookup(name).cloned() else {
			let value = Value::Static(if variadic { Ty::Shape } else { Ty::Int });
			self.insert(name, Binding { class: Class::ShapeSymbol, value, span });
			return;
		};
		let written = if variadic { format!("{name}...") } else { name.to_owned() };
		match binding.class {
			Class::HParam => {
				let Some(ty) =
					self.own_signature().and_then(|s| s.hparam(name)).map(|(_, h)| &h.ty)
				else {
					return;
				};
				let fits = if variadic { ty.can_be_dims() } else { ty.can_be_dim() };
				if !fits {
					let needs = if variadic { "a shape" } else { "an `int`" };
					self.push(
						Diagnostic::new(
							Code::HParamNotDim,
							span,
							format!(
								"hyper-parameter `{name}` of type `{ty}` cannot be the dim `{written}`"
							),
						)
						.with_label(binding.span, "declared here")
						.with_note(format!("a hyper-parameter in an input shape must be {needs}")),
					);
				}
			}
			Class::ShapeSymbol => {
				let is_dims = binding.value == Value::Static(Ty::Shape);
				if is_dims != variadic {
					let message = if variadic {
						format!("`{name}` is a single dim; write `{name}` instead of `{name}...`")
					} else {
						format!("`{name}` stands for several dims; write `{name}...`")
					};
					self.push(
						Diagnostic::new(Code::TypeMismatch, span, message)
							.with_label(binding.span, "bound here"),
					);
				}
			}
			class => self.push(
				Diagnostic::new(
					Code::KindClash,
					span,
					format!("`{name}` is {} and cannot be a dim", class.describe()),
				)
				.with_label(binding.span, "declared here"),
			),
		}
	}

	fn check_default(
		&mut self,
		name: &Ident,
		declared: Option<&TypeSpec>,
		value: &Value,
		span: Span,
	) {
		let what = format!("the default of `{}`", name.name);
		let message = match (value, declared) {
			(Value::Unknown | Value::Static(Ty::Nothing), _) => None,
			(Value::Layer(_), Some(spec)) if !spec.accepts_layer() => {
				Some((Code::TypeMismatch, format!("{what} must be `{spec}`, found a layer value")))
			}
			(Value::Layer(_), _) => None,
			(Value::Static(ty), Some(spec)) if spec.is_layer() => {
				Some((Code::TypeMismatch, format!("{what} must be a layer value, found `{ty}`")))
			}
			(Value::Static(ty), Some(spec)) if fits(spec, ty) == Fit::No => {
				Some((Code::TypeMismatch, format!("{what} must be `{spec}`, found `{ty}`")))
			}
			(Value::Static(_), _) => None,
			(other, _) => Some((
				Code::ExpectedStatic,
				format!("{what} must be static, found {}", other.describe()),
			)),
		};
		if let Some((code, message)) = message {
			self.error(code, span, message);
		}
	}

	/// Checks what the body must have provided (spec §5.1, §5.3) and the annotation arguments.
	fn finish(&mut self) {
		let definition = self.definition;
		let Some(info) = self.own_signature() else { return };
		for output in &definition.signature.outputs {
			let name = &output.name;
			if !self.is_op() {
				match self.lookup(&name.name).cloned() {
					Some(binding) if matches!(binding.class, Class::Tensor | Class::Param(_)) => {}
					Some(binding) if binding.class == Class::Input => self.push(
						Diagnostic::new(
							Code::OutputNotBound,
							name.span,
							format!("output `{}` is not bound in the body", name.name),
						)
						.with_label(binding.span, "only the input of the same name")
						.with_help(format!("bind it in the body, e.g. `{} = ...`", name.name)),
					),
					Some(binding) => self.push(
						Diagnostic::new(
							Code::OutputNotBound,
							name.span,
							format!(
								"output `{}` is {}, not a tensor",
								name.name,
								binding.class.describe()
							),
						)
						.with_label(binding.span, "bound here"),
					),
					None => {
						let mut diagnostic = Diagnostic::new(
							Code::OutputNotBound,
							name.span,
							format!("output `{}` is not bound in the body", name.name),
						);
						if let Some(&(span, _)) = self.dropped.get(&name.name) {
							diagnostic = diagnostic.with_label(
								span,
								"bound here, but not visible at the end of the body",
							);
						}
						self.push(diagnostic);
					}
				}
			} else if output.variadic && !self.output_shapes_declared {
				self.push(
					Diagnostic::new(
						Code::VariadicOutputShapes,
						name.span,
						format!(
							"the body of `{}` must declare the shapes of `{}`",
							info.name, name.name
						),
					)
					.with_help(format!("add `{}: shapes` with a tuple of shapes", name.name)),
				);
			}
			if let Some(shape) = &output.shape {
				self.shape_value(shape);
			}
		}
		for annotation in &definition.annotations {
			if !EXPRESSION_ANNOTATIONS.contains(&annotation.name.name.as_str()) {
				continue;
			}
			let Some(args) = &annotation.args else { continue };
			self.annotation = true;
			for arg in &args.items {
				let expr = match arg {
					crate::ast::Arg::Positional(expr) => expr,
					crate::ast::Arg::Named { value, .. } => value,
				};
				self.expr(expr);
			}
			self.annotation = false;
		}
	}

	// --- blocks and statements ---

	fn block(&mut self, stmts: &[Stmt], kind: BlockKind) {
		for (index, stmt) in stmts.iter().enumerate() {
			if let StmtKind::Doc(_) = &stmt.kind {
				// spec §14: the first statement of a body, or directly after an item
				let documents_item =
					index.checked_sub(1).and_then(|i| stmts.get(i)).is_some_and(|previous| {
						matches!(
							previous.kind,
							StmtKind::Let { .. } | StmtKind::Param { .. } | StmtKind::Assign { .. }
						)
					});
				if !documents_item && !(index == 0 && kind == BlockKind::Definition) {
					self.push(
						Diagnostic::new(
							Code::StrayString,
							stmt.span,
							"string literal has no effect",
						)
						.with_note(
							"a docstring is the first statement of a body or follows a `param`, \
								 `state`, `let` or assignment",
						)
						.with_help("use `#` for a comment"),
					);
				}
				continue;
			}
			self.stmt(stmt);
		}
	}

	fn op_restriction(&mut self, span: Span, what: &str) {
		self.push(
			Diagnostic::new(
				Code::OpBodyStatement,
				span,
				format!("an `op` body cannot contain {what}"),
			)
			.with_note(
				"an `op` body describes only the interface: docstrings, `param`, `state`, `let`, \
				 static `if`, `assert` and output shapes",
			)
			.with_help("make it a `layer` to give it a body graph"),
		);
	}

	fn stmt(&mut self, stmt: &Stmt) {
		let op = self.is_op();
		match &stmt.kind {
			StmtKind::Doc(_) => {}
			StmtKind::Let { pattern, value } => {
				let value = match value {
					AstValue::Expr(expr) => self.expr(expr),
					AstValue::Loop(lp) => self.loop_value(lp),
				};
				self.bind_let(pattern, value);
			}
			StmtKind::Param { kind, name, shape } => {
				self.param(*kind, name, shape.as_ref(), stmt.span)
			}
			StmtKind::Assign { .. } if op => self.op_restriction(stmt.span, "tensor assignments"),
			StmtKind::Assign { targets, shape, value } => {
				self.assign(targets, shape.as_ref(), value, stmt.span)
			}
			StmtKind::ShapeDecl { name, shape } => self.shape_decl(name, shape),
			StmtKind::OutputShapes { name, shapes } => self.output_shapes(name, shapes),
			StmtKind::If(conditional) => self.conditional(conditional, true),
			StmtKind::Cond(_) if op => self.op_restriction(stmt.span, "`cond`"),
			StmtKind::Cond(conditional) => self.conditional(conditional, false),
			StmtKind::Loop(_) if op => {
				self.op_restriction(stmt.span, "loops other than `let ... = for`")
			}
			StmtKind::Loop(lp) => {
				if self.run_loop(lp).is_some() {
					self.push(
						Diagnostic::new(
							Code::LoopResult,
							stmt.span,
							"the loop has a `yield`, but its result is not bound",
						)
						.with_help("bind the result, e.g. `ys = for ...`, or remove the `yield`"),
					);
				}
			}
			StmtKind::Yield(expr) => self.yield_stmt(expr, stmt.span),
			StmtKind::Group { .. } if op => self.op_restriction(stmt.span, "`group`"),
			StmtKind::Group { body, .. } => self.block(&body.stmts, BlockKind::Nested),
			StmtKind::Assert { condition, .. } => self.static_condition(condition, "assert"),
		}
	}

	/// Binds a `let` pattern (spec §6.1): static values and layer values, which become shared
	/// instances (spec §9.2).
	fn bind_let(&mut self, pattern: &Pattern, value: Value) {
		match pattern {
			Pattern::Name(ident) => {
				let value = match value {
					Value::Static(_) | Value::Unknown => value,
					Value::Layer(layer) => Value::Layer(LayerValue { shared: true, ..layer }),
					Value::LayerTuple(layer) => {
						Value::LayerTuple(LayerValue { shared: true, ..layer })
					}
					Value::Zipped(_) => Value::Static(Ty::Unknown),
					Value::Tensor | Value::TensorTuple => {
						self.push(
							Diagnostic::new(
								Code::ExpectedStatic,
								ident.span,
								format!(
									"`let` binds static values and layer instances; `{}` would be {}",
									ident.name,
									value.describe()
								),
							)
							.with_help(format!("bind a tensor with `{} = ...`", ident.name)),
						);
						Value::Unknown
					}
					Value::Multi { .. } => {
						self.multi_value(&value, ident.span);
						Value::Unknown
					}
				};
				self.bind_static(ident, Class::Let, value);
			}
			Pattern::Tuple(items, span) => {
				let parts = self.destructure(value, items.len(), *span);
				for (item, part) in items.iter().zip(parts) {
					self.bind_let(item, part);
				}
			}
		}
	}

	/// Binds an immutable name; reports names that are bound already (spec §6.1).
	fn bind_static(&mut self, ident: &Ident, class: Class, value: Value) {
		if ident.name == "_" {
			return;
		}
		if let Some(binding) = self.lookup(&ident.name).cloned() {
			let (code, message) = if binding.class.is_tensor() {
				(
					Code::KindClash,
					format!(
						"`{}` is {} and cannot be bound to a static value",
						ident.name,
						binding.class.describe()
					),
				)
			} else {
				(
					Code::ImmutableRebinding,
					format!(
						"`{}` is {} and cannot be rebound",
						ident.name,
						binding.class.describe()
					),
				)
			};
			self.push(
				Diagnostic::new(code, ident.span, message).with_label(binding.span, "bound here"),
			);
			return;
		}
		if class == Class::Let {
			self.anywhere.insert(ident.name.clone(), value.clone());
		}
		self.insert(&ident.name, Binding { class, value, span: ident.span });
	}

	/// Splits `value` into `count` parts for a destructuring pattern or targets.
	fn destructure(&mut self, value: Value, count: usize, span: Span) -> Vec<Value> {
		let unknown = vec![Value::Unknown; count];
		let mismatch = |found: usize| {
			Diagnostic::new(
				Code::DestructuringMismatch,
				span,
				format!("cannot destructure {found} values into {count} names"),
			)
		};
		match value {
			Value::Static(Ty::Tuple(items)) => {
				if items.len() == count {
					items.into_iter().map(Value::Static).collect()
				} else {
					self.push(mismatch(items.len()));
					unknown
				}
			}
			Value::Multi { items, names, origin } => {
				if items.len() == count {
					items
				} else {
					let mut diagnostic = mismatch(items.len());
					if let Some(origin) = origin {
						diagnostic = diagnostic.with_note(format!(
							"the outputs of `{origin}` are {}",
							quoted_list(names.iter().map(String::as_str))
						));
					}
					self.push(diagnostic);
					unknown
				}
			}
			Value::Zipped(items) => {
				if items.len() == count {
					items
				} else {
					self.push(mismatch(items.len()));
					unknown
				}
			}
			Value::Static(Ty::List(item)) => vec![Value::Static(*item); count],
			Value::Static(Ty::Unknown) | Value::Unknown => unknown,
			Value::TensorTuple => vec![Value::Tensor; count],
			Value::LayerTuple(layer) => vec![Value::Layer(layer); count],
			other => {
				self.error(
					Code::DestructuringMismatch,
					span,
					format!("{} cannot be destructured", other.describe()),
				);
				unknown
			}
		}
	}

	/// Reports a multi-result value where one value is needed (spec §9.1).
	pub fn multi_value(&mut self, value: &Value, span: Span) {
		let Value::Multi { items, names, origin } = value else { return };
		let diagnostic = match origin {
			Some(origin) => {
				let first = names.first().map_or("y", String::as_str);
				Diagnostic::new(
					Code::MultiOutputValue,
					span,
					format!("`{origin}` has {} outputs and gives no single value", items.len()),
				)
				.with_note(format!(
					"its outputs are {}",
					quoted_list(names.iter().map(String::as_str))
				))
				.with_help(format!(
					"destructure with `({}) = ...`, discard outputs with `_`, or select one with `.{first}`",
					names.join(", ")
				))
			}
			None => Diagnostic::new(
				Code::MultiOutputValue,
				span,
				format!("the loop has {} results and gives no single value", items.len()),
			)
			.with_help("destructure the results, e.g. `(a, b) = ...`"),
		};
		self.push(diagnostic);
	}

	fn param(&mut self, kind: ParamKind, name: &Ident, shape: Option<&Shape>, span: Span) {
		// spec §10: in the body, optionally inside static `if` blocks (and groups)
		let place = if self.loop_depth > 0 {
			Some("a loop")
		} else if self.cond_depth > 0 {
			Some("a `cond` branch")
		} else {
			None
		};
		if let Some(place) = place {
			self.push(
				Diagnostic::new(
					Code::MisplacedParam,
					span,
					format!("`{}` cannot be declared inside {place}", kind.as_str()),
				)
				.with_help(
					"declare it in the body or a static `if` and use it in the loop or branch",
				),
			);
		}
		if let Some(shape) = shape {
			self.shape_value(shape);
		}
		if let Some(binding) = self.lookup(&name.name).cloned() {
			self.push(
				Diagnostic::new(
					Code::DuplicateMember,
					name.span,
					format!("`{}` is already bound as {}", name.name, binding.class.describe()),
				)
				.with_label(binding.span, "bound here"),
			);
			return;
		}
		self.record_tensor_binding(name);
		self.anywhere.insert(name.name.clone(), Value::Tensor);
		self.insert(
			&name.name,
			Binding { class: Class::Param(kind), value: Value::Tensor, span: name.span },
		);
	}

	fn record_tensor_binding(&mut self, name: &Ident) {
		let version = self.versions.entry(name.name.clone()).or_insert(0);
		*version = version.saturating_add(1);
		// spec §6.2: rebound values get the ids `x`, `x#2`, `x#3`
		let id = if *version == 1 { name.name.clone() } else { format!("{}#{version}", name.name) };
		self.bindings.push(TensorBinding { span: name.span, id });
	}

	fn assign(&mut self, targets: &Targets, shape: Option<&Shape>, value: &AstValue, span: Span) {
		let value = match value {
			AstValue::Expr(expr) => self.expr(expr),
			AstValue::Loop(lp) => self.loop_value(lp),
		};
		if let Some(shape) = shape {
			self.shape_value(shape);
		}
		match targets.names.as_slice() {
			[target] if !targets.parenthesized => {
				if target.name == "_" {
					return;
				}
				if let Value::Multi { .. } = value {
					self.multi_value(&value, span);
					self.bind_tensor(target, Value::Tensor);
					return;
				}
				let value = self.tensor_value(value, target);
				self.bind_tensor(target, value);
			}
			names => {
				let parts = match value {
					Value::Tensor => {
						self.error(
							Code::DestructuringMismatch,
							span,
							"a single tensor cannot be destructured",
						);
						vec![Value::Unknown; names.len()]
					}
					other => self.destructure(other, names.len(), span),
				};
				for (target, part) in names.iter().zip(parts) {
					if target.name != "_" {
						let part = self.tensor_value(part, target);
						self.bind_tensor(target, part);
					}
				}
			}
		}
	}

	/// Returns the value a tensor binding of `target` gets; reports static and layer values
	/// (spec §6.1).
	fn tensor_value(&mut self, value: Value, target: &Ident) -> Value {
		match value {
			Value::Tensor | Value::Unknown => Value::Tensor,
			Value::TensorTuple => Value::TensorTuple,
			other => {
				let help = match other {
					Value::Layer(_) | Value::LayerTuple(_) => {
						format!("bind a layer instance with `let {} = ...`", target.name)
					}
					_ => format!(
						"bind a static value with `let {} = ...`, or make a constant tensor with \
						 `const(...)`",
						target.name
					),
				};
				self.push(
					Diagnostic::new(
						Code::ExpectedTensor,
						target.span,
						format!(
							"`=` binds tensors; `{}` would be {}",
							target.name,
							other.describe()
						),
					)
					.with_help(help),
				);
				Value::Tensor
			}
		}
	}

	/// Binds or rebinds a tensor name (spec §6.2).
	fn bind_tensor(&mut self, target: &Ident, value: Value) {
		if let Some(binding) = self.lookup(&target.name).cloned() {
			let problem = match binding.class {
				Class::ForVar => Some((
					Code::ImmutableRebinding,
					format!("`{}` is a `for` loop variable and cannot be rebound", target.name),
				)),
				class if !class.is_tensor() => Some((
					Code::KindClash,
					format!(
						"`{}` is {} and cannot be bound to a tensor",
						target.name,
						class.describe()
					),
				)),
				_ => None,
			};
			if let Some((code, message)) = problem {
				self.push(
					Diagnostic::new(code, target.span, message)
						.with_label(binding.span, "bound here"),
				);
				return;
			}
		}
		self.record_tensor_binding(target);
		self.insert(&target.name, Binding { class: Class::Tensor, value, span: target.span });
	}

	fn shape_decl(&mut self, name: &Ident, shape: &Shape) {
		if self.is_op() {
			let output =
				self.own_signature().and_then(|s| s.outputs.iter().find(|o| o.name == name.name));
			match output {
				Some(output) if output.variadic => self.push(
					Diagnostic::new(
						Code::InvalidShapeDeclaration,
						name.span,
						format!(
							"`{}` is a variadic output; declare its shapes as a tuple",
							name.name
						),
					)
					.with_help(format!("write `{}: shapes` with a tuple of shapes", name.name)),
				),
				Some(_) => {}
				None => {
					let outputs =
						self.own_signature().map(SignatureInfo::output_list).unwrap_or_default();
					self.push(
						Diagnostic::new(
							Code::InvalidShapeDeclaration,
							name.span,
							format!(
								"`{}` is not an output of `{}`",
								name.name, self.definition.name.name
							),
						)
						.with_note(format!(
							"an `op` body declares the shapes of its outputs: {outputs}"
						)),
					);
				}
			}
		} else {
			match self.lookup(&name.name).cloned() {
				Some(binding) if binding.class.is_tensor() || binding.value.is_tensor() => {}
				Some(binding) => self.push(
					Diagnostic::new(
						Code::InvalidShapeDeclaration,
						name.span,
						format!("`{}` is {}, not a tensor", name.name, binding.class.describe()),
					)
					.with_label(binding.span, "bound here"),
				),
				None => self.push(
					Diagnostic::new(
						Code::InvalidShapeDeclaration,
						name.span,
						format!("`{}` is not bound", name.name),
					)
					.with_note("`name: shape` asserts the shape of a tensor bound before"),
				),
			}
		}
		self.shape_value(shape);
	}

	fn output_shapes(&mut self, name: &Ident, shapes: &Expr) {
		let value = self.operand(shapes);
		let output =
			self.own_signature().and_then(|s| s.outputs.iter().find(|o| o.name == name.name));
		if !self.is_op() || !output.is_some_and(|output| output.variadic) {
			let message = if self.is_op() {
				format!(
					"`{}` is not a variadic output of `{}`",
					name.name, self.definition.name.name
				)
			} else {
				format!("`{}: ...` with a tuple of shapes is only allowed in an `op`", name.name)
			};
			self.push(
				Diagnostic::new(Code::VariadicOutputShapes, name.span, message)
					.with_note("only the variadic output of an `op` takes a tuple of shapes"),
			);
			return;
		}
		self.output_shapes_declared = true;
		let valid = match &value {
			Value::Unknown | Value::Static(Ty::Unknown) => true,
			Value::Static(Ty::List(item)) => matches!(**item, Ty::Shape | Ty::Unknown),
			Value::Static(Ty::Tuple(items)) => {
				items.iter().all(|item| matches!(item, Ty::Shape | Ty::Unknown))
			}
			_ => false,
		};
		if !valid {
			self.error(
				Code::TypeMismatch,
				shapes.span,
				format!(
					"the shapes of `{}` must be a tuple of shapes, found {}",
					name.name,
					value.describe()
				),
			);
		}
	}

	/// Checks a static condition (spec §12.2, §12.9).
	fn static_condition(&mut self, condition: &Expr, keyword: &str) {
		let value = self.operand(condition);
		match value {
			Value::Static(Ty::Bool | Ty::Unknown) | Value::Unknown => {}
			Value::Static(ty) => self.error(
				Code::TypeMismatch,
				condition.span,
				format!("the condition of `{keyword}` must be `bool`, found `{ty}`"),
			),
			other => {
				let mut diagnostic = Diagnostic::new(
					Code::ExpectedStatic,
					condition.span,
					format!(
						"the condition of `{keyword}` must be static, found {}",
						other.describe()
					),
				);
				if keyword == "if" && other.is_tensor() {
					diagnostic = diagnostic.with_help("use `cond` for a condition on a tensor");
				}
				self.push(diagnostic);
			}
		}
	}

	/// Checks a tensor condition (spec §12.3, §12.7).
	fn tensor_condition(&mut self, condition: &Expr, keyword: &str) {
		let value = self.operand(condition);
		if matches!(value, Value::Tensor | Value::Unknown) {
			return;
		}
		let mut diagnostic = Diagnostic::new(
			Code::ExpectedTensor,
			condition.span,
			format!("the condition of `{keyword}` must be a tensor, found {}", value.describe()),
		);
		if keyword == "cond" && matches!(value, Value::Static(_)) {
			diagnostic = diagnostic.with_help("use `if` for a static condition");
		}
		self.push(diagnostic);
	}

	/// `if` and `cond` with their scoping (spec §12.3).
	fn conditional(&mut self, conditional: &Conditional, is_static: bool) {
		let keyword = if is_static { "if" } else { "cond" };
		let saved_yield = std::mem::replace(&mut self.yield_allowed, false);
		let mut branches = Vec::new();
		let mut has_else = false;
		let mut current = conditional;
		loop {
			if is_static {
				self.static_condition(&current.condition, keyword);
			} else {
				self.tensor_condition(&current.condition, keyword);
			}
			branches.push(self.branch(&current.then_body, is_static));
			match &current.else_branch {
				None => break,
				Some(Else::Block(block)) => {
					branches.push(self.branch(block, is_static));
					has_else = true;
					break;
				}
				Some(Else::Chain(next)) => current = next,
			}
		}
		self.yield_allowed = saved_yield;
		self.merge(branches, has_else);
	}

	fn branch(&mut self, block: &Block, is_static: bool) -> Frame {
		self.frames.push(Frame::default());
		if !is_static {
			self.cond_depth += 1;
		}
		self.block(&block.stmts, BlockKind::Nested);
		if !is_static {
			self.cond_depth -= 1;
		}
		self.frames.pop().unwrap_or_default()
	}

	/// Makes the names of the branches visible that are bound in every branch or before
	/// (spec §12.3).
	fn merge(&mut self, branches: Vec<Frame>, has_else: bool) {
		let names: BTreeSet<&String> =
			branches.iter().flat_map(|frame| frame.names.keys()).collect();
		for name in names {
			let bound: Vec<&Binding> =
				branches.iter().filter_map(|frame| frame.names.get(name)).collect();
			let Some(first) = bound.first() else { continue };
			let mut value = first.value.clone();
			for binding in &bound[1..] {
				value = join_values(&value, &binding.value);
			}
			if let Some(outer) = self.lookup(name).cloned() {
				if !has_else || bound.len() < branches.len() {
					// a branch that does not rebind the name passes the old value through
					value = join_values(&value, &outer.value);
				}
				self.insert(name, Binding { class: first.class, value, span: first.span });
			} else if has_else && bound.len() == branches.len() {
				if let Some(other) = bound.iter().find(|b| b.is_static() != first.is_static()) {
					self.push(
						Diagnostic::new(
							Code::BranchKindMismatch,
							other.span,
							format!("`{name}` is static in one branch and a tensor in another"),
						)
						.with_label(first.span, "bound here"),
					);
					self.dropped.insert(name.clone(), (first.span, DropReason::SomeBranches));
					continue;
				}
				self.insert(name, Binding { class: first.class, value, span: first.span });
			} else {
				self.dropped.insert(name.clone(), (first.span, DropReason::SomeBranches));
			}
		}
	}

	// --- loops (spec §12.4) ---

	/// Checks a loop whose result is bound and returns its result.
	fn loop_value(&mut self, lp: &Loop) -> Value {
		let Some(values) = self.run_loop(lp) else {
			self.push(
				Diagnostic::new(
					Code::LoopResult,
					lp.span,
					"the loop has no `yield`, so it gives no result",
				)
				.with_help("add `yield <value>` to collect one value per iteration"),
			);
			return Value::Unknown;
		};
		let is_for = matches!(lp.kind, LoopKind::For { .. });
		let keyword = match lp.kind {
			LoopKind::For { .. } => "for",
			LoopKind::Scan { .. } => "scan",
			LoopKind::While { .. } => "while",
		};
		let mut results = Vec::with_capacity(values.len());
		for value in values {
			let result = match value {
				// spec §12.4: `for` collects into a static tuple, `scan`/`while` stack tensors
				Value::Tensor | Value::Unknown if is_for => Value::TensorTuple,
				Value::Static(ty) if is_for => Value::Static(Ty::List(Box::new(ty))),
				Value::Layer(layer) if is_for => Value::LayerTuple(layer),
				Value::Tensor | Value::Unknown => Value::Tensor,
				_ if is_for => Value::Unknown,
				other => {
					self.error(
						Code::ExpectedTensor,
						lp.span,
						format!(
							"`{keyword}` stacks tensors, but the loop yields {}",
							other.describe()
						),
					);
					Value::Unknown
				}
			};
			results.push(result);
		}
		match <[Value; 1]>::try_from(results) {
			Ok([single]) => single,
			Err(items) => {
				let names = Vec::new();
				Value::Multi { items, names, origin: None }
			}
		}
	}

	/// Checks a loop and returns the values of its `yield`, if it has one.
	fn run_loop(&mut self, lp: &Loop) -> Option<Vec<Value>> {
		match &lp.kind {
			LoopKind::For { pattern, iterable } => {
				let iterable_value = self.operand(iterable);
				let element = self.element_of(iterable_value, iterable.span, "for");
				self.enter_loop();
				self.bind_pattern(pattern, element, Class::ForVar);
				self.block(&lp.body.stmts, BlockKind::Nested);
				self.leave_loop()
			}
			LoopKind::Scan { pattern, sequence, options } => {
				self.loop_options(options, "scan", &[("axis", Ty::Int), ("reverse", Ty::Bool)]);
				let value = self.operand(sequence);
				let element = match (&value, &sequence.kind) {
					(Value::TensorTuple, ExprKind::Tuple(items)) => Value::Multi {
						items: vec![Value::Tensor; items.len()],
						names: Vec::new(),
						origin: None,
					},
					(Value::Tensor | Value::TensorTuple | Value::Unknown, _) => value,
					(other, _) => {
						self.push(
							Diagnostic::new(
								Code::ExpectedTensor,
								sequence.span,
								format!("`scan` iterates over tensors, found {}", other.describe()),
							)
							.with_help("use `for` to iterate over static values"),
						);
						Value::Unknown
					}
				};
				self.enter_loop();
				self.bind_pattern(pattern, element, Class::Tensor);
				self.block(&lp.body.stmts, BlockKind::Nested);
				self.leave_loop()
			}
			LoopKind::While { condition, options } => {
				self.loop_options(options, "while", &[("max", Ty::Int), ("axis", Ty::Int)]);
				self.tensor_condition(condition, "while");
				let mut names = Vec::new();
				crate::ast::collect_names(condition, &mut names);
				names.retain(|name| self.lookup(name).is_some_and(|b| b.class.is_tensor()));
				self.enter_loop();
				self.block(&lp.body.stmts, BlockKind::Nested);
				// spec §12.7: the condition must depend on a carried value
				let carried = self
					.frames
					.last()
					.is_some_and(|frame| names.iter().any(|name| frame.names.contains_key(name)));
				if !carried {
					self.push(
						Diagnostic::new(
							Code::WhileNotCarried,
							condition.span,
							"the `while` condition does not depend on a value the body rebinds",
						)
						.with_note("the condition is evaluated before each iteration")
						.with_help("rebind a tensor of the condition in the body"),
					);
				}
				self.leave_loop()
			}
		}
	}

	fn enter_loop(&mut self) {
		self.frames.push(Frame::default());
		self.loop_depth += 1;
		let outer_allowed = std::mem::replace(&mut self.yield_allowed, true);
		self.yields.push(YieldSlot { outer_allowed, ..YieldSlot::default() });
	}

	/// Leaves a loop body: rebound names are carried (spec §12.4), the others are local.
	fn leave_loop(&mut self) -> Option<Vec<Value>> {
		let slot = self.yields.pop().unwrap_or_default();
		self.yield_allowed = slot.outer_allowed;
		self.loop_depth = self.loop_depth.saturating_sub(1);
		let frame = self.frames.pop().unwrap_or_default();
		for (name, binding) in frame.names {
			if let Some(outer) = self.lookup(&name).cloned() {
				let value = join_values(&outer.value, &binding.value);
				self.insert(&name, Binding { class: outer.class, value, span: binding.span });
			} else {
				self.dropped.insert(name, (binding.span, DropReason::LoopBody));
			}
		}
		slot.values
	}

	fn bind_pattern(&mut self, pattern: &Pattern, value: Value, class: Class) {
		match pattern {
			Pattern::Name(ident) => {
				if ident.name == "_" {
					return;
				}
				if let Some(binding) = self.lookup(&ident.name).cloned() {
					self.push(
						Diagnostic::new(
							Code::ImmutableRebinding,
							ident.span,
							format!(
								"`{}` is {} already; a loop variable needs a new name",
								ident.name,
								binding.class.describe()
							),
						)
						.with_label(binding.span, "bound here"),
					);
					return;
				}
				if class == Class::Tensor {
					self.record_tensor_binding(ident);
				}
				self.insert(&ident.name, Binding { class, value, span: ident.span });
			}
			Pattern::Tuple(items, span) => {
				let parts = self.destructure(value, items.len(), *span);
				for (item, part) in items.iter().zip(parts) {
					self.bind_pattern(item, part, class);
				}
			}
		}
	}

	fn loop_options(&mut self, options: &[LoopOption], keyword: &str, allowed: &[(&str, Ty)]) {
		let mut seen: BTreeMap<&str, Span> = BTreeMap::new();
		for option in options {
			let name = option.name.name.as_str();
			let value = self.operand(&option.value);
			let Some((_, expected)) = allowed.iter().find(|(allowed, _)| *allowed == name) else {
				let names = quoted_list(allowed.iter().map(|(name, _)| *name));
				self.push(
					Diagnostic::new(
						Code::InvalidLoopOption,
						option.name.span,
						format!("`{keyword}` has no option `{name}`"),
					)
					.with_note(format!("its options are {names}")),
				);
				continue;
			};
			if let Some(&first) = seen.get(name) {
				self.push(
					Diagnostic::new(
						Code::InvalidLoopOption,
						option.name.span,
						format!("option `{name}` is given twice"),
					)
					.with_label(first, "first given here"),
				);
				continue;
			}
			seen.insert(name, option.name.span);
			match value {
				Value::Unknown | Value::Static(Ty::Unknown) => {}
				Value::Static(ty) if ty == *expected => {}
				Value::Static(ty) => self.error(
					Code::TypeMismatch,
					option.value.span,
					format!("option `{name}` of `{keyword}` must be `{expected}`, found `{ty}`"),
				),
				other => self.error(
					Code::ExpectedStatic,
					option.value.span,
					format!(
						"option `{name}` of `{keyword}` must be static, found {}",
						other.describe()
					),
				),
			}
		}
	}

	fn yield_stmt(&mut self, expr: &Expr, span: Span) {
		// spec §12.4: `yield (a, b)` gives two results
		let values: Vec<Value> = match &expr.kind {
			ExprKind::Tuple(items) => items.iter().map(|item| self.operand(item)).collect(),
			_ => vec![self.operand(expr)],
		};
		let problem = if self.yields.is_empty() {
			Some(("`yield` outside a loop", None))
		} else if !self.yield_allowed {
			Some(("`yield` must stand at the top level of the loop body", None))
		} else {
			self.yields
				.last()
				.and_then(|slot| slot.span)
				.map(|first| ("a loop has at most one `yield`", Some(first)))
		};
		if let Some((message, first)) = problem {
			let mut diagnostic = Diagnostic::new(Code::MisplacedYield, span, message);
			if let Some(first) = first {
				diagnostic = diagnostic.with_label(first, "first `yield`");
			}
			self.push(diagnostic);
			// the loop has a `yield` anyway, so its result is not reported as missing
			if let Some(slot) = self.yields.last_mut()
				&& slot.values.is_none()
			{
				slot.values = Some(vec![Value::Unknown; values.len()]);
			}
			return;
		}
		if let Some(slot) = self.yields.last_mut() {
			slot.span = Some(span);
			slot.values = Some(values);
		}
	}

	/// Returns the value of one element of a `for` iterable (spec §12.5) or of a `zip` argument.
	pub fn element_of(&mut self, value: Value, span: Span, context: &str) -> Value {
		match value {
			Value::Static(Ty::Range | Ty::Shape) => Value::Static(Ty::Int),
			Value::Static(Ty::Tuple(items)) => {
				let mut element = items.first().cloned().unwrap_or(Ty::Unknown);
				for item in &items {
					element = join_types(&element, item);
				}
				Value::Static(element)
			}
			Value::Static(Ty::List(item)) => Value::Static(*item),
			Value::Static(Ty::Unknown) | Value::Unknown => Value::Unknown,
			Value::TensorTuple => Value::Tensor,
			Value::LayerTuple(layer) => Value::Layer(layer),
			Value::Zipped(items) => Value::Multi { items, names: Vec::new(), origin: None },
			other => {
				let mut diagnostic = Diagnostic::new(
					Code::TypeMismatch,
					span,
					format!(
						"`{context}` iterates over a range or a tuple, found {}",
						other.describe()
					),
				);
				diagnostic = match other {
					Value::Tensor => {
						diagnostic.with_help("use `scan` to iterate over an axis of a tensor")
					}
					Value::Static(Ty::Int) => diagnostic.with_help("write a range such as `0:n`"),
					_ => diagnostic,
				};
				self.push(diagnostic);
				Value::Unknown
			}
		}
	}

	// --- shapes ---

	/// Checks the dims of a shape outside a signature input (spec §7.1).
	pub fn shape_value(&mut self, shape: &Shape) {
		for dim in &shape.dims {
			match dim {
				Dim::Expr(expr) => {
					let value = self.operand(expr);
					self.expect_dim(&value, expr.span);
				}
				Dim::Variadic(ident) => {
					let value = self.name_value(&ident.name, ident.span);
					match value {
						Value::Unknown => {}
						Value::Static(ty) if ty.is_dims() => {}
						other => self.error(
							Code::TypeMismatch,
							ident.span,
							format!(
								"`{}...` needs a shape or a tuple of ints, found {}",
								ident.name,
								other.describe()
							),
						),
					}
				}
				Dim::Unknown(_) | Dim::Any(_) => {}
			}
		}
	}

	pub fn expect_dim(&mut self, value: &Value, span: Span) {
		match value {
			Value::Static(Ty::Int | Ty::Unknown) | Value::Unknown => {}
			Value::Static(Ty::Shape) => self.push(
				Diagnostic::new(Code::TypeMismatch, span, "a dim must be `int`, found `shape`")
					.with_help("splat a shape into a shape with `S...`"),
			),
			Value::Static(ty) => {
				self.error(Code::TypeMismatch, span, format!("a dim must be `int`, found `{ty}`"))
			}
			other => {
				let mut diagnostic = Diagnostic::new(
					Code::ExpectedStatic,
					span,
					format!("a dim must be static, found {}", other.describe()),
				);
				if other.is_tensor() {
					diagnostic = diagnostic.with_help("use `size(x, axis)` for a dim of a tensor");
				}
				self.push(diagnostic);
			}
		}
	}
}

/// Returns the value of a hyper-parameter of the declared type inside the body.
fn hparam_value(spec: &TypeSpec) -> Value {
	if spec.is_layer() {
		Value::Layer(LayerValue { definition: None, shared: false })
	} else if spec.accepts_layer() {
		Value::Unknown
	} else {
		Value::Static(spec.value_type())
	}
}
