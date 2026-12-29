//! Abstract syntax tree: a `.sinnd` file as written (spec App. A). Every node carries the [`Span`]
//! of its source text; nodes built by tools (e.g. the ONNX importer) use any span, the formatter
//! only needs spans to keep comments and line breaks of parsed files. Redundant parentheses and
//! the spelling of operators with a Unicode and an ASCII form (spec §8.4) are kept, so the
//! formatter can print the file back as written.

pub mod dump;

use crate::source::Span;
use crate::token::Spelling;

/// An identifier with its span; also used for symbol names (without the `:`).
#[derive(Debug, Clone, PartialEq)]
pub struct Ident {
	pub name: String,
	pub span: Span,
}

/// A string literal with escapes decoded.
#[derive(Debug, Clone, PartialEq)]
pub struct StrLit {
	pub value: String,
	/// `true` for `"""..."""`.
	pub triple: bool,
	pub span: Span,
}

/// A whole file: imports first, then definitions (spec §4).
#[derive(Debug, Clone, PartialEq)]
pub struct File {
	pub imports: Vec<Import>,
	pub definitions: Vec<Definition>,
}

/// `import <module> [as <alias> | : <names>]` (spec §4).
#[derive(Debug, Clone, PartialEq)]
pub struct Import {
	pub module: Module,
	pub items: ImportItems,
	pub span: Span,
}

/// What an import makes visible (spec §4).
#[derive(Debug, Clone, PartialEq)]
pub enum ImportItems {
	/// All public names, unqualified.
	All,
	/// All public names, only qualified: `alias.Name`.
	Alias(Ident),
	/// The selected names after `:` (at least one), unqualified.
	Names(Vec<Ident>),
}

/// The imported module.
#[derive(Debug, Clone, PartialEq)]
pub enum Module {
	/// Dotted module path such as `std.nn`.
	Path(Vec<Ident>),
	/// File path relative to the importing file.
	File(StrLit),
}

/// Kind of a definition (spec §5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DefinitionKind {
	Model,
	Layer,
	Op,
}

impl DefinitionKind {
	/// Returns the keyword of the kind.
	pub fn as_str(self) -> &'static str {
		match self {
			DefinitionKind::Model => "model",
			DefinitionKind::Layer => "layer",
			DefinitionKind::Op => "op",
		}
	}
}

/// An `op`, `layer` or `model` definition.
#[derive(Debug, Clone, PartialEq)]
pub struct Definition {
	pub annotations: Vec<Annotation>,
	pub kind: DefinitionKind,
	pub name: Ident,
	pub signature: Signature,
	/// `None` only for an `op` without braces (spec §5.3).
	pub body: Option<Block>,
	pub span: Span,
}

/// `(<inputs> ; <hparams>) -> <outputs>` (spec §5.1).
#[derive(Debug, Clone, PartialEq)]
pub struct Signature {
	pub inputs: Vec<Input>,
	/// `true` if the `;` is written, also with an empty hyper-parameter list.
	pub semicolon: bool,
	pub hparams: Vec<HyperParam>,
	pub outputs: Vec<Output>,
	/// `true` for `-> (y)`, `false` for the bare `-> y`.
	pub outputs_parenthesized: bool,
}

/// A tensor input of a signature.
#[derive(Debug, Clone, PartialEq)]
pub struct Input {
	pub annotations: Vec<Annotation>,
	pub name: Ident,
	/// `name...`
	pub variadic: bool,
	pub shape: Option<Shape>,
	/// `name = nothing`
	pub optional: bool,
	pub span: Span,
}

/// A hyper-parameter of a signature: `name: type`, `name: type = default` or `name = default`.
#[derive(Debug, Clone, PartialEq)]
pub struct HyperParam {
	pub name: Ident,
	pub ty: Option<Type>,
	pub default: Option<Expr>,
	pub span: Span,
}

/// An output of a signature.
#[derive(Debug, Clone, PartialEq)]
pub struct Output {
	pub name: Ident,
	/// `ys...`: any number of tensors; the op body declares their shapes (spec §5.1).
	pub variadic: bool,
	pub shape: Option<Shape>,
	pub span: Span,
}

/// A hyper-parameter type (spec §5.2).
#[derive(Debug, Clone, PartialEq)]
pub struct Type {
	pub kind: TypeKind,
	pub span: Span,
}

/// Kinds of hyper-parameter types.
#[derive(Debug, Clone, PartialEq)]
pub enum TypeKind {
	Int,
	Float,
	Bool,
	String,
	Shape,
	Layer,
	/// `array`: a scalar or a rectangular nested tuple of scalars (spec §5.2).
	Array,
	/// `enum(:a, :b)`: the symbol names without `:`.
	Enum(Vec<Ident>),
	/// `(T1, T2)`, or `(T,)` with one element.
	Tuple(Vec<Type>),
	/// `(T...)`
	Variadic(Box<Type>),
	/// `T1 | T2 | ...` with at least two members.
	Union(Vec<Type>),
	/// `(T)`: grouping.
	Paren(Box<Type>),
}

/// A shape literal `[...]` (spec §7.1).
#[derive(Debug, Clone, PartialEq)]
pub struct Shape {
	pub dims: Vec<Dim>,
	pub span: Span,
}

/// One dimension of a shape literal.
#[derive(Debug, Clone, PartialEq)]
pub enum Dim {
	/// A static expression: literal, symbol or computation.
	Expr(Expr),
	/// `_`
	Unknown(Span),
	/// `...`: any number of anonymous dims.
	Any(Span),
	/// `B...`: named variadic dims, or a splatted shape value.
	Variadic(Ident),
}

/// `@name` or `@name(args)` (spec §13).
#[derive(Debug, Clone, PartialEq)]
pub struct Annotation {
	pub name: Ident,
	pub args: Option<Args>,
	pub span: Span,
}

/// An argument list of a call or annotation (spec §9.1).
#[derive(Debug, Clone, PartialEq)]
pub struct Args {
	pub items: Vec<Arg>,
	/// Number of items before the `;`, if one is written. `Some(0)` is the leading `;` of a layer
	/// value (spec §9.2).
	pub semicolon: Option<usize>,
	pub span: Span,
}

/// One argument.
#[derive(Debug, Clone, PartialEq)]
pub enum Arg {
	/// A positional argument, possibly a splat `xs...`.
	Positional(Expr),
	/// `name=value`, or `name` after the `;`, short for `name=name` (spec §9.1).
	Named { name: Ident, value: Expr, punned: bool },
}

/// An expression.
#[derive(Debug, Clone, PartialEq)]
pub struct Expr {
	pub kind: ExprKind,
	pub span: Span,
}

/// Prefix operators (spec §8.3 level 4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
	/// `-`
	Neg,
	/// `+`
	Plus,
	/// `!`
	Not,
	/// `√`
	Sqrt,
}

impl UnaryOp {
	/// Returns the operator as written.
	pub fn as_str(self) -> &'static str {
		match self {
			UnaryOp::Neg => "-",
			UnaryOp::Plus => "+",
			UnaryOp::Not => "!",
			UnaryOp::Sqrt => "√",
		}
	}
}

/// Binary operators (spec §8). Operators with a Unicode form keep their spelling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
	Add,
	Sub,
	Mul,
	Div,
	/// `÷`
	FloorDiv,
	/// `%`
	Rem,
	/// `^`
	Pow,
	DotAdd,
	DotSub,
	/// `.*` or `⊙`
	DotMul(Spelling),
	DotDiv,
	DotPow,
	Eq,
	NotEq(Spelling),
	Less,
	LessEq(Spelling),
	Greater,
	GreaterEq(Spelling),
	DotEq,
	DotNotEq(Spelling),
	DotLess,
	DotLessEq(Spelling),
	DotGreater,
	DotGreaterEq(Spelling),
	/// `&&`
	And,
	/// `||`
	Or,
	/// `.&`
	DotAnd,
	/// `.|`
	DotOr,
}

/// Binding strength of binary operators (spec §8.3, higher binds tighter). Prefix operators,
/// juxtaposition, `^` and postfix operators bind tighter than all of these.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Precedence {
	Or,
	And,
	Comparison,
	Range,
	Additive,
	Multiplicative,
	Prefix,
	Juxtaposition,
	Power,
	Postfix,
}

impl BinaryOp {
	/// Returns the operator as written.
	pub fn as_str(self) -> &'static str {
		use Spelling::{Ascii, Unicode};
		match self {
			BinaryOp::Add => "+",
			BinaryOp::Sub => "-",
			BinaryOp::Mul => "*",
			BinaryOp::Div => "/",
			BinaryOp::FloorDiv => "÷",
			BinaryOp::Rem => "%",
			BinaryOp::Pow => "^",
			BinaryOp::DotAdd => ".+",
			BinaryOp::DotSub => ".-",
			BinaryOp::DotMul(Ascii) => ".*",
			BinaryOp::DotMul(Unicode) => "⊙",
			BinaryOp::DotDiv => "./",
			BinaryOp::DotPow => ".^",
			BinaryOp::Eq => "==",
			BinaryOp::NotEq(Ascii) => "!=",
			BinaryOp::NotEq(Unicode) => "≠",
			BinaryOp::Less => "<",
			BinaryOp::LessEq(Ascii) => "<=",
			BinaryOp::LessEq(Unicode) => "≤",
			BinaryOp::Greater => ">",
			BinaryOp::GreaterEq(Ascii) => ">=",
			BinaryOp::GreaterEq(Unicode) => "≥",
			BinaryOp::DotEq => ".==",
			BinaryOp::DotNotEq(Ascii) => ".!=",
			BinaryOp::DotNotEq(Unicode) => ".≠",
			BinaryOp::DotLess => ".<",
			BinaryOp::DotLessEq(Ascii) => ".<=",
			BinaryOp::DotLessEq(Unicode) => ".≤",
			BinaryOp::DotGreater => ".>",
			BinaryOp::DotGreaterEq(Ascii) => ".>=",
			BinaryOp::DotGreaterEq(Unicode) => ".≥",
			BinaryOp::And => "&&",
			BinaryOp::Or => "||",
			BinaryOp::DotAnd => ".&",
			BinaryOp::DotOr => ".|",
		}
	}

	/// Returns the precedence level of the operator (spec §8.3).
	pub fn precedence(self) -> Precedence {
		match self {
			BinaryOp::Pow | BinaryOp::DotPow => Precedence::Power,
			BinaryOp::Mul
			| BinaryOp::Div
			| BinaryOp::FloorDiv
			| BinaryOp::Rem
			| BinaryOp::DotMul(_)
			| BinaryOp::DotDiv => Precedence::Multiplicative,
			BinaryOp::Add | BinaryOp::Sub | BinaryOp::DotAdd | BinaryOp::DotSub => {
				Precedence::Additive
			}
			BinaryOp::Eq
			| BinaryOp::NotEq(_)
			| BinaryOp::Less
			| BinaryOp::LessEq(_)
			| BinaryOp::Greater
			| BinaryOp::GreaterEq(_)
			| BinaryOp::DotEq
			| BinaryOp::DotNotEq(_)
			| BinaryOp::DotLess
			| BinaryOp::DotLessEq(_)
			| BinaryOp::DotGreater
			| BinaryOp::DotGreaterEq(_) => Precedence::Comparison,
			BinaryOp::And | BinaryOp::DotAnd => Precedence::And,
			BinaryOp::Or | BinaryOp::DotOr => Precedence::Or,
		}
	}
}

/// Kinds of expressions.
#[derive(Debug, Clone, PartialEq)]
pub enum ExprKind {
	Int(i64),
	Float(f64),
	Str(StrLit),
	/// `:name`, without the `:`.
	Symbol(String),
	Bool(bool),
	Nothing,
	/// `end` inside an index (spec §11).
	End,
	/// An identifier, including `_`.
	Name(String),
	/// `(e)`
	Paren(Box<Expr>),
	/// `()`, `(a,)`, `(a, b, ...)`
	Tuple(Vec<Expr>),
	Shape(Shape),
	Unary {
		op: UnaryOp,
		operand: Box<Expr>,
	},
	Binary {
		op: BinaryOp,
		lhs: Box<Expr>,
		rhs: Box<Expr>,
	},
	/// Numeric juxtaposition `2C` (spec §3.5): the coefficient is a numeric literal.
	Juxtapose {
		coefficient: Box<Expr>,
		operand: Box<Expr>,
	},
	/// `start:stop` or `start:step:stop` (spec §11).
	Range {
		start: Box<Expr>,
		step: Option<Box<Expr>>,
		stop: Box<Expr>,
	},
	Call {
		callee: Box<Expr>,
		args: Args,
	},
	Index {
		base: Box<Expr>,
		indices: Vec<Index>,
	},
	/// `a.b`: member access, output selection or qualified name.
	Member {
		base: Box<Expr>,
		name: Ident,
	},
	/// `a'`
	Transpose(Box<Expr>),
	/// `xs...` in call arguments.
	Splat(Box<Expr>),
}

/// One index of `x[...]` (spec §11).
#[derive(Debug, Clone, PartialEq)]
pub enum Index {
	/// An index or a range.
	Expr(Expr),
	/// `:` alone: the whole axis.
	Full(Span),
	/// `...`: the remaining axes.
	Rest(Span),
}

/// A `{ ... }` block of statements.
#[derive(Debug, Clone, PartialEq)]
pub struct Block {
	pub stmts: Vec<Stmt>,
	/// From `{` to `}`.
	pub span: Span,
}

/// A statement with its annotations (spec §12.1).
#[derive(Debug, Clone, PartialEq)]
pub struct Stmt {
	pub annotations: Vec<Annotation>,
	pub kind: StmtKind,
	/// The statement without its annotations.
	pub span: Span,
}

/// `param` or `state` (spec §10).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamKind {
	Param,
	State,
}

impl ParamKind {
	/// Returns the keyword.
	pub fn as_str(self) -> &'static str {
		match self {
			ParamKind::Param => "param",
			ParamKind::State => "state",
		}
	}
}

/// Kinds of statements.
#[derive(Debug, Clone, PartialEq)]
pub enum StmtKind {
	/// A string literal in statement position (spec §14).
	Doc(StrLit),
	/// `let pattern = value`; the value is an expression or a `for` loop.
	Let {
		pattern: Pattern,
		value: Value,
	},
	Param {
		kind: ParamKind,
		name: Ident,
		shape: Option<Shape>,
	},
	/// `x = v`, `(a, b) = v` or `x: shape = v`.
	Assign {
		targets: Targets,
		shape: Option<Shape>,
		value: Value,
	},
	/// `name: shape`
	ShapeDecl {
		name: Ident,
		shape: Shape,
	},
	/// `ys: shapes`: the element shapes of a variadic output as a static tuple (spec §5.3).
	OutputShapes {
		name: Ident,
		shapes: Expr,
	},
	/// Static branch `if`.
	If(Conditional),
	/// Dynamic branch `cond`.
	Cond(Conditional),
	/// A loop in statement position.
	Loop(Loop),
	Yield(Expr),
	Group {
		title: StrLit,
		body: Block,
	},
	Assert {
		condition: Expr,
		message: Option<StrLit>,
	},
}

/// Right-hand side of `=` or `let`.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
	Expr(Expr),
	Loop(Loop),
}

/// Targets of an assignment: `x`, `_` or `(a, _, c)`.
#[derive(Debug, Clone, PartialEq)]
pub struct Targets {
	pub names: Vec<Ident>,
	pub parenthesized: bool,
}

/// Binding pattern of `let`, `for` and `scan`: a name or a nested tuple of names.
#[derive(Debug, Clone, PartialEq)]
pub enum Pattern {
	Name(Ident),
	Tuple(Vec<Pattern>, Span),
}

/// `if`/`cond` with its optional `else` (spec §12.2, §12.3).
#[derive(Debug, Clone, PartialEq)]
pub struct Conditional {
	pub condition: Expr,
	pub then_body: Block,
	pub else_branch: Option<Else>,
}

/// The `else` part of a conditional.
#[derive(Debug, Clone, PartialEq)]
pub enum Else {
	Block(Block),
	/// `else if ...` / `else cond ...`: the keyword is the one of the enclosing statement.
	Chain(Box<Conditional>),
}

/// A `for`, `scan` or `while` loop (spec §12.4).
#[derive(Debug, Clone, PartialEq)]
pub struct Loop {
	pub kind: LoopKind,
	pub body: Block,
	pub span: Span,
}

/// Kinds of loops.
#[derive(Debug, Clone, PartialEq)]
pub enum LoopKind {
	For { pattern: Pattern, iterable: Expr },
	Scan { pattern: Pattern, sequence: Expr, options: Vec<LoopOption> },
	While { condition: Expr, options: Vec<LoopOption> },
}

/// `name=value` option of `scan` and `while`.
#[derive(Debug, Clone, PartialEq)]
pub struct LoopOption {
	pub name: Ident,
	pub value: Expr,
}

impl Pattern {
	/// Returns the span of the pattern.
	pub fn span(&self) -> Span {
		match self {
			Pattern::Name(ident) => ident.span,
			Pattern::Tuple(_, span) => *span,
		}
	}
}

impl Dim {
	/// Returns the span of the dimension.
	pub fn span(&self) -> Span {
		match self {
			Dim::Expr(expr) => expr.span,
			Dim::Unknown(span) | Dim::Any(span) => *span,
			Dim::Variadic(ident) => ident.span,
		}
	}
}

impl Index {
	/// Returns the span of the index.
	pub fn span(&self) -> Span {
		match self {
			Index::Expr(expr) => expr.span,
			Index::Full(span) | Index::Rest(span) => *span,
		}
	}
}

impl Arg {
	/// Returns the span of the argument.
	pub fn span(&self) -> Span {
		match self {
			Arg::Positional(expr) => expr.span,
			Arg::Named { name, value, .. } => name.span.to(value.span),
		}
	}
}

impl Expr {
	/// Returns the precedence level of the expression as an operand (spec §8.3).
	pub fn precedence(&self) -> Precedence {
		match &self.kind {
			ExprKind::Binary { op, .. } => op.precedence(),
			ExprKind::Unary { .. } => Precedence::Prefix,
			ExprKind::Juxtapose { .. } => Precedence::Juxtaposition,
			ExprKind::Range { .. } => Precedence::Range,
			_ => Precedence::Postfix,
		}
	}
}

impl Definition {
	/// Returns the docstring of the definition: a string literal as the first statement of the
	/// body (spec §14).
	pub fn docstring(&self) -> Option<&StrLit> {
		match &self.body.as_ref()?.stmts.first()?.kind {
			StmtKind::Doc(doc) => Some(doc),
			_ => None,
		}
	}
}

/// Calls `f` for an expression and all its subexpressions, outer ones first.
pub fn for_each_expr(expr: &Expr, f: &mut impl FnMut(&Expr)) {
	f(expr);
	let mut visit = |inner: &Expr| for_each_expr(inner, f);
	match &expr.kind {
		ExprKind::Paren(inner) | ExprKind::Transpose(inner) | ExprKind::Splat(inner) => {
			visit(inner)
		}
		ExprKind::Unary { operand, .. } => visit(operand),
		ExprKind::Binary { lhs, rhs, .. } => {
			visit(lhs);
			visit(rhs);
		}
		ExprKind::Juxtapose { coefficient, operand } => {
			visit(coefficient);
			visit(operand);
		}
		ExprKind::Range { start, step, stop } => {
			visit(start);
			if let Some(step) = step {
				visit(step);
			}
			visit(stop);
		}
		ExprKind::Tuple(items) => items.iter().for_each(visit),
		ExprKind::Call { callee, args } => {
			visit(callee);
			for arg in &args.items {
				match arg {
					Arg::Positional(expr) => visit(expr),
					Arg::Named { value, .. } => visit(value),
				}
			}
		}
		ExprKind::Index { base, indices } => {
			visit(base);
			for index in indices {
				if let Index::Expr(expr) = index {
					visit(expr);
				}
			}
		}
		ExprKind::Member { base, .. } => visit(base),
		ExprKind::Shape(shape) => {
			for dim in &shape.dims {
				if let Dim::Expr(expr) = dim {
					visit(expr);
				}
			}
		}
		ExprKind::Name(_)
		| ExprKind::Int(_)
		| ExprKind::Float(_)
		| ExprKind::Str(_)
		| ExprKind::Symbol(_)
		| ExprKind::Bool(_)
		| ExprKind::Nothing
		| ExprKind::End => {}
	}
}

/// Collects the names an expression uses.
pub fn collect_names(expr: &Expr, names: &mut Vec<String>) {
	collect_names_of(expr, names, false);
}

/// Like [`collect_names`], but leaves out a name used only for its length, as in `len(S)`: the
/// value then depends on the rank of `S`, not on its dims.
pub fn collect_value_names(expr: &Expr, names: &mut Vec<String>) {
	collect_names_of(expr, names, true);
}

fn collect_names_of(expr: &Expr, names: &mut Vec<String>, skip_lengths: bool) {
	if skip_lengths
		&& let ExprKind::Call { callee, args } = &expr.kind
		&& matches!(&callee.kind, ExprKind::Name(name) if name == "len")
		&& let [Arg::Positional(argument)] = args.items.as_slice()
		&& matches!(argument.kind, ExprKind::Name(_))
	{
		return;
	}
	let mut visit = |expr: &Expr| collect_names_of(expr, names, skip_lengths);
	match &expr.kind {
		ExprKind::Name(name) => names.push(name.clone()),
		ExprKind::Paren(inner) | ExprKind::Transpose(inner) | ExprKind::Splat(inner) => {
			visit(inner)
		}
		ExprKind::Unary { operand, .. } => visit(operand),
		ExprKind::Binary { lhs, rhs, .. } => {
			visit(lhs);
			visit(rhs);
		}
		ExprKind::Juxtapose { coefficient, operand } => {
			visit(coefficient);
			visit(operand);
		}
		ExprKind::Range { start, step, stop } => {
			visit(start);
			if let Some(step) = step {
				visit(step);
			}
			visit(stop);
		}
		ExprKind::Tuple(items) => items.iter().for_each(visit),
		ExprKind::Call { callee, args } => {
			visit(callee);
			for arg in &args.items {
				match arg {
					Arg::Positional(expr) => visit(expr),
					Arg::Named { value, .. } => visit(value),
				}
			}
		}
		ExprKind::Index { base, indices } => {
			visit(base);
			for index in indices {
				if let Index::Expr(expr) = index {
					visit(expr);
				}
			}
		}
		ExprKind::Member { base, .. } => visit(base),
		ExprKind::Shape(shape) => {
			for dim in &shape.dims {
				if let Dim::Expr(expr) = dim {
					visit(expr);
				}
			}
		}
		ExprKind::Int(_)
		| ExprKind::Float(_)
		| ExprKind::Str(_)
		| ExprKind::Symbol(_)
		| ExprKind::Bool(_)
		| ExprKind::Nothing
		| ExprKind::End => {}
	}
}
