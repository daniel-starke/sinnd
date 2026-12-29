//! Diagnostics: every error and warning has a stable [`Code`], a primary span and optional labels,
//! notes and a help line. [`Diagnostics`] collects them with an error limit, and [`render`] turns
//! one into the plain-text form printed by the apps (`doc/sinnd-diagnostics.md`).

use crate::source::{SourceMap, Span};
use std::fmt::{self, Write};

/// Severity of a diagnostic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Severity {
	Warning,
	Error,
}

impl fmt::Display for Severity {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.write_str(match self {
			Severity::Warning => "warning",
			Severity::Error => "error",
		})
	}
}

macro_rules! codes {
	($($(#[$doc:meta])* $name:ident = $severity:ident $number:literal,)+) => {
		/// Stable code of a diagnostic. Codes are never renumbered or reused; each one is listed in
		/// `doc/sinnd-diagnostics.md`.
		#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
		pub enum Code {
			$($(#[$doc])* $name,)+
		}

		impl Code {
			/// All codes in numbering order.
			pub const ALL: &'static [Code] = &[$(Code::$name,)+];

			/// Returns the severity of diagnostics with this code.
			pub fn severity(self) -> Severity {
				match self {
					$(Code::$name => Severity::$severity,)+
				}
			}

			/// Returns the number of the code (the `1` of `E0001`).
			pub fn number(self) -> u16 {
				match self {
					$(Code::$name => $number,)+
				}
			}
		}
	};
}

codes! {
	/// The file is not valid UTF-8.
	InvalidUtf8 = Error 1,
	/// A character that starts no token.
	InvalidCharacter = Error 2,
	/// A string literal without its closing quotes.
	UnterminatedString = Error 3,
	/// An unknown or malformed `\` escape in a string literal.
	InvalidEscape = Error 4,
	/// An integer literal that does not fit into `i64`.
	IntegerTooLarge = Error 5,
	/// A float literal that does not fit into `f64`.
	FloatOutOfRange = Error 6,
	/// A digit separator `_` that does not stand between two digits.
	InvalidDigitSeparator = Error 7,
	/// A `'` that does not directly follow an operand.
	MisplacedTranspose = Error 8,
	/// A closing bracket without any open bracket.
	UnmatchedClosingBracket = Error 9,
	/// A closing bracket of another kind than the innermost open bracket.
	MismatchedClosingBracket = Error 10,
	/// An open bracket that is never closed.
	UnclosedBracket = Error 11,
	/// A token the grammar does not allow at this place.
	UnexpectedToken = Error 12,
	/// Brackets, blocks or operators nested deeper than the parser allows.
	NestingTooDeep = Error 13,
	/// An `import` after the first definition.
	ImportAfterDefinition = Error 14,
	/// `a < b < c`: comparisons do not chain.
	ChainedComparison = Error 15,
	/// A splat `...` outside call arguments and shape literals.
	MisplacedSplat = Error 16,
	/// A hyper-parameter type that does not exist.
	UnknownType = Error 17,
	/// An annotation that is not followed by an item it can attach to.
	DanglingAnnotation = Error 18,
	/// A `layer` or `model` without a body.
	MissingBody = Error 19,
	/// `let` bound to a `scan` or `while` loop.
	LetLoop = Error 20,
	/// A shape annotation on a destructuring assignment.
	ShapeOnDestructuring = Error 21,
	/// A shape literal with more than one `...` or `X...` dimension.
	MultipleVariadicDims = Error 22,
	/// An imported file that the loader cannot load.
	ImportNotLoaded = Error 23,
	/// A dotted module path that names no standard library module.
	UnknownModule = Error 24,
	/// A file import path that is not a relative `/`-separated path.
	InvalidImportPath = Error 25,
	/// A selected import name that the module does not define.
	UnknownImportedName = Error 26,
	/// A selected import name that is private to its module.
	PrivateImportedName = Error 27,
	/// Two top-level definitions with the same name in one file.
	DuplicateDefinition = Error 28,
	/// An import alias that repeats another alias or a top-level name of the file.
	AliasConflict = Error 29,
	/// No model selected by name and the root file defines none.
	NoModel = Error 30,
	/// No model selected by name and the root file defines several.
	SeveralModels = Error 31,
	/// The selected model name is not defined in the root file.
	UnknownModel = Error 32,
	/// The selected name is a `layer` or `op`, not a `model`.
	NotAModel = Error 33,
	/// A name that is neither bound in the definition nor a top-level name or builtin.
	UnknownName = Error 34,
	/// An unqualified name that several explicit imports provide.
	AmbiguousName = Error 35,
	/// A tensor binding of a static name, or a static binding of a tensor name.
	KindClash = Error 36,
	/// A static name (`let`, hyper-parameter, shape symbol, loop variable) bound again.
	ImmutableRebinding = Error 37,
	/// Two inputs, hyper-parameters or outputs of a signature with the same name.
	DuplicateSignatureName = Error 38,
	/// Inputs not in the order required, optional, variadic.
	InputOrder = Error 39,
	/// A hyper-parameter default that refers to itself or a later hyper-parameter.
	ForwardDefault = Error 40,
	/// A hyper-parameter in an input shape whose type cannot be a dim.
	HParamNotDim = Error 41,
	/// A variadic output outside an `op`, not last, repeated or with a shape.
	MisplacedVariadicOutput = Error 42,
	/// An output of a layer or model that its body does not bind.
	OutputNotBound = Error 43,
	/// A missing or misplaced declaration of the shapes of a variadic output.
	VariadicOutputShapes = Error 44,
	/// A static value of the wrong type.
	TypeMismatch = Error 45,
	/// An operator applied to operands it is not defined for.
	InvalidOperands = Error 46,
	/// `/` with a tensor divisor.
	TensorDivision = Error 47,
	/// A static-only operator (`^`, `==`, `&&`, ...) applied to a tensor.
	StaticOnlyOperator = Error 48,
	/// A dotted operator without a tensor operand.
	DottedStaticOperands = Error 49,
	/// A tensor or layer value where a static value is needed.
	ExpectedStatic = Error 50,
	/// A static or layer value where a tensor is needed.
	ExpectedTensor = Error 51,
	/// A call with several outputs, or a loop with several results, used as one value.
	MultiOutputValue = Error 52,
	/// A destructuring whose number of names does not match the values.
	DestructuringMismatch = Error 53,
	/// `.name` selects an output the callee does not have.
	UnknownOutput = Error 54,
	/// A named argument that matches no input or hyper-parameter.
	UnknownArgument = Error 55,
	/// An argument given twice.
	DuplicateArgument = Error 56,
	/// More positional arguments than the callee takes.
	TooManyArguments = Error 57,
	/// A required input or hyper-parameter without argument.
	MissingArgument = Error 58,
	/// A positional argument after a named one.
	PositionalAfterNamed = Error 59,
	/// Tensors for a layer value `F(; ...)`, or hyper-parameters at the call of a layer value.
	LayerValueArgument = Error 60,
	/// A call of something that is no layer, op or function.
	NotCallable = Error 61,
	/// A builtin function or module alias used as a value.
	NotAValue = Error 62,
	/// A member access that is no valid path to a `param` or `state`.
	InvalidMemberPath = Error 63,
	/// A statement that an `op` body cannot contain.
	OpBodyStatement = Error 64,
	/// A `param` or `state` inside a loop or `cond` branch.
	MisplacedParam = Error 65,
	/// A `param` or `state` whose name is bound already.
	DuplicateMember = Error 66,
	/// A `yield` outside a loop, nested in the loop body or repeated.
	MisplacedYield = Error 67,
	/// A bound loop without `yield`, or a loop with `yield` whose result is not bound.
	LoopResult = Error 68,
	/// An unknown or repeated option of `scan` or `while`.
	InvalidLoopOption = Error 69,
	/// A `while` condition that depends on no carried value.
	WhileNotCarried = Error 70,
	/// `end` outside an index, or `_` as a value.
	MisplacedPlaceholder = Error 71,
	/// `name: shape` for a name that is no bound tensor (layer) or no output (op).
	InvalidShapeDeclaration = Error 72,
	/// A name bound to a static value in one branch and to a tensor in another.
	BranchKindMismatch = Error 73,
	/// A tuple that mixes tensors, static values and layer values.
	MixedTuple = Error 74,
	/// A splat of something that is no tuple of tensors.
	InvalidSplat = Error 75,
	/// An index of a value that cannot be indexed, or out of range.
	InvalidIndex = Error 76,
	/// The shape of a call argument does not match the input shape of the callee.
	InputShapeMismatch = Error 77,
	/// The shape of a tensor does not match its declared shape.
	ShapeMismatch = Error 78,
	/// `a * b` of two tensors whose shapes are not matmul-compatible.
	MatMulShapes = Error 79,
	/// `+` or `-` of two tensors with different shapes.
	UndottedShapes = Error 80,
	/// Two concrete dims that cannot be broadcast.
	BroadcastMismatch = Error 81,
	/// A transpose `'` of a tensor with fewer than two dims.
	TransposeRank = Error 82,
	/// A name that gets tensors of different ranks in the branches of a `cond`.
	BranchRankMismatch = Error 83,
	/// The sequences of a `scan` have different lengths.
	SequenceLengths = Error 84,
	/// An axis out of range or given twice.
	InvalidAxis = Error 85,
	/// A static integer computation that overflows 64 bits.
	IntegerOverflow = Error 86,
	/// A symbolic dim whose normal form is too large.
	SymbolicTooComplex = Error 87,
	/// A static division or remainder by zero.
	DivisionByZero = Error 88,
	/// A static integer `/` that does not divide exactly.
	InexactDivision = Error 89,
	/// A static integer `^` with a negative exponent.
	NegativeExponent = Error 90,
	/// `zip` of arguments with different lengths.
	ZipLengths = Error 91,
	/// `fill` of a shape with more than one `_` dim.
	AmbiguousFill = Error 92,
	/// A static tuple, range or computation beyond the limits of static evaluation.
	EvaluationLimit = Error 93,
	/// An `assert` whose condition is false.
	AssertionFailed = Error 94,
	/// Static control (`for` ranges, `param` shapes, indices) that needs a concrete value found a
	/// symbolic or unknown one during elaboration.
	NotConcrete = Error 95,
	/// A static `if` condition that depends on symbolic dims during elaboration.
	Undecidable = Error 96,
	/// A hyper-parameter of the instantiated model without default and without a value.
	MissingModelHparam = Error 97,
	/// A `-D` value for a name that is no hyper-parameter of the model, or given twice.
	InvalidOverride = Error 98,
	/// Layers applied deeper than the elaborator allows, e.g. a recursion that does not end.
	RecursionTooDeep = Error 99,
	/// A `for` loop with more iterations than the elaborator unrolls.
	UnrollTooLarge = Error 100,
	/// An elaborated graph with more nodes or work than the elaborator allows.
	GraphTooLarge = Error 101,
	/// The definition selected for a chart is not defined in the root file.
	UnknownDefinition = Error 102,
	/// The definition selected for a chart is an `op`, which has no definition view.
	OpHasNoChart = Error 103,
	/// An op without ONNX mapping or decomposition while custom ops are disabled (interop §6).
	NoOnnxMapping = Error 104,
	/// A rank that the export needs is unknown (interop §6).
	ExportNeedsRank = Error 105,
	/// An attribute or input of the export needs a concrete value (interop §4.5).
	ExportNeedsConcrete = Error 106,
	/// A symbolic or unknown dim is needed at run time but no tensor has it (interop §3.3).
	NoDimSource = Error 107,
	/// An interop annotation that cannot be evaluated or lacks its operator (interop §2.2).
	InvalidInteropAnnotation = Error 108,
	/// A construct the exporter cannot express (interop §6).
	ExportUnsupported = Error 109,
	/// The exported model exceeds the size protobuf allows.
	ExportTooLarge = Error 110,
	/// The ONNX input is no valid model (protobuf, references, structure).
	InvalidOnnx = Error 111,
	/// An ONNX construct that the importer cannot express in SiNND (interop §5.1).
	ImportUnsupported = Error 112,
	/// The imported SiNND file does not pass the checks (interop §5.4).
	ImportInvalid = Error 113,
	/// The checkpoint file of `--weights <file>` cannot be read (interop §3.4).
	CheckpointInvalid = Error 114,
	/// A `param` without tensor in the checkpoint, or with one whose data cannot be used.
	CheckpointMissing = Error 115,
	/// A checkpoint tensor whose dims or element type do not fit its `param` or `state`.
	CheckpointMismatch = Error 116,
	/// `@rewrite` on a definition that is no layer (spec §15.3).
	RewriteNotLayer = Error 117,
	/// A rewrite rule with a construct that patterns cannot match (spec §15.3).
	RewriteUnsupported = Error 118,
	/// A later application of a shared instance needs other shapes for the parameters of its
	/// body than the first one (spec §9.2).
	SharedParamMismatch = Error 119,
	/// A `Rearrange` pattern that is no shape literal of names, groups of names, `1` and one
	/// `B...` (spec §7.5).
	InvalidPattern = Error 120,
	/// A name that a `Rearrange` pattern lists twice (spec §7.5).
	RepeatedPatternName = Error 121,
	/// `Rearrange` patterns whose axes or splats differ (spec §7.5).
	PatternAxesDiffer = Error 122,
	/// A `Rearrange` pattern that does not fit the shape of the tensor, or a group with more than
	/// one unknown size (spec §7.5).
	PatternMismatch = Error 123,
	/// A definition or import that hides an imported name.
	ShadowedImport = Warning 1,
	/// A string literal in statement position that documents nothing.
	StrayString = Warning 2,
	/// An `assert` whose condition depends on symbolic dims and cannot be decided.
	UndecidableAssert = Warning 3,
	/// The exporter inserted a `Cast` (interop §2.3, §6).
	CastInserted = Warning 4,
	/// An op without ONNX mapping exported as a custom op (interop §4.6, §6).
	CustomOpExported = Warning 5,
	/// A `@dtype` hint that names no element type (interop §2.3).
	UnknownElementType = Warning 6,
	/// An ONNX operator without SiNND mapping imported as a generated `op` (interop §5.1).
	GeneratedOp = Warning 7,
	/// `sinnd.*` metadata of an ONNX model that names no imported item (interop §3.5, §5.1).
	MetadataDropped = Warning 8,
	/// A `state` without tensor in the checkpoint gets zeros (interop §3.4).
	CheckpointStateMissing = Warning 9,
	/// Checkpoint tensors that no `param` or `state` reads (interop §3.4).
	CheckpointUnused = Warning 10,
	/// Checkpoint tensors converted to the real type of the export (interop §3.4).
	CheckpointConverted = Warning 11,
	/// A file of rewrite rules without `@rewrite` layer (spec §15.3).
	NoRewriteRule = Warning 12,
	/// External data of an ONNX tensor that the import cannot read (interop §3.4, §5.1).
	ExternalDataUnreadable = Warning 13,
	/// A later application of a shared instance with a dim that may differ from the one of the first
	/// application (spec §9.2).
	UndecidableSharedDim = Warning 14,
}

impl fmt::Display for Code {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		let letter = match self.severity() {
			Severity::Error => 'E',
			Severity::Warning => 'W',
		};
		write!(f, "{letter}{:04}", self.number())
	}
}

/// A secondary span with a short message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Label {
	pub span: Span,
	pub message: String,
}

/// One error or warning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic {
	pub code: Code,
	/// Severity; starts as the code's severity, `-W error` raises warnings to errors.
	pub severity: Severity,
	/// Lower case, without a final period.
	pub message: String,
	pub span: Span,
	pub labels: Vec<Label>,
	pub notes: Vec<String>,
	pub help: Option<String>,
}

impl Diagnostic {
	/// Creates a diagnostic with the severity of its code.
	///
	/// @param[in] code - diagnostic code
	/// @param[in] span - primary span
	/// @param[in] message - main message
	pub fn new(code: Code, span: Span, message: impl Into<String>) -> Self {
		Diagnostic {
			code,
			severity: code.severity(),
			message: message.into(),
			span,
			labels: Vec::new(),
			notes: Vec::new(),
			help: None,
		}
	}

	/// Adds a label.
	///
	/// @param[in] span - labelled span
	/// @param[in] message - label text
	pub fn with_label(mut self, span: Span, message: impl Into<String>) -> Self {
		self.labels.push(Label { span, message: message.into() });
		self
	}

	/// Adds a note.
	///
	/// @param[in] note - note text
	pub fn with_note(mut self, note: impl Into<String>) -> Self {
		self.notes.push(note.into());
		self
	}

	/// Sets the help line.
	///
	/// @param[in] help - help text
	pub fn with_help(mut self, help: impl Into<String>) -> Self {
		self.help = Some(help.into());
		self
	}
}

/// Default number of errors kept by a [`Diagnostics`] collector.
pub const DEFAULT_ERROR_LIMIT: usize = 100;

/// Collects diagnostics. Errors beyond the limit are counted but not kept, so pathological input
/// cannot produce unbounded output; warnings are always kept.
#[derive(Debug, Clone)]
pub struct Diagnostics {
	items: Vec<Diagnostic>,
	error_limit: usize,
	error_count: usize,
	warnings_as_errors: bool,
}

impl Default for Diagnostics {
	fn default() -> Self {
		Diagnostics::with_error_limit(DEFAULT_ERROR_LIMIT)
	}
}

impl Diagnostics {
	/// Creates a collector with [`DEFAULT_ERROR_LIMIT`].
	pub fn new() -> Self {
		Diagnostics::default()
	}

	/// Creates a collector that keeps at most `error_limit` errors.
	///
	/// @param[in] error_limit - maximum number of kept errors
	pub fn with_error_limit(error_limit: usize) -> Self {
		Diagnostics { items: Vec::new(), error_limit, error_count: 0, warnings_as_errors: false }
	}

	/// Raises every warning added from now on to an error (`-W error`); its code stays.
	///
	/// @param[in] enabled - `true` to raise warnings
	pub fn set_warnings_as_errors(&mut self, enabled: bool) {
		self.warnings_as_errors = enabled;
	}

	/// Adds a diagnostic.
	///
	/// @param[in] diagnostic - diagnostic to add
	pub fn push(&mut self, mut diagnostic: Diagnostic) {
		if self.warnings_as_errors {
			diagnostic.severity = Severity::Error;
		}
		if diagnostic.severity == Severity::Error {
			self.error_count = self.error_count.saturating_add(1);
			if self.error_count > self.error_limit {
				return;
			}
		}
		self.items.push(diagnostic);
	}

	/// Returns the kept diagnostics in the order they were added.
	pub fn items(&self) -> &[Diagnostic] {
		&self.items
	}

	/// Returns `true` if any error was added, kept or not.
	pub fn has_errors(&self) -> bool {
		self.error_count > 0
	}

	/// Returns the number of errors added, kept or not.
	pub fn error_count(&self) -> usize {
		self.error_count
	}

	/// Returns the number of errors dropped because of the limit.
	pub fn dropped_errors(&self) -> usize {
		self.error_count.saturating_sub(self.error_limit)
	}

	/// Returns the number of kept warnings.
	pub fn warning_count(&self) -> usize {
		self.items.iter().filter(|d| d.severity == Severity::Warning).count()
	}
}

/// Width of a tab in rendered source lines.
const TAB_WIDTH: usize = 4;

/// Renders a diagnostic as
///
/// ```text
/// <file>:<line>:<col>: error[E0002]: <message>
///   |
/// 3 |     x = $
///   |         ^
///   = note: <note>
///   = help: <help>
/// ```
///
/// Labels follow the primary marker, each with its own source line. A span in a file the map does
/// not know is rendered without source line. The result ends with a line break.
///
/// @param[in] map - source files
/// @param[in] diagnostic - diagnostic to render
pub fn render(map: &SourceMap, diagnostic: &Diagnostic) -> String {
	let mut out = String::new();
	let _ = writeln!(
		out,
		"{}: {}[{}]: {}",
		location(map, diagnostic.span),
		diagnostic.severity,
		diagnostic.code,
		diagnostic.message
	);
	let mut snippets = vec![Snippet::new(map, diagnostic.span, '^', "")];
	for label in &diagnostic.labels {
		snippets.push(Snippet::new(map, label.span, '-', &label.message));
	}
	let gutter = snippets.iter().filter_map(|s| s.line).max().unwrap_or(0).to_string().len();
	let blank_gutter = " ".repeat(gutter);
	let mut shown_line = None;
	for (index, snippet) in snippets.iter().enumerate() {
		let Some(line) = snippet.line else { continue };
		if index > 0 && snippet.span.source != diagnostic.span.source {
			let _ = writeln!(out, "{blank_gutter}--> {}", location(map, snippet.span));
		} else if shown_line.is_none() {
			let _ = writeln!(out, "{blank_gutter} |");
		}
		// a label on the line shown just before only adds its marker line
		if shown_line != Some((snippet.span.source, line)) {
			let _ = writeln!(out, "{line:>gutter$} | {}", snippet.text.trim_end());
		}
		shown_line = Some((snippet.span.source, line));
		let marker = snippet.marker.repeat(snippet.marker_width);
		let label =
			if snippet.label.is_empty() { String::new() } else { format!(" {}", snippet.label) };
		let _ =
			writeln!(out, "{blank_gutter} | {}{marker}{label}", " ".repeat(snippet.marker_column));
	}
	for note in &diagnostic.notes {
		let _ = writeln!(out, "{blank_gutter} = note: {note}");
	}
	if let Some(help) = &diagnostic.help {
		let _ = writeln!(out, "{blank_gutter} = help: {help}");
	}
	out
}

/// Renders all kept diagnostics, followed by a line that counts the dropped errors, if any.
///
/// @param[in] map - source files
/// @param[in] diagnostics - collected diagnostics
pub fn render_all(map: &SourceMap, diagnostics: &Diagnostics) -> String {
	let mut out = String::new();
	for diagnostic in diagnostics.items() {
		out.push_str(&render(map, diagnostic));
	}
	let dropped = diagnostics.dropped_errors();
	if dropped > 0 {
		let plural = if dropped == 1 { "" } else { "s" };
		let _ = writeln!(out, "{dropped} more error{plural} not shown");
	}
	out
}

/// Returns `<file>:<line>:<col>` of the start of a span, `<file>` for a file without text (a
/// binary input), or `<unknown>` for an unknown file.
fn location(map: &SourceMap, span: Span) -> String {
	match map.file(span.source) {
		Some(file) if file.text().is_empty() => file.name().to_owned(),
		Some(file) => format!("{}:{}", file.name(), file.line_col(span.start)),
		None => "<unknown>".to_owned(),
	}
}

/// One source line with a marker below a span (or the part of it on its first line).
struct Snippet<'a> {
	span: Span,
	line: Option<usize>,
	/// Source line with tabs expanded.
	text: String,
	marker: String,
	marker_column: usize,
	marker_width: usize,
	label: &'a str,
}

impl<'a> Snippet<'a> {
	fn new(map: &SourceMap, span: Span, marker: char, label: &'a str) -> Self {
		let mut snippet = Snippet {
			span,
			line: None,
			text: String::new(),
			marker: marker.to_string(),
			marker_column: 0,
			marker_width: 1,
			label,
		};
		let Some(file) = map.file(span.source) else { return snippet };
		// a file without text (a binary input such as an ONNX model) shows no source line
		if file.text().is_empty() {
			return snippet;
		}
		let position = file.line_col(span.start);
		let (Some(range), Some(line_text)) =
			(file.line_range(position.line), file.line_text(position.line))
		else {
			return snippet;
		};
		let mut column = 0;
		let mut marker_end = None;
		for (offset, ch) in line_text.char_indices() {
			let absolute = range.start + offset;
			if absolute == span.start {
				snippet.marker_column = column;
			}
			if absolute >= span.end && absolute > span.start && marker_end.is_none() {
				marker_end = Some(column);
			}
			let width = if ch == '\t' { TAB_WIDTH } else { 1 };
			if ch == '\t' {
				snippet.text.push_str(&" ".repeat(TAB_WIDTH));
			} else if ch.is_control() {
				// keeps the terminal clean and the marker aligned
				snippet.text.push('\u{fffd}');
			} else {
				snippet.text.push(ch);
			}
			column += width;
		}
		if span.start >= range.end {
			snippet.marker_column = column;
		}
		let end = marker_end.unwrap_or(column);
		snippet.marker_width = end.saturating_sub(snippet.marker_column).max(1);
		snippet.line = Some(position.line);
		snippet
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::source::SourceMap;

	#[test]
	fn codes_have_stable_text() {
		assert_eq!(Code::InvalidUtf8.to_string(), "E0001");
		assert_eq!(Code::UnclosedBracket.to_string(), "E0011");
	}

	#[test]
	fn codes_are_numbered_without_gaps() {
		for severity in [Severity::Error, Severity::Warning] {
			let codes = Code::ALL.iter().filter(|code| code.severity() == severity);
			for (index, code) in codes.enumerate() {
				assert_eq!(usize::from(code.number()), index + 1, "{code:?}");
			}
		}
	}

	#[test]
	fn every_code_is_documented() {
		let table = include_str!("../../../doc/sinnd-diagnostics.md").replace(
			"
", "
",
		);
		for code in Code::ALL {
			assert!(table.contains(&format!("\n| `{code}` |")), "{code} missing in the table");
		}
	}

	#[test]
	fn renders_primary_marker_label_note_and_help() {
		let mut map = SourceMap::new();
		let id = map.add("a.sinnd", "layer A(x) {\n\ty = f(x]\n}\n");
		let diagnostic = Diagnostic::new(
			Code::MismatchedClosingBracket,
			Span::new(id, 21, 22),
			"closing `]` does not match `(`",
		)
		.with_label(Span::new(id, 19, 20), "opened here")
		.with_note("a note")
		.with_help("a help");
		assert_eq!(
			render(&map, &diagnostic),
			"a.sinnd:2:9: error[E0010]: closing `]` does not match `(`\n  |\n2 |     y = f(x]\n  |            ^\n  |          - opened here\n  = note: a note\n  = help: a help\n"
		);
	}

	#[test]
	fn renders_multi_character_and_end_of_line_spans() {
		let mut map = SourceMap::new();
		let id = map.add("b", "αβγ = 1\nx");
		let diagnostic = Diagnostic::new(Code::InvalidCharacter, Span::new(id, 0, 6), "m");
		assert_eq!(
			render(&map, &diagnostic),
			"b:1:1: error[E0002]: m\n  |\n1 | αβγ = 1\n  | ^^^\n"
		);
		let diagnostic = Diagnostic::new(Code::InvalidCharacter, Span::at(id, 10), "m");
		assert_eq!(
			render(&map, &diagnostic),
			"b:1:8: error[E0002]: m\n  |\n1 | αβγ = 1\n  |        ^\n"
		);
		// a span running over the line break is cut at the end of its first line
		let diagnostic = Diagnostic::new(Code::InvalidCharacter, Span::new(id, 7, 12), "m");
		assert_eq!(
			render(&map, &diagnostic),
			"b:1:5: error[E0002]: m\n  |\n1 | αβγ = 1\n  |     ^^^\n"
		);
		let diagnostic = Diagnostic::new(Code::InvalidCharacter, Span::at(id, 12), "m");
		assert_eq!(render(&map, &diagnostic), "b:2:2: error[E0002]: m\n  |\n2 | x\n  |  ^\n");
	}

	#[test]
	fn renders_unknown_file_without_source() {
		let mut other = SourceMap::new();
		let id = other.add("x", "y");
		let diagnostic = Diagnostic::new(Code::InvalidUtf8, Span::at(id, 0), "m");
		assert_eq!(render(&SourceMap::new(), &diagnostic), "<unknown>: error[E0001]: m\n");
	}

	#[test]
	fn error_limit_drops_and_counts() {
		let mut map = SourceMap::new();
		let id = map.add("a", "x");
		let mut diagnostics = Diagnostics::with_error_limit(2);
		for _ in 0..5 {
			diagnostics.push(Diagnostic::new(Code::InvalidCharacter, Span::at(id, 0), "m"));
		}
		assert_eq!(diagnostics.items().len(), 2);
		assert_eq!(diagnostics.error_count(), 5);
		assert_eq!(diagnostics.dropped_errors(), 3);
		assert!(diagnostics.has_errors());
		assert!(render_all(&map, &diagnostics).ends_with("\n3 more errors not shown\n"));
	}
}
