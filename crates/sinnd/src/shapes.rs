//! Shape checking and inference (spec §7) of every definition on its own, in the definition view
//! (spec §2): hyper-parameters stay symbolic, shape symbols of the inputs are symbolic dims, and
//! static values that are not known are [`Value::Unknown`].
//!
//! - Calls go through signatures only (spec §7.3): the arguments are unified with the input shapes
//!   of the callee (spec §7.2), and the outputs come from its declared shapes, with the static
//!   statements of its body (`let`, static `if`, `assert`, output shape declarations of an `op`,
//!   spec §5.3). The output of a layer without a declared shape is unknown.
//! - Operators follow spec §8.1 and §8.2 with the guard-rail messages; for the guard rails, two
//!   different shape symbols are different dims. Indexing follows spec §11.
//! - A static `if` whose condition depends on symbolic values runs every branch and merges the
//!   names like `cond` (spec §12.3). Errors in such branches are left to elaboration, since the
//!   branch may never be active.
//! - A `for` over a known iterable of at most [`UNROLL_LIMIT`] elements runs once per element. Other
//!   `for` loops and the bodies of `scan` and `while` run until the carried values reach a fixpoint:
//!   dims that differ between iterations become `_`.
//!
//! Only definite errors are reported: concrete mismatches (spec §7.3) and static evaluation errors
//! of known values. Undecidable equalities and undecidable `assert`s are accepted silently; they
//! are checked again by elaboration with concrete hyper-parameters.
//!
//! [Elaboration](crate::elaborate) runs the same walker with a graph under construction in the
//! store: strict evaluation, the full bodies of layers, and nodes for calls and operators.

pub(crate) mod apply;
pub(crate) mod operators;
pub(crate) mod walker;

use crate::diag::{Code, Diagnostic, Diagnostics};
use crate::elaborate::builder::Builder;
use crate::graph::InstanceId;
use crate::modules::{DefinitionId, Program};
use crate::semantics::Semantics;
use crate::source::Span;
use crate::statics::{ArithError, CallArg, EvalError, EvalErrorKind, Int, ShapeValue, Value};
use std::collections::{BTreeMap, BTreeSet};
use walker::Walker;

/// Most elements of a `for` iterable that the definition view runs element by element.
pub const UNROLL_LIMIT: usize = 64;
/// Most passes of a loop body until the carried values reach a fixpoint.
pub const MAX_PASSES: usize = 8;
/// Most statements run for one definition; the rest of a definition beyond it is not checked.
pub const MAX_WORK: u64 = 1 << 20;
/// Most nested applications of signatures.
pub const MAX_APPLICATION_DEPTH: usize = 16;

/// Checks the shapes of every definition of `program`. Callers check only programs that passed
/// the static semantics without errors.
///
/// @param[in] program - the loaded program
/// @param[in] semantics - result of the static semantics
/// @param[in,out] diagnostics - receives errors
pub fn check_shapes(program: &Program, semantics: &Semantics, diagnostics: &mut Diagnostics) {
	let context = Context { program, semantics };
	for id in program.definition_ids() {
		let mut store = Store::default();
		let Some(mut walker) = Walker::definition(&context, &mut store, id) else { continue };
		walker.check_definition();
		let mut seen = BTreeSet::new();
		for diagnostic in walker.into_diagnostics() {
			// unrolled loops and fixpoint passes may find the same problem more than once
			let key = (diagnostic.code, diagnostic.span, diagnostic.message.clone());
			if seen.insert(key) {
				diagnostics.push(diagnostic);
			}
		}
	}
}

/// What every check of the program reads.
pub(crate) struct Context<'p> {
	pub program: &'p Program,
	pub semantics: &'p Semantics,
}

/// Tensors and layer values of the check of one definition, shared by the applications of
/// signatures it makes.
#[derive(Debug, Default)]
pub(crate) struct Store {
	pub tensors: Vec<ShapeValue>,
	pub layers: Vec<LayerInfo>,
	/// Output names of multi-output calls, by the first output, for `.name` (spec §9.1).
	pub outputs: BTreeMap<crate::statics::TensorRef, Vec<String>>,
	/// Statements run so far, see [`MAX_WORK`].
	pub work: u64,
	/// While elaborating: the graph under construction. `None` in the definition view.
	pub graph: Option<Builder>,
	/// For [`crate::view`]: what the walk of the definition finds, `None` otherwise.
	pub view: Option<ViewRecord>,
}

/// What the walk of one definition records for its definition view (spec §2).
#[derive(Debug, Default)]
pub(crate) struct ViewRecord {
	/// The shape of every tensor binding, by the span of the bound name.
	pub shapes: BTreeMap<Span, ShapeValue>,
	/// The definition of every call and operator, by the span of the expression.
	pub callees: BTreeMap<Span, DefinitionId>,
	/// The static names of the callee of every call after its static statements, by the span of
	/// the call.
	pub statics: BTreeMap<Span, Vec<(String, Value)>>,
}

/// A layer value (spec §9.2, §9.3).
#[derive(Debug, Clone)]
pub(crate) struct LayerInfo {
	/// `None` for a value not known before elaboration, e.g. a `layer` hyper-parameter.
	pub definition: Option<DefinitionId>,
	/// The hyper-parameters given where the value was made.
	pub hparams: Vec<CallArg>,
	/// A `let`-bound instance; otherwise a template.
	pub shared: bool,
	/// The names of the callee after the first application of a shared instance: every later
	/// application unifies with them (spec §9.2).
	pub state: Option<InstanceState>,
	/// While elaborating: the instance of a shared layer value.
	pub instance: Option<InstanceId>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct InstanceState {
	pub names: BTreeMap<String, Value>,
	pub params: BTreeMap<String, ShapeValue>,
}

/// How a shape differs from another one.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Conflict {
	/// Known ranks differ; the minimum ranks for shapes of unknown rank.
	Rank { found: String, expected: String },
	/// Dim `axis` (negative: counted from the end) differs.
	Dim { axis: i64, found: Int, expected: Int },
}

impl Conflict {
	pub(crate) fn describe(&self) -> String {
		match self {
			Conflict::Rank { found, expected } => {
				format!("rank {found} differs from rank {expected}")
			}
			Conflict::Dim { axis, found, expected } => {
				format!("dim {axis} is {found}, but must be {expected}")
			}
		}
	}
}

pub(crate) fn rank_text(shape: &ShapeValue) -> String {
	match shape {
		ShapeValue::Ranked(dims) => dims.len().to_string(),
		ShapeValue::Unranked { head, tail } => format!("{} or more", head.len() + tail.len()),
	}
}

pub(crate) fn axis(index: usize) -> i64 {
	i64::try_from(index).unwrap_or(i64::MAX)
}

pub(crate) fn axis_from_end(k: usize) -> i64 {
	-axis(k)
}

/// Returns the first definite difference of `found` from `expected` (spec §7.3): different
/// known ranks, or two dims that differ by a nonzero constant. Undecidable dims are accepted.
pub(crate) fn conflict(found: &ShapeValue, expected: &ShapeValue) -> Option<Conflict> {
	let rank = || Conflict::Rank { found: rank_text(found), expected: rank_text(expected) };
	let dim = |axis: i64, found: &Int, expected: &Int| {
		(found.equals(expected) == Some(false)).then(|| Conflict::Dim {
			axis,
			found: found.clone(),
			expected: expected.clone(),
		})
	};
	match (found, expected) {
		(ShapeValue::Ranked(a), ShapeValue::Ranked(b)) => {
			if a.len() != b.len() {
				return Some(rank());
			}
			a.iter().zip(b).enumerate().find_map(|(i, (a, b))| dim(axis(i), a, b))
		}
		(ShapeValue::Ranked(dims), ShapeValue::Unranked { head, tail })
		| (ShapeValue::Unranked { head, tail }, ShapeValue::Ranked(dims)) => {
			if dims.len() < head.len() + tail.len() {
				return Some(rank());
			}
			let swap = matches!(found, ShapeValue::Unranked { .. });
			let pair = |axis: i64, ranked: &Int, other: &Int| {
				if swap { dim(axis, other, ranked) } else { dim(axis, ranked, other) }
			};
			let from_start =
				head.iter().zip(dims).enumerate().find_map(|(i, (h, d))| pair(axis(i), d, h));
			from_start.or_else(|| {
				tail.iter().rev().zip(dims.iter().rev()).enumerate().find_map(|(k, (t, d))| {
					let index = dims.len() - 1 - k;
					pair(axis(index), d, t)
				})
			})
		}
		(
			ShapeValue::Unranked { head: head_a, tail: tail_a },
			ShapeValue::Unranked { head: head_b, tail: tail_b },
		) => head_a
			.iter()
			.zip(head_b)
			.enumerate()
			.find_map(|(i, (a, b))| dim(axis(i), a, b))
			.or_else(|| {
				tail_a
					.iter()
					.rev()
					.zip(tail_b.iter().rev())
					.enumerate()
					.find_map(|(k, (a, b))| dim(axis_from_end(k + 1), a, b))
			}),
	}
}

/// Returns `true` if the known ranks of two shapes differ.
pub(crate) fn ranks_differ(a: &ShapeValue, b: &ShapeValue) -> bool {
	matches!(conflict(a, b), Some(Conflict::Rank { .. }))
}

pub(crate) fn merge_dim(a: &Int, b: &Int) -> Int {
	if a.equals(b) == Some(true) { a.clone() } else { Int::Unknown }
}

/// Merges the shapes of a name from two branches or iterations dim by dim: equal dims stay,
/// others become `_` (spec §12.3). Different ranks give a shape of unknown rank.
pub(crate) fn merge_shapes(a: &ShapeValue, b: &ShapeValue) -> ShapeValue {
	match (a, b) {
		(ShapeValue::Ranked(x), ShapeValue::Ranked(y)) if x.len() == y.len() => {
			ShapeValue::Ranked(x.iter().zip(y).map(|(x, y)| merge_dim(x, y)).collect())
		}
		_ => {
			let (head_a, tail_a) = ends(a);
			let (head_b, tail_b) = ends(b);
			let head = head_a.iter().zip(head_b).map(|(x, y)| merge_dim(x, y)).collect();
			let mut tail: Vec<Int> = tail_a
				.iter()
				.rev()
				.zip(tail_b.iter().rev())
				.map(|(x, y)| merge_dim(x, y))
				.collect();
			tail.reverse();
			// a ranked shape gives its dims as head and as tail; they must not overlap
			let (head, tail) = fit_ends(head, tail, min_rank(a).min(min_rank(b)));
			ShapeValue::Unranked { head, tail }
		}
	}
}

fn min_rank(shape: &ShapeValue) -> usize {
	match shape {
		ShapeValue::Ranked(dims) => dims.len(),
		ShapeValue::Unranked { head, tail } => head.len() + tail.len(),
	}
}

/// Shortens `head` and `tail` so that together they have at most `rank` dims.
fn fit_ends(mut head: Vec<Int>, mut tail: Vec<Int>, rank: usize) -> (Vec<Int>, Vec<Int>) {
	while head.len() + tail.len() > rank {
		if tail.len() >= head.len() {
			tail.remove(0);
		} else {
			head.pop();
		}
	}
	(head, tail)
}

/// The dims known from the start and from the end of a shape.
pub(crate) fn ends(shape: &ShapeValue) -> (&[Int], &[Int]) {
	match shape {
		ShapeValue::Ranked(dims) => (dims, dims),
		ShapeValue::Unranked { head, tail } => (head, tail),
	}
}

/// Combines an inferred shape with a declared one that it does not conflict with: the declared
/// dims fill in what was not inferred (spec §7.3).
pub(crate) fn refine(found: &ShapeValue, declared: &ShapeValue) -> ShapeValue {
	let pick = |found: &Int, declared: &Int| {
		if found.is_unknown() { declared.clone() } else { found.clone() }
	};
	match (found, declared) {
		(ShapeValue::Ranked(a), ShapeValue::Ranked(b)) if a.len() == b.len() => {
			ShapeValue::Ranked(a.iter().zip(b).map(|(a, b)| pick(a, b)).collect())
		}
		(ShapeValue::Unranked { head, tail }, ShapeValue::Ranked(dims))
			if dims.len() >= head.len() + tail.len() =>
		{
			let mut dims = dims.clone();
			for (slot, dim) in dims.iter_mut().zip(head) {
				*slot = pick(dim, slot);
			}
			let offset = dims.len() - tail.len();
			for (slot, dim) in dims.iter_mut().skip(offset).zip(tail) {
				*slot = pick(dim, slot);
			}
			ShapeValue::Ranked(dims)
		}
		_ => found.clone(),
	}
}

/// The diagnostic of a static evaluation error at `span`, or `None` for errors that only mean
/// "not known before elaboration" (symbolic or unknown values, spec §7.4) outside elaboration.
fn eval_diagnostic(error: &EvalError, span: Span, elaborating: bool) -> Option<Diagnostic> {
	let code = match &error.kind {
		// spec §7.4: elaboration needs concrete values for static control
		EvalErrorKind::NotConcrete { .. } if elaborating => Code::NotConcrete,
		EvalErrorKind::Undecidable { .. } if elaborating => Code::Undecidable,
		EvalErrorKind::NotConcrete { .. }
		| EvalErrorKind::Undecidable { .. }
		| EvalErrorKind::Reported => return None,
		EvalErrorKind::Arith { error: arith, .. } => match arith {
			ArithError::Overflow => Code::IntegerOverflow,
			ArithError::DivisionByZero => Code::DivisionByZero,
			ArithError::InexactDivision | ArithError::NotAnInteger => Code::InexactDivision,
			ArithError::NegativeExponent => Code::NegativeExponent,
			ArithError::TooComplex => Code::SymbolicTooComplex,
		},
		EvalErrorKind::InvalidOperands { .. } => Code::InvalidOperands,
		EvalErrorKind::TypeMismatch { .. } | EvalErrorKind::NotRectangular => Code::TypeMismatch,
		EvalErrorKind::IndexOutOfRange { .. }
		| EvalErrorKind::SliceOutOfRange { .. }
		| EvalErrorKind::ZeroStep => Code::InvalidIndex,
		EvalErrorKind::BroadcastMismatch { .. } => Code::BroadcastMismatch,
		EvalErrorKind::ZipLengths { .. } => Code::ZipLengths,
		EvalErrorKind::AmbiguousFill { .. } => Code::AmbiguousFill,
		EvalErrorKind::DuplicateAxis { .. } | EvalErrorKind::AxisOutOfRange { .. } => {
			Code::InvalidAxis
		}
		EvalErrorKind::TooLong | EvalErrorKind::TooManySteps => Code::EvaluationLimit,
		EvalErrorKind::AssertFailed { .. } => Code::AssertionFailed,
		EvalErrorKind::Destructure { .. } => Code::DestructuringMismatch,
		EvalErrorKind::NotStatic { .. } => Code::ExpectedStatic,
		EvalErrorKind::UnknownName { .. } => Code::UnknownName,
	};
	let mut diagnostic = Diagnostic::new(code, span, error.kind.to_string());
	if let Some(help) = error.kind.help() {
		diagnostic = diagnostic.with_help(help);
	}
	Some(diagnostic)
}

#[cfg(test)]
mod tests;
