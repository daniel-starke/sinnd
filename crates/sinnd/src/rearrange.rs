//! `Rearrange(x, from, to)` (spec §7.5): the patterns of its arguments and their rules, the sizes
//! of their axes for the shape of `x`, and the reshape, transpose and reshape that compute it
//! (interop §4.2).

use crate::ast::{Dim, Expr, ExprKind, Ident};
use crate::diag::{Code, Diagnostic};
use crate::source::Span;
use crate::statics::{Int, ShapeValue, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// The name of the builtin op.
pub const NAME: &str = "Rearrange";

/// One dim of a pattern as written.
#[derive(Debug, Clone, PartialEq)]
pub enum PatternDim {
	/// A name: one axis.
	Axis(Ident),
	/// `(a, b, ...)`: one dim made of the axes, the first one outermost; `()` is a dim of size 1.
	Group { axes: Vec<Ident>, span: Span },
	/// `1`: a dim of size 1 without an axis.
	One(Span),
	/// `B...`: any number of dims, kept together.
	Splat(Ident),
}

impl PatternDim {
	pub fn span(&self) -> Span {
		match self {
			PatternDim::Axis(ident) | PatternDim::Splat(ident) => ident.span,
			PatternDim::Group { span, .. } | PatternDim::One(span) => *span,
		}
	}
}

/// The checked patterns of a call (spec §7.5): every name once per pattern, the same axes and
/// splat in both.
#[derive(Debug, Clone, PartialEq)]
pub struct Patterns {
	pub from: Vec<PatternDim>,
	pub to: Vec<PatternDim>,
	/// The span of `from`.
	pub span: Span,
}

/// A pattern that breaks a rule of spec §7.5, as a diagnostic.
pub type PatternError = Box<Diagnostic>;

fn pattern_error(code: Code, span: Span, message: impl Into<String>) -> PatternError {
	Box::new(Diagnostic::new(code, span, message))
}

fn with_help(error: PatternError, help: &str) -> PatternError {
	let mut error = error;
	error.help = Some(help.to_owned());
	error
}

impl Patterns {
	/// Reads and checks the patterns `from` and `to`.
	///
	/// @param[in] from - the pattern of the input
	/// @param[in] to - the pattern of the result
	pub fn parse(from: &Expr, to: &Expr) -> Result<Patterns, PatternError> {
		let span = from.span;
		let from = parse_pattern(from, "from")?;
		let to = parse_pattern(to, "to")?;
		let from_names = pattern_names(&from)?;
		let to_names = pattern_names(&to)?;
		for (name, span) in &from_names {
			if !to_names.contains_key(name) {
				return Err(axes_differ(*span, format!("`{name}` of `from` is missing in `to`")));
			}
		}
		for (name, span) in &to_names {
			if !from_names.contains_key(name) {
				return Err(axes_differ(*span, format!("`{name}` of `to` is not in `from`")));
			}
		}
		let splat = |pattern: &[PatternDim]| {
			pattern.iter().find_map(|dim| match dim {
				PatternDim::Splat(ident) => Some(ident.clone()),
				_ => None,
			})
		};
		let (from_splat, to_splat) = (splat(&from), splat(&to));
		let is_axis = |pattern: &[PatternDim], name: &str| {
			pattern.iter().any(|dim| match dim {
				PatternDim::Axis(ident) => ident.name == name,
				PatternDim::Group { axes, .. } => axes.iter().any(|axis| axis.name == name),
				_ => false,
			})
		};
		for (name, span) in &from_names {
			if is_axis(&from, name) != is_axis(&to, name) {
				return Err(axes_differ(
					*span,
					format!("`{name}` is an axis in one pattern and a splat in the other"),
				));
			}
		}
		if let (Some(splat), None) | (None, Some(splat)) = (&from_splat, &to_splat) {
			return Err(axes_differ(splat.span, "only one pattern has a splat `B...`".to_owned()));
		}
		Ok(Patterns { from, to, span })
	}

	/// The names of `from`: its axes in pattern order, then its splat.
	pub fn names(&self) -> Vec<&Ident> {
		let mut axes = Vec::new();
		let mut splat = None;
		for dim in &self.from {
			match dim {
				PatternDim::Axis(ident) => axes.push(ident),
				PatternDim::Group { axes: group, .. } => axes.extend(group),
				PatternDim::Splat(ident) => splat = Some(ident),
				PatternDim::One(_) => {}
			}
		}
		axes.extend(splat);
		axes
	}

	/// Returns `true` if `name` is the splat of the patterns.
	pub fn is_splat(&self, name: &str) -> bool {
		self.from.iter().any(|dim| matches!(dim, PatternDim::Splat(ident) if ident.name == name))
	}
}

fn axes_differ(span: Span, message: String) -> PatternError {
	with_help(
		pattern_error(Code::PatternAxesDiffer, span, message),
		"`Rearrange` reorders, splits and merges the axes of `from`; only dims of size 1 (`1`, `()`) \
		 may be added or dropped",
	)
}

/// Reads one pattern: a shape literal of names, groups of names `(a, b)`, `1` and at most one
/// `B...` (spec §7.5).
fn parse_pattern(expr: &Expr, which: &str) -> Result<Vec<PatternDim>, PatternError> {
	let ExprKind::Shape(shape) = &expr.kind else {
		return Err(with_help(
			pattern_error(
				Code::InvalidPattern,
				expr.span,
				format!("the `{which}` pattern of `Rearrange` must be a shape literal"),
			),
			"write the dims of the pattern in brackets: `[N, (H, W), C]`",
		));
	};
	let invalid = |span: Span| {
		pattern_error(
			Code::InvalidPattern,
			span,
			"a pattern dim is a name, a group of names `(a, b)`, `1` or `B...`",
		)
	};
	let mut dims = Vec::with_capacity(shape.dims.len());
	let mut splat = false;
	for dim in &shape.dims {
		dims.push(match dim {
			Dim::Expr(expr) => match &expr.kind {
				ExprKind::Name(name) => {
					PatternDim::Axis(Ident { name: name.clone(), span: expr.span })
				}
				ExprKind::Paren(inner) => match &inner.kind {
					ExprKind::Name(name) => {
						PatternDim::Axis(Ident { name: name.clone(), span: inner.span })
					}
					_ => return Err(invalid(expr.span)),
				},
				ExprKind::Tuple(items) => {
					let mut axes = Vec::with_capacity(items.len());
					for item in items {
						match &item.kind {
							ExprKind::Name(name) => {
								axes.push(Ident { name: name.clone(), span: item.span })
							}
							_ => return Err(invalid(item.span)),
						}
					}
					PatternDim::Group { axes, span: expr.span }
				}
				ExprKind::Int(1) => PatternDim::One(expr.span),
				_ => return Err(invalid(expr.span)),
			},
			Dim::Variadic(ident) => {
				if splat {
					return Err(pattern_error(
						Code::InvalidPattern,
						ident.span,
						"a pattern has at most one splat `B...`",
					));
				}
				splat = true;
				PatternDim::Splat(ident.clone())
			}
			Dim::Unknown(span) | Dim::Any(span) => {
				return Err(with_help(invalid(*span), "name the dims: `B...`, `D`"));
			}
		});
	}
	Ok(dims)
}

/// The names of one pattern with their spans; a name listed twice is an error.
fn pattern_names(pattern: &[PatternDim]) -> Result<BTreeMap<String, Span>, PatternError> {
	let mut names: BTreeMap<String, Span> = BTreeMap::new();
	let mut add = |ident: &Ident| {
		if let Some(first) = names.insert(ident.name.clone(), ident.span) {
			return Err(Box::new(
				Diagnostic::new(
					Code::RepeatedPatternName,
					ident.span,
					format!("`{}` appears twice in the pattern", ident.name),
				)
				.with_label(first, "first here")
				.with_help("name every axis once; `assert` the sizes of axes that must be equal"),
			));
		}
		Ok(())
	};
	for dim in pattern {
		match dim {
			PatternDim::Axis(ident) | PatternDim::Splat(ident) => add(ident)?,
			PatternDim::Group { axes, .. } => {
				for axis in axes {
					add(axis)?;
				}
			}
			PatternDim::One(_) => {}
		}
	}
	Ok(names)
}

// --- sizes ---

/// One dim of a pattern with the sizes of its axes, as the graph keeps it.
#[derive(Debug, Clone, PartialEq)]
pub enum SizedDim {
	Axis { name: String, size: Int },
	Group(Vec<(String, Int)>),
	One,
	Splat { name: String, dims: ShapeValue },
}

/// The patterns of a call with the sizes of their axes for the shape of the input.
#[derive(Debug, Clone, PartialEq)]
pub struct Solution {
	pub from: Vec<SizedDim>,
	pub to: Vec<SizedDim>,
	/// The names of `from` that were not bound before, with their values: an `int` for an axis, a
	/// `shape` for the splat.
	pub bound: Vec<(String, Value)>,
	pub output: ShapeValue,
}

/// Solves the sizes of the axes of `from` for an input of shape `input`. `known` holds the values
/// of the names of `from` that are bound already; the other names are bound by the call.
///
/// @param[in] patterns - the checked patterns
/// @param[in] input - shape of the input tensor
/// @param[in] known - values of the names bound before the call
pub fn solve(
	patterns: &Patterns,
	input: &ShapeValue,
	known: &BTreeMap<String, Value>,
) -> Result<Solution, PatternError> {
	let fixed = patterns.from.iter().filter(|dim| !matches!(dim, PatternDim::Splat(_))).count();
	let splat_at = patterns.from.iter().position(|dim| matches!(dim, PatternDim::Splat(_)));
	let (dims, splat_dims) = split_input(input, fixed, splat_at, patterns)?;
	let mut sizes: BTreeMap<String, Int> = BTreeMap::new();
	let mut bound = Vec::new();
	let mut splat_value = None;
	let mut from = Vec::with_capacity(patterns.from.len());
	let mut next = dims.iter();
	for dim in &patterns.from {
		if let PatternDim::Splat(ident) = dim {
			let value = match known.get(&ident.name) {
				Some(Value::Shape(shape)) => {
					check_splat(ident, shape, &splat_dims)?;
					shape.clone()
				}
				Some(_) => splat_dims.clone(),
				None => {
					bound.push((ident.name.clone(), Value::Shape(splat_dims.clone())));
					splat_dims.clone()
				}
			};
			splat_value = Some((ident.name.clone(), value.clone()));
			from.push(SizedDim::Splat { name: ident.name.clone(), dims: value });
			continue;
		}
		let actual = next.next().cloned().unwrap_or(Int::Unknown);
		match dim {
			PatternDim::Axis(ident) => {
				let size = match known_size(known, &ident.name) {
					Some(size) => {
						if size.equals(&actual) == Some(false) {
							return Err(mismatch(
								ident.span,
								format!("the dim is {actual}, but `{}` is {size}", ident.name),
							));
						}
						if size.is_unknown() { actual } else { size }
					}
					None => {
						bound.push((ident.name.clone(), Value::Int(actual.clone())));
						actual
					}
				};
				sizes.insert(ident.name.clone(), size.clone());
				from.push(SizedDim::Axis { name: ident.name.clone(), size });
			}
			PatternDim::Group { axes, span } => {
				let group = solve_group(axes, *span, &actual, known)?;
				for (name, size) in &group {
					if known_size(known, name).is_none() {
						bound.push((name.clone(), Value::Int(size.clone())));
					}
					sizes.insert(name.clone(), size.clone());
				}
				from.push(SizedDim::Group(group));
			}
			PatternDim::One(span) => {
				if Int::Concrete(1).equals(&actual) == Some(false) {
					return Err(mismatch(*span, format!("the dim is {actual}, not 1")));
				}
				from.push(SizedDim::One);
			}
			PatternDim::Splat(_) => {}
		}
	}
	let size_of = |name: &str| sizes.get(name).cloned().unwrap_or(Int::Unknown);
	let mut to = Vec::with_capacity(patterns.to.len());
	for dim in &patterns.to {
		to.push(match dim {
			PatternDim::Axis(ident) => {
				SizedDim::Axis { name: ident.name.clone(), size: size_of(&ident.name) }
			}
			PatternDim::Group { axes, .. } => SizedDim::Group(
				axes.iter().map(|axis| (axis.name.clone(), size_of(&axis.name))).collect(),
			),
			PatternDim::One(_) => SizedDim::One,
			PatternDim::Splat(ident) => SizedDim::Splat {
				name: ident.name.clone(),
				dims: splat_value
					.as_ref()
					.filter(|(name, _)| *name == ident.name)
					.map_or_else(ShapeValue::unknown, |(_, dims)| dims.clone()),
			},
		});
	}
	let output = output_shape(&to);
	Ok(Solution { from, to, bound, output })
}

/// The dims of `input` for the fixed dims of `from`, and the dims of the splat.
fn split_input(
	input: &ShapeValue,
	fixed: usize,
	splat_at: Option<usize>,
	patterns: &Patterns,
) -> Result<(Vec<Int>, ShapeValue), PatternError> {
	let span = patterns.span;
	match (input, splat_at) {
		(ShapeValue::Ranked(dims), None) => {
			if dims.len() != fixed {
				return Err(mismatch(
					span,
					format!("the tensor has rank {}, but the pattern has {fixed} dims", dims.len()),
				));
			}
			Ok((dims.clone(), ShapeValue::Ranked(Vec::new())))
		}
		(ShapeValue::Ranked(dims), Some(at)) => {
			if dims.len() < fixed {
				return Err(mismatch(
					span,
					format!(
						"the tensor has rank {}, but the pattern has at least {fixed} dims",
						dims.len()
					),
				));
			}
			let after = fixed - at;
			let end = dims.len() - after;
			let mut fixed_dims = dims.get(..at).unwrap_or_default().to_vec();
			fixed_dims.extend_from_slice(dims.get(end..).unwrap_or_default());
			let splat = dims.get(at..end).unwrap_or_default().to_vec();
			Ok((fixed_dims, ShapeValue::Ranked(splat)))
		}
		(ShapeValue::Unranked { head, tail }, splat_at) => {
			// the dims known at the ends of a shape of unknown rank
			let before = splat_at.unwrap_or(fixed);
			let after = fixed - before;
			let mut dims: Vec<Int> =
				(0..before).map(|i| head.get(i).cloned().unwrap_or(Int::Unknown)).collect();
			let skip = tail.len().saturating_sub(after);
			let mut ends: Vec<Int> = tail.iter().skip(skip).cloned().collect();
			while ends.len() < after {
				ends.insert(0, Int::Unknown);
			}
			dims.extend(ends);
			Ok((dims, ShapeValue::unknown()))
		}
	}
}

fn check_splat(ident: &Ident, known: &ShapeValue, actual: &ShapeValue) -> Result<(), PatternError> {
	let (Some(known), Some(actual)) = (known.dims(), actual.dims()) else { return Ok(()) };
	let differs = known.len() != actual.len()
		|| known.iter().zip(actual).any(|(a, b)| a.equals(b) == Some(false));
	if differs {
		let message = format!(
			"the splat covers the dims {}, but `{}` is {}",
			ShapeValue::Ranked(actual.to_vec()),
			ident.name,
			ShapeValue::Ranked(known.to_vec())
		);
		return Err(mismatch(ident.span, message));
	}
	Ok(())
}

fn known_size(known: &BTreeMap<String, Value>, name: &str) -> Option<Int> {
	match known.get(name)? {
		Value::Int(size) => Some(size.clone()),
		_ => Some(Int::Unknown),
	}
}

/// The sizes of the axes of a group of the dim `actual`: all but one must be known (spec §7.5).
fn solve_group(
	axes: &[Ident],
	span: Span,
	actual: &Int,
	known: &BTreeMap<String, Value>,
) -> Result<Vec<(String, Int)>, PatternError> {
	let unknown: Vec<&Ident> =
		axes.iter().filter(|axis| known_size(known, &axis.name).is_none()).collect();
	let mut product = Int::Concrete(1);
	for axis in axes {
		if let Some(size) = known_size(known, &axis.name) {
			product = product.mul(&size).unwrap_or(Int::Unknown);
		}
	}
	let solved = match unknown.as_slice() {
		[] => {
			if product.equals(actual) == Some(false) {
				return Err(mismatch(
					span,
					format!("the dim is {actual}, but the group is {product}"),
				));
			}
			None
		}
		[single] => {
			let size = match actual.exact_div(&product) {
				Ok(size) => size,
				Err(_) => {
					return Err(mismatch(
						span,
						format!("the dim is {actual}, which {product} does not divide"),
					));
				}
			};
			Some((single.name.as_str(), size))
		}
		[first, second, ..] => {
			return Err(Box::new(
				Diagnostic::new(
					Code::PatternMismatch,
					span,
					format!(
						"the sizes of `{}` and `{}` are not known; a group can solve only one",
						first.name, second.name
					),
				)
				.with_help("bind all but one axis of the group before, e.g. with `let`"),
			));
		}
	};
	Ok(axes
		.iter()
		.map(|axis| {
			let size = match (&solved, known_size(known, &axis.name)) {
				(_, Some(size)) => size,
				(Some((name, size)), None) if *name == axis.name => size.clone(),
				_ => Int::Unknown,
			};
			(axis.name.clone(), size)
		})
		.collect())
}

fn mismatch(span: Span, message: String) -> PatternError {
	pattern_error(Code::PatternMismatch, span, message)
}

/// The shape a pattern with sizes describes.
fn output_shape(pattern: &[SizedDim]) -> ShapeValue {
	let mut head: Option<Vec<Int>> = None;
	let mut dims = Vec::with_capacity(pattern.len());
	for dim in pattern {
		match dim {
			SizedDim::Axis { size, .. } => dims.push(size.clone()),
			SizedDim::Group(axes) => dims.push(group_size(axes)),
			SizedDim::One => dims.push(Int::Concrete(1)),
			SizedDim::Splat { dims: splat, .. } => match splat {
				ShapeValue::Ranked(more) => dims.extend(more.iter().cloned()),
				ShapeValue::Unranked { head: before, tail } => {
					dims.extend(before.iter().cloned());
					head = Some(std::mem::take(&mut dims));
					dims.extend(tail.iter().cloned());
				}
			},
		}
	}
	match head {
		Some(head) => ShapeValue::Unranked { head, tail: dims },
		None => ShapeValue::Ranked(dims),
	}
}

fn group_size(axes: &[(String, Int)]) -> Int {
	axes.iter()
		.try_fold(Int::Concrete(1), |product, (_, size)| product.mul(size))
		.unwrap_or(Int::Unknown)
}

// --- export ---

/// The ops that compute a `Rearrange` (interop §4.2): a reshape, a transpose and a reshape to the
/// dims of `to`, each only where it changes something.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
	/// The dims before the transpose: the axes of `from` (splat dims included), or the dims of
	/// `x` merged as `to` groups them; `None` if no reshape is needed.
	pub split: Option<Vec<Int>>,
	/// The order of the axes in `to`; `None` if they keep their order.
	pub perm: Option<Vec<usize>>,
	/// The dims of the result; `None` if no reshape is needed.
	pub merge: Option<Vec<Int>>,
}

/// Returns the plan of a solved call, `None` if the rank of its splat is not known.
///
/// The transpose moves blocks of axes that are neighbors in `from` and in `to`: the dims of `x`
/// (`[B, heads, (H, W), Dh]` to `[B, H, W, (heads, Dh)]` is a transpose and a reshape), the dims
/// of the result (`[B, C, H, W]` to `[B, (H, W), C]` is a reshape and a transpose) or the single
/// axes. The blocks with the fewest ops win, then those with the fewest dims to transpose.
///
/// @param[in] from - the pattern of the input with sizes
/// @param[in] to - the pattern of the result with sizes
pub fn plan(from: &[SizedDim], to: &[SizedDim]) -> Option<Plan> {
	// the axes of `from` in order, and the axes of each dim of `x`
	// a `1` of `from` is an axis too, so it moves along without a reshape
	let mut axes: Vec<(String, Int)> = Vec::new();
	let mut units: Vec<Vec<usize>> = Vec::new();
	let mut ones: Vec<usize> = Vec::new();
	for dim in from {
		let first = axes.len();
		match dim {
			SizedDim::Axis { name, size } => axes.push((name.clone(), size.clone())),
			SizedDim::Group(group) => axes.extend(group.iter().cloned()),
			SizedDim::One => {
				ones.push(axes.len());
				axes.push((format!("1#{}", ones.len()), Int::Concrete(1)));
			}
			SizedDim::Splat { name, dims } => {
				for (index, size) in dims.dims()?.iter().enumerate() {
					axes.push((format!("{name}...{index}"), size.clone()));
					units.push(vec![axes.len() - 1]);
				}
				continue;
			}
		}
		units.push((first..axes.len()).collect());
	}
	let position = |name: &str| axes.iter().position(|(axis, _)| axis == name);
	let elementary: Vec<Vec<usize>> = (0..axes.len()).map(|axis| vec![axis]).collect();
	let output = output_shape(to).dims().map(<[Int]>::to_vec);
	let mut best: Option<(usize, usize, Plan)> = None;
	// keeping the ones of `from` saves a reshape in `[1, C, H, W]` to `[1, H, W, C]`, dropping
	// them one in `[1, (A, F), H, W]` to `[(H, W, A), 1, F]`
	for keep_ones in [true, false] {
		let Arrangement { targets, order, blocks: target_blocks } =
			arrange(to, &position, &ones, keep_ones)?;
		for blocks in [&units, &target_blocks, &elementary] {
			let Some(candidate) =
				plan_blocks(blocks, &units, &targets, &ones, &order, &axes, &output)
			else {
				continue;
			};
			let cost = (candidate.ops(), blocks.len());
			if best.as_ref().is_none_or(|(ops, rank, _)| cost < (*ops, *rank)) {
				best = Some((cost.0, cost.1, candidate));
			}
		}
	}
	best.map(|(_, _, plan)| plan)
}

/// Where the axes of `from` go in `to`.
struct Arrangement {
	/// The axes of each dim of `to`.
	targets: Vec<Vec<usize>>,
	/// The order of all axes after the transpose.
	order: Vec<usize>,
	/// The runs of axes that stay together in `to`.
	blocks: Vec<Vec<usize>>,
}

/// Returns where the axes go in `to`. With `keep_ones` the k-th `1` of `to` is the k-th `1` of
/// `from`; a `1` of `from` that is dropped stays behind the axis before it in `from`.
fn arrange(
	to: &[SizedDim],
	position: &dyn Fn(&str) -> Option<usize>,
	ones: &[usize],
	keep_ones: bool,
) -> Option<Arrangement> {
	let mut targets: Vec<Vec<usize>> = Vec::new();
	let mut kept = 0;
	for dim in to {
		match dim {
			SizedDim::Axis { name, .. } => targets.push(vec![position(name)?]),
			SizedDim::Group(group) => {
				let mut target = Vec::with_capacity(group.len());
				for (name, _) in group {
					target.push(position(name)?);
				}
				targets.push(target);
			}
			SizedDim::One => match ones.get(kept).filter(|_| keep_ones) {
				Some(&one) => {
					kept += 1;
					targets.push(vec![one]);
				}
				None => targets.push(Vec::new()),
			},
			SizedDim::Splat { name, dims } => {
				for index in 0..dims.dims()?.len() {
					targets.push(vec![position(&format!("{name}...{index}"))?]);
				}
			}
		}
	}
	let mut order: Vec<usize> = targets.iter().flatten().copied().collect();
	let mut blocks: Vec<Vec<usize>> =
		targets.iter().filter(|target| !target.is_empty()).cloned().collect();
	for &one in ones.get(kept..).unwrap_or_default() {
		let at = match one.checked_sub(1) {
			Some(before) => order.iter().position(|&axis| axis == before).map_or(0, |at| at + 1),
			None => 0,
		};
		order.insert(at, one);
		blocks.push(vec![one]);
	}
	Some(Arrangement { targets, order, blocks })
}

impl Plan {
	/// The number of ops of the plan.
	fn ops(&self) -> usize {
		usize::from(self.split.is_some())
			+ usize::from(self.perm.is_some())
			+ usize::from(self.merge.is_some())
	}
}

/// The plan that transposes `blocks`, runs of axes in the order of `from`; `None` unless every
/// block is a run of neighbors in `from` and in `to`.
fn plan_blocks(
	blocks: &[Vec<usize>],
	units: &[Vec<usize>],
	targets: &[Vec<usize>],
	ones: &[usize],
	order: &[usize],
	axes: &[(String, Int)],
	output: &Option<Vec<Int>>,
) -> Option<Plan> {
	let mut place = vec![0; axes.len()];
	for (at, &axis) in order.iter().enumerate() {
		*place.get_mut(axis)? = at;
	}
	let neighbors = |block: &Vec<usize>, positions: &dyn Fn(usize) -> Option<usize>| {
		!block.is_empty()
			&& block.windows(2).all(|pair| match pair {
				[a, b] => positions(*b).is_some() && positions(*b) == positions(*a).map(|p| p + 1),
				_ => false,
			})
	};
	let in_from = |axis: usize| Some(axis);
	let in_to = |axis: usize| place.get(axis).copied();
	if !blocks.iter().all(|block| neighbors(block, &in_from) && neighbors(block, &in_to)) {
		return None;
	}
	let covered: usize = blocks.iter().map(Vec::len).sum();
	if covered != axes.len() {
		return None;
	}
	// the blocks in the order of `from`, then in the order of `to`
	let mut by_input: Vec<&Vec<usize>> = blocks.iter().collect();
	by_input.sort_by_key(|block| block.first().copied());
	let before_reshape = !by_input.iter().copied().eq(units.iter());
	if before_reshape {
		// the first reshape drops the ones that `to` drops
		let dropped =
			|axis: &usize| ones.contains(axis) && !targets.iter().flatten().any(|a| a == axis);
		by_input.retain(|block| !matches!(block.as_slice(), [axis] if dropped(axis)));
	}
	let mut by_output: Vec<usize> = (0..by_input.len()).collect();
	by_output.sort_by_key(|&index| {
		by_input.get(index).and_then(|b| b.first()).and_then(|&a| place.get(a))
	});
	let identity = by_output.iter().enumerate().all(|(index, at)| index == *at);
	let size = |block: &Vec<usize>| {
		block
			.iter()
			.filter_map(|&axis| axes.get(axis).map(|(_, size)| size.clone()))
			.try_fold(Int::Concrete(1), |product, size| product.mul(&size))
			.unwrap_or(Int::Unknown)
	};
	let after: Vec<Vec<usize>> =
		by_output.iter().filter_map(|&index| by_input.get(index).map(|b| (*b).clone())).collect();
	let after_reshape = after.as_slice() != targets;
	Some(match identity {
		// without a transpose the reshapes are one
		true => Plan {
			split: None,
			perm: None,
			merge: if before_reshape || after_reshape { output.clone() } else { None },
		},
		false => Plan {
			split: before_reshape.then(|| by_input.iter().map(|block| size(block)).collect()),
			perm: Some(by_output),
			merge: if after_reshape { output.clone() } else { None },
		},
	})
}

impl fmt::Display for SizedDim {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			SizedDim::Axis { name, size } => write!(f, "{name}={size}"),
			SizedDim::Group(axes) => {
				let parts: Vec<String> =
					axes.iter().map(|(name, size)| format!("{name}={size}")).collect();
				if parts.len() == 1 {
					write!(f, "({},)", parts.join(", "))
				} else {
					write!(f, "({})", parts.join(", "))
				}
			}
			SizedDim::One => f.write_str("1"),
			SizedDim::Splat { name, dims } => write!(f, "{name}...={dims}"),
		}
	}
}

/// Writes a sized pattern as `[N=2, (H=4, W=4), C=8]`.
pub fn display_pattern(pattern: &[SizedDim]) -> String {
	let parts: Vec<String> = pattern.iter().map(ToString::to_string).collect();
	format!("[{}]", parts.join(", "))
}

/// The names a statement binds through the `from` patterns of its `Rearrange` calls.
///
/// @param[in] expr - expression to search
/// @param[out] names - receives the names
pub fn pattern_names_of(expr: &Expr, names: &mut BTreeSet<String>) {
	crate::ast::for_each_expr(expr, &mut |expr| {
		if let ExprKind::Call { callee, args } = &expr.kind
			&& matches!(&callee.kind, ExprKind::Name(name) if name == NAME)
			&& let Some(crate::ast::Arg::Positional(from)) = args.items.get(1)
			&& let ExprKind::Shape(shape) = &from.kind
		{
			for dim in &shape.dims {
				match dim {
					Dim::Expr(Expr { kind: ExprKind::Name(name), .. }) => {
						names.insert(name.clone());
					}
					Dim::Expr(Expr { kind: ExprKind::Tuple(items), .. }) => {
						for item in items {
							if let ExprKind::Name(name) = &item.kind {
								names.insert(name.clone());
							}
						}
					}
					Dim::Variadic(ident) => {
						names.insert(ident.name.clone());
					}
					_ => {}
				}
			}
		}
	});
}

#[cfg(test)]
mod tests;
