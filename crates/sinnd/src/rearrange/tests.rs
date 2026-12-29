use super::*;
use crate::diag::Diagnostics;
use crate::parser::parse_expression;
use crate::source::SourceMap;

fn expr(text: &str) -> Expr {
	let mut map = SourceMap::new();
	let id = map.add("test", text);
	let mut diagnostics = Diagnostics::new();
	parse_expression(id, map.text(id), 0, &mut diagnostics).expect("expression")
}

fn patterns(from: &str, to: &str) -> Result<Patterns, Code> {
	Patterns::parse(&expr(from), &expr(to)).map_err(|error| error.code)
}

fn dims(values: &[i64]) -> ShapeValue {
	ShapeValue::Ranked(values.iter().map(|&value| Int::Concrete(value)).collect())
}

fn solve_with(
	from: &str,
	to: &str,
	input: &ShapeValue,
	known: &[(&str, Value)],
) -> Result<Solution, Code> {
	let patterns = patterns(from, to).expect("valid patterns");
	let known = known.iter().map(|(name, value)| ((*name).to_owned(), value.clone())).collect();
	solve(&patterns, input, &known).map_err(|error| error.code)
}

#[test]
fn reads_names_groups_ones_and_splats_7_5() {
	let parsed = patterns("[B..., (H, W), C, 1]", "[B..., C, H, (), W]").expect("valid");
	assert!(matches!(parsed.from[0], PatternDim::Splat(_)));
	assert!(matches!(&parsed.from[1], PatternDim::Group { axes, .. } if axes.len() == 2));
	assert!(matches!(parsed.from[3], PatternDim::One(_)));
	assert!(matches!(&parsed.to[3], PatternDim::Group { axes, .. } if axes.is_empty()));
	let names: Vec<&str> = parsed.names().iter().map(|ident| ident.name.as_str()).collect();
	assert_eq!(names, ["H", "W", "C", "B"]);
	assert!(parsed.is_splat("B"));
	// `(a)` is the axis `a`
	assert!(matches!(patterns("[(a), b]", "[b, a]").expect("valid").from[0], PatternDim::Axis(_)));
}

#[test]
fn rejects_invalid_pattern_dims_7_5() {
	for (from, to) in [
		("x", "[a]"),
		("[a, 2]", "[a]"),
		("[a, _]", "[a]"),
		("[a, ...]", "[a]"),
		("[(a, 2)]", "[a]"),
		("[a + b]", "[a]"),
		("[A..., B...]", "[A..., B...]"),
	] {
		assert_eq!(patterns(from, to), Err(Code::InvalidPattern), "{from} -> {to}");
	}
}

#[test]
fn rejects_repeated_names_7_5() {
	assert_eq!(patterns("[a, a]", "[a]"), Err(Code::RepeatedPatternName));
	assert_eq!(patterns("[(a, b), b]", "[a, b]"), Err(Code::RepeatedPatternName));
	assert_eq!(patterns("[a, b]", "[(a, b), a]"), Err(Code::RepeatedPatternName));
}

#[test]
fn rejects_differing_axes_7_5() {
	assert_eq!(patterns("[a, b]", "[a]"), Err(Code::PatternAxesDiffer));
	assert_eq!(patterns("[a]", "[a, b]"), Err(Code::PatternAxesDiffer));
	assert_eq!(patterns("[B..., a]", "[a]"), Err(Code::PatternAxesDiffer));
	assert_eq!(patterns("[a, B...]", "[a, (B)]"), Err(Code::PatternAxesDiffer));
	assert!(patterns("[a, 1]", "[(), a, 1]").is_ok());
}

#[test]
fn splits_and_merges_axes_7_5() {
	// window partition: [N, (Gh, M1), (Gw, M2), C] -> [N, (Gh, Gw), (M1, M2), C]
	let known = [("M1", Value::Int(Int::Concrete(7))), ("M2", Value::Int(Int::Concrete(7)))];
	let solution = solve_with(
		"[N, (Gh, M1), (Gw, M2), C]",
		"[N, (Gh, Gw), (M1, M2), C]",
		&dims(&[2, 56, 28, 96]),
		&known,
	)
	.expect("solved");
	assert_eq!(solution.output, dims(&[2, 32, 49, 96]));
	let bound: Vec<(&str, Value)> =
		solution.bound.iter().map(|(name, value)| (name.as_str(), value.clone())).collect();
	assert_eq!(
		bound,
		[
			("N", Value::Int(Int::Concrete(2))),
			("Gh", Value::Int(Int::Concrete(8))),
			("Gw", Value::Int(Int::Concrete(4))),
			("C", Value::Int(Int::Concrete(96))),
		]
	);
	let planned = plan(&solution.from, &solution.to).expect("plan");
	let concrete = |dims: &[i64]| dims.iter().map(|&dim| Int::Concrete(dim)).collect::<Vec<_>>();
	assert_eq!(planned.split, Some(concrete(&[2, 8, 7, 4, 7, 96])));
	assert_eq!(planned.perm, Some(vec![0, 1, 3, 2, 4, 5]));
	assert_eq!(planned.merge, Some(concrete(&[2, 32, 49, 96])));
	assert_eq!(display_pattern(&solution.to), "[N=2, (Gh=8, Gw=4), (M1=7, M2=7), C=96]");
}

#[test]
fn plans_only_the_ops_needed_7_5() {
	let solution =
		solve_with("[N, C, H, W]", "[N, H, W, C]", &dims(&[1, 3, 4, 5]), &[]).expect("solved");
	let planned = plan(&solution.from, &solution.to).expect("plan");
	assert_eq!(planned, Plan { split: None, perm: Some(vec![0, 2, 3, 1]), merge: None });
	let solution = solve_with("[N, C, 1]", "[N, C]", &dims(&[1, 3, 1]), &[]).expect("solved");
	let planned = plan(&solution.from, &solution.to).expect("plan");
	let merge = Some(vec![Int::Concrete(1), Int::Concrete(3)]);
	assert_eq!(planned, Plan { split: None, perm: None, merge });
	// `[(B, M), Dh, Q]` to `[B, Q, (M, Dh)]` regroups before the transpose
	let known = [("B", Value::Int(Int::Concrete(2)))];
	let solution = solve_with("[(B, M), Dh, Q]", "[B, Q, (M, Dh)]", &dims(&[6, 4, 5]), &known)
		.expect("solved");
	let planned = plan(&solution.from, &solution.to).expect("plan");
	let split = Some(vec![Int::Concrete(2), Int::Concrete(12), Int::Concrete(5)]);
	assert_eq!(planned, Plan { split, perm: Some(vec![0, 2, 1]), merge: None });
	// a `1` moves along as an axis: to the `1` of `to`, or dropped by the last reshape
	let solution =
		solve_with("[1, A, H, W]", "[1, H, W, A]", &dims(&[1, 3, 4, 5]), &[]).expect("solved");
	let planned = plan(&solution.from, &solution.to).expect("plan");
	assert_eq!(planned, Plan { split: None, perm: Some(vec![0, 2, 3, 1]), merge: None });
	let solution =
		solve_with("[1, A, H, W]", "[(H, W, A)]", &dims(&[1, 3, 4, 5]), &[]).expect("solved");
	let planned = plan(&solution.from, &solution.to).expect("plan");
	let merge = Some(vec![Int::Concrete(60)]);
	assert_eq!(planned, Plan { split: None, perm: Some(vec![0, 2, 3, 1]), merge });
	let known = [("A", Value::Int(Int::Concrete(3)))];
	let solution =
		solve_with("[1, (A, F), H, W]", "[(H, W, A), 1, F]", &dims(&[1, 12, 4, 5]), &known)
			.expect("solved");
	let planned = plan(&solution.from, &solution.to).expect("plan");
	let merge = Some(vec![Int::Concrete(60), Int::Concrete(1), Int::Concrete(4)]);
	assert_eq!(planned, Plan { split: None, perm: Some(vec![0, 2, 3, 1]), merge });
	// the first reshape drops a `1` that `to` drops
	let known = [("heads", Value::Int(Int::Concrete(2)))];
	let solution =
		solve_with("[1, (heads, d), H, W]", "[heads, (H, W), d]", &dims(&[1, 6, 4, 5]), &known)
			.expect("solved");
	let planned = plan(&solution.from, &solution.to).expect("plan");
	let split = Some(vec![Int::Concrete(2), Int::Concrete(3), Int::Concrete(20)]);
	assert_eq!(planned, Plan { split, perm: Some(vec![0, 2, 1]), merge: None });
}

#[test]
fn keeps_symbolic_dims_and_splats_7_5() {
	let input = ShapeValue::Ranked(vec![
		Int::symbol("B"),
		Int::Concrete(5),
		Int::symbol("T"),
		Int::Concrete(12),
	]);
	let known = [("heads", Value::Int(Int::Concrete(3)))];
	let solution =
		solve_with("[S..., T, (heads, d)]", "[S..., heads, T, d]", &input, &known).expect("solved");
	assert_eq!(
		solution.output,
		ShapeValue::Ranked(vec![
			Int::symbol("B"),
			Int::Concrete(5),
			Int::Concrete(3),
			Int::symbol("T"),
			Int::Concrete(4),
		])
	);
	let planned = plan(&solution.from, &solution.to).expect("plan");
	assert_eq!(planned.perm, Some(vec![0, 1, 3, 2, 4]));
	assert_eq!(planned.merge, None);
}

#[test]
fn checks_sizes_against_the_tensor_7_5() {
	let input = dims(&[2, 15]);
	assert_eq!(solve_with("[a, b, c]", "[a, b, c]", &input, &[]), Err(Code::PatternMismatch));
	assert_eq!(
		solve_with("[a, (b, c)]", "[a, b, c]", &input, &[("c", Value::Int(Int::Concrete(4)))]),
		Err(Code::PatternMismatch)
	);
	assert_eq!(solve_with("[a, (b, c)]", "[a, b, c]", &input, &[]), Err(Code::PatternMismatch));
	assert_eq!(
		solve_with("[a, b]", "[b, a]", &input, &[("a", Value::Int(Int::Concrete(3)))]),
		Err(Code::PatternMismatch)
	);
	assert_eq!(solve_with("[1, b]", "[b]", &input, &[]), Err(Code::PatternMismatch));
	assert_eq!(
		solve_with("[a, b, c, D...]", "[a, b, c, D...]", &input, &[]),
		Err(Code::PatternMismatch)
	);
	assert!(
		solve_with("[a, (b, c)]", "[a, c, b]", &input, &[("c", Value::Int(Int::Concrete(5)))])
			.is_ok()
	);
}

#[test]
fn accepts_shapes_of_unknown_rank_7_5() {
	let input = ShapeValue::Unranked { head: vec![Int::Concrete(2)], tail: vec![Int::Concrete(6)] };
	let solution = solve_with(
		"[a, B..., (c, d)]",
		"[a, B..., d, c]",
		&input,
		&[("d", Value::Int(Int::Concrete(3)))],
	)
	.expect("solved");
	assert_eq!(
		solution.output,
		ShapeValue::Unranked {
			head: vec![Int::Concrete(2)],
			tail: vec![Int::Concrete(3), Int::Concrete(2)]
		}
	);
	assert_eq!(plan(&solution.from, &solution.to), None);
}

#[test]
fn moves_whole_dims_where_to_keeps_their_axes_together_7_5() {
	// interop §4.2: `[B, heads, (H, W), Dh]` transposes whole dims, then merges
	let known = [("H", Value::Int(Int::Concrete(2)))];
	let solution = solve_with(
		"[B, heads, (H, W), Dh]",
		"[B, H, W, (heads, Dh)]",
		&dims(&[1, 3, 6, 4]),
		&known,
	)
	.expect("solved");
	let planned = plan(&solution.from, &solution.to).expect("plan");
	let concrete = |dims: &[i64]| dims.iter().map(|&dim| Int::Concrete(dim)).collect::<Vec<_>>();
	assert_eq!(planned.split, None);
	assert_eq!(planned.perm, Some(vec![0, 2, 1, 3]));
	assert_eq!(planned.merge, Some(concrete(&[1, 2, 3, 12])));
	// a pure merge is one reshape
	let solution =
		solve_with("[N, C, H, W]", "[N, (C, H, W)]", &dims(&[1, 2, 3, 4]), &[]).expect("solved");
	let planned = plan(&solution.from, &solution.to).expect("plan");
	assert_eq!(planned, Plan { split: None, perm: None, merge: Some(concrete(&[1, 24])) });
	// a split and merge without transpose is one reshape too
	let known = [("a", Value::Int(Int::Concrete(2)))];
	let solution =
		solve_with("[(a, b), c]", "[a, (b, c)]", &dims(&[6, 5]), &known).expect("solved");
	let planned = plan(&solution.from, &solution.to).expect("plan");
	assert_eq!(planned, Plan { split: None, perm: None, merge: Some(concrete(&[2, 15])) });
	// neighbors that the result merges are merged before the transpose
	let solution =
		solve_with("[B, C, H, W]", "[B, (H, W), C]", &dims(&[1, 2, 3, 4]), &[]).expect("solved");
	let planned = plan(&solution.from, &solution.to).expect("plan");
	assert_eq!(
		planned,
		Plan { split: Some(concrete(&[1, 2, 12])), perm: Some(vec![0, 2, 1]), merge: None }
	);
}

/// Transposes row-major `data` of shape `dims` by `perm`.
fn transpose(data: &[usize], dims: &[usize], perm: &[usize]) -> Vec<usize> {
	let rank = dims.len();
	let mut strides = vec![1; rank];
	for axis in (0..rank.saturating_sub(1)).rev() {
		strides[axis] = strides[axis + 1] * dims[axis + 1];
	}
	let out_dims: Vec<usize> = perm.iter().map(|&p| dims[p]).collect();
	let mut out = Vec::with_capacity(data.len());
	let mut index = vec![0; rank];
	for _ in 0..data.len() {
		let offset: usize = (0..rank).map(|k| index[k] * strides[perm[k]]).sum();
		out.push(data[offset]);
		for k in (0..rank).rev() {
			index[k] += 1;
			if index[k] < out_dims[k] {
				break;
			}
			index[k] = 0;
		}
	}
	out
}

#[test]
fn random_plans_compute_the_rearrangement_7_5() {
	let cases = crate::testing::random_iterations(2000);
	let mut rng = crate::testing::Lcg::new(0x7e5);
	let concrete =
		|dims: &[Int]| dims.iter().map(|d| d.concrete().unwrap() as usize).collect::<Vec<_>>();
	for _ in 0..cases {
		// axes with sizes 1 to 3, grouped into dims of `from`, permuted and grouped into `to`
		let count = 1 + rng.index(5);
		let names: Vec<String> = (0..count).map(|axis| format!("a{axis}")).collect();
		let sizes: Vec<usize> = (0..count).map(|_| 1 + rng.index(3)).collect();
		let group = |rng: &mut crate::testing::Lcg, axes: &[usize]| {
			let mut dims: Vec<Vec<usize>> = Vec::new();
			for &axis in axes {
				match dims.last_mut() {
					Some(last) if rng.below(3) == 0 => last.push(axis),
					_ => dims.push(vec![axis]),
				}
			}
			for _ in 0..rng.below(3) {
				let at = rng.index(dims.len() + 1);
				dims.insert(at, Vec::new());
			}
			dims
		};
		let text = |dims: &[Vec<usize>]| {
			let parts: Vec<String> = dims
				.iter()
				.map(|dim| match dim.as_slice() {
					[] => "1".to_owned(),
					[axis] => names[*axis].clone(),
					axes => format!(
						"({})",
						axes.iter().map(|&a| names[a].clone()).collect::<Vec<_>>().join(", ")
					),
				})
				.collect();
			format!("[{}]", parts.join(", "))
		};
		let from_dims = group(&mut rng, &(0..count).collect::<Vec<_>>());
		let mut order: Vec<usize> = (0..count).collect();
		for k in (1..count).rev() {
			order.swap(k, rng.index(k + 1));
		}
		let to_dims = group(&mut rng, &order);
		let input: Vec<i64> =
			from_dims.iter().map(|dim| dim.iter().map(|&a| sizes[a] as i64).product()).collect();
		let known: Vec<(&str, Value)> = names
			.iter()
			.zip(&sizes)
			.map(|(name, &size)| (name.as_str(), Value::Int(Int::Concrete(size as i64))))
			.collect();
		let (from, to) = (text(&from_dims), text(&to_dims));
		let solution = solve_with(&from, &to, &dims(&input), &known).expect("solved");
		let planned = plan(&solution.from, &solution.to).expect("plan");
		// expected: the axes of `from`, transposed into the order of `to`
		let total: usize = sizes.iter().product();
		let data: Vec<usize> = (0..total).collect();
		let expected = transpose(&data, &sizes, &order);
		let mut shape: Vec<usize> = input.iter().map(|&d| d as usize).collect();
		let mut actual = data.clone();
		if let Some(split) = &planned.split {
			shape = concrete(split);
		}
		if let Some(perm) = &planned.perm {
			actual = transpose(&actual, &shape, perm);
			shape = perm.iter().map(|&p| shape[p]).collect();
		}
		if let Some(merge) = &planned.merge {
			shape = concrete(merge);
		}
		assert_eq!(actual, expected, "{from} -> {to}: {planned:?}");
		let output = concrete(solution.output.dims().expect("ranked"));
		assert_eq!(shape, output, "{from} -> {to}: {planned:?}");
		assert_eq!(shape.iter().product::<usize>(), total);
	}
}
