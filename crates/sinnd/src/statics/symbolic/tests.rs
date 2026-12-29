//! Unit tests of the symbolic normal form (spec §7.3, §7.4).

use super::*;

fn s(name: &str) -> Int {
	Int::symbol(name)
}

fn c(value: i64) -> Int {
	Int::Concrete(value)
}

#[test]
fn equal_computations_have_equal_normal_forms_7_3() {
	let h = s("H");
	// (H + 1) * 2 - 2 == 2H
	let left = h.add(&c(1)).unwrap().mul(&c(2)).unwrap().sub(&c(2)).unwrap();
	assert_eq!(left, c(2).mul(&h).unwrap());
	// (H / 2) * 2 == H: exact division by contract
	assert_eq!(h.exact_div(&c(2)).unwrap().mul(&c(2)).unwrap(), h);
	// N * T == T * N
	assert_eq!(s("N").mul(&s("T")).unwrap(), s("T").mul(&s("N")).unwrap());
	// H - H == 0 is concrete
	assert_eq!(h.sub(&h).unwrap(), c(0));
	// (N * T * 768) / (N * T * 12 * 64) == 1
	let nt = s("N").mul(&s("T")).unwrap();
	assert_eq!(nt.mul(&c(768)).unwrap().exact_div(&nt.mul(&c(768)).unwrap()).unwrap(), c(1));
}

#[test]
fn equality_is_sound_but_incomplete_7_3() {
	let h = s("H");
	assert_eq!(h.equals(&h), Some(true));
	assert_eq!(h.equals(&h.add(&c(1)).unwrap()), Some(false));
	assert_eq!(h.equals(&s("W")), None);
	assert_eq!(h.equals(&Int::Unknown), None);
	assert_eq!(Int::Unknown.equals(&Int::Unknown), None);
	// spec §7.3: `H / 2` against `(H - 1) ÷ 2 + 1` is undecidable
	let half = h.exact_div(&c(2)).unwrap();
	let other = h.sub(&c(1)).unwrap().floor_div(&c(2)).unwrap().add(&c(1)).unwrap();
	assert_eq!(half.equals(&other), None);
	assert_eq!(h.compare(&h.sub(&c(3)).unwrap()), Some(Ordering::Greater));
	assert_eq!(h.compare(&s("W")), None);
}

#[test]
fn floor_and_ceil_division_simplify_divisible_parts() {
	let h = s("H");
	// (2H + 3) ÷ 2 == H + 1, (2H + 3) % 2 == 1, cdiv(2H + 3, 2) == H + 2
	let a = c(2).mul(&h).unwrap().add(&c(3)).unwrap();
	assert_eq!(a.floor_div(&c(2)).unwrap(), h.add(&c(1)).unwrap());
	assert_eq!(a.rem(&c(2)).unwrap(), c(1));
	assert_eq!(a.ceil_div(&c(2)).unwrap(), h.add(&c(2)).unwrap());
	// (2H - 1) ÷ 2 == H - 1 (floor)
	let b = c(2).mul(&h).unwrap().sub(&c(1)).unwrap();
	assert_eq!(b.floor_div(&c(2)).unwrap(), h.sub(&c(1)).unwrap());
	// H ÷ 2 stays opaque, and the same computation gives the same atom
	let half = h.floor_div(&c(2)).unwrap();
	assert!(matches!(&half, Int::Symbolic(poly) if poly.as_atom().is_some()));
	assert_eq!(half, s("H").floor_div(&c(2)).unwrap());
	assert_eq!(h.floor_div(&c(1)).unwrap(), h);
	assert_eq!(h.rem(&c(1)).unwrap(), c(0));
	// 2H ÷ H == 2, H % H == 0, H ÷ 2H == 0
	let two_h = c(2).mul(&h).unwrap();
	assert_eq!(two_h.floor_div(&h).unwrap(), c(2));
	assert_eq!(h.rem(&h).unwrap(), c(0));
	assert_eq!(h.floor_div(&two_h).unwrap(), c(0));
}

#[test]
fn concrete_arithmetic_is_checked() {
	assert_eq!(c(i64::MAX).add(&c(1)), Err(ArithError::Overflow));
	assert_eq!(c(i64::MIN).neg(), Err(ArithError::Overflow));
	assert_eq!(c(i64::MIN).abs(), Err(ArithError::Overflow));
	assert_eq!(c(i64::MIN).exact_div(&c(-1)), Err(ArithError::Overflow));
	assert_eq!(c(i64::MIN).floor_div(&c(-1)), Err(ArithError::Overflow));
	assert_eq!(c(i64::MIN).rem(&c(-1)), Ok(c(0)));
	assert_eq!(c(7).exact_div(&c(2)), Err(ArithError::InexactDivision));
	assert_eq!(c(7).exact_div(&c(0)), Err(ArithError::DivisionByZero));
	assert_eq!(s("H").floor_div(&c(0)), Err(ArithError::DivisionByZero));
	assert_eq!(Int::Unknown.rem(&c(0)), Err(ArithError::DivisionByZero));
	assert_eq!(c(2).pow(&c(-1)), Err(ArithError::NegativeExponent));
	assert_eq!(c(2).pow(&c(63)), Err(ArithError::Overflow));
	assert_eq!(c(-1).pow(&c(i64::MAX)), Ok(c(-1)));
	assert_eq!(c(2).pow(&c(10)), Ok(c(1024)));
}

#[test]
fn floored_division_and_remainder() {
	assert_eq!(c(-7).floor_div(&c(2)), Ok(c(-4)));
	assert_eq!(c(-7).rem(&c(3)), Ok(c(2)));
	assert_eq!(c(7).rem(&c(-3)), Ok(c(-2)));
	assert_eq!(c(-7).ceil_div(&c(2)), Ok(c(-3)));
	assert_eq!(c(7).ceil_div(&c(2)), Ok(c(4)));
}

#[test]
fn rational_constants_that_are_no_integer_are_errors() {
	// (H + 1) / 2 - H / 2 == 1/2 means one division cannot be exact
	let h = s("H");
	let a = h.add(&c(1)).unwrap().exact_div(&c(2)).unwrap();
	let b = h.exact_div(&c(2)).unwrap();
	assert_eq!(a.sub(&b), Err(ArithError::NotAnInteger));
}

#[test]
fn min_max_abs_and_pow() {
	let h = s("H");
	assert_eq!(h.min(&h.add(&c(1)).unwrap()).unwrap(), h);
	assert_eq!(h.max(&h.add(&c(1)).unwrap()).unwrap(), h.add(&c(1)).unwrap());
	// min is commutative in the normal form
	assert_eq!(h.min(&s("W")).unwrap(), s("W").min(&h).unwrap());
	assert_eq!(h.neg().unwrap().abs().unwrap(), h.abs().unwrap());
	assert_eq!(h.pow(&c(2)).unwrap(), h.mul(&h).unwrap());
	assert_eq!(c(1).pow(&h).unwrap(), c(1));
	assert_eq!(h.pow(&c(-1)), Err(ArithError::NegativeExponent));
	assert_eq!(h.pow(&c(65)), Err(ArithError::TooComplex));
}

#[test]
fn limits_report_too_complex() {
	// (a + b + c + d)^8 has 165 terms, ^16 too many
	let sum = ["a", "b", "c", "d"].iter().fold(c(0), |acc, name| acc.add(&s(name)).unwrap());
	assert!(sum.pow(&c(8)).is_ok());
	assert_eq!(sum.pow(&c(16)), Err(ArithError::TooComplex));
}

#[test]
fn substitution_evaluates_opaque_terms() {
	let h = s("H");
	let w = s("W");
	let value = h.floor_div(&c(2)).unwrap().add(&w.rem(&c(3)).unwrap()).unwrap();
	let concrete = |name: &str| match name {
		"H" => Some(c(9)),
		"W" => Some(c(5)),
		_ => None,
	};
	assert_eq!(value.substitute(&concrete).unwrap(), c(4 + 2));
	// partially: W stays symbolic
	let only_h = |name: &str| (name == "H").then(|| c(9));
	assert_eq!(value.substitute(&only_h).unwrap(), c(4).add(&w.rem(&c(3)).unwrap()).unwrap());
	// a symbol mapped to `_`
	assert_eq!(value.substitute(&|_: &str| Some(Int::Unknown)).unwrap(), Int::Unknown);
	// H / 2 with H = 3 cannot divide
	let half = h.exact_div(&c(2)).unwrap();
	assert_eq!(half.substitute(&|_: &str| Some(c(3))), Err(ArithError::NotAnInteger));
	assert_eq!(half.substitute(&|_: &str| Some(c(4))), Ok(c(2)));
	let mut names = std::collections::BTreeSet::new();
	value.collect_symbols(&mut names);
	assert_eq!(names.into_iter().collect::<Vec<_>>(), ["H", "W"]);
}

#[test]
fn displays_sinnd_syntax() {
	let h = s("H");
	let show = |value: Int| value.to_string();
	assert_eq!(show(c(2).mul(&s("C")).unwrap()), "2C");
	assert_eq!(show(h.floor_div(&c(2)).unwrap().add(&c(1)).unwrap()), "H ÷ 2 + 1");
	assert_eq!(show(h.exact_div(&c(2)).unwrap()), "H / 2");
	assert_eq!(show(c(3).mul(&h).unwrap().exact_div(&c(2)).unwrap()), "3H / 2");
	assert_eq!(show(h.sub(&c(1)).unwrap()), "H - 1");
	assert_eq!(show(c(1).sub(&h).unwrap()), "-H + 1");
	assert_eq!(show(h.mul(&h).unwrap().add(&h).unwrap()), "H^2 + H");
	assert_eq!(show(s("N").mul(&s("T")).unwrap().mul(&c(768)).unwrap()), "768N * T");
	assert_eq!(show(c(2).mul(&h.floor_div(&c(2)).unwrap()).unwrap()), "2 * (H ÷ 2)");
	assert_eq!(show(h.floor_div(&c(2)).unwrap().neg().unwrap()), "-(H ÷ 2)");
	assert_eq!(show(c(2).mul(&s("e")).unwrap()), "2 * e");
	assert_eq!(show(h.add(&c(1)).unwrap().floor_div(&c(2)).unwrap()), "(H + 1) ÷ 2");
	assert_eq!(show(h.min(&s("W")).unwrap()), "min(H, W)");
	assert_eq!(show(c(2).pow(&h).unwrap()), "2^H");
	assert_eq!(show(Int::Unknown), "_");
}

/// spec §7.4: bounds decide some orderings of symbolic values soundly
#[test]
fn bounds_are_sound_7_4() {
	let bounds = |value: &Int| value.to_poly().unwrap().bounds();
	let n = s("N");
	let at_least_one = n.max(&c(1)).unwrap();
	assert_eq!(bounds(&at_least_one).0, Some(Rational::ONE));
	assert_eq!(bounds(&at_least_one).1, None);
	let at_most_zero = Int::parameter("k").min(&c(0)).unwrap().sub(&c(2)).unwrap();
	assert_eq!(bounds(&at_most_zero), (None, Some(Rational::from_int(-2))));
	assert_eq!(bounds(&Int::runtime(1).add(&c(3)).unwrap()).0, Some(Rational::from_int(3)));
	// a shape symbol is never negative, a hyper-parameter may be
	assert_eq!(bounds(&n.add(&c(1)).unwrap()), (Some(Rational::ONE), None));
	assert_eq!(bounds(&Int::parameter("k")), (None, None));
	let (t, k) = (s("T"), Int::parameter("k"));
	assert_eq!(t.max(&c(0)).unwrap(), t);
	assert_eq!(c(0).min(&t).unwrap(), c(0));
	let product = n.mul(&t).unwrap().add(&t.ceil_div(&c(2)).unwrap()).unwrap();
	assert_eq!(product.max(&c(0)).unwrap(), product);
	assert_eq!(k.max(&c(0)).unwrap().to_string(), "max(0, k)");
	assert_eq!(t.sub(&c(1)).unwrap().max(&c(0)).unwrap().to_string(), "max(0, T - 1)");
	assert_eq!(bounds(&c(0).sub(&at_least_one).unwrap()), (None, Some(Rational::from_int(-1))));
}
