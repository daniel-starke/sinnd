//! Symbolic dimensions (spec §7.4): static `int` values that may stay symbolic after elaboration.
//!
//! The normal form of a symbolic value is a multivariate polynomial with rational coefficients
//! ([`Poly`]) over atoms ([`Atom`]): shape symbols, and opaque terms for the operations a
//! polynomial cannot express (`÷`, `%`, `cdiv`, `min`, `max`, `abs`, `^` with a symbolic exponent,
//! `/` by a polynomial that does not divide). The arguments of opaque terms are normal forms too,
//! so equal computations give equal normal forms.
//!
//! Equality is sound but not complete (spec §7.3): two values are equal if their normal forms are
//! equal, they differ if their difference is a nonzero constant, and everything else is
//! undecidable. All values are integers by contract: `H / 2` stands for an exact division, so
//! `(H / 2) * 2` equals `H`.

use super::rational::Rational;
use crate::sort::sort_by;
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::fmt;

/// Most terms of one polynomial.
pub const MAX_TERMS: usize = 256;
/// Highest exponent of one atom in a monomial.
pub const MAX_DEGREE: u32 = 64;
/// Most nodes (terms and atoms) of the arguments of one opaque term.
pub const MAX_SIZE: usize = 4096;

/// Why an integer operation has no result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArithError {
	/// The result does not fit into a signed 64-bit integer.
	Overflow,
	DivisionByZero,
	/// `/` of two concrete integers that does not divide exactly (spec §6.4).
	InexactDivision,
	/// An integer `^` with a negative exponent.
	NegativeExponent,
	/// The symbolic result exceeds [`MAX_TERMS`], [`MAX_DEGREE`] or [`MAX_SIZE`].
	TooComplex,
	/// A symbolic computation gives a constant that is no integer, so one of its `/` cannot divide
	/// exactly.
	NotAnInteger,
}

impl fmt::Display for ArithError {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.write_str(match self {
			ArithError::Overflow => "integer overflow",
			ArithError::DivisionByZero => "division by zero",
			ArithError::InexactDivision => "`/` does not divide exactly",
			ArithError::NegativeExponent => "negative exponent of an integer power",
			ArithError::TooComplex => "the symbolic expression is too complex",
			ArithError::NotAnInteger => "the value is no integer",
		})
	}
}

type ArithResult<T> = Result<T, ArithError>;

/// An opaque factor of a monomial.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Atom {
	/// A shape symbol (`dim`, never negative, spec §7.4) or a symbolic hyper-parameter.
	Symbol { name: String, dim: bool },
	/// A dim of the definition view whose static value is unknown (spec §7.4): equal only to
	/// itself, shown as the expression `text` it was written as.
	Opaque { id: u32, text: String },
	/// A dim `_` of an elaborated tensor (spec §7.4): not known before run time, equal only to
	/// itself, shown as `_`. Implementations compute it from the shape of that tensor.
	Runtime(u32),
	/// `a / b` that does not divide as polynomials.
	ExactDiv(Poly, Poly),
	/// `a ÷ b`
	FloorDiv(Poly, Poly),
	/// `cdiv(a, b)`
	CeilDiv(Poly, Poly),
	/// `a % b` (floored, sign of `b`)
	Rem(Poly, Poly),
	/// `min(a, b)` with `a < b` in the order of normal forms.
	Min(Poly, Poly),
	/// `max(a, b)` with `a < b` in the order of normal forms.
	Max(Poly, Poly),
	/// `abs(a)` with a positive leading coefficient of `a`.
	Abs(Poly),
	/// `a ^ b` with a symbolic exponent.
	Pow(Poly, Poly),
}

impl Atom {
	/// Sound lower and upper bounds of the atom, see [`Poly::bounds`].
	fn bounds(&self) -> (Option<Rational>, Option<Rational>) {
		let greater = |a: Option<Rational>, b: Option<Rational>, pick_greater: bool| {
			a.zip(b).and_then(|(a, b)| {
				let a_greater = a.checked_cmp(b)? == Ordering::Greater;
				Some(if a_greater == pick_greater { a } else { b })
			})
		};
		match self {
			Atom::Symbol { dim: true, .. } | Atom::Runtime(_) | Atom::Abs(_) => {
				(Some(Rational::ZERO), None)
			}
			// quotients and remainders of a dim (never negative) by a positive value
			Atom::ExactDiv(a, b) | Atom::FloorDiv(a, b) | Atom::CeilDiv(a, b) | Atom::Rem(a, b)
				if (a.is_at_least(Rational::ZERO) || matches!(self, Atom::Rem(..)))
					&& b.is_at_least(Rational::ONE) =>
			{
				(Some(Rational::ZERO), None)
			}
			Atom::Max(a, b) => {
				let ((a_low, a_high), (b_low, b_high)) = (a.bounds(), b.bounds());
				// the maximum is at least each argument
				let low = greater(a_low, b_low, true).or(a_low).or(b_low);
				(low, greater(a_high, b_high, true))
			}
			Atom::Min(a, b) => {
				let ((a_low, a_high), (b_low, b_high)) = (a.bounds(), b.bounds());
				// the minimum is at most each argument
				let high = greater(a_high, b_high, false).or(a_high).or(b_high);
				(greater(a_low, b_low, false), high)
			}
			_ => (None, None),
		}
	}

	fn size(&self) -> usize {
		match self {
			Atom::Symbol { .. } | Atom::Opaque { .. } | Atom::Runtime(_) => 1,
			Atom::Abs(a) => 1 + a.size(),
			Atom::ExactDiv(a, b)
			| Atom::FloorDiv(a, b)
			| Atom::CeilDiv(a, b)
			| Atom::Rem(a, b)
			| Atom::Min(a, b)
			| Atom::Max(a, b)
			| Atom::Pow(a, b) => 1 + a.size() + b.size(),
		}
	}

	/// Returns `true` if the atom prints as a name or a function call, which needs no parentheses
	/// as an operand.
	fn is_primary(&self) -> bool {
		matches!(
			self,
			Atom::Symbol { .. }
				| Atom::Opaque { .. }
				| Atom::Runtime(_)
				| Atom::CeilDiv(..)
				| Atom::Min(..)
				| Atom::Max(..)
				| Atom::Abs(_)
		)
	}
}

/// A product of atoms with positive exponents, sorted by atom; empty for the constant term.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Monomial(Vec<(Atom, u32)>);

impl Monomial {
	/// Returns the atoms with their exponents, sorted by atom; empty for the constant term.
	pub fn factors(&self) -> &[(Atom, u32)] {
		&self.0
	}

	fn degree(&self) -> u64 {
		self.0.iter().map(|(_, exponent)| u64::from(*exponent)).sum()
	}

	fn mul(&self, other: &Monomial) -> ArithResult<Monomial> {
		let mut factors: Vec<(Atom, u32)> = Vec::with_capacity(self.0.len() + other.0.len());
		let (mut left, mut right) = (self.0.iter().peekable(), other.0.iter().peekable());
		loop {
			let next = match (left.peek(), right.peek()) {
				(Some((a, x)), Some((b, y))) => match a.cmp(b) {
					Ordering::Less => left.next().cloned(),
					Ordering::Greater => right.next().cloned(),
					Ordering::Equal => {
						let exponent = x.checked_add(*y).ok_or(ArithError::TooComplex)?;
						left.next();
						right.next();
						Some((a.clone(), exponent))
					}
				},
				(Some(_), None) => left.next().cloned(),
				(None, Some(_)) => right.next().cloned(),
				(None, None) => None,
			};
			let Some((atom, exponent)) = next else { break };
			if exponent > MAX_DEGREE {
				return Err(ArithError::TooComplex);
			}
			factors.push((atom, exponent));
		}
		Ok(Monomial(factors))
	}

	/// Returns `self / other` if every exponent of `other` is at most the one of `self`.
	fn div(&self, other: &Monomial) -> Option<Monomial> {
		let mut factors = self.0.clone();
		for (atom, exponent) in &other.0 {
			let position = factors.iter().position(|(a, _)| a == atom)?;
			let entry = factors.get_mut(position)?;
			entry.1 = entry.1.checked_sub(*exponent)?;
			if entry.1 == 0 {
				factors.remove(position);
			}
		}
		Some(Monomial(factors))
	}
}

/// A polynomial with rational coefficients over [`Atom`]s; no zero coefficients.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Poly {
	terms: BTreeMap<Monomial, Rational>,
}

impl Poly {
	/// Returns the constant `value`.
	pub fn constant(value: Rational) -> Poly {
		let mut terms = BTreeMap::new();
		if !value.is_zero() {
			terms.insert(Monomial::default(), value);
		}
		Poly { terms }
	}

	/// Returns the polynomial of one atom.
	pub fn atom(atom: Atom) -> Poly {
		let mut terms = BTreeMap::new();
		terms.insert(Monomial(vec![(atom, 1)]), Rational::ONE);
		Poly { terms }
	}

	/// Returns the polynomial of a shape symbol.
	///
	/// @param[in] name - symbol name
	pub fn symbol(name: &str) -> Poly {
		Poly::atom(Atom::Symbol { name: name.to_owned(), dim: true })
	}

	/// Returns the terms in the order of their monomials (the constant term first).
	pub fn terms(&self) -> impl Iterator<Item = (&Monomial, Rational)> {
		self.terms.iter().map(|(monomial, coefficient)| (monomial, *coefficient))
	}

	/// Returns the value if the polynomial is a constant.
	pub fn as_constant(&self) -> Option<Rational> {
		match self.terms.len() {
			0 => Some(Rational::ZERO),
			1 => self.terms.get(&Monomial::default()).copied(),
			_ => None,
		}
	}

	/// Returns the single atom if the polynomial is one atom with coefficient 1.
	pub fn as_atom(&self) -> Option<&Atom> {
		let (monomial, coefficient) = self.single_term()?;
		match monomial.0.as_slice() {
			[(atom, 1)] if *coefficient == Rational::ONE => Some(atom),
			_ => None,
		}
	}

	fn single_term(&self) -> Option<(&Monomial, &Rational)> {
		if self.terms.len() == 1 { self.terms.iter().next() } else { None }
	}

	/// Returns the number of nodes: terms and atoms with their arguments.
	pub fn size(&self) -> usize {
		self.terms
			.keys()
			.map(|monomial| 1 + monomial.0.iter().map(|(atom, _)| atom.size()).sum::<usize>())
			.sum()
	}

	/// Returns sound lower and upper bounds of the value, `None` where unknown: from the constant
	/// term, shape symbols and run-time dims (never negative), their products, quotients and
	/// remainders, `abs`, and `min`/`max` of terms with known bounds.
	pub fn bounds(&self) -> (Option<Rational>, Option<Rational>) {
		let (mut low, mut high) = (Some(Rational::ZERO), Some(Rational::ZERO));
		for (monomial, coefficient) in &self.terms {
			let (atom_low, atom_high) = match monomial.0.as_slice() {
				[] => (Some(Rational::ONE), Some(Rational::ONE)),
				[(atom, 1)] => atom.bounds(),
				factors => {
					let never_negative = factors
						.iter()
						.all(|(atom, _)| atom.bounds().0.is_some_and(|low| !low.is_negative()));
					(never_negative.then_some(Rational::ZERO), None)
				}
			};
			let scale = |bound: Option<Rational>| bound.and_then(|b| b.checked_mul(*coefficient));
			let (term_low, term_high) = if coefficient.is_negative() {
				(scale(atom_high), scale(atom_low))
			} else {
				(scale(atom_low), scale(atom_high))
			};
			low = low.zip(term_low).and_then(|(a, b)| a.checked_add(b));
			high = high.zip(term_high).and_then(|(a, b)| a.checked_add(b));
		}
		(low, high)
	}

	/// Returns `true` if the value is known to be at least `limit`.
	fn is_at_least(&self, limit: Rational) -> bool {
		self.bounds()
			.0
			.and_then(|low| low.checked_cmp(limit))
			.is_some_and(|order| order != Ordering::Less)
	}

	/// Returns `true` if a run-time dim (spec §7.4) occurs in the polynomial.
	pub fn has_runtime(&self) -> bool {
		self.has_atom(&|atom| matches!(atom, Atom::Runtime(_)))
	}

	/// Returns `true` if an opaque dim occurs in the polynomial.
	pub fn has_opaque(&self) -> bool {
		self.has_atom(&|atom| matches!(atom, Atom::Opaque { .. }))
	}

	fn has_atom(&self, wanted: &dyn Fn(&Atom) -> bool) -> bool {
		self.terms.keys().any(|monomial| {
			monomial.0.iter().any(|(atom, _)| {
				wanted(atom)
					|| match atom {
						Atom::Symbol { .. } | Atom::Opaque { .. } | Atom::Runtime(_) => false,
						Atom::Abs(a) => a.has_atom(wanted),
						Atom::ExactDiv(a, b)
						| Atom::FloorDiv(a, b)
						| Atom::CeilDiv(a, b)
						| Atom::Rem(a, b)
						| Atom::Min(a, b)
						| Atom::Max(a, b)
						| Atom::Pow(a, b) => a.has_atom(wanted) || b.has_atom(wanted),
					}
			})
		})
	}

	/// Collects the names of all symbols, also inside opaque terms.
	///
	/// @param[in,out] names - receives the names
	pub fn collect_symbols(&self, names: &mut std::collections::BTreeSet<String>) {
		for monomial in self.terms.keys() {
			for (atom, _) in &monomial.0 {
				match atom {
					Atom::Symbol { name, .. } => {
						names.insert(name.clone());
					}
					Atom::Opaque { .. } | Atom::Runtime(_) => {}
					Atom::Abs(a) => a.collect_symbols(names),
					Atom::ExactDiv(a, b)
					| Atom::FloorDiv(a, b)
					| Atom::CeilDiv(a, b)
					| Atom::Rem(a, b)
					| Atom::Min(a, b)
					| Atom::Max(a, b)
					| Atom::Pow(a, b) => {
						a.collect_symbols(names);
						b.collect_symbols(names);
					}
				}
			}
		}
	}

	fn add_term(&mut self, monomial: Monomial, coefficient: Rational) -> ArithResult<()> {
		match self.terms.get_mut(&monomial) {
			Some(existing) => {
				*existing = existing.checked_add(coefficient).ok_or(ArithError::Overflow)?;
				if existing.is_zero() {
					self.terms.remove(&monomial);
				}
			}
			None if !coefficient.is_zero() => {
				self.terms.insert(monomial, coefficient);
				if self.terms.len() > MAX_TERMS {
					return Err(ArithError::TooComplex);
				}
			}
			None => {}
		}
		Ok(())
	}

	pub fn add(&self, other: &Poly) -> ArithResult<Poly> {
		let mut sum = self.clone();
		for (monomial, coefficient) in &other.terms {
			sum.add_term(monomial.clone(), *coefficient)?;
		}
		Ok(sum)
	}

	pub fn neg(&self) -> ArithResult<Poly> {
		self.scale(Rational::from_int(-1))
	}

	pub fn sub(&self, other: &Poly) -> ArithResult<Poly> {
		self.add(&other.neg()?)
	}

	/// Multiplies every coefficient by `factor`.
	pub fn scale(&self, factor: Rational) -> ArithResult<Poly> {
		if factor.is_zero() {
			return Ok(Poly::default());
		}
		let mut terms = BTreeMap::new();
		for (monomial, coefficient) in &self.terms {
			let product = coefficient.checked_mul(factor).ok_or(ArithError::Overflow)?;
			terms.insert(monomial.clone(), product);
		}
		Ok(Poly { terms })
	}

	pub fn mul(&self, other: &Poly) -> ArithResult<Poly> {
		let mut product = Poly::default();
		for (a, x) in &self.terms {
			for (b, y) in &other.terms {
				let coefficient = x.checked_mul(*y).ok_or(ArithError::Overflow)?;
				product.add_term(a.mul(b)?, coefficient)?;
			}
		}
		Ok(product)
	}

	/// Returns `self / other` if it is a polynomial: `other` is a single term whose monomial
	/// divides every term, or `self` is a constant multiple of `other`.
	fn div_exact(&self, other: &Poly) -> ArithResult<Option<Poly>> {
		if self.terms.is_empty() {
			return Ok(Some(Poly::default()));
		}
		if let Some((divisor, coefficient)) = other.single_term() {
			let mut quotient = Poly::default();
			for (monomial, c) in &self.terms {
				let Some(monomial) = monomial.div(divisor) else { return Ok(None) };
				let c = c.checked_div(*coefficient).ok_or(ArithError::Overflow)?;
				quotient.add_term(monomial, c)?;
			}
			return Ok(Some(quotient));
		}
		let (Some((a, x)), Some((b, y))) = (self.terms.iter().next(), other.terms.iter().next())
		else {
			return Ok(None);
		};
		if a != b {
			return Ok(None);
		}
		let ratio = x.checked_div(*y).ok_or(ArithError::Overflow)?;
		Ok(if other.scale(ratio)? == *self { Some(Poly::constant(ratio)) } else { None })
	}

	/// Splits off the constant term: returns the constant and the rest.
	fn split_constant(&self) -> (Rational, Poly) {
		let mut rest = self.clone();
		let constant = rest.terms.remove(&Monomial::default()).unwrap_or(Rational::ZERO);
		(constant, rest)
	}

	/// Returns `true` if every coefficient is an integer divisible by `divisor`.
	fn divisible_by(&self, divisor: i128) -> bool {
		self.terms.values().all(|c| c.exact_div_int(divisor).is_some())
	}

	/// Returns `true` if the first term has a negative coefficient.
	fn leading_negative(&self) -> bool {
		self.terms.values().next().is_some_and(|c| c.is_negative())
	}

	/// Returns `true` if the polynomial prints as an operand without parentheses: one atom that
	/// prints as a primary, or a nonnegative integer.
	fn is_primary(&self) -> bool {
		match self.as_constant() {
			Some(constant) => constant.is_integer() && !constant.is_negative(),
			None => self.as_atom().is_some_and(Atom::is_primary),
		}
	}
}

fn opaque(atom: Atom) -> ArithResult<Int> {
	if atom.size() > MAX_SIZE {
		return Err(ArithError::TooComplex);
	}
	Ok(Int::Symbolic(Poly::atom(atom)))
}

/// A static `int` value: concrete, symbolic or unknown (`_`, spec §7.4).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Int {
	Concrete(i64),
	/// A normal form that is no constant.
	Symbolic(Poly),
	/// `_`: not known even symbolically.
	Unknown,
}

impl From<i64> for Int {
	fn from(value: i64) -> Int {
		Int::Concrete(value)
	}
}

impl Int {
	/// Returns the symbolic value of a shape symbol, which is never negative (spec §7.4).
	///
	/// @param[in] name - symbol name
	pub fn symbol(name: &str) -> Int {
		Int::Symbolic(Poly::symbol(name))
	}

	/// Returns the symbolic value of a hyper-parameter of the definition view, which may be
	/// negative.
	///
	/// @param[in] name - name of the hyper-parameter
	pub fn parameter(name: &str) -> Int {
		Int::Symbolic(Poly::atom(Atom::Symbol { name: name.to_owned(), dim: false }))
	}

	/// Returns an opaque dim (spec §7.4) that only equals itself.
	///
	/// @param[in] id - number that tells it apart from the other opaque dims of the definition
	/// @param[in] text - the expression it was written as
	pub fn opaque(id: u32, text: &str) -> Int {
		Int::Symbolic(Poly::atom(Atom::Opaque { id, text: text.to_owned() }))
	}

	/// Returns the run-time dim `id` (spec §7.4), shown as `_`.
	///
	/// @param[in] id - number that tells it apart from the other run-time dims of the graph
	pub fn runtime(id: u32) -> Int {
		Int::Symbolic(Poly::atom(Atom::Runtime(id)))
	}

	/// Converts a normal form; a constant becomes concrete.
	///
	/// @param[in] poly - normal form
	pub fn from_poly(poly: Poly) -> ArithResult<Int> {
		match poly.as_constant() {
			Some(constant) if !constant.is_integer() => Err(ArithError::NotAnInteger),
			Some(constant) => constant.to_i64().map(Int::Concrete).ok_or(ArithError::Overflow),
			None => Ok(Int::Symbolic(poly)),
		}
	}

	/// Returns the normal form, `None` for `_`.
	pub fn to_poly(&self) -> Option<Poly> {
		match self {
			Int::Concrete(value) => Some(Poly::constant(Rational::from_int(*value))),
			Int::Symbolic(poly) => Some(poly.clone()),
			Int::Unknown => None,
		}
	}

	/// Returns the concrete value.
	pub fn concrete(&self) -> Option<i64> {
		match self {
			Int::Concrete(value) => Some(*value),
			_ => None,
		}
	}

	pub fn is_unknown(&self) -> bool {
		*self == Int::Unknown
	}

	/// Applies a polynomial operation, or a concrete fast path when both are concrete.
	fn combine(
		&self,
		other: &Int,
		concrete: impl FnOnce(i64, i64) -> Option<i64>,
		symbolic: impl FnOnce(&Poly, &Poly) -> ArithResult<Poly>,
	) -> ArithResult<Int> {
		if let (Int::Concrete(a), Int::Concrete(b)) = (self, other) {
			return concrete(*a, *b).map(Int::Concrete).ok_or(ArithError::Overflow);
		}
		match (self.to_poly(), other.to_poly()) {
			(Some(a), Some(b)) => Int::from_poly(symbolic(&a, &b)?),
			_ => Ok(Int::Unknown),
		}
	}

	pub fn add(&self, other: &Int) -> ArithResult<Int> {
		self.combine(other, i64::checked_add, Poly::add)
	}

	pub fn sub(&self, other: &Int) -> ArithResult<Int> {
		self.combine(other, i64::checked_sub, Poly::sub)
	}

	pub fn mul(&self, other: &Int) -> ArithResult<Int> {
		self.combine(other, i64::checked_mul, Poly::mul)
	}

	pub fn neg(&self) -> ArithResult<Int> {
		Int::Concrete(0).sub(self)
	}

	/// The divisor as a concrete value; a zero divisor is an error also for an unknown dividend.
	fn divisor(&self) -> ArithResult<Option<i64>> {
		match self {
			Int::Concrete(0) => Err(ArithError::DivisionByZero),
			Int::Concrete(value) => Ok(Some(*value)),
			_ => Ok(None),
		}
	}

	/// `a / b`: exact division (spec §6.4).
	pub fn exact_div(&self, other: &Int) -> ArithResult<Int> {
		let divisor = other.divisor()?;
		if let (Int::Concrete(a), Some(b)) = (self, divisor) {
			let remainder = a.checked_rem(b).ok_or(ArithError::Overflow)?;
			if remainder != 0 {
				return Err(ArithError::InexactDivision);
			}
			return a.checked_div(b).map(Int::Concrete).ok_or(ArithError::Overflow);
		}
		let (Some(a), Some(b)) = (self.to_poly(), other.to_poly()) else { return Ok(Int::Unknown) };
		match a.div_exact(&b)? {
			Some(quotient) => Int::from_poly(quotient),
			None => opaque(Atom::ExactDiv(a, b)),
		}
	}

	/// `a ÷ b`: floor division.
	pub fn floor_div(&self, other: &Int) -> ArithResult<Int> {
		self.rounded_div(other, Rounding::Floor)
	}

	/// `cdiv(a, b)`: ceiling division.
	pub fn ceil_div(&self, other: &Int) -> ArithResult<Int> {
		self.rounded_div(other, Rounding::Ceil)
	}

	fn rounded_div(&self, other: &Int, rounding: Rounding) -> ArithResult<Int> {
		let divisor = other.divisor()?;
		if let (Int::Concrete(a), Some(b)) = (self, divisor) {
			return rounding.div(*a, b).map(Int::Concrete).ok_or(ArithError::Overflow);
		}
		if divisor == Some(1) {
			return Ok(self.clone());
		}
		let (Some(a), Some(b)) = (self.to_poly(), other.to_poly()) else { return Ok(Int::Unknown) };
		if let Some(quotient) = a.div_exact(&b)? {
			if let Some(constant) = quotient.as_constant() {
				let (num, den) = (constant.numerator(), constant.denominator());
				let rounded = rounding.div_i128(num, den).ok_or(ArithError::Overflow)?;
				let rounded = i64::try_from(rounded).map_err(|_| ArithError::Overflow)?;
				return Ok(Int::Concrete(rounded));
			}
			if quotient.divisible_by(1) {
				return Int::from_poly(quotient);
			}
		}
		// a = k + rest with `rest` divisible by `c`: a ÷ c = rest / c + k ÷ c, as all atoms
		// are integers
		if let Some(c) = divisor {
			let (constant, rest) = a.split_constant();
			let c128 = i128::from(c);
			if let Some(k) = constant.to_i64()
				&& rest.divisible_by(c128)
			{
				let rest = rest.scale(Rational::new(1, c128).ok_or(ArithError::Overflow)?)?;
				let rounded = rounding.div(k, c).ok_or(ArithError::Overflow)?;
				return Int::from_poly(rest.add(&Poly::constant(Rational::from_int(rounded)))?);
			}
		}
		opaque(match rounding {
			Rounding::Floor => Atom::FloorDiv(a, b),
			Rounding::Ceil => Atom::CeilDiv(a, b),
		})
	}

	/// `a % b`: floored remainder with the sign of `b`.
	pub fn rem(&self, other: &Int) -> ArithResult<Int> {
		let divisor = other.divisor()?;
		if let (Int::Concrete(a), Some(b)) = (self, divisor) {
			return Ok(Int::Concrete(floored_rem(*a, b)));
		}
		if matches!(divisor, Some(1 | -1)) {
			return Ok(Int::Concrete(0));
		}
		let (Some(a), Some(b)) = (self.to_poly(), other.to_poly()) else { return Ok(Int::Unknown) };
		if let Some(quotient) = a.div_exact(&b)?
			&& quotient.divisible_by(1)
		{
			return Ok(Int::Concrete(0));
		}
		if let Some(c) = divisor {
			let (constant, rest) = a.split_constant();
			if let Some(k) = constant.to_i64()
				&& rest.divisible_by(i128::from(c))
			{
				return Ok(Int::Concrete(floored_rem(k, c)));
			}
		}
		opaque(Atom::Rem(a, b))
	}

	/// `a ^ b` for integers.
	pub fn pow(&self, other: &Int) -> ArithResult<Int> {
		if let Int::Concrete(exponent) = other {
			if *exponent < 0 {
				return Err(ArithError::NegativeExponent);
			}
			if let Int::Concrete(base) = self {
				return concrete_pow(*base, *exponent).map(Int::Concrete);
			}
			let Some(base) = self.to_poly() else { return Ok(Int::Unknown) };
			let exponent = u32::try_from(*exponent).map_err(|_| ArithError::TooComplex)?;
			if exponent > MAX_DEGREE {
				return Err(ArithError::TooComplex);
			}
			let mut result = Poly::constant(Rational::ONE);
			for _ in 0..exponent {
				result = result.mul(&base)?;
			}
			return Int::from_poly(result);
		}
		match self {
			Int::Concrete(1) => Ok(Int::Concrete(1)),
			_ => match (self.to_poly(), other.to_poly()) {
				(Some(a), Some(b)) => opaque(Atom::Pow(a, b)),
				_ => Ok(Int::Unknown),
			},
		}
	}

	pub fn min(&self, other: &Int) -> ArithResult<Int> {
		self.extremum(other, Ordering::Less)
	}

	pub fn max(&self, other: &Int) -> ArithResult<Int> {
		self.extremum(other, Ordering::Greater)
	}

	fn extremum(&self, other: &Int, keep: Ordering) -> ArithResult<Int> {
		match self.compare(other) {
			Some(order) => Ok(if order == keep || order == Ordering::Equal {
				self.clone()
			} else {
				other.clone()
			}),
			None => match (self.to_poly(), other.to_poly()) {
				(Some(a), Some(b)) => {
					// dims are never negative: `max(T, 0)` is `T`
					if let Ok(difference) = a.sub(&b) {
						let (low, high) = difference.bounds();
						let sign = |bound: Option<Rational>| bound?.checked_cmp(Rational::ZERO);
						let (self_first, other_first) = (
							sign(low).is_some_and(|order| order != Ordering::Less),
							sign(high).is_some_and(|order| order != Ordering::Greater),
						);
						let keep_greater = keep == Ordering::Greater;
						if self_first || other_first {
							let keep_self = self_first == keep_greater;
							return Ok(if keep_self { self.clone() } else { other.clone() });
						}
					}
					let (a, b) = if a <= b { (a, b) } else { (b, a) };
					opaque(if keep == Ordering::Less { Atom::Min(a, b) } else { Atom::Max(a, b) })
				}
				_ => Ok(Int::Unknown),
			},
		}
	}

	pub fn abs(&self) -> ArithResult<Int> {
		match self {
			Int::Concrete(value) => {
				value.checked_abs().map(Int::Concrete).ok_or(ArithError::Overflow)
			}
			Int::Symbolic(poly) => {
				let poly = if poly.leading_negative() { poly.neg()? } else { poly.clone() };
				opaque(Atom::Abs(poly))
			}
			Int::Unknown => Ok(Int::Unknown),
		}
	}

	/// Decides `self == other`: `None` if undecidable.
	///
	/// @param[in] other - value to compare with
	pub fn equals(&self, other: &Int) -> Option<bool> {
		self.compare(other).map(|order| order == Ordering::Equal)
	}

	/// Compares the values if their difference is a constant; `None` if undecidable.
	///
	/// @param[in] other - value to compare with
	pub fn compare(&self, other: &Int) -> Option<Ordering> {
		if let (Int::Concrete(a), Int::Concrete(b)) = (self, other) {
			return Some(a.cmp(b));
		}
		let difference = self.to_poly()?.sub(&other.to_poly()?).ok()?;
		difference.as_constant()?.checked_cmp(Rational::ZERO)
	}

	/// Replaces symbols: `value(name)` gives the new value of a symbol, `None` keeps it.
	///
	/// @param[in] value - new values of symbols
	pub fn substitute(&self, value: &impl Fn(&str) -> Option<Int>) -> ArithResult<Int> {
		match self {
			Int::Symbolic(poly) => substitute_poly(poly, value),
			other => Ok(other.clone()),
		}
	}

	/// The name of the symbol the value is; `None` for numbers and expressions of symbols.
	pub fn symbol_name(&self) -> Option<&str> {
		match self {
			Int::Symbolic(poly) => match poly.as_atom() {
				Some(Atom::Symbol { name, .. }) => Some(name),
				_ => None,
			},
			_ => None,
		}
	}

	/// Collects the names of the symbols of the value.
	///
	/// @param[in,out] names - receives the names
	pub fn collect_symbols(&self, names: &mut std::collections::BTreeSet<String>) {
		if let Int::Symbolic(poly) = self {
			poly.collect_symbols(names);
		}
	}
}

fn substitute_poly(poly: &Poly, value: &impl Fn(&str) -> Option<Int>) -> ArithResult<Int> {
	let mut sum = Poly::default();
	for (monomial, coefficient) in &poly.terms {
		let mut term = Poly::constant(*coefficient);
		for (atom, exponent) in &monomial.0 {
			let Some(factor) = substitute_atom(atom, value)?.to_poly() else {
				return Ok(Int::Unknown);
			};
			for _ in 0..*exponent {
				term = term.mul(&factor)?;
			}
		}
		sum = sum.add(&term)?;
	}
	Int::from_poly(sum)
}

fn substitute_atom(atom: &Atom, value: &impl Fn(&str) -> Option<Int>) -> ArithResult<Int> {
	let sub = |poly: &Poly| substitute_poly(poly, value);
	match atom {
		Atom::Symbol { name, .. } => {
			Ok(value(name).unwrap_or_else(|| Int::Symbolic(Poly::atom(atom.clone()))))
		}
		Atom::Opaque { .. } | Atom::Runtime(_) => Ok(Int::Symbolic(Poly::atom(atom.clone()))),
		Atom::ExactDiv(a, b) => sub(a)?.exact_div(&sub(b)?),
		Atom::FloorDiv(a, b) => sub(a)?.floor_div(&sub(b)?),
		Atom::CeilDiv(a, b) => sub(a)?.ceil_div(&sub(b)?),
		Atom::Rem(a, b) => sub(a)?.rem(&sub(b)?),
		Atom::Min(a, b) => sub(a)?.min(&sub(b)?),
		Atom::Max(a, b) => sub(a)?.max(&sub(b)?),
		Atom::Abs(a) => sub(a)?.abs(),
		Atom::Pow(a, b) => sub(a)?.pow(&sub(b)?),
	}
}

#[derive(Debug, Clone, Copy)]
enum Rounding {
	Floor,
	Ceil,
}

impl Rounding {
	fn div(self, a: i64, b: i64) -> Option<i64> {
		i64::try_from(self.div_i128(i128::from(a), i128::from(b))?).ok()
	}

	fn div_i128(self, a: i128, b: i128) -> Option<i128> {
		let quotient = a.checked_div(b)?;
		let remainder = a.checked_rem(b)?;
		if remainder == 0 {
			return Some(quotient);
		}
		let negative = (remainder < 0) != (b < 0);
		match self {
			Rounding::Floor if negative => quotient.checked_sub(1),
			Rounding::Ceil if !negative => quotient.checked_add(1),
			_ => Some(quotient),
		}
	}
}

/// Floored remainder with the sign of `b` (`b != 0`).
fn floored_rem(a: i64, b: i64) -> i64 {
	// `i64::MIN % -1` overflows, but every integer is divisible by -1
	let remainder = a.checked_rem(b).unwrap_or(0);
	if remainder != 0 && (remainder < 0) != (b < 0) { remainder + b } else { remainder }
}

fn concrete_pow(base: i64, exponent: i64) -> ArithResult<i64> {
	match base {
		0 => Ok(if exponent == 0 { 1 } else { 0 }),
		1 => Ok(1),
		-1 => Ok(if exponent % 2 == 0 { 1 } else { -1 }),
		_ => {
			let exponent = u32::try_from(exponent).map_err(|_| ArithError::Overflow)?;
			base.checked_pow(exponent).ok_or(ArithError::Overflow)
		}
	}
}

// --- display ---

impl fmt::Display for Int {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			Int::Concrete(value) => write!(f, "{value}"),
			Int::Symbolic(poly) => write!(f, "{poly}"),
			Int::Unknown => f.write_str("_"),
		}
	}
}

impl fmt::Display for Poly {
	/// Prints SiNND syntax: higher degrees first, the constant last (`2C`, `H ÷ 2 + 1`). A value
	/// of run-time dims (spec §7.4) is `_`, like the dims themselves.
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		if self.terms.is_empty() {
			return f.write_str("0");
		}
		if self.has_runtime() {
			return f.write_str("_");
		}
		let mut terms: Vec<_> = self.terms.iter().collect();
		sort_by(&mut terms, |(a, _), (b, _)| b.degree().cmp(&a.degree()).then_with(|| a.cmp(b)));
		for (index, (monomial, coefficient)) in terms.into_iter().enumerate() {
			let negative = coefficient.is_negative();
			match (index, negative) {
				(0, true) => f.write_str("-")?,
				(0, false) => {}
				(_, true) => f.write_str(" - ")?,
				(_, false) => f.write_str(" + ")?,
			}
			let leading_minus = index == 0 && negative;
			write_term(f, monomial, coefficient, leading_minus)?;
		}
		Ok(())
	}
}

fn write_term(
	f: &mut fmt::Formatter<'_>,
	monomial: &Monomial,
	coefficient: &Rational,
	leading_minus: bool,
) -> fmt::Result {
	let (numerator, denominator) =
		(coefficient.numerator().unsigned_abs(), coefficient.denominator());
	let factors = &monomial.0;
	// `-H ÷ 2` would read as `(-H) ÷ 2`
	let alone = factors.len() == 1 && numerator == 1 && denominator == 1 && !leading_minus;
	match factors.first() {
		None => write!(f, "{numerator}")?,
		Some(_) if numerator == 1 => {}
		// numeric juxtaposition `2C` (spec §3.5), unless it would lex as a float or a separator
		Some((Atom::Symbol { name, .. }, _))
			if !name.starts_with(['e', 'E', '_']) && name.starts_with(char::is_alphabetic) =>
		{
			write!(f, "{numerator}")?
		}
		Some(_) => write!(f, "{numerator} * ")?,
	}
	for (index, (atom, exponent)) in factors.iter().enumerate() {
		if index > 0 {
			f.write_str(" * ")?;
		}
		if atom.is_primary() || (alone && *exponent == 1) {
			write!(f, "{atom}")?;
		} else {
			write!(f, "({atom})")?;
		}
		if *exponent > 1 {
			write!(f, "^{exponent}")?;
		}
	}
	if denominator != 1 {
		write!(f, " / {denominator}")?;
	}
	Ok(())
}

/// Writes an operand of an opaque term, in parentheses unless it is a primary.
fn operand(poly: &Poly) -> String {
	if poly.is_primary() { poly.to_string() } else { format!("({poly})") }
}

impl fmt::Display for Atom {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			Atom::Symbol { name, .. } => f.write_str(name),
			Atom::Opaque { text, .. } => f.write_str(text),
			Atom::Runtime(_) => f.write_str("_"),
			Atom::ExactDiv(a, b) => write!(f, "{} / {}", operand(a), operand(b)),
			Atom::FloorDiv(a, b) => write!(f, "{} ÷ {}", operand(a), operand(b)),
			Atom::CeilDiv(a, b) => write!(f, "cdiv({a}, {b})"),
			Atom::Rem(a, b) => write!(f, "{} % {}", operand(a), operand(b)),
			Atom::Min(a, b) => write!(f, "min({a}, {b})"),
			Atom::Max(a, b) => write!(f, "max({a}, {b})"),
			Atom::Abs(a) => write!(f, "abs({a})"),
			Atom::Pow(a, b) => write!(f, "{}^{}", operand(a), operand(b)),
		}
	}
}

#[cfg(test)]
mod tests;
