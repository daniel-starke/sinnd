//! Exact rational numbers with checked `i128` arithmetic: the coefficients of symbolic dimensions
//! ([`super::symbolic`]). Every operation that would overflow returns `None`.

use std::cmp::Ordering;
use std::fmt;

/// A reduced fraction `num / den` with `den > 0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Rational {
	num: i128,
	den: i128,
}

fn gcd(a: u128, b: u128) -> u128 {
	let (mut a, mut b) = (a, b);
	while b != 0 {
		(a, b) = (b, a % b);
	}
	a
}

impl Rational {
	pub const ZERO: Rational = Rational { num: 0, den: 1 };
	pub const ONE: Rational = Rational { num: 1, den: 1 };

	/// Returns `num / den` reduced, or `None` for a zero denominator or on overflow.
	///
	/// @param[in] num - numerator
	/// @param[in] den - denominator
	pub fn new(num: i128, den: i128) -> Option<Rational> {
		if den == 0 {
			return None;
		}
		let divisor = gcd(num.unsigned_abs(), den.unsigned_abs());
		let divisor = i128::try_from(divisor).ok()?;
		let (mut num, mut den) = (num.checked_div(divisor)?, den.checked_div(divisor)?);
		if den < 0 {
			num = num.checked_neg()?;
			den = den.checked_neg()?;
		}
		Some(Rational { num, den })
	}

	/// Returns the integer `value`.
	///
	/// @param[in] value - integer
	pub fn from_int(value: i64) -> Rational {
		Rational { num: i128::from(value), den: 1 }
	}

	pub fn numerator(self) -> i128 {
		self.num
	}

	pub fn denominator(self) -> i128 {
		self.den
	}

	pub fn is_zero(self) -> bool {
		self.num == 0
	}

	pub fn is_integer(self) -> bool {
		self.den == 1
	}

	pub fn is_negative(self) -> bool {
		self.num < 0
	}

	/// Returns the value as `i64` if it is an integer in range.
	pub fn to_i64(self) -> Option<i64> {
		if self.den == 1 { i64::try_from(self.num).ok() } else { None }
	}

	pub fn checked_add(self, other: Rational) -> Option<Rational> {
		let num = self.num.checked_mul(other.den)?.checked_add(other.num.checked_mul(self.den)?)?;
		Rational::new(num, self.den.checked_mul(other.den)?)
	}

	pub fn checked_sub(self, other: Rational) -> Option<Rational> {
		self.checked_add(other.checked_neg()?)
	}

	pub fn checked_mul(self, other: Rational) -> Option<Rational> {
		Rational::new(self.num.checked_mul(other.num)?, self.den.checked_mul(other.den)?)
	}

	/// Returns `self / other`, or `None` for a zero divisor or on overflow.
	pub fn checked_div(self, other: Rational) -> Option<Rational> {
		Rational::new(self.num.checked_mul(other.den)?, self.den.checked_mul(other.num)?)
	}

	pub fn checked_neg(self) -> Option<Rational> {
		Some(Rational { num: self.num.checked_neg()?, den: self.den })
	}

	/// Compares the values, or `None` on overflow.
	pub fn checked_cmp(self, other: Rational) -> Option<Ordering> {
		Some(self.num.checked_mul(other.den)?.cmp(&other.num.checked_mul(self.den)?))
	}

	/// Returns `self` divided by the integer `divisor` if the result is an integer.
	///
	/// @param[in] divisor - nonzero integer
	pub fn exact_div_int(self, divisor: i128) -> Option<Rational> {
		if !self.is_integer() || divisor == 0 || self.num.checked_rem(divisor)? != 0 {
			return None;
		}
		Some(Rational { num: self.num.checked_div(divisor)?, den: 1 })
	}
}

impl fmt::Display for Rational {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		if self.den == 1 {
			write!(f, "{}", self.num)
		} else {
			write!(f, "{}/{}", self.num, self.den)
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	fn r(num: i128, den: i128) -> Rational {
		Rational::new(num, den).unwrap()
	}

	#[test]
	fn reduces_and_normalizes_the_sign() {
		assert_eq!(r(4, -6), r(-2, 3));
		assert_eq!(r(-4, -6).to_string(), "2/3");
		assert_eq!(r(0, -5), Rational::ZERO);
		assert_eq!(Rational::new(1, 0), None);
		assert_eq!(Rational::new(i128::MIN, -1), None);
	}

	#[test]
	fn arithmetic_is_exact_and_checked() {
		assert_eq!(r(1, 2).checked_add(r(1, 3)), Some(r(5, 6)));
		assert_eq!(r(1, 2).checked_sub(r(1, 2)), Some(Rational::ZERO));
		assert_eq!(r(2, 3).checked_mul(r(3, 4)), Some(r(1, 2)));
		assert_eq!(r(2, 3).checked_div(r(4, 3)), Some(r(1, 2)));
		assert_eq!(r(2, 3).checked_div(Rational::ZERO), None);
		assert_eq!(r(i128::MAX, 1).checked_add(Rational::ONE), None);
		assert_eq!(r(1, 3).checked_cmp(r(1, 2)), Some(Ordering::Less));
		assert_eq!(r(6, 1).exact_div_int(3), Some(r(2, 1)));
		assert_eq!(r(7, 1).exact_div_int(3), None);
		assert_eq!(r(-9, 1).to_i64(), Some(-9));
		assert_eq!(r(1, 2).to_i64(), None);
	}
}
