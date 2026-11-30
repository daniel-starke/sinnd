//! # Simple UTF-8 compatible ASCII text parser.
//!
//! - **Author:** Daniel Starke
//! - **Copyright:** Copyright 2026 Daniel Starke
//! - **Date:** 2026-02-11
//! - **Version:** 2026-11-28
//!
//! A byte scanner over a borrowed input. Every method either consumes a match and returns it, or
//! leaves the position unchanged and returns nothing. No method panics, whatever the input.

use super::charset::CharSet;
use super::tst::SymbolMap;
use std::fmt::Debug;
use std::mem::size_of;
use std::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, SubAssign};
use std::str::FromStr;

pub trait CheckedAdd: Sized {
	fn checked_add(&self, other: &Self) -> Option<Self>;
}

pub trait CheckedMul: Sized {
	fn checked_mul(&self, other: &Self) -> Option<Self>;
}

pub trait FromU8: Sized {
	/// Returns `val` converted. Only called with decimal digit values, which fit every type.
	fn from_u8(val: u8) -> Self;
}

macro_rules! impl_checked_ops {
	($($t:ty),+ $(,)?) => {$(
		impl CheckedAdd for $t {
			fn checked_add(&self, other: &Self) -> Option<Self> {
				(*self).checked_add(*other)
			}
		}
		impl CheckedMul for $t {
			fn checked_mul(&self, other: &Self) -> Option<Self> {
				(*self).checked_mul(*other)
			}
		}
		impl FromU8 for $t {
			fn from_u8(val: u8) -> $t {
				val as $t
			}
		}
	)*}
}
impl_checked_ops!(i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize);

pub trait IntOps:
	Default
	+ Copy
	+ Clone
	+ Eq
	+ PartialEq
	+ Ord
	+ PartialOrd
	+ Add<Output = Self>
	+ Mul<Output = Self>
	+ AddAssign
	+ SubAssign
	+ MulAssign
	+ CheckedAdd
	+ CheckedMul
	+ Debug
{
}
macro_rules! impl_trait {
	($trait:ident for $($type:ty),+ $(,)?) => {
		$(
			impl $trait for $type {}
		)+
	};
}
impl_trait!(IntOps for i8, i16, i32, i64, i128, isize);
impl_trait!(IntOps for u8, u16, u32, u64, u128, usize);

pub trait SignedInt: IntOps + Neg<Output = Self> {}
impl_trait!(SignedInt for i8, i16, i32, i64, i128, isize);

pub trait UnsignedInt: IntOps {}
impl_trait!(UnsignedInt for u8, u16, u32, u64, u128, usize);

pub trait MapsUnsigned {
	type Unsigned;
}

macro_rules! impl_maps_unsigned {
	($($s:ty => $u:ty),*) => {
		$(impl MapsUnsigned for $s { type Unsigned = $u; })*
	};
}
impl_maps_unsigned!(i8 => u8, i16 => u16, i32 => u32, i64 => u64, i128 => u128, isize => usize);

pub trait Float:
	'static
	+ Default
	+ Copy
	+ PartialEq
	+ PartialOrd
	+ Debug
	+ FromStr
	+ Neg<Output = Self>
	+ Mul<Output = Self>
	+ Div<Output = Self>
{
	/// Decimal exponent range of normal numbers.
	const EXP_MIN: i32;
	const EXP_MAX: i32;
	/// Integers below this are exact.
	const EXACT_INT: u64;
	/// Exactly representable powers of ten from 10^0 on.
	const POW10: &'static [Self];

	fn is_finite(self) -> bool;
	/// Returns `val`, exact below `EXACT_INT`.
	fn from_u64(val: u64) -> Self;
}

macro_rules! impl_float {
	($float_ty:ty, $exp_min:expr, $exp_max:expr, [$($pow10:expr),*]) => {
		impl Float for $float_ty {
			const EXP_MIN: i32 = $exp_min;
			const EXP_MAX: i32 = $exp_max;
			const EXACT_INT: u64 = 1 << <$float_ty>::MANTISSA_DIGITS;
			const POW10: &'static [Self] = &[$($pow10),*];

			fn is_finite(self) -> bool {
				<$float_ty>::is_finite(self)
			}

			fn from_u64(val: u64) -> Self {
				val as $float_ty
			}
		}
	};
}
// decimal exponent range of normal numbers
impl_float!(f32, -37, 38, [1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10]);
impl_float!(
	f64,
	-307,
	308,
	[
		1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
		1e17, 1e18, 1e19, 1e20, 1e21, 1e22
	]
);

/// Significant digits of a scanned decimal number for [`Parser::finite_float()`].
struct Digits {
	negative: bool,
	/// Leading digits, at most 19.
	lead: u64,
	/// Decimal exponent of the unit of `lead`.
	exp: i64,
	/// `true` if `lead` holds all non-zero digits.
	exact: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Pos {
	/// Current byte index of the input array.
	pub idx: usize,
	/// Byte index to the start of the current line of the input array.
	pub line: usize,
	/// Current 1-indexed row (line) within the input array.
	pub row: usize,
	/// Current 1-indexed column within the input array, counted in characters.
	pub col: usize,
}

impl Default for Pos {
	fn default() -> Self {
		Self { idx: 0, line: 0, row: 1, col: 1 }
	}
}

#[derive(Clone)]
pub struct Parser<'a> {
	/// Complete input array slice.
	pub(crate) input: &'a [u8],
	/// Current position within the input array, never beyond its end.
	pub(crate) cur: usize,
}

impl<'a> Parser<'a> {
	#[inline]
	pub fn new(arr: &'a [u8]) -> Parser<'a> {
		Self { input: arr, cur: Default::default() }
	}

	pub fn reset(&mut self) {
		self.cur = Default::default();
	}

	/// Moves to the byte position `pos`. Returns `false` and keeps the position if `pos` is beyond
	/// the end of the input.
	///
	/// @param[in] pos - new position
	pub fn reset_to(&mut self, pos: usize) -> bool {
		if pos <= self.input.len() {
			self.cur = pos;
			true
		} else {
			false
		}
	}

	#[inline]
	pub fn pos(&self) -> usize {
		self.cur
	}

	/// Returns the input from the current position on.
	#[inline]
	fn remaining(&self) -> &'a [u8] {
		self.input.get(self.cur..).unwrap_or_default()
	}

	/// Returns the input from `start` to the current position.
	#[inline]
	fn since(&self, start: usize) -> &'a [u8] {
		self.input.get(start..self.cur).unwrap_or_default()
	}

	pub fn pos_info(&self) -> Pos {
		let mut p = Pos::default();
		let mut n = 0;
		for &b in self.input.get(..self.cur).unwrap_or(self.input) {
			p.idx += 1;
			match b {
				b'\n' => {
					p.row += 1;
					p.col = 1;
					p.line = p.idx;
				}
				b'\r' => (),               // ignore
				0x00..=0x7F => p.col += 1, // ASCII character
				0xC2..=0xDF => n = 0,      // 2-byte UTF-8 sequence
				0xE0..=0xEF => n = 1,      // 3-byte UTF-8 sequence
				0xF0..=0xF4 => n = 2,      // 4-byte UTF-8 sequence
				_ if n > 0 => n -= 1,      // UTF-8 continuation byte
				_ => p.col += 1,           // last UTF-8 continuation byte
			}
		}
		let line_rest = self.input.get(p.line..).unwrap_or_default();
		p.line += line_rest.iter().take_while(|&&b| b == b'\r').count();
		p
	}

	#[inline]
	pub fn rem(&self) -> usize {
		self.input.len().saturating_sub(self.cur)
	}

	#[inline]
	pub fn eoi(&self) -> bool {
		self.cur >= self.input.len()
	}

	#[inline]
	pub fn peek(&self) -> Option<u8> {
		self.input.get(self.cur).copied()
	}

	#[inline]
	pub fn pop(&mut self) -> Option<u8> {
		let res = self.peek();
		if res.is_some() {
			self.cur += 1;
		}
		res
	}

	pub fn rest(&mut self) -> &'a [u8] {
		let res = self.remaining();
		self.cur = self.input.len();
		res
	}

	/// Skip an ASCII characters. Returns `true` if skipped, else `false`.
	#[inline]
	pub fn skip(&mut self) -> bool {
		self.pop().is_some()
	}

	/// Skip `n` ASCII characters. Returns `true` if skipped, else `false`.
	///
	/// @param[in] n - number of characters to skip
	pub fn skip_n(&mut self, n: usize) -> bool {
		let rem = self.rem();
		self.cur += n.min(rem);
		n <= rem
	}

	/// Skip the UTF-8 byte order make if any. Returns `true` if skipped, else `false`.
	#[cold]
	pub fn skip_bom(&mut self) -> bool {
		self.lit("\u{FEFF}") // encodes as 0xEF, 0xBB, 0xBF
	}

	/// Skips a space character. Returns `true` if skipped, else `false`.
	#[inline]
	pub fn space(&mut self) -> bool {
		match self.peek() {
			Some(b' ' | b'\r' | b'\n' | b'\t') => {
				self.cur += 1;
				true
			}
			_ => false,
		}
	}

	/// Skip space characters. Returns `true` if skipped, else `false`.
	#[inline]
	pub fn spaces(&mut self) -> bool {
		let mut res = false;
		while self.space() {
			res = true;
		}
		res
	}

	/// Skips a blank character. Returns `true` if skipped, else `false`.
	#[inline]
	pub fn blank(&mut self) -> bool {
		match self.peek() {
			Some(b' ' | b'\t') => {
				self.cur += 1;
				true
			}
			_ => false,
		}
	}

	/// Skip blank characters. Returns `true` if skipped, else `false`.
	#[inline]
	pub fn blanks(&mut self) -> bool {
		let mut res = false;
		while self.blank() {
			res = true;
		}
		res
	}

	/// Parses an end of line or nothing. End of line can be line-feed or carrier-return line feed.
	pub fn eol(&mut self) -> bool {
		self.lit("\n") || self.lit("\r\n")
	}

	/// Parses a matching ASCII character or nothing. String comparison is done ASCII case-sensitive.
	///
	/// @param[in] b - character to match
	pub fn ch(&mut self, b: u8) -> bool {
		match self.peek() {
			Some(x) if x == b => {
				self.cur += 1;
				true
			}
			_ => false,
		}
	}

	/// Parses a matching ASCII character or nothing. String comparison is done ASCII
	/// case-insensitive.
	///
	/// @param[in] b - character to match
	pub fn ich(&mut self, b: u8) -> bool {
		match self.peek() {
			Some(x) if x.eq_ignore_ascii_case(&b) => {
				self.cur += 1;
				true
			}
			_ => false,
		}
	}

	/// Parses a matching string or nothing. String comparison is done ASCII case-sensitive.
	///
	/// @param[in] s - string to match
	pub fn lit(&mut self, s: &str) -> bool {
		let bytes = s.as_bytes();
		if self.remaining().starts_with(bytes) {
			self.cur += bytes.len();
			true
		} else {
			false
		}
	}

	/// Parses a matching string or nothing. String comparison is done ASCII case-insensitive.
	///
	/// @param[in] s - string to match
	pub fn ilit(&mut self, s: &str) -> bool {
		let bytes = s.as_bytes();
		match self.remaining().get(..bytes.len()) {
			Some(head) if head.eq_ignore_ascii_case(bytes) => {
				self.cur += bytes.len();
				true
			}
			_ => false,
		}
	}

	/// Parses a line or nothing. Lines are separated by line-feeds. Carriage returns at both ends
	/// of the line are removed.
	pub fn line(&mut self) -> Option<&'a [u8]> {
		if self.eoi() {
			return None;
		}
		let rest = self.remaining();
		let (res, consumed) = match rest.iter().position(|&b| b == b'\n') {
			Some(i) => (rest.get(..i).unwrap_or_default(), i + 1),
			None => (rest, rest.len()),
		};
		self.cur += consumed;
		let start = res.iter().position(|&b| b != b'\r').unwrap_or(res.len());
		let end = res.iter().rposition(|&b| b != b'\r').map_or(start, |i| i + 1);
		Some(res.get(start..end).unwrap_or_default())
	}

	/// Matches a string as long as characters belong to the given character class.
	///
	/// The class syntax supports:
	/// - Individual characters: "abc"
	/// - Ranges: "a-z", "0-9", "A-Z"
	/// - Combinations: "a-zA-Z0-9_"
	/// - The '-' is special only when between two characters
	///
	/// Returns the matched slice if at least one character matches, `None` otherwise.
	///
	/// This implementation does:
	/// - only handle ASCII characters
	/// - parses the class string into sorted, merged ranges
	/// - uses binary search for O(log N) character lookups
	/// - matches greedily (as many characters as possible)
	///
	/// @param[in] class - character class string
	#[inline]
	pub fn string_of(&mut self, class: &str) -> Option<&'a [u8]> {
		let charset = CharSet::new(class);
		self.string_of_cs(&charset)
	}

	/// Matches a string as long as characters belong to the given character class.
	/// Returns the matched slice if at least one character matches, `None` otherwise.
	///
	/// This implementation does:
	/// - only handle ASCII characters
	/// - parses the class string into sorted, merged ranges
	/// - uses binary search for O(log N) character lookups
	/// - matches greedily (as many characters as possible)
	///
	/// @param[in] charset - character class
	pub fn string_of_cs(&mut self, charset: &CharSet) -> Option<&'a [u8]> {
		let start = self.cur;
		self.cur += self.remaining().iter().take_while(|&&b| charset.test(b)).count();
		if self.cur > start { Some(self.since(start)) } else { None }
	}

	/// Returns a string up to the given single delimiter or nothing.
	/// An optional escape character can be defined.
	///
	/// @param[in] delim - delimiter
	/// @param[in] esc - optional escape character
	pub fn string_until(&mut self, delim: u8, esc: Option<u8>) -> Option<&'a [u8]> {
		self.string_until_with(|b| b == delim, esc)
	}

	/// Returns a string up to the given delimiter or nothing.
	/// An optional escape character can be defined.
	///
	/// @param[in] class - delimiter character class string
	/// @param[in] esc - optional escape character
	#[inline]
	pub fn string_until_any(&mut self, class: &str, esc: Option<u8>) -> Option<&'a [u8]> {
		let charset = CharSet::new(class);
		self.string_until_cs(&charset, esc)
	}

	/// Returns a string up to the given delimiter or nothing.
	/// An optional escape character can be defined.
	///
	/// @param[in] charset - delimiter character class
	/// @param[in] esc - optional escape character
	pub fn string_until_cs(&mut self, charset: &CharSet, esc: Option<u8>) -> Option<&'a [u8]> {
		self.string_until_with(|b| charset.test(b), esc)
	}

	/// Returns a string up to the first byte matching `is_delim` that is not escaped, or nothing.
	///
	/// @param[in] is_delim - delimiter predicate
	/// @param[in] esc - optional escape character
	fn string_until_with(
		&mut self,
		is_delim: impl Fn(u8) -> bool,
		esc: Option<u8>,
	) -> Option<&'a [u8]> {
		let rest = self.remaining();
		let mut escaped = false;
		for (i, &b) in rest.iter().enumerate() {
			if escaped {
				escaped = false;
			} else if Some(b) == esc {
				escaped = true;
			} else if is_delim(b) {
				self.cur += i;
				return rest.get(..i);
			}
		}
		None
	}

	/// Returns a string up to the given single delimiter or end of input. Blanks are removed from
	/// both ends of the resulting string.
	///
	/// @param[in] delim - delimiter
	pub fn tsplit(&mut self, delim: u8) -> Option<&'a [u8]> {
		self.tsplit_with(|b| b == delim)
	}

	/// Returns a string up to the given delimiter or end of input. Blanks are removed from both
	/// ends of the resulting string.
	///
	/// @param[in] charset - delimiter character class
	pub fn tsplit_cs(&mut self, charset: &CharSet) -> Option<&'a [u8]> {
		self.tsplit_with(|b| charset.test(b))
	}

	/// Returns a string up to the first byte matching `is_delim` or end of input, consuming the
	/// delimiter. Blanks are removed from both ends of the resulting string.
	///
	/// @param[in] is_delim - delimiter predicate
	fn tsplit_with(&mut self, is_delim: impl Fn(u8) -> bool) -> Option<&'a [u8]> {
		self.blanks();
		if self.eoi() {
			return None;
		}
		let rest = self.remaining();
		let mut last = 0;
		let mut consumed = rest.len();
		for (i, &b) in rest.iter().enumerate() {
			match b {
				b' ' | b'\t' => { /* ignore */ }
				_ if is_delim(b) => {
					consumed = i + 1;
					break;
				}
				_ => last = i + 1,
			}
		}
		self.cur += consumed;
		rest.get(..last)
	}

	/// Matches a string starting with a character from the `first` class followed by characters
	/// the `other` character class.
	///
	/// The class syntax supports:
	/// - Individual characters: "abc"
	/// - Ranges: "a-z", "0-9", "A-Z"
	/// - Combinations: "a-zA-Z0-9_"
	/// - The '-' is special only when between two characters
	///
	/// Returns the matched slice if at least one character matches, `None` otherwise.
	///
	/// This implementation does:
	/// - only handle ASCII characters
	/// - parses the class string into sorted, merged ranges
	/// - uses binary search for O(log N) character lookups
	/// - matches greedily (as many characters as possible)
	///
	/// @param[in] first - character class string of the first character
	/// @param[in] others - character class string of the following characters
	pub fn id(&mut self, first: &str, others: &str) -> Option<&'a [u8]> {
		let first_cs = CharSet::new(first);
		let others_cs = CharSet::new(others);
		self.id_cs(&first_cs, &others_cs)
	}

	/// Matches a string starting with a character from the `first` class followed by characters
	/// the `other` character class.
	/// Returns the matched slice if at least one character matches, `None` otherwise.
	///
	/// This implementation does:
	/// - only handle ASCII characters
	/// - parses the class string into sorted, merged ranges
	/// - uses binary search for O(log N) character lookups
	/// - matches greedily (as many characters as possible)
	///
	/// @param[in] first - character class of the first character
	/// @param[in] others - character class of the following characters
	pub fn id_cs(&mut self, first: &CharSet, others: &CharSet) -> Option<&'a [u8]> {
		let start = self.cur;
		if !first.test(self.peek()?) {
			return None;
		}
		self.cur += 1;
		self.cur += self.remaining().iter().take_while(|&&b| others.test(b)).count();
		Some(self.since(start))
	}

	/// Find and return the longest matching symbol from the symbol map or nothing.
	///
	/// @param[in] symbols - symbol map
	pub fn sym<T: Clone>(&mut self, symbols: &SymbolMap<T>) -> Option<T> {
		let (matched_len, data) = symbols.find(self.remaining())?;
		self.cur += matched_len;
		Some(data)
	}

	/// Find and return the longest case-insensitive matching symbol from the symbol map or
	/// nothing. Only works on ASCII symbols.
	///
	/// @param[in] symbols - symbol map
	pub fn isym<T: Clone>(&mut self, symbols: &SymbolMap<T>) -> Option<T> {
		let (matched_len, data) = symbols.ifind(self.remaining())?;
		self.cur += matched_len;
		Some(data)
	}

	/// Parses an unsigned integer or nothing. Prevents number overflow.
	pub fn uint<T: Default + UnsignedInt + FromU8 + TryFrom<u32>>(&mut self) -> Option<T> {
		let stored = self.cur;
		if size_of::<T>() < 4 {
			// use at least u32 for parsing
			let res = self.uint::<u32>().and_then(|x| T::try_from(x).ok());
			if res.is_none() {
				self.cur = stored;
			}
			return res;
		}
		let mut res: T = Default::default();
		let digits = self.remaining().iter().take_while(|b| b.is_ascii_digit());
		let mut count = 0;
		for &b in digits {
			let ten = T::from_u8(10_u8);
			let digit = T::from_u8(b - b'0');
			res = res.checked_mul(&ten).and_then(|v| v.checked_add(&digit))?; // number overflow
			count += 1;
		}
		if count == 0 {
			return None; // missing digits
		}
		self.cur += count;
		Some(res)
	}

	/// Parses an unsigned integer or nothing. Prevents number overflow and out of range match.
	///
	/// @param[in] from - minimum value
	/// @param[in] to - maximum value
	#[inline]
	pub fn uint_in<T: Default + UnsignedInt + FromU8 + TryFrom<u32>>(
		&mut self,
		from: T,
		to: T,
	) -> Option<T> {
		let stored = self.cur;
		match self.uint::<T>() {
			Some(x) if (from..=to).contains(&x) => Some(x),
			_ => {
				self.cur = stored;
				None
			}
		}
	}

	/// Parses a signed integer or nothing. Prevents number overflow.
	pub fn int<T>(&mut self) -> Option<T>
	where
		T: Default + SignedInt + FromU8 + MapsUnsigned + TryFrom<T::Unsigned>,
		<T as MapsUnsigned>::Unsigned: Default + UnsignedInt + FromU8 + TryFrom<u32>,
	{
		let stored = self.cur;
		let sign = self.ch(b'-');
		// `try_from` refuses magnitudes beyond `T::MAX`, so the negation cannot overflow
		match self.uint::<<T as MapsUnsigned>::Unsigned>().and_then(|x| T::try_from(x).ok()) {
			Some(x) => Some(if sign { -x } else { x }),
			_ => {
				self.cur = stored;
				None
			}
		}
	}

	/// Parses an unsigned integer or nothing. Prevents number overflow and out of range match.
	///
	/// @param[in] from - minimum value
	/// @param[in] to - maximum value
	#[inline]
	pub fn int_in<T>(&mut self, from: T, to: T) -> Option<T>
	where
		T: Default + SignedInt + FromU8 + MapsUnsigned + TryFrom<T::Unsigned>,
		<T as MapsUnsigned>::Unsigned: Default + UnsignedInt + FromU8 + TryFrom<u32>,
	{
		let stored = self.cur;
		match self.int::<T>() {
			Some(x) if (from..=to).contains(&x) => Some(x),
			_ => {
				self.cur = stored;
				None
			}
		}
	}

	/// Scans a decimal number with optional sign and decimal point or nothing.
	fn scan_decimal(&mut self) -> Option<Digits> {
		let stored = self.cur;
		let negative = self.ch(b'-');
		let mut lead = 0_u64;
		let mut digits = 0_i64; // number of digits parsed
		let mut taken = 0_i64; // number of digits taken into `lead`
		let mut exact = true;
		let mut pos: Option<i64> = None; // decimal position
		let rest = self.remaining();
		let mut len = rest.len();
		for (i, &b) in rest.iter().enumerate() {
			match b {
				b'.' if pos.is_some() => {
					self.cur = stored;
					return None; // multiple dots
				}
				b'.' => pos = Some(digits),
				_ if b.is_ascii_digit() => {
					digits += 1;
					// later digits only count for the exponent
					match lead
						.checked_mul(10)
						.and_then(|v| v.checked_add(u64::from(b - b'0')))
						.filter(|_| taken == digits - 1)
					{
						Some(v) => {
							lead = v;
							taken = digits;
						}
						None => exact &= b == b'0',
					}
				}
				_ => {
					len = i;
					break;
				}
			}
		}
		if digits == 0 {
			self.cur = stored;
			return None; // missing digits
		}
		self.cur += len;
		Some(Digits { negative, lead, exp: pos.unwrap_or(digits) - taken, exact })
	}

	/// Returns the number in the input from `start` to the current position, correctly rounded to
	/// nearest with ties to even, or `None` and resets the position to `start` if it is not
	/// finite. Exact digits with an exact power of ten take one IEEE operation, which rounds
	/// correctly. Other numbers are converted by the standard library, whose syntax the scanned
	/// text follows.
	///
	/// @param[in] start - start position of the number
	/// @param[in] d - scanned digits
	/// @param[in] exp - exponent part
	fn finite_float<T: Float>(&mut self, start: usize, d: &Digits, exp: i32) -> Option<T> {
		let e = d.exp + i64::from(exp);
		let pow10 = usize::try_from(e.unsigned_abs()).ok().and_then(|i| T::POW10.get(i));
		let res = match pow10 {
			Some(&pow10) if d.exact && d.lead < T::EXACT_INT => {
				let v = T::from_u64(d.lead);
				let v = if e >= 0 { v * pow10 } else { v / pow10 };
				Some(if d.negative { -v } else { v })
			}
			_ => std::str::from_utf8(self.since(start))
				.ok()
				.and_then(|s| s.parse::<T>().ok())
				.filter(|v| v.is_finite()),
		};
		if res.is_none() {
			self.cur = start;
		}
		res
	}

	/// Parses a floating point number or nothing. The result is correctly rounded (to nearest,
	/// ties to even). Numbers beyond the finite range give nothing.
	pub fn float<T: Default + Float>(&mut self) -> Option<T> {
		let start = self.cur;
		let d = self.scan_decimal()?;
		self.finite_float(start, &d, 0)
	}

	/// Parses a floating point number with optional exponent notation or nothing. The result is
	/// correctly rounded (to nearest, ties to even). Numbers beyond the finite range and exponents
	/// outside the decimal exponent range of normal numbers give nothing.
	pub fn float_e<T: Default + Float>(&mut self) -> Option<T> {
		let start = self.cur;
		let d = self.scan_decimal()?;
		let mut exp = 0;
		// parse 'e'
		if self.ich(b'e') {
			// parse sign
			let sign: i32 = if self.ch(b'-') {
				-1
			} else {
				self.ch(b'+');
				1
			};
			// parse exponent
			match self.uint::<u32>().and_then(|e| i32::try_from(e).ok()).map(|e| sign * e) {
				Some(e) if (T::EXP_MIN..=T::EXP_MAX).contains(&e) => exp = e,
				_ => {
					self.cur = start;
					return None; // invalid exponent part
				}
			}
		}
		self.finite_float(start, &d, exp)
	}
}

#[cfg(test)]
// the expected values are written with the digits of the parsed input on purpose
#[allow(clippy::excessive_precision)]
mod tests {
	use super::*;
	use crate::testing::{Lcg, random_iterations};
	use std::ops::Sub;

	#[derive(Debug)]
	pub struct FloatDifferenceError<T> {
		pub expected: T,
		pub got: T,
		pub diff: T,
	}

	impl<T: Debug> std::fmt::Display for FloatDifferenceError<T> {
		fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
			write!(
				f,
				"Float difference exceeds tolerance: expected={:?}, got={:?}, diff={:?}",
				self.expected, self.got, self.diff
			)
		}
	}

	fn assert_floats_close<T>(
		expected: T,
		got: T,
		eps: T,
	) -> std::result::Result<(), FloatDifferenceError<T>>
	where
		T: Copy
			+ Neg<Output = T>
			+ Sub<Output = T>
			+ Mul<Output = T>
			+ PartialOrd
			+ From<f32>
			+ Debug,
	{
		let diff = if expected > got { expected - got } else { got - expected };
		let max_val = if expected > got { expected } else { got };
		let scaled_eps = if max_val >= T::from(0.0_f32) { max_val * eps } else { -max_val * eps };
		if diff > scaled_eps { Err(FloatDifferenceError { expected, got, diff }) } else { Ok(()) }
	}

	#[test]
	fn pos_info() {
		let input = "abc\n\r\nxyz\u{A9}\u{2705}\u{1F600}";
		let mut parse = Parser::new(input.as_bytes());
		assert_eq!(Pos::default(), parse.pos_info());
		assert!(parse.skip_n(3));
		assert!(parse.reset_to(0));
		assert_eq!(Pos::default(), parse.pos_info());
		assert!(parse.skip_n(3));
		assert_eq!(Pos { idx: 3, line: 0, row: 1, col: 4 }, parse.pos_info());
		assert!(parse.skip());
		assert_eq!(Pos { idx: 4, line: 5, row: 2, col: 1 }, parse.pos_info());
		assert!(parse.skip());
		assert_eq!(Pos { idx: 5, line: 5, row: 2, col: 1 }, parse.pos_info());
		assert!(parse.skip());
		assert_eq!(Pos { idx: 6, line: 6, row: 3, col: 1 }, parse.pos_info());
		assert!(parse.skip_n(3));
		assert_eq!(Pos { idx: 9, line: 6, row: 3, col: 4 }, parse.pos_info());
		// 2-byes UTF-8
		assert!(parse.skip_n(1));
		assert_eq!(Pos { idx: 10, line: 6, row: 3, col: 4 }, parse.pos_info());
		assert!(parse.skip_n(1));
		assert_eq!(Pos { idx: 11, line: 6, row: 3, col: 5 }, parse.pos_info());
		// 3-byes UTF-8
		assert!(parse.skip_n(1));
		assert_eq!(Pos { idx: 12, line: 6, row: 3, col: 5 }, parse.pos_info());
		assert!(parse.skip_n(1));
		assert_eq!(Pos { idx: 13, line: 6, row: 3, col: 5 }, parse.pos_info());
		assert!(parse.skip_n(1));
		assert_eq!(Pos { idx: 14, line: 6, row: 3, col: 6 }, parse.pos_info());
		// 4-byes UTF-8
		assert!(parse.skip_n(1));
		assert_eq!(Pos { idx: 15, line: 6, row: 3, col: 6 }, parse.pos_info());
		assert!(parse.skip_n(1));
		assert_eq!(Pos { idx: 16, line: 6, row: 3, col: 6 }, parse.pos_info());
		assert!(parse.skip_n(1));
		assert_eq!(Pos { idx: 17, line: 6, row: 3, col: 6 }, parse.pos_info());
		assert!(parse.skip_n(1));
		assert_eq!(Pos { idx: 18, line: 6, row: 3, col: 7 }, parse.pos_info());
	}

	#[test]
	fn reset_to_out_of_bounds() {
		let mut parse = Parser::new(b"abc");
		assert!(parse.reset_to(3));
		assert!(parse.eoi());
		assert!(!parse.reset_to(4));
		assert_eq!(3, parse.pos());
		assert_eq!(0, parse.rem());
		assert_eq!(None, parse.peek());
		assert!(!parse.lit("a"));
		assert!(parse.ilit(""));
		assert_eq!(b"", parse.rest());
	}

	#[test]
	fn skip_n() {
		let input = " \tabc";
		let mut parse = Parser::new(input.as_bytes());
		assert!(parse.skip_n(3));
		assert_eq!(3, parse.pos());
		assert!(!parse.skip_n(5));
		assert_eq!(5, parse.pos());
	}

	#[test]
	fn spaces() {
		let input = " \t\n\rabc";
		let mut parse = Parser::new(input.as_bytes());
		assert!(parse.spaces());
		assert_eq!(4, parse.pos());
		assert!(!parse.spaces());
	}

	#[test]
	fn blanks() {
		let input = " \tabc";
		let mut parse = Parser::new(input.as_bytes());
		assert!(parse.blanks());
		assert_eq!(2, parse.pos());
		assert!(!parse.blanks());
	}

	#[test]
	fn eol() {
		let input = "abc\r\nxyz\n";
		let mut parse = Parser::new(input.as_bytes());
		assert!(!parse.eol());
		assert!(parse.lit("abc"));
		assert!(parse.eol());
		assert!(!parse.eol());
		assert!(parse.lit("xyz"));
		assert!(parse.eol());
		assert!(!parse.eol());
	}

	#[test]
	fn ch() {
		let input = "abc";
		let mut parse = Parser::new(input.as_bytes());
		assert!(parse.ch(b'a'));
		assert_eq!(1, parse.pos());
		assert!(!parse.ch(b'c'));
		assert!(parse.ch(b'b'));
		assert!(parse.ch(b'c'));
		assert_eq!(3, parse.pos());
	}

	#[test]
	fn ich() {
		let input = "aBc";
		let mut parse = Parser::new(input.as_bytes());
		assert!(parse.ich(b'a'));
		assert_eq!(1, parse.pos());
		assert!(!parse.ich(b'c'));
		assert!(parse.ich(b'b'));
		assert!(parse.ich(b'c'));
		assert_eq!(3, parse.pos());
	}

	#[test]
	fn lit() {
		let input = "abc";
		let mut parse = Parser::new(input.as_bytes());
		assert!(parse.lit("ab"));
		assert_eq!(2, parse.pos());
		assert!(!parse.lit("cd"));
		assert!(parse.lit("c"));
		assert_eq!(3, parse.pos());
	}

	#[test]
	fn ilit() {
		let input = "aBc";
		let mut parse = Parser::new(input.as_bytes());
		assert!(parse.ilit("ab"));
		assert_eq!(2, parse.pos());
		assert!(!parse.ilit("cd"));
		assert!(parse.ilit("c"));
		assert_eq!(3, parse.pos());
	}

	#[test]
	fn line() {
		let input = "abc\n\r\nxyz";
		let mut parse = Parser::new(input.as_bytes());
		assert_eq!(Some("abc".as_bytes()), parse.line());
		assert_eq!(Some("".as_bytes()), parse.line());
		assert_eq!(Some("xyz".as_bytes()), parse.line());
		assert_eq!(None, parse.line());
	}

	#[test]
	fn string_of() {
		let input = "abcxyz";
		let mut parse = Parser::new(input.as_bytes());
		assert_eq!(Some("abcx".as_bytes()), parse.string_of("ab-x"));
		assert_eq!(None, parse.string_of("A-Z"));
		assert_eq!(Some("yz".as_bytes()), parse.string_of("A-Za-ca-z"));
	}

	#[test]
	fn string_until() {
		let input = "abc,x#,yz,";
		let mut parse = Parser::new(input.as_bytes());
		assert_eq!(Some("abc".as_bytes()), parse.string_until(b',', None));
		assert!(parse.ch(b','));
		assert_eq!(Some("x#,yz".as_bytes()), parse.string_until(b',', Some(b'#')));
		assert!(parse.ch(b','));
		assert_eq!(None, parse.string_until(b',', None));
	}

	#[test]
	fn string_until_any() {
		let input = "abc,x#,yz,";
		let mut parse = Parser::new(input.as_bytes());
		assert_eq!(Some("abc".as_bytes()), parse.string_until_any(",", None));
		assert!(parse.ch(b','));
		assert_eq!(Some("x#,yz".as_bytes()), parse.string_until_any(",", Some(b'#')));
		assert!(parse.ch(b','));
		parse.reset();
		assert_eq!(Some("abc,".as_bytes()), parse.string_until_any(",x", Some(b'c')));
		assert_eq!(Some("x#".as_bytes()), parse.string_until_any(",", None));
		assert_eq!(None, parse.string_until_any(";", None));
		assert!(parse.lit(",yz,"));
	}

	#[test]
	fn tsplit() {
		{
			let input = " \tabc ,xyz\t, 123";
			let mut parse = Parser::new(input.as_bytes());
			assert_eq!(Some("abc".as_bytes()), parse.tsplit(b','));
			assert_eq!(Some("xyz".as_bytes()), parse.tsplit(b','));
			assert_eq!(Some("123".as_bytes()), parse.tsplit(b','));
			assert_eq!(None, parse.tsplit(b','));
		}
		{
			let input = "\t abc,xyz,1 2\t3 ";
			let mut parse = Parser::new(input.as_bytes());
			assert_eq!(Some("abc".as_bytes()), parse.tsplit(b','));
			assert_eq!(Some("xyz".as_bytes()), parse.tsplit(b','));
			assert_eq!(Some("1 2\t3".as_bytes()), parse.tsplit(b','));
			assert_eq!(None, parse.tsplit(b','));
		}
	}

	#[test]
	fn tsplit_cs() {
		let sep = CharSet::new(",;");
		{
			let input = " \tabc ;xyz\t, 123";
			let mut parse = Parser::new(input.as_bytes());
			assert_eq!(Some("abc".as_bytes()), parse.tsplit_cs(&sep));
			assert_eq!(Some("xyz".as_bytes()), parse.tsplit_cs(&sep));
			assert_eq!(Some("123".as_bytes()), parse.tsplit_cs(&sep));
			assert_eq!(None, parse.tsplit(b','));
		}
		{
			let input = "\t abc,xyz;1 2\t3 ";
			let mut parse = Parser::new(input.as_bytes());
			assert_eq!(Some("abc".as_bytes()), parse.tsplit_cs(&sep));
			assert_eq!(Some("xyz".as_bytes()), parse.tsplit_cs(&sep));
			assert_eq!(Some("1 2\t3".as_bytes()), parse.tsplit_cs(&sep));
			assert_eq!(None, parse.tsplit(b','));
		}
	}

	#[test]
	fn id() {
		let input = "abcxyz";
		let mut parse = Parser::new(input.as_bytes());
		assert_eq!(Some("a".as_bytes()), parse.id("a-c", "x-z"));
		assert_eq!(None, parse.id("x-z", "a-c"));
		assert_eq!(Some("bcxyz".as_bytes()), parse.id("a-c", "a-z"));
		assert_eq!(None, parse.id("a-z", "a-z"));
	}

	#[test]
	fn sym() {
		let input = "some way to say hello";
		let mut parse = Parser::new(input.as_bytes());
		let syms = SymbolMap::from_iter([
			("some", 1_u32),
			("way", 2_u32),
			("to", 4_u32),
			("say", 8_u32),
			("hello", 16_u32),
		]);
		assert_eq!(Some(1_u32), parse.sym(&syms));
		assert!(parse.blank());
		assert_eq!(Some(2_u32), parse.sym(&syms));
		assert!(parse.blank());
		assert_eq!(Some(4_u32), parse.sym(&syms));
		assert!(parse.blank());
		assert_eq!(Some(8_u32), parse.sym(&syms));
		assert!(parse.blank());
		assert_eq!(Some(16_u32), parse.sym(&syms));
		assert!(parse.eoi());
	}

	#[test]
	fn isym() {
		let input = "sOmE waY To SAy hELLo";
		let mut parse = Parser::new(input.as_bytes());
		let syms = SymbolMap::from_iter([
			("some", 1_u32),
			("way", 2_u32),
			("to", 4_u32),
			("say", 8_u32),
			("hello", 16_u32),
		]);
		assert_eq!(Some(1_u32), parse.isym(&syms));
		assert!(parse.blank());
		assert_eq!(Some(2_u32), parse.isym(&syms));
		assert!(parse.blank());
		assert_eq!(Some(4_u32), parse.isym(&syms));
		assert!(parse.blank());
		assert_eq!(Some(8_u32), parse.isym(&syms));
		assert!(parse.blank());
		assert_eq!(Some(16_u32), parse.isym(&syms));
		assert!(parse.eoi());
	}

	#[test]
	fn uint() {
		let input = "123";
		let mut parse = Parser::new(input.as_bytes());
		assert_eq!(Some(123_u8), parse.uint::<u8>());
		parse.reset();
		assert_eq!(Some(123_u16), parse.uint::<u16>());
		parse.reset();
		assert_eq!(Some(123_u32), parse.uint::<u32>());
		parse.reset();
		assert_eq!(Some(123_u64), parse.uint::<u64>());
		parse.reset();
		assert_eq!(Some(123_u128), parse.uint::<u128>());
		parse.reset();
		assert_eq!(Some(123_usize), parse.uint::<usize>());
	}

	#[test]
	fn int() {
		let input = "-123";
		let mut parse = Parser::new(input.as_bytes());
		assert_eq!(Some(-123_i8), parse.int::<i8>());
		parse.reset();
		assert_eq!(Some(-123_i16), parse.int::<i16>());
		parse.reset();
		assert_eq!(Some(-123_i32), parse.int::<i32>());
		parse.reset();
		assert_eq!(Some(-123_i64), parse.int::<i64>());
		parse.reset();
		assert_eq!(Some(-123_i128), parse.int::<i128>());
		parse.reset();
		assert_eq!(Some(-123_isize), parse.int::<isize>());
	}

	#[test]
	fn float_f32() {
		let eps = 0.000001_f32;
		let input = "0,-0,1,-1,123,123.45,-123.45,.5,6548961536897.1688,-6548961536897.1688";
		let mut parse = Parser::new(input.as_bytes());
		assert_floats_close(0_f32, parse.float::<f32>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(0_f32, parse.float::<f32>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(1_f32, parse.float::<f32>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(-1_f32, parse.float::<f32>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(123_f32, parse.float::<f32>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(123.45_f32, parse.float::<f32>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(-123.45_f32, parse.float::<f32>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(0.5_f32, parse.float::<f32>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(6548961536897.1688_f32, parse.float::<f32>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(-6548961536897.1688_f32, parse.float::<f32>().unwrap(), eps).unwrap();
	}

	#[test]
	fn float_f64() {
		let eps = 0.000001_f64;
		let input = "0,-0,1,-1,123,123.45,-123.45,.5,6548961536897.1688,-6548961536897.1688";
		let mut parse = Parser::new(input.as_bytes());
		assert_floats_close(0_f64, parse.float::<f64>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(0_f64, parse.float::<f64>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(1_f64, parse.float::<f64>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(-1_f64, parse.float::<f64>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(123_f64, parse.float::<f64>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(123.45_f64, parse.float::<f64>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(-123.45_f64, parse.float::<f64>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(0.5_f64, parse.float::<f64>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(6548961536897.1688_f64, parse.float::<f64>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(-6548961536897.1688_f64, parse.float::<f64>().unwrap(), eps).unwrap();
		let input = "123";
		parse = Parser::new(input.as_bytes());
		assert_floats_close(123_f64, parse.float::<f64>().unwrap(), eps).unwrap();
	}

	/// Parses `input` completely with `float_e()` and returns the bits of the result.
	fn bits_e<T: Float + Into<f64>>(input: &str) -> Option<u64> {
		let mut parse = Parser::new(input.as_bytes());
		let res = parse.float_e::<T>()?;
		assert_eq!(parse.rem(), 0, "{input}");
		Some(res.into().to_bits())
	}

	/// Returns the bits of the standard library result for comparison.
	fn std_bits<T: std::str::FromStr + Into<f64>>(input: &str) -> Option<u64> {
		input.parse::<T>().ok().map(|v| v.into().to_bits())
	}

	#[test]
	fn float_correctly_rounded() {
		let cases = [
			"101.46",
			"0.1",
			"0.2",
			"0.3",
			"-0.3",
			"147.84",
			"6.305",
			"15.794",
			"123.23e-10",
			"123.23E+10",
			"0.30000000000000004",
			"1.7976931348623157e308",
			"2.2250738585072014e-307",
			"22.250738585072011e-307",
			"4.9406564584124654e-307",
			"1e-307",
			"1e308",
			"123456789012345678901234567890",
			// 2^53 + 1 and 2^53 + 3: ties to even
			"9007199254740993",
			"9007199254740995",
			"9007199254740993.0000000000000000000001",
			// ties
			"4503599627370496.5",
			"4503599627370497.5",
			"4503599627370497.4999999",
			"0.4503599627370497500",
			// halfway between 1 and the next number, below and above
			"1.00000000000000011102230246251565404236316680908203125",
			"1.00000000000000011102230246251565404236316680908203124",
			"1.00000000000000011102230246251565404236316680908203126",
			"0.000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000049406564584124654",
			"0.0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000002470328229206232720882778",
			"0.0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000002470328229206232720882779",
		];
		for c in cases {
			assert_eq!(bits_e::<f64>(c), std_bits::<f64>(c), "f64 {c}");
		}
		let cases = [
			"101.46",
			"0.1",
			"16777217",
			"16777219",
			"3.4028234e38",
			"1.17549435e-37",
			"1.00000005960464477539062499",
			"1.00000005960464477539062501",
			"1.000000059604644775390625",
		];
		for c in cases {
			assert_eq!(bits_e::<f32>(c), std_bits::<f32>(c), "f32 {c}");
		}
		assert_eq!(bits_e::<f64>("101.46"), Some(101.46_f64.to_bits()));
		// the midpoint between the largest number and 2^1024 rounds to even, which overflows
		let max = "179769313486231570814527423731704356798070567525844996598917476803157260780028538760589558632766878171540458953514382464234321326889464182768467546703537516986049910576551282076245490090389328944075868508455133942304583236903222948165808559332123348274797826204144723168738177180919299881250404026184124858368";
		let mid = "179769313486231580793728971405303415079934132710037826936173778980444968292764750946649017977587207096330286416692887910946555547851940402630657488671505820681908902000708383676273854845817711531764475730270069855571366959622842914819860834936475292719074168444365510704342711559699508093042880177904174497792";
		let below = "179769313486231580793728971405303415079934132710037826936173778980444968292764750946649017977587207096330286416692887910946555547851940402630657488671505820681908902000708383676273854845817711531764475730270069855571366959622842914819860834936475292719074168444365510704342711559699508093042880177904174497791";
		assert_eq!(bits_e::<f64>(max), Some(f64::MAX.to_bits()));
		assert_eq!(bits_e::<f64>(below), Some(f64::MAX.to_bits()));
		assert_eq!(bits_e::<f64>(mid), None);
		assert_eq!(Parser::new(b"1e309").float_e::<f64>(), None);
		assert_eq!(Parser::new(b"9.9e308").float_e::<f64>(), None);
		// signed zero
		assert!(Parser::new(b"-0.0").float::<f64>().unwrap().is_sign_negative());
	}

	#[test]
	fn float_random_against_std() {
		let mut rng = Lcg::new(0x2545_F491_4F6C_DD1D);
		let digits = |rng: &mut Lcg| -> String {
			let len = rng.below(25);
			(0..len).map(|_| char::from(b'0' + rng.byte() % 10)).collect()
		};
		for _ in 0..random_iterations(20_000) {
			let int = digits(&mut rng);
			let frac = digits(&mut rng);
			let mut text = match (int.is_empty(), frac.is_empty()) {
				(true, true) => "0".to_owned(),
				(_, true) => int,
				_ => format!("{int}.{frac}"),
			};
			if rng.below(2) == 0 {
				text = format!("{text}e{}", rng.below(600) as i64 - 300);
			}
			let finite = |b: &u64| f64::from_bits(*b).is_finite();
			assert_eq!(bits_e::<f64>(&text), std_bits::<f64>(&text).filter(finite), "f64 {text}");
			if rng.below(4) == 0 {
				let mantissa = text.split('e').next().unwrap_or("0");
				let text = format!("{mantissa}e{}", rng.below(70) as i64 - 35);
				assert_eq!(
					bits_e::<f32>(&text),
					std_bits::<f32>(&text).filter(finite),
					"f32 {text}"
				);
			}
		}
	}

	#[test]
	fn random_input_never_panics() {
		let mut rng = Lcg::new(0x5EED);
		let alphabet = b"0123456789.-+eE \t\r\n,;#abcXYZ\xC3\xA9\xE2\x86\x92\xF0\x9F\x98\x80\xFF";
		let syms = SymbolMap::from_iter([("ab", 1), ("abc", 2), ("\u{2192}", 3), ("-", 4)]);
		let charset = CharSet::new("a-c0-9");
		for _ in 0..random_iterations(20_000) {
			let len = rng.below(24);
			let input: Vec<u8> = (0..len).map(|_| *rng.pick(alphabet).unwrap_or(&b'0')).collect();
			let mut parse = Parser::new(&input);
			for _ in 0..16 {
				let before = parse.pos();
				let consumed = match rng.below(24) {
					0 => parse.float_e::<f64>().is_some(),
					1 => parse.float::<f32>().is_some(),
					2 => parse.int::<i8>().is_some(),
					3 => parse.uint::<u64>().is_some(),
					4 => parse.int_in::<i64>(-5, 5).is_some(),
					5 => parse.uint_in::<u16>(1, 300).is_some(),
					6 => parse.line().is_some(),
					7 => parse.tsplit(b',').is_some(),
					8 => parse.tsplit_cs(&charset).is_some(),
					9 => parse.string_until(b';', Some(b'#')).is_some(),
					10 => parse.string_until_cs(&charset, None).is_some(),
					11 => parse.string_of_cs(&charset).is_some(),
					12 => parse.id_cs(&charset, &charset).is_some(),
					13 => parse.sym(&syms).is_some(),
					14 => parse.isym(&syms).is_some(),
					15 => parse.ilit("ABC"),
					16 => parse.lit("\u{2192}"),
					17 => parse.eol(),
					18 => parse.spaces(),
					19 => parse.skip_n(rng.below(4) as usize),
					20 => parse.skip_bom(),
					21 => parse.pop().is_some(),
					22 => parse.reset_to(rng.below(30) as usize),
					_ => !parse.rest().is_empty(),
				};
				assert!(parse.pos() <= input.len());
				assert_eq!(parse.rem(), input.len() - parse.pos());
				if !consumed {
					assert!(parse.pos() == before || parse.eoi(), "{input:?}");
				}
				let info = parse.pos_info();
				assert!(info.idx == parse.pos() && info.line <= input.len(), "{input:?}");
			}
		}
	}

	#[test]
	fn float_long_digit_runs() {
		// values far beyond the range end without big integer arithmetic on all digits
		let tiny = format!("0.{}1", "0".repeat(100_000));
		assert_eq!(Parser::new(tiny.as_bytes()).float::<f64>(), Some(0.0));
		let huge = format!("1{}", "0".repeat(100_000));
		assert_eq!(Parser::new(huge.as_bytes()).float::<f64>(), None);
		// more significant digits than kept: a non-zero digit far behind breaks the tie
		let long = format!("9007199254740993.{}1", "0".repeat(2000));
		let mut parse = Parser::new(long.as_bytes());
		assert_eq!(parse.float::<f64>(), Some(9007199254740994.0));
		// out of range exponents are still rejected
		assert_eq!(Parser::new(b"2.2250738585072014e-308").float_e::<f64>(), None);
		let tie =
			format!("1.00000000000000011102230246251565404236316680908203125{}1", "0".repeat(2000));
		assert_eq!(bits_e::<f64>(&tie), std_bits::<f64>(&tie));
	}

	#[test]
	fn float_e_f32() {
		let eps = 0.000001_f32;
		let input = "0,-0,1,-1,123,123.45,-123.45,.5,6548961536897.1688,-6548961536897.1688,123.23e10,123.23e-10,123.23E+10,123.23E-10";
		let mut parse = Parser::new(input.as_bytes());
		assert_floats_close(0_f32, parse.float_e::<f32>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(0_f32, parse.float_e::<f32>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(1_f32, parse.float_e::<f32>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(-1_f32, parse.float_e::<f32>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(123_f32, parse.float_e::<f32>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(123.45_f32, parse.float_e::<f32>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(-123.45_f32, parse.float_e::<f32>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(0.5_f32, parse.float_e::<f32>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(6548961536897.1688_f32, parse.float_e::<f32>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(-6548961536897.1688_f32, parse.float_e::<f32>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(123.23e10_f32, parse.float_e::<f32>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(123.23e-10_f32, parse.float_e::<f32>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(123.23e10_f32, parse.float_e::<f32>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(123.23e-10_f32, parse.float_e::<f32>().unwrap(), eps).unwrap();
	}

	#[test]
	fn float_e_f64() {
		let eps = 0.000001_f64;
		let input = "0,-0,1,-1,123,123.45,-123.45,.5,6548961536897.1688,-6548961536897.1688,123.23e10,123.23e-10,123.23E+10,123.23E-10";
		let mut parse = Parser::new(input.as_bytes());
		assert_floats_close(0_f64, parse.float_e::<f64>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(0_f64, parse.float_e::<f64>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(1_f64, parse.float_e::<f64>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(-1_f64, parse.float_e::<f64>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(123_f64, parse.float_e::<f64>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(123.45_f64, parse.float_e::<f64>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(-123.45_f64, parse.float_e::<f64>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(0.5_f64, parse.float_e::<f64>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(6548961536897.1688_f64, parse.float_e::<f64>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(-6548961536897.1688_f64, parse.float_e::<f64>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(123.23e10_f64, parse.float_e::<f64>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(123.23e-10_f64, parse.float_e::<f64>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(123.23e10_f64, parse.float_e::<f64>().unwrap(), eps).unwrap();
		assert!(parse.ch(b','));
		assert_floats_close(123.23e-10_f64, parse.float_e::<f64>().unwrap(), eps).unwrap();
		let input = "123";
		parse = Parser::new(input.as_bytes());
		assert_floats_close(123_f64, parse.float_e::<f64>().unwrap(), eps).unwrap();
	}

	#[test]
	fn skip_bom_invalid() {
		let input = [0xEF_u8, 0xBB, 0x00];
		let mut parse = Parser::new(&input);
		assert!(!parse.skip_bom());
		assert_eq!(0, parse.pos());
	}

	#[test]
	fn lit_invalid() {
		let input = "ab";
		let mut parse = Parser::new(input.as_bytes());
		assert!(!parse.lit("abc"));
		assert!(!parse.lit("AB"));
		assert_eq!(0, parse.pos());
	}

	#[test]
	fn string_until_invalid() {
		let input = "abc#,";
		let mut parse = Parser::new(input.as_bytes());
		// escaped delimiter only
		assert_eq!(None, parse.string_until(b',', Some(b'#')));
		assert_eq!(0, parse.pos());
	}

	#[test]
	fn tsplit_invalid() {
		let input = "a,,b, ";
		let mut parse = Parser::new(input.as_bytes());
		assert_eq!(Some("a".as_bytes()), parse.tsplit(b','));
		assert_eq!(Some("".as_bytes()), parse.tsplit(b','));
		assert_eq!(Some("b".as_bytes()), parse.tsplit(b','));
		assert_eq!(None, parse.tsplit(b','));
	}

	#[test]
	fn id_invalid() {
		let input = "1abc";
		let mut parse = Parser::new(input.as_bytes());
		assert_eq!(None, parse.id("a-z", "a-z0-9"));
		assert_eq!(0, parse.pos());
	}

	#[test]
	fn float_e_invalid() {
		for input in
			["", "-", ".", "-.", "+1", "1.2.3", "e5", "1e", "1e+", "1e-", "1ex", "1e+-5", "1e--5"]
		{
			let mut parse = Parser::new(input.as_bytes());
			assert_eq!(None, parse.float_e::<f64>(), "{input}");
			assert_eq!(0, parse.pos(), "{input}");
		}
		// overflow
		let digits = format!("1{}", "0".repeat(400));
		for input in ["1e309", "9e308", "1e4294967296", digits.as_str()] {
			let mut parse = Parser::new(input.as_bytes());
			assert_eq!(None, parse.float_e::<f64>(), "{input}");
			assert_eq!(0, parse.pos(), "{input}");
		}
		// the number ends before trailing characters
		let mut parse = Parser::new("1e5.5".as_bytes());
		assert_eq!(Some(1e5_f64), parse.float_e::<f64>());
		assert_eq!(3, parse.pos());
	}

	#[test]
	fn float_e_mantissa_overflow() {
		let eps = 0.000001_f64;
		// fraction digits beyond the mantissa are dropped
		let mut parse = Parser::new("0.12345678901234567890123,".as_bytes());
		assert_floats_close(0.12345678901234567890123_f64, parse.float_e::<f64>().unwrap(), eps)
			.unwrap();
		assert_eq!(25, parse.pos());
		// integer digits beyond the mantissa scale the result
		let mut parse = Parser::new("12345678901234567890123".as_bytes());
		assert_floats_close(12345678901234567890123_f64, parse.float_e::<f64>().unwrap(), eps)
			.unwrap();
		assert!(parse.eoi());
	}
}
