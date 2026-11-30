//! # Character set helper for fast character categorization.
//!
//! - **Author:** Daniel Starke
//! - **Copyright:** Copyright 2026 Daniel Starke
//! - **Date:** 2026-02-16
//! - **Version:** 2026-11-30

use crate::sort::sort_by_key;
use std::cmp::Ordering;

/// A character range (inclusive on both ends).
#[derive(Debug, Clone, Copy)]
struct CharRange {
	first: u8,
	last: u8,
}

impl CharRange {
	const fn new(first: u8, last: u8) -> Self {
		CharRange { first, last }
	}
}

/// Character set built from a string definition (e.g., "a-zA-Z0-9").
#[derive(Debug, Clone)]
pub struct CharSet {
	ranges: Vec<CharRange>,
}

impl CharSet {
	/// Parse a character class string into a set of ranges.
	/// Syntax: "a-zA-Z0-9" creates ranges a-z, A-Z, and 0-9
	/// Individual characters and ranges can be mixed.
	/// The '-' character is special only when between two characters.
	/// A range with its ends swapped (e.g. "z-a") is taken as written in the right order.
	///
	/// @param[in] class - character class string
	pub fn new(class: &str) -> Self {
		let mut ranges = Vec::new();
		let mut bytes = class.as_bytes();
		loop {
			match bytes {
				[start, b'-', end, rest @ ..] => {
					ranges.push(CharRange::new(*start.min(end), *start.max(end)));
					bytes = rest;
				}
				[ch, rest @ ..] => {
					ranges.push(CharRange::new(*ch, *ch));
					bytes = rest;
				}
				[] => break,
			}
		}
		// sort and merge overlapping/adjacent ranges for efficiency
		sort_by_key(&mut ranges, |r| r.first);
		CharSet { ranges: Self::merge_ranges(ranges) }
	}

	/// Merge overlapping or adjacent ranges. Assumes that `ranges` is sorted.
	///
	/// @param[in] ranges - sorted character ranges
	fn merge_ranges(ranges: Vec<CharRange>) -> Vec<CharRange> {
		let mut merged: Vec<CharRange> = Vec::with_capacity(ranges.len());
		for range in ranges {
			match merged.last_mut() {
				// ranges overlap or are adjacent: extend current range
				Some(current) if range.first <= current.last.saturating_add(1) => {
					current.last = current.last.max(range.last);
				}
				_ => merged.push(range),
			}
		}
		merged
	}

	/// Test if a character is in this set.
	/// Uses binary search for O(log N) lookup.
	///
	/// @param[in] ch - character to test
	pub fn test(&self, ch: u8) -> bool {
		// binary search for the range that might contain `ch`
		self.ranges
			.binary_search_by(|range| {
				if ch < range.first {
					Ordering::Greater
				} else if ch > range.last {
					Ordering::Less
				} else {
					Ordering::Equal
				}
			})
			.is_ok()
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn ranges_and_single_characters() {
		let set = CharSet::new("a-zA-Z0-9_");
		for b in b"azAZ09_m" {
			assert!(set.test(*b), "{}", *b as char);
		}
		for b in b"-.@[`{ \x00\xFF" {
			assert!(!set.test(*b), "{}", *b);
		}
	}

	#[test]
	fn dash_is_literal_at_the_ends() {
		let set = CharSet::new("-a-c-");
		assert!(set.test(b'-'));
		assert!(set.test(b'b'));
		assert!(!set.test(b'd'));
		let set = CharSet::new("a-");
		assert!(set.test(b'a'));
		assert!(set.test(b'-'));
	}

	#[test]
	fn swapped_and_overlapping_ranges() {
		let set = CharSet::new("z-ab-ex");
		assert!(set.test(b'a'));
		assert!(set.test(b'z'));
		assert_eq!(set.ranges.len(), 1);
		let set = CharSet::new("a-cd-f");
		assert_eq!(set.ranges.len(), 1);
		assert!(set.test(b'f'));
	}

	#[test]
	fn empty_set() {
		let set = CharSet::new("");
		assert!(!set.test(b'a'));
	}
}
