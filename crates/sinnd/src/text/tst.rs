//! # Ternary search tree implementation.
//!
//! - **Author:** Daniel Starke
//! - **Copyright:** Copyright 2026 Daniel Starke
//! - **Date:** 2026-02-16
//! - **Version:** 2026-11-28

#[derive(Clone)]
struct TstNode<T> {
	/// Byte value stored in this node
	value: u8,
	/// Data stored at this node if it is a terminal
	data: Option<T>,
	/// Left child (bytes < value)
	left: Option<Box<TstNode<T>>>,
	/// Middle child (next byte)
	middle: Option<Box<TstNode<T>>>,
	/// Right child (bytes > value)
	right: Option<Box<TstNode<T>>>,
}

impl<T> TstNode<T> {
	fn new(value: u8) -> Self {
		TstNode { value, data: None, left: None, middle: None, right: None }
	}
}

/// Returns (length, data) of the longest match. Bytes are compared after applying `fold`.
///
/// @param[in] root - root node
/// @param[in] bytes - input to match
/// @param[in] fold - byte mapping applied to both sides before comparing
fn find_with<T: Clone>(
	root: Option<&TstNode<T>>,
	bytes: &[u8],
	fold: impl Fn(u8) -> u8,
) -> Option<(usize, T)> {
	let mut res = None;
	let mut node = root;
	let mut index = 0;
	while let (Some(n), Some(&b)) = (node, bytes.get(index)) {
		let b = fold(b);
		let v = fold(n.value);
		if b < v {
			node = n.left.as_deref();
		} else if b > v {
			node = n.right.as_deref();
		} else {
			index += 1;
			if let Some(d) = &n.data {
				res = Some((index, d.clone()));
			}
			node = n.middle.as_deref();
		}
	}
	res
}

/// Symbol table.
///
/// Complexity: O(log(n) + k) where n is number of strings, k is string length
#[derive(Clone)]
pub struct SymbolMap<T> {
	root: Option<Box<TstNode<T>>>,
}

impl<T: Clone> SymbolMap<T> {
	/// Create a new empty symbol map
	pub fn new() -> Self {
		SymbolMap { root: None }
	}

	/// Add a symbol to the map. An existing value of the same symbol is replaced.
	///
	/// @param[in] symbol - symbol name
	/// @param[in] value - associated value
	pub fn add(&mut self, symbol: &str, value: T) {
		let mut slot = &mut self.root;
		let mut bytes = symbol.as_bytes().iter().peekable();
		while let Some(&b) = bytes.peek() {
			let node = slot.get_or_insert_with(|| Box::new(TstNode::new(*b)));
			if *b < node.value {
				slot = &mut node.left;
			} else if *b > node.value {
				slot = &mut node.right;
			} else {
				bytes.next();
				if bytes.peek().is_none() {
					// terminal - store data here, middle child is unaffected
					node.data = Some(value);
					return;
				}
				slot = &mut node.middle;
			}
		}
	}

	/// Returns (length, data) of longest match ASCII case-sensitive.
	///
	/// @param[in] bytes - input to match
	#[inline]
	pub fn find(&self, bytes: &[u8]) -> Option<(usize, T)> {
		find_with(self.root.as_deref(), bytes, |b| b)
	}

	/// Returns (length, data) of longest match ASCII case-insensitive.
	///
	/// @param[in] bytes - input to match
	#[inline]
	pub fn ifind(&self, bytes: &[u8]) -> Option<(usize, T)> {
		find_with(self.root.as_deref(), bytes, |b| b.to_ascii_lowercase())
	}

	/// Returns the data of `bytes` if it is a stored symbol as a whole, compared ASCII
	/// case-sensitive.
	///
	/// @param[in] bytes - symbol to look up
	pub fn get(&self, bytes: &[u8]) -> Option<T> {
		self.find(bytes).filter(|(len, _)| *len == bytes.len()).map(|(_, data)| data)
	}

	/// Returns (length, data) of every stored symbol that is a prefix of `bytes`, compared ASCII
	/// case-insensitive, longest match first.
	///
	/// @param[in] bytes - input to match
	pub fn ifind_all(&self, bytes: &[u8]) -> Vec<(usize, T)> {
		let mut res = Vec::new();
		let mut node = self.root.as_deref();
		let mut index = 0;
		while let (Some(n), Some(b)) = (node, bytes.get(index)) {
			let b = b.to_ascii_lowercase();
			let v = n.value.to_ascii_lowercase();
			if b < v {
				node = n.left.as_deref();
			} else if b > v {
				node = n.right.as_deref();
			} else {
				index += 1;
				if let Some(d) = &n.data {
					res.push((index, d.clone()));
				}
				node = n.middle.as_deref();
			}
		}
		res.reverse();
		res
	}
}

impl<T: Clone> Default for SymbolMap<T> {
	fn default() -> Self {
		Self::new()
	}
}

impl<'s, T: Clone> FromIterator<(&'s str, T)> for SymbolMap<T> {
	/// Build from symbol names and their values.
	fn from_iter<I: IntoIterator<Item = (&'s str, T)>>(iter: I) -> Self {
		let mut map = SymbolMap::new();
		for (symbol, value) in iter {
			map.add(symbol, value);
		}
		map
	}
}

#[macro_export]
macro_rules! symbol_map {
	() => {
		$crate::text::tst::SymbolMap::new()
	};
	( $( $key:expr => $val:expr ),+ $(,)? ) => {
		{
			let mut map = $crate::text::tst::SymbolMap::new();
			$(
				map.add($key, $val);
			)+
			map
		}
	};
}

#[cfg(test)]
mod tests {
	use super::*;

	fn map() -> SymbolMap<u32> {
		SymbolMap::from_iter([("XAU", 1), ("XAUT", 2), ("X", 3), ("USDT", 4)])
	}

	#[test]
	fn find_longest() {
		assert_eq!(map().find(b"XAUTUSDT"), Some((4, 2)));
		assert_eq!(map().find(b"XAUUSDT"), Some((3, 1)));
		assert_eq!(map().find(b"XA"), Some((1, 3)));
		assert_eq!(map().find(b"xau"), None);
		assert_eq!(map().find(b""), None);
		assert_eq!(map().find(b"US"), None);
	}

	#[test]
	fn ifind_longest() {
		assert_eq!(map().ifind(b"xautusdt"), Some((4, 2)));
		assert_eq!(map().ifind(b"usdt"), Some((4, 4)));
		assert_eq!(map().ifind(b"btc"), None);
	}

	#[test]
	fn get_whole_symbol() {
		assert_eq!(map().get(b"XAU"), Some(1));
		assert_eq!(map().get(b"XAUX"), None);
		assert_eq!(map().get(b"XA"), None);
		assert_eq!(map().get(b""), None);
	}

	#[test]
	fn add_replaces_and_ignores_empty() {
		let mut map = map();
		map.add("XAU", 7);
		map.add("", 9);
		assert_eq!(map.get(b"XAU"), Some(7));
		assert_eq!(map.get(b"XAUT"), Some(2));
		assert_eq!(map.find(b""), None);
	}

	#[test]
	fn non_ascii_symbols() {
		let map = SymbolMap::from_iter([("→", 1), ("->", 2), ("≤", 3)]);
		assert_eq!(map.find("→x".as_bytes()), Some((3, 1)));
		assert_eq!(map.find("≤".as_bytes()), Some((3, 3)));
		assert_eq!(map.find("≥".as_bytes()), None);
	}

	#[test]
	fn macro_builds_map() {
		let map: SymbolMap<u32> = crate::symbol_map!("a" => 1, "ab" => 2);
		assert_eq!(map.find(b"abc"), Some((2, 2)));
		let empty: SymbolMap<u32> = crate::symbol_map!();
		assert_eq!(empty.find(b"a"), None);
	}

	#[test]
	fn ifind_all_longest_first() {
		assert_eq!(map().ifind_all(b"xautusdt"), vec![(4, 2), (3, 1), (1, 3)]);
		assert_eq!(map().ifind_all(b"XAUUSDT"), vec![(3, 1), (1, 3)]);
		assert_eq!(map().ifind_all(b"XA"), vec![(1, 3)]);
	}

	#[test]
	fn ifind_all_none() {
		assert!(map().ifind_all(b"").is_empty());
		assert!(map().ifind_all(b"BTC").is_empty());
		assert!(SymbolMap::<u32>::new().ifind_all(b"XAU").is_empty());
	}
}
