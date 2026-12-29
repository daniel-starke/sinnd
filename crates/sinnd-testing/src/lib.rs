//! Test support of the workspace, used only as a dev-dependency: a small deterministic random
//! number generator and [`for_each_case`], which runs the cases of a random input test on all
//! cores. Every case has its own generator derived from the test's seed and the case number, so
//! a case is the same for every thread count and can be rerun alone. [`map_on_all_cores`] spreads
//! a fixed list of test inputs over the cores and keeps the order of the results.
//!
//! Environment variables (read only here, never by the libraries):
//! - `RANDOM_ITERATIONS`: the number of cases of every random test ([`random_iterations`]).
//! - `RANDOM_CASE=<n>`: runs only case `n` (printed when a case fails).
//! - `RANDOM_THREADS=<n>`: the number of worker threads (default: all cores).

#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

/// Linear congruential generator with the constants of Knuth's MMIX. Deterministic on every
/// platform, good enough to generate test input.
#[derive(Debug, Clone)]
pub struct Lcg {
	state: u64,
}

impl Lcg {
	pub fn new(seed: u64) -> Self {
		Lcg { state: seed }
	}

	/// The generator of case `case` of a test with `seed`: SplitMix64 of both, so neighboring
	/// cases get unrelated sequences.
	pub fn for_case(seed: u64, case: u64) -> Self {
		let mut z = seed ^ case.wrapping_add(1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
		z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
		z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
		Lcg::new(z ^ (z >> 31))
	}

	/// Returns 31 random bits.
	pub fn bits(&mut self) -> u64 {
		self.state = self.state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
		self.state >> 33
	}

	/// Returns a number in `0..bound`, or 0 for a bound of 0.
	pub fn below(&mut self, bound: u64) -> u64 {
		self.bits().checked_rem(bound).unwrap_or(0)
	}

	/// Returns an index in `0..bound`, or 0 for a bound of 0.
	pub fn index(&mut self, bound: usize) -> usize {
		usize::try_from(self.below(u64::try_from(bound).unwrap_or(u64::MAX))).unwrap_or(0)
	}

	/// Returns a random byte.
	pub fn byte(&mut self) -> u8 {
		u8::try_from(self.below(256)).unwrap_or(0)
	}

	/// Returns one element of `items`, or `None` if it is empty.
	pub fn pick<'t, T>(&mut self, items: &'t [T]) -> Option<&'t T> {
		items.get(self.index(items.len()))
	}
}

/// The number of cases of a random input test: `RANDOM_ITERATIONS` if set, else `default`.
pub fn random_iterations(default: u64) -> u64 {
	variable("RANDOM_ITERATIONS").unwrap_or(default)
}

fn variable(name: &str) -> Option<u64> {
	std::env::var(name).ok().and_then(|value| value.parse().ok())
}

fn cores() -> usize {
	std::thread::available_parallelism().map_or(1, |count| count.get())
}

/// Reports the case of a panicking worker and stops the others.
struct CaseGuard<'f> {
	case: u64,
	failed: &'f AtomicBool,
}

impl Drop for CaseGuard<'_> {
	fn drop(&mut self) {
		if std::thread::panicking() {
			self.failed.store(true, Ordering::Relaxed);
			eprintln!("failing case: RANDOM_CASE={}", self.case);
		}
	}
}

/// Runs the cases `0..cases` of a random test on all cores, each with [`Lcg::for_case`] of
/// `seed`. A failing case prints `RANDOM_CASE=<n>`, which reruns only that case; the other
/// workers stop after their current case.
pub fn for_each_case(seed: u64, cases: u64, run: impl Fn(u64, &mut Lcg) + Sync) {
	if let Some(case) = variable("RANDOM_CASE") {
		run(case, &mut Lcg::for_case(seed, case));
		return;
	}
	let threads = variable("RANDOM_THREADS").unwrap_or(cores() as u64).clamp(1, cases.max(1));
	let next = AtomicU64::new(0);
	let failed = AtomicBool::new(false);
	std::thread::scope(|scope| {
		for _ in 0..threads {
			scope.spawn(|| {
				while !failed.load(Ordering::Relaxed) {
					let case = next.fetch_add(1, Ordering::Relaxed);
					if case >= cases {
						break;
					}
					let _guard = CaseGuard { case, failed: &failed };
					run(case, &mut Lcg::for_case(seed, case));
				}
			});
		}
	});
}

/// Applies `run` to every item on all cores and returns the results in the order of the items, so
/// a test that reports them does not depend on the threads.
pub fn map_on_all_cores<T: Sync, R: Send>(items: &[T], run: impl Fn(&T) -> R + Sync) -> Vec<R> {
	let next = AtomicUsize::new(0);
	let worker = || {
		let mut results = Vec::new();
		loop {
			let index = next.fetch_add(1, Ordering::Relaxed);
			let Some(item) = items.get(index) else { return results };
			results.push((index, run(item)));
		}
	};
	let mut results: Vec<(usize, R)> = std::thread::scope(|scope| {
		let threads = cores().min(items.len());
		let workers: Vec<_> = (0..threads).map(|_| scope.spawn(worker)).collect();
		workers.into_iter().flat_map(|worker| worker.join().expect("worker panicked")).collect()
	});
	results.sort_by_key(|(index, _)| *index);
	results.into_iter().map(|(_, result)| result).collect()
}

#[cfg(test)]
mod tests {
	use super::*;
	use std::sync::Mutex;

	#[test]
	fn cases_do_not_depend_on_threads() {
		let seen = Mutex::new(Vec::new());
		for_each_case(7, 100, |case, random| {
			let value = random.bits();
			seen.lock().unwrap().push((case, value));
		});
		let mut seen = seen.into_inner().unwrap();
		seen.sort_unstable();
		assert_eq!(seen.len(), 100);
		for (case, value) in seen {
			assert_eq!(value, Lcg::for_case(7, case).bits());
		}
	}

	#[test]
	fn mapped_results_keep_the_order_of_the_items() {
		let items: Vec<u64> = (0..1000).collect();
		let doubled = map_on_all_cores(&items, |item| {
			if item % 100 == 0 {
				std::thread::sleep(std::time::Duration::from_millis(1));
			}
			item * 2
		});
		assert!(doubled.iter().zip(&items).all(|(result, item)| *result == item * 2));
		assert_eq!(doubled.len(), items.len());
		assert!(map_on_all_cores(&[], |item: &u8| *item).is_empty());
	}

	#[test]
	fn bounds() {
		let mut random = Lcg::new(1);
		assert_eq!(random.below(0), 0);
		assert!((0..1000).all(|_| random.index(3) < 3));
		assert_eq!(random.pick::<u8>(&[]), None);
	}
}
