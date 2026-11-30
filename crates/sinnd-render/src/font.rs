//! The embedded font (feature `embedded-font`): DejaVu Sans regular and bold, subset by
//! `cargo xtask update-font` to the characters charts may draw. Its metrics
//! ([`crate::font_metrics`]) let [`EmbeddedFont`] measure text without a font engine; PNG output
//! draws the same subsets, so measured and drawn text agree.

use crate::font_metrics;
use crate::text::{TextMeasure, TextStyle, VerticalMetrics};

pub use crate::text::Weight;

/// The family name of the embedded font, for SVG `font-family`.
pub const FONT_FAMILY: &str = "DejaVu Sans";

/// The regular subset (TrueType).
pub const REGULAR_FONT_DATA: &[u8] = include_bytes!("../assets/DejaVuSans-subset.ttf");

/// The bold subset (TrueType).
pub const BOLD_FONT_DATA: &[u8] = include_bytes!("../assets/DejaVuSans-Bold-subset.ttf");

/// Glyph advances and kerning of one face, in font units. Characters outside the subset have
/// the advance of the `.notdef` glyph, which renderers draw as a box.
#[derive(Debug)]
pub struct FontMetrics {
	pub bold: bool,
	pub units_per_em: u16,
	/// Above the baseline, positive.
	pub ascender: i16,
	/// Below the baseline, negative.
	pub descender: i16,
	pub line_gap: i16,
	pub cap_height: i16,
	pub x_height: i16,
	pub missing_advance: u16,
	/// Sorted by character.
	pub advances: &'static [(char, u16)],
	/// Sorted by pair.
	pub kerning: &'static [(char, char, i16)],
}

impl FontMetrics {
	/// Returns `true` if the subset has a glyph for `c`.
	pub fn covers(&self, c: char) -> bool {
		self.advances.binary_search_by_key(&c, |(key, _)| *key).is_ok()
	}

	/// The advance of `c` in font units.
	pub fn advance(&self, c: char) -> u16 {
		match self.advances.binary_search_by_key(&c, |(key, _)| *key) {
			Ok(index) => self.advances[index].1,
			Err(_) => self.missing_advance,
		}
	}

	/// The kerning between `left` and `right` in font units.
	pub fn kerning(&self, left: char, right: char) -> i16 {
		match self.kerning.binary_search_by_key(&(left, right), |(l, r, _)| (*l, *r)) {
			Ok(index) => self.kerning[index].2,
			Err(_) => 0,
		}
	}
}

/// The metrics of a face of the embedded font.
pub fn metrics(weight: Weight) -> &'static FontMetrics {
	match weight {
		Weight::Regular => &font_metrics::REGULAR,
		Weight::Bold => &font_metrics::BOLD,
	}
}

/// The TrueType data of a face of the embedded font.
pub fn font_data(weight: Weight) -> &'static [u8] {
	match weight {
		Weight::Regular => REGULAR_FONT_DATA,
		Weight::Bold => BOLD_FONT_DATA,
	}
}

/// Measures text with the metrics of the embedded font: the advances with kerning, summed in
/// font units, so results are the same on every platform.
#[derive(Debug, Clone, Copy, Default)]
pub struct EmbeddedFont;

impl TextMeasure for EmbeddedFont {
	fn width(&mut self, text: &str, style: TextStyle) -> f64 {
		let metrics = metrics(style.weight);
		let mut units: i64 = 0;
		let mut previous = None;
		for c in text.chars() {
			units += i64::from(metrics.advance(c));
			if let Some(left) = previous {
				units += i64::from(metrics.kerning(left, c));
			}
			previous = Some(c);
		}
		units as f64 * scale(metrics, style)
	}

	fn vertical_metrics(&mut self, style: TextStyle) -> VerticalMetrics {
		let metrics = metrics(style.weight);
		let scale = scale(metrics, style);
		let line_units = i32::from(metrics.ascender) - i32::from(metrics.descender)
			+ i32::from(metrics.line_gap);
		VerticalMetrics {
			ascent: f64::from(metrics.ascender) * scale,
			descent: -f64::from(metrics.descender) * scale,
			line_height: f64::from(line_units) * scale,
		}
	}
}

/// Pixels per font unit.
fn scale(metrics: &FontMetrics, style: TextStyle) -> f64 {
	style.size / f64::from(metrics.units_per_em)
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn metrics_are_sorted_and_cover_the_unicode_operators_8_4() {
		for weight in [Weight::Regular, Weight::Bold] {
			let metrics = metrics(weight);
			assert!(metrics.advances.windows(2).all(|pair| pair[0].0 < pair[1].0));
			assert!(metrics.kerning.windows(2).all(|p| (p[0].0, p[0].1) < (p[1].0, p[1].1)));
			for c in "√⊙÷≠≤≥×αβσΔWₒ₀⁰…→".chars() {
				assert!(metrics.covers(c), "{c} in {weight:?}");
			}
			assert!(!metrics.covers('中'));
			assert_eq!(metrics.advance('中'), metrics.missing_advance);
		}
	}

	#[test]
	fn kerning_lookup() {
		let metrics = metrics(Weight::Regular);
		assert!(metrics.kerning('A', 'V') < 0);
		assert_eq!(metrics.kerning('a', 'a'), 0);
	}

	#[test]
	fn font_data_is_truetype() {
		for weight in [Weight::Regular, Weight::Bold] {
			assert_eq!(&font_data(weight)[0..4], &[0, 1, 0, 0]);
		}
	}

	#[test]
	fn measures_advances_and_kerning() {
		let style = TextStyle::new(Weight::Regular, 2048.0);
		let regular = metrics(Weight::Regular);
		let expected = f64::from(regular.advance('A'))
			+ f64::from(regular.advance('V'))
			+ f64::from(regular.kerning('A', 'V'));
		assert_eq!(EmbeddedFont.width("AV", style), expected);
		assert_eq!(EmbeddedFont.width("", style), 0.0);
		let small = TextStyle::new(Weight::Regular, 10.24);
		assert_eq!(EmbeddedFont.width("AV", small), expected / 200.0);
		let bold = TextStyle::new(Weight::Bold, 2048.0);
		assert!(EmbeddedFont.width("Linear", bold) > EmbeddedFont.width("Linear", style));
		let vertical = EmbeddedFont.vertical_metrics(style);
		assert_eq!(
			(vertical.ascent, vertical.descent, vertical.line_height),
			(1901.0, 483.0, 2384.0)
		);
	}
}
