//! Text of charts: the [`TextMeasure`] trait through which the layout measures text, the
//! [`TextOutline`] trait through which the SVG writer may draw text as glyph outlines instead of
//! `<text>` elements, and line breaking of long labels. A host chooses the text engine: the
//! embedded font ([`crate::font::EmbeddedFont`], feature `embedded-font`), or its own (for
//! example the platform's text engine, so labels fit the text a browser draws). Layout and SVG
//! are deterministic for a deterministic measure.

/// A face of the chart font.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum Weight {
	#[default]
	Regular,
	Bold,
}

/// Face and size of a text.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TextStyle {
	pub weight: Weight,
	/// Font size (em) in pixels.
	pub size: f64,
}

impl TextStyle {
	pub const fn new(weight: Weight, size: f64) -> Self {
		TextStyle { weight, size }
	}
}

/// The vertical extent of a line of text in pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VerticalMetrics {
	/// From the baseline to the top of the line, positive.
	pub ascent: f64,
	/// From the baseline to the bottom of the line, positive.
	pub descent: f64,
	/// Between the baselines of two lines.
	pub line_height: f64,
}

/// Measures text for the layout. Implementations should return the same values for the same
/// arguments, so that layouts are reproducible.
pub trait TextMeasure {
	/// The advance width of one line of text in pixels.
	fn width(&mut self, text: &str, style: TextStyle) -> f64;

	/// The vertical metrics of the font in `style`.
	fn vertical_metrics(&mut self, style: TextStyle) -> VerticalMetrics;
}

/// Draws text as glyph outlines, for renderers without a text engine.
pub trait TextOutline {
	/// The outlines of one line of text as SVG path data in pixels, with the start of the
	/// baseline at the origin; `None` keeps the text as a `<text>` element.
	fn outline(&mut self, text: &str, style: TextStyle) -> Option<String>;
}

/// A simple measure without a font: every character is `0.6` em wide, the ascent `0.9` em and
/// the descent `0.25` em. For tests and hosts that have no font metrics at hand.
#[derive(Debug, Clone, Copy, Default)]
pub struct ApproximateMeasure;

impl TextMeasure for ApproximateMeasure {
	fn width(&mut self, text: &str, style: TextStyle) -> f64 {
		text.chars().count() as f64 * 0.6 * style.size
	}

	fn vertical_metrics(&mut self, style: TextStyle) -> VerticalMetrics {
		VerticalMetrics {
			ascent: 0.9 * style.size,
			descent: 0.25 * style.size,
			line_height: 1.15 * style.size,
		}
	}
}

/// Returns `true` if a line may break after `c`.
fn breaks_after(c: char) -> bool {
	matches!(c, ' ' | ',' | ';' | '/' | '→')
}

/// Breaks `text` into lines no wider than `max_width`. Line feeds always break. Lines break after
/// spaces, `,`, `;`, `/` and `→`; spaces at line ends are dropped. A word wider than `max_width`
/// is broken between characters, with at least one character per line.
pub fn wrap(
	text: &str,
	style: TextStyle,
	max_width: f64,
	measure: &mut dyn TextMeasure,
) -> Vec<String> {
	let mut lines = Vec::new();
	for paragraph in text.split('\n') {
		let paragraph = paragraph.strip_suffix('\r').unwrap_or(paragraph);
		// the common case: the paragraph fits
		if measure.width(paragraph.trim_end_matches(' '), style) <= max_width {
			lines.push(paragraph.trim_end_matches(' ').to_owned());
			continue;
		}
		let mut words: Vec<&str> = Vec::new();
		let mut word_start = 0;
		for (index, c) in paragraph.char_indices() {
			if breaks_after(c) {
				let end = index + c.len_utf8();
				words.push(&paragraph[word_start..end]);
				word_start = end;
			}
		}
		if word_start < paragraph.len() || words.is_empty() {
			words.push(&paragraph[word_start..]);
		}
		let mut line = String::new();
		for word in words {
			let candidate = format!("{line}{word}");
			if line.is_empty() || measure.width(candidate.trim_end_matches(' '), style) <= max_width
			{
				line = candidate;
			} else {
				lines.push(line.trim_end_matches(' ').to_owned());
				line = word.to_owned();
			}
			// a word that does not fit alone is broken between characters
			while measure.width(line.trim_end_matches(' '), style) > max_width
				&& line.chars().count() > 1
			{
				let mut split = line.len();
				let mut count = 0;
				for (index, c) in line.char_indices() {
					count += 1;
					let end = index + c.len_utf8();
					if count > 1 && measure.width(&line[..end], style) > max_width {
						split = index;
						break;
					}
				}
				let tail = line[split..].to_owned();
				if tail.trim_end_matches(' ').is_empty() {
					break;
				}
				line.truncate(split);
				lines.push(std::mem::replace(&mut line, tail));
			}
		}
		lines.push(line.trim_end_matches(' ').to_owned());
	}
	lines
}

#[cfg(test)]
mod tests {
	use super::*;

	const STYLE: TextStyle = TextStyle { weight: Weight::Regular, size: 10.0 };

	fn wrap_text(text: &str, max_width: f64) -> Vec<String> {
		wrap(text, STYLE, max_width, &mut ApproximateMeasure)
	}

	/// The width of `count` characters.
	fn chars(count: usize) -> f64 {
		count as f64 * 6.0
	}

	#[test]
	fn wrap_keeps_short_text() {
		assert_eq!(wrap_text("Linear", 1e9), ["Linear"]);
		assert_eq!(wrap_text("", 10.0), [""]);
	}

	#[test]
	fn wrap_breaks_after_spaces_and_commas() {
		assert_eq!(wrap_text("[N, T, D] [N, T, D]", chars(9)), ["[N, T, D]", "[N, T, D]"]);
		assert_eq!(wrap_text("[N, T, D]", chars(6)), ["[N, T,", "D]"]);
	}

	#[test]
	fn wrap_breaks_line_feeds() {
		assert_eq!(wrap_text("a\nb\r\nc", 1e9), ["a", "b", "c"]);
	}

	#[test]
	fn wrap_breaks_long_words_between_characters() {
		assert_eq!(wrap_text("abcdefg", chars(3)), ["abc", "def", "g"]);
		// at least one character per line
		assert_eq!(wrap_text("WW", 1.0), ["W", "W"]);
		assert_eq!(wrap_text("αβγδ", chars(2)), ["αβ", "γδ"]);
	}
}
