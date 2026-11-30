//! The text of nodes, container headers and edge labels, broken into lines and measured. The
//! layout sizes boxes with it and keeps it in the [`crate::Layout`]; the SVG writer draws these
//! lines without measuring again, so both agree.

use crate::chart::{Item, ItemKind};
use crate::text::{TextMeasure, TextStyle, Weight, wrap};
use crate::theme::{
	FONT_SIZE, MAX_EDGE_LABEL_WIDTH, MAX_LABEL_WIDTH, NODE_MIN_WIDTH, NODE_PADDING_X,
	NODE_PADDING_Y, PORT_SPACING, SMALL_FONT_SIZE,
};

/// A piece of text in one style.
#[derive(Debug, Clone, PartialEq)]
pub struct Span {
	pub text: String,
	pub style: TextStyle,
	/// Drawn in the muted text color.
	pub muted: bool,
	/// Drawn on a chip ([`BADGE_PADDING`] around the text), such as the `× n` of a repeat.
	pub chip: bool,
	/// Distance from the start of the line.
	pub dx: f64,
	/// The measured width of the text.
	pub width: f64,
}

impl Span {
	pub(crate) fn new(text: String, style: TextStyle, muted: bool, dx: f64) -> Span {
		Span { text, style, muted, chip: false, dx, width: 0.0 }
	}

	/// The end of the span from the start of the line, with the padding of a chip.
	fn end(&self) -> f64 {
		self.dx + self.width + if self.chip { BADGE_PADDING } else { 0.0 }
	}
}

/// One line of spans.
#[derive(Debug, Clone, PartialEq)]
pub struct Line {
	pub spans: Vec<Span>,
	pub width: f64,
	/// Distance from the top of the line to the baseline.
	pub ascent: f64,
	pub height: f64,
}

impl Line {
	fn new(mut spans: Vec<Span>, measure: &mut dyn TextMeasure) -> Line {
		let mut width: f64 = 0.0;
		for span in &mut spans {
			span.width = measure.width(&span.text, span.style);
			width = width.max(span.end());
		}
		let (mut ascent, mut height) = (0.0, 0.0);
		for span in &spans {
			let metrics = measure.vertical_metrics(span.style);
			ascent = f64::max(ascent, metrics.ascent);
			height = f64::max(height, metrics.line_height);
		}
		Line { spans, width, ascent, height }
	}

	pub(crate) fn single(
		text: String,
		style: TextStyle,
		muted: bool,
		measure: &mut dyn TextMeasure,
	) -> Line {
		Line::new(vec![Span::new(text, style, muted, 0.0)], measure)
	}

	/// The text of all spans.
	pub fn text(&self) -> String {
		self.spans.iter().map(|span| span.text.as_str()).collect()
	}
}

/// Lines of text with their extent.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TextBlock {
	pub lines: Vec<Line>,
	pub width: f64,
	pub height: f64,
}

impl TextBlock {
	fn push_wrapped(
		&mut self,
		text: &str,
		style: TextStyle,
		muted: bool,
		max_width: f64,
		measure: &mut dyn TextMeasure,
	) {
		for line in wrap(text, style, max_width, measure) {
			self.push(Line::single(line, style, muted, measure));
		}
	}

	fn push(&mut self, line: Line) {
		self.width = self.width.max(line.width);
		self.height += line.height;
		self.lines.push(line);
	}

	/// Puts a chip with `text` at the start of the first line, before its spans.
	fn prepend_chip(&mut self, text: String, measure: &mut dyn TextMeasure) {
		let mut chip = Span::new(text, SMALL_BOLD_STYLE, false, BADGE_PADDING);
		chip.chip = true;
		let room =
			BADGE_PADDING + measure.width(&chip.text, chip.style) + BADGE_PADDING + BADGE_GAP;
		let mut spans = vec![chip];
		if let Some(first) = self.lines.first_mut() {
			spans.extend(std::mem::take(&mut first.spans).into_iter().map(|mut span| {
				span.dx += room;
				span
			}));
		}
		let line = Line::new(spans, measure);
		let mut lines = std::mem::take(&mut self.lines);
		*self = TextBlock::default();
		self.push(line);
		for line in lines.drain(..).skip(1) {
			self.push(line);
		}
	}
}

/// The text of the chip of a repeated item (spec §12.5: a `for` is labelled `× n`).
fn repeat_text(repeat: &str) -> String {
	format!("× {repeat}")
}

pub(crate) const LABEL_STYLE: TextStyle = TextStyle { weight: Weight::Regular, size: FONT_SIZE };
pub(crate) const BOLD_STYLE: TextStyle = TextStyle { weight: Weight::Bold, size: FONT_SIZE };
pub(crate) const SMALL_STYLE: TextStyle =
	TextStyle { weight: Weight::Regular, size: SMALL_FONT_SIZE };
pub(crate) const SMALL_BOLD_STYLE: TextStyle =
	TextStyle { weight: Weight::Bold, size: SMALL_FONT_SIZE };

/// Space between the header title and its subtitle.
const HEADER_SPAN_GAP: f64 = 6.0;
/// Horizontal padding inside a badge.
pub(crate) const BADGE_PADDING: f64 = 4.0;
/// Space between a badge and the node text.
const BADGE_GAP: f64 = 4.0;

/// The text of a node and the size of its box.
#[derive(Debug, Clone, PartialEq)]
pub struct NodeBox {
	pub text: TextBlock,
	pub width: f64,
	pub height: f64,
	/// The shared-instance badge (spec §9.2): text and width. It sits at the right end; the
	/// text is centered in the rest.
	pub badge: Option<(String, f64)>,
	/// The room of the badge at the right end.
	pub badge_room: f64,
	/// The height of the badge and the baseline of its text from its top.
	pub badge_height: f64,
	pub badge_baseline: f64,
	/// The `× n` chip of a repeated item: text and width. It sits at the left end, like the
	/// badge at the right end, with the same height.
	pub repeat: Option<(String, f64)>,
	/// The room of the repeat chip at the left end.
	pub repeat_room: f64,
}

/// The node of an item that is not drawn as a container.
pub(crate) fn node_box(item: &Item, measure: &mut dyn TextMeasure) -> NodeBox {
	let mut text = TextBlock::default();
	let label_style = match item.kind {
		ItemKind::Input | ItemKind::Output => BOLD_STYLE,
		_ if item.kind.has_body() => BOLD_STYLE,
		_ => LABEL_STYLE,
	};
	text.push_wrapped(&item.label, label_style, false, MAX_LABEL_WIDTH, measure);
	if let Some(subtitle) = &item.subtitle {
		text.push_wrapped(subtitle, SMALL_STYLE, true, MAX_LABEL_WIDTH, measure);
	}
	if let Some(note) = &item.note {
		text.push_wrapped(note, SMALL_STYLE, true, MAX_LABEL_WIDTH, measure);
	}
	let badge = item.shared.as_ref().map(|shared| {
		let width = measure.width(shared, SMALL_STYLE) + 2.0 * BADGE_PADDING;
		(shared.clone(), width)
	});
	let repeat = item.repeat.as_ref().map(|repeat| {
		let text = repeat_text(repeat);
		let width = measure.width(&text, SMALL_BOLD_STYLE) + 2.0 * BADGE_PADDING;
		(text, width)
	});
	let small = measure.vertical_metrics(SMALL_STYLE);
	let badge_height = small.line_height + 2.0;
	let badge_room = badge.as_ref().map_or(0.0, |(_, width)| width + BADGE_GAP);
	let repeat_room = repeat.as_ref().map_or(0.0, |(_, width)| width + BADGE_GAP);
	let height = text.height + 2.0 * NODE_PADDING_Y;
	let ports = item.inputs.len().max(item.outputs.len()) as f64;
	let (padding, min_width) = match item.kind {
		// operators are small round nodes
		ItemKind::Operator | ItemKind::Index | ItemKind::Const => (NODE_PADDING_Y, height),
		_ => (NODE_PADDING_X, NODE_MIN_WIDTH),
	};
	let width = (text.width + 2.0 * padding + badge_room + repeat_room)
		.max(min_width)
		.max((ports + 1.0) * PORT_SPACING);
	NodeBox {
		text,
		width,
		height,
		badge,
		badge_room,
		badge_height,
		badge_baseline: 1.0 + small.ascent,
		repeat,
		repeat_room,
	}
}

/// The header of a container: the `× n` chip of a repeat, the title in bold, the subtitle after
/// it (or below when the line gets too long) and the note below.
pub(crate) fn header(item: &Item, measure: &mut dyn TextMeasure) -> TextBlock {
	let mut text = TextBlock::default();
	let mut title = wrap(&item.label, SMALL_BOLD_STYLE, MAX_LABEL_WIDTH, measure);
	if item.label.is_empty() {
		title.clear();
	}
	let subtitle = item.subtitle.as_deref().filter(|subtitle| !subtitle.is_empty());
	let last = title.pop();
	for line in title {
		text.push(Line::single(line, SMALL_BOLD_STYLE, false, measure));
	}
	match (last, subtitle) {
		(Some(last), Some(subtitle)) => {
			let dx = measure.width(&last, SMALL_BOLD_STYLE) + HEADER_SPAN_GAP;
			if dx + measure.width(subtitle, SMALL_STYLE) <= MAX_LABEL_WIDTH {
				let spans = vec![
					Span::new(last, SMALL_BOLD_STYLE, false, 0.0),
					Span::new(subtitle.to_owned(), SMALL_STYLE, true, dx),
				];
				text.push(Line::new(spans, measure));
			} else {
				text.push(Line::single(last, SMALL_BOLD_STYLE, false, measure));
				text.push_wrapped(subtitle, SMALL_STYLE, true, MAX_LABEL_WIDTH, measure);
			}
		}
		(Some(last), None) => text.push(Line::single(last, SMALL_BOLD_STYLE, false, measure)),
		(None, Some(subtitle)) => {
			text.push_wrapped(subtitle, SMALL_STYLE, true, MAX_LABEL_WIDTH, measure)
		}
		(None, None) => {}
	}
	if let Some(note) = &item.note {
		text.push_wrapped(note, SMALL_STYLE, true, MAX_LABEL_WIDTH, measure);
	}
	if let Some(shared) = &item.shared {
		let shared = format!("shared {shared}");
		text.push_wrapped(&shared, SMALL_STYLE, true, MAX_LABEL_WIDTH, measure);
	}
	if let Some(repeat) = &item.repeat {
		text.prepend_chip(repeat_text(repeat), measure);
	}
	text
}

/// The label of an edge: `name: shape`, or the one of both that is known.
pub(crate) fn edge_label(
	name: Option<&str>,
	shape: Option<&str>,
	measure: &mut dyn TextMeasure,
) -> Option<TextBlock> {
	let text = match (name, shape) {
		(Some(name), Some(shape)) => format!("{name}: {shape}"),
		(Some(name), None) => name.to_owned(),
		(None, Some(shape)) => shape.to_owned(),
		(None, None) => return None,
	};
	let mut block = TextBlock::default();
	block.push_wrapped(&text, SMALL_STYLE, true, MAX_EDGE_LABEL_WIDTH, measure);
	Some(block)
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::text::ApproximateMeasure;

	fn item(kind: ItemKind, label: &str) -> Item {
		Item::new("id".to_owned(), kind, label.to_owned())
	}

	#[test]
	fn node_boxes_fit_text_and_ports() {
		let measure = &mut ApproximateMeasure;
		let mut op = item(ItemKind::Op, "Linear");
		let small = node_box(&op, measure);
		let label_width = measure.width("Linear", LABEL_STYLE);
		assert_eq!(small.width, NODE_MIN_WIDTH.max(label_width + 2.0 * NODE_PADDING_X));
		let line_height = measure.vertical_metrics(LABEL_STYLE).line_height;
		assert_eq!(small.height, line_height + 2.0 * NODE_PADDING_Y);
		op.inputs = vec!["a".into(), "b".into(), "c".into(), "d".into()];
		assert_eq!(node_box(&op, measure).width, 5.0 * PORT_SPACING);
		op.subtitle = Some("Dense".into());
		op.shared = Some("lin".into());
		let tall = node_box(&op, measure);
		assert_eq!(tall.text.lines.len(), 2);
		assert!(tall.badge.is_some());
	}

	#[test]
	fn operators_are_round() {
		let plus = node_box(&item(ItemKind::Operator, "+"), &mut ApproximateMeasure);
		assert_eq!(plus.width, plus.height);
	}

	#[test]
	fn headers_join_title_and_subtitle() {
		let measure = &mut ApproximateMeasure;
		let mut frame = item(ItemKind::For { count: Some(3), unrolled: false }, "for");
		frame.subtitle = Some("i in xs".into());
		let header = header(&frame, measure);
		assert_eq!(header.lines.len(), 1);
		assert_eq!(header.lines[0].spans.len(), 2);
		assert!(header.lines[0].spans[1].muted);
		let mut long = frame.clone();
		long.subtitle = Some("x".repeat(80));
		assert!(super::header(&long, measure).lines.len() > 1);
		assert!(super::header(&item(ItemKind::Cluster, ""), measure).lines.is_empty());
	}

	/// spec §12.5: a folded `for` is labelled `× n`, on a chip before the title.
	#[test]
	fn repeats_get_a_chip_before_the_label_12_5() {
		let measure = &mut ApproximateMeasure;
		let mut frame = item(ItemKind::For { count: Some(12), unrolled: false }, "for");
		let plain = header(&frame, measure);
		frame.repeat = Some("12".into());
		let chipped = header(&frame, measure);
		let spans = &chipped.lines[0].spans;
		assert_eq!(spans.len(), 2);
		assert!(spans[0].chip);
		assert_eq!(spans[0].text, "× 12");
		assert_eq!(spans[1].text, "for");
		assert!(spans[1].dx >= spans[0].dx + spans[0].width + BADGE_PADDING);
		assert!(chipped.width > plain.width);
		let empty = header(&item(ItemKind::Cluster, ""), measure);
		assert!(empty.lines.is_empty());

		let mut node = item(ItemKind::For { count: Some(12), unrolled: false }, "for");
		node.collapsed = true;
		let without = node_box(&node, measure);
		node.repeat = Some("12".into());
		let with = node_box(&node, measure);
		assert_eq!(with.repeat.as_ref().map(|(text, _)| text.as_str()), Some("× 12"));
		assert!(with.repeat_room > 0.0);
		assert!(with.width > without.width);
	}

	#[test]
	fn edge_labels() {
		assert!(edge_label(None, None, &mut ApproximateMeasure).is_none());
		let label = edge_label(Some("x"), Some("[N, 16]"), &mut ApproximateMeasure).unwrap();
		assert_eq!(label.lines[0].text(), "x: [N, 16]");
	}
}
