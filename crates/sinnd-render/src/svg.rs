//! SVG writer: draws a laid out chart with presentation attributes only, so browsers and resvg
//! draw it alike. The only style sheet is the optional `@font-face` that embeds the font. The
//! drawing is grouped in layers (containers, edges, labels, nodes) whose groups carry the shared
//! attributes. Edges have rounded bends, hop over crossing edges and get a dot where a value
//! branches; their labels sit on chips. Numbers have two decimals at most, element ids derive
//! from the stable ids of the items (spec §15.1), and tooltips (`<title>`) show ids,
//! hyper-parameters and docstrings. Text is drawn from the lines the layout measured, as
//! `<text>` elements or, with a [`TextOutline`], as glyph outlines.

use crate::chart::{Chart, Item, ItemKind};
use crate::geometry::Direction;
use crate::geometry::{Point, Rect};
use crate::layout::boxes::{Line, NodeBox, SMALL_STYLE, TextBlock};
use crate::layout::{ItemText, Layout, Wire, deck_offset};
use crate::text::{TextOutline, TextStyle, Weight};
use crate::theme::{
	ARROW_LENGTH, ARROW_WIDTH, BRIDGE_RADIUS, CONTAINER_PADDING, CONTAINER_RADIUS, DECK_LAYERS,
	EDGE_RADIUS, EDGE_STROKE, FONT_SIZE, HEADER_PADDING, JUNCTION_RADIUS, LABEL_CHIP_PADDING_X,
	LABEL_CHIP_PADDING_Y, NODE_RADIUS, NODE_STROKE, SHADOW_OFFSET, SMALL_FONT_SIZE, STACK_OFFSET,
	Theme,
};
use sinnd::sort::sort_by;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{self, Write};

/// Options of the SVG writer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SvgOptions {
	pub theme: Theme,
	/// The `font-family` of all text, a CSS font list. It should name the font that measured
	/// the text.
	pub font_family: String,
	/// Embeds the font subsets as `@font-face` data URLs (about 150 KB), so that browsers
	/// without DejaVu Sans draw the text as measured.
	#[cfg(feature = "embedded-font")]
	pub embed_font: bool,
}

impl Default for SvgOptions {
	fn default() -> Self {
		SvgOptions {
			theme: Theme::LIGHT,
			font_family: DEFAULT_FONT_FAMILIES.to_owned(),
			#[cfg(feature = "embedded-font")]
			embed_font: false,
		}
	}
}

/// The default `font-family`: the embedded font, then similar fonts.
#[cfg(feature = "embedded-font")]
pub const DEFAULT_FONT_FAMILIES: &str = "DejaVu Sans, Verdana, sans-serif";
/// The default `font-family`.
#[cfg(not(feature = "embedded-font"))]
pub const DEFAULT_FONT_FAMILIES: &str = "sans-serif";

const BACK_EDGE_DASH: &str = "4 3";
/// Positions closer than this are the same.
const EPSILON: f64 = 1e-6;

/// Writes the SVG of a laid out chart, with text as `<text>` elements.
pub fn write_svg(chart: &Chart, layout: &Layout, options: &SvgOptions) -> String {
	write_svg_with(chart, layout, options, None)
}

/// Writes the SVG of a laid out chart; `outline` draws text as glyph outlines where it can.
pub fn write_svg_with(
	chart: &Chart,
	layout: &Layout,
	options: &SvgOptions,
	outline: Option<&mut dyn TextOutline>,
) -> String {
	let theme = &options.theme;
	let mut writer = Writer { out: String::with_capacity(4096 + chart.items.len() * 600), outline };
	let out = &mut writer.out;
	let (width, height) = (Num(layout.width), Num(layout.height));
	let _ = writeln!(
		out,
		"<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} {height}\" font-family=\"{}\" font-size=\"{}\">",
		Escaped(&options.font_family),
		Num(FONT_SIZE)
	);
	let _ = writeln!(out, "<title>{}</title>", Escaped(&chart.title));
	if let Some(doc) = &chart.doc {
		let _ = writeln!(out, "<desc>{}</desc>", Escaped(doc));
	}
	#[cfg(feature = "embedded-font")]
	if options.embed_font {
		write_font_faces(out);
	}
	let _ = writeln!(
		out,
		"<rect width=\"{width}\" height=\"{height}\" fill=\"{}\"/>",
		theme.background
	);
	if let Some((position, line)) = &layout.title {
		let _ = writeln!(out, "<g fill=\"{}\">", theme.text);
		writer.line(line, position.x, position.y - line.ascent, Anchor::Start, theme);
		writer.out.push_str("</g>\n");
	}
	// containers outside in, then edges, labels and nodes on top
	let order = pre_order(chart, layout);
	writer.out.push_str("<g id=\"containers\">\n");
	for id in &order {
		let Some((item, rect)) = item_and_rect(chart, layout, *id) else { continue };
		if item.is_container()
			&& let Some(ItemText::Header(header)) = item_text(layout, *id)
		{
			writer.container(item, rect, header, layout.direction, theme);
		}
	}
	writer.out.push_str("</g>\n");
	write_wires(&mut writer.out, chart, layout, theme);
	if !layout.labels.is_empty() {
		let _ = writeln!(
			writer.out,
			"<g id=\"labels\" font-size=\"{}\" fill=\"{}\">",
			Num(SMALL_FONT_SIZE),
			theme.muted_text
		);
		for label in &layout.labels {
			writer.label(&label.text, label.rect, theme);
		}
		writer.out.push_str("</g>\n");
	}
	let _ = writeln!(writer.out, "<g id=\"nodes\" fill=\"{}\">", theme.text);
	for id in &order {
		let Some((item, rect)) = item_and_rect(chart, layout, *id) else { continue };
		if !item.is_container()
			&& let Some(ItemText::Node(content)) = item_text(layout, *id)
		{
			writer.node(item, rect, content, theme);
		}
	}
	writer.out.push_str("</g>\n</svg>\n");
	writer.out
}

/// The drawn items, every container before its children.
fn pre_order(chart: &Chart, layout: &Layout) -> Vec<crate::chart::ItemId> {
	let mut result = Vec::new();
	let mut seen = vec![false; chart.items.len()];
	let mut stack: Vec<crate::chart::ItemId> = chart.roots.iter().rev().copied().collect();
	while let Some(id) = stack.pop() {
		let index = id.0 as usize;
		if seen.get(index).copied().unwrap_or(true)
			|| layout.items.get(index).is_none_or(Option::is_none)
		{
			continue;
		}
		seen[index] = true;
		result.push(id);
		if let Some(item) = chart.item(id)
			&& item.is_container()
		{
			stack.extend(item.children.iter().rev());
		}
	}
	result
}

fn item_and_rect<'c>(
	chart: &'c Chart,
	layout: &Layout,
	id: crate::chart::ItemId,
) -> Option<(&'c Item, Rect)> {
	Some((chart.item(id)?, layout.items.get(id.0 as usize).copied().flatten()?))
}

fn item_text(layout: &Layout, id: crate::chart::ItemId) -> Option<&ItemText> {
	layout.texts.get(id.0 as usize).and_then(Option::as_ref)
}

/// Where the `x` of a text is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Anchor {
	Start,
	Middle,
}

/// The output and the optional glyph outliner.
struct Writer<'o> {
	out: String,
	outline: Option<&'o mut dyn TextOutline>,
}

impl Writer<'_> {
	/// The opening `<g>` of an item with its id and tooltip.
	fn open_group(&mut self, item: &Item) {
		let _ = writeln!(self.out, "<g id=\"{}\">", ElementId(&item.id));
		if !item.tooltip.is_empty() {
			let _ = writeln!(self.out, "<title>{}</title>", Escaped(&item.tooltip.join("\n")));
		}
	}

	fn rect(
		&mut self,
		rect: Rect,
		radius: f64,
		fill: &str,
		stroke: Option<&str>,
		dash: Option<&str>,
	) {
		let _ = write!(
			self.out,
			"<rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\"",
			Num(rect.x),
			Num(rect.y),
			Num(rect.width),
			Num(rect.height)
		);
		if radius > 0.0 {
			let _ = write!(self.out, " rx=\"{}\"", Num(radius));
		}
		let _ = write!(self.out, " fill=\"{}\"", Escaped(fill));
		if let Some(stroke) = stroke {
			let _ = write!(self.out, " stroke=\"{}\"", Escaped(stroke));
			if NODE_STROKE != 1.0 {
				let _ = write!(self.out, " stroke-width=\"{}\"", Num(NODE_STROKE));
			}
		}
		if let Some(dash) = dash {
			let _ = write!(self.out, " stroke-dasharray=\"{dash}\"");
		}
		self.out.push_str("/>\n");
	}

	fn shadow(&mut self, rect: Rect, radius: f64, theme: &Theme) {
		let _ = writeln!(
			self.out,
			"<rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" rx=\"{}\" fill=\"{}\" fill-opacity=\"{}\"/>",
			Num(rect.x),
			Num(rect.y + SHADOW_OFFSET),
			Num(rect.width),
			Num(rect.height),
			Num(radius),
			theme.shadow,
			theme.shadow_opacity
		);
	}

	fn container(
		&mut self,
		item: &Item,
		rect: Rect,
		header: &TextBlock,
		direction: Direction,
		theme: &Theme,
	) {
		let paint = theme.paint(&item.kind, false);
		self.open_group(item);
		let stroke = item.color.as_deref().unwrap_or(paint.stroke);
		if item.has_deck() {
			// a deck of frames behind a repeated container, the farthest first
			for layer in (1..=DECK_LAYERS).rev() {
				let offset = deck_offset(direction, layer);
				let behind = rect.translated(offset.x, offset.y);
				self.rect(behind, CONTAINER_RADIUS, paint.fill, Some(stroke), paint.dash);
			}
		}
		self.rect(rect, CONTAINER_RADIUS, paint.fill, Some(stroke), paint.dash);
		let _ = writeln!(self.out, "<g fill=\"{}\">", theme.text);
		self.lines(
			header,
			rect.x + CONTAINER_PADDING,
			rect.y + HEADER_PADDING,
			Anchor::Start,
			theme,
		);
		self.out.push_str("</g>\n</g>\n");
	}

	fn node(&mut self, item: &Item, rect: Rect, content: &NodeBox, theme: &Theme) {
		let collapsed = item.kind.has_body();
		let paint = theme.paint(&item.kind, collapsed);
		let fill = item.color.as_deref().unwrap_or(paint.fill);
		let radius = match item.kind {
			ItemKind::Input
			| ItemKind::Output
			| ItemKind::Operator
			| ItemKind::Index
			| ItemKind::Const => rect.height / 2.0,
			ItemKind::Param | ItemKind::State => 2.0,
			_ => NODE_RADIUS,
		};
		self.open_group(item);
		if collapsed {
			// a stack of boxes: the container holds more
			let behind = rect.translated(STACK_OFFSET, -STACK_OFFSET);
			self.rect(behind, radius, fill, Some(paint.stroke), paint.dash);
		}
		self.shadow(rect, radius, theme);
		self.rect(rect, radius, fill, Some(paint.stroke), paint.dash);
		let top = rect.center_y() - content.text.height / 2.0;
		let center = rect.center_x() + (content.repeat_room - content.badge_room) / 2.0;
		self.lines(&content.text, center, top, Anchor::Middle, theme);
		if let Some((text, width)) = &content.repeat {
			let height = content.badge_height;
			let chip = Rect::new(rect.x + 4.0, rect.y + 3.0, *width, height);
			self.rect(chip, height / 2.0, theme.repeat_fill, None, None);
			let line_width = width - 2.0 * crate::layout::boxes::BADGE_PADDING;
			let _ = writeln!(
				self.out,
				"<g font-size=\"{}\" font-weight=\"bold\" fill=\"{}\">",
				Num(SMALL_FONT_SIZE),
				theme.repeat_text
			);
			self.text(
				text,
				crate::layout::boxes::SMALL_BOLD_STYLE,
				chip.center_x(),
				chip.y + content.badge_baseline,
				line_width,
				Anchor::Middle,
			);
			self.out.push_str(
				"</g>
",
			);
		}
		if let Some((text, width)) = &content.badge {
			let height = content.badge_height;
			let badge = Rect::new(rect.right() - width - 4.0, rect.y + 3.0, *width, height);
			self.rect(badge, height / 2.0, theme.badge_fill, None, None);
			let line_width = width - 2.0 * crate::layout::boxes::BADGE_PADDING;
			let _ = writeln!(
				self.out,
				"<g font-size=\"{}\" fill=\"{}\">",
				Num(SMALL_FONT_SIZE),
				theme.badge_text
			);
			self.text(
				text,
				SMALL_STYLE,
				badge.center_x(),
				badge.y + content.badge_baseline,
				line_width,
				Anchor::Middle,
			);
			self.out.push_str("</g>\n");
		}
		self.out.push_str("</g>\n");
	}

	/// An edge label on a chip.
	fn label(&mut self, text: &TextBlock, rect: Rect, theme: &Theme) {
		let chip = Rect::new(
			rect.x - LABEL_CHIP_PADDING_X,
			rect.y - LABEL_CHIP_PADDING_Y,
			text.width + 2.0 * LABEL_CHIP_PADDING_X,
			text.height + 2.0 * LABEL_CHIP_PADDING_Y,
		);
		let _ = writeln!(
			self.out,
			"<rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" rx=\"3\" fill=\"{}\" fill-opacity=\"{}\"/>",
			Num(chip.x),
			Num(chip.y),
			Num(chip.width),
			Num(chip.height),
			theme.label_fill,
			theme.label_opacity
		);
		let mut y = rect.y;
		for line in &text.lines {
			for span in &line.spans {
				self.text(
					&span.text,
					span.style,
					rect.x + span.dx,
					y + line.ascent,
					0.0,
					Anchor::Start,
				);
			}
			y += line.height;
		}
	}

	/// Writes lines of text from `top`: centered on `x`, or starting at `x`.
	fn lines(&mut self, text: &TextBlock, x: f64, top: f64, anchor: Anchor, theme: &Theme) {
		let mut y = top;
		for line in &text.lines {
			self.line(line, x, y, anchor, theme);
			y += line.height;
		}
	}

	fn line(&mut self, line: &Line, x: f64, top: f64, anchor: Anchor, theme: &Theme) {
		let start = if anchor == Anchor::Middle { x - line.width / 2.0 } else { x };
		let baseline = top + line.ascent;
		for span in line.spans.iter().filter(|span| span.chip) {
			let padding = crate::layout::boxes::BADGE_PADDING;
			let chip = Rect::new(
				start + span.dx - padding,
				top - 1.0,
				span.width + 2.0 * padding,
				line.height + 2.0,
			);
			self.rect(chip, chip.height / 2.0, theme.repeat_fill, None, None);
		}
		if anchor == Anchor::Middle
			&& let [span] = line.spans.as_slice()
			&& !span.chip
		{
			let muted = span.muted.then_some(theme.muted_text);
			self.styled_text(
				&span.text,
				span.style,
				x,
				baseline,
				line.width,
				Anchor::Middle,
				muted,
			);
			return;
		}
		for span in &line.spans {
			let muted = if span.chip {
				Some(theme.repeat_text)
			} else {
				span.muted.then_some(theme.muted_text)
			};
			self.styled_text(
				&span.text,
				span.style,
				start + span.dx,
				baseline,
				0.0,
				Anchor::Start,
				muted,
			);
		}
	}

	/// A text in its own style; `fill` overrides the inherited one.
	#[allow(clippy::too_many_arguments)]
	fn styled_text(
		&mut self,
		text: &str,
		style: TextStyle,
		x: f64,
		baseline: f64,
		width: f64,
		anchor: Anchor,
		fill: Option<&str>,
	) {
		if text.is_empty() {
			return;
		}
		let plain = style.size == FONT_SIZE && style.weight == Weight::Regular && fill.is_none();
		if plain {
			self.text(text, style, x, baseline, width, anchor);
			return;
		}
		self.out.push_str("<g");
		if style.size != FONT_SIZE {
			let _ = write!(self.out, " font-size=\"{}\"", Num(style.size));
		}
		if style.weight == Weight::Bold {
			self.out.push_str(" font-weight=\"bold\"");
		}
		if let Some(fill) = fill {
			let _ = write!(self.out, " fill=\"{fill}\"");
		}
		self.out.push('>');
		self.text(text, style, x, baseline, width, anchor);
		self.out.push_str("</g>\n");
	}

	/// One run of text in the inherited style: glyph outlines if the outliner gives them, else a
	/// `<text>` element. `width` is the measured width, needed to center outlines.
	fn text(
		&mut self,
		text: &str,
		style: TextStyle,
		x: f64,
		baseline: f64,
		width: f64,
		anchor: Anchor,
	) {
		if text.is_empty() {
			return;
		}
		let outline = self.outline.as_mut().and_then(|outline| outline.outline(text, style));
		match outline {
			Some(path) => {
				let left = if anchor == Anchor::Middle { x - width / 2.0 } else { x };
				let _ = write!(
					self.out,
					"<path transform=\"translate({} {})\" d=\"{}\"/>",
					Num(left),
					Num(baseline),
					Escaped(&path)
				);
			}
			None => {
				let _ = write!(self.out, "<text x=\"{}\" y=\"{}\"", Num(x), Num(baseline));
				if anchor == Anchor::Middle {
					self.out.push_str(" text-anchor=\"middle\"");
				}
				let _ = write!(self.out, ">{}</text>", Escaped(text));
			}
		}
		self.out.push('\n');
	}
}

/// A vertical segment of a wire, for crossings.
#[derive(Debug, Clone, Copy)]
struct Vertical {
	x: f64,
	low: f64,
	high: f64,
	value: u32,
}

/// A coordinate in hundredths, the precision of the output, as a key.
fn key(value: f64) -> i64 {
	(value * 100.0).round() as i64
}

/// The segments of the wires in one orientation, merged per value and line: wires of one value
/// share their trunks. `vertical` selects the vertical segments (as `x`, `low`, `high`), else
/// the horizontal ones (with `x` and `y` swapped).
fn merged_segments(wires: &[Wire], vertical: bool) -> Vec<Vertical> {
	let mut segments: Vec<(i64, u32, f64, f64, f64)> = Vec::new();
	for wire in wires {
		for pair in wire.points.windows(2) {
			let (a, b) = if vertical {
				(pair[0], pair[1])
			} else {
				(pair[0].transposed(), pair[1].transposed())
			};
			if (a.x - b.x).abs() <= EPSILON && (a.y - b.y).abs() > EPSILON {
				segments.push((key(a.x), wire.value, a.x, a.y.min(b.y), a.y.max(b.y)));
			}
		}
	}
	sort_by(&mut segments, |a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.3.total_cmp(&b.3)));
	let mut merged: Vec<Vertical> = Vec::with_capacity(segments.len());
	let mut last_key = None;
	for (line, value, x, low, high) in segments {
		if let Some(previous) = merged.last_mut()
			&& last_key == Some((line, value))
			&& low <= previous.high + EPSILON
		{
			previous.high = previous.high.max(high);
			continue;
		}
		last_key = Some((line, value));
		merged.push(Vertical { x, low, high, value });
	}
	merged
}

fn write_wires(out: &mut String, chart: &Chart, layout: &Layout, theme: &Theme) {
	let mut verticals = merged_segments(&layout.wires, true);
	sort_by(&mut verticals, |a, b| a.x.total_cmp(&b.x).then(a.low.total_cmp(&b.low)));
	let mut drawn = DrawnPrefixes::default();
	let _ = writeln!(out, "<g id=\"edges\" fill=\"none\" stroke-width=\"{}\">", Num(EDGE_STROKE));
	for wire in &layout.wires {
		let start = drawn.shared(wire);
		let Some(points) = wire.points.get(start..).filter(|points| points.len() >= 2) else {
			continue;
		};
		let wire = &Wire { points: points.to_vec(), ..wire.clone() };
		let color = if wire.back { theme.back_edge } else { theme.edge };
		let _ = writeln!(out, "<g>");
		if let Some(edge) = chart.edges.get(wire.edge) {
			let tooltip = match (&edge.name, &edge.shape) {
				(Some(name), Some(shape)) => format!("{name}: {shape}"),
				(Some(name), None) => name.clone(),
				(None, Some(shape)) => shape.clone(),
				(None, None) => String::new(),
			};
			if !tooltip.is_empty() {
				let _ = writeln!(out, "<title>{}</title>", Escaped(&tooltip));
			}
		}
		let (path, arrow) = wire_path(wire, &verticals);
		let _ = write!(out, "<path d=\"{path}\" stroke=\"{color}\"");
		if wire.back {
			let _ = write!(out, " stroke-dasharray=\"{BACK_EDGE_DASH}\"");
		}
		out.push_str("/>\n");
		if let Some(arrow) = arrow {
			let _ = writeln!(out, "<path d=\"{arrow}\" fill=\"{color}\"/>");
		}
		out.push_str("</g>\n");
	}
	for (point, back) in junctions(&layout.wires) {
		let color = if back { theme.back_edge } else { theme.edge };
		let _ = writeln!(
			out,
			"<circle cx=\"{}\" cy=\"{}\" r=\"{}\" fill=\"{color}\"/>",
			Num(point.x),
			Num(point.y),
			Num(JUNCTION_RADIUS)
		);
	}
	out.push_str("</g>\n");
}

/// The wires drawn so far as a trie of their points per value: wires of one value from one
/// port share their trunk, which is drawn once.
#[derive(Default)]
struct DrawnPrefixes {
	/// Child of a trie node (0 is the root of each value) by point.
	children: BTreeMap<(u32, usize, (i64, i64)), usize>,
	nodes: usize,
}

impl DrawnPrefixes {
	/// Adds a wire and returns the index of its first point to draw: the last point it shares
	/// with the wires before it.
	fn shared(&mut self, wire: &Wire) -> usize {
		let mut node = 0;
		let mut matched = 0;
		for point in &wire.points {
			let point_key = (key(point.x), key(point.y));
			match self.children.get(&(wire.value, node, point_key)) {
				Some(next) => {
					node = *next;
					matched += 1;
				}
				_ => break,
			}
		}
		let mut current = node;
		for point in wire.points.iter().skip(matched) {
			self.nodes += 1;
			self.children.insert((wire.value, current, (key(point.x), key(point.y))), self.nodes);
			current = self.nodes;
		}
		matched.saturating_sub(1)
	}
}

/// The path of a wire with rounded bends and hops over crossing vertical segments of other
/// values, and the arrowhead at its end.
fn wire_path(wire: &Wire, verticals: &[Vertical]) -> (String, Option<String>) {
	let mut points = wire.points.clone();
	let mut arrow = None;
	if wire.arrow
		&& let [.., before, tip] = points[..]
	{
		let (dx, dy) = (tip.x - before.x, tip.y - before.y);
		let length = (dx * dx + dy * dy).sqrt();
		if length > EPSILON {
			let (dx, dy) = ((tip.x - before.x) / length, (tip.y - before.y) / length);
			let shortened = ARROW_LENGTH.min(length);
			let base = Point::new(tip.x - dx * shortened, tip.y - dy * shortened);
			let (px, py) = (-dy * ARROW_WIDTH / 2.0, dx * ARROW_WIDTH / 2.0);
			arrow = Some(format!(
				"M{},{}L{},{}L{},{}Z",
				Num(tip.x),
				Num(tip.y),
				Num(base.x + px),
				Num(base.y + py),
				Num(base.x - px),
				Num(base.y - py)
			));
			if let Some(last) = points.last_mut() {
				*last = base;
			}
		}
	}
	let count = points.len();
	if count < 2 {
		return (String::new(), arrow);
	}
	// the radius of the bend at each point
	let length = |a: Point, b: Point| (a.x - b.x).abs() + (a.y - b.y).abs();
	let radius: Vec<f64> = (0..count)
		.map(|index| {
			if index == 0 || index + 1 == count {
				return 0.0;
			}
			let before = length(points[index - 1], points[index]);
			let after = length(points[index], points[index + 1]);
			EDGE_RADIUS.min(before / 2.0).min(after / 2.0)
		})
		.collect();
	let mut path = String::with_capacity(16 * count);
	let _ = write!(path, "M{},{}", Num(points[0].x), Num(points[0].y));
	for index in 0..count - 1 {
		let (a, b) = (points[index], points[index + 1]);
		let segment = length(a, b);
		if segment <= EPSILON {
			continue;
		}
		let (dx, dy) = ((b.x - a.x) / segment, (b.y - a.y) / segment);
		let start = radius[index];
		let end = segment - radius[index + 1];
		if (a.y - b.y).abs() <= EPSILON && (a.x - b.x).abs() > EPSILON {
			// hops over the verticals crossing this horizontal run
			let (low, high) = (a.x.min(b.x), a.x.max(b.x));
			let first = verticals.partition_point(|vertical| vertical.x <= low + EPSILON);
			let mut hops: Vec<f64> = verticals[first..]
				.iter()
				.take_while(|vertical| vertical.x < high - EPSILON)
				.filter(|vertical| {
					vertical.value != wire.value
						&& vertical.low < a.y - EPSILON
						&& vertical.high > a.y + EPSILON
				})
				.map(|vertical| (vertical.x - a.x) * dx)
				.filter(|distance| {
					*distance - BRIDGE_RADIUS >= start + 1.0
						&& *distance + BRIDGE_RADIUS <= end - 1.0
				})
				.collect();
			sort_by(&mut hops, f64::total_cmp);
			hops.dedup_by(|later, earlier| *later - *earlier < 2.0 * BRIDGE_RADIUS + 1.0);
			// the hop bulges up: clockwise when running right
			let sweep = if dx > 0.0 { 1 } else { 0 };
			for distance in hops {
				let before = a.x + dx * (distance - BRIDGE_RADIUS);
				let after = a.x + dx * (distance + BRIDGE_RADIUS);
				let _ = write!(
					path,
					"L{},{}A{},{} 0 0 {sweep} {},{}",
					Num(before),
					Num(a.y),
					Num(BRIDGE_RADIUS),
					Num(BRIDGE_RADIUS),
					Num(after),
					Num(a.y)
				);
			}
		}
		let stop = Point::new(a.x + dx * end, a.y + dy * end);
		let _ = write!(path, "L{},{}", Num(stop.x), Num(stop.y));
		if index + 2 < count && radius[index + 1] > 0.0 {
			let next = points[index + 2];
			let after = length(b, next);
			if after > EPSILON {
				let (nx, ny) = ((next.x - b.x) / after, (next.y - b.y) / after);
				let r = radius[index + 1];
				let _ = write!(
					path,
					"Q{},{} {},{}",
					Num(b.x),
					Num(b.y),
					Num(b.x + nx * r),
					Num(b.y + ny * r)
				);
			}
		}
	}
	(path, arrow)
}

/// The points where a value branches: three or more directions of its wires meet.
fn junctions(wires: &[Wire]) -> Vec<(Point, bool)> {
	// merged lines by value and line coordinate
	let mut verticals: BTreeMap<(u32, i64), Vec<(f64, f64)>> = BTreeMap::new();
	for line in merged_segments(wires, true) {
		verticals.entry((line.value, key(line.x))).or_default().push((line.low, line.high));
	}
	let mut horizontals: BTreeMap<(u32, i64), Vec<(f64, f64)>> = BTreeMap::new();
	for line in merged_segments(wires, false) {
		horizontals.entry((line.value, key(line.x))).or_default().push((line.low, line.high));
	}
	let mut seen: BTreeSet<(u32, i64, i64)> = BTreeSet::new();
	let mut result = Vec::new();
	for wire in wires {
		let interior = wire.points.get(1..wire.points.len().saturating_sub(1)).unwrap_or(&[]);
		for point in interior.iter().chain(wire.points.first()) {
			if !seen.insert((wire.value, key(point.x), key(point.y))) {
				continue;
			}
			// directions away from the point: down, up, right, left
			let mut directions = 0;
			for (lines, along, line) in
				[(&verticals, point.y, point.x), (&horizontals, point.x, point.y)]
			{
				let Some(intervals) = lines.get(&(wire.value, key(line))) else { continue };
				let (mut forward, mut backward) = (false, false);
				for (low, high) in intervals {
					if along >= low - 0.01 && along <= high + 0.01 {
						forward |= *high > along + 0.01;
						backward |= *low < along - 0.01;
					}
				}
				directions += usize::from(forward) + usize::from(backward);
			}
			if directions >= 3 {
				result.push((*point, wire.back));
			}
		}
	}
	sort_by(&mut result, |a, b| a.0.x.total_cmp(&b.0.x).then(a.0.y.total_cmp(&b.0.y)));
	result
}

/// The `@font-face` rules of both faces.
#[cfg(feature = "embedded-font")]
fn write_font_faces(out: &mut String) {
	use crate::font::{BOLD_FONT_DATA, FONT_FAMILY, REGULAR_FONT_DATA};
	out.push_str("<defs><style>");
	for (weight, data) in [("normal", REGULAR_FONT_DATA), ("bold", BOLD_FONT_DATA)] {
		let _ = write!(
			out,
			"@font-face{{font-family:\"{FONT_FAMILY}\";font-weight:{weight};src:url(data:font/ttf;base64,{})}}",
			base64(data)
		);
	}
	out.push_str("</style></defs>\n");
}

/// Standard base64 with padding.
#[cfg(any(feature = "embedded-font", test))]
fn base64(data: &[u8]) -> String {
	const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
	let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
	for chunk in data.chunks(3) {
		let bytes =
			[chunk[0], chunk.get(1).copied().unwrap_or(0), chunk.get(2).copied().unwrap_or(0)];
		let triple = (u32::from(bytes[0]) << 16) | (u32::from(bytes[1]) << 8) | u32::from(bytes[2]);
		for (index, shift) in [18, 12, 6, 0].into_iter().enumerate() {
			if index <= chunk.len() {
				out.push(char::from(ALPHABET[((triple >> shift) & 63) as usize]));
			} else {
				out.push('=');
			}
		}
	}
	out
}

/// A number with at most two decimals, without trailing zeros; non-finite numbers are 0.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Num(pub f64);

impl fmt::Display for Num {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		let value = self.0;
		if !value.is_finite() {
			return f.write_str("0");
		}
		let hundredths = (value * 100.0).round();
		if hundredths.abs() >= 9.0e15 {
			return f.write_str("0");
		}
		let hundredths = hundredths as i64;
		let sign = if hundredths < 0 { "-" } else { "" };
		let magnitude = hundredths.unsigned_abs();
		let (whole, fraction) = (magnitude / 100, magnitude % 100);
		match fraction {
			0 => write!(f, "{sign}{whole}"),
			fraction if fraction % 10 == 0 => write!(f, "{sign}{whole}.{}", fraction / 10),
			fraction => write!(f, "{sign}{whole}.{fraction:02}"),
		}
	}
}

/// [`Num`] as a string.
#[cfg(test)]
pub(crate) fn num(value: f64) -> String {
	Num(value).to_string()
}

/// Text escaped for XML content and attribute values; characters XML does not allow become
/// U+FFFD.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Escaped<'t>(pub &'t str);

impl fmt::Display for Escaped<'_> {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		let text = self.0;
		let mut start = 0;
		for (index, c) in text.char_indices() {
			let replacement = match c {
				'&' => "&amp;",
				'<' => "&lt;",
				'>' => "&gt;",
				'"' => "&quot;",
				'\t' | '\n' | '\r' => continue,
				c if (c as u32) < 0x20 || matches!(c, '\u{fffe}' | '\u{ffff}') => "\u{fffd}",
				_ => continue,
			};
			f.write_str(&text[start..index])?;
			f.write_str(replacement)?;
			start = index + c.len_utf8();
		}
		f.write_str(&text[start..])
	}
}

/// [`Escaped`] as a string.
#[cfg(test)]
pub(crate) fn escape(text: &str) -> String {
	Escaped(text).to_string()
}

/// An XML id for a stable id: letters, digits, `-` and `.` stay, every other character becomes
/// `_` with its code point in hex and `_`, so different stable ids give different element ids.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ElementId<'t>(pub &'t str);

impl fmt::Display for ElementId<'_> {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.write_str("n-")?;
		for c in self.0.chars() {
			if c.is_ascii_alphanumeric() || c == '-' || c == '.' {
				f.write_char(c)?;
			} else {
				write!(f, "_{:x}_", c as u32)?;
			}
		}
		Ok(())
	}
}

/// [`ElementId`] as a string.
#[cfg(test)]
pub(crate) fn element_id(id: &str) -> String {
	ElementId(id).to_string()
}

#[cfg(test)]
mod tests;
