//! SiNND renderer library: chart model from the definition view or the graph IR, layered layout
//! for compound graphs and SVG writer. Text is measured through [`text::TextMeasure`]: with the
//! metrics of the embedded font ([`font::EmbeddedFont`], feature `embedded-font`, on by default),
//! so the layout needs no font engine, or with a measure of the host. The SVG writer can draw
//! text as glyph outlines of the host ([`text::TextOutline`]).

#![forbid(unsafe_code)]

pub mod chart;
#[cfg(feature = "embedded-font")]
pub mod font;
#[cfg(feature = "embedded-font")]
mod font_metrics;
pub mod geometry;
pub mod layout;
pub mod svg;
pub mod text;
pub mod theme;

pub use geometry::Direction;
pub use layout::{Layout, LayoutOptions, layout};
pub use svg::{SvgOptions, write_svg, write_svg_with};
pub use text::{TextMeasure, TextOutline};
pub use theme::Theme;

/// Lays out a chart with the embedded font and writes its SVG.
#[cfg(feature = "embedded-font")]
pub fn render_svg(
	chart: &chart::Chart,
	layout_options: &LayoutOptions,
	svg_options: &SvgOptions,
) -> String {
	let layout = layout(chart, layout_options, &mut font::EmbeddedFont);
	write_svg(chart, &layout, svg_options)
}
