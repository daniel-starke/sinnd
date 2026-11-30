use super::*;
use crate::chart::ChartOptions;
use crate::chart::testing::elaborated;
use crate::layout::{LayoutOptions, layout};
use crate::text::{ApproximateMeasure, TextOutline};

const MLP: &str = "import std.nn\n\nlayer Block(x: [N, D]; out: int) -> (y) {\n    y = ReLU(Linear(x, out=out))\n}\n\nmodel M(x: [N, 16]) -> (y) {\n    h = Block(x, out=32)\n    y = Linear(h, out=10)\n}\n";

#[test]
fn numbers_have_two_decimals_at_most() {
	assert_eq!(num(0.0), "0");
	assert_eq!(num(-0.0001), "0");
	assert_eq!(num(1.5), "1.5");
	assert_eq!(num(1.005), "1");
	assert_eq!(num(-12.345), "-12.35");
	assert_eq!(num(3.04), "3.04");
	assert_eq!(num(f64::NAN), "0");
	assert_eq!(num(1e300), "0");
}

#[test]
fn escaping_and_ids() {
	assert_eq!(escape("a<b & \"c\">\u{1}"), "a&lt;b &amp; &quot;c&quot;&gt;\u{fffd}");
	assert_eq!(element_id("M/for[0]/x#2"), "n-M_2f_for_5b_0_5d__2f_x_23_2");
	assert_ne!(element_id("a_b"), element_id("a/b"));
	assert_eq!(element_id("ä"), "n-_e4_");
}

#[test]
fn base64_pads() {
	assert_eq!(base64(b""), "");
	assert_eq!(base64(b"f"), "Zg==");
	assert_eq!(base64(b"fo"), "Zm8=");
	assert_eq!(base64(b"foo"), "Zm9v");
	assert_eq!(base64(b"foobar"), "Zm9vYmFy");
}

fn svg(options: &SvgOptions) -> String {
	let chart = elaborated(MLP, ChartOptions::default());
	write_svg(&chart, &layout(&chart, &LayoutOptions::default(), &mut ApproximateMeasure), options)
}

#[test]
fn svg_has_items_wires_and_tooltips_15_1() {
	let text = svg(&SvgOptions::default());
	assert!(text.starts_with("<svg xmlns=\"http://www.w3.org/2000/svg\""));
	assert!(text.ends_with("</svg>\n"));
	assert!(text.contains("<g id=\"n-M_2f_Block_2f_Linear\">"));
	assert!(text.contains("<title>M/Block\nBlock(out=32)</title>"));
	assert!(text.contains(">x: [N, 16]</text>"));
	assert!(text.contains(&format!("fill=\"{}\"", Theme::LIGHT.background)));
	assert!(!text.contains("<style>"));
	// no style sheet, only presentation attributes
	assert!(!text.contains("style="));
}

#[test]
fn defaults_are_down_and_light() {
	assert_eq!(LayoutOptions::default().direction, crate::geometry::Direction::TopBottom);
	let options = SvgOptions::default();
	assert_eq!(options.theme, Theme::LIGHT);
	assert_eq!(options.font_family, DEFAULT_FONT_FAMILIES);
}

#[test]
fn dark_theme() {
	let dark = svg(&SvgOptions { theme: Theme::DARK, ..SvgOptions::default() });
	assert!(dark.contains(&format!("fill=\"{}\"", Theme::DARK.background)));
}

#[cfg(feature = "embedded-font")]
#[test]
fn embedded_font() {
	let embedded = svg(&SvgOptions { embed_font: true, ..SvgOptions::default() });
	assert!(embedded.contains(
		"@font-face{font-family:\"DejaVu Sans\";font-weight:bold;src:url(data:font/ttf;base64,AAEAAA"
	));
}

#[test]
fn font_family_is_escaped() {
	let options =
		SvgOptions { font_family: "\"Segoe UI\", sans-serif".into(), ..SvgOptions::default() };
	assert!(svg(&options).contains("font-family=\"&quot;Segoe UI&quot;, sans-serif\""));
}

/// Outlines every text as a box of its length, except `y`.
struct BoxOutline;

impl TextOutline for BoxOutline {
	fn outline(&mut self, text: &str, _style: crate::text::TextStyle) -> Option<String> {
		(text != "y").then(|| format!("M0,0h{}v-8h-{}Z", text.len(), text.len()))
	}
}

#[test]
fn text_becomes_outlines() {
	let chart = elaborated(MLP, ChartOptions::default());
	let layout = layout(&chart, &LayoutOptions::default(), &mut ApproximateMeasure);
	let text = write_svg_with(&chart, &layout, &SvgOptions::default(), Some(&mut BoxOutline));
	assert!(text.contains("d=\"M0,0h6v-8h-6Z\"/>"), "{text}");
	// text the outliner declines stays text
	assert!(text.contains(">y</text>"));
	assert!(!text.contains(">Linear</text>"));
}

#[test]
fn wires_hop_over_crossings() {
	let wire = Wire {
		points: vec![Point::new(0.0, 10.0), Point::new(100.0, 10.0)],
		arrow: true,
		back: false,
		value: 0,
		edge: 0,
	};
	let crossing = Vertical { x: 50.0, low: 0.0, high: 20.0, value: 1 };
	let (path, arrow) = wire_path(&wire, &[crossing]);
	assert_eq!(path, "M0,10L46,10A4,4 0 0 1 54,10L93.5,10");
	assert_eq!(arrow.unwrap(), "M100,10L93.5,12.75L93.5,7.25Z");
	// no hop over the same value
	let same = Vertical { value: 0, ..crossing };
	assert_eq!(wire_path(&wire, &[same]).0, "M0,10L93.5,10");
}

#[test]
fn bends_are_rounded() {
	let wire = Wire {
		points: vec![Point::new(0.0, 0.0), Point::new(0.0, 20.0), Point::new(30.0, 20.0)],
		arrow: false,
		back: false,
		value: 0,
		edge: 0,
	};
	assert_eq!(wire_path(&wire, &[]).0, "M0,0L0,15Q0,20 5,20L30,20");
}

#[test]
fn branches_get_junction_dots() {
	let trunk = |end: f64| Wire {
		points: vec![
			Point::new(0.0, 0.0),
			Point::new(0.0, 10.0),
			Point::new(end, 10.0),
			Point::new(end, 20.0),
		],
		arrow: true,
		back: false,
		value: 3,
		edge: 0,
	};
	let dots = junctions(&[trunk(-20.0), trunk(20.0)]);
	assert_eq!(dots, [(Point::new(0.0, 10.0), false)]);
	assert!(junctions(&[trunk(20.0)]).is_empty());
}
