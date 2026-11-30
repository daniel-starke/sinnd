//! PNG output: rasterizes the SVG of `sinnd-render` with resvg. Text uses only the embedded font
//! subsets, loaded from memory (no system fonts), so a PNG does not depend on the fonts of the
//! machine that draws it.

use resvg::tiny_skia::{Pixmap, Transform};
use resvg::usvg::{Options, Tree};
use sinnd_render::font::{BOLD_FONT_DATA, FONT_FAMILY, REGULAR_FONT_DATA};
use std::fmt;

/// A failed conversion.
#[derive(Debug, Clone, PartialEq)]
pub enum PngError {
	/// resvg rejected the SVG (a bug of the SVG writer).
	Svg(String),
	/// The image would have more pixels than allowed.
	TooLarge { width: u64, height: u64 },
	/// Encoding the pixels failed.
	Encode(String),
}

impl fmt::Display for PngError {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			PngError::Svg(message) => write!(f, "cannot rasterize the chart: {message}"),
			PngError::TooLarge { width, height } => write!(
				f,
				"the chart is too large for a PNG ({width} × {height} pixels); use a smaller `--scale` or SVG"
			),
			PngError::Encode(message) => write!(f, "cannot encode the PNG: {message}"),
		}
	}
}

impl std::error::Error for PngError {}

/// Returns the usvg options with the embedded font as the only font, also for `sans-serif`.
fn options() -> Options<'static> {
	let mut options = Options { font_family: FONT_FAMILY.to_owned(), ..Options::default() };
	let fonts = options.fontdb_mut();
	fonts.load_font_data(REGULAR_FONT_DATA.to_vec());
	fonts.load_font_data(BOLD_FONT_DATA.to_vec());
	fonts.set_sans_serif_family(FONT_FAMILY);
	options
}

/// Rasterizes an SVG of `sinnd-render` into a PNG with `scale` pixels per SVG unit.
///
/// @param[in] svg - SVG text
/// @param[in] scale - pixels per SVG unit, positive and finite
/// @param[in] max_pixels - largest allowed width × height
pub fn svg_to_png(svg: &str, scale: f64, max_pixels: u64) -> Result<Vec<u8>, PngError> {
	let tree = Tree::from_str(svg, &options()).map_err(|error| PngError::Svg(error.to_string()))?;
	let size = tree.size();
	let pixels = |length: f32| {
		let length = (f64::from(length) * scale).ceil();
		// saturating float-to-int cast; NaN gives 0
		(length as u64).max(1)
	};
	let (width, height) = (pixels(size.width()), pixels(size.height()));
	let too_large = PngError::TooLarge { width, height };
	if width.checked_mul(height).is_none_or(|count| count > max_pixels) {
		return Err(too_large);
	}
	let (Ok(pixmap_width), Ok(pixmap_height)) = (u32::try_from(width), u32::try_from(height))
	else {
		return Err(too_large);
	};
	let Some(mut pixmap) = Pixmap::new(pixmap_width, pixmap_height) else {
		return Err(too_large);
	};
	// usvg works in f32; the scale is rounded once
	let factor = scale as f32;
	resvg::render(&tree, Transform::from_scale(factor, factor), &mut pixmap.as_mut());
	pixmap.encode_png().map_err(|error| PngError::Encode(error.to_string()))
}

#[cfg(test)]
mod tests {
	use super::*;

	const SVG: &str = "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"40\" height=\"20\" font-family=\"DejaVu Sans, Verdana, sans-serif\"><rect width=\"40\" height=\"20\" fill=\"#ffffff\"/><text x=\"2\" y=\"15\" font-weight=\"bold\">Ab</text></svg>";

	#[test]
	fn loads_only_the_embedded_faces() {
		let options = options();
		let faces: Vec<_> = options
			.fontdb
			.faces()
			.map(|face| (face.families[0].0.clone(), face.weight.0, face.post_script_name.clone()))
			.collect();
		assert_eq!(
			faces,
			[
				(FONT_FAMILY.to_owned(), 400, "DejaVuSans".to_owned()),
				(FONT_FAMILY.to_owned(), 700, "DejaVuSans-Bold".to_owned()),
			]
		);
	}

	#[test]
	fn draws_text_at_the_scale() {
		let png = svg_to_png(SVG, 2.0, 1 << 20).unwrap();
		let pixmap = Pixmap::decode_png(&png).unwrap();
		assert_eq!((pixmap.width(), pixmap.height()), (80, 40));
		let dark = pixmap.pixels().iter().filter(|pixel| pixel.red() < 128).count();
		assert!(dark > 40, "the text was not drawn ({dark} dark pixels)");
	}

	#[test]
	fn rejects_too_large_images() {
		assert_eq!(svg_to_png(SVG, 2.0, 3199), Err(PngError::TooLarge { width: 80, height: 40 }));
		assert!(matches!(svg_to_png(SVG, 1e30, u64::MAX), Err(PngError::TooLarge { .. })));
	}

	#[test]
	fn reports_invalid_svgs() {
		assert!(matches!(svg_to_png("<svg", 1.0, 1 << 20), Err(PngError::Svg(_))));
	}
}
