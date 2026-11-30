//! Points, rectangles and the flow direction of a layout.

/// A point; `y` grows downwards as in SVG.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Point {
	pub x: f64,
	pub y: f64,
}

impl Point {
	pub fn new(x: f64, y: f64) -> Self {
		Point { x, y }
	}

	/// The point with `x` and `y` swapped.
	pub(crate) fn transposed(self) -> Point {
		Point { x: self.y, y: self.x }
	}
}

/// A rectangle given by its top-left corner and size.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Rect {
	pub x: f64,
	pub y: f64,
	pub width: f64,
	pub height: f64,
}

impl Rect {
	pub fn new(x: f64, y: f64, width: f64, height: f64) -> Self {
		Rect { x, y, width, height }
	}

	/// The rectangle of the given size around a center.
	pub(crate) fn centered(center_x: f64, center_y: f64, width: f64, height: f64) -> Self {
		Rect { x: center_x - width / 2.0, y: center_y - height / 2.0, width, height }
	}

	pub fn right(&self) -> f64 {
		self.x + self.width
	}

	pub fn bottom(&self) -> f64 {
		self.y + self.height
	}

	pub fn center_x(&self) -> f64 {
		self.x + self.width / 2.0
	}

	pub fn center_y(&self) -> f64 {
		self.y + self.height / 2.0
	}

	/// The smallest rectangle containing both.
	pub(crate) fn union(&self, other: &Rect) -> Rect {
		let x = self.x.min(other.x);
		let y = self.y.min(other.y);
		Rect {
			x,
			y,
			width: self.right().max(other.right()) - x,
			height: self.bottom().max(other.bottom()) - y,
		}
	}

	pub(crate) fn translated(&self, dx: f64, dy: f64) -> Rect {
		Rect { x: self.x + dx, y: self.y + dy, ..*self }
	}

	/// The rectangle with `x` and `y` swapped.
	pub(crate) fn transposed(&self) -> Rect {
		Rect { x: self.y, y: self.x, width: self.height, height: self.width }
	}

	/// Returns `true` if `other` lies inside `self`, borders included, up to `tolerance`.
	pub fn contains(&self, other: &Rect, tolerance: f64) -> bool {
		other.x >= self.x - tolerance
			&& other.y >= self.y - tolerance
			&& other.right() <= self.right() + tolerance
			&& other.bottom() <= self.bottom() + tolerance
	}

	/// Returns `true` if the interiors of both rectangles overlap by more than `tolerance`.
	pub fn overlaps(&self, other: &Rect, tolerance: f64) -> bool {
		self.x + tolerance < other.right()
			&& other.x + tolerance < self.right()
			&& self.y + tolerance < other.bottom()
			&& other.y + tolerance < self.bottom()
	}
}

/// The direction the data flows in: from the inputs to the outputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Direction {
	/// Inputs at the top, outputs at the bottom.
	#[default]
	TopBottom,
	/// Inputs on the left, outputs on the right.
	LeftRight,
}

impl Direction {
	/// Converts a width and height into the layout frame, where the layers always run from top
	/// to bottom: `(across, along)`, the extent across the flow and along it.
	pub(crate) fn frame_size(self, width: f64, height: f64) -> (f64, f64) {
		match self {
			Direction::TopBottom => (width, height),
			Direction::LeftRight => (height, width),
		}
	}
}
