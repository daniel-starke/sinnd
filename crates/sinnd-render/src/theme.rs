//! The look of a chart in one place: the colors of the light and the dark theme, and every size
//! and spacing the layout and the SVG writer use (in pixels).

use crate::chart::ItemKind;

/// Font size of node labels.
pub const FONT_SIZE: f64 = 12.0;
/// Font size of subtitles, notes, badges and edge labels.
pub const SMALL_FONT_SIZE: f64 = 10.0;
/// Font size of the chart title.
pub const TITLE_FONT_SIZE: f64 = 14.0;

/// Text wider than this wraps: node labels, headers and edge labels.
pub const MAX_LABEL_WIDTH: f64 = 220.0;
pub const MAX_EDGE_LABEL_WIDTH: f64 = 160.0;

/// Padding between the border and the text of a node.
pub const NODE_PADDING_X: f64 = 9.0;
pub const NODE_PADDING_Y: f64 = 5.0;
pub const NODE_MIN_WIDTH: f64 = 40.0;
/// The smallest distance between two input or output ports of a node.
pub const PORT_SPACING: f64 = 14.0;
/// Corner radius of nodes.
pub const NODE_RADIUS: f64 = 6.0;
/// Corner radius of containers.
pub const CONTAINER_RADIUS: f64 = 8.0;
/// Offset of the second box behind a collapsed container.
pub const STACK_OFFSET: f64 = 3.0;
/// Frames drawn behind a repeated container (a folded `for`), each [`STACK_OFFSET`] further.
pub const DECK_LAYERS: usize = 2;
/// The room of the deck behind a repeated container, across and against the flow.
pub const DECK_ROOM: f64 = DECK_LAYERS as f64 * STACK_OFFSET;

/// Padding between the border of a container and its content.
pub const CONTAINER_PADDING: f64 = 8.0;
/// Space above the header text of a container.
pub const HEADER_PADDING: f64 = 5.0;

/// Distance between neighboring nodes of a layer.
pub const NODE_SPACING: f64 = 14.0;
/// Distance between an edge passing a layer and its neighbors.
pub const EDGE_SPACING: f64 = 6.0;
/// The smallest distance between two layers of nodes.
pub const LAYER_SPACING: f64 = 18.0;
/// The smallest distance between a layer of edge labels and its neighbors.
pub const LABEL_LAYER_SPACING: f64 = 4.0;
/// Distance between parallel horizontal edge runs.
pub const TRACK_SPACING: f64 = 6.0;
/// Distance between the vertical runs of back-edges right of the content.
pub const BACK_EDGE_SPACING: f64 = 8.0;
/// Distance between an edge and its label.
pub const EDGE_LABEL_GAP: f64 = 5.0;
/// Margin around the whole chart.
pub const CHART_MARGIN: f64 = 12.0;

/// Stroke widths.
pub const NODE_STROKE: f64 = 1.0;
pub const EDGE_STROKE: f64 = 1.25;
/// Corner radius of edge bends.
pub const EDGE_RADIUS: f64 = 5.0;
/// Radius of the hop of an edge over a crossing edge.
pub const BRIDGE_RADIUS: f64 = 4.0;
/// Radius of the dot where an edge branches.
pub const JUNCTION_RADIUS: f64 = 2.4;
pub const ARROW_LENGTH: f64 = 6.5;
pub const ARROW_WIDTH: f64 = 5.5;
/// The offset of the soft shadow below nodes.
pub const SHADOW_OFFSET: f64 = 1.0;
/// Padding around the text of an edge label chip.
pub const LABEL_CHIP_PADDING_X: f64 = 3.0;
pub const LABEL_CHIP_PADDING_Y: f64 = 1.0;

/// Fill and border of one kind of item.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Paint {
	pub fill: &'static str,
	pub stroke: &'static str,
	/// A dash pattern for the border.
	pub dash: Option<&'static str>,
}

/// The colors of a chart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Theme {
	pub background: &'static str,
	pub text: &'static str,
	pub muted_text: &'static str,
	pub edge: &'static str,
	pub back_edge: &'static str,
	pub badge_fill: &'static str,
	pub badge_text: &'static str,
	/// The `× n` chip of repeated items.
	pub repeat_fill: &'static str,
	pub repeat_text: &'static str,
	/// The soft shadow below nodes, drawn with [`Theme::shadow_opacity`].
	pub shadow: &'static str,
	pub shadow_opacity: &'static str,
	/// The background of edge label chips, drawn with [`Theme::label_opacity`].
	pub label_fill: &'static str,
	pub label_opacity: &'static str,
	pub io: Paint,
	pub op: Paint,
	pub operator: Paint,
	pub constant: Paint,
	pub param: Paint,
	pub state: Paint,
	pub collapsed: Paint,
	pub layer: Paint,
	pub group: Paint,
	pub cluster: Paint,
	pub frame: Paint,
	pub iteration: Paint,
	pub branch: Paint,
	pub lane: Paint,
}

const DASHED: Option<&str> = Some("5 3");
const DOTTED: Option<&str> = Some("2 2");

impl Theme {
	pub const LIGHT: Theme = Theme {
		background: "#ffffff",
		text: "#1f2328",
		muted_text: "#59636e",
		edge: "#6e7781",
		back_edge: "#8250df",
		badge_fill: "#0969da",
		badge_text: "#ffffff",
		repeat_fill: "#9a6700",
		repeat_text: "#ffffff",
		shadow: "#1f2328",
		shadow_opacity: "0.07",
		label_fill: "#ffffff",
		label_opacity: "0.9",
		io: Paint { fill: "#fff5d1", stroke: "#bf8700", dash: None },
		op: Paint { fill: "#eaf3ff", stroke: "#6ea0dc", dash: None },
		operator: Paint { fill: "#fff1e6", stroke: "#dd8a4f", dash: None },
		constant: Paint { fill: "#f6f8fa", stroke: "#afb8c1", dash: None },
		param: Paint { fill: "#e9f7ed", stroke: "#57ab6d", dash: None },
		state: Paint { fill: "#f7eefd", stroke: "#a475d1", dash: None },
		collapsed: Paint { fill: "#d8e9ff", stroke: "#3b7fd4", dash: None },
		layer: Paint { fill: "#f7faff", stroke: "#bccfe8", dash: None },
		group: Paint { fill: "none", stroke: "#afb8c1", dash: DASHED },
		cluster: Paint { fill: "none", stroke: "#c4cbd2", dash: DOTTED },
		frame: Paint { fill: "#fffaf0", stroke: "#d6b66f", dash: None },
		iteration: Paint { fill: "#fffdf8", stroke: "#e2cb98", dash: DASHED },
		branch: Paint { fill: "#faf7ff", stroke: "#b49ce0", dash: None },
		lane: Paint { fill: "#fdfcff", stroke: "#cbbbe8", dash: DASHED },
	};

	pub const DARK: Theme = Theme {
		background: "#0d1117",
		text: "#e6edf3",
		muted_text: "#9198a1",
		edge: "#8b949e",
		back_edge: "#bc8cff",
		badge_fill: "#1f6feb",
		badge_text: "#ffffff",
		repeat_fill: "#d29922",
		repeat_text: "#0d1117",
		shadow: "#000000",
		shadow_opacity: "0.35",
		label_fill: "#0d1117",
		label_opacity: "0.9",
		io: Paint { fill: "#332a0a", stroke: "#c69026", dash: None },
		op: Paint { fill: "#0f2742", stroke: "#4d8fd8", dash: None },
		operator: Paint { fill: "#35210f", stroke: "#d9824a", dash: None },
		constant: Paint { fill: "#1c2128", stroke: "#57606a", dash: None },
		param: Paint { fill: "#0f3320", stroke: "#3fa35a", dash: None },
		state: Paint { fill: "#2d1b42", stroke: "#a878e0", dash: None },
		collapsed: Paint { fill: "#12345a", stroke: "#6cb0f7", dash: None },
		layer: Paint { fill: "#101824", stroke: "#2f5d91", dash: None },
		group: Paint { fill: "none", stroke: "#57606a", dash: DASHED },
		cluster: Paint { fill: "none", stroke: "#444c56", dash: DOTTED },
		frame: Paint { fill: "#1a160a", stroke: "#8e6f2a", dash: None },
		iteration: Paint { fill: "#16130a", stroke: "#6c5624", dash: DASHED },
		branch: Paint { fill: "#171324", stroke: "#7a62b0", dash: None },
		lane: Paint { fill: "#13101c", stroke: "#5b4a85", dash: DASHED },
	};

	/// The paint of an item; `collapsed` for containers drawn as one node.
	pub fn paint(&self, kind: &ItemKind, collapsed: bool) -> Paint {
		match kind {
			ItemKind::Input | ItemKind::Output => self.io,
			ItemKind::Op => self.op,
			ItemKind::Operator | ItemKind::Index => self.operator,
			ItemKind::Const => self.constant,
			ItemKind::Param => self.param,
			ItemKind::State => self.state,
			_ if collapsed => self.collapsed,
			ItemKind::Layer => self.layer,
			ItemKind::Group => self.group,
			ItemKind::Cluster => self.cluster,
			ItemKind::For { .. } | ItemKind::Scan | ItemKind::While => self.frame,
			ItemKind::Iteration { .. } => self.iteration,
			ItemKind::If | ItemKind::Cond => self.branch,
			ItemKind::Lane { .. } => self.lane,
		}
	}
}

impl Default for Theme {
	fn default() -> Self {
		Theme::LIGHT
	}
}
