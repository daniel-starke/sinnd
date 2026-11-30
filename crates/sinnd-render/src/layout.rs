//! Layout of a [`Chart`]: a layered layout for compound graphs with orthogonal edges. Every
//! expanded container is laid out on its own, innermost first, and becomes a box in the level of
//! its parent. An edge that crosses container borders is split at them: a value entering a
//! container passes a port on its top border, a value leaving it a port on its bottom border, and
//! all edges of one value share these ports. Each level is a flat layered layout
//! ([`level`], [`route`]); the direction of the layout only swaps the axes at the end. A
//! repeated container (a folded `for`) gets the room of its deck across and against the flow
//! ([`deck_offset`]); its entry wires run on through the deck to its border.

pub mod boxes;
mod level;
mod route;

use crate::chart::{Chart, Item, ItemId};
use crate::geometry::{Direction, Point, Rect};
use crate::text::{TextMeasure, TextStyle, Weight};
use crate::theme::{
	CHART_MARGIN, CONTAINER_PADDING, DECK_ROOM, HEADER_PADDING, STACK_OFFSET, TITLE_FONT_SIZE,
};
use boxes::{Line, NodeBox, TextBlock, edge_label, header, node_box};
use level::{LevelEdge, LevelNode, Role};
use route::{LevelLayout, simplify};
use sinnd::sort::sort_by;
use std::collections::BTreeMap;

/// Options of the layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LayoutOptions {
	pub direction: Direction,
}

/// A laid out chart. Coordinates are pixels, `y` downwards.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Layout {
	pub direction: Direction,
	pub width: f64,
	pub height: f64,
	/// The baseline position of the chart title and its text.
	pub title: Option<(Point, Line)>,
	/// The box of every item by [`ItemId`]; `None` for items that are not drawn.
	pub items: Vec<Option<Rect>>,
	/// The measured text of every drawn item by [`ItemId`].
	pub texts: Vec<Option<ItemText>>,
	pub wires: Vec<Wire>,
	pub labels: Vec<WireLabel>,
}

/// A drawn piece of an edge: within one container, from a node or border port to a node or
/// border port.
#[derive(Debug, Clone, PartialEq)]
pub struct Wire {
	/// An orthogonal polyline.
	pub points: Vec<Point>,
	/// Ends at its target: drawn with an arrowhead.
	pub arrow: bool,
	pub back: bool,
	/// The value (source item and port) it carries; wires of one value may touch.
	pub value: u32,
	/// The first chart edge it draws.
	pub edge: usize,
}

/// The label of an edge.
#[derive(Debug, Clone, PartialEq)]
pub struct WireLabel {
	/// The box of the text.
	pub rect: Rect,
	pub text: TextBlock,
	pub edge: usize,
}

/// The measured text of an item: the content of a node, or the header of an expanded container.
#[derive(Debug, Clone, PartialEq)]
pub enum ItemText {
	Node(NodeBox),
	Header(TextBlock),
}

/// The style of the chart title.
pub(crate) const TITLE_STYLE: TextStyle = TextStyle { weight: Weight::Bold, size: TITLE_FONT_SIZE };

/// The room of the chart title above the content.
fn title_height(chart: &Chart) -> f64 {
	if chart.title.is_empty() { 0.0 } else { TITLE_FONT_SIZE * 1.6 }
}

/// Lays out a chart, measuring its text with `measure`.
pub fn layout(chart: &Chart, options: &LayoutOptions, measure: &mut dyn TextMeasure) -> Layout {
	let tree = Tree::new(chart);
	let texts: Vec<Option<ItemText>> = chart
		.items
		.iter()
		.enumerate()
		.map(|(index, item)| {
			let id = ItemId(index as u32);
			if !tree.is_reached(id) {
				None
			} else if tree.is_expanded(id) {
				Some(ItemText::Header(header(item, measure)))
			} else {
				Some(ItemText::Node(node_box(item, measure)))
			}
		})
		.collect();
	let mut levels = Levels::new(chart, &tree, &texts);
	for (index, edge) in chart.edges.iter().enumerate() {
		levels.split(index, edge, measure);
	}
	let direction = options.direction;
	let mut placed: BTreeMap<usize, Placed> = BTreeMap::new();
	for container in tree.post_order() {
		let result = levels.layout_level(container, direction, &placed);
		placed.insert(level_index(container), result);
	}
	let root = placed.remove(&0).unwrap_or_default();
	let title = (!chart.title.is_empty())
		.then(|| Line::single(chart.title.clone(), TITLE_STYLE, false, measure));
	let mut layout = compose(chart, &tree, &levels, root, placed, direction, title);
	layout.texts = texts;
	layout
}

/// The drawn tree of items: reached from the roots through children lists, every item once.
struct Tree {
	parent: Vec<Option<ItemId>>,
	reached: Vec<bool>,
	/// Containers drawn with their content.
	expanded: Vec<bool>,
	/// Children of each level (index 0: the top level, `i + 1`: item `i`).
	children: Vec<Vec<ItemId>>,
}

fn level_index(level: Option<ItemId>) -> usize {
	level.map_or(0, |item| item.0 as usize + 1)
}

impl Tree {
	fn new(chart: &Chart) -> Tree {
		let count = chart.items.len();
		let mut tree = Tree {
			parent: vec![None; count],
			reached: vec![false; count],
			expanded: vec![false; count],
			children: vec![Vec::new(); count + 1],
		};
		let mut stack: Vec<(Option<ItemId>, ItemId)> =
			chart.roots.iter().rev().map(|root| (None, *root)).collect();
		let mut order = Vec::new();
		while let Some((parent, id)) = stack.pop() {
			let Some(item) = chart.item(id) else { continue };
			let index = id.0 as usize;
			if tree.reached[index] {
				continue;
			}
			tree.reached[index] = true;
			tree.parent[index] = parent;
			order.push((parent, id));
			tree.expanded[index] = item.is_container();
			if tree.expanded[index] {
				for child in item.children.iter().rev() {
					stack.push((Some(id), *child));
				}
			}
		}
		// the depth-first order keeps siblings in body order
		for (parent, id) in order {
			tree.children[level_index(parent)].push(id);
		}
		tree
	}

	fn parent(&self, id: ItemId) -> Option<ItemId> {
		self.parent.get(id.0 as usize).copied().flatten()
	}

	fn is_reached(&self, id: ItemId) -> bool {
		self.reached.get(id.0 as usize).copied().unwrap_or(false)
	}

	fn is_expanded(&self, id: ItemId) -> bool {
		self.expanded.get(id.0 as usize).copied().unwrap_or(false)
	}

	/// Returns `true` for expanded containers drawn with a deck of frames behind them.
	fn has_deck(&self, chart: &Chart, id: ItemId) -> bool {
		self.is_expanded(id) && chart.item(id).is_some_and(Item::has_deck)
	}

	/// The levels containing `id` from its parent up to the top level (`None`, last).
	fn ancestors(&self, id: ItemId) -> Vec<Option<ItemId>> {
		let mut result = Vec::new();
		let mut current = self.parent(id);
		while let Some(parent) = current {
			if result.len() > self.parent.len() {
				break;
			}
			result.push(Some(parent));
			current = self.parent(parent);
		}
		result.push(None);
		result
	}

	/// The expanded containers, every one after the containers inside it, then the top level.
	fn post_order(&self) -> Vec<Option<ItemId>> {
		let mut result = Vec::new();
		let mut stack: Vec<(Option<ItemId>, bool)> = vec![(None, false)];
		while let Some((level, done)) = stack.pop() {
			if done {
				result.push(level);
				continue;
			}
			stack.push((level, true));
			for child in self.children[level_index(level)].iter().rev() {
				if self.is_expanded(*child) {
					stack.push((Some(*child), false));
				}
			}
		}
		result
	}
}

/// A value: the source item and output port of an edge.
type ValueKey = (ItemId, Option<usize>);

/// An end of an edge within one level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum End {
	/// A node of the level.
	Item { item: ItemId, port: Option<usize> },
	/// The port of a value on the top border of a container in the level.
	ChildEntry { child: ItemId, value: u32 },
	/// The port of a value on the bottom border of a container in the level.
	ChildExit { child: ItemId, value: u32 },
	/// The port of a value on the top border of the level's own container.
	OwnEntry(u32),
	/// The port of a value on the bottom border of the level's own container.
	OwnExit(u32),
	/// The top border of the level's own container (the condition of a `while`).
	TopBorder,
}

/// An edge of one level.
#[derive(Debug, Clone)]
struct Piece {
	from: End,
	to: End,
	back: bool,
	label: Option<TextBlock>,
	value: u32,
	arrow: bool,
	edge: usize,
}

#[derive(Debug, Default)]
struct Level {
	entries: Vec<u32>,
	exits: Vec<u32>,
	pieces: Vec<Piece>,
	/// Labels shown per source end, so that a value fanning out is labelled once.
	labelled: Vec<(End, String)>,
}

/// The levels of a chart with the edges split at container borders.
struct Levels<'c> {
	chart: &'c Chart,
	tree: &'c Tree,
	texts: &'c [Option<ItemText>],
	values: BTreeMap<ValueKey, u32>,
	levels: Vec<Level>,
}

/// A laid out container (or the top level) in the layout frame, with its box at the origin.
#[derive(Debug, Default)]
struct Placed {
	across: f64,
	along: f64,
	entries: BTreeMap<u32, f64>,
	exits: BTreeMap<u32, f64>,
	/// The node boxes of the level: its children, then the rest.
	children: Vec<(ItemId, Rect)>,
	layout: LevelLayout,
}

impl<'c> Levels<'c> {
	fn new(chart: &'c Chart, tree: &'c Tree, texts: &'c [Option<ItemText>]) -> Self {
		let levels = (0..=chart.items.len()).map(|_| Level::default()).collect();
		Levels { chart, tree, texts, values: BTreeMap::new(), levels }
	}

	fn text(&self, id: ItemId) -> Option<&ItemText> {
		self.texts.get(id.0 as usize).and_then(Option::as_ref)
	}

	fn value(&mut self, key: ValueKey) -> u32 {
		let next = u32::try_from(self.values.len()).unwrap_or(u32::MAX);
		*self.values.entry(key).or_insert(next)
	}

	fn level(&mut self, level: Option<ItemId>) -> Option<&mut Level> {
		self.levels.get_mut(level_index(level))
	}

	fn ensure_entry(&mut self, container: ItemId, value: u32) {
		if let Some(level) = self.level(Some(container))
			&& !level.entries.contains(&value)
		{
			level.entries.push(value);
		}
	}

	fn ensure_exit(&mut self, container: ItemId, value: u32) {
		if let Some(level) = self.level(Some(container))
			&& !level.exits.contains(&value)
		{
			level.exits.push(value);
		}
	}

	/// Adds a piece unless the level has it already.
	fn add(&mut self, level: Option<ItemId>, mut piece: Piece) {
		let Some(level) = self.level(level) else { return };
		if let Some(label) = &piece.label {
			let text = label_text(label);
			if level.labelled.iter().any(|(end, other)| *end == piece.from && *other == text) {
				piece.label = None;
			} else {
				level.labelled.push((piece.from, text));
			}
		}
		if let Some(existing) = level.pieces.iter_mut().find(|other| {
			other.from == piece.from && other.to == piece.to && other.back == piece.back
		}) {
			// the piece ends at the target of the edge that gets the arrowhead
			if piece.arrow && !existing.arrow {
				existing.arrow = true;
				existing.edge = piece.edge;
			}
			if existing.label.is_none() {
				existing.label = piece.label;
			}
			return;
		}
		level.pieces.push(piece);
	}

	/// Splits a chart edge into the pieces of the levels it passes.
	fn split(&mut self, index: usize, edge: &crate::chart::Edge, measure: &mut dyn TextMeasure) {
		let (source, target) = (edge.from.item, edge.to.item);
		if !self.tree.is_reached(source) || !self.tree.is_reached(target) {
			return;
		}
		let value = self.value((source, edge.from.port));
		let label = edge_label(edge.name.as_deref(), edge.shape.as_deref(), measure);
		let piece = |from: End, to: End, back: bool, label: Option<TextBlock>, arrow: bool| Piece {
			from,
			to,
			back,
			label,
			value,
			arrow,
			edge: index,
		};
		if source == target {
			if !self.tree.is_expanded(source) {
				let from = End::Item { item: source, port: edge.from.port };
				let to = End::Item { item: target, port: edge.to.port };
				self.add(self.tree.parent(source), piece(from, to, true, label, true));
			}
			return;
		}
		let source_levels = self.tree.ancestors(source);
		let target_levels = self.tree.ancestors(target);
		// a value into its own container: the `while` condition, or a result leaving it
		if source_levels.contains(&Some(target)) {
			let from = self.source_end(Some(target), source, edge.from.port, value, index);
			let to = if edge.back {
				End::TopBorder
			} else {
				self.ensure_exit(target, value);
				End::OwnExit(value)
			};
			self.add(Some(target), piece(from, to, edge.back, label, true));
			return;
		}
		if target_levels.contains(&Some(source)) {
			self.ensure_entry(source, value);
			let (to, arrow) = self.target_end(Some(source), target, edge.to.port, value, index);
			self.add(Some(source), piece(End::OwnEntry(value), to, edge.back, label, arrow));
			return;
		}
		let Some(common) =
			source_levels.iter().find(|level| target_levels.contains(level)).copied()
		else {
			return;
		};
		let from = self.source_end(common, source, edge.from.port, value, index);
		let (to, arrow) = self.target_end(common, target, edge.to.port, value, index);
		self.add(common, piece(from, to, edge.back, label, arrow));
	}

	/// The end of a value in `level` for its source item inside it, with the pieces that bring
	/// it to the bottom borders of the containers in between.
	fn source_end(
		&mut self,
		level: Option<ItemId>,
		source: ItemId,
		port: Option<usize>,
		value: u32,
		edge: usize,
	) -> End {
		let mut current = source;
		let mut end = if self.tree.is_expanded(source) {
			self.ensure_exit(source, value);
			End::ChildExit { child: source, value }
		} else {
			End::Item { item: source, port }
		};
		while let Some(parent) = self.tree.parent(current) {
			if Some(parent) == level {
				break;
			}
			self.ensure_exit(parent, value);
			let piece = Piece {
				from: end,
				to: End::OwnExit(value),
				back: false,
				label: None,
				value,
				arrow: false,
				edge,
			};
			self.add(Some(parent), piece);
			end = End::ChildExit { child: parent, value };
			current = parent;
		}
		end
	}

	/// The end of a value in `level` for its target item inside it, with the pieces that bring
	/// it from the top borders of the containers in between, and whether it is the target.
	fn target_end(
		&mut self,
		level: Option<ItemId>,
		target: ItemId,
		port: Option<usize>,
		value: u32,
		edge: usize,
	) -> (End, bool) {
		let mut current = target;
		let mut end = if self.tree.is_expanded(target) {
			self.ensure_entry(target, value);
			End::ChildEntry { child: target, value }
		} else {
			End::Item { item: target, port }
		};
		let mut arrow = true;
		while let Some(parent) = self.tree.parent(current) {
			if Some(parent) == level {
				break;
			}
			self.ensure_entry(parent, value);
			let piece = Piece {
				from: End::OwnEntry(value),
				to: end,
				back: false,
				label: None,
				value,
				arrow,
				edge,
			};
			self.add(Some(parent), piece);
			end = End::ChildEntry { child: parent, value };
			arrow = false;
			current = parent;
		}
		(end, arrow)
	}

	/// Lays out one level: its children (containers as the boxes laid out before), the header
	/// and its border ports.
	fn layout_level(
		&self,
		container: Option<ItemId>,
		direction: Direction,
		placed: &BTreeMap<usize, Placed>,
	) -> Placed {
		let Some(level) = self.levels.get(level_index(container)) else { return Placed::default() };
		let children = &self.tree.children[level_index(container)];
		let header_text = match container.and_then(|id| self.text(id)) {
			Some(ItemText::Header(text)) => Some(text),
			_ => None,
		};
		let (header_across, header_along) = match header_text {
			Some(text) => header_size(text, direction),
			None => (0.0, 0.0),
		};
		let mut nodes: Vec<LevelNode> = Vec::new();
		let mut index_of: BTreeMap<End, usize> = BTreeMap::new();
		// sizes of the children in the layout frame
		for child in children {
			let Some(item) = self.chart.item(*child) else { continue };
			let deck = if self.tree.has_deck(self.chart, *child) { DECK_ROOM } else { 0.0 };
			let (across, along, fixed_ports) = match placed.get(&level_index(Some(*child))) {
				Some(placed) if self.tree.is_expanded(*child) => {
					(placed.across + deck, placed.along + deck, true)
				}
				_ => match self.text(*child) {
					Some(ItemText::Node(size)) => {
						let (across, along) = direction.frame_size(size.width, size.height);
						(across, along, false)
					}
					_ => (0.0, 0.0, false),
				},
			};
			let role = match item.kind {
				crate::chart::ItemKind::Input => Role::Source,
				crate::chart::ItemKind::Output => Role::Sink,
				_ => Role::Normal,
			};
			index_of.insert(End::Item { item: *child, port: None }, nodes.len());
			nodes.push(LevelNode { across, along, role, fixed_ports });
		}
		let child_count = nodes.len();
		if container.is_some() && direction == Direction::TopBottom {
			nodes.push(LevelNode {
				across: header_across,
				along: header_along,
				role: Role::Header,
				fixed_ports: true,
			});
		}
		let entry_along = match direction {
			Direction::TopBottom => header_along,
			Direction::LeftRight => CONTAINER_PADDING,
		};
		for value in &level.entries {
			index_of.insert(End::OwnEntry(*value), nodes.len());
			nodes.push(LevelNode {
				across: 0.0,
				along: entry_along,
				role: Role::Entry,
				fixed_ports: true,
			});
		}
		for value in &level.exits {
			index_of.insert(End::OwnExit(*value), nodes.len());
			nodes.push(LevelNode {
				across: 0.0,
				along: CONTAINER_PADDING,
				role: Role::Exit,
				fixed_ports: true,
			});
		}
		let node_of = |end: End| -> Option<usize> {
			match end {
				End::Item { item, .. } => index_of.get(&End::Item { item, port: None }).copied(),
				End::ChildEntry { child, .. } | End::ChildExit { child, .. } => {
					index_of.get(&End::Item { item: child, port: None }).copied()
				}
				End::OwnEntry(_) | End::OwnExit(_) => index_of.get(&end).copied(),
				End::TopBorder => None,
			}
		};
		// the position of an end on its node, from the center
		let offset = |end: End, output: bool| -> f64 {
			let across_of = |item: ItemId| {
				index_of
					.get(&End::Item { item, port: None })
					.map_or(0.0, |node| nodes[*node].across)
			};
			match end {
				End::Item { item, port: Some(port) } => {
					let Some(item_data) = self.chart.item(item) else { return 0.0 };
					let ports = if output { &item_data.outputs } else { &item_data.inputs };
					spread(port, ports.len(), across_of(item))
				}
				End::ChildEntry { child, value } => placed
					.get(&level_index(Some(child)))
					.and_then(|placed| placed.entries.get(&value))
					.map_or(0.0, |x| x - across_of(child) / 2.0),
				End::ChildExit { child, value } => placed
					.get(&level_index(Some(child)))
					.and_then(|placed| placed.exits.get(&value))
					.map_or(0.0, |x| x - across_of(child) / 2.0),
				_ => 0.0,
			}
		};
		let mut edges: Vec<LevelEdge> = Vec::new();
		// the pieces that became edges: pieces without nodes are dropped
		let mut kept: Vec<usize> = Vec::new();
		for (index, piece) in level.pieces.iter().enumerate() {
			let Some(from) = node_of(piece.from) else { continue };
			let to = match piece.to {
				End::TopBorder => None,
				end => match node_of(end) {
					Some(node) => Some(node),
					None => continue,
				},
			};
			let label =
				piece.label.as_ref().map(|text| direction.frame_size(text.width, text.height));
			edges.push(LevelEdge {
				from,
				from_offset: offset(piece.from, true),
				to,
				to_offset: offset(piece.to, false),
				label,
				back: piece.back || piece.to == End::TopBorder,
				value: piece.value,
			});
			kept.push(index);
		}
		let placement = level::place(&nodes, &edges);
		let mut layout = route::route(&edges, &placement);

		// the box around the content
		let bounds = layout.bounds;
		let has_top = nodes.iter().any(|node| matches!(node.role, Role::Entry | Role::Header));
		let has_bottom = !level.exits.is_empty();
		let (across_start, across_end, along_start, along_end) = match (container, direction) {
			(None, _) => (CHART_MARGIN, CHART_MARGIN, CHART_MARGIN, CHART_MARGIN),
			(Some(_), Direction::TopBottom) => (
				CONTAINER_PADDING,
				CONTAINER_PADDING,
				if has_top { 0.0 } else { CONTAINER_PADDING },
				if has_bottom { 0.0 } else { CONTAINER_PADDING },
			),
			(Some(_), Direction::LeftRight) => (
				header_across,
				CONTAINER_PADDING,
				if has_top { 0.0 } else { CONTAINER_PADDING },
				if has_bottom { 0.0 } else { CONTAINER_PADDING },
			),
		};
		let left = bounds.x - across_start;
		let top = bounds.y - along_start;
		let across = bounds.width + across_start + across_end;
		let mut along = bounds.height + along_start + along_end;
		if container.is_some() && direction == Direction::LeftRight {
			// the header runs along the top border, which is the length of the box here
			along = along.max(header_along + 2.0 * CONTAINER_PADDING);
		}
		// entry wires start where the wires of the parent end: on top of the deck
		let entry_y = match container {
			Some(id) if self.tree.has_deck(self.chart, id) => -DECK_ROOM,
			_ => 0.0,
		};
		// to the origin; border ports onto the border
		for rect in &mut layout.nodes {
			*rect = rect.translated(-left, -top);
		}
		for label in layout.labels.iter_mut().flatten() {
			*label = label.translated(-left, -top);
		}
		for (route, piece) in layout.routes.iter_mut().zip(&kept) {
			let piece = &level.pieces[*piece];
			for point in route.iter_mut() {
				point.x -= left;
				point.y -= top;
			}
			if matches!(piece.from, End::OwnEntry(_))
				&& let Some(first) = route.first_mut()
			{
				first.y = entry_y;
			}
			match piece.to {
				End::OwnExit(_) => {
					if let Some(last) = route.last_mut() {
						last.y = along;
					}
				}
				End::TopBorder => {
					if let Some(last) = route.last_mut() {
						last.y = 0.0;
					}
				}
				_ => {}
			}
			*route = simplify(std::mem::take(route));
		}
		let mut entries = BTreeMap::new();
		for value in &level.entries {
			if let Some(node) = index_of.get(&End::OwnEntry(*value)) {
				entries.insert(*value, layout.nodes[*node].center_x());
			}
		}
		let mut exits = BTreeMap::new();
		for value in &level.exits {
			if let Some(node) = index_of.get(&End::OwnExit(*value)) {
				exits.insert(*value, layout.nodes[*node].center_x());
			}
		}
		// a container with a deck lies at the start across and the end along its node, the deck
		// in the rest
		let children = children
			.iter()
			.zip(&layout.nodes[..child_count])
			.map(|(id, rect)| {
				let rect = if self.tree.has_deck(self.chart, *id) {
					Rect::new(
						rect.x,
						rect.y + DECK_ROOM,
						rect.width - DECK_ROOM,
						rect.height - DECK_ROOM,
					)
				} else {
					*rect
				};
				(*id, rect)
			})
			.collect();
		// routes and labels by piece
		let mut routes = vec![Vec::new(); level.pieces.len()];
		let mut labels = vec![None; level.pieces.len()];
		for (edge, piece) in kept.iter().enumerate() {
			routes[*piece] = std::mem::take(&mut layout.routes[edge]);
			labels[*piece] = layout.labels[edge];
		}
		layout.routes = routes;
		layout.labels = labels;
		Placed { across, along, entries, exits, children, layout }
	}
}

/// The text of a label block, for comparisons.
fn label_text(block: &TextBlock) -> String {
	let lines: Vec<String> = block.lines.iter().map(Line::text).collect();
	lines.join("\n")
}

/// The size of a container header in the layout frame: the room above the content (top to
/// bottom) or the room left of the content (left to right) and the extent of the text.
fn header_size(text: &TextBlock, direction: Direction) -> (f64, f64) {
	let height = HEADER_PADDING + text.height + if text.lines.is_empty() { 0.0 } else { 2.0 };
	match direction {
		Direction::TopBottom => (text.width, height),
		// across: the header strip above the content; along: the text length
		Direction::LeftRight => (height + CONTAINER_PADDING / 2.0, text.width),
	}
}

/// The offset of deck frame `layer` (from 1) behind a repeated container in final coordinates:
/// across and against the flow, so up and right when it runs down.
pub(crate) fn deck_offset(direction: Direction, layer: usize) -> Point {
	let distance = layer as f64 * STACK_OFFSET;
	match direction {
		Direction::TopBottom => Point::new(distance, -distance),
		Direction::LeftRight => Point::new(-distance, distance),
	}
}

/// The position of port `index` of `count` spread over a side of length `across`, from its
/// center.
fn spread(index: usize, count: usize, across: f64) -> f64 {
	if count == 0 {
		return 0.0;
	}
	-across / 2.0 + across * (index.min(count - 1) + 1) as f64 / (count + 1) as f64
}

/// Places every level at its absolute position and converts to the final coordinates.
fn compose(
	chart: &Chart,
	tree: &Tree,
	levels: &Levels<'_>,
	root: Placed,
	mut placed: BTreeMap<usize, Placed>,
	direction: Direction,
	title_line: Option<Line>,
) -> Layout {
	let mut items: Vec<Option<Rect>> = vec![None; chart.items.len()];
	let mut wires = Vec::new();
	let mut labels = Vec::new();
	let (root_across, root_along) = (root.across, root.along);
	let mut stack: Vec<(Option<ItemId>, Placed, Point)> = vec![(None, root, Point::default())];
	while let Some((container, level_placed, origin)) = stack.pop() {
		let Some(level) = levels.levels.get(level_index(container)) else { continue };
		for (id, rect) in &level_placed.children {
			let rect = rect.translated(origin.x, origin.y);
			if let Some(slot) = items.get_mut(id.0 as usize) {
				*slot = Some(rect);
			}
			if tree.is_expanded(*id)
				&& let Some(inner) = placed.remove(&level_index(Some(*id)))
			{
				stack.push((Some(*id), inner, Point::new(rect.x, rect.y)));
			}
		}
		for (index, piece) in level.pieces.iter().enumerate() {
			let Some(route) = level_placed.layout.routes.get(index) else { continue };
			if route.len() < 2 {
				continue;
			}
			let edge = piece.edge;
			wires.push(Wire {
				points: route.iter().map(|p| Point::new(p.x + origin.x, p.y + origin.y)).collect(),
				arrow: piece.arrow,
				back: piece.back,
				value: piece.value,
				edge,
			});
			if let (Some(rect), Some(text)) =
				(level_placed.layout.labels.get(index).copied().flatten(), &piece.label)
			{
				labels.push(WireLabel {
					rect: rect.translated(origin.x, origin.y),
					text: text.clone(),
					edge,
				});
			}
		}
	}
	// stable order: by first chart edge, then position
	sort_by(&mut wires, |a, b| {
		a.edge
			.cmp(&b.edge)
			.then(a.value.cmp(&b.value))
			.then_with(|| compare_points(&a.points, &b.points))
	});
	sort_by(&mut labels, |a, b| {
		a.edge.cmp(&b.edge).then(a.rect.x.total_cmp(&b.rect.x)).then(a.rect.y.total_cmp(&b.rect.y))
	});
	let (mut width, mut height) = (root_across, root_along);
	if direction == Direction::LeftRight {
		for rect in items.iter_mut().flatten() {
			*rect = rect.transposed();
		}
		for wire in &mut wires {
			for point in &mut wire.points {
				*point = point.transposed();
			}
		}
		for label in &mut labels {
			label.rect = label.rect.transposed();
		}
		(width, height) = (height, width);
	}
	let title_room = title_height(chart);
	let title = title_line
		.filter(|_| title_room > 0.0)
		.map(|line| (Point::new(CHART_MARGIN, CHART_MARGIN + TITLE_FONT_SIZE), line));
	if let Some((_, line)) = &title {
		for rect in items.iter_mut().flatten() {
			*rect = rect.translated(0.0, title_room);
		}
		for wire in &mut wires {
			for point in &mut wire.points {
				point.y += title_room;
			}
		}
		for label in &mut labels {
			label.rect = label.rect.translated(0.0, title_room);
		}
		height += title_room;
		width = width.max(line.width + 2.0 * CHART_MARGIN);
	}
	Layout { direction, width, height, title, items, texts: Vec::new(), wires, labels }
}

fn compare_points(a: &[Point], b: &[Point]) -> std::cmp::Ordering {
	for (p, q) in a.iter().zip(b) {
		let ordering = p.x.total_cmp(&q.x).then(p.y.total_cmp(&q.y));
		if ordering.is_ne() {
			return ordering;
		}
	}
	a.len().cmp(&b.len())
}

impl Layout {
	/// Problems of the layout of `chart`, empty if it is consistent: every drawn item has a
	/// finite box inside its container and the chart, siblings do not overlap, wires are
	/// orthogonal and wires with arrowheads end on the border of their target.
	pub fn problems(&self, chart: &Chart) -> Vec<String> {
		const TOLERANCE: f64 = 0.01;
		let mut problems = Vec::new();
		let finite = |rect: &Rect| {
			rect.x.is_finite()
				&& rect.y.is_finite()
				&& rect.width.is_finite()
				&& rect.height.is_finite()
		};
		let whole = Rect::new(0.0, 0.0, self.width, self.height);
		let tree = Tree::new(chart);
		for (index, item) in chart.items.iter().enumerate() {
			let id = ItemId(index as u32);
			if !tree.is_reached(id) {
				continue;
			}
			let Some(rect) = self.items.get(index).copied().flatten() else {
				problems.push(format!("`{}` has no box", item.id));
				continue;
			};
			if !finite(&rect) || rect.width < 0.0 || rect.height < 0.0 {
				problems.push(format!("`{}` has the box {rect:?}", item.id));
			}
			if !whole.contains(&rect, TOLERANCE) {
				problems.push(format!("`{}` lies outside the chart", item.id));
			}
			if let Some(parent) = tree.parent(id)
				&& let Some(outer) = self.items.get(parent.0 as usize).copied().flatten()
				&& !outer.contains(&rect, TOLERANCE)
			{
				problems.push(format!("`{}` lies outside its container", item.id));
			}
		}
		for siblings in &tree.children {
			for (index, a) in siblings.iter().enumerate() {
				for b in &siblings[index + 1..] {
					let (Some(ra), Some(rb)) = (
						self.items.get(a.0 as usize).copied().flatten(),
						self.items.get(b.0 as usize).copied().flatten(),
					) else {
						continue;
					};
					if ra.overlaps(&rb, TOLERANCE) {
						let name =
							|id: &ItemId| chart.item(*id).map_or("?", |item| item.id.as_str());
						problems.push(format!("`{}` overlaps `{}`", name(a), name(b)));
					}
				}
			}
		}
		for wire in &self.wires {
			let name = chart.edges.get(wire.edge).map_or_else(String::new, |edge| {
				let id = |item: ItemId| chart.item(item).map_or("?", |item| item.id.as_str());
				format!("{} -> {}", id(edge.from.item), id(edge.to.item))
			});
			if wire.points.len() < 2 {
				problems.push(format!("a wire of {name} has fewer than two points"));
			}
			for pair in wire.points.windows(2) {
				let (a, b) = (pair[0], pair[1]);
				if !(a.x.is_finite() && a.y.is_finite()) {
					problems.push(format!("a wire of {name} has the point {a:?}"));
				}
				if (a.x - b.x).abs() > TOLERANCE && (a.y - b.y).abs() > TOLERANCE {
					problems.push(format!("a wire of {name} has the diagonal {a:?} {b:?}"));
				}
			}
			if wire.arrow
				&& let (Some(end), Some(edge)) = (wire.points.last(), chart.edges.get(wire.edge))
				&& let Some(target) = self.items.get(edge.to.item.0 as usize).copied().flatten()
			{
				let on_side =
					|x: f64, low: f64, high: f64| x >= low - TOLERANCE && x <= high + TOLERANCE;
				let on_border = (on_side(end.x, target.x, target.right())
					&& ((end.y - target.y).abs() <= TOLERANCE
						|| (end.y - target.bottom()).abs() <= TOLERANCE))
					|| (on_side(end.y, target.y, target.bottom())
						&& ((end.x - target.x).abs() <= TOLERANCE
							|| (end.x - target.right()).abs() <= TOLERANCE));
				if !on_border {
					problems.push(format!(
						"a wire of {name} ends at {end:?} off its target {target:?}"
					));
				}
			}
		}
		problems
	}
}

#[cfg(test)]
mod tests;
