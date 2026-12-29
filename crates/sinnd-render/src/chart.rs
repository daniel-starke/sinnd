//! Chart model: what a chart shows, before layout. Items are nodes (ops, operators, layer calls,
//! parameters, constants, model inputs and outputs) and containers (expanded layers, groups,
//! clusters and the frames of `for`, `scan`, `while`, `if` and `cond` with their lanes) in a
//! tree; edges connect the ports of items and may cross container borders. Two front ends build
//! it: [`elaborated`] from the graph IR and [`definition`] from the definition view of one
//! definition. Both apply the chart annotations of spec §13.

pub mod definition;
pub mod elaborated;
mod style;
#[cfg(test)]
pub(crate) mod testing;

pub use style::Style;

use std::collections::BTreeMap;

/// An item of a [`Chart`], an index into [`Chart::items`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ItemId(pub u32);

/// A chart: items in a tree and the edges between them.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Chart {
	/// Name of the model or definition.
	pub title: String,
	/// Its docstring.
	pub doc: Option<String>,
	pub items: Vec<Item>,
	/// The top-level items in body order: inputs first, outputs last.
	pub roots: Vec<ItemId>,
	pub edges: Vec<Edge>,
}

/// A node or a container.
#[derive(Debug, Clone, PartialEq)]
pub struct Item {
	/// Unique in the chart: the stable id of the graph node (spec §15.1), or for the definition
	/// view the definition name, `/` and the binding id or op name of the node.
	pub id: String,
	pub kind: ItemKind,
	pub parent: Option<ItemId>,
	/// The items inside a container in body order; empty for nodes and collapsed containers.
	pub children: Vec<ItemId>,
	/// The main text: op or callee name, operator symbol (spec §8.5), input name, group title,
	/// loop keyword, or the text of `@label`.
	pub label: String,
	/// A second line: the callee under an `@label`, the header of a loop.
	pub subtitle: Option<String>,
	/// How often the item repeats: the iteration count of a folded `for` (`12`, or the bound
	/// in the definition view, such as `depth`), or the `@repeat(n)` of a callee (spec §13).
	/// Drawn as a `× n` chip before the label; a folded `for` frame also as a deck of frames.
	pub repeat: Option<String>,
	/// Tensor input ports, by input name of the callee.
	pub inputs: Vec<String>,
	/// Tensor output ports, by output name.
	pub outputs: Vec<String>,
	/// A container drawn as one node (`@collapsed`, expansion depth).
	pub collapsed: bool,
	/// Shared-instance identity (spec §9.2): the member path or `let` name of the instance.
	pub shared: Option<String>,
	/// `@note`
	pub note: Option<String>,
	/// `@color`: a CSS color string.
	pub color: Option<String>,
	/// Tooltip lines: id, hyper-parameters, docstring.
	pub tooltip: Vec<String>,
}

/// What an item is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ItemKind {
	/// A model or definition input.
	Input,
	/// A model or definition output.
	Output,
	/// An op call.
	Op,
	/// An operator (spec §8.5); the label is its symbol.
	Operator,
	/// Tensor indexing `x[...]`.
	Index,
	/// A static scalar used as a tensor.
	Const,
	Param,
	State,
	/// A layer call: a container with the layer body, or one node when collapsed (always in the
	/// definition view).
	Layer,
	/// `group`
	Group,
	/// The nodes of an annotated statement (spec §13).
	Cluster,
	/// A `for` frame: `count` iterations, if known. Folded frames show the body once (`× n`, see
	/// [`Item::repeat`]),
	/// unrolled ones (`@unroll`) one [`ItemKind::Iteration`] per iteration.
	For {
		count: Option<usize>,
		unrolled: bool,
	},
	/// One iteration of an unrolled `for`.
	Iteration {
		index: usize,
	},
	Scan,
	While,
	/// A static `if` of the definition view, which shows every branch (spec §2).
	If,
	/// A `cond` (spec §12.3).
	Cond,
	/// A branch of an `if` or `cond`; `pass_through` for the implicit lane of a `cond` without
	/// `else`.
	Lane {
		index: usize,
		pass_through: bool,
	},
}

impl ItemKind {
	/// Returns `true` for kinds that can contain other items.
	pub fn has_body(&self) -> bool {
		matches!(
			self,
			ItemKind::Layer
				| ItemKind::Group
				| ItemKind::Cluster
				| ItemKind::For { .. }
				| ItemKind::Iteration { .. }
				| ItemKind::Scan
				| ItemKind::While
				| ItemKind::If
				| ItemKind::Cond
				| ItemKind::Lane { .. }
		)
	}

	/// Returns `true` for loop frames, whose carried values give back-edges.
	pub fn is_loop(&self) -> bool {
		matches!(self, ItemKind::For { .. } | ItemKind::Scan | ItemKind::While)
	}
}

impl Item {
	pub(crate) fn new(id: String, kind: ItemKind, label: String) -> Self {
		Item {
			id,
			kind,
			parent: None,
			children: Vec::new(),
			label,
			subtitle: None,
			repeat: None,
			inputs: Vec::new(),
			outputs: Vec::new(),
			collapsed: false,
			shared: None,
			note: None,
			color: None,
			tooltip: Vec::new(),
		}
	}

	/// Returns `true` for a repeated `for` frame, drawn with a deck of frames behind it when
	/// expanded; other repeated items (`@repeat`) only get the `× n` chip, since their body is
	/// not repeated as a whole.
	pub fn has_deck(&self) -> bool {
		self.repeat.is_some() && matches!(self.kind, ItemKind::For { .. })
	}

	/// Returns `true` if the item is drawn as a container with its children inside.
	pub fn is_container(&self) -> bool {
		self.kind.has_body() && !self.collapsed
	}
}

/// One end of an [`Edge`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Endpoint {
	pub item: ItemId,
	/// Index into [`Item::inputs`] or [`Item::outputs`]; `None` for an item without ports for
	/// the value (collapsed containers, the condition of a frame).
	pub port: Option<usize>,
}

/// A tensor value flowing from one item to another.
#[derive(Debug, Clone, PartialEq)]
pub struct Edge {
	pub from: Endpoint,
	pub to: Endpoint,
	/// The tensor name, without the rebinding number (`x` for `x#2`).
	pub name: Option<String>,
	/// The shape, e.g. `[N, T, 768]`, if known.
	pub shape: Option<String>,
	/// A loop back-edge: a carried value from the end of an iteration to the next one.
	pub back: bool,
}

/// Options of both front ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChartOptions {
	/// Layer calls nested less deeply than this are expanded (elaborated view): 0 shows the
	/// model body with collapsed layers, 1 also the bodies of its layer calls. `@collapsed` and
	/// `@expanded` take precedence (spec §13).
	pub expand: usize,
}

impl Default for ChartOptions {
	fn default() -> Self {
		ChartOptions { expand: 1 }
	}
}

impl Chart {
	/// Returns an item.
	pub fn item(&self, id: ItemId) -> Option<&Item> {
		self.items.get(id.0 as usize)
	}

	/// Returns the item with id `id`.
	pub fn find(&self, id: &str) -> Option<ItemId> {
		let index = self.items.iter().position(|item| item.id == id)?;
		Some(ItemId(u32::try_from(index).ok()?))
	}

	/// Returns the children of a container, or the top-level items for `None`.
	pub fn children(&self, parent: Option<ItemId>) -> &[ItemId] {
		match parent {
			None => &self.roots,
			Some(id) => self.item(id).map_or(&[], |item| item.children.as_slice()),
		}
	}

	/// Adds an item below `parent` and returns its id.
	pub(crate) fn add(&mut self, mut item: Item, parent: Option<ItemId>) -> ItemId {
		let id = ItemId(u32::try_from(self.items.len()).unwrap_or(u32::MAX));
		item.parent = parent;
		self.items.push(item);
		match parent.and_then(|parent| self.items.get_mut(parent.0 as usize)) {
			Some(parent) => parent.children.push(id),
			None => self.roots.push(id),
		}
		id
	}

	pub(crate) fn item_mut(&mut self, id: ItemId) -> Option<&mut Item> {
		self.items.get_mut(id.0 as usize)
	}

	/// Moves the children of `parent` from position `from` on into `cluster`, which is added at
	/// that position (spec §13: the nodes of an annotated statement form a cluster).
	pub(crate) fn wrap(
		&mut self,
		parent: Option<ItemId>,
		from: usize,
		mut cluster: Item,
	) -> ItemId {
		let id = ItemId(u32::try_from(self.items.len()).unwrap_or(u32::MAX));
		let siblings = match parent.and_then(|parent| self.items.get_mut(parent.0 as usize)) {
			Some(parent) => &mut parent.children,
			None => &mut self.roots,
		};
		let moved: Vec<ItemId> = siblings.drain(from.min(siblings.len())..).collect();
		siblings.push(id);
		cluster.parent = parent;
		cluster.children = moved.clone();
		self.items.push(cluster);
		for child in moved {
			if let Some(child) = self.items.get_mut(child.0 as usize) {
				child.parent = Some(id);
			}
		}
		id
	}

	/// A text dump: one line per item, children indented, then one line per edge. The format is
	/// stable; golden tests use it.
	pub fn dump(&self) -> String {
		let mut out = format!("chart {}\n", self.title);
		for root in &self.roots {
			self.dump_item(&mut out, *root, 1);
		}
		for edge in &self.edges {
			let mut line = format!(
				"  edge {} -> {}",
				self.endpoint_text(edge.from, true),
				self.endpoint_text(edge.to, false)
			);
			if let Some(name) = &edge.name {
				line.push_str(&format!(" {name}"));
			}
			if let Some(shape) = &edge.shape {
				line.push_str(&format!(": {shape}"));
			}
			if edge.back {
				line.push_str(" (back)");
			}
			out.push_str(&line);
			out.push('\n');
		}
		out
	}

	fn endpoint_text(&self, endpoint: Endpoint, output: bool) -> String {
		let Some(item) = self.item(endpoint.item) else { return "?".to_owned() };
		let ports = if output { &item.outputs } else { &item.inputs };
		match endpoint.port.and_then(|port| ports.get(port)) {
			Some(port) if !port.is_empty() => format!("{}.{port}", item.id),
			_ => item.id.clone(),
		}
	}

	fn dump_item(&self, out: &mut String, id: ItemId, depth: usize) {
		let Some(item) = self.item(id) else { return };
		for _ in 0..depth {
			out.push_str("  ");
		}
		let kind = match &item.kind {
			ItemKind::Input => "input".to_owned(),
			ItemKind::Output => "output".to_owned(),
			ItemKind::Op => "op".to_owned(),
			ItemKind::Operator => "operator".to_owned(),
			ItemKind::Index => "index".to_owned(),
			ItemKind::Const => "const".to_owned(),
			ItemKind::Param => "param".to_owned(),
			ItemKind::State => "state".to_owned(),
			ItemKind::Layer => "layer".to_owned(),
			ItemKind::Group => "group".to_owned(),
			ItemKind::Cluster => "cluster".to_owned(),
			ItemKind::For { count, unrolled } => {
				let count = count.map_or_else(|| "?".to_owned(), |count| count.to_string());
				format!("for({count}{})", if *unrolled { ", unrolled" } else { "" })
			}
			ItemKind::Iteration { index } => format!("iteration({index})"),
			ItemKind::Scan => "scan".to_owned(),
			ItemKind::While => "while".to_owned(),
			ItemKind::If => "if".to_owned(),
			ItemKind::Cond => "cond".to_owned(),
			ItemKind::Lane { index, pass_through } => {
				format!("lane({index}{})", if *pass_through { ", pass-through" } else { "" })
			}
		};
		let mut line = format!("{kind} {} {:?}", item.id, item.label);
		if let Some(subtitle) = &item.subtitle {
			line.push_str(&format!(" / {subtitle:?}"));
		}
		if let Some(repeat) = &item.repeat {
			line.push_str(&format!(" repeat={repeat}"));
		}
		if !item.inputs.is_empty() || !item.outputs.is_empty() {
			line.push_str(&format!(
				" ({}) -> ({})",
				item.inputs.join(", "),
				item.outputs.join(", ")
			));
		}
		if item.collapsed {
			line.push_str(" collapsed");
		}
		if let Some(shared) = &item.shared {
			line.push_str(&format!(" shared={shared}"));
		}
		if let Some(note) = &item.note {
			line.push_str(&format!(" note={note:?}"));
		}
		if let Some(color) = &item.color {
			line.push_str(&format!(" color={color:?}"));
		}
		out.push_str(&line);
		out.push('\n');
		for child in &item.children {
			self.dump_item(out, *child, depth + 1);
		}
	}
}

/// The source and target ports of an edge.
type PortPair = (Option<usize>, Option<usize>);

/// The edges of a chart under construction, indexed for de-duplication.
#[derive(Debug, Default)]
pub(crate) struct Edges {
	/// The port pairs of the edges by source item, target item and back-edge flag.
	index: BTreeMap<(ItemId, ItemId, bool), Vec<PortPair>>,
}

impl Edges {
	/// Adds an edge to `chart` unless it repeats an edge between the same items (a value into a
	/// collapsed container reaches several nodes inside it, and the iterations of a folded `for`
	/// repeat the edges of the first one) or connects an item with itself. An edge without a port
	/// repeats any edge between the same items. Only a back-edge into an item drawn as a node
	/// (`x = x + f(x)` or `x = Block(x)` in a loop) may connect an item with itself.
	pub fn connect(&mut self, chart: &mut Chart, edge: Edge) {
		if edge.from.item == edge.to.item
			&& !(edge.back && chart.item(edge.from.item).is_some_and(|item| !item.is_container()))
		{
			return;
		}
		let ports = self.index.entry((edge.from.item, edge.to.item, edge.back)).or_default();
		let repeated = ports.iter().any(|(from, to)| {
			(*from == edge.from.port || edge.from.port.is_none())
				&& (*to == edge.to.port || edge.to.port.is_none())
		});
		if !repeated {
			ports.push((edge.from.port, edge.to.port));
			chart.edges.push(edge);
		}
	}
}

/// The `× n` count of a `@repeat(n)` value (spec §13): an int other than 1.
pub(crate) fn repeat_count(value: &sinnd::statics::Value) -> Option<String> {
	use sinnd::statics::{Int, Value};
	match value {
		Value::Int(Int::Concrete(count)) if *count <= 1 => None,
		Value::Int(count) => Some(count.to_string()),
		_ => None,
	}
}

/// The label of a call of definition `id`: its name, with the `<n>d` of its `@dims(n)` (spec §13)
/// evaluated with the static names of the call, or `?d` where `n` is not known.
///
/// @param[in] program - the program of the definition
/// @param[in] id - the callee
/// @param[in] names - the static names of the callee for the call: hyper-parameters, shape
/// symbols and `let` values
pub(crate) fn call_label(
	program: &sinnd::modules::Program,
	id: sinnd::modules::DefinitionId,
	names: &[(String, sinnd::statics::Value)],
) -> String {
	use sinnd::statics::{Int, Value};
	let Some(definition) = program.definition(id) else { return "?".to_owned() };
	let name = definition.name.name.clone();
	let Some(annotation) = sinnd::interop::annotation(definition, "dims") else { return name };
	let value = match sinnd::interop::arguments(annotation)[..] {
		[(None, expr)] => sinnd::interop::evaluate(program, id.module, names, expr).ok(),
		_ => None,
	};
	match value {
		Some(Value::Int(Int::Concrete(dims))) if dims >= 0 => format!("{name}{dims}d"),
		_ => format!("{name}?d"),
	}
}

/// The display name of a binding id: `x` for `x#2` (spec §6.2).
pub(crate) fn display_name(id: &str) -> &str {
	id.split_once('#').map_or(id, |(name, _)| name)
}
