//! Chart of an elaborated model from the graph IR (spec §15.1). Every graph node becomes an item
//! with its stable id, except `param`/`state` nodes no node reads as a tensor input (the
//! parameters of op calls) and nodes hidden by `@hidden`, whose inputs pass through to their
//! consumers. Layer calls expand to containers up to [`ChartOptions::expand`] levels; a collapsed
//! container stands for every node inside it. A `for` is folded to one copy of its body (`× n`)
//! when all iterations have the same structure and it is not `@unroll`; values carried from one
//! iteration to the next become back-edges, like the carried values of `scan` and `while`.

use super::{
	Chart, ChartOptions, Edge, Edges, Endpoint, Item, ItemId, ItemKind, Style, call_label,
	display_name,
};
use sinnd::graph::{Graph, LoopBody, NodeId, NodeKind, Producer, ValueId};
use sinnd::modules::{DefinitionId, Program};
use sinnd::statics::{Int, RangeValue, TensorIndex, Value};
use std::collections::BTreeSet;

/// Builds the chart of an elaborated model.
///
/// @param[in] graph - the elaborated model
/// @param[in] program - the program it was elaborated from, for callee names and annotations
/// @param[in] options - expansion depth
pub fn elaborated_chart(graph: &Graph, program: &Program, options: &ChartOptions) -> Chart {
	let count = graph.nodes.len();
	let mut builder = Builder {
		graph,
		program,
		options,
		chart: Chart { title: graph.name.clone(), doc: graph.doc.clone(), ..Chart::default() },
		rep: vec![None; count],
		own: vec![false; count],
		hidden: vec![false; count],
		item_node: Vec::new(),
		consumed: graph
			.nodes
			.iter()
			.flat_map(|node| node.inputs.iter().filter_map(|input| input.value))
			.chain(graph.outputs.iter().map(|(_, value)| *value))
			.collect(),
		folded: BTreeSet::new(),
		edges: Edges::default(),
	};
	for root in &graph.roots {
		builder.build(*root, None, 0);
	}
	let outputs: Vec<(String, ValueId, ItemId)> = graph
		.outputs
		.iter()
		.map(|(name, value)| {
			let mut item =
				Item::new(format!("{}/output:{name}", graph.name), ItemKind::Output, name.clone());
			item.inputs.push(name.clone());
			(name.clone(), *value, builder.chart.add(item, None))
		})
		.collect();
	builder.connect_all();
	for (_, value, item) in outputs {
		builder.connect_value(value, Endpoint { item, port: Some(0) }, None);
	}
	builder.chart
}

struct Builder<'a> {
	graph: &'a Graph,
	program: &'a Program,
	options: &'a ChartOptions,
	chart: Chart,
	/// The item that shows each graph node; `None` for hidden and left-out nodes.
	rep: Vec<Option<NodeRep>>,
	/// `true` if the node has its own item (not a collapsed container around it).
	own: Vec<bool>,
	/// `@hidden` nodes and their descendants.
	hidden: Vec<bool>,
	/// The graph node of every item.
	item_node: Vec<NodeId>,
	/// Every value some node reads as a tensor input, or a model output.
	consumed: BTreeSet<ValueId>,
	/// The folded `for` nodes.
	folded: BTreeSet<NodeId>,
	edges: Edges,
}

type NodeRep = ItemId;

/// Where an edge starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Source {
	endpoint: Endpoint,
	/// The producing graph node.
	node: NodeId,
	/// Reached through a carried value of `scan`/`while` from the end of an iteration.
	back: bool,
}

impl Builder<'_> {
	fn index(id: NodeId) -> usize {
		id.0 as usize
	}

	fn definition_name(&self, id: DefinitionId) -> String {
		self.program.definition(id).map_or_else(|| "?".to_owned(), |d| d.name.name.clone())
	}

	/// The count of the `@repeat(n)` of a callee (spec §13), evaluated with the static names of
	/// the call.
	fn repeat(&self, id: DefinitionId, names: &[(String, Value)]) -> Option<String> {
		let definition = self.program.definition(id)?;
		let annotation = sinnd::interop::annotation(definition, "repeat")?;
		let [(None, expr)] = sinnd::interop::arguments(annotation)[..] else { return None };
		let value = sinnd::interop::evaluate(self.program, id.module, names, expr).ok()?;
		super::repeat_count(&value)
	}

	fn definition_style(&self, id: DefinitionId) -> Style {
		self.program.definition(id).map_or_else(Style::default, |d| Style::from_ast(&d.annotations))
	}

	/// The name of the output port of a value: the output name of a multi-output node
	/// (`M/LSTMCell:h`), else empty.
	fn port_name(&self, value: ValueId) -> String {
		let name = self.graph.value(value).map_or("", |info| info.name.as_str());
		name.rsplit_once(':').map_or_else(String::new, |(_, output)| output.to_owned())
	}

	/// The edge label of a value: its binding name, or `None` for values of anonymous op nodes
	/// (named after their op, spec §15.1).
	fn value_label(&self, value: ValueId) -> Option<String> {
		let info = self.graph.value(value)?;
		if let Some((_, output)) = info.name.rsplit_once(':') {
			return Some(output.to_owned());
		}
		let segment = info.name.rsplit('/').next().unwrap_or(&info.name);
		let base = display_name(segment);
		if let Producer::Node { node, .. } = info.producer {
			let anonymous = match self.graph.node(node).map(|node| &node.kind) {
				Some(NodeKind::Op { definition, .. }) => base == self.definition_name(*definition),
				Some(NodeKind::Index { .. }) => base == "Index",
				Some(NodeKind::Rearrange { .. }) => base == sinnd::rearrange::NAME,
				Some(NodeKind::Const { .. }) => true,
				_ => false,
			};
			if anonymous {
				return None;
			}
		}
		Some(base.to_owned())
	}

	fn add_item(&mut self, node: NodeId, item: Item, parent: Option<ItemId>) -> ItemId {
		let id = self.chart.add(item, parent);
		self.item_node.push(node);
		if let Some(slot) = self.rep.get_mut(Self::index(node)) {
			*slot = Some(id);
		}
		if let Some(slot) = self.own.get_mut(Self::index(node)) {
			*slot = true;
		}
		id
	}

	/// Maps `node` and its descendants to `item` (a collapsed container), or hides them.
	fn map_subtree(&mut self, node: NodeId, item: Option<ItemId>) {
		let mut pending = vec![node];
		while let Some(current) = pending.pop() {
			let index = Self::index(current);
			if index >= self.rep.len() {
				continue;
			}
			if current != node || item.is_none() {
				self.rep[index] = item;
				self.own[index] = false;
			}
			if item.is_none() {
				self.hidden[index] = true;
			}
			if let Some(graph_node) = self.graph.node(current) {
				pending.extend(graph_node.children.iter().copied());
			}
		}
	}

	fn tooltip(
		&self,
		node: NodeId,
		callee: Option<String>,
		hparams: &[(String, Value)],
	) -> Vec<String> {
		let Some(graph_node) = self.graph.node(node) else { return Vec::new() };
		let mut lines = vec![graph_node.id.clone()];
		if let Some(callee) = callee {
			let args: Vec<String> =
				hparams.iter().map(|(name, value)| format!("{name}={value}")).collect();
			lines.push(if args.is_empty() {
				callee
			} else {
				format!("{callee}({})", args.join(", "))
			});
		}
		if let Some(doc) = &graph_node.doc {
			lines.extend(doc.lines().map(str::to_owned));
		}
		lines
	}

	fn shared_path(&self, instance: Option<sinnd::graph::InstanceId>) -> Option<String> {
		let instance = self.graph.instance(instance?)?;
		instance.shared.then(|| instance.path.clone())
	}

	fn build_children(&mut self, children: &[NodeId], parent: Option<ItemId>, depth: usize) {
		for child in children {
			self.build(*child, parent, depth);
		}
	}

	/// Builds the item of `node` below `parent`; `depth` counts the expanded layers around it.
	fn build(&mut self, node: NodeId, parent: Option<ItemId>, depth: usize) {
		let Some(graph_node) = self.graph.node(node) else { return };
		let mut style = Style::from_graph(&graph_node.annotations);
		if let NodeKind::Op { definition, .. } | NodeKind::Layer { definition, .. } =
			&graph_node.kind
		{
			style = style.or(&self.definition_style(*definition));
		}
		if style.hidden {
			self.map_subtree(node, None);
			return;
		}
		let id = graph_node.id.clone();
		let input_names: Vec<String> =
			graph_node.inputs.iter().map(|input| input.name.clone()).collect();
		let output_names: Vec<String> =
			graph_node.outputs.iter().map(|value| self.port_name(*value)).collect();
		let mut item = match &graph_node.kind {
			NodeKind::Input { name } => {
				let mut item = Item::new(id, ItemKind::Input, name.clone());
				item.outputs.push(name.clone());
				item
			}
			NodeKind::Const { value } => {
				let mut item = Item::new(id, ItemKind::Const, value.to_string());
				item.outputs.push(String::new());
				item
			}
			NodeKind::Param { kind, name, member_path, .. } => {
				if !graph_node.outputs.iter().any(|value| self.consumed.contains(value)) {
					return;
				}
				let item_kind = match kind {
					sinnd::ast::ParamKind::Param => ItemKind::Param,
					sinnd::ast::ParamKind::State => ItemKind::State,
				};
				let mut item = Item::new(id.clone(), item_kind, name.clone());
				item.outputs.push(name.clone());
				item.tooltip = vec![id, member_path.clone()];
				item
			}
			NodeKind::Op { definition, instance, operator, hparams, statics, .. } => {
				let callee = self.definition_name(*definition);
				let names: Vec<(String, Value)> =
					hparams.iter().chain(statics.iter()).cloned().collect();
				let (kind, label) = match operator {
					Some(symbol) => (ItemKind::Operator, symbol.clone()),
					None => (ItemKind::Op, call_label(self.program, *definition, &names)),
				};
				let mut item = Item::new(id, kind, label);
				item.inputs = input_names;
				item.outputs = output_names;
				item.shared = self.shared_path(*instance);
				item.tooltip = self.tooltip(node, Some(callee), hparams);
				item.repeat = self.repeat(*definition, &names);
				item
			}
			NodeKind::Index { indices } => {
				let parts: Vec<String> = indices
					.iter()
					.map(|index| match index {
						TensorIndex::Single(value) => value.to_string(),
						TensorIndex::Slice { range, to_end } => range_label(range, *to_end),
						TensorIndex::Full => ":".to_owned(),
						TensorIndex::Rest => "...".to_owned(),
					})
					.collect();
				let mut item = Item::new(id, ItemKind::Index, format!("[{}]", parts.join(", ")));
				item.inputs = input_names;
				item.outputs = output_names;
				item
			}
			NodeKind::Rearrange { from, to } => {
				let name = sinnd::rearrange::NAME;
				let mut item = Item::new(id.clone(), ItemKind::Op, name.to_owned());
				item.inputs = input_names;
				item.outputs = output_names;
				let from = sinnd::rearrange::display_pattern(from);
				let to = sinnd::rearrange::display_pattern(to);
				item.tooltip = vec![id, format!("{name}({from} -> {to})")];
				item
			}
			NodeKind::Layer { definition, instance, hparams, statics } => {
				let callee = self.definition_name(*definition);
				let names: Vec<(String, Value)> =
					hparams.iter().chain(statics.iter()).cloned().collect();
				let label = call_label(self.program, *definition, &names);
				let mut item = Item::new(id, ItemKind::Layer, label);
				item.inputs = input_names;
				item.outputs = output_names;
				item.shared = self.shared_path(Some(*instance));
				item.tooltip = self.tooltip(node, Some(callee), hparams);
				item.collapsed = style.collapsed.unwrap_or(depth >= self.options.expand);
				item.repeat = self.repeat(*definition, hparams);
				item
			}
			NodeKind::For { count } => {
				let folded = !style.unroll && self.foldable(node);
				let mut item = Item::new(
					id,
					ItemKind::For { count: Some(*count), unrolled: !folded },
					"for".to_owned(),
				);
				if folded {
					item.repeat = Some(count.to_string());
					self.folded.insert(node);
				}
				item.collapsed = style.collapsed.unwrap_or(false);
				item
			}
			NodeKind::Iteration { index } => {
				Item::new(id, ItemKind::Iteration { index: *index }, format!("[{index}]"))
			}
			NodeKind::Scan { axis, reverse, .. } => {
				let mut item = Item::new(id, ItemKind::Scan, "scan".to_owned());
				let mut options = vec![format!("axis={axis}")];
				if matches!(reverse, Value::Bool(Some(true))) {
					options.push("reverse=true".to_owned());
				}
				item.subtitle = Some(options.join(", "));
				item.inputs = input_names;
				item.outputs = output_names;
				item.collapsed = style.collapsed.unwrap_or(false);
				item
			}
			NodeKind::While { max, .. } => {
				let mut item = Item::new(id, ItemKind::While, "while".to_owned());
				item.subtitle = max.as_ref().map(|max| format!("max={max}"));
				item.inputs = input_names;
				item.outputs = output_names;
				item.collapsed = style.collapsed.unwrap_or(false);
				item
			}
			NodeKind::Cond { .. } => {
				let mut item = Item::new(id, ItemKind::Cond, "cond".to_owned());
				item.inputs = input_names;
				item.outputs = output_names;
				item.collapsed = style.collapsed.unwrap_or(false);
				item
			}
			NodeKind::Lane { index } => {
				let conditions = graph_node
					.parent
					.and_then(|parent| self.graph.node(parent))
					.map_or(0, |cond| cond.inputs.len());
				let pass_through = *index >= conditions && graph_node.children.is_empty();
				let label = if *index < conditions {
					let condition = graph_node
						.parent
						.and_then(|parent| self.graph.node(parent))
						.and_then(|cond| cond.inputs.get(*index))
						.and_then(|input| input.value)
						.and_then(|value| self.value_label(value));
					condition.unwrap_or_else(|| format!("[{index}]"))
				} else if pass_through {
					"pass-through".to_owned()
				} else {
					"else".to_owned()
				};
				Item::new(id, ItemKind::Lane { index: *index, pass_through }, label)
			}
			NodeKind::Group { title } => {
				let mut item = Item::new(id, ItemKind::Group, title.clone());
				item.collapsed = style.collapsed.unwrap_or(false);
				item
			}
			NodeKind::Cluster => {
				let mut item = Item::new(id, ItemKind::Cluster, String::new());
				item.collapsed = style.collapsed.unwrap_or(false);
				item
			}
		};
		style.decorate(&mut item);
		if item.tooltip.is_empty() {
			item.tooltip = self.tooltip(node, None, &[]);
		}
		let collapsed = item.collapsed;
		let item_id = self.add_item(node, item, parent);
		if collapsed {
			self.map_subtree(node, Some(item_id));
			return;
		}
		let children = graph_node.children.clone();
		match &graph_node.kind {
			NodeKind::Layer { .. } => self.build_children(&children, Some(item_id), depth + 1),
			NodeKind::For { .. } if self.folded.contains(&node) => {
				// spec §15.1: a folded `for` shows its first iteration; the others map onto it
				let Some(first) = children.first() else { return };
				let body = self.graph.node(*first).map(|n| n.children.clone()).unwrap_or_default();
				self.build_children(&body, Some(item_id), depth);
				let first_nodes = self.descendants(*first);
				for iteration in children.iter().skip(1) {
					for (node, counterpart) in
						self.descendants(*iteration).into_iter().zip(&first_nodes)
					{
						let (index, other) = (Self::index(node), Self::index(*counterpart));
						if index < self.rep.len() && other < self.rep.len() {
							self.rep[index] = self.rep[other];
							self.own[index] = self.own[other];
							self.hidden[index] = self.hidden[other];
						}
					}
				}
			}
			_ => self.build_children(&children, Some(item_id), depth),
		}
	}

	/// The descendants of `node` in pre-order, without `node`.
	fn descendants(&self, node: NodeId) -> Vec<NodeId> {
		let mut out = Vec::new();
		let mut pending: Vec<NodeId> = self
			.graph
			.node(node)
			.map(|n| n.children.iter().rev().copied().collect())
			.unwrap_or_default();
		while let Some(current) = pending.pop() {
			out.push(current);
			if let Some(graph_node) = self.graph.node(current) {
				pending.extend(graph_node.children.iter().rev().copied());
			}
		}
		out
	}

	/// A `for` folds if every iteration has the same nodes (ids relative to the iteration, kinds,
	/// annotations) as the first one.
	fn foldable(&self, node: NodeId) -> bool {
		let Some(for_node) = self.graph.node(node) else { return false };
		let shape_of = |iteration: NodeId| -> Option<Vec<(String, String)>> {
			let prefix = self.graph.node(iteration)?.id.clone();
			self.descendants(iteration)
				.into_iter()
				.map(|id| {
					let n = self.graph.node(id)?;
					let relative = n.id.strip_prefix(&prefix)?.to_owned();
					let kind = match &n.kind {
						NodeKind::Op { definition, operator, .. } => {
							format!("op {} {operator:?}", self.definition_name(*definition))
						}
						NodeKind::Layer { definition, .. } => {
							format!("layer {}", self.definition_name(*definition))
						}
						other => format!("{:?}", std::mem::discriminant(other)),
					};
					let annotations: Vec<&str> =
						n.annotations.iter().map(|a| a.name.as_str()).collect();
					Some((relative, format!("{kind} {annotations:?} {}", n.children.len())))
				})
				.collect()
		};
		let mut shapes = for_node.children.iter().map(|iteration| shape_of(*iteration));
		let Some(Some(first)) = shapes.next() else { return false };
		shapes.all(|shape| shape.as_ref() == Some(&first))
	}

	/// The iterations of folded `for`s around `node`, outermost first.
	fn folded_iterations(&self, node: NodeId) -> Vec<(NodeId, usize)> {
		let mut chain = Vec::new();
		let mut current = self.graph.node(node).and_then(|n| n.parent);
		let mut previous = node;
		while let Some(parent) = current {
			let Some(parent_node) = self.graph.node(parent) else { break };
			if self.folded.contains(&parent)
				&& let Some(NodeKind::Iteration { index }) =
					self.graph.node(previous).map(|n| &n.kind)
			{
				chain.push((parent, *index));
			}
			previous = parent;
			current = parent_node.parent;
		}
		chain.reverse();
		chain
	}

	/// A value from an earlier iteration of a folded `for` is a back-edge.
	fn crosses_iterations(&self, producer: NodeId, consumer: NodeId) -> bool {
		let producer_chain = self.folded_iterations(producer);
		let consumer_chain = self.folded_iterations(consumer);
		for ((p_for, p_index), (c_for, c_index)) in producer_chain.iter().zip(&consumer_chain) {
			if p_for != c_for {
				return false;
			}
			if p_index != c_index {
				return p_index < c_index;
			}
		}
		false
	}

	fn loop_body(&self, frame: NodeId) -> Option<&LoopBody> {
		match &self.graph.node(frame)?.kind {
			NodeKind::Scan { body, .. } | NodeKind::While { body, .. } => Some(body),
			_ => None,
		}
	}

	/// The items a value comes from: through hidden nodes to their inputs, through the outputs of
	/// `scan`, `while` and `cond` to the values inside, through the values of loop bodies to the
	/// inputs of the frame and, for carried values, to the end of the iteration (back-edges).
	fn sources(&self, value: ValueId) -> Vec<Source> {
		let mut found = BTreeSet::new();
		let mut seen = BTreeSet::new();
		let mut pending = vec![(value, false)];
		while let Some((value, back)) = pending.pop() {
			if !seen.insert((value, back)) {
				continue;
			}
			let Some(info) = self.graph.value(value) else { continue };
			match info.producer {
				Producer::Node { node, output } => {
					let Some(graph_node) = self.graph.node(node) else { continue };
					let index = Self::index(node);
					let rep = self.rep.get(index).copied().flatten();
					let own = self.own.get(index).copied().unwrap_or(false);
					let hidden = self.hidden.get(index).copied().unwrap_or(false);
					let collapsed =
						rep.and_then(|item| self.chart.item(item)).is_some_and(|i| i.collapsed);
					let frame = matches!(
						graph_node.kind,
						NodeKind::Scan { .. } | NodeKind::While { .. } | NodeKind::Cond { .. }
					);
					if frame && !(own && collapsed) {
						match &graph_node.kind {
							NodeKind::Cond { merged } => {
								if let Some(merged) = merged.get(output) {
									pending.extend(merged.lanes.iter().map(|lane| (*lane, back)));
								}
							}
							_ => {
								let Some(body) = self.loop_body(node) else { continue };
								let inner = match body.carried.get(output) {
									Some(carried) => Some(carried.last),
									None => body.yields.get(output - body.carried.len()).copied(),
								};
								pending.extend(inner.map(|inner| (inner, back)));
							}
						}
						continue;
					}
					if hidden {
						pending.extend(
							graph_node
								.inputs
								.iter()
								.filter_map(|input| input.value)
								.map(|v| (v, back)),
						);
						continue;
					}
					let Some(item) = rep else { continue };
					let port =
						if own { Some(output) } else { self.collapsed_output_port(item, value) };
					found.insert(Source { endpoint: Endpoint { item, port }, node, back });
				}
				Producer::Body { frame } => {
					let (Some(frame_node), Some(body)) =
						(self.graph.node(frame), self.loop_body(frame))
					else {
						continue;
					};
					let input_of =
						|index: usize| frame_node.inputs.get(index).and_then(|i| i.value);
					if let Some(index) = body.elements.iter().position(|v| *v == value) {
						pending.extend(input_of(index).map(|v| (v, back)));
					} else if let Some(index) = body.carried.iter().position(|c| c.inner == value) {
						pending.extend(input_of(body.elements.len() + index).map(|v| (v, back)));
						pending.push((body.carried[index].last, true));
					}
				}
			}
		}
		found.into_iter().collect()
	}

	/// The output port of a collapsed container for a value made inside it.
	fn collapsed_output_port(&self, item: ItemId, value: ValueId) -> Option<usize> {
		let node = self.item_node.get(item.0 as usize)?;
		self.graph.node(*node)?.outputs.iter().position(|v| *v == value)
	}

	/// Adds the edges from the sources of `value` to `to`; `consumer` is the reading graph node.
	fn connect_value(&mut self, value: ValueId, to: Endpoint, consumer: Option<NodeId>) {
		let name = self.value_label(value);
		let shape = self.graph.value(value).map(|info| info.shape.to_string());
		for source in self.sources(value) {
			let back = source.back
				|| consumer.is_some_and(|consumer| self.crosses_iterations(source.node, consumer));
			self.edges.connect(
				&mut self.chart,
				Edge { from: source.endpoint, to, name: name.clone(), shape: shape.clone(), back },
			);
		}
	}

	/// Adds the edges of every node input, in node order.
	fn connect_all(&mut self) {
		for index in 0..self.graph.nodes.len() {
			let node = NodeId(index as u32);
			let Some(item) = self.rep[index] else { continue };
			let own = self.own[index];
			let Some(graph_node) = self.graph.node(node) else { continue };
			let collapsed = self.chart.item(item).is_some_and(|i| i.collapsed);
			let reads_inputs = match &graph_node.kind {
				// the inputs reach the nodes inside, unless the container is one node
				NodeKind::Layer { .. } | NodeKind::Scan { .. } | NodeKind::While { .. } => {
					own && collapsed
				}
				_ => true,
			};
			if reads_inputs {
				let inputs: Vec<(usize, ValueId)> = graph_node
					.inputs
					.iter()
					.enumerate()
					.filter_map(|(port, input)| Some((port, input.value?)))
					.collect();
				for (port, value) in inputs {
					let to = Endpoint { item, port: own.then_some(port) };
					self.connect_value(value, to, Some(node));
				}
			}
			// the condition of `while` decides whether the next iteration runs
			let expanded_own = own && !collapsed;
			if let NodeKind::While { condition: Some(condition), .. } = &graph_node.kind
				&& expanded_own
			{
				let name = self.value_label(*condition);
				let shape = self.graph.value(*condition).map(|info| info.shape.to_string());
				for source in self.sources(*condition) {
					let edge = Edge {
						from: source.endpoint,
						to: Endpoint { item, port: None },
						name: name.clone(),
						shape: shape.clone(),
						back: true,
					};
					self.edges.connect(&mut self.chart, edge);
				}
			}
		}
	}
}

/// A slice for a chart label: bounds in parentheses only if they are not a single name or
/// number (`0:T`, `1:(T - 1)`), `end` as written.
fn range_label(range: &RangeValue, to_end: bool) -> String {
	let bound = |value: &Int| {
		let text = value.to_string();
		if text.chars().all(|c| c.is_alphanumeric() || c == '_') {
			text
		} else {
			format!("({text})")
		}
	};
	let stop = if to_end { "end".to_owned() } else { bound(&range.stop) };
	if range.step == Int::Concrete(1) {
		format!("{}:{stop}", bound(&range.start))
	} else {
		format!("{}:{}:{stop}", bound(&range.start), bound(&range.step))
	}
}

#[cfg(test)]
mod tests;
