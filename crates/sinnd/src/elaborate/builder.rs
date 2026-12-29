//! The graph under construction during elaboration: nodes, values and instances, the stable ids of
//! spec §15.1 with their counters, and the member paths of interop §3.6.
//!
//! Ids: a body (model, layer call, `for` iteration, `scan`/`while` body, `cond` lane) has its own
//! counters, one per segment name; the first use of a name gives `name`, the next ones `name#2`,
//! `name#3`. A `group` adds a segment but keeps counting in the enclosing body. Member paths join
//! the segments of anonymous instances with `/` and write a `let`-bound step as `.name`.

use crate::graph::{
	Graph, Instance, InstanceId, LayerValue, MODEL_INSTANCE, Node, NodeId, NodeInput, NodeKind,
	Producer, ValueId, ValueInfo,
};
use crate::modules::DefinitionId;
use crate::source::Span;
use crate::statics::{Int, LayerRef, ShapeValue, TensorRef};
use std::collections::BTreeMap;

/// Most nodes of an elaborated graph. Large mixtures of experts dispatch their experts densely and
/// reach the limit at 512 experts and 48 layers (`Qwen3-Next`), so it allows half a million nodes.
pub const MAX_NODES: usize = 1 << 19;

/// A body or cluster in which nodes are created.
#[derive(Debug, Clone)]
pub(crate) struct Scope {
	/// The container of the nodes; `None` at the top level.
	pub container: Option<NodeId>,
	/// The id prefix of the nodes.
	pub path: String,
	/// The counters of the body; `None` for a `group` or cluster, which counts in its body.
	pub counters: Option<BTreeMap<String, u32>>,
	/// The instance whose body this is: fresh instances created here belong to it.
	pub owner: InstanceId,
	/// The path of the scope relative to the body of `owner`, `/`-separated.
	pub relative: String,
	/// The binding name of the statement being elaborated, for its top-level node.
	pub naming: Option<Naming>,
}

/// The target of a single-target assignment: the node of the whole right side takes its name.
#[derive(Debug, Clone)]
pub(crate) struct Naming {
	/// The span of the right side without parentheses.
	pub span: Span,
	pub name: String,
	pub used: bool,
}

/// A position in the graph to go back to, see [`Builder::truncate`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct Mark {
	nodes: usize,
	values: usize,
	instances: usize,
	layer_values: usize,
}

/// Where a shared instance is bound.
#[derive(Debug, Clone)]
pub(crate) struct Home {
	pub container: Option<NodeId>,
	pub id: String,
	pub position: usize,
}

/// Instance bookkeeping that the graph does not keep.
#[derive(Debug, Clone, Default)]
struct InstanceExtra {
	/// Instances created in the body of this one, by their path relative to it, so that every
	/// application of a shared instance reuses them (spec §9.2).
	children: BTreeMap<String, InstanceId>,
}

#[derive(Debug)]
pub(crate) struct Builder {
	pub graph: Graph,
	/// The value of every tensor of the store, by tensor handle.
	values_of: Vec<Option<ValueId>>,
	pub scopes: Vec<Scope>,
	extra: Vec<InstanceExtra>,
	/// The layer value of a `let`-bound instance, so a new application finds the first one.
	pub instance_layers: BTreeMap<InstanceId, LayerRef>,
	/// The `let` names of shared instances, which name the nodes of their calls.
	pub instance_names: BTreeMap<InstanceId, String>,
	/// Where shared instances are bound: the container, the id of the `let` name and the position
	/// after the nodes before the `let`. Their parameters are placed there, not in the body of
	/// their first call.
	pub instance_homes: BTreeMap<InstanceId, Home>,
	/// Layer values of the store already added to the graph.
	layer_values: BTreeMap<LayerRef, u32>,
	/// The graph is too large; reported once, then nothing more is added.
	pub too_large: bool,
	/// Run-time dims made so far (spec §7.4), for the id of the next one.
	runtime_dims: u32,
}

impl Builder {
	pub fn new(model: DefinitionId, name: &str) -> Builder {
		let graph = Graph {
			model,
			name: name.to_owned(),
			doc: None,
			hparams: Vec::new(),
			nodes: Vec::new(),
			values: Vec::new(),
			instances: vec![Instance {
				definition: None,
				path: String::new(),
				shared: false,
				params: Vec::new(),
			}],
			layer_values: Vec::new(),
			roots: Vec::new(),
			inputs: Vec::new(),
			outputs: Vec::new(),
		};
		Builder {
			graph,
			values_of: Vec::new(),
			scopes: vec![Scope {
				container: None,
				path: name.to_owned(),
				counters: Some(BTreeMap::new()),
				owner: MODEL_INSTANCE,
				relative: String::new(),
				naming: None,
			}],
			extra: vec![InstanceExtra::default()],
			instance_layers: BTreeMap::new(),
			instance_names: BTreeMap::new(),
			instance_homes: BTreeMap::new(),
			layer_values: BTreeMap::new(),
			too_large: false,
			runtime_dims: 0,
		}
	}

	// --- scopes and ids ---

	pub fn scope(&self) -> Option<&Scope> {
		self.scopes.last()
	}

	pub fn scope_mut(&mut self) -> Option<&mut Scope> {
		self.scopes.last_mut()
	}

	/// The id prefix of the current scope.
	pub fn path(&self) -> String {
		self.scope().map(|scope| scope.path.clone()).unwrap_or_default()
	}

	pub fn owner(&self) -> InstanceId {
		self.scope().map_or(MODEL_INSTANCE, |scope| scope.owner)
	}

	/// Counts one more use of `key` in the current body and returns its segment (`key`, `key#2`,
	/// ...).
	pub fn segment(&mut self, key: &str) -> String {
		let Some(counters) = self.scopes.iter_mut().rev().find_map(|scope| scope.counters.as_mut())
		else {
			return key.to_owned();
		};
		let count = counters.entry(key.to_owned()).or_insert(0);
		*count = count.saturating_add(1);
		if *count == 1 { key.to_owned() } else { format!("{key}#{count}") }
	}

	/// Joins a segment to the current path.
	pub fn id_of(&self, segment: &str) -> String {
		join(&self.path(), segment, '/')
	}

	/// The path of a segment relative to the body of the owner.
	pub fn relative_of(&self, segment: &str) -> String {
		let relative = self.scope().map(|scope| scope.relative.as_str()).unwrap_or_default();
		join(relative, segment, '/')
	}

	/// Opens the body of a container node with fresh counters (layer call, iteration, loop body,
	/// lane). `owner` is the instance of a layer body; other bodies keep the current owner.
	pub fn open_body(&mut self, container: NodeId, segment: &str, owner: Option<InstanceId>) {
		let path = self.node_id_text(container);
		let (owner, relative) = match owner {
			Some(owner) => (owner, String::new()),
			None => (self.owner(), self.relative_of(segment)),
		};
		self.scopes.push(Scope {
			container: Some(container),
			path,
			counters: Some(BTreeMap::new()),
			owner,
			relative,
			naming: None,
		});
	}

	/// Opens a `group` or cluster: a segment (for a group) without fresh counters.
	pub fn open_cluster(&mut self, container: NodeId, segment: Option<&str>) {
		let path = match segment {
			Some(_) => self.node_id_text(container),
			None => self.path(),
		};
		let relative = match segment {
			Some(segment) => self.relative_of(segment),
			None => self.scope().map(|scope| scope.relative.clone()).unwrap_or_default(),
		};
		let owner = self.owner();
		self.scopes.push(Scope {
			container: Some(container),
			path,
			counters: None,
			owner,
			relative,
			naming: None,
		});
	}

	pub fn close(&mut self) {
		if self.scopes.len() > 1 {
			self.scopes.pop();
		}
	}

	fn node_id_text(&self, node: NodeId) -> String {
		self.graph.node(node).map(|node| node.id.clone()).unwrap_or_default()
	}

	/// Sets the binding name of the statement being elaborated.
	pub fn set_naming(&mut self, naming: Option<Naming>) -> Option<Naming> {
		match self.scope_mut() {
			Some(scope) => std::mem::replace(&mut scope.naming, naming),
			None => None,
		}
	}

	/// The segment of the node of an expression at `span`: the binding name if the expression is
	/// the whole right side of a single-target assignment, otherwise `key`.
	pub fn named_segment(&mut self, span: Span, key: &str) -> String {
		let name = match self.scope_mut().and_then(|scope| scope.naming.as_mut()) {
			Some(naming) if naming.span == span && !naming.used => {
				naming.used = true;
				Some(naming.name.clone())
			}
			_ => None,
		};
		self.segment(name.as_deref().unwrap_or(key))
	}

	// --- nodes and values ---

	/// Adds a node to the current container. Returns `None` once the graph is too large.
	pub fn add_node(
		&mut self,
		id: String,
		kind: NodeKind,
		inputs: Vec<NodeInput>,
		span: Span,
	) -> Option<NodeId> {
		let parent = self.scope().and_then(|scope| scope.container);
		self.add_node_in(parent, id, kind, inputs, span)
	}

	/// Adds a node to the container `parent`.
	pub fn add_node_in(
		&mut self,
		parent: Option<NodeId>,
		id: String,
		kind: NodeKind,
		inputs: Vec<NodeInput>,
		span: Span,
	) -> Option<NodeId> {
		if self.graph.nodes.len() >= MAX_NODES {
			self.too_large = true;
			return None;
		}
		let node = NodeId(u32::try_from(self.graph.nodes.len()).ok()?);
		self.graph.nodes.push(Node {
			id,
			kind,
			parent,
			children: Vec::new(),
			inputs,
			outputs: Vec::new(),
			annotations: Vec::new(),
			doc: None,
			span,
		});
		match parent.and_then(|parent| self.graph.nodes.get_mut(parent.0 as usize)) {
			Some(parent) => parent.children.push(node),
			None => self.graph.roots.push(node),
		}
		Some(node)
	}

	/// Adds a parameter node of a shared instance where the instance is bound.
	pub fn add_home_node(
		&mut self,
		instance: InstanceId,
		name: &str,
		kind: NodeKind,
		span: Span,
	) -> Option<NodeId> {
		let home = self.instance_homes.get(&instance)?.clone();
		let id = format!("{}/{name}", home.id);
		let node = self.add_node_in(home.container, id, kind, Vec::new(), span)?;
		let children = match home.container {
			Some(container) => &mut self.graph.nodes.get_mut(container.0 as usize)?.children,
			None => &mut self.graph.roots,
		};
		children.pop();
		// after the parameters made before; a fixpoint pass may have removed some again
		let made = self.graph.instances.get(instance.0 as usize).map_or(0, |i| i.params.len());
		let children = match home.container {
			Some(container) => &mut self.graph.nodes.get_mut(container.0 as usize)?.children,
			None => &mut self.graph.roots,
		};
		children.insert((home.position + made).min(children.len()), node);
		Some(node)
	}

	pub fn node_mut(&mut self, node: NodeId) -> Option<&mut Node> {
		self.graph.nodes.get_mut(node.0 as usize)
	}

	/// Adds a value produced by `producer`.
	pub fn add_value(&mut self, name: String, shape: ShapeValue, producer: Producer) -> ValueId {
		let value = ValueId(u32::try_from(self.graph.values.len()).unwrap_or(u32::MAX));
		self.graph.values.push(ValueInfo { name, shape, producer });
		value
	}

	/// Replaces every dim `_` of a node output by a new run-time dim (spec §7.4): equal only to
	/// itself, and computed from the shape of the output where it is needed as a value.
	pub fn runtime_dims(&mut self, shape: ShapeValue) -> ShapeValue {
		let mut replace = |dims: Vec<Int>| -> Vec<Int> {
			dims.into_iter()
				.map(|dim| match dim {
					Int::Unknown => self.runtime_dim(),
					dim => dim,
				})
				.collect()
		};
		match shape {
			ShapeValue::Ranked(dims) => ShapeValue::Ranked(replace(dims)),
			unranked => unranked,
		}
	}

	/// A new run-time dim (spec §7.4).
	pub fn runtime_dim(&mut self) -> Int {
		self.runtime_dims = self.runtime_dims.saturating_add(1);
		Int::runtime(self.runtime_dims)
	}

	/// Adds output `output` of `node`.
	pub fn add_output(&mut self, node: NodeId, name: String, shape: ShapeValue) -> ValueId {
		let output = self.graph.node(node).map_or(0, |node| node.outputs.len());
		let value = self.add_value(name, shape, Producer::Node { node, output });
		if let Some(node) = self.node_mut(node) {
			node.outputs.push(value);
		}
		value
	}

	/// Links a tensor of the store to its value.
	pub fn link(&mut self, tensor: TensorRef, value: ValueId) {
		let index = tensor.0 as usize;
		if self.values_of.len() <= index {
			self.values_of.resize(index + 1, None);
		}
		if let Some(slot) = self.values_of.get_mut(index) {
			*slot = Some(value);
		}
	}

	pub fn value_of(&self, tensor: TensorRef) -> Option<ValueId> {
		self.values_of.get(tensor.0 as usize).copied().flatten()
	}

	/// Sets the shape of a value, e.g. after a shape declaration refined it.
	pub fn set_shape(&mut self, value: ValueId, shape: ShapeValue) {
		if let Some(info) = self.graph.values.get_mut(value.0 as usize) {
			info.shape = shape;
		}
	}

	// --- instances ---

	/// Returns the instance at `key` relative to the body of the current owner, creating it with
	/// member path `path` if the owner has none there yet (spec §9.2: every application of a shared
	/// instance shares the instances of its body).
	pub fn instance(
		&mut self,
		key: &str,
		path: String,
		definition: Option<DefinitionId>,
		shared: bool,
	) -> InstanceId {
		let owner = self.owner();
		if let Some(existing) =
			self.extra.get(owner.0 as usize).and_then(|extra| extra.children.get(key))
		{
			return *existing;
		}
		let instance = InstanceId(u32::try_from(self.graph.instances.len()).unwrap_or(u32::MAX));
		self.graph.instances.push(Instance { definition, path, shared, params: Vec::new() });
		self.extra.push(InstanceExtra::default());
		if let Some(extra) = self.extra.get_mut(owner.0 as usize) {
			extra.children.insert(key.to_owned(), instance);
		}
		instance
	}

	/// The member path of an anonymous instance whose node has segment `segment`.
	pub fn anonymous_path(&self, segment: &str) -> String {
		let owner = self.graph.instance(self.owner()).map(|i| i.path.clone()).unwrap_or_default();
		join(&owner, &self.relative_of(segment), '/')
	}

	/// The member path of a `let`-bound instance `name` of the current scope.
	pub fn let_path(&self, name: &str) -> String {
		let owner = self.graph.instance(self.owner()).map(|i| i.path.clone()).unwrap_or_default();
		let relative = self.scope().map(|scope| scope.relative.as_str()).unwrap_or_default();
		join(&join(&owner, relative, '/'), name, '.')
	}

	/// The key of a `let`-bound instance relative to the body of the owner.
	pub fn let_key(&self, name: &str) -> String {
		let relative = self.scope().map(|scope| scope.relative.as_str()).unwrap_or_default();
		format!("{relative}.{name}")
	}

	pub fn param(&self, instance: InstanceId, name: &str) -> Option<ValueId> {
		let instance = self.graph.instance(instance)?;
		instance.params.iter().find(|(param, _)| param == name).map(|(_, value)| *value)
	}

	pub fn add_param(&mut self, instance: InstanceId, name: &str, value: ValueId) {
		if let Some(instance) = self.graph.instances.get_mut(instance.0 as usize) {
			instance.params.push((name.to_owned(), value));
		}
	}

	/// The member path of `param` of `instance`.
	pub fn param_path(&self, instance: InstanceId, param: &str) -> String {
		let path = self.graph.instance(instance).map(|i| i.path.clone()).unwrap_or_default();
		join(&path, param, '.')
	}

	/// Adds a layer value of the store to the graph, see [`crate::graph::Graph::layer_values`].
	pub fn layer_value(&mut self, layer: LayerRef, info: LayerValue) -> u32 {
		if let Some(index) = self.layer_values.get(&layer) {
			return *index;
		}
		let index = u32::try_from(self.graph.layer_values.len()).unwrap_or(u32::MAX);
		self.graph.layer_values.push(info);
		self.layer_values.insert(layer, index);
		index
	}

	pub fn has_layer_value(&self, layer: LayerRef) -> Option<u32> {
		self.layer_values.get(&layer).copied()
	}

	// --- fixpoint passes ---

	pub fn mark(&self) -> Mark {
		Mark {
			nodes: self.graph.nodes.len(),
			values: self.graph.values.len(),
			instances: self.graph.instances.len(),
			layer_values: self.graph.layer_values.len(),
		}
	}

	/// Removes everything added after `mark`: a loop body is elaborated again when its carried
	/// shapes change.
	pub fn truncate(&mut self, mark: Mark) {
		let node_limit = u32::try_from(mark.nodes).unwrap_or(u32::MAX);
		let value_limit = u32::try_from(mark.values).unwrap_or(u32::MAX);
		let instance_limit = u32::try_from(mark.instances).unwrap_or(u32::MAX);
		self.graph.nodes.truncate(mark.nodes);
		self.graph.values.truncate(mark.values);
		self.graph.instances.truncate(mark.instances);
		self.extra.truncate(mark.instances);
		self.graph.layer_values.truncate(mark.layer_values);
		let layer_limit = u32::try_from(mark.layer_values).unwrap_or(u32::MAX);
		self.layer_values.retain(|_, index| *index < layer_limit);
		self.graph.roots.retain(|node| node.0 < node_limit);
		for node in &mut self.graph.nodes {
			node.children.retain(|child| child.0 < node_limit);
			node.outputs.retain(|value| value.0 < value_limit);
		}
		for instance in &mut self.graph.instances {
			instance.params.retain(|(_, value)| value.0 < value_limit);
		}
		for extra in &mut self.extra {
			extra.children.retain(|_, instance| instance.0 < instance_limit);
		}
		self.instance_layers.retain(|instance, _| instance.0 < instance_limit);
		self.instance_names.retain(|instance, _| instance.0 < instance_limit);
		self.instance_homes.retain(|instance, _| instance.0 < instance_limit);
		for slot in &mut self.values_of {
			if slot.is_some_and(|value| value.0 >= value_limit) {
				*slot = None;
			}
		}
	}
}

/// Joins two paths with `separator`; an empty side gives the other one.
pub(crate) fn join(a: &str, b: &str, separator: char) -> String {
	match (a.is_empty(), b.is_empty()) {
		(true, _) => b.to_owned(),
		(_, true) => a.to_owned(),
		_ => format!("{a}{separator}{b}"),
	}
}
