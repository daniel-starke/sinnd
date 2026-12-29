//! Replacing a verified match (spec §15.3): the checks that keep the graph readable and correct
//! (no value computed inside the match is read outside it, the results are read only after the
//! place of the match) and the replacement itself, a layer node in the place of the last matched
//! node whose children are the matched nodes in body order. The new node and the moved nodes get
//! the ids of a call of the rule (spec §15.1); member paths stay as they are.

use super::{Found, REWRITTEN_NOTE};
use crate::ast::Definition;
use crate::graph::{
	Annotation, Graph, Instance, InstanceId, MODEL_INSTANCE, Node, NodeId, NodeInput, NodeKind,
	Producer, ValueId,
};
use crate::modules::DefinitionId;
use crate::statics::Value;
use std::collections::{BTreeMap, BTreeSet};

/// The nodes that read every value: as tensor input, as parameter of an op, or as a value of their
/// body they pass on (outputs of layers, loop wiring, lanes of a `cond`); and the model outputs.
pub(super) struct Readers {
	by_value: Vec<Vec<NodeId>>,
	model_outputs: BTreeSet<ValueId>,
}

impl Readers {
	pub(super) fn new(graph: &Graph) -> Readers {
		let mut by_value = vec![Vec::new(); graph.values.len()];
		let mut add = |value: ValueId, node: NodeId| {
			if let Some(readers) = by_value.get_mut(value.0 as usize) {
				readers.push(node);
			}
		};
		for (index, node) in graph.nodes.iter().enumerate() {
			let Ok(index) = u32::try_from(index) else { break };
			let id = NodeId(index);
			for value in node.inputs.iter().filter_map(|input| input.value) {
				add(value, id);
			}
			match &node.kind {
				NodeKind::Op { params, .. } => params.iter().for_each(|(_, value)| add(*value, id)),
				NodeKind::Scan { body, .. } => {
					body.carried.iter().for_each(|carried| add(carried.last, id));
					body.yields.iter().for_each(|value| add(*value, id));
				}
				NodeKind::While { body, condition, .. } => {
					body.carried.iter().for_each(|carried| add(carried.last, id));
					body.yields.iter().for_each(|value| add(*value, id));
					condition.iter().for_each(|value| add(*value, id));
				}
				NodeKind::Cond { merged } => {
					merged.iter().flat_map(|m| &m.lanes).for_each(|value| add(*value, id));
				}
				_ => {}
			}
			for &value in &node.outputs {
				let produced = matches!(
					graph.value(value).map(|info| info.producer),
					Some(Producer::Node { node, .. }) if node == id
				);
				if !produced {
					add(value, id);
				}
			}
		}
		let model_outputs = graph.outputs.iter().map(|(_, value)| *value).collect();
		Readers { by_value, model_outputs }
	}

	fn of(&self, value: ValueId) -> &[NodeId] {
		self.by_value.get(value.0 as usize).map_or(&[], Vec::as_slice)
	}
}

/// A match that may be replaced.
pub(super) struct Plan {
	/// The matched nodes in body order.
	moved: Vec<NodeId>,
	/// The position of the new node among the children of the body after the matched nodes are
	/// taken out.
	position: usize,
	/// The outputs of the rule in signature order.
	outputs: Vec<ValueId>,
	body: Option<NodeId>,
}

/// The ancestor of `node` (or `node` itself) that is a child of `body`; `None` if `node` lies
/// outside `body`.
fn child_of(graph: &Graph, node: NodeId, body: Option<NodeId>) -> Option<NodeId> {
	let mut current = node;
	for _ in 0..=graph.nodes.len() {
		let parent = graph.node(current)?.parent;
		if parent == body {
			return Some(current);
		}
		current = parent?;
	}
	None
}

/// Checks the boundary of a verified match: every value computed inside it and read outside is an
/// output of the rule, read only after the place of the match, and the inputs come from outside.
pub(super) fn plan(
	graph: &Graph,
	readers: &Readers,
	body: Option<NodeId>,
	definition: &Definition,
	found: &Found,
	pairs: &BTreeMap<NodeId, NodeId>,
) -> Option<Plan> {
	let children = graph.children(body);
	let positions: BTreeMap<NodeId, usize> =
		children.iter().enumerate().map(|(position, &node)| (node, position)).collect();
	let mut moved: Vec<(usize, NodeId)> = Vec::with_capacity(pairs.len());
	for &node in pairs.keys() {
		moved.push((*positions.get(&node)?, node));
	}
	moved.sort();
	let host = moved.last()?.0;
	let moved_set: BTreeSet<NodeId> = pairs.keys().copied().collect();
	let inside = |node: NodeId| child_of(graph, node, body).is_some_and(|c| moved_set.contains(&c));
	let outputs: Vec<ValueId> = definition
		.signature
		.outputs
		.iter()
		.map(|output| found.outputs.get(&output.name.name).copied())
		.collect::<Option<_>>()?;
	for (index, info) in graph.values.iter().enumerate() {
		let Producer::Node { node: producer, .. } = info.producer else { continue };
		if !inside(producer) {
			continue;
		}
		let value = ValueId(u32::try_from(index).ok()?);
		let outside = readers.of(value).iter().copied().filter(|&reader| !inside(reader));
		if outputs.contains(&value) {
			// the results are read after the new node only, which stands at the last matched node
			for reader in outside {
				if let Some(child) = child_of(graph, reader, body)
					&& positions.get(&child).is_some_and(|&position| position < host)
				{
					return None;
				}
			}
		} else if readers.model_outputs.contains(&value) || outside.count() > 0 {
			// spec §15.3: a value computed inside the match is not read outside it
			return None;
		}
	}
	for &value in found.inputs.values() {
		if let Some(Producer::Node { node, .. }) = graph.value(value).map(|info| info.producer)
			&& inside(node)
		{
			return None;
		}
	}
	let before = moved.iter().filter(|(position, _)| *position < host).count();
	Some(Plan {
		moved: moved.into_iter().map(|(_, node)| node).collect(),
		position: host - before,
		outputs,
		body,
	})
}

fn join(a: &str, b: &str) -> String {
	match (a.is_empty(), b.is_empty()) {
		(true, _) => b.to_owned(),
		(_, true) => a.to_owned(),
		_ => format!("{a}/{b}"),
	}
}

/// The id of a body, the prefix of the ids of its nodes (spec §15.1): the model name, or the id of
/// the container; the nodes of a cluster keep the ids of the body around it.
fn body_id(graph: &Graph, body: Option<NodeId>) -> String {
	let mut current = body;
	for _ in 0..=graph.nodes.len() {
		let Some(node) = current.and_then(|id| graph.node(id)) else { break };
		if !matches!(node.kind, NodeKind::Cluster) {
			return node.id.clone();
		}
		current = node.parent;
	}
	graph.name.clone()
}

/// Returns `true` if no id of `taken` is `candidate` or lies below it.
fn is_free(taken: &BTreeSet<String>, candidate: &str) -> bool {
	!taken
		.range::<str, _>((std::ops::Bound::Included(candidate), std::ops::Bound::Unbounded))
		.take_while(|id| id.starts_with(candidate))
		.any(|id| {
			id.strip_prefix(candidate).is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
		})
}

/// The first free id of `prefix/Name`, `prefix/Name#2`, ... from the number `number` on (spec
/// §15.1); returns it with the next number.
fn free_id(
	taken: &BTreeSet<String>,
	prefix: &str,
	name: &str,
	mut number: usize,
) -> (String, usize) {
	let base = join(prefix, name);
	loop {
		let candidate = match number {
			0 | 1 => base.clone(),
			n => format!("{base}#{n}"),
		};
		number = number.saturating_add(1);
		if is_free(taken, &candidate) {
			return (candidate, number);
		}
	}
}

/// The instance that owns the body: the one of the nearest enclosing layer node, else the model.
fn owner_of(graph: &Graph, body: Option<NodeId>) -> (InstanceId, String) {
	let mut current = body;
	for _ in 0..=graph.nodes.len() {
		let Some(node) = current.and_then(|id| graph.node(id)) else { break };
		if let NodeKind::Layer { instance, .. } = node.kind {
			return (instance, node.id.clone());
		}
		current = node.parent;
	}
	(MODEL_INSTANCE, graph.name.clone())
}

/// Every node of the subtree of `root`, `root` first.
fn subtree(graph: &Graph, root: NodeId) -> Vec<NodeId> {
	let mut nodes = vec![root];
	let mut next = 0;
	while let Some(&node) = nodes.get(next) {
		next += 1;
		if let Some(info) = graph.node(node) {
			nodes.extend(info.children.iter().copied());
		}
		if nodes.len() > graph.nodes.len() {
			break;
		}
	}
	nodes
}

/// Gives `root` the id `new_root` and its descendants and their values the ids below it.
fn rename_subtree(graph: &mut Graph, root: NodeId, new_root: &str) {
	let Some(old_root) = graph.node(root).map(|n| n.id.clone()) else { return };
	let mut renamed: BTreeMap<NodeId, String> = BTreeMap::new();
	for inner in subtree(graph, root) {
		let Some(old) = graph.node(inner).map(|n| n.id.as_str()) else { continue };
		if let Some(rest) = old.strip_prefix(old_root.as_str()) {
			renamed.insert(inner, format!("{new_root}{rest}"));
		}
	}
	for value in &mut graph.values {
		let Producer::Node { node, .. } = value.producer else { continue };
		let (Some(new), Some(old)) =
			(renamed.get(&node), graph.nodes.get(node.0 as usize).map(|n| n.id.as_str()))
		else {
			continue;
		};
		if let Some(rest) = value.name.strip_prefix(old)
			&& (rest.is_empty() || rest.starts_with(':'))
		{
			value.name = format!("{new}{rest}");
		}
	}
	for (node, new) in renamed {
		if let Some(info) = graph.nodes.get_mut(node.0 as usize) {
			info.id = new;
		}
	}
}

/// Numbers the nodes made by rewriting in body order (spec §15.1): of the calls of one rule in one
/// body, the first is `Name`, the next `Name#2`, ..., skipping the ids of other nodes. Matches are
/// replaced from the last node of a body to the first, so their ids are given again at the end.
pub(super) fn number(graph: &mut Graph, created: &[NodeId]) {
	let depth = |graph: &Graph, node: NodeId| {
		let mut depth = 0usize;
		let mut current = graph.node(node).and_then(|n| n.parent);
		while let Some(parent) = current {
			depth += 1;
			if depth > graph.nodes.len() {
				break;
			}
			current = graph.node(parent).and_then(|n| n.parent);
		}
		depth
	};
	let created_set: BTreeSet<NodeId> = created.iter().copied().collect();
	let mut bodies: Vec<(usize, Option<NodeId>)> = created
		.iter()
		.filter_map(|&node| Some(graph.node(node)?.parent))
		.collect::<BTreeSet<_>>()
		.into_iter()
		.map(|body| (body.map_or(0, |body| depth(graph, body) + 1), body))
		.collect();
	// outer bodies first: renaming a node renames the bodies inside it
	bodies.sort();
	for (_, body) in bodies {
		let made: Vec<NodeId> = graph
			.children(body)
			.iter()
			.copied()
			.filter(|node| created_set.contains(node))
			.collect();
		let mut groups: BTreeMap<(String, String), Vec<NodeId>> = BTreeMap::new();
		for &node in &made {
			let Some(info) = graph.node(node) else { continue };
			let segment = info.id.rsplit('/').next().unwrap_or_default();
			let base = segment.split('#').next().unwrap_or_default().to_owned();
			groups.entry((body_id(graph, body), base)).or_default().push(node);
		}
		for ((prefix, base), nodes) in groups {
			// the nodes being numbered are renamed, so their ids are free
			let own: BTreeSet<NodeId> =
				nodes.iter().flat_map(|&node| subtree(graph, node)).collect();
			let taken: BTreeSet<String> = graph
				.nodes
				.iter()
				.enumerate()
				.filter(|(index, _)| {
					u32::try_from(*index).is_ok_and(|index| !own.contains(&NodeId(index)))
				})
				.map(|(_, node)| node.id.clone())
				.collect();
			let mut number = 1usize;
			for node in nodes {
				let (id, next) = free_id(&taken, &prefix, &base, number);
				number = next;
				rename_subtree(graph, node, &id);
			}
		}
	}
}

/// Replaces the match of `plan` by a call of the rule `rule` with the hyper-parameters
/// `hparams`; `elaborated` is the elaborated rule and `pairs` its node of every matched node.
#[allow(clippy::too_many_arguments)]
pub(super) fn replace(
	graph: &mut Graph,
	rule: DefinitionId,
	definition: &Definition,
	found: &Found,
	hparams: Vec<(String, Value)>,
	plan: Plan,
	elaborated: &Graph,
	pairs: &BTreeMap<NodeId, NodeId>,
) -> Option<NodeId> {
	let Plan { moved, position, outputs, body } = plan;
	let host = moved.last().and_then(|&node| graph.node(node))?;
	let span = host.span;
	// the matched nodes are renamed, so their ids are free
	let own: BTreeSet<NodeId> = moved.iter().flat_map(|&node| subtree(graph, node)).collect();
	let taken: BTreeSet<String> = graph
		.nodes
		.iter()
		.enumerate()
		.filter(|(index, _)| u32::try_from(*index).is_ok_and(|index| !own.contains(&NodeId(index))))
		.map(|(_, node)| node.id.clone())
		.collect();
	let (id, _) = free_id(&taken, &body_id(graph, body), &definition.name.name, 1);
	// spec §15.1: the moved nodes are named as in a call of the rule
	let rule_prefix = format!("{}/", elaborated.name);
	for &node in &moved {
		let relative = pairs
			.get(&node)
			.and_then(|&ours| elaborated.node(ours))
			.and_then(|ours| ours.id.strip_prefix(&rule_prefix));
		if let Some(relative) = relative {
			let new_root = join(&id, relative);
			rename_subtree(graph, node, &new_root);
		}
	}
	let (owner, owner_id) = owner_of(graph, body);
	let owner_path = graph.instance(owner).map(|i| i.path.clone()).unwrap_or_default();
	let relative = id.strip_prefix(&format!("{owner_id}/")).unwrap_or(&id).to_owned();
	let instance = InstanceId(u32::try_from(graph.instances.len()).unwrap_or(u32::MAX));
	graph.instances.push(Instance {
		definition: Some(rule),
		path: join(&owner_path, &relative),
		shared: false,
		params: Vec::new(),
	});
	let mut annotations = vec![Annotation {
		name: "note".to_owned(),
		args: vec![(None, Value::Str(REWRITTEN_NOTE.to_owned()))],
		span: definition.name.span,
	}];
	let has_state = ["collapsed", "expanded"]
		.iter()
		.any(|name| crate::interop::annotation(definition, name).is_some());
	if !has_state {
		annotations.push(Annotation {
			name: "collapsed".to_owned(),
			args: Vec::new(),
			span: definition.name.span,
		});
	}
	let inputs = definition
		.signature
		.inputs
		.iter()
		.map(|input| NodeInput {
			name: input.name.name.clone(),
			value: found.inputs.get(&input.name.name).copied(),
		})
		.collect();
	let index = u32::try_from(graph.nodes.len()).ok()?;
	let new_node = NodeId(index);
	graph.nodes.push(Node {
		id,
		kind: NodeKind::Layer { definition: rule, instance, hparams, statics: Vec::new() },
		parent: body,
		children: moved.clone(),
		inputs,
		outputs,
		annotations,
		doc: None,
		span,
	});
	for &node in &moved {
		if let Some(info) = graph.nodes.get_mut(node.0 as usize) {
			info.parent = Some(new_node);
		}
	}
	let children = match body {
		None => &mut graph.roots,
		Some(body) => &mut graph.nodes.get_mut(body.0 as usize)?.children,
	};
	children.retain(|node| !moved.contains(node));
	children.insert(position.min(children.len()), new_node);
	Some(new_node)
}
