//! Comparing a rule, elaborated with the solved hyper-parameters, with the nodes of a match (spec
//! §15.3): from the outputs backwards, every node of the elaborated rule must meet a node of the
//! body with the same op or layer, hyper-parameters, indices or constant, the same output and the
//! same inputs; the inputs of the rule meet the inputs of the match, its `param`s and `state`s the
//! parameters the pattern found. Layer calls compare as one node; the clusters of annotated
//! statements of the rule are transparent.

use super::Found;
use super::pattern::input_values;
use crate::graph::{Graph, NodeId, NodeKind, Producer, ValueId};
use crate::solve::loose_eq;
use crate::statics::{TensorIndex, Value};
use std::collections::BTreeMap;

/// Deepest chain of values the comparison follows.
const MAX_DEPTH: usize = 256;

/// The node of `body` that stands for `node`: `node` itself or the layer node around it, through
/// the clusters and groups of annotated statements of `transparent` graphs.
fn unit(graph: &Graph, node: NodeId, body: Option<NodeId>, transparent: bool) -> Option<NodeId> {
	let mut chain = vec![node];
	let mut current = graph.node(node)?.parent;
	while current != body {
		let parent = current?;
		chain.push(parent);
		if chain.len() > graph.nodes.len() {
			return None;
		}
		current = graph.node(parent)?.parent;
	}
	chain.into_iter().rev().find(|&candidate| {
		!transparent
			|| !matches!(
				graph.node(candidate).map(|n| &n.kind),
				Some(NodeKind::Cluster | NodeKind::Group { .. })
			)
	})
}

struct Comparison<'a> {
	ours: &'a Graph,
	theirs: &'a Graph,
	found: &'a Found,
	body: Option<NodeId>,
	memo: BTreeMap<ValueId, ValueId>,
	/// The node of the elaborated rule of every matched node.
	pairs: BTreeMap<NodeId, NodeId>,
}

impl Comparison<'_> {
	fn pair(&mut self, theirs: NodeId, ours: NodeId) -> bool {
		match self.pairs.get(&theirs) {
			Some(&known) => known == ours,
			None => {
				self.pairs.insert(theirs, ours);
				true
			}
		}
	}

	/// The node of a value that stands in its body, with the position of the value among the
	/// outputs of that node.
	fn source(
		graph: &Graph,
		value: ValueId,
		body: Option<NodeId>,
		transparent: bool,
	) -> Option<(NodeId, usize)> {
		let Producer::Node { node, output } = graph.value(value)?.producer else { return None };
		let unit = unit(graph, node, body, transparent)?;
		if unit == node {
			return Some((node, output));
		}
		let position = graph.node(unit)?.outputs.iter().position(|&v| v == value)?;
		Some((unit, position))
	}

	fn same_shape(&self, ours: ValueId, theirs: ValueId) -> bool {
		match (self.ours.value(ours), self.theirs.value(theirs)) {
			(Some(a), Some(b)) => a.shape == b.shape,
			_ => false,
		}
	}

	fn same_inputs(&mut self, ours: NodeId, theirs: NodeId, depth: usize) -> bool {
		let (Some(our_node), Some(their_node)) = (self.ours.node(ours), self.theirs.node(theirs))
		else {
			return false;
		};
		if our_node.inputs.len() != their_node.inputs.len() {
			return false;
		}
		let names: Vec<String> = our_node.inputs.iter().map(|input| input.name.clone()).collect();
		let mut seen: BTreeMap<&str, usize> = BTreeMap::new();
		for (input, name) in our_node.inputs.iter().zip(&names) {
			let occurrence = seen.entry(name.as_str()).or_insert(0);
			let their_value = input_values(self.theirs, theirs, name).get(*occurrence).copied();
			*occurrence += 1;
			match (input.value, their_value) {
				(None, Some(None)) => {}
				(Some(ours), Some(Some(theirs))) => {
					if !self.same(ours, theirs, depth + 1) {
						return false;
					}
				}
				_ => return false,
			}
		}
		true
	}

	fn same(&mut self, ours: ValueId, theirs: ValueId, depth: usize) -> bool {
		if depth > MAX_DEPTH {
			return false;
		}
		if let Some(&known) = self.memo.get(&ours) {
			return known == theirs;
		}
		self.memo.insert(ours, theirs);
		let Some((our_node, our_output)) = Self::source(self.ours, ours, None, true) else {
			return false;
		};
		let Some(our_kind) = self.ours.node(our_node).map(|n| &n.kind) else { return false };
		if let NodeKind::Input { name } = our_kind {
			return self.found.inputs.get(name) == Some(&theirs);
		}
		let Some((their_node, their_output)) = Self::source(self.theirs, theirs, self.body, false)
		else {
			return false;
		};
		let Some(their_kind) = self.theirs.node(their_node).map(|n| &n.kind) else { return false };
		if our_output != their_output || !self.pair(their_node, our_node) {
			return false;
		}
		match (our_kind, their_kind) {
			(NodeKind::Param { name, kind, .. }, NodeKind::Param { kind: their_kind, .. }) => {
				self.found.params.get(name) == Some(&(theirs, *kind))
					&& kind == their_kind
					&& self.same_shape(ours, theirs)
			}
			(NodeKind::Const { value: a }, NodeKind::Const { value: b }) => loose_eq(a, b),
			(
				NodeKind::Op { definition: a, hparams: our_hparams, params: our_params, .. },
				NodeKind::Op {
					definition: b,
					hparams: their_hparams,
					params: their_params,
					instance,
					..
				},
			) => {
				let shared = instance
					.and_then(|instance| self.theirs.instance(instance))
					.is_some_and(|instance| instance.shared);
				let same_definition = a == b && !shared;
				if !same_definition
					|| !same_hparams(self.ours, our_hparams, self.theirs, their_hparams)
					|| our_params.len() != their_params.len()
				{
					return false;
				}
				for (name, our_param) in our_params {
					let Some(&(_, their_param)) = their_params.iter().find(|(n, _)| n == name)
					else {
						return false;
					};
					let (Some((our_param_node, _)), Some((their_param_node, _))) = (
						Self::source(self.ours, *our_param, None, true),
						Self::source(self.theirs, their_param, self.body, false),
					) else {
						return false;
					};
					if !self.same_shape(*our_param, their_param)
						|| !self.pair(their_param_node, our_param_node)
					{
						return false;
					}
				}
				self.same_inputs(our_node, their_node, depth)
			}
			(
				NodeKind::Layer { definition: a, hparams: our_hparams, .. },
				NodeKind::Layer { definition: b, hparams: their_hparams, instance, .. },
			) => {
				let shared = self.theirs.instance(*instance).is_some_and(|i| i.shared);
				let same_definition = a == b && !shared;
				same_definition
					&& same_hparams(self.ours, our_hparams, self.theirs, their_hparams)
					&& self.same_inputs(our_node, their_node, depth)
			}
			(NodeKind::Index { indices: a }, NodeKind::Index { indices: b }) => {
				same_indices(a, b) && self.same_inputs(our_node, their_node, depth)
			}
			// spec §7.5: the names of the axes may differ, the ops they give may not
			(
				NodeKind::Rearrange { from: our_from, to: our_to },
				NodeKind::Rearrange { from: their_from, to: their_to },
			) => {
				let ours = crate::rearrange::plan(our_from, our_to);
				ours.is_some()
					&& ours == crate::rearrange::plan(their_from, their_to)
					&& self.same_inputs(our_node, their_node, depth)
			}
			_ => false,
		}
	}
}

/// Equality of static values of two graphs: layer values (spec §9.3) are references into the
/// layer values of their graph and compare by callee and hyper-parameters.
fn same_value(ours: &Graph, a: &Value, theirs: &Graph, b: &Value, depth: usize) -> bool {
	if depth > MAX_DEPTH {
		return false;
	}
	match (a, b) {
		(Value::Layer(x), Value::Layer(y)) => {
			let (Some(x), Some(y)) =
				(ours.layer_values.get(x.0 as usize), theirs.layer_values.get(y.0 as usize))
			else {
				return false;
			};
			// a shared instance is an identity, which a rule cannot have
			x.instance.is_none()
				&& y.instance.is_none()
				&& x.definition.is_some()
				&& x.definition == y.definition
				&& x.hparams.len() == y.hparams.len()
				&& x.hparams
					.iter()
					.zip(&y.hparams)
					.all(|((n, a), (m, b))| n == m && same_value(ours, a, theirs, b, depth + 1))
		}
		(Value::Tuple(x), Value::Tuple(y)) => {
			x.len() == y.len()
				&& x.iter().zip(y).all(|(a, b)| same_value(ours, a, theirs, b, depth + 1))
		}
		(Value::Layer(_), _) | (_, Value::Layer(_)) => false,
		(a, b) => loose_eq(a, b),
	}
}

fn same_hparams(
	ours: &Graph,
	our_hparams: &[(String, Value)],
	theirs: &Graph,
	their_hparams: &[(String, Value)],
) -> bool {
	our_hparams.len() == their_hparams.len()
		&& our_hparams.iter().all(|(name, value)| {
			their_hparams.iter().any(|(their_name, their_value)| {
				their_name == name && same_value(ours, value, theirs, their_value, 0)
			})
		})
}

fn same_indices(ours: &[TensorIndex], theirs: &[TensorIndex]) -> bool {
	let trim = |indices: &[TensorIndex]| -> usize {
		indices.iter().rposition(|index| *index != TensorIndex::Full).map_or(0, |last| last + 1)
	};
	let ours = ours.get(..trim(ours)).unwrap_or_default();
	let theirs = theirs.get(..trim(theirs)).unwrap_or_default();
	ours.len() == theirs.len()
		&& ours.iter().zip(theirs).all(|(a, b)| match (a, b) {
			(TensorIndex::Single(x), TensorIndex::Single(y)) => loose_eq(x, y),
			(a, b) => a == b,
		})
}

/// Compares the elaborated rule `elaborated` with the match `found` in `graph`; returns the
/// matched nodes of the body with their nodes in the elaborated rule, or `None` if they differ.
/// The pairs hold every node the pattern met and the parameter nodes of the match.
pub(super) fn compare(
	elaborated: &Graph,
	graph: &Graph,
	found: &Found,
	body: Option<NodeId>,
) -> Option<BTreeMap<NodeId, NodeId>> {
	let mut comparison = Comparison {
		ours: elaborated,
		theirs: graph,
		found,
		body,
		memo: BTreeMap::new(),
		pairs: BTreeMap::new(),
	};
	if elaborated.outputs.len() != found.outputs.len() {
		return None;
	}
	for (name, value) in &elaborated.outputs {
		let theirs = *found.outputs.get(name)?;
		if !comparison.same(*value, theirs, 0) {
			return None;
		}
	}
	let pairs = comparison.pairs;
	let complete = found.nodes.iter().all(|node| pairs.contains_key(node));
	let extra_are_params = pairs.keys().all(|node| {
		found.nodes.contains(node)
			|| matches!(graph.node(*node).map(|n| &n.kind), Some(NodeKind::Param { .. }))
	});
	(complete && extra_are_params).then_some(pairs)
}
