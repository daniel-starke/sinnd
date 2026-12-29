//! Graph IR (spec §15.1): the elaborated hierarchical graph of a model. Op calls and operators are
//! atomic nodes, layer calls are sub-graph nodes that contain the nodes of the layer body, tensor
//! values are the edges, and `for`, `scan`, `while`, `cond`, `group` and multi-node annotations are
//! container nodes (frames and clusters). Every node has a stable id (spec §15.1) and every
//! parameter a member path (interop §3.6); both are part of the output contract.
//!
//! The graph is built by [`crate::elaborate`]. Renderers and exporters only read it; they never run
//! the semantics again.

pub mod dump;

use crate::ast::ParamKind;
use crate::modules::DefinitionId;
use crate::rearrange::SizedDim;
use crate::source::Span;
use crate::statics::{ShapeValue, TensorIndex, Value};

/// A node of a [`Graph`], an index into [`Graph::nodes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeId(pub u32);

/// A tensor value (edge) of a [`Graph`], an index into [`Graph::values`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ValueId(pub u32);

/// An instance (spec §9.2) of a [`Graph`], an index into [`Graph::instances`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct InstanceId(pub u32);

/// The instance of the model itself: owner of the parameters of the model body.
pub const MODEL_INSTANCE: InstanceId = InstanceId(0);

/// An elaborated model.
#[derive(Debug, Clone, PartialEq)]
pub struct Graph {
	pub model: DefinitionId,
	/// Name of the model, the first segment of every stable id.
	pub name: String,
	/// The docstring of the model.
	pub doc: Option<String>,
	/// The hyper-parameters of the model with their elaborated values.
	pub hparams: Vec<(String, Value)>,
	pub nodes: Vec<Node>,
	pub values: Vec<ValueInfo>,
	pub instances: Vec<Instance>,
	/// Layer values that hyper-parameters refer to with [`Value::Layer`].
	pub layer_values: Vec<LayerValue>,
	/// The top-level nodes in body order.
	pub roots: Vec<NodeId>,
	/// The model inputs, by name; `None` for an absent optional input.
	pub inputs: Vec<(String, Option<ValueId>)>,
	/// The model outputs, by name.
	pub outputs: Vec<(String, ValueId)>,
}

/// One node.
#[derive(Debug, Clone, PartialEq)]
pub struct Node {
	/// Stable id (spec §15.1), e.g. `ResNet18/Stem/x#2`.
	pub id: String,
	pub kind: NodeKind,
	/// The enclosing container node; `None` at the top level.
	pub parent: Option<NodeId>,
	/// The nodes inside a container node, in body order.
	pub children: Vec<NodeId>,
	/// The tensor inputs, by input name of the callee; a variadic input gives one entry per element.
	pub inputs: Vec<NodeInput>,
	pub outputs: Vec<ValueId>,
	/// Annotations of the statement that created the node (spec §13).
	pub annotations: Vec<Annotation>,
	/// The attribute docstring of the statement (spec §14).
	pub doc: Option<String>,
	/// The source of the node: the call, operator, statement or input.
	pub span: Span,
}

/// A tensor input of a node.
#[derive(Debug, Clone, PartialEq)]
pub struct NodeInput {
	pub name: String,
	/// `None` for an optional input that is not given.
	pub value: Option<ValueId>,
}

/// What a node is.
#[derive(Debug, Clone, PartialEq)]
pub enum NodeKind {
	/// A model input.
	Input { name: String },
	/// A static scalar used as a tensor (spec §8.5).
	Const { value: Value },
	/// A `param` or `state` (spec §10), owned by an instance.
	Param { kind: ParamKind, name: String, instance: InstanceId, member_path: String },
	/// An op call or an operator (spec §8.5); `operator` is the operator spelling for charts.
	Op {
		definition: DefinitionId,
		/// The instance of an op call; `None` for an operator.
		instance: Option<InstanceId>,
		operator: Option<String>,
		/// The hyper-parameters with their elaborated values, in declaration order.
		hparams: Vec<(String, Value)>,
		/// The other static names of the op body after its static statements: shape symbols and
		/// `let` values, by name (for interop annotations, interop §2.2, and `@dims`, spec §13).
		statics: Vec<(String, Value)>,
		/// The `param`s and `state`s of the instance, by name.
		params: Vec<(String, ValueId)>,
	},
	/// Tensor indexing `x[...]` (spec §11).
	Index { indices: Vec<TensorIndex> },
	/// `Rearrange(x, from, to)` (spec §7.5): the patterns with the sizes of their axes.
	Rearrange { from: Vec<SizedDim>, to: Vec<SizedDim> },
	/// A layer call, a sub-graph whose children are the layer body.
	Layer {
		definition: DefinitionId,
		instance: InstanceId,
		hparams: Vec<(String, Value)>,
		/// The other static names of the layer body, as for [`NodeKind::Op`]; empty for layer
		/// nodes made by rewriting (spec §15.3).
		statics: Vec<(String, Value)>,
	},
	/// A `for` loop; its children are the iterations.
	For { count: usize },
	/// One iteration of a `for` loop.
	Iteration { index: usize },
	/// A `scan` loop: inputs are the sequences, then the initial carried values; outputs are the
	/// final carried values, then the stacked `yield`s.
	Scan { axis: Value, reverse: Value, body: LoopBody },
	/// A `while` loop: inputs are the initial carried values; outputs are the final carried values,
	/// then the stacked `yield`s.
	While { max: Option<Value>, axis: Value, condition: Option<ValueId>, body: LoopBody },
	/// A `cond`: inputs are the conditions of its lanes; its children are the lanes; outputs are the
	/// merged values (spec §12.3).
	Cond { merged: Vec<Merged> },
	/// One branch of a `cond`; the last lane of a `cond` without `else` passes values through.
	Lane { index: usize },
	/// A `group` cluster.
	Group { title: String },
	/// An anonymous cluster of the nodes of an annotated statement (spec §13).
	Cluster,
}

/// The wiring of a `scan` or `while` body.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LoopBody {
	/// The elements of the scanned sequences in the body (`scan` only).
	pub elements: Vec<ValueId>,
	pub carried: Vec<Carried>,
	/// The yielded values in the body.
	pub yields: Vec<ValueId>,
}

/// A carried value of a loop (spec §12.4).
#[derive(Debug, Clone, PartialEq)]
pub struct Carried {
	pub name: String,
	/// The value at the start of an iteration, inside the body.
	pub inner: ValueId,
	/// The value at the end of an iteration.
	pub last: ValueId,
}

/// A name visible after a `cond` (spec §12.3).
#[derive(Debug, Clone, PartialEq)]
pub struct Merged {
	pub name: String,
	/// The value of every lane, including the pass-through lane.
	pub lanes: Vec<ValueId>,
}

/// One tensor value.
#[derive(Debug, Clone, PartialEq)]
pub struct ValueInfo {
	/// Stable value name: the id of the producing node, with `:output` for nodes of several
	/// outputs (interop §3.5).
	pub name: String,
	pub shape: ShapeValue,
	pub producer: Producer,
}

/// Where a value comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Producer {
	/// Output `output` of a node.
	Node { node: NodeId, output: usize },
	/// A value inside a loop body: a scanned element or a carried value at the start of an
	/// iteration.
	Body { frame: NodeId },
}

/// An instance: the owner of parameters (spec §9.2).
#[derive(Debug, Clone, PartialEq)]
pub struct Instance {
	/// `None` for the model instance.
	pub definition: Option<DefinitionId>,
	/// The member path of the instance (interop §3.6), empty for the model.
	pub path: String,
	/// A `let`-bound instance; every call through it shares its parameters.
	pub shared: bool,
	/// The `param`s and `state`s, by name.
	pub params: Vec<(String, ValueId)>,
}

/// A layer value used as a hyper-parameter (spec §9.3).
#[derive(Debug, Clone, PartialEq)]
pub struct LayerValue {
	/// `None` if not known.
	pub definition: Option<DefinitionId>,
	/// The hyper-parameters given where the value was made.
	pub hparams: Vec<(Option<String>, Value)>,
	/// The shared instance; `None` for a template.
	pub instance: Option<InstanceId>,
}

/// An evaluated annotation (spec §13).
#[derive(Debug, Clone, PartialEq)]
pub struct Annotation {
	pub name: String,
	/// The arguments, with their names for named arguments.
	pub args: Vec<(Option<String>, Value)>,
	pub span: Span,
}

impl Graph {
	/// Returns a node.
	pub fn node(&self, id: NodeId) -> Option<&Node> {
		self.nodes.get(id.0 as usize)
	}

	/// Returns a value.
	pub fn value(&self, id: ValueId) -> Option<&ValueInfo> {
		self.values.get(id.0 as usize)
	}

	/// Returns an instance.
	pub fn instance(&self, id: InstanceId) -> Option<&Instance> {
		self.instances.get(id.0 as usize)
	}

	/// Returns the node with the stable id `id`.
	pub fn find(&self, id: &str) -> Option<NodeId> {
		let index = self.nodes.iter().position(|node| node.id == id)?;
		Some(NodeId(u32::try_from(index).ok()?))
	}

	/// Returns the children of a container node, or the top-level nodes for `None`.
	pub fn children(&self, parent: Option<NodeId>) -> &[NodeId] {
		match parent {
			None => &self.roots,
			Some(id) => self.node(id).map_or(&[], |node| node.children.as_slice()),
		}
	}
}
