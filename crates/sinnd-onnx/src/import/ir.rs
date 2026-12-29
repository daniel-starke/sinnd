//! The intermediate form of an import: the values and nodes of one ONNX graph body (the main
//! graph, a function or a subgraph of `If`/`Scan`/`Loop`) after every node has been mapped to a
//! SiNND construct. The emitter ([`super::emit`]) turns it into statements.

use super::catalog::Mapped;
use super::fold::Folded;
use crate::onnx::DataType;
use sinnd::statics::{ShapeValue, TensorIndex, Value};

/// A value of a [`Body`], an index into [`Body::values`].
pub(crate) type ValueIx = usize;

/// Where a value comes from.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Origin {
	/// A graph input that is no initializer.
	Input,
	/// An initializer (of the main graph or a subgraph).
	Initializer,
	/// Output `output` of node `node`.
	Node { node: usize, output: usize },
	/// A value of an enclosing body, by ONNX name (subgraphs see the values around them).
	Outer,
}

/// One value.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ValueData {
	/// The ONNX name.
	pub onnx: String,
	pub shape: ShapeValue,
	pub dtype: DataType,
	pub origin: Origin,
	/// The value at import time, if it is known (constants, shape computations).
	pub folded: Option<Folded>,
	/// An initializer or graph input of the main graph (also seen from a subgraph), which may
	/// become a `param` or `state` (interop §5.1).
	pub free: bool,
	/// The shape comes from the ONNX model, not from SiNND: the binding states it (spec §6.3).
	pub annotate: bool,
	pub doc: String,
}

/// What a declared weight becomes (interop §5.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Weight {
	/// A `param` or `state` of the op call that uses it.
	OfCall,
	/// A `param` of the body.
	Param,
	/// A `state` of the body.
	State,
	/// A tensor input of the body.
	Input,
	/// Only read as a static value: no declaration.
	Folded,
	Unused,
}

/// A generated `op` declaration for an ONNX operator without SiNND mapping (interop §5.1).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Generated {
	pub name: String,
	pub op_type: String,
	pub domain: String,
	/// The inputs, `true` for an optional one.
	pub inputs: Vec<bool>,
	/// Hyper-parameter names (identifiers) with the ONNX attribute names and their types.
	pub attributes: Vec<GeneratedAttr>,
	pub outputs: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GeneratedAttr {
	pub hparam: String,
	pub onnx: String,
	/// The SiNND type, e.g. `int` or `(float...)`.
	pub ty: &'static str,
}

/// What a node becomes.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Kind {
	/// A call of a std op (or of a std op raised from several nodes).
	Std(Mapped),
	/// Tensor indexing `x[...]` (spec §11) from `Slice`/`Squeeze`.
	Index(Vec<TensorIndex>),
	/// A call of the generated op `op` with these hyper-parameter values.
	Generated { op: usize, hparams: Vec<(String, Value)> },
	/// A call of the layer imported from a model-local function.
	Layer { layer: usize, hparams: Vec<(String, Value)> },
	/// The output is the first input (`Cast`: SiNND tensors have no element type).
	Alias,
	/// A `Constant`: a literal where it is used, `const(...)` or a `state` (interop §5.1).
	Constant,
	/// `Gather(Shape(tensor), [axis])` of a dim `_` (spec §7.4, interop §3.3): `let name =
	/// size(tensor, axis)`; the value folds to the name.
	Size { tensor: ValueIx, axis: i64, name: String },
	/// `If` → `cond` (interop §3.2).
	Cond { branches: Vec<Body> },
	/// `Scan` → `scan`.
	Scan { body: Box<Body>, carried: usize, axis: i64, reverse: bool },
	/// `Loop` → `while`: the body has the inputs and outputs of the ONNX body (iteration number,
	/// condition, carried values; condition, carried values, stacked values).
	While { body: Box<Body>, max: Option<Value>, carried: usize, axis: i64 },
	/// Replaced by a raised node; not emitted.
	Raised,
}

/// One node.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Node {
	/// The ONNX node name.
	pub name: String,
	pub op_type: String,
	pub domain: String,
	pub doc: String,
	/// `sinnd.*` metadata of the node: annotation name and value text.
	pub annotations: Vec<(String, String)>,
	/// The group path of `sinnd.group` (interop §3.5).
	pub group: Vec<String>,
	pub inputs: Vec<Option<ValueIx>>,
	/// `None` for an output that is not named.
	pub outputs: Vec<Option<ValueIx>>,
	/// The ONNX attributes.
	pub attributes: Vec<crate::onnx::AttributeProto>,
	/// The number of ONNX inputs; inputs after them are values its subgraphs read.
	pub onnx_inputs: usize,
	/// Inputs that ops in the subgraphs use as their `param`s or `state`s.
	pub param_inputs: Vec<usize>,
	pub kind: Kind,
	/// Raised by a decomposition match (interop §5.3).
	pub raised: bool,
}

/// One graph body.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Body {
	pub values: Vec<ValueData>,
	pub nodes: Vec<Node>,
	/// The tensor inputs of the body, in order.
	pub inputs: Vec<ValueIx>,
	/// The weights (initializers, and graph inputs used as weights) with what they become.
	pub weights: Vec<(ValueIx, Weight)>,
	/// Values of enclosing bodies that ops of this body use as `param`s or `state`s.
	pub outer_params: Vec<ValueIx>,
	/// The calls of each shared instance (spec §9.2, interop §5.1), in node order: std op calls
	/// that read the same weights at their param slots.
	pub instances: Vec<Vec<usize>>,
	pub outputs: Vec<ValueIx>,
}

impl Body {
	pub fn value(&self, index: ValueIx) -> Option<&ValueData> {
		self.values.get(index)
	}

	/// The value of this body named `name`.
	pub fn find(&self, name: &str) -> Option<ValueIx> {
		self.values.iter().position(|value| value.onnx == name)
	}

	/// The shared instance whose call node `index` is.
	pub fn instance_of(&self, index: usize) -> Option<usize> {
		self.instances.iter().position(|calls| calls.contains(&index))
	}

	/// The consumers of every value: node and input position.
	pub fn consumers(&self) -> Vec<Vec<(usize, usize)>> {
		let mut consumers = vec![Vec::new(); self.values.len()];
		for (node_index, node) in self.nodes.iter().enumerate() {
			for (position, input) in node.inputs.iter().enumerate() {
				if let Some(slot) = input.and_then(|value| consumers.get_mut(value)) {
					slot.push((node_index, position));
				}
			}
		}
		consumers
	}
}
