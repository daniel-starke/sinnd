//! Lowering of the graph IR to ONNX nodes: op calls through their mapping (interop §2.2) or
//! decomposition (interop §4.4), indexing as `Slice` + `Squeeze` (interop §4.1), layers, `for`,
//! groups and clusters inlined, `cond`/`scan`/`while` as `If`/`Scan`/`Loop` (interop §3.2).
//!
//! A [`GraphCx`] is one IR graph being lowered: the model, or the elaborated decomposition of an
//! op call, whose ids are rewritten to lie below the id of the call and whose casts are silent.

use super::emit::{Body, Emitted, NodeMeta};
use super::mapping::{InputSpec, Mapping, std_module};
use super::types::{self, Rule, Whole};
use super::weights::{is_float, is_integer};
use super::{Exporter, Lower, Unit, decomposition_file};
use crate::onnx::{AttributeProto, DataType, StringStringEntryProto};
use sinnd::ast::{Expr, ExprKind};
use sinnd::diag::{Code, Diagnostics};
use sinnd::elaborate::{LayerInput, elaborate_layer};
use sinnd::graph::{Annotation, Graph, Node, NodeId, NodeKind, Producer, ValueId};
use sinnd::interop::arguments;
use sinnd::modules::{DefinitionId, Lookup, StdModule, load_decomposition};
use sinnd::rearrange::SizedDim;
use sinnd::semantics::check_program;
use sinnd::source::Span;
use sinnd::statics::{FloatValue, Int, ShapeValue, TensorIndex, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

/// Most nested decompositions (a decomposition whose ops decompose again).
const MAX_DECOMPOSITION_DEPTH: usize = 16;

/// What an IR value is in ONNX.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Slot {
	Value(Emitted),
	/// A static scalar used as a tensor (spec §8.5); its type comes from its consumer.
	Const(Value),
}

/// One IR graph being lowered.
pub(crate) struct GraphCx {
	pub unit: Rc<Unit>,
	pub graph: Rc<Graph>,
	pub slots: BTreeMap<ValueId, Slot>,
	/// Names fixed by the caller (model outputs), by value.
	pub names: BTreeMap<ValueId, String>,
	/// Ids of this graph start with the first text, which becomes the second.
	pub rename: Option<(String, String)>,
	/// The graph is a std decomposition: casts of the values it computes are by design and not
	/// reported (interop §2.3), casts of the values it gets are.
	pub decomposition: bool,
	/// The names of the values a decomposition gets from its caller.
	pub given: BTreeSet<String>,
	/// Titles of the enclosing groups.
	pub groups: Vec<String>,
	/// The doc string and metadata of the op call a decomposition replaces.
	pub inherited: Option<NodeMeta>,
	pub depth: usize,
	consumers: Option<BTreeMap<ValueId, Vec<(NodeId, String)>>>,
}

impl GraphCx {
	pub fn new(
		unit: Rc<Unit>,
		graph: Rc<Graph>,
		rename: Option<(String, String)>,
		decomposition: bool,
	) -> Self {
		GraphCx {
			unit,
			graph,
			slots: BTreeMap::new(),
			names: BTreeMap::new(),
			rename,
			decomposition,
			given: BTreeSet::new(),
			groups: Vec::new(),
			inherited: None,
			depth: 0,
			consumers: None,
		}
	}

	/// Returns `true` if a cast of `value` is not reported: it is computed inside a decomposition.
	pub fn quiet(&self, value: &Emitted) -> bool {
		self.decomposition && !self.given.contains(&value.name)
	}

	/// The ONNX name of an id of this graph.
	pub fn id(&self, text: &str) -> String {
		if let Some((from, to)) = &self.rename
			&& let Some(rest) = text.strip_prefix(from.as_str())
			&& (rest.is_empty() || rest.starts_with(['/', ':']))
		{
			return format!("{to}{rest}");
		}
		text.to_owned()
	}

	pub fn value_name(&self, value: ValueId) -> String {
		if let Some(name) = self.names.get(&value) {
			return name.clone();
		}
		self.id(self.graph.value(value).map_or("~value", |info| info.name.as_str()))
	}

	fn shape(&self, value: ValueId) -> ShapeValue {
		self.graph.value(value).map_or_else(ShapeValue::unknown, |info| info.shape.clone())
	}

	/// The consumers of every value: node and input name.
	fn consumers(&mut self) -> &BTreeMap<ValueId, Vec<(NodeId, String)>> {
		let graph = self.graph.clone();
		self.consumers.get_or_insert_with(|| {
			let mut consumers: BTreeMap<ValueId, Vec<(NodeId, String)>> = BTreeMap::new();
			for (index, node) in graph.nodes.iter().enumerate() {
				for input in &node.inputs {
					if let Some(value) = input.value {
						let entry = consumers.entry(value).or_default();
						entry.push((NodeId(index as u32), input.name.clone()));
					}
				}
			}
			consumers
		})
	}
}

/// How a node uses one of its inputs, as far as indices are concerned (interop §2.3 rule 4).
enum IndexUse {
	/// As indices.
	Index,
	/// The outputs of the node hold the same values in another arrangement.
	Moved,
	/// As numbers.
	Value,
	/// Not at all: layers, groups, clusters and unrolled `for`s list the values their bodies read,
	/// but only the body nodes consume them.
	Structure,
}

fn index_use(unit: &Unit, consumer: &NodeKind, input: &str) -> IndexUse {
	let definition = match consumer {
		NodeKind::Layer { .. }
		| NodeKind::Group { .. }
		| NodeKind::Cluster
		| NodeKind::For { .. }
		| NodeKind::Iteration { .. } => return IndexUse::Structure,
		NodeKind::Index { .. } | NodeKind::Rearrange { .. } => return IndexUse::Moved,
		NodeKind::Op { definition, .. } => *definition,
		_ => return IndexUse::Value,
	};
	let op = unit.program.definition(definition).map_or("", |d| d.name.name.as_str());
	match (std_module(unit, definition), op, input) {
		(Some(StdModule::Core), "Gather" | "GatherElements" | "ScatterND", "indices")
		| (Some(StdModule::Core), "Slice", "starts" | "ends" | "axes" | "steps")
		| (Some(StdModule::Nn), "Embedding", "tokens") => IndexUse::Index,
		(
			Some(StdModule::Core),
			"Gather" | "GatherElements" | "Slice" | "Split" | "Reshape" | "Flatten" | "Squeeze"
			| "Unsqueeze" | "Expand" | "Permute" | "Transpose" | "Identity",
			"x",
		) => IndexUse::Moved,
		_ => IndexUse::Value,
	}
}

/// Returns `true` if a layer input has a `@dtype` hint of a float type.
fn has_float_hint(input: &sinnd::ast::Input) -> bool {
	input.annotations.iter().filter(|annotation| annotation.name.name == "dtype").any(|hint| {
		matches!(arguments(hint).as_slice(), [(None, Expr { kind: ExprKind::Symbol(name), .. })]
			if super::dtype_from_name(name).is_some_and(is_float))
	})
}

/// Formats annotation arguments for `metadata_props` (interop §3.5): a single string as it is.
pub(crate) fn annotation_text(annotation: &Annotation) -> String {
	match annotation.args.as_slice() {
		[(None, Value::Str(text))] => text.clone(),
		args => args
			.iter()
			.map(|(name, value)| match name {
				Some(name) => format!("{name}={value}"),
				None => value.to_string(),
			})
			.collect::<Vec<_>>()
			.join(", "),
	}
}

impl Exporter<'_> {
	pub fn lower_nodes(&mut self, cx: &mut GraphCx, nodes: &[NodeId]) -> Lower<()> {
		for &id in nodes {
			self.lower_node(cx, id)?;
		}
		Ok(())
	}

	/// Sets the doc string and metadata of the ONNX nodes of an IR node (interop §3.5).
	fn set_meta(&mut self, cx: &GraphCx, node: &Node) {
		if let Some(inherited) = &cx.inherited {
			self.meta = inherited.clone();
			return;
		}
		let mut metadata: Vec<StringStringEntryProto> = node
			.annotations
			.iter()
			// interop §3.5: `@onnx_name` is expressed by the names
			.filter(|annotation| annotation.name != "onnx_name")
			.map(|annotation| StringStringEntryProto {
				key: format!("sinnd.{}", annotation.name),
				value: annotation_text(annotation),
			})
			.collect();
		if !cx.groups.is_empty() {
			metadata.push(StringStringEntryProto {
				key: "sinnd.group".to_owned(),
				value: cx.groups.join("/"),
			});
		}
		let mut doc = node.doc.clone().unwrap_or_default();
		// node-level `metadata_props` needs IR version 10 (interop §3.5)
		if super::ir_version(self.options.opset) < 10 && !metadata.is_empty() {
			for entry in std::mem::take(&mut metadata) {
				if !doc.is_empty() {
					doc.push('\n');
				}
				doc.push_str(&format!("{}: {}", entry.key, entry.value));
			}
		}
		self.meta = NodeMeta { doc, metadata };
	}

	/// Annotations of IR nodes that give no ONNX node of their own go to the model metadata,
	/// keyed `sinnd.<name>:<id>` (interop §3.5).
	fn container_metadata(&mut self, cx: &GraphCx, node: &Node) {
		if cx.inherited.is_some() {
			return;
		}
		for annotation in &node.annotations {
			if annotation.name == "dtype" || annotation.name == "onnx_name" {
				continue;
			}
			self.metadata.push(StringStringEntryProto {
				key: format!("sinnd.{}:{}", annotation.name, cx.id(&node.id)),
				value: annotation_text(annotation),
			});
		}
	}

	fn lower_node(&mut self, cx: &mut GraphCx, id: NodeId) -> Lower<()> {
		let graph = cx.graph.clone();
		let Some(node) = graph.node(id) else { return Ok(()) };
		match &node.kind {
			NodeKind::Input { .. } => {
				self.container_metadata(cx, node);
				Ok(())
			}
			NodeKind::Const { value } => {
				if let Some(&output) = node.outputs.first() {
					cx.slots.insert(output, Slot::Const(value.clone()));
				}
				Ok(())
			}
			NodeKind::Param { member_path, .. } => {
				let declared =
					node.outputs.first().is_some_and(|value| cx.slots.contains_key(value));
				if declared {
					return Ok(());
				}
				Err(self.error(
					Code::ExportUnsupported,
					node.span,
					format!("the parameter `{member_path}` has no ONNX value"),
				))
			}
			NodeKind::Op { .. } => {
				self.set_meta(cx, node);
				self.lower_op(cx, node)
			}
			NodeKind::Index { indices } => {
				self.set_meta(cx, node);
				self.lower_index(cx, node, indices)
			}
			NodeKind::Rearrange { from, to } => {
				self.set_meta(cx, node);
				self.lower_rearrange(cx, node, from, to)
			}
			NodeKind::Layer { definition, .. } => {
				let positions = self.expect_floats(cx, *definition, node);
				let result = match self.options.functions && self.lower_function(cx, node)? {
					true => Ok(()),
					false => {
						self.container_metadata(cx, node);
						self.lower_nodes(cx, &node.children)
					}
				};
				for (name, known) in positions {
					match known {
						Some(known) => self.whole.insert(name, known),
						None => self.whole.remove(&name),
					};
				}
				result
			}
			NodeKind::For { .. }
			| NodeKind::Iteration { .. }
			| NodeKind::Cluster
			| NodeKind::Lane { .. } => {
				self.container_metadata(cx, node);
				self.lower_nodes(cx, &node.children)
			}
			NodeKind::Group { title } => {
				self.container_metadata(cx, node);
				cx.groups.push(title.clone());
				let result = self.lower_nodes(cx, &node.children);
				cx.groups.pop();
				result
			}
			NodeKind::Cond { .. } => {
				self.set_meta(cx, node);
				self.lower_cond(cx, node)
			}
			NodeKind::Scan { .. } => {
				self.set_meta(cx, node);
				self.lower_scan(cx, node)
			}
			NodeKind::While { .. } => {
				self.set_meta(cx, node);
				self.lower_while(cx, node)
			}
		}
	}

	/// Marks the integer tensors a layer gets for inputs with a float `@dtype` hint: the layer
	/// computes with floats, so their casts in its body are by design (interop §2.3). Returns the
	/// names it marked with what was known about them before.
	fn expect_floats(
		&mut self,
		cx: &GraphCx,
		id: DefinitionId,
		node: &Node,
	) -> Vec<(String, Option<Whole>)> {
		let unit = cx.unit.clone();
		let Some(layer) = unit.program.definition(id) else { return Vec::new() };
		let mut marked = Vec::new();
		for input in layer.signature.inputs.iter().filter(|input| has_float_hint(input)) {
			let values = node.inputs.iter().filter(|given| given.name == input.name.name);
			for value in values.filter_map(|given| given.value) {
				let Some(Slot::Value(emitted)) = cx.slots.get(&value) else { continue };
				let known = self.whole.get(&emitted.name).copied();
				if is_integer(emitted.dtype) && known != Some(Whole::Convertible) {
					self.whole.insert(emitted.name.clone(), Whole::Convertible);
					marked.push((emitted.name.clone(), known));
				}
			}
		}
		marked
	}

	/// The names and shapes of the outputs of a node; names are claimed.
	fn outputs_of(&mut self, cx: &GraphCx, node: &Node) -> Vec<(String, ShapeValue)> {
		node.outputs
			.iter()
			.map(|&value| {
				let name = cx.value_name(value);
				(self.fresh(&name), cx.shape(value))
			})
			.collect()
	}

	fn slot_name(slot: &Slot) -> Option<String> {
		match slot {
			Slot::Value(emitted) => Some(emitted.name.clone()),
			Slot::Const(_) => None,
		}
	}

	fn assign(&mut self, cx: &mut GraphCx, values: &[ValueId], emitted: Vec<Emitted>) {
		for (&value, emitted) in values.iter().zip(emitted) {
			self.add_dim_sources(&emitted);
			cx.slots.insert(value, Slot::Value(emitted));
		}
	}

	fn slot(&mut self, cx: &GraphCx, value: Option<ValueId>, span: Span) -> Lower<Option<Slot>> {
		let Some(value) = value else { return Ok(None) };
		match cx.slots.get(&value) {
			Some(slot) => Ok(Some(slot.clone())),
			None => {
				let name = cx.value_name(value);
				Err(self.error(
					Code::ExportUnsupported,
					span,
					format!("the value `{name}` is used before it is computed"),
				))
			}
		}
	}

	// --- ops ---

	fn lower_op(&mut self, cx: &mut GraphCx, node: &Node) -> Lower<()> {
		let NodeKind::Op { definition, .. } = &node.kind else { return Ok(()) };
		let unit = cx.unit.clone();
		let name =
			unit.program.definition(*definition).map(|d| d.name.name.clone()).unwrap_or_default();
		if std_module(&unit, *definition) == Some(StdModule::Nn) {
			match name.as_str() {
				"Dropout" if self.options.drop_dropout => {
					let input = node.inputs.first().and_then(|input| input.value);
					let slot = self.slot(cx, input, node.span)?;
					if let (Some(slot), Some(&output)) = (slot, node.outputs.first()) {
						cx.slots.insert(output, slot);
					}
					return Ok(());
				}
				"RNN" | "GRU" | "LSTM" => {
					let names = Self::call_names(node);
					if let Mapping::Operator { .. } =
						self.mapping(&unit, *definition, &names, node.span)?
					{
						return self.lower_recurrent(cx, node, &name);
					}
				}
				_ => {}
			}
		}
		if std_module(&unit, *definition) == Some(StdModule::Core)
			&& matches!(name.as_str(), "zeros_like" | "ones_like")
		{
			return self.lower_filled_like(cx, node, name == "ones_like");
		}
		match self.mapping(&unit, *definition, &Self::call_names(node), node.span)? {
			Mapping::Operator { op_type, domain } => {
				self.lower_mapped(cx, node, &op_type, &domain, false)
			}
			Mapping::Custom { op_type, domain } => {
				self.lower_mapped(cx, node, &op_type, &domain, true)
			}
			Mapping::Decompose { module, name } => {
				self.lower_decomposition(cx, node, module, &name)
			}
		}
	}

	/// interop §4.2: `zeros_like(x)` and `ones_like(x)` are `ConstantOfShape(Shape(x))` in the type
	/// of `x`, so dims unknown before run time work too.
	fn lower_filled_like(&mut self, cx: &mut GraphCx, node: &Node, ones: bool) -> Lower<()> {
		let input = node.inputs.first().and_then(|input| input.value);
		let Some(Slot::Value(x)) = self.slot(cx, input, node.span)? else {
			return Err(self.error(
				Code::ExportUnsupported,
				node.span,
				"the input must be a tensor",
			));
		};
		let shape = self.shape_of(&x);
		let fill = super::weights::Values::Int(vec![i64::from(ones)]);
		let value = super::weights::tensor(x.dtype, vec![1], &fill);
		let outputs = self.outputs_of(cx, node);
		let Some((output, output_shape)) = outputs.into_iter().next() else { return Ok(()) };
		let name = self.fresh_node(&cx.id(&node.id));
		let attributes = vec![AttributeProto::tensor("value", value)];
		self.push_node(
			"ConstantOfShape",
			"",
			name,
			vec![shape.name],
			vec![output.clone()],
			attributes,
		);
		let emitted = Emitted { name: output, dtype: x.dtype, shape: output_shape };
		self.assign(cx, &node.outputs, vec![emitted]);
		Ok(())
	}

	/// The static names of an op call for its annotations: hyper-parameters, then shape symbols
	/// and `let` values of the body (interop §2.2).
	pub(crate) fn call_names(node: &Node) -> Vec<(String, Value)> {
		let NodeKind::Op { hparams, statics, .. } = &node.kind else { return Vec::new() };
		hparams.iter().chain(statics).cloned().collect()
	}

	/// The element type of an `int` constant made by this node (interop §2.3 rule 4): `int64` if
	/// all its uses are indices, also after ops that only move its values, else the real type.
	fn int_type(&mut self, cx: &mut GraphCx, node: &Node) -> DataType {
		let graph = cx.graph.clone();
		let unit = cx.unit.clone();
		let consumers = cx.consumers();
		let mut pending = node.outputs.clone();
		let mut seen: BTreeSet<ValueId> = BTreeSet::new();
		while let Some(value) = pending.pop() {
			if !seen.insert(value) {
				continue;
			}
			let mut used = false;
			for (consumer, input) in consumers.get(&value).into_iter().flatten() {
				let Some(node) = graph.node(*consumer) else { continue };
				match index_use(&unit, &node.kind, input) {
					IndexUse::Structure => continue,
					IndexUse::Index => {}
					IndexUse::Moved => pending.extend(&node.outputs),
					IndexUse::Value => return self.options.real_type,
				}
				used = true;
			}
			if !used {
				return self.options.real_type;
			}
		}
		DataType::INT64
	}

	/// A static value as a node input (interop §2.2): `int` → `int64`, `float` → the real type,
	/// `bool` → `bool`; scalars rank 0, tuples and shapes rank 1, symbolic dims computed at run
	/// time, `_` in a `Reshape` shape `-1`. Inputs of a fixed type get it.
	fn static_input(
		&mut self,
		value: &Value,
		op_type: &str,
		index: usize,
		span: Span,
	) -> Lower<Emitted> {
		let fixed = types::fixed_input(op_type, index);
		let real = self.options.real_type;
		let unknown = (op_type == "Reshape").then_some(-1);
		let emitted = match value {
			Value::Int(int) => self.dim_scalar(int, span)?,
			Value::Float(FloatValue::Concrete(_) | FloatValue::Symbolic(_))
			| Value::Bool(Some(_)) => {
				let dtype = match value {
					Value::Bool(_) => DataType::BOOL,
					_ => fixed.unwrap_or(real),
				};
				self.static_scalar(value, dtype, span)?
			}
			Value::Shape(shape) => match shape.dims() {
				Some(dims) => self.dims_tensor(dims, unknown, span)?,
				None => {
					return Err(self.error(
						Code::ExportNeedsRank,
						span,
						format!("the rank of the shape {shape} must be known for ONNX"),
					));
				}
			},
			Value::Tuple(items) if items.iter().all(|item| matches!(item, Value::Int(_))) => {
				let dims: Vec<Int> = items
					.iter()
					.map(|item| match item {
						Value::Int(int) => int.clone(),
						_ => Int::Unknown,
					})
					.collect();
				self.dims_tensor(&dims, unknown, span)?
			}
			Value::Tuple(items) => {
				let mut floats = Vec::with_capacity(items.len());
				let mut bools = Vec::with_capacity(items.len());
				for item in items {
					match item {
						Value::Float(FloatValue::Concrete(float)) => floats.push(*float),
						Value::Int(Int::Concrete(int)) => floats.push(*int as f64),
						Value::Bool(Some(flag)) => bools.push(*flag),
						other => {
							return Err(self.error(
								Code::ExportNeedsConcrete,
								span,
								format!("the input value `{other}` is not known before run time"),
							));
						}
					}
				}
				let length = items.len() as i64;
				let (dtype, values) = if bools.len() == items.len() && !items.is_empty() {
					(DataType::BOOL, super::weights::Values::Bool(bools))
				} else {
					(fixed.unwrap_or(real), super::weights::Values::Float(floats))
				};
				let tensor = super::weights::tensor(dtype, vec![length], &values);
				self.constant(tensor, ShapeValue::Ranked(vec![Int::Concrete(length)]))
			}
			other => {
				return Err(self.error(
					Code::ExportNeedsConcrete,
					span,
					format!("the input value `{other}` is not known before run time"),
				));
			}
		};
		Ok(match fixed {
			Some(fixed) if fixed != emitted.dtype => self.convert(&emitted, fixed),
			_ => emitted,
		})
	}

	/// An op node through its annotations (interop §2.2), or a custom op (interop §4.6) with the
	/// tensor inputs, params and every hyper-parameter as an attribute.
	fn lower_mapped(
		&mut self,
		cx: &mut GraphCx,
		node: &Node,
		op_type: &str,
		domain: &str,
		custom: bool,
	) -> Lower<()> {
		let NodeKind::Op { definition, hparams, params, .. } = &node.kind else { return Ok(()) };
		let unit = cx.unit.clone();
		let names = Self::call_names(node);
		let tensor_inputs: Vec<String> = unit
			.program
			.definition(*definition)
			.map(|d| d.signature.inputs.iter().map(|input| input.name.name.clone()).collect())
			.unwrap_or_default();
		let param_names: Vec<String> = params.iter().map(|(name, _)| name.clone()).collect();
		let specs = match custom {
			true => None,
			false => self.input_specs(&unit, *definition, &names, &tensor_inputs, &param_names)?,
		};
		let mut slots: Vec<Option<Slot>> = Vec::new();
		let mut used = Vec::new();
		match specs {
			Some((specs, names_used)) => {
				used = names_used;
				for spec in specs {
					match spec {
						InputSpec::Tensor(name) => {
							let values: Vec<Option<ValueId>> = node
								.inputs
								.iter()
								.filter(|i| i.name == name)
								.map(|i| i.value)
								.collect();
							if values.is_empty() {
								slots.push(None);
							}
							for value in values {
								slots.push(self.slot(cx, value, node.span)?);
							}
						}
						InputSpec::Param(name) => {
							let value =
								params.iter().find(|(param, _)| *param == name).map(|(_, v)| *v);
							slots.push(self.slot(cx, value, node.span)?);
						}
						InputSpec::Empty => slots.push(None),
						// interop §2.3: a static scalar takes the type of its partners, like a
						// constant of a tensor expression
						InputSpec::Static(
							value @ (Value::Int(_) | Value::Float(_) | Value::Bool(_)),
						) => {
							slots.push(Some(Slot::Const(value)));
						}
						InputSpec::Static(value) => {
							let emitted = match (&value, slots.as_slice()) {
								(Value::Shape(shape), [Some(Slot::Value(data))])
									if op_type == "Reshape" && shape.dims().is_some() =>
								{
									let input = data.shape.clone();
									let dims = shape.dims().unwrap_or_default();
									self.reshape_dims(&input, dims, Some(-1), node.span)?
								}
								_ => self.static_input(&value, op_type, slots.len(), node.span)?,
							};
							slots.push(Some(Slot::Value(emitted)));
						}
					}
				}
			}
			None => {
				for input in &node.inputs {
					slots.push(self.slot(cx, input.value, node.span)?);
				}
				for (_, value) in params {
					slots.push(self.slot(cx, Some(*value), node.span)?);
				}
			}
		}
		let int_type = self.int_type(cx, node);
		let mut attributes = match custom {
			true => {
				let mut attributes = Vec::new();
				for (name, value) in hparams {
					let mut found = self.attributes_of_values(
						&[(name.clone(), value.clone())],
						int_type,
						node.span,
					)?;
					attributes.append(&mut found);
				}
				attributes
			}
			false => self.attributes(&unit, node, &used, int_type)?,
		};
		if op_type == "ConstantOfShape" && domain.is_empty() {
			// the fill value is a one-element rank-1 tensor
			for attribute in &mut attributes {
				if let Some(tensor) = attribute.t.as_mut().filter(|t| t.dims.is_empty()) {
					tensor.dims = vec![1];
				}
			}
		}
		if op_type == "Reshape" && domain.is_empty() {
			// interop §3.3: a literal 0 dim keeps its meaning only with `allowzero`
			let shape = names.iter().find(|(name, _)| name == "shape").map(|(_, value)| value);
			let zero = match shape {
				Some(Value::Shape(shape)) => {
					shape.dims().is_some_and(|dims| dims.contains(&Int::Concrete(0)))
				}
				_ => false,
			};
			if zero {
				attributes.push(AttributeProto::int("allowzero", 1));
			}
		}
		let outputs = self.outputs_of(cx, node);
		let name = self.fresh_node(&cx.id(&node.id));
		let emitted =
			self.typed_node(cx, op_type, domain, name, slots, attributes, outputs, node.span)?;
		self.assign(cx, &node.outputs, emitted);
		Ok(())
	}

	/// Attributes of named values without annotation (custom ops, interop §4.6).
	fn attributes_of_values(
		&mut self,
		values: &[(String, Value)],
		int_type: DataType,
		span: Span,
	) -> Lower<Vec<AttributeProto>> {
		let mut attributes = Vec::new();
		for (name, value) in values {
			if matches!(value, Value::Layer(_)) {
				return Err(self.error(
					Code::ExportUnsupported,
					span,
					format!(
						"the hyper-parameter `{name}` is a layer value, which ONNX attributes cannot hold"
					),
				));
			}
			attributes.extend(self.attribute_of(name, value, int_type, span)?);
		}
		Ok(attributes)
	}

	// --- decompositions (interop §4.4) ---

	pub fn has_decomposition(&mut self, module: StdModule, name: &str) -> bool {
		let Some(file) = decomposition_file(module) else { return false };
		file.source.contains(&format!("\nlayer {name}("))
	}

	fn decomposition_unit(&mut self, module: StdModule, span: Span) -> Lower<Rc<Unit>> {
		let Some(file) = decomposition_file(module) else {
			return Err(self.error(
				Code::ExportUnsupported,
				span,
				"the decomposition file is missing",
			));
		};
		if let Some(Some(unit)) = self.decompositions.get(file.file_name) {
			return Ok(unit.clone());
		}
		let mut diagnostics = Diagnostics::new();
		let program = load_decomposition(file, self.map, &mut diagnostics);
		let semantics = check_program(&program, &mut diagnostics);
		let failed = diagnostics.has_errors();
		for diagnostic in diagnostics.items() {
			self.diagnostics.push(diagnostic.clone());
		}
		if failed {
			self.decompositions.insert(file.file_name, None);
			return Err(super::Reported);
		}
		let unit = Rc::new(Unit { program, semantics });
		self.decompositions.insert(file.file_name, Some(unit.clone()));
		Ok(unit)
	}

	fn lower_decomposition(
		&mut self,
		cx: &mut GraphCx,
		node: &Node,
		module: StdModule,
		name: &str,
	) -> Lower<()> {
		let NodeKind::Op { hparams, params, .. } = &node.kind else { return Ok(()) };
		if cx.depth >= MAX_DECOMPOSITION_DEPTH {
			return Err(self.error(
				Code::ExportUnsupported,
				node.span,
				"decompositions nest too deeply",
			));
		}
		let unit = self.decomposition_unit(module, node.span)?;
		let layer = match unit.program.lookup(unit.program.root(), name) {
			Lookup::Found(id) if id.module == unit.program.root() => id,
			_ => {
				return Err(self.error(
					Code::ExportUnsupported,
					node.span,
					format!("the decomposition of `{name}` is missing"),
				));
			}
		};
		let Some(definition) = unit.program.definition(layer) else { return Ok(()) };
		let mut inputs = Vec::with_capacity(definition.signature.inputs.len());
		for input in &definition.signature.inputs {
			let shapes: Vec<ShapeValue> = node
				.inputs
				.iter()
				.filter(|given| given.name == input.name.name)
				.filter_map(|given| given.value.map(|value| cx.shape(value)))
				.collect();
			inputs.push(match (input.variadic, shapes.into_iter().next()) {
				(true, _) => LayerInput::Variadic(
					node.inputs
						.iter()
						.filter(|given| given.name == input.name.name)
						.filter_map(|given| given.value.map(|value| cx.shape(value)))
						.collect(),
				),
				(false, Some(shape)) => LayerInput::Tensor(shape),
				(false, None) => LayerInput::Absent,
			});
		}
		let key = format!("{name}:{inputs:?}:{hparams:?}");
		let graph = match self.decomposition_graphs.get(&key) {
			Some(graph) => graph.clone(),
			None => {
				let elaborated = elaborate_layer(
					&unit.program,
					&unit.semantics,
					layer,
					&inputs,
					hparams,
					self.diagnostics,
				);
				let Some(elaborated) = elaborated else { return Err(super::Reported) };
				let graph = Rc::new(elaborated);
				self.decomposition_graphs.insert(key, graph.clone());
				graph
			}
		};
		// problems inside the decomposition are reported at the call
		let mut located = (*graph).clone();
		for inner in &mut located.nodes {
			inner.span = node.span;
		}
		let graph = Rc::new(located);
		let base = cx.id(&node.id);
		let mut child = GraphCx::new(unit, graph.clone(), Some((graph.name.clone(), base)), true);
		child.groups = cx.groups.clone();
		child.inherited = Some(self.meta.clone());
		child.depth = cx.depth + 1;
		child.given = cx.given.clone();
		// the inputs: the k-th tensor of an input name is the k-th one of the call
		let mut seen: BTreeMap<&str, usize> = BTreeMap::new();
		for (input, value) in &graph.inputs {
			let Some(value) = value else { continue };
			let occurrence = seen.entry(input.as_str()).or_insert(0);
			let given = node.inputs.iter().filter(|given| given.name == *input).nth(*occurrence);
			*occurrence += 1;
			if let Some(slot) = self.slot(cx, given.and_then(|given| given.value), node.span)? {
				child.given.extend(Self::slot_name(&slot));
				child.slots.insert(*value, slot);
			}
		}
		// interop §4.4: the decomposition has the params of the op, so member paths stay
		for inner in &graph.nodes {
			let NodeKind::Param { name: param, .. } = &inner.kind else { continue };
			let outer = params.iter().find(|(name, _)| name == param).map(|(_, value)| *value);
			if let (Some(slot), Some(&value)) =
				(self.slot(cx, outer, node.span)?, inner.outputs.first())
			{
				child.given.extend(Self::slot_name(&slot));
				child.slots.insert(value, slot);
			}
		}
		for ((_, inner), outer) in graph.outputs.iter().zip(&node.outputs) {
			if let Some(name) = cx.names.get(outer) {
				child.names.insert(*inner, name.clone());
			}
		}
		let roots = graph.roots.clone();
		self.lower_nodes(&mut child, &roots)?;
		for ((_, inner), outer) in graph.outputs.iter().zip(&node.outputs) {
			if let Some(slot) = child.slots.get(inner) {
				cx.slots.insert(*outer, slot.clone());
			}
		}
		Ok(())
	}

	// --- indexing (interop §4.1) ---

	fn lower_index(&mut self, cx: &mut GraphCx, node: &Node, indices: &[TensorIndex]) -> Lower<()> {
		let input = node.inputs.first().and_then(|input| input.value);
		let Some(Slot::Value(data)) = self.slot(cx, input, node.span)? else {
			return Err(self.error(
				Code::ExportUnsupported,
				node.span,
				"only tensors can be indexed",
			));
		};
		let rest = indices.iter().position(|index| *index == TensorIndex::Rest);
		let after_rest = rest.map_or(0, |position| indices.len() - position - 1);
		let (mut starts, mut ends, mut axes, mut steps, mut squeezed) =
			(Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
		let mut position = 0i64;
		for (index, item) in indices.iter().enumerate() {
			let axis = match rest {
				Some(rest) if index > rest => index as i64 - rest as i64 - 1 - after_rest as i64,
				_ => position,
			};
			match item {
				TensorIndex::Rest => continue,
				TensorIndex::Full => {}
				TensorIndex::Single(Value::Int(at)) => {
					let end = match at {
						Int::Concrete(-1) => Int::Concrete(super::dims::TO_END),
						_ => at.add(&Int::Concrete(1)).unwrap_or(Int::Unknown),
					};
					starts.push(at.clone());
					ends.push(end);
					axes.push(axis);
					steps.push(Int::Concrete(1));
					squeezed.push(axis);
				}
				TensorIndex::Single(other) => {
					return Err(self.error(
						Code::ExportUnsupported,
						node.span,
						format!("the index `{other}` must be a static int"),
					));
				}
				TensorIndex::Slice { range, to_end } => {
					starts.push(range.start.clone());
					ends.push(if *to_end {
						Int::Concrete(super::dims::TO_END)
					} else {
						range.stop.clone()
					});
					axes.push(axis);
					steps.push(range.step.clone());
				}
			}
			position += 1;
		}
		let outputs = self.outputs_of(cx, node);
		let Some((output, shape)) = outputs.into_iter().next() else { return Ok(()) };
		let name = self.fresh_node(&cx.id(&node.id));
		if axes.is_empty() {
			self.push_node(
				"Identity",
				"",
				name,
				vec![data.name.clone()],
				vec![output.clone()],
				Vec::new(),
			);
		} else {
			let starts = self.dims_tensor(&starts, None, node.span)?;
			let ends = self.dims_tensor(&ends, None, node.span)?;
			let axes_tensor = self.int64_vector(&axes);
			let mut inputs = vec![data.name.clone(), starts.name, ends.name, axes_tensor.name];
			if steps.iter().any(|step| *step != Int::Concrete(1)) {
				inputs.push(self.dims_tensor(&steps, None, node.span)?.name);
			}
			let sliced = match squeezed.is_empty() {
				true => output.clone(),
				false => self.fresh(&format!("{output}~slice")),
			};
			self.push_node("Slice", "", name.clone(), inputs, vec![sliced.clone()], Vec::new());
			if !squeezed.is_empty() {
				let axes = self.int64_vector(&squeezed);
				let squeeze = self.fresh_node(&format!("{name}~squeeze"));
				self.push_node(
					"Squeeze",
					"",
					squeeze,
					vec![sliced, axes.name],
					vec![output.clone()],
					Vec::new(),
				);
			}
		}
		if let Some(&whole) = self.whole.get(&data.name) {
			self.whole.insert(output.clone(), whole);
		}
		let emitted = Emitted { name: output, dtype: data.dtype, shape };
		self.assign(cx, &node.outputs, vec![emitted]);
		Ok(())
	}

	/// `Rearrange` (interop §4.2): `Reshape` to the axes of `from`, `Transpose` to their order in
	/// `to` and `Reshape` to the dims of `to`, leaving out the steps that change nothing.
	fn lower_rearrange(
		&mut self,
		cx: &mut GraphCx,
		node: &Node,
		from: &[SizedDim],
		to: &[SizedDim],
	) -> Lower<()> {
		let input = node.inputs.first().and_then(|input| input.value);
		let Some(Slot::Value(data)) = self.slot(cx, input, node.span)? else {
			return Err(self.error(
				Code::ExportUnsupported,
				node.span,
				"only tensors can be rearranged",
			));
		};
		let Some(plan) = sinnd::rearrange::plan(from, to) else {
			return Err(self.error(
				Code::ExportNeedsRank,
				node.span,
				"the rank of the splat of `Rearrange` must be known",
			));
		};
		let outputs = self.outputs_of(cx, node);
		let Some((output, shape)) = outputs.into_iter().next() else { return Ok(()) };
		let name = self.fresh_node(&cx.id(&node.id));
		let steps = usize::from(plan.split.is_some())
			+ usize::from(plan.perm.is_some())
			+ usize::from(plan.merge.is_some());
		if steps == 0 {
			let inputs = vec![data.name.clone()];
			self.push_node("Identity", "", name.clone(), inputs, vec![output.clone()], Vec::new());
		}
		let mut current = data.name.clone();
		let mut current_shape = data.shape.clone();
		let mut done = 0;
		let mut target = |exporter: &mut Self, suffix: &str| {
			done += 1;
			match done == steps {
				true => output.clone(),
				false => exporter.fresh(&format!("{output}~{suffix}")),
			}
		};
		// a reshape takes at most one dim of unknown size, as `-1`
		let unknown =
			|dims: &[Int]| (dims.iter().filter(|dim| dim.is_unknown()).count() == 1).then_some(-1);
		let mut node_name = Some(name.clone());
		if let Some(split) = &plan.split {
			let dims = self.reshape_dims(&current_shape, split, unknown(split), node.span)?;
			current_shape = ShapeValue::Ranked(split.clone());
			let result = target(self, "split");
			let step =
				node_name.take().unwrap_or_else(|| self.fresh_node(&format!("{name}~split")));
			self.push_node(
				"Reshape",
				"",
				step,
				vec![current, dims.name],
				vec![result.clone()],
				Vec::new(),
			);
			current = result;
		}
		if let Some(perm) = &plan.perm {
			if let Some(dims) = current_shape.dims() {
				let moved =
					perm.iter().map(|&axis| dims.get(axis).cloned().unwrap_or(Int::Unknown));
				current_shape = ShapeValue::Ranked(moved.collect());
			}
			let perm = perm.iter().map(|&axis| i64::try_from(axis).unwrap_or(i64::MAX)).collect();
			let attrs = vec![AttributeProto::ints("perm", perm)];
			let result = target(self, "transpose");
			let step =
				node_name.take().unwrap_or_else(|| self.fresh_node(&format!("{name}~transpose")));
			self.push_node("Transpose", "", step, vec![current], vec![result.clone()], attrs);
			current = result;
		}
		if let Some(merge) = &plan.merge {
			let dims = self.reshape_dims(&current_shape, merge, unknown(merge), node.span)?;
			let result = target(self, "merge");
			let step =
				node_name.take().unwrap_or_else(|| self.fresh_node(&format!("{name}~merge")));
			self.push_node("Reshape", "", step, vec![current, dims.name], vec![result], Vec::new());
		}
		if let Some(&whole) = self.whole.get(&data.name) {
			self.whole.insert(output.clone(), whole);
		}
		let emitted = Emitted { name: output, dtype: data.dtype, shape };
		self.assign(cx, &node.outputs, vec![emitted]);
		Ok(())
	}

	// --- control flow (interop §3.2) ---

	/// A condition of `If` or `Loop`: a `bool` scalar.
	fn condition(
		&mut self,
		cx: &mut GraphCx,
		value: ValueId,
		op_type: &str,
		span: Span,
	) -> Lower<Emitted> {
		let emitted = self.materialize(cx, value, Some(DataType::BOOL), span)?;
		let quiet = cx.quiet(&emitted);
		Ok(self.cast(&emitted, DataType::BOOL, op_type, quiet, span))
	}

	fn lower_cond(&mut self, cx: &mut GraphCx, node: &Node) -> Lower<()> {
		let NodeKind::Cond { merged } = &node.kind else { return Ok(()) };
		let mut conditions = Vec::with_capacity(node.inputs.len());
		for input in &node.inputs {
			let Some(value) = input.value else { continue };
			conditions.push(self.condition(cx, value, "If", node.span)?);
		}
		let outputs = self.outputs_of(cx, node);
		let emitted = self.if_chain(cx, node, &conditions, merged, outputs, 0)?;
		self.assign(cx, &node.outputs, emitted);
		Ok(())
	}

	/// The lanes `level..` of a `cond` as nested `If`s: the last condition's `else` is the last
	/// lane.
	fn if_chain(
		&mut self,
		cx: &mut GraphCx,
		node: &Node,
		conditions: &[Emitted],
		merged: &[sinnd::graph::Merged],
		outputs: Vec<(String, ShapeValue)>,
		level: usize,
	) -> Lower<Vec<Emitted>> {
		let Some(condition) = conditions.get(level) else { return Ok(Vec::new()) };
		let then_branch = self.lane(cx, node, merged, level)?;
		let else_branch = if level + 1 < conditions.len() {
			self.push_body(Body::default());
			let inner: Vec<(String, ShapeValue)> = outputs
				.iter()
				.map(|(name, shape)| (self.fresh(&format!("{name}~else")), shape.clone()))
				.collect();
			let values = self.if_chain(cx, node, conditions, merged, inner, level + 1)?;
			(self.pop_body(), values)
		} else {
			self.lane(cx, node, merged, level + 1)?
		};
		// both branches give the same types (interop §2.3)
		let real = self.options.real_type;
		let dtypes: Vec<DataType> = then_branch
			.1
			.iter()
			.zip(&else_branch.1)
			.map(|(a, b)| types::join(Rule::AllData, &[a.dtype, b.dtype], real))
			.collect();
		let lane_name = |index: usize| {
			let lane = node.children.get(index).and_then(|&id| cx.graph.node(id));
			lane.map_or_else(|| format!("{}[{index}]", cx.id(&node.id)), |lane| cx.id(&lane.id))
		};
		let then_name = lane_name(level);
		let else_name = match level + 1 < conditions.len() {
			true => format!("{}~else{}", cx.id(&node.id), level + 1),
			false => lane_name(level + 1),
		};
		let mut graphs = Vec::with_capacity(2);
		for ((body, values), name) in
			[then_branch, else_branch].into_iter().zip([then_name, else_name])
		{
			self.push_body(body);
			let mut cast = Vec::with_capacity(values.len());
			for (value, &dtype) in values.iter().zip(&dtypes) {
				cast.push(self.cast(value, dtype, "If", cx.quiet(value), node.span));
			}
			let name = self.fresh(&name);
			graphs.push(self.finish_body(name, Vec::new(), cast));
		}
		let mut graphs = graphs.into_iter();
		let attributes = vec![
			AttributeProto::graph("then_branch", graphs.next().unwrap_or_default()),
			AttributeProto::graph("else_branch", graphs.next().unwrap_or_default()),
		];
		let name = match level {
			0 => self.fresh_node(&cx.id(&node.id)),
			_ => self.fresh_node(&format!("{}~if{level}", cx.id(&node.id))),
		};
		let names: Vec<String> = outputs.iter().map(|(name, _)| name.clone()).collect();
		self.push_node("If", "", name, vec![condition.name.clone()], names, attributes);
		Ok(outputs
			.into_iter()
			.zip(dtypes)
			.map(|((name, shape), dtype)| Emitted { name, dtype, shape })
			.collect())
	}

	/// Lowers one lane of a `cond` into a new body; returns it and the values of the merged names.
	fn lane(
		&mut self,
		cx: &mut GraphCx,
		node: &Node,
		merged: &[sinnd::graph::Merged],
		index: usize,
	) -> Lower<(Body, Vec<Emitted>)> {
		self.push_body(Body::default());
		if let Some(&lane) = node.children.get(index) {
			self.lower_node(cx, lane)?;
		}
		let mut values = Vec::with_capacity(merged.len());
		for name in merged {
			let Some(&value) = name.lanes.get(index) else { continue };
			values.push(self.materialize(cx, value, None, node.span)?);
		}
		Ok((self.pop_body(), values))
	}

	/// The carried values of a loop body as body inputs, typed like their initial values.
	fn carried_inputs(
		&mut self,
		cx: &mut GraphCx,
		body: &sinnd::graph::LoopBody,
		initial: &[Emitted],
	) -> Vec<Emitted> {
		let mut inputs = Vec::with_capacity(body.carried.len());
		for (carried, initial) in body.carried.iter().zip(initial) {
			let name = self.fresh(&cx.value_name(carried.inner));
			let emitted = Emitted { name, dtype: initial.dtype, shape: cx.shape(carried.inner) };
			self.body_input(&emitted.name);
			cx.slots.insert(carried.inner, Slot::Value(emitted.clone()));
			inputs.push(emitted);
		}
		inputs
	}

	/// The values at the end of a loop iteration: carried values (cast to their input types,
	/// interop §2.3), then the yields.
	fn iteration_outputs(
		&mut self,
		cx: &mut GraphCx,
		node: &Node,
		body: &sinnd::graph::LoopBody,
		inputs: &[Emitted],
		op_type: &str,
	) -> Lower<Vec<Emitted>> {
		let mut outputs = Vec::with_capacity(body.carried.len() + body.yields.len());
		for (carried, input) in body.carried.iter().zip(inputs) {
			let last = self.materialize(cx, carried.last, Some(input.dtype), node.span)?;
			let quiet = cx.quiet(&last);
			outputs.push(self.cast(&last, input.dtype, op_type, quiet, node.span));
		}
		for &value in &body.yields {
			outputs.push(self.materialize(cx, value, None, node.span)?);
		}
		Ok(outputs)
	}

	fn concrete_int(&mut self, value: &Value, what: &str, span: Span) -> Lower<i64> {
		value.concrete_int().ok_or_else(|| {
			self.error(
				Code::ExportNeedsConcrete,
				span,
				format!("the {what} needs a concrete value, found `{value}`"),
			)
		})
	}

	fn lower_scan(&mut self, cx: &mut GraphCx, node: &Node) -> Lower<()> {
		let NodeKind::Scan { axis, reverse, body } = &node.kind else { return Ok(()) };
		let axis = self.concrete_int(axis, "`axis` of `scan`", node.span)?;
		let reverse = matches!(reverse, Value::Bool(Some(true)));
		let count = body.elements.len();
		let mut sequences = Vec::with_capacity(count);
		let mut initial = Vec::with_capacity(body.carried.len());
		for (index, input) in node.inputs.iter().enumerate() {
			let Some(value) = input.value else { continue };
			let emitted = self.materialize(cx, value, None, node.span)?;
			if index < count { sequences.push(emitted) } else { initial.push(emitted) }
		}
		self.push_body(Body::default());
		let mut inputs = self.carried_inputs(cx, body, &initial);
		for (&element, sequence) in body.elements.iter().zip(&sequences) {
			let name = self.fresh(&cx.value_name(element));
			let emitted = Emitted { name, dtype: sequence.dtype, shape: cx.shape(element) };
			self.body_input(&emitted.name);
			cx.slots.insert(element, Slot::Value(emitted.clone()));
			inputs.push(emitted);
		}
		self.lower_nodes(cx, &node.children)?;
		let carried_inputs = inputs.get(..body.carried.len()).unwrap_or_default().to_vec();
		let values = self.iteration_outputs(cx, node, body, &carried_inputs, "Scan")?;
		let body_name = self.fresh(&format!("{}~body", cx.id(&node.id)));
		let yield_types: Vec<DataType> =
			values.iter().skip(body.carried.len()).map(|v| v.dtype).collect();
		let graph = self.finish_body(body_name, inputs, values);
		let mut attributes = vec![
			AttributeProto::graph("body", graph),
			AttributeProto::int("num_scan_inputs", count as i64),
			AttributeProto::ints("scan_input_axes", vec![axis; count]),
			AttributeProto::ints("scan_output_axes", vec![axis; body.yields.len()]),
		];
		if reverse {
			// interop §3.2: outputs stay at the positions of their inputs
			attributes.push(AttributeProto::ints("scan_input_directions", vec![1; count]));
			attributes
				.push(AttributeProto::ints("scan_output_directions", vec![1; body.yields.len()]));
		}
		let mut node_inputs: Vec<String> = initial.iter().map(|v| v.name.clone()).collect();
		node_inputs.extend(sequences.iter().map(|v| v.name.clone()));
		let outputs = self.outputs_of(cx, node);
		let dtypes: Vec<DataType> =
			carried_inputs.iter().map(|v| v.dtype).chain(yield_types).collect();
		let name = self.fresh_node(&cx.id(&node.id));
		let names = outputs.iter().map(|(name, _)| name.clone()).collect();
		self.push_node("Scan", "", name, node_inputs, names, attributes);
		let emitted = outputs
			.into_iter()
			.zip(dtypes)
			.map(|((name, shape), dtype)| Emitted { name, dtype, shape })
			.collect();
		self.assign(cx, &node.outputs, emitted);
		Ok(())
	}

	/// The nodes inside `frame` that compute `value`, outermost containers only, in graph order.
	fn cone(graph: &Graph, frame: NodeId, value: ValueId) -> Vec<NodeId> {
		let inside = |mut id: NodeId| loop {
			match graph.node(id).and_then(|node| node.parent) {
				Some(parent) if parent == frame => return true,
				Some(parent) => id = parent,
				None => return false,
			}
		};
		let mut found = BTreeSet::new();
		let mut stack = vec![value];
		while let Some(value) = stack.pop() {
			let Some(Producer::Node { node, .. }) = graph.value(value).map(|info| info.producer)
			else {
				continue;
			};
			if !inside(node) || !found.insert(node) {
				continue;
			}
			let mut pending = vec![node];
			while let Some(id) = pending.pop() {
				let Some(current) = graph.node(id) else { continue };
				stack.extend(current.inputs.iter().filter_map(|input| input.value));
				if let NodeKind::Op { params, .. } = &current.kind {
					stack.extend(params.iter().map(|(_, value)| *value));
				}
				pending.extend(current.children.iter().copied());
			}
		}
		// a container in the set lowers its children itself
		let nested = |id: &NodeId| {
			let mut current = graph.node(*id).and_then(|node| node.parent);
			while let Some(parent) = current {
				if parent == frame {
					return false;
				}
				if found.contains(&parent) {
					return true;
				}
				current = graph.node(parent).and_then(|node| node.parent);
			}
			false
		};
		found.iter().copied().filter(|id| !nested(id)).collect()
	}

	fn lower_while(&mut self, cx: &mut GraphCx, node: &Node) -> Lower<()> {
		let NodeKind::While { max, axis, condition, body } = &node.kind else { return Ok(()) };
		let graph = cx.graph.clone();
		let node_id = graph.find(&node.id).unwrap_or(NodeId(0));
		let mut initial = Vec::with_capacity(node.inputs.len());
		for input in &node.inputs {
			let Some(value) = input.value else { continue };
			initial.push(self.materialize(cx, value, None, node.span)?);
		}
		let cone = condition.map(|value| (value, Self::cone(&graph, node_id, value)));
		// interop §3.2: the condition before the first iteration, from the initial values
		let mut first = None;
		if let Some((value, nodes)) = &cone {
			for (carried, start) in body.carried.iter().zip(&initial) {
				cx.slots.insert(carried.inner, Slot::Value(start.clone()));
			}
			self.lower_nodes(cx, nodes)?;
			first = Some(self.condition(cx, *value, "Loop", node.span)?);
		}
		let trip_count = match max {
			Some(Value::Int(max)) => Some(self.dim_scalar(max, node.span)?),
			_ => None,
		};
		self.push_body(Body::default());
		let id = cx.id(&node.id);
		let iteration = Emitted::scalar(self.fresh(&format!("{id}~iteration")), DataType::INT64);
		let condition_in = Emitted::scalar(self.fresh(&format!("{id}~condition")), DataType::BOOL);
		self.body_input(&iteration.name);
		self.body_input(&condition_in.name);
		let carried = self.carried_inputs(cx, body, &initial);
		self.lower_nodes(cx, &node.children)?;
		let values = self.iteration_outputs(cx, node, body, &carried, "Loop")?;
		// and at the end of every iteration, from the carried values of the next one
		let condition_out = match &cone {
			Some((value, nodes)) => {
				for (carried, next) in body.carried.iter().zip(&values) {
					cx.slots.insert(carried.inner, Slot::Value(next.clone()));
				}
				self.lower_nodes(cx, nodes)?;
				self.condition(cx, *value, "Loop", node.span)?
			}
			None => condition_in.clone(),
		};
		let yield_types: Vec<DataType> =
			values.iter().skip(body.carried.len()).map(|v| v.dtype).collect();
		let mut outputs = vec![condition_out];
		outputs.extend(values);
		let mut inputs = vec![iteration, condition_in];
		inputs.extend(carried.iter().cloned());
		let body_name = self.fresh(&format!("{id}~body"));
		let body_graph = self.finish_body(body_name, inputs, outputs);
		let axis = self.concrete_int(axis, "`axis` of `while`", node.span)?;
		let outputs = self.outputs_of(cx, node);
		let carried_count = body.carried.len();
		// ONNX stacks the scan outputs along a new leading axis; other axes need a `Transpose`
		let mut stacked = Vec::with_capacity(outputs.len());
		for (index, (name, _)) in outputs.iter().enumerate() {
			stacked.push(match index >= carried_count && axis != 0 {
				true => self.fresh(&format!("{name}~stacked")),
				false => name.clone(),
			});
		}
		let mut node_inputs = vec![
			trip_count.map(|count| count.name).unwrap_or_default(),
			first.map(|first| first.name).unwrap_or_default(),
		];
		node_inputs.extend(initial.iter().map(|value| value.name.clone()));
		let name = self.fresh_node(&id);
		let attributes = vec![AttributeProto::graph("body", body_graph)];
		self.push_node("Loop", "", name, node_inputs, stacked.clone(), attributes);
		let dtypes: Vec<DataType> = carried.iter().map(|v| v.dtype).chain(yield_types).collect();
		let mut emitted = Vec::with_capacity(outputs.len());
		for (index, ((name, shape), dtype)) in outputs.into_iter().zip(dtypes).enumerate() {
			if index >= carried_count && axis != 0 {
				let Some(rank) = shape.dims().map(<[Int]>::len) else {
					return Err(self.error(
						Code::ExportNeedsRank,
						node.span,
						"the rank of the values `while` yields must be known for `axis` other than 0",
					));
				};
				let rank = rank as i64;
				let axis = if axis < 0 { axis + rank } else { axis };
				let perm: Vec<i64> = (0..rank)
					.map(|i| match i.cmp(&axis) {
						std::cmp::Ordering::Less => i + 1,
						std::cmp::Ordering::Equal => 0,
						std::cmp::Ordering::Greater => i,
					})
					.collect();
				let source = stacked.get(index).cloned().unwrap_or_default();
				let transpose = self.fresh_node(&format!("{name}~transpose"));
				let attrs = vec![AttributeProto::ints("perm", perm)];
				self.push_node("Transpose", "", transpose, vec![source], vec![name.clone()], attrs);
			}
			emitted.push(Emitted { name, dtype, shape });
		}
		self.assign(cx, &node.outputs, emitted);
		Ok(())
	}
}
