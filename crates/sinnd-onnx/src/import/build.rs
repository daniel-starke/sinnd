//! Building the import IR of one ONNX graph body (interop §5.1): values with the shapes of
//! their `TensorShapeProto`s or of the SiNND ops that compute them, folded static values, and
//! every node mapped to a std op call ([`super::catalog`]), an index, a constant, a call of a
//! generated op, a layer or a control-flow construct. Initializers and graph inputs that only feed
//! `param`/`state` slots of one op call become that call's parameters; the others become `param`s,
//! `state`s or tensor inputs of the body (interop §5.1).

use super::attrs::Attr;
use super::catalog::{InputFact, Mapped, Use};
use super::fold::{FoldInputs, Folded, Item, fold, normalize_axis};
use super::ir::{Body, Generated, GeneratedAttr, Kind, Node, Origin, ValueData, ValueIx, Weight};
use super::names::{base_name, sanitize};
use super::tensor::read;
use super::{Importer, Lower};
use crate::onnx::{
	AttributeProto, AttributeType, DataType, GraphProto, NodeProto, TypeProto, TypeValue,
};
use sinnd::ast::ParamKind;
use sinnd::diag::Code;
use sinnd::elaborate::LayerInput;
use sinnd::modules::StdModule;
use sinnd::statics::{Int, RangeValue, ShapeValue, TensorIndex, Value};
use std::collections::BTreeMap;

/// Most rounds of re-mapping after weights turned out to be shared.
const MAX_WEIGHT_ROUNDS: usize = 8;

/// Ends at or beyond this count as "to the end" (`INT64_MAX`, interop §4.1).
const TO_END: i64 = i64::MAX / 2;

/// The graph being built and the bodies around it.
pub(crate) struct Scope<'a> {
	pub outer: Vec<&'a Body>,
}

impl Scope<'_> {
	fn lookup(&self, name: &str) -> Option<&ValueData> {
		self.outer.iter().rev().find_map(|body| body.find(name).and_then(|i| body.value(i)))
	}
}

/// Returns `true` for the normalizations, whose first output has the shape of the first input. They
/// import as generated ops where their weights are tensors, as in functions (interop §5.4).
fn keeps_shape(node: &NodeProto) -> bool {
	(node.domain.is_empty() || node.domain == "ai.onnx")
		&& matches!(
			node.op_type.as_str(),
			"BatchNormalization"
				| "GroupNormalization"
				| "InstanceNormalization"
				| "LayerNormalization"
				| "RMSNormalization"
		)
}

/// Returns `true` for a dim with a run-time part, which a shape annotation cannot name.
fn is_opaque(dim: &Int) -> bool {
	matches!(dim, Int::Symbolic(poly) if poly.has_opaque())
}

impl Importer<'_> {
	/// The shape and element type of a `TypeProto`; non-tensor types are errors.
	pub fn type_of(&mut self, ty: Option<&TypeProto>, what: &str) -> Lower<(ShapeValue, DataType)> {
		let Some(ty) = ty else { return Ok((ShapeValue::unknown(), DataType::UNDEFINED)) };
		match &ty.value {
			Some(TypeValue::Tensor(tensor)) => {
				let shape = match &tensor.shape {
					None => ShapeValue::unknown(),
					Some(shape) => {
						ShapeValue::Ranked(shape.dim.iter().map(|dim| self.dim_of(dim)).collect())
					}
				};
				Ok((shape, tensor.elem_type))
			}
			None => Ok((ShapeValue::unknown(), DataType::UNDEFINED)),
			Some(_) => Err(self.error(
				Code::ImportUnsupported,
				format!(
					"{what} is no tensor; sequences, maps and optional values have no SiNND form"
				),
			)),
		}
	}

	fn dim_of(&mut self, dim: &crate::onnx::Dimension) -> Int {
		match &dim.value {
			Some(crate::onnx::DimensionValue::Value(value)) if *value >= 0 => Int::Concrete(*value),
			Some(crate::onnx::DimensionValue::Param(name)) if !name.is_empty() => {
				Int::symbol(&self.symbol(name))
			}
			_ => Int::Unknown,
		}
	}

	/// The identifier of a `dim_param` (interop §5.1).
	pub fn symbol(&mut self, name: &str) -> String {
		if let Some(known) = self.symbols.get(name) {
			return known.clone();
		}
		let identifier = self.namespace.claim(&sanitize(name, "D"));
		self.symbols.insert(name.to_owned(), identifier.clone());
		identifier
	}

	/// Builds the body of `graph`. `inputs` overrides the graph inputs (function and loop bodies
	/// give their own), `weights_allowed` says whether initializers and inputs may become params.
	pub fn build_graph(
		&mut self,
		graph: &GraphProto,
		scope: &Scope<'_>,
		weights_allowed: bool,
		input_shapes: &[ShapeValue],
	) -> Lower<Body> {
		self.build_graph_inner(graph, scope, weights_allowed, input_shapes)
	}

	fn build_graph_inner(
		&mut self,
		graph: &GraphProto,
		scope: &Scope<'_>,
		weights_allowed: bool,
		input_shapes: &[ShapeValue],
	) -> Lower<Body> {
		let mut body = Body::default();
		let initializers: BTreeMap<&str, usize> =
			graph.initializer.iter().enumerate().map(|(i, t)| (t.name.as_str(), i)).collect();
		for input in &graph.input {
			if initializers.contains_key(input.name.as_str()) {
				continue;
			}
			let what = format!("the graph input `{}`", input.name);
			let (shape, dtype) = self.type_of(input.r#type.as_ref(), &what)?;
			// the shapes the caller knows (loop bodies) carry the symbols of the enclosing body
			let shape = match input_shapes.get(body.inputs.len()) {
				Some(known) if known.dims().is_some() || shape.dims().is_none() => known.clone(),
				_ => shape,
			};
			let value = self.add_value(&mut body, &input.name, shape, dtype, Origin::Input)?;
			if let Some(data) = body.values.get_mut(value) {
				data.doc = input.doc_string.clone();
				// the inputs of functions and loop bodies are no weights
				data.free = weights_allowed;
			}
			body.inputs.push(value);
		}
		for tensor in &graph.initializer {
			let shape = ShapeValue::Ranked(tensor.dims.iter().map(|&d| Int::Concrete(d)).collect());
			let value = self.add_value(
				&mut body,
				&tensor.name,
				shape,
				tensor.data_type,
				Origin::Initializer,
			)?;
			if let Some(data) = body.values.get_mut(value) {
				data.folded = read(tensor).and_then(|data| Folded::from_data(&data));
				data.doc = tensor.doc_string.clone();
				data.free = true;
			}
		}
		for info in &graph.value_info {
			let what = format!("the value `{}`", info.name);
			if let Ok((shape, _)) = self.type_of(info.r#type.as_ref(), &what) {
				self.declared_shapes.insert(info.name.clone(), shape);
			}
		}
		for (index, node) in graph.node.iter().enumerate() {
			self.add_node(&mut body, node, index, scope)?;
		}
		for output in &graph.output {
			let Some(value) =
				body.find(&output.name).or_else(|| scope.lookup(&output.name).map(|_| usize::MAX))
			else {
				return Err(self.error(
					Code::InvalidOnnx,
					format!("the graph output `{}` is computed by no node", output.name),
				));
			};
			let value = match value {
				usize::MAX => self.outer_value(&mut body, &output.name, scope)?,
				value => value,
			};
			let what = format!("the graph output `{}`", output.name);
			let (shape, _) = self.type_of(output.r#type.as_ref(), &what)?;
			if let Some(data) = body.values.get_mut(value)
				&& data.shape.dims().is_none()
				&& shape.dims().is_some()
			{
				data.shape = shape;
				data.annotate = matches!(data.origin, Origin::Node { .. });
			}
			body.outputs.push(value);
		}
		if !scope.outer.is_empty() {
			alias_output_identities(&mut body);
		}
		self.raise_recurrent(&mut body);
		if self.options.raise {
			self.raise(&mut body);
		}
		self.unmap_extra_outputs(&mut body);
		self.classify_weights(&mut body, scope);
		self.merge_squeezes(&mut body);
		fold_while_transposes(&mut body);
		Ok(body)
	}

	fn add_value(
		&mut self,
		body: &mut Body,
		name: &str,
		shape: ShapeValue,
		dtype: DataType,
		origin: Origin,
	) -> Lower<ValueIx> {
		if body.find(name).is_some() {
			return Err(self.error(
				Code::InvalidOnnx,
				format!("the value `{name}` is defined more than once"),
			));
		}
		body.values.push(ValueData {
			onnx: name.to_owned(),
			shape,
			dtype,
			origin,
			folded: None,
			free: false,
			annotate: false,
			doc: String::new(),
		});
		Ok(body.values.len() - 1)
	}

	/// A value of an enclosing body, seen from this one.
	fn outer_value(&mut self, body: &mut Body, name: &str, scope: &Scope<'_>) -> Lower<ValueIx> {
		let Some(outer) = scope.lookup(name) else {
			return Err(self.error(Code::InvalidOnnx, format!("the value `{name}` is not defined")));
		};
		let (shape, dtype, folded, free) =
			(outer.shape.clone(), outer.dtype, outer.folded.clone(), outer.free);
		let value = self.add_value(body, name, shape, dtype, Origin::Outer)?;
		if let Some(data) = body.values.get_mut(value) {
			data.folded = folded;
			data.free = free;
		}
		Ok(value)
	}

	fn add_node(
		&mut self,
		body: &mut Body,
		proto: &NodeProto,
		index: usize,
		scope: &Scope<'_>,
	) -> Lower<()> {
		let mut inputs = Vec::with_capacity(proto.input.len());
		for name in &proto.input {
			if name.is_empty() {
				inputs.push(None);
				continue;
			}
			let value = match body.find(name) {
				Some(value) => value,
				None => self.outer_value(body, name, scope)?,
			};
			inputs.push(Some(value));
		}
		let node_index = body.nodes.len();
		let mut outputs = Vec::with_capacity(proto.output.len());
		for (position, name) in proto.output.iter().enumerate() {
			if name.is_empty() {
				outputs.push(None);
				continue;
			}
			let origin = Origin::Node { node: node_index, output: position };
			let shape = ShapeValue::unknown();
			outputs.push(Some(self.add_value(body, name, shape, DataType::UNDEFINED, origin)?));
		}
		let (annotations, group) = self.proto_annotations(proto);
		body.nodes.push(Node {
			name: if proto.name.is_empty() { format!("node {index}") } else { proto.name.clone() },
			op_type: proto.op_type.clone(),
			domain: proto.domain.clone(),
			doc: proto.doc_string.clone(),
			annotations,
			group,
			inputs,
			outputs,
			attributes: proto.attribute.clone(),
			onnx_inputs: proto.input.len(),
			param_inputs: Vec::new(),
			kind: Kind::Alias,
			raised: false,
		});
		let kind = match self.runtime_size(body, node_index, proto) {
			Some(kind) => kind,
			None => {
				self.fold_node(body, node_index, proto);
				self.node_kind(body, node_index, proto, scope)?
			}
		};
		if let Some(node) = body.nodes.get_mut(node_index) {
			node.kind = kind;
		}
		Ok(())
	}

	/// `sinnd.*` metadata (interop §3.5): annotations, and the group path of `sinnd.group`.
	fn proto_annotations(&mut self, proto: &NodeProto) -> (Vec<(String, String)>, Vec<String>) {
		let mut annotations = Vec::new();
		let mut group = Vec::new();
		let mut entries: Vec<(String, String)> =
			proto.metadata_props.iter().map(|e| (e.key.clone(), e.value.clone())).collect();
		// IR versions below 10 carry them in the doc string
		for line in proto.doc_string.lines() {
			if let Some((key, value)) = line.split_once(": ")
				&& key.starts_with("sinnd.")
			{
				entries.push((key.to_owned(), value.to_owned()));
			}
		}
		for (key, value) in entries {
			let Some(name) = key.strip_prefix("sinnd.") else { continue };
			if name == "group" {
				group = value.split('/').map(str::to_owned).collect();
			} else if !name.contains(':') && !name.is_empty() {
				annotations.push((name.to_owned(), value));
			}
		}
		(annotations, group)
	}

	fn facts(&self, body: &Body, node: &Node, weights: &[bool]) -> Vec<InputFact> {
		node.inputs
			.iter()
			.map(|input| {
				match input.and_then(|value| body.value(value).map(|data| (value, data))) {
					Some((value, data)) => InputFact {
						present: true,
						shape: data.shape.clone(),
						folded: data.folded.clone(),
						weight: weights.get(value).copied().unwrap_or(false),
					},
					None => InputFact {
						present: false,
						shape: ShapeValue::unknown(),
						folded: None,
						weight: false,
					},
				}
			})
			.collect()
	}

	/// `Gather(Shape(tensor), [axis])` that the export writes for a dim `_` computed at run time
	/// (spec §7.4, interop §3.3), where the dim is not known here: the dim becomes a static name,
	/// bound by `let name = size(tensor, axis)` where the node is, and the value folds to it.
	fn runtime_size(
		&mut self,
		body: &mut Body,
		node_index: usize,
		proto: &NodeProto,
	) -> Option<Kind> {
		if proto.op_type != "Gather" || !(proto.domain.is_empty() || proto.domain == "ai.onnx") {
			return None;
		}
		let axis_attr = proto.attribute.iter().find(|a| a.name == "axis").map(Attr::of);
		if !matches!(axis_attr, None | Some(Attr::Int(0))) {
			return None;
		}
		let node = body.nodes.get(node_index)?;
		let (data, indices) =
			(node.inputs.first().copied().flatten()?, node.inputs.get(1).copied().flatten()?);
		let output = node.outputs.first().copied().flatten()?;
		if body.value(data)?.folded.is_some() {
			return None;
		}
		let Origin::Node { node: shape_node, .. } = body.value(data)?.origin else { return None };
		let shape_node = body.nodes.get(shape_node)?;
		if shape_node.op_type != "Shape"
			|| !(shape_node.domain.is_empty() || shape_node.domain == "ai.onnx")
			|| !shape_node.attributes.is_empty()
		{
			return None;
		}
		let tensor = shape_node.inputs.first().copied().flatten()?;
		let index = body.value(indices)?.folded.as_ref()?;
		if index.dims != [1] {
			return None;
		}
		let axis = index.ints()?.first()?.concrete()?;
		let data = body.value(tensor)?;
		let dim = match &data.shape {
			ShapeValue::Ranked(dims) => {
				let at = normalize_axis(axis, dims.len())?;
				if dims.get(at) != Some(&Int::Unknown) {
					return None;
				}
				Some(at)
			}
			ShapeValue::Unranked { .. } if axis >= 0 => None,
			ShapeValue::Unranked { .. } => return None,
		};
		let name = self.namespace.claim(&format!("{}_dim{axis}", base_name(&data.onnx, "x")));
		self.runtime_sizes = self.runtime_sizes.saturating_add(1);
		let size = Int::opaque(self.runtime_sizes, &name);
		if let (Some(at), Some(data)) = (dim, body.values.get_mut(tensor))
			&& let ShapeValue::Ranked(dims) = &mut data.shape
			&& let Some(slot) = dims.get_mut(at)
		{
			*slot = size.clone();
		}
		let data = body.values.get_mut(output)?;
		data.shape = ShapeValue::Ranked(vec![Int::Concrete(1)]);
		data.folded = Some(Folded::vector(vec![Item::Int(size)]));
		Some(Kind::Size { tensor, axis, name })
	}

	fn fold_node(&mut self, body: &mut Body, node_index: usize, proto: &NodeProto) {
		if !proto.domain.is_empty() && proto.domain != "ai.onnx" {
			return;
		}
		let Some(node) = body.nodes.get(node_index) else { return };
		let values: Vec<Option<&Folded>> = node
			.inputs
			.iter()
			.map(|input| input.and_then(|v| body.value(v)).and_then(|d| d.folded.as_ref()))
			.collect();
		let shapes: Vec<Option<&ShapeValue>> = node
			.inputs
			.iter()
			.map(|input| input.and_then(|v| body.value(v)).map(|d| &d.shape))
			.collect();
		let attribute = |name: &str| proto.attribute.iter().find(|a| a.name == name).map(Attr::of);
		let folded = fold(&proto.op_type, &FoldInputs { values, shapes }, &attribute);
		let output = node.outputs.first().copied().flatten();
		if let (Some(folded), Some(output)) = (folded, output)
			&& let Some(data) = body.values.get_mut(output)
		{
			data.shape =
				ShapeValue::Ranked(folded.dims.iter().map(|&d| Int::Concrete(d as i64)).collect());
			data.folded = Some(folded);
		}
	}

	fn set_output_shapes(&self, body: &mut Body, node_index: usize, shapes: &[ShapeValue]) {
		let Some(node) = body.nodes.get(node_index) else { return };
		let outputs = node.outputs.clone();
		for (output, shape) in outputs.into_iter().zip(shapes) {
			if let Some(data) = output.and_then(|value| body.values.get_mut(value))
				&& data.folded.is_none()
			{
				data.shape = shape.clone();
			}
		}
	}

	fn node_kind(
		&mut self,
		body: &mut Body,
		node_index: usize,
		proto: &NodeProto,
		scope: &Scope<'_>,
	) -> Lower<Kind> {
		let standard = proto.domain.is_empty() || proto.domain == "ai.onnx";
		let input_shape = |body: &Body, position: usize| {
			body.nodes
				.get(node_index)
				.and_then(|node| node.inputs.get(position).copied().flatten())
				.and_then(|value| body.value(value))
				.map_or_else(ShapeValue::unknown, |data| data.shape.clone())
		};
		if standard {
			// a float of symbolic dims (spec §7.4) is a literal where it is used, whatever op
			// computed it (`Floor` has no std op)
			let output =
				body.nodes.get(node_index).and_then(|n| n.outputs.first().copied().flatten());
			let folded = output.and_then(|v| body.value(v)).and_then(|d| d.folded.as_ref());
			if folded.is_some_and(|f| f.items.iter().any(|i| matches!(i, Item::SymbolicFloat(_)))) {
				return Ok(Kind::Constant);
			}
			match proto.op_type.as_str() {
				"Constant" => {
					let output = body
						.nodes
						.get(node_index)
						.and_then(|n| n.outputs.first().copied().flatten());
					let folded = output.and_then(|v| body.value(v)).and_then(|d| d.folded.clone());
					if folded.is_none() {
						let dims = proto
							.attribute
							.iter()
							.find(|a| a.name == "value")
							.and_then(|a| a.t.as_ref())
							.map(|t| t.dims.iter().map(|&d| Int::Concrete(d)).collect());
						let Some(dims) = dims else {
							return Err(self.error(
								Code::ImportUnsupported,
								format!("the `Constant` node `{}` has no tensor value", proto.name),
							));
						};
						self.set_output_shapes(body, node_index, &[ShapeValue::Ranked(dims)]);
					}
					return Ok(Kind::Constant);
				}
				"Cast" | "CastLike" => {
					let shape = input_shape(body, 0);
					self.set_output_shapes(body, node_index, &[shape]);
					return Ok(Kind::Alias);
				}
				"Slice" => {
					if let Some(indices) = self.slice_indices(body, node_index) {
						let shape = index_shape(&input_shape(body, 0), &indices);
						self.set_output_shapes(body, node_index, &[shape]);
						return Ok(Kind::Index(indices));
					}
				}
				"ConstantOfShape" => {
					if let Some(kind) = self.filled_like(body, node_index, proto) {
						return Ok(kind);
					}
				}
				"If" | "Scan" | "Loop" => return self.control(body, node_index, proto, scope),
				"RNN" | "GRU" | "LSTM" => {
					// the re-packing around it is known only after the body (`raise_recurrent`)
					self.quiet_generated = true;
					let kind = self.generated_call(body, node_index, proto);
					self.quiet_generated = false;
					return kind;
				}
				_ => {}
			}
			let node = body.nodes.get(node_index).cloned();
			if let Some(node) = node
				&& self.catalog.knows(&proto.op_type)
				&& self.opset >= 13
			{
				let weights = weight_candidates(body, &self.excluded);
				let facts = self.facts(body, &node, &weights);
				if let Some(mapped) = self.catalog.map(proto, &facts, self.opset) {
					self.set_output_shapes(body, node_index, &mapped.outputs);
					return Ok(Kind::Std(mapped));
				}
			}
		}
		if let Some(layer) = self.layer_of(proto) {
			return self.layer_call(body, node_index, proto, layer);
		}
		self.generated_call(body, node_index, proto)
	}

	/// `Slice` with bounds known at import time as indexing (interop §4.1).
	fn slice_indices(&self, body: &Body, node_index: usize) -> Option<Vec<TensorIndex>> {
		let node = body.nodes.get(node_index)?;
		let folded = |position: usize| {
			node.inputs
				.get(position)
				.copied()
				.flatten()
				.and_then(|v| body.value(v))
				.and_then(|d| d.folded.clone())
		};
		let data = body.value(node.inputs.first().copied().flatten()?)?;
		let dims = data.shape.dims()?.to_vec();
		let rank = dims.len();
		let starts = folded(1)?.ints()?;
		let ends = folded(2)?.ints()?;
		let axes: Vec<i64> = match node.inputs.get(3).copied().flatten() {
			Some(_) => folded(3)?.ints()?.iter().map(Int::concrete).collect::<Option<_>>()?,
			None => (0..starts.len() as i64).collect(),
		};
		let steps: Vec<Int> = match node.inputs.get(4).copied().flatten() {
			Some(_) => folded(4)?.ints()?,
			None => vec![Int::Concrete(1); starts.len()],
		};
		if starts.len() != ends.len() || starts.len() != axes.len() || steps.len() != axes.len() {
			return None;
		}
		let mut indices = vec![TensorIndex::Full; rank];
		// the exporter writes negative axes for indices after `...` (interop §4.1)
		let after_rest = !axes.is_empty() && axes.iter().all(|&axis| axis < 0);
		let mut first_axis = rank;
		for (((start, end), axis), step) in starts.into_iter().zip(ends).zip(axes).zip(steps) {
			let axis = normalize_axis(axis, rank)?;
			first_axis = first_axis.min(axis);
			if step.concrete() != Some(1) && step.concrete().is_none_or(|s| s <= 0) {
				return None;
			}
			let dim = dims.get(axis)?;
			let to_end = end.concrete().is_some_and(|e| e >= TO_END);
			let stop = if to_end { dim.clone() } else { end };
			let slot = indices.get_mut(axis)?;
			if *slot != TensorIndex::Full {
				return None;
			}
			*slot = TensorIndex::Slice { range: RangeValue { start, step, stop }, to_end };
		}
		if after_rest {
			let mut rest = vec![TensorIndex::Rest];
			rest.extend(indices.into_iter().skip(first_axis));
			return Some(rest);
		}
		while indices.last() == Some(&TensorIndex::Full) {
			indices.pop();
		}
		if indices.is_empty() {
			return None;
		}
		Some(indices)
	}

	/// interop §4.2 backwards: `ConstantOfShape(Shape(x))` filled with 0 or 1 is `zeros_like(x)` or
	/// `ones_like(x)`.
	fn filled_like(
		&mut self,
		body: &mut Body,
		node_index: usize,
		proto: &NodeProto,
	) -> Option<Kind> {
		let node = body.nodes.get(node_index)?;
		let shape_value = node.inputs.first().copied().flatten()?;
		let Origin::Node { node: producer, .. } = body.value(shape_value)?.origin else {
			return None;
		};
		let producer = body.nodes.get(producer)?;
		if producer.op_type != "Shape" || !producer.domain.is_empty() || producer.raised {
			return None;
		}
		let source = producer.inputs.first().copied().flatten()?;
		let fill = match proto.attribute.iter().find(|a| a.name == "value").map(Attr::of) {
			None => 0.0,
			Some(Attr::Tensor(data)) => match Folded::from_data(&data)?.single()? {
				Item::Int(int) => int.concrete()? as f64,
				Item::Float(float) => *float,
				Item::Bool(_) | Item::SymbolicFloat(_) => return None,
			},
			Some(_) => return None,
		};
		let name = match fill {
			0.0 => "zeros_like",
			1.0 => "ones_like",
			_ => return None,
		};
		let shape = body.value(source)?.shape.clone();
		let mapped = self.catalog.call(StdModule::Core, name, &[LayerInput::Tensor(shape)], &[])?;
		let node = body.nodes.get_mut(node_index)?;
		node.inputs = vec![Some(source)];
		let mapped = Mapped { uses: vec![Use::Tensor("x".to_owned())], ..mapped };
		self.set_output_shapes(body, node_index, &mapped.outputs);
		Some(Kind::Std(mapped))
	}

	/// A call of a generated op (interop §5.1): inputs and attributes of the node; output shapes
	/// from the model's value infos.
	fn generated_call(
		&mut self,
		body: &mut Body,
		node_index: usize,
		proto: &NodeProto,
	) -> Lower<Kind> {
		let mut attributes = Vec::new();
		let mut hparams = Vec::new();
		for attribute in &proto.attribute {
			let (ty, value) = self.generated_attribute(proto, attribute)?;
			attributes.push((attribute.name.clone(), ty));
			hparams.push((attribute.name.clone(), value));
		}
		let inputs: Vec<bool> = proto.input.iter().map(String::is_empty).collect();
		let op = self.generated_op(proto, inputs, &attributes);
		let hparams = match self.generated.get(op) {
			Some(generated) => generated
				.attributes
				.iter()
				.zip(hparams)
				.map(|(attr, (_, value))| (attr.hparam.clone(), value))
				.collect(),
			None => Vec::new(),
		};
		let kept = body
			.nodes
			.get(node_index)
			.filter(|_| keeps_shape(proto))
			.and_then(|node| node.inputs.first().copied().flatten())
			.and_then(|value| body.value(value))
			.map(|data| data.shape.clone())
			.filter(|shape| shape.dims().is_some_and(|dims| !dims.iter().any(is_opaque)));
		let shapes: Vec<ShapeValue> = proto
			.output
			.iter()
			.enumerate()
			.map(|(index, name)| {
				let declared = self.declared_shapes.get(name).cloned();
				declared
					.or_else(|| kept.clone().filter(|_| index == 0))
					.unwrap_or_else(ShapeValue::unknown)
			})
			.collect();
		self.set_output_shapes(body, node_index, &shapes);
		let outputs = body.nodes.get(node_index).map(|n| n.outputs.clone()).unwrap_or_default();
		for (output, shape) in outputs.iter().zip(&shapes) {
			if let Some(data) = output.and_then(|v| body.values.get_mut(v)) {
				data.annotate = shape.dims().is_some();
			}
		}
		Ok(Kind::Generated { op, hparams })
	}

	fn generated_attribute(
		&mut self,
		proto: &NodeProto,
		attribute: &AttributeProto,
	) -> Lower<(&'static str, Value)> {
		let unsupported = |importer: &mut Self| {
			importer.error(
				Code::ImportUnsupported,
				format!(
					"the attribute `{}` of node `{}` ({}) has no SiNND value",
					attribute.name, proto.name, proto.op_type
				),
			)
		};
		let attr = Attr::of(attribute);
		let ty = match (&attr, super::attrs::kind(attribute)) {
			(Attr::Int(_), _) => "int",
			(Attr::Float(_), _) => "float",
			(Attr::Str(_), _) => "string",
			(Attr::Ints(_), _) => "(int...)",
			(Attr::Floats(_), _) => "(float...)",
			(Attr::Strings(_), _) => "(string...)",
			(Attr::Tensor(_), _) => "array",
			(Attr::Other, AttributeType::GRAPH | AttributeType::GRAPHS) => {
				return Err(self.error(
					Code::ImportUnsupported,
					format!(
						"node `{}` ({}) has the subgraph attribute `{}`; only `If`, `Scan` and `Loop` subgraphs are imported",
						proto.name, proto.op_type, attribute.name
					),
				));
			}
			(Attr::Other, _) => return Err(unsupported(self)),
		};
		let Some(value) = attr.to_value() else { return Err(unsupported(self)) };
		Ok((ty, value))
	}

	/// The generated op for the operator, inputs and attributes of a node; equal nodes share one.
	fn generated_op(
		&mut self,
		proto: &NodeProto,
		inputs: Vec<bool>,
		attributes: &[(String, &'static str)],
	) -> usize {
		let found = self.generated.iter().position(|op| {
			op.op_type == proto.op_type
				&& op.domain == proto.domain
				&& op.inputs == inputs
				&& op.outputs == proto.output.len()
				&& op.attributes.len() == attributes.len()
				&& op
					.attributes
					.iter()
					.zip(attributes)
					.all(|(a, (name, ty))| a.onnx == *name && a.ty == *ty)
		});
		if let Some(index) = found {
			return index;
		}
		let base = sanitize(&proto.op_type, "Op");
		let base = if self.namespace.is_taken(&base) { format!("Onnx{base}") } else { base };
		let name = self.namespace.claim(&base);
		let mut hparam_names = super::names::Namespace::default();
		for index in 0..inputs.len() {
			hparam_names.take(&format!("x{index}"));
		}
		let attributes = attributes
			.iter()
			.map(|(onnx, ty)| GeneratedAttr {
				hparam: hparam_names.claim(&sanitize(onnx, "attr")),
				onnx: onnx.clone(),
				ty,
			})
			.collect();
		let domain = if proto.domain == "ai.onnx" { String::new() } else { proto.domain.clone() };
		if !self.quiet_generated {
			self.warn(
				Code::GeneratedOp,
				format!(
					"ONNX operator `{}` of node `{}` has no SiNND mapping; imported as generated op `{name}`",
					if domain.is_empty() {
						proto.op_type.clone()
					} else {
						format!("{domain}.{}", proto.op_type)
					},
					proto.name
				),
			);
		}
		self.generated.push(Generated {
			name,
			op_type: proto.op_type.clone(),
			domain,
			inputs,
			attributes,
			outputs: proto.output.len(),
		});
		self.generated.len() - 1
	}

	/// Decides what every weight becomes (interop §5.1) and maps the nodes again whose weights
	/// turned out to be shared or also read as tensors.
	fn classify_weights(&mut self, body: &mut Body, scope: &Scope<'_>) {
		for _ in 0..MAX_WEIGHT_ROUNDS {
			let live = live_nodes(body);
			let mut param_uses: BTreeMap<ValueIx, Vec<usize>> = BTreeMap::new();
			let mut tensor_uses: BTreeMap<ValueIx, usize> = BTreeMap::new();
			for (index, node) in body.nodes.iter().enumerate() {
				if !live.get(index).copied().unwrap_or(false) {
					continue;
				}
				for (position, input) in node.inputs.iter().enumerate() {
					let Some(value) = *input else { continue };
					match value_use(body, node, position) {
						InputUse::Param => param_uses.entry(value).or_default().push(index),
						InputUse::Tensor => *tensor_uses.entry(value).or_default() += 1,
						InputUse::Static => {}
					}
				}
			}
			for &output in &body.outputs {
				*tensor_uses.entry(output).or_default() += 1;
			}
			let instances = shared_instances(body, &param_uses, &tensor_uses);
			let instance_weights: std::collections::BTreeSet<ValueIx> = instances
				.iter()
				.flat_map(|calls| calls.iter().filter_map(|&call| body.nodes.get(call)))
				.filter_map(param_slots)
				.flatten()
				.flatten()
				.collect();
			let mut shared = Vec::new();
			for (value, nodes) in &param_uses {
				if instance_weights.contains(value) {
					continue;
				}
				if nodes.len() > 1 || tensor_uses.get(value).copied().unwrap_or(0) > 0 {
					shared.push(*value);
				}
			}
			if shared.is_empty() {
				body.instances = instances;
				body.outer_params = param_uses
					.keys()
					.copied()
					.filter(|&value| body.value(value).is_some_and(|d| d.origin == Origin::Outer))
					.collect();
				body.weights = body
					.values
					.iter()
					.enumerate()
					.filter(|(_, data)| matches!(data.origin, Origin::Input | Origin::Initializer))
					.map(|(value, data)| {
						let weight = if param_uses.contains_key(&value) {
							Weight::OfCall
						} else if data.origin == Origin::Input {
							Weight::Input
						} else if tensor_uses.contains_key(&value) {
							match is_real(data.dtype) && !self.states.contains(&data.onnx) {
								true => Weight::Param,
								false => Weight::State,
							}
						} else if data.folded.is_some() {
							Weight::Folded
						} else {
							Weight::Unused
						};
						(value, weight)
					})
					.collect();
				return;
			}
			// map the nodes that use these values again, without them as weights
			for value in &shared {
				if let Some(data) = body.value(*value) {
					self.excluded.insert(data.onnx.clone());
				}
			}
			let mut affected: Vec<usize> = shared
				.iter()
				.flat_map(|value| param_uses.get(value).cloned().unwrap_or_default())
				.collect();
			affected.sort_unstable();
			affected.dedup();
			for index in affected {
				self.remap(body, index, scope);
			}
		}
	}

	/// A std op call with fewer outputs than its node is a generated op if the others are used
	/// (`MaxPool` indices, `Dropout` mask, ...).
	fn unmap_extra_outputs(&mut self, body: &mut Body) {
		let consumers = body.consumers();
		for index in 0..body.nodes.len() {
			let Some(node) = body.nodes.get(index) else { continue };
			let Kind::Std(mapped) = &node.kind else { continue };
			let used = node.outputs.iter().skip(mapped.outputs.len()).flatten().any(|&value| {
				consumers.get(value).is_some_and(|c| !c.is_empty()) || body.outputs.contains(&value)
			});
			if used {
				let proto = self.proto_of(body, index);
				if let Ok(kind) = self.generated_call(body, index, &proto)
					&& let Some(node) = body.nodes.get_mut(index)
				{
					node.kind = kind;
				}
			}
		}
	}

	/// The ONNX node of a node of the body, without subgraphs.
	pub fn proto_of(&self, body: &Body, index: usize) -> NodeProto {
		let Some(node) = body.nodes.get(index) else { return NodeProto::default() };
		let name = |v: &Option<ValueIx>| {
			v.and_then(|v| body.value(v)).map_or_else(String::new, |d| d.onnx.clone())
		};
		NodeProto {
			input: node.inputs.iter().map(name).collect(),
			output: node.outputs.iter().map(name).collect(),
			name: node.name.clone(),
			op_type: node.op_type.clone(),
			attribute: node.attributes.clone(),
			domain: node.domain.clone(),
			..NodeProto::default()
		}
	}

	/// Maps a std node again with the current weight candidates; control flow is built again.
	fn remap(&mut self, body: &mut Body, index: usize, scope: &Scope<'_>) {
		let Some(node) = body.nodes.get(index).cloned() else { return };
		if matches!(node.kind, Kind::Cond { .. } | Kind::Scan { .. } | Kind::While { .. }) {
			if let Some(node) = body.nodes.get_mut(index) {
				node.inputs.truncate(node.onnx_inputs);
				node.param_inputs.clear();
			}
			let proto = self.proto_of(body, index);
			if let Ok(kind) = self.node_kind(body, index, &proto, scope)
				&& let Some(node) = body.nodes.get_mut(index)
			{
				node.kind = kind;
			}
			return;
		}
		if !matches!(node.kind, Kind::Std(_)) {
			return;
		}
		let proto = self.proto_of(body, index);
		let weights = weight_candidates(body, &self.excluded);
		let facts = self.facts(body, &node, &weights);
		let kind = match self.catalog.map(&proto, &facts, self.opset) {
			Some(mapped) => Kind::Std(mapped),
			None => match self.generated_call(body, index, &proto) {
				Ok(kind) => kind,
				Err(_) => return,
			},
		};
		if let Some(node) = body.nodes.get_mut(index) {
			node.kind = kind;
		}
	}

	/// `Squeeze` of single-element slices merges into the index: `x[i]` (interop §4.1).
	fn merge_squeezes(&mut self, body: &mut Body) {
		let consumers = body.consumers();
		for index in 0..body.nodes.len() {
			let Some(node) = body.nodes.get(index) else { continue };
			let Kind::Std(mapped) = &node.kind else { continue };
			if mapped.name != "Squeeze" || mapped.module != StdModule::Core {
				continue;
			}
			let Some(axis) = mapped
				.hparams
				.iter()
				.find(|(name, _)| name == "axis")
				.and_then(|(_, value)| value.concrete_int())
			else {
				continue;
			};
			let Some(source) = node.inputs.first().copied().flatten() else { continue };
			let Some(Origin::Node { node: producer, .. }) =
				body.value(source).map(|d| d.origin.clone())
			else {
				continue;
			};
			if consumers.get(source).map_or(0, Vec::len) != 1 {
				continue;
			}
			let Some(Kind::Index(indices)) = body.nodes.get(producer).map(|n| n.kind.clone())
			else {
				continue;
			};
			let rank = body
				.nodes
				.get(producer)
				.and_then(|p| p.inputs.first().copied().flatten())
				.and_then(|v| body.value(v))
				.and_then(|d| d.shape.dims().map(<[Int]>::len));
			let Some(rank) = rank else { continue };
			let Some(axis) = normalize_axis(axis, rank) else { continue };
			// with a leading `...`, the indices cover the last axes
			let axis = match indices.first() {
				Some(TensorIndex::Rest) => match (axis + indices.len()).checked_sub(rank) {
					Some(position) if position >= 1 => position,
					_ => continue,
				},
				_ => axis,
			};
			let mut merged = indices.clone();
			let Some(TensorIndex::Slice { range, to_end }) = merged.get(axis).cloned() else {
				continue;
			};
			let single = match (&range.start, &range.stop, to_end) {
				(Int::Concrete(-1), _, true) => Int::Concrete(-1),
				(start, stop, false)
					if start.add(&Int::Concrete(1)).ok().as_ref() == Some(stop) =>
				{
					start.clone()
				}
				_ => continue,
			};
			if range.step != Int::Concrete(1) {
				continue;
			}
			if let Some(slot) = merged.get_mut(axis) {
				*slot = TensorIndex::Single(Value::Int(single));
			}
			let Some(producer_input) =
				body.nodes.get(producer).and_then(|p| p.inputs.first().copied().flatten())
			else {
				continue;
			};
			if let Some(node) = body.nodes.get_mut(index) {
				node.inputs = vec![Some(producer_input)];
				node.kind = Kind::Index(merged);
			}
			if let Some(producer) = body.nodes.get_mut(producer) {
				producer.kind = Kind::Raised;
			}
		}
	}
}

/// `Identity` nodes that give a subgraph output are the exporter's way to output a value twice or
/// a value of the enclosing graph (interop §3.2); they are no SiNND nodes.
fn alias_output_identities(body: &mut Body) {
	let outputs = body.outputs.clone();
	for node in &mut body.nodes {
		let standard = node.domain.is_empty() || node.domain == "ai.onnx";
		if standard
			&& node.op_type == "Identity"
			&& node.outputs.first().copied().flatten().is_some_and(|v| outputs.contains(&v))
		{
			node.kind = Kind::Alias;
		}
	}
}

/// interop §3.2 backwards: values a `Loop` stacks, then `Transpose`s that move the new leading
/// axis to `a`, are `while` results with `axis=a`.
fn fold_while_transposes(body: &mut Body) {
	let consumers = body.consumers();
	for index in 0..body.nodes.len() {
		let Some(Kind::While { carried, .. }) = body.nodes.get(index).map(|n| &n.kind) else {
			continue;
		};
		let carried = *carried;
		let Some(node) = body.nodes.get(index) else { continue };
		let stacked: Vec<ValueIx> = node.outputs.iter().skip(carried).flatten().copied().collect();
		if stacked.is_empty() {
			continue;
		}
		let mut axis = None;
		let mut transposes = Vec::new();
		let mut ok = true;
		for value in &stacked {
			let readers = consumers.get(*value).cloned().unwrap_or_default();
			let [(reader, 0)] = readers.as_slice() else {
				ok = false;
				break;
			};
			let Some(transpose) = body.nodes.get(*reader) else {
				ok = false;
				break;
			};
			let standard = transpose.domain.is_empty() || transpose.domain == "ai.onnx";
			let perm = match transpose.attributes.iter().find(|a| a.name == "perm").map(Attr::of) {
				Some(Attr::Ints(perm)) if standard && transpose.op_type == "Transpose" => {
					Some(perm)
				}
				_ => None,
			};
			let Some(perm) = perm else {
				ok = false;
				break;
			};
			let rank = perm.len() as i64;
			let found = (1..rank).find(|&a| {
				perm.iter().enumerate().all(|(i, &p)| {
					let i = i as i64;
					p == match i.cmp(&a) {
						std::cmp::Ordering::Less => i + 1,
						std::cmp::Ordering::Equal => 0,
						std::cmp::Ordering::Greater => i,
					}
				})
			});
			match (found, axis) {
				(Some(a), None) => axis = Some(a),
				(Some(a), Some(known)) if a == known => {}
				_ => {
					ok = false;
					break;
				}
			}
			transposes.push(*reader);
		}
		let (true, Some(a)) = (ok, axis) else { continue };
		for (value, transpose) in stacked.iter().zip(&transposes) {
			let shape = body
				.nodes
				.get(*transpose)
				.and_then(|t| t.outputs.first().copied().flatten())
				.and_then(|v| body.value(v))
				.map(|d| d.shape.clone());
			if let (Some(shape), Some(data)) = (shape, body.values.get_mut(*value)) {
				data.shape = shape;
			}
			if let Some(node) = body.nodes.get_mut(*transpose) {
				node.kind = Kind::Alias;
			}
		}
		if let Some(Kind::While { axis, .. }) = body.nodes.get_mut(index).map(|n| &mut n.kind) {
			*axis = a;
		}
	}
}

fn is_real(dtype: DataType) -> bool {
	matches!(dtype, DataType::FLOAT | DataType::DOUBLE | DataType::FLOAT16 | DataType::BFLOAT16)
}

/// Values that may become params: initializers and graph inputs not excluded yet.
fn weight_candidates(body: &Body, excluded: &std::collections::BTreeSet<String>) -> Vec<bool> {
	body.values.iter().map(|data| data.free && !excluded.contains(&data.onnx)).collect()
}

/// How a node uses one of its inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InputUse {
	Tensor,
	Param,
	Static,
}

/// Returns `true` for a value written as a literal where it is read: a folded scalar (spec §8.5).
pub(crate) fn is_literal(data: &ValueData) -> bool {
	data.folded.as_ref().is_some_and(|folded| {
		folded.rank() == 0
			&& !matches!(folded.single(), Some(Item::Int(Int::Unknown)))
			&& !matches!(folded.single(), Some(Item::Float(f)) if f.is_nan())
	})
}

/// How `body` uses input `position` of `node`; literals count as static.
/// The values at the param slots of a std op call, in slot order; `None` for other nodes.
fn param_slots(node: &Node) -> Option<Vec<Option<ValueIx>>> {
	let Kind::Std(mapped) = &node.kind else { return None };
	Some(
		mapped
			.uses
			.iter()
			.enumerate()
			.filter(|(_, used)| matches!(used, Use::Param(..)))
			.map(|(position, _)| node.inputs.get(position).copied().flatten())
			.collect(),
	)
}

/// interop §5.1: weights that several calls of one std op with the same hyper-parameters read at
/// the same param slots, and nothing else reads, are the params of a shared instance of that op
/// (spec §9.2). Returns the calls of every instance, in node order.
fn shared_instances(
	body: &Body,
	param_uses: &BTreeMap<ValueIx, Vec<usize>>,
	tensor_uses: &BTreeMap<ValueIx, usize>,
) -> Vec<Vec<usize>> {
	let mut instances: Vec<Vec<usize>> = Vec::new();
	for calls in param_uses.values() {
		let mut calls = calls.clone();
		calls.sort_unstable();
		calls.dedup();
		if calls.len() < 2 || instances.contains(&calls) {
			continue;
		}
		let Some(first) = calls.first().and_then(|&call| body.nodes.get(call)) else { continue };
		let (Kind::Std(mapped), Some(weights)) = (&first.kind, param_slots(first)) else {
			continue;
		};
		let same_call = |node: &Node| match &node.kind {
			Kind::Std(other) => {
				other.op == mapped.op
					&& other.all == mapped.all
					&& node.param_inputs.is_empty()
					&& param_slots(node).as_ref() == Some(&weights)
			}
			_ => false,
		};
		let only_these = |weight: &Option<ValueIx>| {
			weight.is_some_and(|weight| {
				let mut users = param_uses.get(&weight).cloned().unwrap_or_default();
				users.sort_unstable();
				users.dedup();
				users == calls
					&& !tensor_uses.contains_key(&weight)
					&& body.value(weight).is_some_and(|data| data.origin != Origin::Outer)
			})
		};
		if calls.iter().all(|&call| body.nodes.get(call).is_some_and(same_call))
			&& weights.iter().all(only_these)
		{
			instances.push(calls);
		}
	}
	instances
}

pub(crate) fn value_use(body: &Body, node: &Node, position: usize) -> InputUse {
	let literal = node
		.inputs
		.get(position)
		.copied()
		.flatten()
		.and_then(|v| body.value(v))
		.is_some_and(is_literal);
	match input_use(node, position) {
		InputUse::Tensor if literal => InputUse::Static,
		other => other,
	}
}

pub(crate) fn input_use(node: &Node, position: usize) -> InputUse {
	if node.param_inputs.contains(&position) {
		return InputUse::Param;
	}
	match &node.kind {
		Kind::Std(mapped) => match mapped.uses.get(position) {
			Some(Use::Param(..)) => InputUse::Param,
			Some(Use::Static | Use::Unused) => InputUse::Static,
			_ => InputUse::Tensor,
		},
		// an alias is its first input; the others (`Squeeze` axes, ...) are no longer read
		Kind::Index(_) | Kind::Alias if position > 0 => InputUse::Static,
		Kind::Constant | Kind::Raised => InputUse::Static,
		Kind::Size { .. } => InputUse::Static,
		Kind::While { .. } if position < 2 => InputUse::Static,
		_ => InputUse::Tensor,
	}
}

/// The nodes whose results are needed: by the outputs, through tensor and param uses.
pub(crate) fn live_nodes(body: &Body) -> Vec<bool> {
	let mut live = vec![false; body.nodes.len()];
	let mut stack: Vec<ValueIx> = body.outputs.clone();
	let mut seen = vec![false; body.values.len()];
	// static uses (literals) do not reach the `let`s of run-time dims, which they may name
	for (index, node) in body.nodes.iter().enumerate() {
		if let Kind::Size { tensor, .. } = node.kind {
			if let Some(slot) = live.get_mut(index) {
				*slot = true;
			}
			stack.push(tensor);
		}
	}
	while let Some(value) = stack.pop() {
		if std::mem::replace(seen.get_mut(value).unwrap_or(&mut true), true)
			|| body.value(value).is_some_and(is_literal)
		{
			continue;
		}
		let Some(Origin::Node { node, .. }) = body.value(value).map(|d| &d.origin) else {
			continue;
		};
		let node = *node;
		if live.get(node).copied().unwrap_or(true) {
			continue;
		}
		if let Some(slot) = live.get_mut(node) {
			*slot = true;
		}
		let Some(data) = body.nodes.get(node) else { continue };
		for (position, input) in data.inputs.iter().enumerate() {
			if let Some(input) = input
				&& value_use(body, data, position) != InputUse::Static
			{
				stack.push(*input);
			}
		}
	}
	live
}

/// The shape of `x[indices]` (spec §11), as far as it is known.
pub(crate) fn index_shape(shape: &ShapeValue, indices: &[TensorIndex]) -> ShapeValue {
	let Some(dims) = shape.dims() else { return ShapeValue::unknown() };
	// spec §11: `...` stands for the axes the other indices leave
	let expanded: Vec<TensorIndex>;
	let indices = match indices.iter().position(|index| *index == TensorIndex::Rest) {
		Some(rest) => {
			let Some(covered) = (dims.len() + 1).checked_sub(indices.len()) else {
				return ShapeValue::unknown();
			};
			expanded = indices[..rest]
				.iter()
				.cloned()
				.chain(std::iter::repeat_n(TensorIndex::Full, covered))
				.chain(indices[rest + 1..].iter().cloned())
				.collect();
			&expanded
		}
		None => indices,
	};
	let mut result = Vec::with_capacity(dims.len());
	for (axis, dim) in dims.iter().enumerate() {
		match indices.get(axis) {
			None | Some(TensorIndex::Full) => result.push(dim.clone()),
			Some(TensorIndex::Single(_)) => {}
			Some(TensorIndex::Rest) => return ShapeValue::unknown(),
			Some(TensorIndex::Slice { range, .. }) => {
				let resolve = |bound: &Int| match bound.concrete() {
					Some(value) if value < 0 => dim.add(bound).unwrap_or(Int::Unknown),
					_ => bound.clone(),
				};
				let (start, stop) = (resolve(&range.start), resolve(&range.stop));
				let length = stop
					.sub(&start)
					.and_then(|span| span.ceil_div(&range.step))
					.unwrap_or(Int::Unknown);
				result.push(length);
			}
		}
	}
	ShapeValue::Ranked(result)
}

impl super::catalog::Catalog {
	/// Elaborates a call of the std op `name` with given input shapes and hyper-parameters.
	pub fn call(
		&self,
		module: StdModule,
		name: &str,
		inputs: &[LayerInput],
		hparams: &[(String, Value)],
	) -> Option<Mapped> {
		let op = self.program.std_definition(module, name)?;
		let mut diagnostics = sinnd::diag::Diagnostics::new();
		let graph = sinnd::elaborate::elaborate_op(
			&self.program,
			&self.semantics,
			op,
			inputs,
			hparams,
			&mut diagnostics,
		)?;
		if diagnostics.has_errors() {
			return None;
		}
		let outputs = graph
			.outputs
			.iter()
			.map(|(_, v)| graph.value(*v).map_or_else(ShapeValue::unknown, |i| i.shape.clone()))
			.collect();
		let (all, statics) = graph
			.nodes
			.iter()
			.find_map(|n| match &n.kind {
				sinnd::graph::NodeKind::Op { hparams, statics, .. } => {
					Some((hparams.clone(), statics.clone()))
				}
				_ => None,
			})
			.unwrap_or_default();
		let names: Vec<(String, Value)> = all.iter().chain(&statics).cloned().collect();
		let definition = self.program.definition(op)?;
		let readable =
			super::catalog::readable_hparams(&self.program, op, definition, hparams, &names);
		Some(Mapped {
			op,
			module,
			all,
			name: name.to_owned(),
			hparams: readable,
			uses: Vec::new(),
			outputs,
		})
	}
}

impl Weight {
	/// The kind of declaration of a weight of the body.
	pub fn param_kind(self) -> Option<ParamKind> {
		match self {
			Weight::Param => Some(ParamKind::Param),
			Weight::State => Some(ParamKind::State),
			_ => None,
		}
	}
}
