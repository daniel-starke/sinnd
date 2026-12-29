//! The recurrent layers (interop §4.3 backwards): an `RNN`, `GRU` or `LSTM` node as the exporter
//! writes it, with `x` transposed to time-first, the weights re-packed into the ONNX gate order
//! (`Split`, `Concat`, `Transpose`, `Unsqueeze`), both biases concatenated into `B` and the
//! direction axis squeezed off the results, is the std op of the same name with the weights
//! `weight_ih`, `weight_hh`, `bias_ih` and `bias_hh`. A bidirectional node has the packed weights
//! of both directions concatenated, its states split into the directions and those of its results
//! joined to the last dim `2 * hidden`; the weights of the second direction are
//! `weight_ih_reverse`, .... The re-packing nodes are then no longer needed; nodes of other shapes
//! stay generated ops.

use super::Importer;
use super::attrs::Attr;
use super::catalog::Use;
use super::ir::{Body, Kind, Node, Origin, ValueIx};
use sinnd::ast::ParamKind;
use sinnd::diag::Code;
use sinnd::elaborate::LayerInput;
use sinnd::modules::StdModule;
use sinnd::statics::{Int, Value};

/// The ONNX gate position → SiNND gate (interop §4.3), as the exporter's `gate_order`.
fn gate_order(op: &str) -> &'static [usize] {
	match op {
		"LSTM" => &[0, 3, 1, 2],
		"GRU" => &[1, 0, 2],
		_ => &[0],
	}
}

fn attribute(node: &Node, name: &str) -> Option<Attr> {
	node.attributes.iter().find(|a| a.name == name).map(Attr::of)
}

fn producer(body: &Body, value: ValueIx) -> Option<(&Node, usize)> {
	match body.value(value)?.origin {
		Origin::Node { node, output } => body.nodes.get(node).map(|n| (n, output)),
		_ => None,
	}
}

fn is_op(node: &Node, op_type: &str) -> bool {
	(node.domain.is_empty() || node.domain == "ai.onnx") && node.op_type == op_type
}

fn input(node: &Node, position: usize) -> Option<ValueIx> {
	node.inputs.get(position).copied().flatten()
}

/// The folded concrete ints of input `position`.
fn folded_ints(body: &Body, node: &Node, position: usize) -> Option<Vec<i64>> {
	let folded = body.value(input(node, position)?)?.folded.as_ref()?;
	folded.ints()?.iter().map(Int::concrete).collect()
}

/// `Unsqueeze(value, [axis])` → `value`.
fn unsqueezed(body: &Body, value: ValueIx, axis: i64) -> Option<ValueIx> {
	let (node, 0) = producer(body, value)? else { return None };
	(is_op(node, "Unsqueeze") && folded_ints(body, node, 1)? == [axis]).then(|| input(node, 0))?
}

/// `Transpose(value, perm)` → `value`.
fn transposed(body: &Body, value: ValueIx, perm: &[i64]) -> Option<ValueIx> {
	let (node, 0) = producer(body, value)? else { return None };
	let Some(Attr::Ints(found)) = attribute(node, "perm") else { return None };
	(is_op(node, "Transpose") && found == perm).then(|| input(node, 0))?
}

/// The gates of `value` reordered along `axis` into the ONNX order → `value`.
fn reordered(body: &Body, value: ValueIx, axis: i64, hidden: i64, op: &str) -> Option<ValueIx> {
	let order = gate_order(op);
	if order.len() == 1 {
		return Some(value);
	}
	let (concat, 0) = producer(body, value)? else { return None };
	if !is_op(concat, "Concat") || attribute(concat, "axis") != Some(Attr::Int(axis)) {
		return None;
	}
	let parts: Vec<ValueIx> = concat.inputs.iter().copied().collect::<Option<_>>()?;
	let (split, _) = producer(body, *parts.first()?)?;
	if !splits(body, split, axis, &vec![hidden; order.len()]) || parts.len() != order.len() {
		return None;
	}
	for (part, &gate) in parts.iter().zip(order) {
		if split.outputs.get(gate).copied().flatten() != Some(*part) {
			return None;
		}
	}
	input(split, 0)
}

/// Returns `true` for a `Split` along `axis` into parts of the sizes `sizes`.
fn splits(body: &Body, node: &Node, axis: i64, sizes: &[i64]) -> bool {
	is_op(node, "Split")
		&& attribute(node, "axis") == Some(Attr::Int(axis))
		&& folded_ints(body, node, 1).is_some_and(|found| found == sizes)
}

/// The two inputs of `Concat(a, b, axis=0)`.
fn concatenated(body: &Body, value: ValueIx) -> Option<[ValueIx; 2]> {
	let (node, 0) = producer(body, value)? else { return None };
	match node.inputs.as_slice() {
		[Some(a), Some(b)]
			if is_op(node, "Concat") && attribute(node, "axis") == Some(Attr::Int(0)) =>
		{
			Some([*a, *b])
		}
		_ => None,
	}
}

/// The `Split` and `Concat` that join both directions of the result `value` along the last dim, and
/// the joined value, if nothing else reads the parts.
fn joined(
	body: &Body,
	consumers: &[Vec<(usize, usize)>],
	value: ValueIx,
	direction_axis: i64,
) -> Option<([usize; 2], ValueIx)> {
	let only_reader = |value: ValueIx| match consumers.get(value).map(Vec::as_slice) {
		Some([reader]) if !body.outputs.contains(&value) => Some(*reader),
		_ => None,
	};
	let (split, 0) = only_reader(value)? else { return None };
	let split_node = body.nodes.get(split)?;
	let [Some(forward), Some(backward)] = split_node.outputs.as_slice() else { return None };
	let ((concat, 0), (other, 1)) = (only_reader(*forward)?, only_reader(*backward)?) else {
		return None;
	};
	let concat_node = body.nodes.get(concat)?;
	let same = splits(body, split_node, direction_axis, &[1, 1])
		&& other == concat
		&& is_op(concat_node, "Concat")
		&& concat_node.inputs.len() == 2
		&& attribute(concat_node, "axis") == Some(Attr::Int(direction_axis + 2));
	same.then(|| concat_node.outputs.first().copied().flatten())?.map(|v| ([split, concat], v))
}

/// The directions of a recurrent node.
struct Directions {
	/// The value of the hyper-parameter `direction`.
	symbol: String,
	bidirectional: bool,
	hidden: i64,
}

impl Directions {
	/// The suffixes of the parameter names, one per direction.
	fn suffixes(&self) -> &'static [&'static str] {
		if self.bidirectional { &["", "_reverse"] } else { &[""] }
	}

	/// The packed weights or states of every direction, without the direction axis.
	fn packed(&self, body: &Body, value: ValueIx) -> Option<Vec<ValueIx>> {
		let values = match self.bidirectional {
			true => concatenated(body, value)?.to_vec(),
			false => vec![value],
		};
		values.into_iter().map(|value| unsqueezed(body, value, 0)).collect()
	}

	/// The initial state of the std op.
	fn state(&self, body: &Body, value: ValueIx) -> Option<ValueIx> {
		let parts = self.packed(body, value)?;
		let first = *parts.first()?;
		if !self.bidirectional {
			return Some(first);
		}
		let (split, _) = producer(body, first)?;
		let outputs: Option<Vec<ValueIx>> = split.outputs.iter().copied().collect();
		let same = splits(body, split, 1, &[self.hidden, self.hidden]) && outputs? == parts;
		same.then(|| input(split, 0))?
	}
}

impl Importer<'_> {
	/// Turns the recurrent nodes of `body` that the exporter wrote back into std op calls.
	pub fn raise_recurrent(&mut self, body: &mut Body) {
		for index in 0..body.nodes.len() {
			let Some(node) = body.nodes.get(index) else { continue };
			if !matches!(node.op_type.as_str(), "RNN" | "GRU" | "LSTM")
				|| !is_op(node, &node.op_type)
			{
				continue;
			}
			let name = node.name.clone();
			let op_type = node.op_type.clone();
			if !self.raise_one(body, index) {
				self.warn(
					Code::GeneratedOp,
					format!(
						"ONNX operator `{op_type}` of node `{name}` has no SiNND mapping; imported as generated op"
					),
				);
			}
		}
	}

	fn raise_one(&mut self, body: &mut Body, index: usize) -> bool {
		let Some(node) = body.nodes.get(index).cloned() else { return false };
		let op = node.op_type.as_str();
		let Some(Attr::Int(hidden)) = attribute(&node, "hidden_size") else { return false };
		let direction = match attribute(&node, "direction") {
			None => "forward".to_owned(),
			Some(Attr::Str(name)) => name,
			_ => return false,
		};
		if !matches!(direction.as_str(), "forward" | "reverse" | "bidirectional") {
			return false;
		}
		let directions =
			Directions { bidirectional: direction == "bidirectional", symbol: direction, hidden };
		// only what the exporter writes: time first, no clipping or peepholes
		let defaults_only = node.attributes.iter().all(|a| match a.name.as_str() {
			"hidden_size" | "direction" => true,
			"layout" | "input_forget" => Attr::of(a) == Attr::Int(0),
			"linear_before_reset" => op == "GRU" && Attr::of(a) == Attr::Int(1),
			"activations" => op == "RNN",
			_ => false,
		});
		let gru_ok = op != "GRU" || attribute(&node, "linear_before_reset") == Some(Attr::Int(1));
		if !defaults_only || !gru_ok {
			return false;
		}
		let act = match attribute(&node, "activations") {
			None => "tanh",
			Some(Attr::Strings(names)) if names.len() == directions.suffixes().len() => {
				match names.first().map(String::as_str) {
					first if names.iter().any(|name| Some(name.as_str()) != first) => return false,
					Some("Tanh") => "tanh",
					Some("Relu") => "relu",
					_ => return false,
				}
			}
			_ => return false,
		};
		// inputs: X, W, R, B, sequence_lens, initial_h, initial_c, P
		if input(&node, 4).is_some() || input(&node, 7).is_some() {
			return false;
		}
		let x = input(&node, 0).and_then(|v| transposed(body, v, &[1, 0, 2]));
		let weights = |position: usize| -> Option<Vec<ValueIx>> {
			let packed = directions.packed(body, input(&node, position)?)?;
			let gates = |value| reordered(body, transposed(body, value, &[1, 0])?, 1, hidden, op);
			packed.into_iter().map(gates).collect()
		};
		let (Some(x), Some(weights_ih), Some(weights_hh)) = (x, weights(1), weights(2)) else {
			return false;
		};
		let biases = match input(&node, 3) {
			None => Some(Vec::new()),
			Some(packed) => directions.packed(body, packed).and_then(|packed| {
				let gates = |value| {
					let [ih, hh] = concatenated(body, value)?;
					Some([reordered(body, ih, 0, hidden, op)?, reordered(body, hh, 0, hidden, op)?])
				};
				packed.into_iter().map(gates).collect()
			}),
		};
		let Some(biases) = biases else { return false };
		let state = |position: usize| match input(&node, position) {
			None => Some(None),
			Some(value) => directions.state(body, value).map(Some),
		};
		let (Some(h0), Some(c0)) = (state(5), state(6)) else { return false };
		if op != "LSTM" && c0.is_some() {
			return false;
		}
		// the results without the direction axis, `Y` batch first
		let consumers = body.consumers();
		let only_reader = |value: ValueIx| -> Option<usize> {
			match consumers.get(value).map(Vec::as_slice) {
				Some([(reader, 0)]) if !body.outputs.contains(&value) => Some(*reader),
				_ => None,
			}
		};
		let mut chains: Vec<Option<(Vec<usize>, ValueIx)>> = Vec::new();
		for (position, output) in node.outputs.iter().enumerate() {
			let Some(output) = output else {
				chains.push(None);
				continue;
			};
			let direction_axis = if position == 0 { 1 } else { 0 };
			let mut result = *output;
			let mut nodes = Vec::new();
			if directions.bidirectional {
				let Some((joining, joined)) = joined(body, &consumers, result, direction_axis)
				else {
					return false;
				};
				nodes.extend(joining);
				result = joined;
			}
			let Some(squeeze) = only_reader(result) else { return false };
			let Some(squeeze_node) = body.nodes.get(squeeze) else { return false };
			if !is_op(squeeze_node, "Squeeze")
				|| folded_ints(body, squeeze_node, 1) != Some(vec![direction_axis])
			{
				return false;
			}
			let Some(squeezed) = squeeze_node.outputs.first().copied().flatten() else {
				return false;
			};
			nodes.push(squeeze);
			if position > 0 {
				chains.push(Some((nodes, squeezed)));
				continue;
			}
			let Some(transpose) = only_reader(squeezed) else { return false };
			let Some(transpose_node) = body.nodes.get(transpose) else { return false };
			if !is_op(transpose_node, "Transpose")
				|| attribute(transpose_node, "perm") != Some(Attr::Ints(vec![1, 0, 2]))
			{
				return false;
			}
			let Some(result) = transpose_node.outputs.first().copied().flatten() else {
				return false;
			};
			nodes.push(transpose);
			chains.push(Some((nodes, result)));
		}
		let shape =
			|value: Option<ValueIx>| value.and_then(|v| body.value(v)).map(|d| d.shape.clone());
		let mut inputs = vec![LayerInput::Tensor(
			shape(Some(x)).unwrap_or_else(sinnd::statics::ShapeValue::unknown),
		)];
		inputs.push(h0.and_then(|v| shape(Some(v))).map_or(LayerInput::Absent, LayerInput::Tensor));
		if op == "LSTM" {
			inputs.push(
				c0.and_then(|v| shape(Some(v))).map_or(LayerInput::Absent, LayerInput::Tensor),
			);
		}
		let mut hparams = vec![("hidden".to_owned(), Value::Int(Int::Concrete(hidden)))];
		if op == "RNN" && act != "tanh" {
			hparams.push(("act".to_owned(), Value::Symbol(act.to_owned())));
		}
		if biases.is_empty() {
			hparams.push(("use_bias".to_owned(), Value::Bool(Some(false))));
		}
		if directions.symbol != "forward" {
			hparams.push(("direction".to_owned(), Value::Symbol(directions.symbol.clone())));
		}
		let Some(mapped) = self.catalog.call(StdModule::Nn, op, &inputs, &hparams) else {
			return false;
		};
		let mut params = Vec::new();
		for (index, suffix) in directions.suffixes().iter().enumerate() {
			let (Some(&ih), Some(&hh)) = (weights_ih.get(index), weights_hh.get(index)) else {
				return false;
			};
			params.push((format!("weight_ih{suffix}"), ih));
			params.push((format!("weight_hh{suffix}"), hh));
			if let Some(&[ih, hh]) = biases.get(index) {
				params.push((format!("bias_ih{suffix}"), ih));
				params.push((format!("bias_hh{suffix}"), hh));
			}
		}
		let free = |value: ValueIx| {
			body.value(value).is_some_and(|d| d.free && !self.excluded.contains(&d.onnx))
		};
		if !params.iter().all(|&(_, value)| free(value)) {
			return false;
		}
		// the call: x, h0, c0, then the params
		let mut node_inputs = vec![Some(x)];
		let mut uses = vec![Use::Tensor("x".to_owned())];
		for (name, state) in [("h0", h0), ("c0", c0)] {
			if let Some(state) = state {
				node_inputs.push(Some(state));
				uses.push(Use::Tensor(name.to_owned()));
			}
		}
		for (name, value) in params {
			node_inputs.push(Some(value));
			uses.push(Use::Param(name, ParamKind::Param));
		}
		// the results are those of the chains; the chain nodes become aliases
		let mut outputs = Vec::new();
		for (chain, shape) in chains.iter().zip(&mapped.outputs) {
			match chain {
				Some((nodes, result)) => {
					for &chain_node in nodes {
						if let Some(n) = body.nodes.get_mut(chain_node) {
							n.kind = Kind::Alias;
						}
					}
					if let Some(data) = body.values.get_mut(*result) {
						data.shape = shape.clone();
					}
					outputs.push(Some(*result));
				}
				None => outputs.push(None),
			}
		}
		// the op gives the final values; the chain nodes are aliases of its outputs
		for (original, shape) in node.outputs.iter().zip(&mapped.outputs) {
			if let Some(data) = original.and_then(|v| body.values.get_mut(v)) {
				data.shape = shape.clone();
			}
		}
		let _ = outputs;
		let Some(target) = body.nodes.get_mut(index) else { return false };
		target.inputs = node_inputs;
		target.onnx_inputs = target.inputs.len();
		target.kind = Kind::Std(super::catalog::Mapped { uses, ..mapped });
		true
	}
}
