//! The recurrent layers (interop §4.3 backwards): an `RNN`, `GRU` or `LSTM` node as the exporter
//! writes it, with `x` transposed to time-first, the weights re-packed into the ONNX gate order
//! (`Split`, `Concat`, `Transpose`, `Unsqueeze`), both biases concatenated into `B` and the
//! direction axis squeezed off the results, is the std op of the same name with the weights
//! `weight_ih`, `weight_hh`, `bias_ih` and `bias_hh`. The re-packing nodes are then no longer
//! needed; nodes of other shapes stay generated ops.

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
	if !is_op(split, "Split")
		|| attribute(split, "axis") != Some(Attr::Int(axis))
		|| folded_ints(body, split, 1)? != vec![hidden; order.len()]
		|| parts.len() != order.len()
	{
		return None;
	}
	for (part, &gate) in parts.iter().zip(order) {
		if split.outputs.get(gate).copied().flatten() != Some(*part) {
			return None;
		}
	}
	input(split, 0)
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
		// only what the exporter writes: forward, time first, no clipping or peepholes
		let defaults_only = node.attributes.iter().all(|a| match a.name.as_str() {
			"hidden_size" => true,
			"direction" => Attr::of(a) == Attr::Str("forward".to_owned()),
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
			Some(Attr::Strings(names)) if names == ["Tanh"] => "tanh",
			Some(Attr::Strings(names)) if names == ["Relu"] => "relu",
			_ => return false,
		};
		// inputs: X, W, R, B, sequence_lens, initial_h, initial_c, P
		if input(&node, 4).is_some() || input(&node, 7).is_some() {
			return false;
		}
		let x = input(&node, 0).and_then(|v| transposed(body, v, &[1, 0, 2]));
		let weight = |position: usize| {
			let packed = input(&node, position)?;
			let value = transposed(body, unsqueezed(body, packed, 0)?, &[1, 0])?;
			reordered(body, value, 1, hidden, op)
		};
		let (Some(x), Some(weight_ih), Some(weight_hh)) = (x, weight(1), weight(2)) else {
			return false;
		};
		let biases = match input(&node, 3) {
			None => None,
			Some(packed) => {
				let Some(both) = unsqueezed(body, packed, 0) else { return false };
				let Some((concat, 0)) = producer(body, both) else { return false };
				if !is_op(concat, "Concat") || attribute(concat, "axis") != Some(Attr::Int(0)) {
					return false;
				}
				let (Some(Some(ih)), Some(Some(hh)), 2) =
					(concat.inputs.first(), concat.inputs.get(1), concat.inputs.len())
				else {
					return false;
				};
				match (reordered(body, *ih, 0, hidden, op), reordered(body, *hh, 0, hidden, op)) {
					(Some(ih), Some(hh)) => Some((ih, hh)),
					_ => return false,
				}
			}
		};
		let state = |position: usize| match input(&node, position) {
			None => Some(None),
			Some(value) => unsqueezed(body, value, 0).map(Some),
		};
		let (Some(h0), Some(c0)) = (state(5), state(6)) else { return false };
		if op != "LSTM" && c0.is_some() {
			return false;
		}
		// the results: `Y` squeezed and transposed back, the states squeezed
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
			let squeeze_axis = if position == 0 { 1 } else { 0 };
			let Some(squeeze) = only_reader(*output) else { return false };
			let Some(squeeze_node) = body.nodes.get(squeeze) else { return false };
			if !is_op(squeeze_node, "Squeeze")
				|| folded_ints(body, squeeze_node, 1) != Some(vec![squeeze_axis])
			{
				return false;
			}
			let Some(squeezed) = squeeze_node.outputs.first().copied().flatten() else {
				return false;
			};
			if position > 0 {
				chains.push(Some((vec![squeeze], squeezed)));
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
			chains.push(Some((vec![squeeze, transpose], result)));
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
		if biases.is_none() {
			hparams.push(("use_bias".to_owned(), Value::Bool(Some(false))));
		}
		let Some(mapped) = self.catalog.call(StdModule::Nn, op, &inputs, &hparams) else {
			return false;
		};
		let weights = [weight_ih, weight_hh];
		let free = |value: ValueIx| {
			body.value(value).is_some_and(|d| d.free && !self.excluded.contains(&d.onnx))
		};
		if !weights.iter().all(|&w| free(w)) || biases.is_some_and(|(a, b)| !free(a) || !free(b)) {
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
		let mut params = vec![("weight_ih", weight_ih), ("weight_hh", weight_hh)];
		if let Some((ih, hh)) = biases {
			params.push(("bias_ih", ih));
			params.push(("bias_hh", hh));
		}
		for (name, value) in params {
			node_inputs.push(Some(value));
			uses.push(Use::Param(name.to_owned(), ParamKind::Param));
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
