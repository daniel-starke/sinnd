//! `RNN`, `GRU` and `LSTM` (interop §4.3): SiNND stores the weights as `[in, gates * hidden]` for
//! `x * weight` with the gates i, f, g, o (LSTM) and r, z, n (GRU) and two biases; ONNX wants
//! `W: [1, gates * hidden, in]` and `R: [1, gates * hidden, hidden]` with the gates i, o, f, c and
//! z, r, h, one bias `B: [1, 2 * gates * hidden]`, and a direction axis on the states. The
//! exporter re-packs them with run-time ops (`Split`, `Concat`, `Transpose`, `Unsqueeze`), so
//! every weight mode works, and squeezes the direction axis off the outputs. With
//! `direction=:bidirectional` the packed weights of both directions are concatenated along that
//! axis, the initial states `[N, 2 * hidden]` are split into the two directions, and the two
//! directions of the outputs are concatenated along the last dim. The ops run with the default `layout=0` (time first; onnxruntime
//! implements no other), so `x` and `Y` are transposed between `[N, T, ...]` and `[T, N, ...]`.
//! The attributes come from `@onnx_attr`; the inputs of `@onnx_inputs` are implemented here.

use super::emit::Emitted;
use super::lower::{GraphCx, Slot};
use super::mapping::Mapping;
use super::{Exporter, Lower};
use crate::onnx::{AttributeProto, DataType};
use sinnd::diag::Code;
use sinnd::graph::{Node, NodeKind, ValueId};
use sinnd::statics::{ShapeValue, Value};

/// The SiNND gate of each ONNX gate position.
fn gate_order(op: &str) -> &'static [usize] {
	match op {
		// ONNX i, o, f, c from SiNND i, f, g, o
		"LSTM" => &[0, 3, 1, 2],
		// ONNX z, r, h from SiNND r, z, n
		"GRU" => &[1, 0, 2],
		_ => &[0],
	}
}

impl Exporter<'_> {
	fn emitted(
		&mut self,
		cx: &mut GraphCx,
		value: Option<ValueId>,
		node: &Node,
	) -> Lower<Option<Emitted>> {
		let Some(value) = value else { return Ok(None) };
		let dtype = self.options.real_type;
		let emitted = self.materialize(cx, value, Some(dtype), node.span)?;
		let quiet = cx.quiet(&emitted);
		Ok(Some(self.cast(&emitted, dtype, &node.id, quiet, node.span)))
	}

	/// `Split` of `value` along `axis` into parts of the sizes `sizes`, named `{base}~{part}{i}`.
	fn split(
		&mut self,
		value: &Emitted,
		axis: i64,
		sizes: &[i64],
		base: &str,
		part: &str,
	) -> Vec<Emitted> {
		let count = sizes.len();
		let sizes = self.int64_vector(sizes);
		let parts: Vec<String> =
			(0..count).map(|i| self.fresh(&format!("{base}~{part}{i}"))).collect();
		let attrs = vec![AttributeProto::int("axis", axis)];
		let split = self.fresh_node(&format!("{base}~split"));
		let inputs = vec![value.name.clone(), sizes.name];
		self.push_node("Split", "", split, inputs, parts.clone(), attrs);
		let emitted = |name| Emitted { name, dtype: value.dtype, shape: ShapeValue::unknown() };
		parts.into_iter().map(emitted).collect()
	}

	/// `Concat` of `values` along `axis`; a single value stays as it is.
	fn concat(&mut self, values: Vec<Emitted>, axis: i64, name: &str) -> Emitted {
		if let [single] = values.as_slice() {
			return single.clone();
		}
		let dtype = values.first().map_or(self.options.real_type, |value| value.dtype);
		let inputs = values.into_iter().map(|value| value.name).collect();
		let attrs = vec![AttributeProto::int("axis", axis)];
		self.helper("Concat", name, inputs, attrs, dtype, ShapeValue::unknown())
	}

	/// Reorders the gate blocks of `value` along `axis` into the ONNX order.
	fn reorder(
		&mut self,
		value: &Emitted,
		axis: i64,
		hidden: i64,
		op: &str,
		base: &str,
	) -> Emitted {
		let order = gate_order(op);
		if order.len() == 1 {
			return value.clone();
		}
		let parts = self.split(value, axis, &vec![hidden; order.len()], base, "gate");
		let ordered = order.iter().filter_map(|&gate| parts.get(gate).cloned()).collect();
		self.concat(ordered, axis, &format!("{base}~gates"))
	}

	/// `[in, gates * hidden]` → `[1, gates * hidden, in]` in ONNX gate order.
	fn weight(&mut self, value: &Emitted, hidden: i64, op: &str, base: &str) -> Emitted {
		let ordered = self.reorder(value, 1, hidden, op, base);
		let transposed = self.transpose(&ordered, &[1, 0], &format!("{base}~transposed"));
		self.unsqueeze(&transposed, 0, base)
	}

	/// The biases `[gates * hidden]` of one direction → `[1, 2 * gates * hidden]`.
	fn bias(&mut self, ih: &Emitted, hh: &Emitted, hidden: i64, op: &str, base: &str) -> Emitted {
		let ih = self.reorder(ih, 0, hidden, op, &format!("{base}_ih"));
		let hh = self.reorder(hh, 0, hidden, op, &format!("{base}_hh"));
		let both = self.concat(vec![ih, hh], 0, &format!("{base}~both"));
		self.unsqueeze(&both, 0, base)
	}

	fn transpose(&mut self, value: &Emitted, perm: &[i64], name: &str) -> Emitted {
		let attrs = vec![AttributeProto::ints("perm", perm.to_vec())];
		let inputs = vec![value.name.clone()];
		self.helper("Transpose", name, inputs, attrs, value.dtype, ShapeValue::unknown())
	}

	fn unsqueeze(&mut self, value: &Emitted, axis: i64, base: &str) -> Emitted {
		let axes = self.int64_vector(&[axis]);
		let inputs = vec![value.name.clone(), axes.name];
		self.helper(
			"Unsqueeze",
			&format!("{base}~unsqueezed"),
			inputs,
			Vec::new(),
			value.dtype,
			ShapeValue::unknown(),
		)
	}

	pub fn lower_recurrent(&mut self, cx: &mut GraphCx, node: &Node, op: &str) -> Lower<()> {
		let NodeKind::Op { definition, hparams, params, .. } = &node.kind else { return Ok(()) };
		let unit = cx.unit.clone();
		let names = Self::call_names(node);
		let Mapping::Operator { op_type, domain } =
			self.mapping(&unit, *definition, &names, node.span)?
		else {
			return Ok(());
		};
		let hidden =
			hparams.iter().find(|(name, _)| name == "hidden").and_then(|(_, v)| v.concrete_int());
		let Some(hidden) = hidden else {
			return Err(self.error(
				Code::ExportNeedsConcrete,
				node.span,
				"`hidden` needs a concrete value",
			));
		};
		let bidirectional = hparams.iter().any(|(name, value)| {
			name == "direction" && *value == Value::Symbol("bidirectional".to_owned())
		});
		let suffixes: &[&str] = if bidirectional { &["", "_reverse"] } else { &[""] };
		let input =
			|name: &str| node.inputs.iter().find(|input| input.name == name).and_then(|i| i.value);
		let param =
			|name: &str| params.iter().find(|(param, _)| param == name).map(|(_, value)| *value);
		let id = cx.id(&node.id);
		let x = self.emitted(cx, input("x"), node)?;
		let x = x.map(|x| self.transpose(&x, &[1, 0, 2], &format!("{id}/x~time_first")));
		let (mut ws, mut rs, mut bs) = (Vec::new(), Vec::new(), Vec::new());
		for suffix in suffixes {
			let weight_ih = self.emitted(cx, param(&format!("weight_ih{suffix}")), node)?;
			let weight_hh = self.emitted(cx, param(&format!("weight_hh{suffix}")), node)?;
			if let (Some(weight_ih), Some(weight_hh)) = (weight_ih, weight_hh) {
				ws.push(self.weight(&weight_ih, hidden, op, &format!("{id}/W{suffix}")));
				rs.push(self.weight(&weight_hh, hidden, op, &format!("{id}/R{suffix}")));
			}
			let bias_ih = self.emitted(cx, param(&format!("bias_ih{suffix}")), node)?;
			let bias_hh = self.emitted(cx, param(&format!("bias_hh{suffix}")), node)?;
			if let (Some(bias_ih), Some(bias_hh)) = (bias_ih, bias_hh) {
				bs.push(self.bias(&bias_ih, &bias_hh, hidden, op, &format!("{id}/B{suffix}")));
			}
		}
		let Some(x) = x.filter(|_| ws.len() == suffixes.len()) else {
			return Err(self.error(
				Code::ExportUnsupported,
				node.span,
				"the recurrent op lacks inputs",
			));
		};
		let w = self.concat(ws, 0, &format!("{id}/W~directions"));
		let r = self.concat(rs, 0, &format!("{id}/R~directions"));
		let b = (!bs.is_empty()).then(|| self.concat(bs, 0, &format!("{id}/B~directions")));
		let mut states = Vec::new();
		for name in ["h0", "c0"] {
			if op != "LSTM" && name == "c0" {
				continue;
			}
			// the initial states are `[directions, N, hidden]`
			let base = format!("{id}/{name}");
			let Some(state) = self.emitted(cx, input(name), node)? else {
				states.push(None);
				continue;
			};
			let parts = match bidirectional {
				true => self.split(&state, 1, &[hidden, hidden], &base, "direction"),
				false => vec![state],
			};
			let parts = parts.iter().map(|part| self.unsqueeze(part, 0, &base)).collect();
			states.push(Some(self.concat(parts, 0, &format!("{base}~directions"))));
		}
		let mut inputs = vec![
			x.name.clone(),
			w.name,
			r.name,
			b.map(|b| b.name).unwrap_or_default(),
			String::new(),
		];
		inputs.extend(states.into_iter().map(|state| state.map(|s| s.name).unwrap_or_default()));
		let attributes = self.attributes(&unit, node, &[], DataType::INT64)?;
		let outputs: Vec<(String, ShapeValue)> = node
			.outputs
			.iter()
			.map(|&value| {
				let shape = cx
					.graph
					.value(value)
					.map_or_else(ShapeValue::unknown, |info| info.shape.clone());
				let name =
					cx.graph.value(value).map_or("~value", |info| info.name.as_str()).to_owned();
				let name = cx.names.get(&value).cloned().unwrap_or_else(|| cx.id(&name));
				(self.fresh(&name), shape)
			})
			.collect();
		// Y is `[T, directions, N, hidden]`, Y_h and Y_c `[directions, N, hidden]`
		let raw: Vec<String> =
			outputs.iter().map(|(name, _)| self.fresh(&format!("{name}~directions"))).collect();
		let name = self.fresh_node(&id);
		self.push_node(&op_type, &domain, name, inputs, raw.clone(), attributes);
		let dtype = self.options.real_type;
		let mut emitted = Vec::with_capacity(outputs.len());
		for (index, ((output, shape), raw)) in outputs.into_iter().zip(raw).enumerate() {
			let direction_axis = if index == 0 { 1 } else { 0 };
			let raw = match bidirectional {
				true => {
					let raw = Emitted { name: raw, dtype, shape: ShapeValue::unknown() };
					let parts = self.split(&raw, direction_axis, &[1, 1], &output, "direction");
					self.concat(parts, direction_axis + 2, &format!("{output}~joined")).name
				}
				false => raw,
			};
			let axes = self.int64_vector(&[direction_axis]);
			let squeezed = match index {
				0 => self.fresh(&format!("{output}~time_first")),
				_ => output.clone(),
			};
			let squeeze = self.fresh_node(&format!("{output}~squeeze"));
			let inputs = vec![raw, axes.name];
			self.push_node("Squeeze", "", squeeze, inputs, vec![squeezed.clone()], Vec::new());
			if index == 0 {
				let attrs = vec![AttributeProto::ints("perm", vec![1, 0, 2])];
				let transpose = self.fresh_node(&format!("{output}~transpose"));
				let inputs = vec![squeezed];
				self.push_node("Transpose", "", transpose, inputs, vec![output.clone()], attrs);
			}
			emitted.push(Emitted { name: output, dtype, shape });
		}
		for (&value, emitted) in node.outputs.iter().zip(emitted) {
			cx.slots.insert(value, Slot::Value(emitted));
		}
		Ok(())
	}
}
