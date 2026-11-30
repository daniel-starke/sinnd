//! `RNN`, `GRU` and `LSTM` (interop §4.3): SiNND stores the weights as `[in, gates * hidden]` for
//! `x * weight` with the gates i, f, g, o (LSTM) and r, z, n (GRU) and two biases; ONNX wants
//! `W: [1, gates * hidden, in]` and `R: [1, gates * hidden, hidden]` with the gates i, o, f, c and
//! z, r, h, one bias `B: [1, 2 * gates * hidden]`, and a direction axis on the states. The
//! exporter re-packs them with run-time ops (`Split`, `Concat`, `Transpose`, `Unsqueeze`), so
//! every weight mode works, and squeezes the direction axis off the outputs. The ops run with the
//! default `layout=0` (time first; onnxruntime implements no other), so `x` and `Y` are
//! transposed between `[N, T, ...]` and `[T, N, ...]`. The attributes come from `@onnx_attr`; the
//! inputs of `@onnx_inputs` are implemented here.

use super::emit::Emitted;
use super::lower::{GraphCx, Slot};
use super::mapping::Mapping;
use super::{Exporter, Lower};
use crate::onnx::{AttributeProto, DataType};
use sinnd::diag::Code;
use sinnd::graph::{Node, NodeKind, ValueId};
use sinnd::statics::ShapeValue;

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
		let sizes = self.int64_vector(&vec![hidden; order.len()]);
		let parts: Vec<String> =
			(0..order.len()).map(|i| self.fresh(&format!("{base}~gate{i}"))).collect();
		let attrs = vec![AttributeProto::int("axis", axis)];
		let split = self.fresh_node(&format!("{base}~split"));
		self.push_node(
			"Split",
			"",
			split,
			vec![value.name.clone(), sizes.name],
			parts.clone(),
			attrs,
		);
		let inputs = order.iter().filter_map(|&gate| parts.get(gate).cloned()).collect();
		let attrs = vec![AttributeProto::int("axis", axis)];
		self.helper(
			"Concat",
			&format!("{base}~gates"),
			inputs,
			attrs,
			value.dtype,
			value.shape.clone(),
		)
	}

	/// `[in, gates * hidden]` → `[1, gates * hidden, in]` in ONNX gate order.
	fn weight(&mut self, value: &Emitted, hidden: i64, op: &str, base: &str) -> Emitted {
		let ordered = self.reorder(value, 1, hidden, op, base);
		let attrs = vec![AttributeProto::ints("perm", vec![1, 0])];
		let shape = ShapeValue::unknown();
		let transposed = self.helper(
			"Transpose",
			&format!("{base}~transposed"),
			vec![ordered.name],
			attrs,
			value.dtype,
			shape.clone(),
		);
		self.unsqueeze(&transposed, 0, base)
	}

	/// `[N, T, I]` ↔ `[T, N, I]`.
	fn swap_batch_and_time(&mut self, value: &Emitted, base: &str) -> Emitted {
		let attrs = vec![AttributeProto::ints("perm", vec![1, 0, 2])];
		let inputs = vec![value.name.clone()];
		self.helper(
			"Transpose",
			&format!("{base}~time_first"),
			inputs,
			attrs,
			value.dtype,
			ShapeValue::unknown(),
		)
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
		let Mapping::Operator { op_type, domain } = self.mapping(&unit, *definition, node.span)?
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
		let input =
			|name: &str| node.inputs.iter().find(|input| input.name == name).and_then(|i| i.value);
		let param =
			|name: &str| params.iter().find(|(param, _)| param == name).map(|(_, value)| *value);
		let id = cx.id(&node.id);
		let x = self.emitted(cx, input("x"), node)?;
		let x = x.map(|x| self.swap_batch_and_time(&x, &format!("{id}/x")));
		let weight_ih = self.emitted(cx, param("weight_ih"), node)?;
		let weight_hh = self.emitted(cx, param("weight_hh"), node)?;
		let (Some(x), Some(weight_ih), Some(weight_hh)) = (x, weight_ih, weight_hh) else {
			return Err(self.error(
				Code::ExportUnsupported,
				node.span,
				"the recurrent op lacks inputs",
			));
		};
		let w = self.weight(&weight_ih, hidden, op, &format!("{id}/W"));
		let r = self.weight(&weight_hh, hidden, op, &format!("{id}/R"));
		let bias_ih = self.emitted(cx, param("bias_ih"), node)?;
		let bias_hh = self.emitted(cx, param("bias_hh"), node)?;
		let b = match (bias_ih, bias_hh) {
			(Some(bias_ih), Some(bias_hh)) => {
				let base = format!("{id}/B");
				let ih = self.reorder(&bias_ih, 0, hidden, op, &format!("{base}_ih"));
				let hh = self.reorder(&bias_hh, 0, hidden, op, &format!("{base}_hh"));
				let attrs = vec![AttributeProto::int("axis", 0)];
				let both = self.helper(
					"Concat",
					&format!("{base}~both"),
					vec![ih.name, hh.name],
					attrs,
					ih.dtype,
					ShapeValue::unknown(),
				);
				Some(self.unsqueeze(&both, 0, &base))
			}
			_ => None,
		};
		let mut states = Vec::new();
		for name in ["h0", "c0"] {
			if op != "LSTM" && name == "c0" {
				continue;
			}
			// the initial states are `[directions, N, hidden]`
			let state = self.emitted(cx, input(name), node)?;
			states.push(state.map(|state| self.unsqueeze(&state, 0, &format!("{id}/{name}"))));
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
			let axes = self.int64_vector(&[if index == 0 { 1 } else { 0 }]);
			let squeezed = match index {
				0 => self.fresh(&format!("{output}~time_first")),
				_ => output.clone(),
			};
			let squeeze = self.fresh_node(&format!("{output}~squeeze"));
			self.push_node(
				"Squeeze",
				"",
				squeeze,
				vec![raw, axes.name],
				vec![squeezed.clone()],
				Vec::new(),
			);
			if index == 0 {
				let attrs = vec![AttributeProto::ints("perm", vec![1, 0, 2])];
				let transpose = self.fresh_node(&format!("{output}~transpose"));
				self.push_node(
					"Transpose",
					"",
					transpose,
					vec![squeezed],
					vec![output.clone()],
					attrs,
				);
			}
			emitted.push(Emitted { name: output, dtype, shape });
		}
		for (&value, emitted) in node.outputs.iter().zip(emitted) {
			cx.slots.insert(value, Slot::Value(emitted));
		}
		Ok(())
	}
}
