//! Emission of ONNX nodes into the graph bodies under construction: unique names, constants,
//! casts and the typed emission of an operator (interop §2.3): the inputs that must agree are
//! cast to their joined type, static scalars take the type of their partners, and fixed inputs
//! (indices, conditions) get their type.

use super::lower::{GraphCx, Slot};
use super::types::{self, Rule, Whole};
use super::weights::{self, Values, is_float, is_integer};
use super::{Exporter, Lower};
use crate::import::tensor::Elements;
use crate::onnx::{
	AttributeProto, DataType, GraphProto, NodeProto, StringStringEntryProto, TensorProto,
	ValueInfoProto,
};
use sinnd::diag::Code;
use sinnd::graph::ValueId;
use sinnd::source::Span;
use sinnd::statics::{FloatValue, Int, ShapeValue, Value};
use std::collections::{BTreeMap, BTreeSet};

/// An ONNX value: its name, element type and the SiNND shape it has.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Emitted {
	pub name: String,
	pub dtype: DataType,
	pub shape: ShapeValue,
}

impl Emitted {
	pub fn scalar(name: String, dtype: DataType) -> Emitted {
		Emitted { name, dtype, shape: ShapeValue::Ranked(Vec::new()) }
	}
}

/// A graph body under construction.
#[derive(Debug, Default)]
pub(crate) struct Body {
	pub nodes: Vec<NodeProto>,
	/// Values produced in this body: by its nodes or as its inputs.
	pub produced: BTreeSet<String>,
	/// Helper values computed in this body, by key; visible in nested bodies too.
	pub cache: BTreeMap<String, Emitted>,
	/// The types of values of this body that a consumer cannot infer (interop §3.3), by name.
	pub declared: BTreeMap<String, ValueInfoProto>,
}

impl Body {
	/// The `value_info` of the graph: the declared types of values other than its `outputs`,
	/// which have theirs.
	pub fn value_info(&mut self, outputs: &[ValueInfoProto]) -> Vec<ValueInfoProto> {
		let mut declared = std::mem::take(&mut self.declared);
		declared.retain(|name, _| !outputs.iter().any(|output| output.name == *name));
		declared.into_values().collect()
	}
}

/// What the nodes of the IR node being lowered carry (interop §3.5).
#[derive(Debug, Clone, Default)]
pub(crate) struct NodeMeta {
	pub doc: String,
	pub metadata: Vec<StringStringEntryProto>,
}

/// Most values of a constant whose node is shared by equal constants.
const MAX_CACHED_CONSTANT: usize = 64;

impl Exporter<'_> {
	// --- names ---

	/// Returns `base`, or `base~2`, `base~3`, ... if taken; marks the name as used.
	pub fn fresh(&mut self, base: &str) -> String {
		if self.used_names.insert(base.to_owned()) {
			return base.to_owned();
		}
		let mut count = 2u64;
		loop {
			let name = format!("{base}~{count}");
			if self.used_names.insert(name.clone()) {
				return name;
			}
			count += 1;
		}
	}

	/// Like [`Exporter::fresh`] for node names, which ONNX keeps apart from value names.
	pub fn fresh_node(&mut self, base: &str) -> String {
		if self.used_node_names.insert(base.to_owned()) {
			return base.to_owned();
		}
		let mut count = 2u64;
		loop {
			let name = format!("{base}~{count}");
			if self.used_node_names.insert(name.clone()) {
				return name;
			}
			count += 1;
		}
	}

	// --- bodies ---

	pub fn push_body(&mut self, body: Body) {
		self.bodies.push(body);
	}

	pub fn pop_body(&mut self) -> Body {
		let body = self.bodies.pop().unwrap_or_default();
		// tensors of the closed body cannot be the run-time source of a dim outside it
		let depth = self.bodies.len();
		self.dim_sources.retain(|_, source| source.depth <= depth);
		body
	}

	fn cached(&self, key: &str) -> Option<Emitted> {
		self.bodies.iter().rev().find_map(|body| body.cache.get(key).cloned())
	}

	fn cache(&mut self, key: String, value: &Emitted) {
		if let Some(body) = self.bodies.last_mut() {
			body.cache.insert(key, value.clone());
		}
	}

	/// Marks a value as an input of the current body.
	pub fn body_input(&mut self, name: &str) {
		if let Some(body) = self.bodies.last_mut() {
			body.produced.insert(name.to_owned());
		}
	}

	pub fn produced_here(&self, name: &str) -> bool {
		self.bodies.last().is_some_and(|body| body.produced.contains(name))
	}

	/// Adds a node to the current body with the doc string and metadata of the IR node.
	pub fn push_node(
		&mut self,
		op_type: &str,
		domain: &str,
		name: String,
		inputs: Vec<String>,
		outputs: Vec<String>,
		attribute: Vec<AttributeProto>,
	) {
		let mut inputs = inputs;
		while inputs.last().is_some_and(String::is_empty) {
			inputs.pop();
		}
		let node = NodeProto {
			input: inputs,
			output: outputs,
			name,
			op_type: op_type.to_owned(),
			attribute,
			doc_string: self.meta.doc.clone(),
			domain: domain.to_owned(),
			metadata_props: self.meta.metadata.clone(),
			..NodeProto::default()
		};
		if let Some(body) = self.bodies.last_mut() {
			body.produced.extend(node.output.iter().cloned());
			body.nodes.push(node);
		}
	}

	/// Adds a helper node of the default domain with one output named after `base`.
	pub fn helper(
		&mut self,
		op_type: &str,
		base: &str,
		inputs: Vec<String>,
		attribute: Vec<AttributeProto>,
		dtype: DataType,
		shape: ShapeValue,
	) -> Emitted {
		let name = self.fresh(base);
		let saved = std::mem::take(&mut self.meta);
		self.push_node(op_type, "", name.clone(), inputs, vec![name.clone()], attribute);
		self.meta = saved;
		Emitted { name, dtype, shape }
	}

	// --- constants ---

	/// A `Constant` node of `tensor`; equal small constants share one node per body.
	pub fn constant(&mut self, tensor: TensorProto, shape: ShapeValue) -> Emitted {
		let small = tensor.raw_data.len() <= MAX_CACHED_CONSTANT * 8;
		let key = format!("const:{}:{:?}:{:?}", tensor.data_type.0, tensor.dims, tensor.raw_data);
		if small && let Some(found) = self.cached(&key) {
			return found;
		}
		let dtype = tensor.data_type;
		let emitted = self.helper(
			"Constant",
			"~const",
			Vec::new(),
			vec![AttributeProto::tensor("value", tensor)],
			dtype,
			shape,
		);
		if small {
			self.cache(key, &emitted);
		}
		emitted
	}

	pub fn int64_vector(&mut self, values: &[i64]) -> Emitted {
		let length = values.len() as i64;
		let tensor = weights::tensor(DataType::INT64, vec![length], &Values::Int(values.to_vec()));
		self.constant(tensor, ShapeValue::Ranked(vec![Int::Concrete(length)]))
	}

	pub fn int64_scalar(&mut self, value: i64) -> Emitted {
		let tensor = weights::tensor(DataType::INT64, Vec::new(), &Values::Int(vec![value]));
		self.constant(tensor, ShapeValue::Ranked(Vec::new()))
	}

	/// A scalar constant of a static value in `dtype`; symbolic ints become run-time values.
	pub fn static_scalar(&mut self, value: &Value, dtype: DataType, span: Span) -> Lower<Emitted> {
		let values = match value {
			Value::Int(Int::Concrete(int)) => Values::Int(vec![*int]),
			Value::Int(int) => {
				let scalar = self.dim_scalar(int, span)?;
				return Ok(self.convert(&scalar, dtype));
			}
			Value::Float(FloatValue::Concrete(float)) => Values::Float(vec![*float]),
			Value::Float(FloatValue::Symbolic(expr)) => {
				return self.float_scalar(expr, dtype, span);
			}
			Value::Bool(Some(flag)) => Values::Bool(vec![*flag]),
			other => {
				return Err(self.error(
					Code::ExportNeedsConcrete,
					span,
					format!("the static value `{other}` is not known before run time"),
				));
			}
		};
		let tensor = weights::tensor(dtype, Vec::new(), &values);
		Ok(self.constant(tensor, ShapeValue::Ranked(Vec::new())))
	}

	// --- casts ---

	/// Casts without warning: for constants and helper values.
	pub fn convert(&mut self, value: &Emitted, dtype: DataType) -> Emitted {
		if value.dtype == dtype {
			return value.clone();
		}
		let key = format!("cast:{}:{}", value.name, dtype.0);
		if let Some(found) = self.cached(&key) {
			return found;
		}
		let base = format!("{}~cast", value.name);
		let attrs = vec![AttributeProto::int("to", i64::from(dtype.0))];
		let cast =
			self.helper("Cast", &base, vec![value.name.clone()], attrs, dtype, value.shape.clone());
		self.cache(key, &cast);
		cast
	}

	/// Casts a value of the model, with a warning unless `silent` (interop §2.3, §6).
	pub fn cast(
		&mut self,
		value: &Emitted,
		dtype: DataType,
		op_type: &str,
		silent: bool,
		span: Span,
	) -> Emitted {
		if value.dtype == dtype {
			return value.clone();
		}
		if !silent {
			let from = value.dtype.name().unwrap_or("?");
			let to = dtype.name().unwrap_or("?");
			self.warn(
				Code::CastInserted,
				span,
				format!("`{op_type}` needs `{to}` here; casting `{}` from `{from}`", value.name),
			);
		}
		self.convert(value, dtype)
	}

	/// An `Identity` of `value` named `name`.
	pub fn identity_named(&mut self, value: &Emitted, name: String) -> Emitted {
		self.used_names.insert(name.clone());
		let saved = std::mem::take(&mut self.meta);
		self.push_node(
			"Identity",
			"",
			name.clone(),
			vec![value.name.clone()],
			vec![name.clone()],
			Vec::new(),
		);
		self.meta = saved;
		Emitted { name, dtype: value.dtype, shape: value.shape.clone() }
	}

	/// Returns `true` if a cast of `value` to `dtype` only changes how whole numbers are stored,
	/// as the model means it (interop §2.3): a rounded float to an index, an integer position to a
	/// float.
	fn converts_whole(&self, value: &Emitted, dtype: DataType, index: bool) -> bool {
		self.whole.get(&value.name) == Some(&Whole::Convertible)
			&& match is_float(value.dtype) {
				true => index && dtype == DataType::INT64,
				false => is_integer(value.dtype) && is_float(dtype),
			}
	}

	/// What is known about the first output of an operator from its inputs.
	fn whole_output(
		&self,
		op_type: &str,
		inputs: &[Option<Slot>],
		attribute: &[AttributeProto],
	) -> Option<Whole> {
		if matches!(op_type, "Constant" | "ConstantOfShape") {
			let value = attribute.iter().find(|a| a.name == "value")?.t.as_ref()?;
			return match crate::import::tensor::read(value)?.elements {
				Elements::Int(_) => true,
				Elements::Float(values) => values.iter().all(|value| value.fract() == 0.0),
				Elements::Bool(_) => false,
			}
			.then_some(Whole::Number);
		}
		let needed = types::whole_inputs(op_type, inputs.len())?;
		if needed.is_empty() {
			return Some(Whole::Convertible);
		}
		let mut result = Whole::Number;
		for index in needed {
			result = result.max(match inputs.get(index)?.as_ref()? {
				Slot::Value(value) => match self.whole.get(&value.name) {
					Some(&whole) => whole,
					None if is_integer(value.dtype) => Whole::Number,
					None => return None,
				},
				Slot::Const(Value::Int(_)) => Whole::Number,
				Slot::Const(Value::Float(FloatValue::Concrete(float))) if float.fract() == 0.0 => {
					Whole::Number
				}
				Slot::Const(_) => return None,
			});
		}
		Some(result)
	}

	// --- typed emission ---

	/// The value of an IR value: emitted, or a static scalar made a constant of `dtype` (the
	/// real type for a float, `int64` for an int, `bool` for a bool if `dtype` is `None`).
	pub fn materialize(
		&mut self,
		cx: &mut GraphCx,
		value: ValueId,
		dtype: Option<DataType>,
		span: Span,
	) -> Lower<Emitted> {
		match cx.slots.get(&value).cloned() {
			Some(Slot::Value(emitted)) => Ok(emitted),
			Some(Slot::Const(constant)) => {
				let dtype = dtype.unwrap_or_else(|| self.default_dtype(&constant));
				self.static_scalar(&constant, dtype, span)
			}
			None => {
				let name = cx.graph.value(value).map_or("?", |info| info.name.as_str()).to_owned();
				Err(self.error(
					Code::ExportUnsupported,
					span,
					format!("the value `{name}` is used before it is computed"),
				))
			}
		}
	}

	/// The type of a static value made a tensor without other information (interop §2.2).
	pub fn default_dtype(&self, value: &Value) -> DataType {
		match value {
			Value::Int(_) => DataType::INT64,
			Value::Bool(_) => DataType::BOOL,
			_ => self.options.real_type,
		}
	}

	/// Emits an operator of the default domain (or `domain`) with typed inputs (interop §2.3);
	/// `None` inputs are empty. Returns the outputs, named `outputs`, with the shapes `shapes`.
	#[allow(clippy::too_many_arguments)]
	pub fn typed_node(
		&mut self,
		cx: &mut GraphCx,
		op_type: &str,
		domain: &str,
		name: String,
		inputs: Vec<Option<Slot>>,
		attribute: Vec<AttributeProto>,
		outputs: Vec<(String, ShapeValue)>,
		span: Span,
	) -> Lower<Vec<Emitted>> {
		let rule = if domain.is_empty() { types::rule(op_type) } else { Rule::Data };
		let real = self.options.real_type;
		let group = types::agreeing(op_type, rule, inputs.len());
		let mut known = Vec::new();
		let mut fractional = false;
		for &index in &group {
			match inputs.get(index) {
				Some(Some(Slot::Value(emitted))) => known.push(emitted.dtype),
				Some(Some(Slot::Const(Value::Float(FloatValue::Concrete(float))))) => {
					fractional |= float.fract() != 0.0
				}
				Some(Some(Slot::Const(Value::Float(_)))) => fractional = true,
				_ => {}
			}
		}
		let mut joined = types::join(rule, &known, real);
		// a static float that is no integer cannot take an integer partner type
		if fractional && !is_float(joined) {
			joined = real;
		}
		// constants with only constant partners keep their own kind: floats if any is a float,
		// else ints if any is an int (interop §2.3)
		if known.is_empty() && rule != Rule::Float && rule != Rule::Logical {
			let constant = group
				.iter()
				.filter_map(|&index| match inputs.get(index) {
					Some(Some(Slot::Const(value))) => Some(value),
					_ => None,
				})
				.min_by_key(|value| match value {
					Value::Bool(_) => 2,
					Value::Int(_) => 1,
					_ => 0,
				});
			if let Some(constant) = constant {
				joined = self.default_dtype(constant);
				if rule == Rule::Numeric && joined == DataType::BOOL {
					joined = real;
				}
			}
		}
		if rule == Rule::Reduce && joined == DataType::BOOL {
			// interop §2.3: boolean reductions run on integers
			joined = DataType::INT64;
		}
		let whole = match domain.is_empty() {
			true => self.whole_output(op_type, &inputs, &attribute),
			false => None,
		};
		let mut names = Vec::with_capacity(inputs.len());
		let mut reduced_bool = false;
		for (index, input) in inputs.into_iter().enumerate() {
			let fixed = types::fixed_input(op_type, index).filter(|_| domain.is_empty());
			let in_group = group.contains(&index);
			let name = match input {
				None => String::new(),
				Some(Slot::Const(constant)) => {
					let dtype = fixed.unwrap_or(joined);
					self.static_scalar(&constant, dtype, span)?.name
				}
				Some(Slot::Value(emitted)) => {
					let target = match fixed {
						Some(fixed) => Some(fixed),
						None if in_group => Some(joined),
						None => None,
					};
					let value = match target {
						Some(target) if target != emitted.dtype => {
							reduced_bool |= rule == Rule::Reduce && emitted.dtype == DataType::BOOL;
							// interop §2.3: boolean reductions run on integers by design
							let quiet = cx.quiet(&emitted)
								|| reduced_bool
								|| self.converts_whole(&emitted, target, fixed.is_some());
							self.cast(&emitted, target, op_type, quiet, span)
						}
						_ => emitted,
					};
					if domain.is_empty() && types::needs_declared_shape(op_type, index) {
						self.declare_type(&value);
					}
					value.name
				}
			};
			names.push(name);
		}
		let dtype = match rule {
			Rule::Constant => constant_dtype(&attribute).unwrap_or(real),
			_ => types::output(rule, joined),
		};
		let output_names: Vec<String> = outputs.iter().map(|(name, _)| name.clone()).collect();
		if let Some(whole) = whole {
			let outputs = output_names.iter().map(|name| (name.clone(), whole));
			self.whole.extend(outputs);
		}
		if reduced_bool {
			// reduce under helper names, then cast back to `bool` under the output names
			let reduced: Vec<String> =
				output_names.iter().map(|n| self.fresh(&format!("{n}~reduced"))).collect();
			self.push_node(op_type, domain, name, names, reduced.clone(), attribute);
			let mut emitted = Vec::with_capacity(outputs.len());
			for ((output, shape), reduced) in outputs.into_iter().zip(reduced) {
				let attrs = vec![AttributeProto::int("to", i64::from(DataType::BOOL.0))];
				let cast_name = self.fresh_node(&format!("{output}~cast"));
				self.push_node("Cast", "", cast_name, vec![reduced], vec![output.clone()], attrs);
				emitted.push(Emitted { name: output, dtype: DataType::BOOL, shape });
			}
			return Ok(emitted);
		}
		self.push_node(op_type, domain, name, names, output_names, attribute);
		Ok(outputs
			.into_iter()
			.enumerate()
			.map(|(index, (name, shape))| {
				let fixed = types::fixed_output(op_type, index).filter(|_| domain.is_empty());
				Emitted { name, dtype: fixed.unwrap_or(dtype), shape }
			})
			.collect())
	}

	/// A `ValueInfoProto` of an emitted value.
	pub fn value_info(&self, value: &Emitted) -> ValueInfoProto {
		ValueInfoProto::tensor(&value.name, value.dtype, self.shape_proto(&value.shape))
	}

	/// Writes the type of a value to the `value_info` of the body whose node computes it (interop
	/// §3.3); graph inputs and initializers have their type already.
	fn declare_type(&mut self, value: &Emitted) {
		let info = self.value_info(value);
		let computes = |body: &&mut Body| {
			body.nodes.iter().rev().any(|node| node.output.contains(&value.name))
		};
		if let Some(body) = self.bodies.iter_mut().rev().find(computes) {
			body.declared.insert(value.name.clone(), info);
		}
	}

	/// Closes the current body as a subgraph with the outputs `outputs`: values produced outside
	/// it, and repeated ones, pass through an `Identity` (interop §3.2).
	pub fn finish_body(
		&mut self,
		name: String,
		inputs: Vec<Emitted>,
		outputs: Vec<Emitted>,
	) -> GraphProto {
		let mut written: BTreeSet<String> = BTreeSet::new();
		let mut infos = Vec::with_capacity(outputs.len());
		for output in outputs {
			let local =
				self.produced_here(&output.name) && !inputs.iter().any(|i| i.name == output.name);
			let output = if !local || written.contains(&output.name) {
				let target = self.fresh(&format!("{}~out", output.name));
				self.identity_named(&output, target)
			} else {
				output
			};
			written.insert(output.name.clone());
			infos.push(self.value_info(&output));
		}
		let input = inputs.iter().map(|input| self.value_info(input)).collect();
		let mut body = self.pop_body();
		let value_info = body.value_info(&infos);
		GraphProto {
			node: body.nodes,
			name,
			input,
			output: infos,
			value_info,
			..GraphProto::default()
		}
	}
}

/// The element type of the `value` attribute of `Constant`/`ConstantOfShape`.
fn constant_dtype(attribute: &[AttributeProto]) -> Option<DataType> {
	attribute.iter().find(|a| a.name == "value").and_then(|a| a.t.as_ref()).map(|t| t.data_type)
}
