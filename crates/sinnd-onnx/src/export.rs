//! SiNND → ONNX export (interop §2–§4, §6) from the elaborated graph IR of a model.
//!
//! Nodes are lowered in body order into the main `GraphProto`; layers are inlined (or become
//! model-local functions with [`ExportOptions::functions`]), `cond`, `scan` and `while` become
//! `If`, `Scan` and `Loop` with subgraphs. Ops map through their `@onnx` annotations
//! ([`mapping`]); std ops without a direct operator, or whose operator needs a newer opset, are
//! elaborated from their decomposition layers in `std/decomp/` and exported recursively
//! (interop §4.4). Element types follow the dtype policy of interop §2.3 ([`types`]); symbolic
//! dims needed as values become run-time `Shape`/`Gather` computations ([`dims`]).
//!
//! Names: graph inputs and outputs are the SiNND input and output names, parameters and state
//! their member paths (interop §3.6), every other value and every node its stable id (spec
//! §15.1, interop §3.5). Generated helper values (casts, constants, dims) contain a `~`, which no
//! stable id does.
//!
//! The first error ends the export; warnings (inserted casts, custom ops) do not.

mod dims;
mod emit;
mod functions;
mod lower;
mod mapping;
mod recurrent;
mod types;
mod weights;

use crate::checkpoint::{Checkpoint, CheckpointTensor, TensorBytes};
use crate::onnx::{
	DataType, GraphProto, ModelProto, OperatorSetIdProto, StringStringEntryProto, TensorProto,
	ValueInfoProto,
};
use emit::{Body, Emitted};
use lower::{GraphCx, Slot};
use sinnd::diag::{Code, Diagnostic, Diagnostics};
use sinnd::graph::{Graph, NodeKind, ValueId};
use sinnd::modules::{Program, StdModule};
use sinnd::semantics::Semantics;
use sinnd::source::{SourceMap, Span};
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

/// Lowest opset the annotations of the standard library describe (ReduceMean/Max/Min take their
/// axes as an input from opset 18 on).
pub const MIN_OPSET: i64 = 18;
/// Highest opset of ONNX 1.18.0.
pub const MAX_OPSET: i64 = 23;

/// Domain of model-local functions (interop §3.1).
pub const LOCAL_DOMAIN: &str = "sinnd.local";
/// Default domain of custom ops (interop §4.6).
pub const CUSTOM_DOMAIN: &str = "sinnd.custom";

/// Most bytes of an encoded model: protobuf messages cannot exceed 2 GiB.
pub const MAX_MODEL_BYTES: usize = (1 << 31) - 1;

/// Help of the 2 GiB errors.
const EXTERNAL_DATA_HELP: &str =
	"write the initializers to an external data file with `--external-data <file>`";

/// An exported model.
#[derive(Debug, Clone, PartialEq)]
pub struct Exported {
	pub model: ModelProto,
	/// The content of the external data file of [`ExportOptions::external_data`].
	pub external_data: Option<Vec<u8>>,
}

/// Where parameters come from (interop §3.4).
#[derive(Debug, Clone, PartialEq)]
pub enum Weights {
	/// Every `param` is a graph input.
	Inputs,
	/// Initializers filled with zeros.
	Zeros,
	/// Initializers with random data (`@init` hints, own PRNG).
	Random,
	/// Initializers from the tensors of a checkpoint file, by ONNX name.
	Checkpoint(Rc<Checkpoint>),
}

/// How symbolic dim expressions appear in `TensorShapeProto` (interop §3.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DimNames {
	/// Neither `dim_value` nor `dim_param`.
	Unnamed,
	/// A `dim_param` generated from the expression, such as `H_div_2`.
	Generated,
}

/// The export configuration (interop §2.3, §3).
#[derive(Debug, Clone, PartialEq)]
pub struct ExportOptions {
	/// Opset of the default domain, [`MIN_OPSET`] to [`MAX_OPSET`].
	pub opset: i64,
	pub weights: Weights,
	/// Seed of `Weights::Random`.
	pub seed: u64,
	/// Element types of model inputs by name; they win over `@dtype` (interop §2.3).
	pub dtypes: Vec<(String, DataType)>,
	/// Element type of parameters, state and float constants.
	pub real_type: DataType,
	/// Distinct layer instantiations become model-local functions instead of being inlined.
	pub functions: bool,
	/// Ops without ONNX mapping become custom-domain nodes; otherwise they are errors.
	pub custom_ops: bool,
	/// `Dropout` passes its input through instead of becoming a node.
	pub drop_dropout: bool,
	pub dim_names: DimNames,
	/// Initializers of at least 1 KiB are written to this external data file, relative to the
	/// directory of the model (interop §3.4).
	pub external_data: Option<String>,
}

impl Default for ExportOptions {
	fn default() -> Self {
		ExportOptions {
			opset: crate::onnx::DEFAULT_OPSET,
			weights: Weights::Inputs,
			seed: 0,
			dtypes: Vec::new(),
			real_type: DataType::FLOAT,
			functions: false,
			custom_ops: true,
			drop_dropout: false,
			dim_names: DimNames::Unnamed,
			external_data: None,
		}
	}
}

/// The IR version that goes with an opset (the ONNX release that introduced the opset).
pub fn ir_version(opset: i64) -> i64 {
	match opset {
		..=18 => 8,
		19 | 20 => 9,
		21 | 22 => 10,
		_ => crate::onnx::DEFAULT_IR_VERSION,
	}
}

/// Returns the element type called `name`: an ONNX name (`float`, `int64`, ...) or `float32`,
/// `float64`; `None` if unknown or not supported for tensors of the export.
pub fn dtype_from_name(name: &str) -> Option<DataType> {
	let dtype = match name {
		"float32" => DataType::FLOAT,
		"float64" => DataType::DOUBLE,
		_ => DataType::from_name(name)?,
	};
	weights::is_supported(dtype).then_some(dtype)
}

/// Returns `true` for the element types `--real-type` accepts.
pub fn is_real_type(dtype: DataType) -> bool {
	weights::is_float(dtype)
}

/// A program with its static semantics.
pub(crate) struct Unit {
	pub program: Program,
	pub semantics: Semantics,
}

/// An error was reported; the export stops.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Reported;

pub(crate) type Lower<T> = Result<T, Reported>;

/// Where the run-time value of a shape symbol comes from: an axis of a tensor (interop §3.3).
#[derive(Debug, Clone)]
pub(crate) struct DimSource {
	pub tensor: Emitted,
	/// Negative: counted from the end.
	pub axis: i64,
	/// The number of open bodies where the tensor was made; it is gone when that body closes.
	pub depth: usize,
}

/// The state of one export.
pub(crate) struct Exporter<'d> {
	pub options: &'d ExportOptions,
	pub diagnostics: &'d mut Diagnostics,
	pub map: &'d mut SourceMap,
	pub main: Rc<Unit>,
	/// The decomposition programs (interop §4.4), loaded on first use, by file.
	pub decompositions: BTreeMap<&'static str, Option<Rc<Unit>>>,
	/// Elaborated decompositions by layer, input shapes and hyper-parameters.
	pub decomposition_graphs: BTreeMap<String, Rc<Graph>>,
	/// The graph bodies under construction, innermost last.
	pub bodies: Vec<Body>,
	pub used_names: BTreeSet<String>,
	pub used_node_names: BTreeSet<String>,
	pub graph_inputs: Vec<ValueInfoProto>,
	pub initializers: Vec<TensorProto>,
	/// Domains other than the default one, with their versions.
	pub domains: BTreeMap<String, i64>,
	pub functions: Vec<crate::onnx::FunctionProto>,
	/// The body of a function is being built.
	pub in_function: bool,
	/// The output types of the function body built last, and whether their numbers are whole.
	pub function_output_types: Vec<(DataType, Option<types::Whole>)>,
	/// The ONNX names of the values known to be whole numbers (interop §2.3).
	pub whole: BTreeMap<String, types::Whole>,
	/// Model-level metadata: annotations of containers (interop §3.5).
	pub metadata: Vec<StringStringEntryProto>,
	/// The doc string and metadata of the IR node being lowered, for the nodes it gives.
	pub meta: emit::NodeMeta,
	/// Run-time sources of the shape symbols.
	pub dim_sources: BTreeMap<String, DimSource>,
}

/// Exports the elaborated model `graph` of `program` to ONNX. Errors and warnings go to
/// `diagnostics`; the result is `None` after an error. With [`ExportOptions::external_data`] the
/// large initializers are moved to the external data file of the result. The decomposition
/// sources it uses are added
/// to `map` on every call, so their diagnostics render; callers that export many models should
/// pass a fresh copy of their map each time.
///
/// @param[in] program - the program of the model
/// @param[in] semantics - its static semantics
/// @param[in] graph - the elaborated model
/// @param[in,out] map - the sources of `program`
/// @param[in] options - the export configuration
/// @param[in,out] diagnostics - receives errors and warnings
pub fn export(
	program: &Program,
	semantics: &Semantics,
	graph: &Graph,
	map: &mut SourceMap,
	options: &ExportOptions,
	diagnostics: &mut Diagnostics,
) -> Option<Exported> {
	let main = Rc::new(Unit { program: program.clone(), semantics: semantics.clone() });
	let mut exporter = Exporter {
		options,
		diagnostics,
		map,
		main: main.clone(),
		decompositions: BTreeMap::new(),
		decomposition_graphs: BTreeMap::new(),
		bodies: vec![Body::default()],
		used_names: BTreeSet::new(),
		used_node_names: BTreeSet::new(),
		graph_inputs: Vec::new(),
		initializers: Vec::new(),
		domains: BTreeMap::new(),
		functions: Vec::new(),
		in_function: false,
		function_output_types: Vec::new(),
		whole: BTreeMap::new(),
		metadata: Vec::new(),
		meta: emit::NodeMeta::default(),
		dim_sources: BTreeMap::new(),
	};
	let mut model = exporter.model(main, graph).ok()?;
	let external_data = options
		.external_data
		.as_deref()
		.map(|location| crate::external::externalize(&mut model, location));
	let size = crate::onnx::encode_model(&model).len();
	if size > MAX_MODEL_BYTES {
		let span = exporter.model_span(graph);
		let mut diagnostic = Diagnostic::new(
			Code::ExportTooLarge,
			span,
			format!("the ONNX model has {size} bytes, more than protobuf allows (2 GiB)"),
		);
		if external_data.is_none() {
			diagnostic = diagnostic.with_help(EXTERNAL_DATA_HELP);
		}
		exporter.report(diagnostic);
		return None;
	}
	Some(Exported { model, external_data })
}

impl Exporter<'_> {
	/// The span of the name of the model, for problems of the whole model.
	fn model_span(&mut self, graph: &Graph) -> Span {
		let main = self.main.clone();
		let program = &main.program;
		match program.definition(graph.model) {
			Some(definition) => definition.name.span,
			None => match program.module(program.root()) {
				Some(module) => Span::at(module.source, 0),
				None => Span::at(self.map.add("<model>", ""), 0),
			},
		}
	}

	/// Reports an error; the export stops.
	pub fn error(&mut self, code: Code, span: Span, message: impl Into<String>) -> Reported {
		self.diagnostics.push(Diagnostic::new(code, span, message));
		Reported
	}

	pub fn report(&mut self, diagnostic: Diagnostic) -> Reported {
		self.diagnostics.push(diagnostic);
		Reported
	}

	pub fn warn(&mut self, code: Code, span: Span, message: impl Into<String>) {
		self.diagnostics.push(Diagnostic::new(code, span, message));
	}

	fn model(&mut self, main: Rc<Unit>, graph: &Graph) -> Lower<ModelProto> {
		let graph = Rc::new(graph.clone());
		let mut cx = GraphCx::new(main, graph.clone(), None, false);
		for (name, _) in &graph.inputs {
			self.used_names.insert(name.clone());
		}
		self.model_inputs(&mut cx)?;
		self.declare_params(&mut cx)?;
		self.name_outputs(&mut cx);
		let roots = graph.roots.clone();
		self.lower_nodes(&mut cx, &roots)?;
		let outputs = self.model_outputs(&mut cx)?;
		let mut body = self.bodies.pop().unwrap_or_default();
		let value_info = body.value_info(&outputs);
		let main_graph = GraphProto {
			node: body.nodes,
			name: graph.name.clone(),
			initializer: std::mem::take(&mut self.initializers),
			doc_string: graph.doc.clone().unwrap_or_default(),
			input: std::mem::take(&mut self.graph_inputs),
			value_info,
			output: outputs,
			..GraphProto::default()
		};
		let mut opset_import =
			vec![OperatorSetIdProto { domain: String::new(), version: self.options.opset }];
		if !self.functions.is_empty() {
			self.domains.insert(LOCAL_DOMAIN.to_owned(), 1);
		}
		for (domain, version) in &self.domains {
			opset_import.push(OperatorSetIdProto { domain: domain.clone(), version: *version });
		}
		Ok(ModelProto {
			ir_version: ir_version(self.options.opset),
			producer_name: "sinnd-onnx".to_owned(),
			producer_version: env!("CARGO_PKG_VERSION").to_owned(),
			graph: Some(main_graph),
			opset_import,
			metadata_props: std::mem::take(&mut self.metadata),
			functions: std::mem::take(&mut self.functions),
			..ModelProto::default()
		})
	}

	/// The element type of a model input (interop §2.3): the export option, else `@dtype`, else
	/// `float32`.
	fn input_dtype(&mut self, cx: &GraphCx, name: &str, value: ValueId) -> DataType {
		if let Some((_, dtype)) = self.options.dtypes.iter().find(|(input, _)| input == name) {
			return *dtype;
		}
		let graph = cx.graph.clone();
		let node = graph.value(value).and_then(|info| match info.producer {
			sinnd::graph::Producer::Node { node, .. } => graph.node(node),
			sinnd::graph::Producer::Body { .. } => None,
		});
		let hint = node.and_then(|node| node.annotations.iter().find(|a| a.name == "dtype"));
		let Some(hint) = hint else { return DataType::FLOAT };
		let named = match hint.args.first() {
			Some((
				None,
				sinnd::statics::Value::Symbol(name) | sinnd::statics::Value::Str(name),
			)) => dtype_from_name(name),
			_ => None,
		};
		named.unwrap_or_else(|| {
			self.warn(
				Code::UnknownElementType,
				hint.span,
				"`@dtype` names no element type of ONNX; the input gets `float`",
			);
			DataType::FLOAT
		})
	}

	fn model_inputs(&mut self, cx: &mut GraphCx) -> Lower<()> {
		let graph = cx.graph.clone();
		let onnx_names = onnx_names(&graph);
		for (name, value) in &graph.inputs {
			let Some(value) = *value else { continue };
			let dtype = self.input_dtype(cx, name, value);
			// interop §3.5: `@onnx_name` keeps the name of an imported graph input
			let name = match onnx_names.get(&value) {
				Some(onnx) if !self.used_names.contains(onnx) || onnx == name => {
					self.used_names.insert(onnx.clone());
					onnx
				}
				_ => name,
			};
			let shape = graph
				.value(value)
				.map(|info| info.shape.clone())
				.unwrap_or_else(sinnd::statics::ShapeValue::unknown);
			let Some(proto) = self.shape_proto(&shape) else {
				return Err(self.unknown_rank(&graph, value, name));
			};
			let emitted = Emitted { name: name.clone(), dtype, shape: shape.clone() };
			self.graph_inputs.push(ValueInfoProto::tensor(name, dtype, Some(proto)));
			self.add_dim_sources(&emitted);
			cx.slots.insert(value, Slot::Value(emitted));
		}
		Ok(())
	}

	/// Declares every `param` and `state` (interop §3.4): graph inputs or initializers named by
	/// member path, in the order of the graph.
	fn declare_params(&mut self, cx: &mut GraphCx) -> Lower<()> {
		let graph = cx.graph.clone();
		let real = self.options.real_type;
		let mut declared: BTreeMap<String, Emitted> = BTreeMap::new();
		let onnx_names = onnx_names(&graph);
		let width = weights::width(real) as u128;
		let mut bytes: u128 = 0;
		let mut used_tensors: BTreeSet<String> = BTreeSet::new();
		let mut converted: Vec<(String, DataType)> = Vec::new();
		for node in &graph.nodes {
			let NodeKind::Param { kind, member_path, instance, .. } = &node.kind else { continue };
			let Some(&value) = node.outputs.first() else { continue };
			// interop §3.6: `@onnx_name` replaces the member path as ONNX name
			let member_path = onnx_names.get(&value).unwrap_or(member_path);
			if let Some(emitted) = declared.get(member_path) {
				cx.slots.insert(value, Slot::Value(emitted.clone()));
				continue;
			}
			let shape = graph
				.value(value)
				.map(|info| info.shape.clone())
				.unwrap_or_else(sinnd::statics::ShapeValue::unknown);
			let Some(dims) = weights_dims(&shape) else {
				return Err(self.error(
					Code::NotConcrete,
					node.span,
					format!("the shape of `{member_path}` must be concrete, found {shape}"),
				));
			};
			let is_state = *kind == sinnd::ast::ParamKind::State;
			let as_input = self.options.weights == Weights::Inputs && !is_state;
			// checked before the data is generated; external data has no limit (interop §3.4)
			if !as_input && self.options.external_data.is_none() {
				let count = dims.iter().fold(1u128, |count, &d| count.saturating_mul(d as u128));
				bytes = bytes.saturating_add(count.saturating_mul(width));
				if bytes > MAX_MODEL_BYTES as u128 {
					return Err(self.report(
						Diagnostic::new(
							Code::ExportTooLarge,
							node.span,
							format!(
								"the initializers reach `{member_path}` with more than 2 GiB, more than protobuf allows"
							),
						)
						.with_help(EXTERNAL_DATA_HELP),
					));
				}
			}
			self.used_names.insert(member_path.clone());
			if as_input {
				self.graph_inputs.push(ValueInfoProto::tensor(
					member_path,
					real,
					self.shape_proto(&shape),
				));
			} else {
				let count = dims.iter().product::<i64>().max(0) as usize;
				let hint =
					node.annotations.iter().find(|a| a.name == "init").map(|a| a.args.as_slice());
				let init = weights::Init::from_hint(hint, is_state);
				let mut tensor = match &self.options.weights {
					Weights::Checkpoint(checkpoint) => {
						let checkpoint = checkpoint.clone();
						let found = checkpoint.tensors.get(member_path.as_str());
						used_tensors.insert(member_path.clone());
						match found {
							Some(found) => self.checkpoint_tensor(
								node.span,
								member_path,
								found,
								dims,
								&mut converted,
							)?,
							None if is_state => {
								self.warn(
									Code::CheckpointStateMissing,
									node.span,
									format!(
										"the checkpoint has no tensor `{member_path}`; the state gets zeros"
									),
								);
								weights::zeros(real, dims, count)
							}
							None => {
								return Err(self.error(
									Code::CheckpointMissing,
									node.span,
									format!("the checkpoint has no tensor `{member_path}`"),
								));
							}
						}
					}
					Weights::Random if init != weights::Init::Zeros => {
						let data = init.generate(self.options.seed, member_path, count);
						weights::tensor(real, dims, &weights::Values::Float(data))
					}
					_ => weights::zeros(real, dims, count),
				};
				// interop §3.5: a `state` that is no op call's state would import as `param`
				if is_state && !self.is_op_instance(&graph, *instance) {
					self.metadata.push(StringStringEntryProto {
						key: format!("{}{member_path}", crate::import::STATE_METADATA),
						value: String::new(),
					});
				}
				tensor.name = member_path.clone();
				if let Some(doc) = &node.doc {
					tensor.doc_string = doc.clone();
				}
				self.initializers.push(tensor);
			}
			let emitted = Emitted { name: member_path.clone(), dtype: real, shape };
			declared.insert(member_path.clone(), emitted.clone());
			cx.slots.insert(value, Slot::Value(emitted));
		}
		if let Weights::Checkpoint(checkpoint) = &self.options.weights {
			self.report_checkpoint_use(checkpoint, &used_tensors, &converted);
		}
		Ok(())
	}

	/// Returns `true` if `instance` is the instance of an op call.
	fn is_op_instance(&self, graph: &Graph, instance: sinnd::graph::InstanceId) -> bool {
		graph
			.instance(instance)
			.and_then(|instance| instance.definition)
			.and_then(|definition| self.main.program.definition(definition))
			.is_some_and(|definition| definition.kind == sinnd::ast::DefinitionKind::Op)
	}

	/// The initializer of a `param` or `state` from its checkpoint tensor (interop §3.4): the
	/// dims must be equal; float data of another float type is converted (and recorded in
	/// `converted`), other element types must be the real type.
	fn checkpoint_tensor(
		&mut self,
		span: Span,
		name: &str,
		found: &CheckpointTensor,
		dims: Vec<i64>,
		converted: &mut Vec<(String, DataType)>,
	) -> Lower<TensorProto> {
		let real = self.options.real_type;
		let raw = match &found.data {
			TensorBytes::Raw(raw) => raw,
			TensorBytes::Unusable(reason) => {
				return Err(self.error(
					Code::CheckpointMissing,
					span,
					format!("the checkpoint tensor `{name}` cannot be used: {reason}"),
				));
			}
		};
		if found.dims != dims {
			return Err(self.error(
				Code::CheckpointMismatch,
				span,
				format!(
					"the checkpoint tensor `{name}` has the dims {:?}, expected {dims:?}",
					found.dims
				),
			));
		}
		if found.dtype == real {
			let raw_data = raw.clone();
			return Ok(TensorProto { dims, data_type: real, raw_data, ..TensorProto::default() });
		}
		let values = weights::is_float(found.dtype)
			.then(|| crate::import::tensor::decode_raw(found.dtype, raw))
			.flatten();
		let Some(crate::import::tensor::Elements::Float(values)) = values else {
			let mut diagnostic = Diagnostic::new(
				Code::CheckpointMismatch,
				span,
				format!(
					"the checkpoint tensor `{name}` has the element type `{}`, expected `{real}`",
					found.dtype
				),
			);
			diagnostic.help = Some(
				"only float tensors are converted; `--real-type` sets the element type of parameters"
					.to_owned(),
			);
			return Err(self.report(diagnostic));
		};
		converted.push((name.to_owned(), found.dtype));
		Ok(weights::tensor(real, dims, &weights::Values::Float(values)))
	}

	/// Warns about checkpoint tensors that no `param` or `state` reads and about converted ones.
	fn report_checkpoint_use(
		&mut self,
		checkpoint: &Checkpoint,
		used: &BTreeSet<String>,
		converted: &[(String, DataType)],
	) {
		let span = Span::at(self.map.add(&checkpoint.file, ""), 0);
		let unused: Vec<&String> =
			checkpoint.tensors.keys().filter(|name| !used.contains(*name)).collect();
		if !unused.is_empty() {
			let mut names: Vec<String> =
				unused.iter().take(5).map(|name| format!("`{name}`")).collect();
			if unused.len() > 5 {
				names.push("...".to_owned());
			}
			let count = match unused.len() {
				1 => "1 tensor".to_owned(),
				count => format!("{count} tensors"),
			};
			self.warn(
				Code::CheckpointUnused,
				span,
				format!("the model does not use {count} of the checkpoint: {}", names.join(", ")),
			);
		}
		if let Some((first, dtype)) = converted.first() {
			let tensors = match converted.len() {
				1 => format!("tensor `{first}`"),
				count => format!("tensors `{first}` and {} more", count - 1),
			};
			let real = self.options.real_type;
			self.warn(
				Code::CheckpointConverted,
				span,
				format!("converting the checkpoint {tensors} from `{dtype}` to `{real}`"),
			);
		}
	}

	/// The values of model outputs produced by nodes take the output names (interop §3.5);
	/// an output named like a model input keeps the stable id.
	fn name_outputs(&mut self, cx: &mut GraphCx) {
		let graph = cx.graph.clone();
		let inputs: BTreeSet<&str> = graph.inputs.iter().map(|(name, _)| name.as_str()).collect();
		for (name, value) in &graph.outputs {
			if inputs.contains(name.as_str())
				|| cx.names.contains_key(value)
				|| cx.slots.contains_key(value)
			{
				continue;
			}
			cx.names.insert(*value, name.clone());
		}
	}

	fn model_outputs(&mut self, cx: &mut GraphCx) -> Lower<Vec<ValueInfoProto>> {
		let graph = cx.graph.clone();
		let mut outputs = Vec::with_capacity(graph.outputs.len());
		let mut written: BTreeSet<String> = BTreeSet::new();
		let inputs: BTreeSet<&str> = graph.inputs.iter().map(|(name, _)| name.as_str()).collect();
		for (name, value) in &graph.outputs {
			let span = self.model_span(&graph);
			let emitted = self.materialize(cx, *value, None, span)?;
			let wanted =
				if inputs.contains(name.as_str()) { emitted.name.clone() } else { name.clone() };
			let is_input = self.graph_inputs.iter().any(|input| input.name == emitted.name)
				|| self.initializers.iter().any(|tensor| tensor.name == emitted.name);
			let emitted = if emitted.name != wanted || written.contains(&emitted.name) || is_input {
				let target = if written.contains(&wanted) || is_input && wanted == emitted.name {
					self.fresh(&format!("{wanted}~output"))
				} else {
					wanted
				};
				self.identity_named(&emitted, target)
			} else {
				emitted
			};
			written.insert(emitted.name.clone());
			let Some(proto) = self.shape_proto(&emitted.shape) else {
				return Err(self.unknown_rank(&graph, *value, name));
			};
			outputs.push(ValueInfoProto::tensor(&emitted.name, emitted.dtype, Some(proto)));
		}
		Ok(outputs)
	}
}

impl Exporter<'_> {
	/// interop §3.3: model inputs and outputs need a known rank (`onnx.checker` requires their
	/// `shape`).
	fn unknown_rank(&mut self, graph: &Graph, value: ValueId, name: &str) -> Reported {
		let producer = graph.value(value).and_then(|info| match info.producer {
			sinnd::graph::Producer::Node { node, .. } => graph.node(node),
			sinnd::graph::Producer::Body { .. } => None,
		});
		let span = match producer {
			Some(node) => node.span,
			None => self.model_span(graph),
		};
		self.report(
			Diagnostic::new(
				Code::ExportNeedsRank,
				span,
				format!("the rank of the model input or output `{name}` must be known for ONNX"),
			)
			.with_help("annotate the binding with a shape, e.g. `y: [N, _] = ...` (spec §6.3)"),
		)
	}
}

/// The ONNX names that `@onnx_name` gives values (interop §3.5): model inputs and `param`s by
/// their own annotation, the params of an op call by the named arguments of the call's.
fn onnx_names(graph: &Graph) -> BTreeMap<ValueId, String> {
	let mut names = BTreeMap::new();
	for node in &graph.nodes {
		for annotation in node.annotations.iter().filter(|a| a.name == "onnx_name") {
			for (argument, value) in &annotation.args {
				let sinnd::statics::Value::Str(text) = value else { continue };
				match (argument, &node.kind) {
					(None, NodeKind::Input { .. } | NodeKind::Param { .. }) => {
						if let Some(&output) = node.outputs.first() {
							names.insert(output, text.clone());
						}
					}
					// the statement of an op call with params is a cluster around the op (spec §13)
					(Some(param), NodeKind::Op { .. } | NodeKind::Cluster) => {
						let mut pending = vec![node];
						while let Some(current) = pending.pop() {
							if let NodeKind::Op { params, .. } = &current.kind
								&& let Some((_, value)) =
									params.iter().find(|(name, _)| name == param)
							{
								names.insert(*value, text.clone());
							}
							pending
								.extend(current.children.iter().filter_map(|&id| graph.node(id)));
						}
					}
					_ => {}
				}
			}
		}
	}
	names
}

/// The dims of a parameter: concrete and not negative.
fn weights_dims(shape: &sinnd::statics::ShapeValue) -> Option<Vec<i64>> {
	shape.dims()?.iter().map(|dim| dim.concrete().filter(|&d| d >= 0)).collect()
}

/// Returns the decomposition file of a std module (interop §4.4).
pub(crate) fn decomposition_file(
	module: StdModule,
) -> Option<&'static sinnd::modules::StdDecomposition> {
	let name = match module {
		StdModule::Core => "std/decomp/core.sinnd",
		StdModule::Nn => "std/decomp/nn.sinnd",
	};
	sinnd::modules::STD_DECOMPOSITIONS.iter().find(|file| file.file_name == name)
}
