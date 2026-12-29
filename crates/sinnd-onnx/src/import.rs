//! ONNX → SiNND import (interop §5): the main graph becomes a `model`, model-local functions
//! become layers, `If`/`Scan`/`Loop` become `cond`/`scan`/`while`, and every node a call of the
//! std op its annotations describe ([`catalog`]), an index, a constant, or a call of a generated
//! `op` declared from the node. Shape computations are folded into static values with symbolic
//! dims ([`fold`]). Initializers that feed the weight slots of an op call become its `param`s or
//! `state`s; the ONNX names that the SiNND member paths would not reproduce are kept in
//! `@onnx_name` (interop §3.6). With [`ImportOptions::raise`], subgraphs that equal a std
//! decomposition (interop §4.4) are raised to the op (interop §5.3).
//!
//! The result is formatted SiNND text; [`crate::validate_import`] runs it through the normal
//! pipeline (interop §5.4). Problems of the ONNX input are reported at the input file, naming the
//! node; the first error ends the import.

mod attrs;
mod build;
mod catalog;
mod control;
mod emit;
mod fold;
mod ir;
mod names;
mod raise;
mod recurrent;
pub(crate) mod tensor;

pub use tensor::{MAX_READ_VALUES, element_count};

use crate::onnx::{FunctionProto, ModelProto};
use build::Scope;
use catalog::Catalog;
use emit::DefinitionCx;
use ir::{Body, Generated, Weight};
use names::{Namespace, sanitize};
use sinnd::ast::*;
use sinnd::diag::{Code, Diagnostic, Diagnostics};
use sinnd::modules::{MemoryLoader, load_program};
use sinnd::semantics::check_program;
use sinnd::source::{SourceMap, Span};
use sinnd::statics::{Int, ShapeValue};
use std::collections::{BTreeMap, BTreeSet};

/// The import configuration.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ImportOptions {
	/// Raise subgraphs that equal std decompositions to their ops (interop §5.3).
	pub raise: bool,
}

/// An error was reported; the import stops.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Reported;

pub(crate) type Lower<T> = Result<T, Reported>;

/// A layer imported from a model-local function.
#[derive(Debug, Clone)]
pub(crate) struct Layer {
	pub name: String,
	pub domain: String,
	pub function: String,
}

/// The state of one import.
pub(crate) struct Importer<'d> {
	pub options: &'d ImportOptions,
	pub diagnostics: &'d mut Diagnostics,
	pub map: &'d mut SourceMap,
	/// Where problems of the ONNX input are reported.
	pub span: Span,
	pub catalog: Catalog,
	/// The opset of the default domain.
	pub opset: i64,
	pub generated: Vec<Generated>,
	pub functions: Vec<FunctionProto>,
	pub layers: Vec<Layer>,
	/// `dim_param` → identifier.
	pub symbols: BTreeMap<String, String>,
	/// Names of the file: std names, builtins, definitions, shape symbols.
	pub namespace: Namespace,
	/// Shapes from `value_info`.
	pub declared_shapes: BTreeMap<String, ShapeValue>,
	/// ONNX names of values that may not become params: they are shared or read as tensors.
	pub excluded: BTreeSet<String>,
	/// The bodies of the layers imported from functions, by layer.
	pub layer_bodies: BTreeMap<usize, Body>,
	/// Generated ops are registered without warning (recurrent nodes, warned about later).
	pub quiet_generated: bool,
	/// The decomposition layers, loaded for the first raising (interop §5.3).
	pub decompositions: Option<raise::Decompositions>,
	/// ONNX names of initializers that the model metadata `sinnd.state:<name>` declares as
	/// `state` (interop §3.5).
	pub states: BTreeSet<String>,
	/// Dims `_` read by `Shape` so far, for the id of the next one.
	pub runtime_sizes: u32,
	/// The names in the static expressions of the definition being emitted.
	pub static_names: BTreeSet<String>,
}

/// Prefix of the model metadata that marks an initializer as `state` (interop §3.5).
pub const STATE_METADATA: &str = "sinnd.state:";

/// Imports `model`; returns the SiNND text, or `None` after an error. Problems are reported at
/// `file_name`, the input file.
///
/// @param[in] model - the ONNX model
/// @param[in] file_name - name of the input file for messages
/// @param[in] options - the import configuration
/// @param[in,out] map - receives the sources of the std library and the input
/// @param[in,out] diagnostics - receives errors and warnings
pub fn import(
	model: &ModelProto,
	file_name: &str,
	options: &ImportOptions,
	map: &mut SourceMap,
	diagnostics: &mut Diagnostics,
) -> Option<String> {
	let source = map.add(file_name, "");
	let span = Span::at(source, 0);
	let mut std_diagnostics = Diagnostics::new();
	let program = load_program(
		"<std>.sinnd",
		b"import std.nn\n".to_vec(),
		&mut MemoryLoader::new(),
		map,
		&mut std_diagnostics,
	);
	let semantics = check_program(&program, &mut std_diagnostics);
	let mut reserved: BTreeSet<String> = BTreeSet::new();
	for id in program.definition_ids() {
		if let Some(definition) = program.definition(id) {
			reserved.insert(definition.name.name.clone());
		}
	}
	let opset = model
		.opset_import
		.iter()
		.find(|opset| opset.domain.is_empty() || opset.domain == "ai.onnx")
		.map_or(1, |opset| opset.version);
	let mut importer = Importer {
		options,
		diagnostics,
		map,
		span,
		catalog: Catalog::new(program, semantics),
		opset,
		generated: Vec::new(),
		functions: model.functions.clone(),
		layers: Vec::new(),
		symbols: BTreeMap::new(),
		namespace: Namespace::new(&reserved),
		declared_shapes: BTreeMap::new(),
		excluded: BTreeSet::new(),
		layer_bodies: BTreeMap::new(),
		quiet_generated: false,
		decompositions: None,
		states: model
			.metadata_props
			.iter()
			.filter_map(|entry| entry.key.strip_prefix(STATE_METADATA))
			.map(str::to_owned)
			.collect(),
		runtime_sizes: 0,
		static_names: BTreeSet::new(),
	};
	importer.model(model).ok()
}

impl Importer<'_> {
	/// Reports an error at the input; the import stops.
	pub fn error(&mut self, code: Code, message: impl Into<String>) -> Reported {
		self.diagnostics.push(Diagnostic::new(code, self.span, message));
		Reported
	}

	pub fn warn(&mut self, code: Code, message: impl Into<String>) {
		self.diagnostics.push(Diagnostic::new(code, self.span, message));
	}

	fn model(&mut self, model: &ModelProto) -> Lower<String> {
		let Some(graph) = &model.graph else {
			return Err(self.error(Code::InvalidOnnx, "the ONNX model has no graph"));
		};
		let model_name = self.namespace.claim(&sanitize(&graph.name, "Imported"));
		self.declare_layers();
		let body = self.build_graph(graph, &Scope { outer: Vec::new() }, true, &[])?;
		let layers = self.layer_definitions()?;
		let mut definition =
			self.body_definition(DefinitionKind::Model, &model_name, &body, &graph.doc_string)?;
		self.model_metadata(model, &mut definition.annotations);
		let ast = self.ast();
		let mut definitions: Vec<Definition> = Vec::new();
		// generated ops that no node calls any more (raised) are not declared
		let mut used = BTreeSet::new();
		used_generated(&body, &mut used);
		for layer in self.layer_bodies.values() {
			used_generated(layer, &mut used);
		}
		for (index, generated) in self.generated.clone().iter().enumerate() {
			if used.contains(&index) {
				definitions.push(self.generated_definition(generated));
			}
		}
		definitions.extend(layers);
		definitions.push(definition);
		let import = Import {
			module: Module::Path(vec![ast.ident("std"), ast.ident("nn")]),
			items: ImportItems::All,
			span: self.span,
		};
		let file = File { imports: vec![import], definitions };
		Ok(sinnd::format::format(&file, None))
	}

	/// The definition of a model or a layer (from a function) with the body `body`.
	pub fn body_definition(
		&mut self,
		kind: DefinitionKind,
		name: &str,
		body: &Body,
		doc: &str,
	) -> Lower<Definition> {
		let is_model = kind == DefinitionKind::Model;
		let ast = self.ast();
		let mut cx = DefinitionCx {
			names: self.namespace.clone(),
			fixed: BTreeSet::new(),
			own: BTreeSet::new(),
			hoisted: Vec::new(),
		};
		let mut inputs = Vec::new();
		let mut input_symbols = BTreeSet::new();
		for &value in &body.inputs {
			let weight = body.weights.iter().find(|(v, _)| *v == value).map(|(_, w)| *w);
			if weight == Some(Weight::OfCall) {
				continue;
			}
			if let Some(data) = body.value(value) {
				data.shape
					.dims()
					.into_iter()
					.flatten()
					.for_each(|dim| dim.collect_symbols(&mut input_symbols));
			}
			let (mut input, input_name) = self.signature_input(body, value, &mut cx);
			if !is_model {
				// a layer takes the shapes of each call (spec §5.4); the symbols its body uses are
				// bound below
				input.shape = None;
				input.annotations.clear();
			}
			inputs.push((value, input, input_name));
		}
		let output_names = self.output_names(body, &mut cx);
		let mut stmts = Vec::new();
		if !doc.is_empty() {
			stmts.push(ast.stmt(StmtKind::Doc(StrLit {
				value: doc.to_owned(),
				triple: true,
				span: self.span,
			})));
		}
		let bound: Vec<(usize, String)> =
			inputs.iter().map(|(value, _, name)| (*value, name.clone())).collect();
		self.static_names.clear();
		let (body_stmts, names) =
			self.emit_body(body, &mut cx, &BTreeMap::new(), &bound, &output_names)?;
		stmts.append(&mut cx.hoisted);
		stmts.extend(body_stmts);
		self.output_fixups(body, &names, &output_names, &mut stmts)?;
		if !is_model {
			let mut unbound = std::mem::take(&mut self.static_names);
			for (value, input, _) in &mut inputs {
				let shape = body.value(*value).map(|data| &data.shape);
				input.shape = shape.and_then(|shape| self.binding_shape(shape, &mut unbound));
			}
		}
		let outputs = body
			.outputs
			.iter()
			.zip(&output_names)
			.map(|(&value, name)| {
				let shape = body
					.value(value)
					.filter(|_| is_model)
					.map(|data| output_shape(&data.shape, &input_symbols))
					.and_then(|shape| self.shape_ast(&shape));
				Output { name: ast.ident(name), variadic: false, shape, span: self.span }
			})
			.collect();
		Ok(Definition {
			annotations: Vec::new(),
			kind,
			name: ast.ident(name),
			signature: Signature {
				inputs: inputs.into_iter().map(|(_, input, _)| input).collect(),
				semicolon: false,
				hparams: Vec::new(),
				outputs,
				outputs_parenthesized: true,
			},
			body: Some(ast.block(stmts)),
			span: self.span,
		})
	}

	/// The shape of a layer input that binds the symbols of `unbound` it has as whole dims (spec
	/// §7.2), which are removed from it; every other dim is `_`. `None` if it binds none.
	fn binding_shape(
		&mut self,
		shape: &ShapeValue,
		unbound: &mut BTreeSet<String>,
	) -> Option<sinnd::ast::Shape> {
		let mut binds = false;
		let dims = shape.dims()?.iter().map(|dim| match dim.symbol_name() {
			Some(name) if unbound.remove(name) => {
				binds = true;
				dim.clone()
			}
			_ => Int::Unknown,
		});
		let dims = ShapeValue::Ranked(dims.collect());
		if binds { self.shape_ast(&dims) } else { None }
	}

	/// Model-level `sinnd.<name>:<id>` metadata (interop §3.5) names containers, which a flat
	/// import does not have; it is dropped with a warning.
	fn model_metadata(&mut self, model: &ModelProto, _annotations: &mut Vec<Annotation>) {
		let dropped: Vec<&str> = model
			.metadata_props
			.iter()
			.filter(|entry| {
				entry.key.starts_with("sinnd.") && !entry.key.starts_with(STATE_METADATA)
			})
			.map(|entry| entry.key.as_str())
			.collect();
		if let Some(first) = dropped.first() {
			let more = match dropped.len() {
				1 => String::new(),
				count => format!(" and {} more", count - 1),
			};
			self.warn(
				Code::MetadataDropped,
				format!(
					"the model metadata `{first}`{more} names no item of the imported model; dropped"
				),
			);
		}
	}
}

/// The generated ops the nodes of `body` and its subgraphs call.
fn used_generated(body: &Body, used: &mut BTreeSet<usize>) {
	for node in &body.nodes {
		match &node.kind {
			ir::Kind::Generated { op, .. } => {
				used.insert(*op);
			}
			ir::Kind::Cond { branches } => branches.iter().for_each(|b| used_generated(b, used)),
			ir::Kind::Scan { body, .. } | ir::Kind::While { body, .. } => {
				used_generated(body, used)
			}
			_ => {}
		}
	}
}

/// The declared shape of a model output: symbols that no input binds become `_`.
fn output_shape(shape: &ShapeValue, input_symbols: &BTreeSet<String>) -> ShapeValue {
	let Some(dims) = shape.dims() else { return ShapeValue::unknown() };
	ShapeValue::Ranked(
		dims.iter()
			.map(|dim| {
				let mut symbols = BTreeSet::new();
				dim.collect_symbols(&mut symbols);
				// run-time dims (`let` names of the body, interop §3.3) are `_` in the signature
				let opaque = matches!(dim, Int::Symbolic(poly) if poly.has_opaque());
				if symbols.is_subset(input_symbols) && !matches!(dim, Int::Unknown) && !opaque {
					dim.clone()
				} else {
					Int::Unknown
				}
			})
			.collect(),
	)
}
