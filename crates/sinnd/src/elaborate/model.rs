//! Instantiation of the model (spec §5.4): hyper-parameters from `-D` values and defaults, input
//! nodes with symbolic shapes (spec §7.4), the body and the outputs. A layer elaborated on its own
//! ([`super::elaborate_layer`]) gets input nodes of given shapes and given hyper-parameters.

use super::{LayerInput, Override};
use crate::diag::{Code, Diagnostic};
use crate::graph::NodeKind;
use crate::semantics::signature::quoted_list;
use crate::semantics::types::{Fit, Ty, TypeSpec, fits};
use crate::shapes::apply::{InputArg, convert};
use crate::shapes::conflict;
use crate::shapes::walker::Walker;
use crate::statics::{ShapeValue, Value};
use std::collections::BTreeMap;

/// The type of a static value, for the type check of `-D` values (spec §5.2).
fn type_of(value: &Value) -> Ty {
	match value {
		Value::Int(_) => Ty::Int,
		Value::Float(_) => Ty::Float,
		Value::Bool(_) => Ty::Bool,
		Value::Str(_) => Ty::String,
		Value::Symbol(name) => Ty::Symbol(Some(name.clone())),
		Value::Nothing => Ty::Nothing,
		Value::Tuple(items) => Ty::Tuple(items.iter().map(type_of).collect()),
		Value::Shape(_) => Ty::Shape,
		Value::Range(_) => Ty::Range,
		Value::Tensor(_) | Value::Layer(_) | Value::Unknown => Ty::Unknown,
	}
}

/// Returns `true` if a `-D` value fits the declared type of a hyper-parameter.
fn accepts(spec: &TypeSpec, optional: bool, value: &Value) -> bool {
	match value {
		Value::Nothing => optional,
		Value::Layer(_) => spec.accepts_layer(),
		Value::Tensor(_) => false,
		_ if spec.is_layer() => false,
		other => fits(spec, &type_of(other)) != Fit::No,
	}
}

impl Walker<'_, '_> {
	/// Elaborates the model of this walker.
	pub(crate) fn elaborate_model(&mut self, overrides: &[Override]) {
		let definition = self.definition;
		let signature = self.signature;
		if let Some(builder) = self.store.graph.as_mut() {
			builder.graph.doc = definition.docstring().map(|doc| doc.value.clone());
		}
		// spec §5.4: every hyper-parameter has a default or is supplied by the tool
		let mut given: BTreeMap<String, Value> = BTreeMap::new();
		for item in overrides {
			let name = &item.name.name;
			let Some((_, info)) = signature.hparam(name) else {
				let names = signature.hparams.iter().map(|h| h.name.as_str());
				let note = match signature.hparams.is_empty() {
					true => format!("`{}` has no hyper-parameters", signature.name),
					false => format!("its hyper-parameters are {}", quoted_list(names)),
				};
				self.report(
					Diagnostic::new(
						Code::InvalidOverride,
						item.name.span,
						format!("model `{}` has no hyper-parameter `{name}`", signature.name),
					)
					.with_note(note),
				);
				continue;
			};
			if given.contains_key(name) {
				self.report(Diagnostic::new(
					Code::InvalidOverride,
					item.name.span,
					format!("the hyper-parameter `{name}` is given twice"),
				));
				continue;
			}
			let value = self.eval(&item.value);
			if self.has_errors() {
				continue;
			}
			if !accepts(&info.ty, info.optional, &value) {
				self.report(Diagnostic::new(
					Code::TypeMismatch,
					item.value.span,
					format!(
						"`{name}` of `{}` expects `{}`, found `{value}`",
						signature.name, info.ty
					),
				));
				continue;
			}
			given.insert(name.clone(), convert(value, &info.ty));
		}
		for (hparam, info) in definition.signature.hparams.iter().zip(&signature.hparams) {
			let name = &hparam.name.name;
			if given.contains_key(name) || info.optional || hparam.default.is_some() {
				continue;
			}
			self.report(
				Diagnostic::new(
					Code::MissingModelHparam,
					hparam.name.span,
					format!(
						"model `{}` needs a value for the hyper-parameter `{name}`",
						signature.name
					),
				)
				.with_help(format!("give it a default or supply it with `-D {name}=<value>`")),
			);
		}
		if self.has_errors() {
			return;
		}
		for (hparam, info) in definition.signature.hparams.iter().zip(&signature.hparams) {
			let name = &hparam.name.name;
			if let Some(value) = given.remove(name) {
				self.bind_root(name, value);
			} else if let Some(default) = hparam.default.as_ref().filter(|_| !info.optional) {
				self.pending.insert(name.clone(), default);
			} else {
				self.bind_root(name, Value::Nothing);
			}
		}
		// spec §7.4: the shape symbols of the model inputs stay symbolic
		for input in &definition.signature.inputs {
			let name = &input.name.name;
			if input.optional {
				self.bind(name, Value::Nothing);
				self.graph_input(name, None);
				continue;
			}
			if input.variadic {
				self.bind(name, Value::Tuple(Vec::new()));
				continue;
			}
			let shape = match &input.shape {
				Some(shape) => self.bind_input_shape(shape),
				None => ShapeValue::unknown(),
			};
			let tensor = self.new_tensor(shape.clone());
			let annotations = self.annotations(&input.annotations);
			if let (Value::Tensor(handle), Some(builder)) = (&tensor, self.store.graph.as_mut()) {
				let segment = builder.segment(name);
				let id = builder.id_of(&segment);
				let kind = NodeKind::Input { name: name.clone() };
				if let Some(node) = builder.add_node(id.clone(), kind, Vec::new(), input.span) {
					if let Some(info) = builder.node_mut(node) {
						info.annotations = annotations;
					}
					let value = builder.add_output(node, id, shape);
					builder.link(*handle, value);
					self.graph_input(name, Some(value));
				}
			}
			self.bind(name, tensor);
		}
		for hparam in &definition.signature.hparams {
			let name = &hparam.name.name;
			if let Some(default) = self.pending.remove(name) {
				let value = self.default_value(name, default);
				self.bind_root(name, value);
			}
		}
		if self.has_errors() {
			return;
		}
		let hparams: Vec<(String, Value)> = definition
			.signature
			.hparams
			.iter()
			.map(|hparam| {
				let name = hparam.name.name.clone();
				(name.clone(), self.lookup(&name).cloned().unwrap_or(Value::Unknown))
			})
			.collect();
		let hparams = hparams
			.into_iter()
			.map(|(name, value)| (name, self.graph_static_value(value)))
			.collect();
		if let Some(builder) = self.store.graph.as_mut() {
			builder.graph.hparams = hparams;
		}
		if let Some(body) = &definition.body {
			self.block(&body.stmts);
		}
		if self.has_errors() {
			return;
		}
		for output in &definition.signature.outputs {
			let Some(Value::Tensor(tensor)) = self.lookup(&output.name.name).cloned() else {
				continue;
			};
			if let Some(shape) = &output.shape {
				let declared = self.eval_shape(shape);
				let found = self.shape(tensor);
				if let Some(problem) = conflict(&found, &declared) {
					self.report(
						Diagnostic::new(
							Code::ShapeMismatch,
							output.name.span,
							format!(
								"output `{}` has shape {found}, but is declared {declared}",
								output.name.name
							),
						)
						.with_note(problem.describe()),
					);
				}
			}
			if let Some(builder) = self.store.graph.as_mut()
				&& let Some(value) = builder.value_of(tensor)
			{
				builder.graph.outputs.push((output.name.name.clone(), value));
			}
		}
	}

	/// Elaborates the layer of this walker as the root of the graph, with the input shapes `inputs`
	/// and the hyper-parameters `hparams`.
	pub(crate) fn elaborate_layer_root(
		&mut self,
		inputs: &[LayerInput],
		hparams: &[(String, Value)],
	) {
		let definition = self.definition;
		if let Some(builder) = self.store.graph.as_mut() {
			builder.graph.doc = definition.docstring().map(|doc| doc.value.clone());
			builder.graph.hparams = hparams.to_vec();
		}
		let mut args = Vec::with_capacity(definition.signature.inputs.len());
		for (index, input) in definition.signature.inputs.iter().enumerate() {
			let name = &input.name.name;
			let span = input.span;
			let arg = match inputs.get(index) {
				None | Some(LayerInput::Absent) => {
					self.graph_input(name, None);
					None
				}
				Some(LayerInput::Tensor(shape)) => {
					let tensor = self.root_input(name.clone(), shape.clone(), span);
					Some(InputArg::Single(tensor, span))
				}
				Some(LayerInput::Variadic(shapes)) => {
					let items = shapes
						.iter()
						.enumerate()
						.map(|(element, shape)| {
							let id = format!("{name}[{element}]");
							(self.root_input_named(name, id, shape.clone(), span), span)
						})
						.collect();
					Some(InputArg::Variadic { items, open: false })
				}
			};
			args.push(arg);
		}
		let given =
			hparams.iter().map(|(name, value)| (name.clone(), (value.clone(), definition.span)));
		let outputs = self.instantiate(args, given.collect());
		if self.has_errors() {
			return;
		}
		let tensors = match outputs {
			Value::Tuple(items) => items,
			single => vec![single],
		};
		for (output, tensor) in definition.signature.outputs.iter().zip(tensors) {
			if let (Value::Tensor(tensor), Some(builder)) = (tensor, self.store.graph.as_mut())
				&& let Some(value) = builder.value_of(tensor)
			{
				builder.graph.outputs.push((output.name.name.clone(), value));
			}
		}
	}

	/// Elaborates one call of the op of this walker on inputs of the shapes `inputs`, with the
	/// hyper-parameters `hparams` (the others take their defaults or are inferred from the shapes).
	pub(crate) fn elaborate_op_root(&mut self, inputs: &[LayerInput], hparams: &[(String, Value)]) {
		let definition = self.definition;
		let span = definition.name.span;
		let mut args = Vec::with_capacity(definition.signature.inputs.len() + hparams.len());
		for (index, input) in definition.signature.inputs.iter().enumerate() {
			let name = &input.name.name;
			match inputs.get(index) {
				None | Some(LayerInput::Absent) => {
					self.graph_input(name, None);
					args.push(crate::statics::CallArg {
						name: None,
						value: Value::Nothing,
						span,
						splat: false,
					});
				}
				Some(LayerInput::Tensor(shape)) => {
					let tensor = self.root_input(name.clone(), shape.clone(), span);
					args.push(crate::statics::CallArg {
						name: None,
						value: tensor,
						span,
						splat: false,
					});
				}
				Some(LayerInput::Variadic(shapes)) => {
					for (element, shape) in shapes.iter().enumerate() {
						let id = format!("{name}[{element}]");
						let tensor = self.root_input_named(name, id, shape.clone(), span);
						args.push(crate::statics::CallArg {
							name: None,
							value: tensor,
							span,
							splat: false,
						});
					}
				}
			}
		}
		for (name, value) in hparams {
			let ident = crate::ast::Ident { name: name.clone(), span };
			args.push(crate::statics::CallArg {
				name: Some(ident),
				value: value.clone(),
				span,
				splat: false,
			});
		}
		let outputs = self.apply(self.id, None, args, span);
		if self.has_errors() {
			return;
		}
		let tensors = match (definition.signature.outputs.len(), outputs) {
			(1, single) => vec![single],
			(_, Value::Tuple(items)) => items,
			(_, single) => vec![single],
		};
		let variadic = definition.signature.outputs.last().is_some_and(|output| output.variadic);
		for (index, tensor) in tensors.into_iter().enumerate() {
			let elements = match tensor {
				Value::Tuple(items) if variadic => items,
				single => vec![single],
			};
			let output =
				definition.signature.outputs.get(index).or(definition.signature.outputs.last());
			let Some(output) = output else { continue };
			for tensor in elements {
				if let (Value::Tensor(tensor), Some(builder)) = (tensor, self.store.graph.as_mut())
					&& let Some(value) = builder.value_of(tensor)
				{
					builder.graph.outputs.push((output.name.name.clone(), value));
				}
			}
		}
	}

	/// Adds an input node of a layer elaborated on its own; its id is not counted, the binding of
	/// the input counts when the body starts (spec §15.1).
	fn root_input(&mut self, name: String, shape: ShapeValue, span: crate::source::Span) -> Value {
		self.root_input_named(&name.clone(), name, shape, span)
	}

	fn root_input_named(
		&mut self,
		name: &str,
		segment: String,
		shape: ShapeValue,
		span: crate::source::Span,
	) -> Value {
		let tensor = self.new_tensor(shape.clone());
		if let (Value::Tensor(handle), Some(builder)) = (&tensor, self.store.graph.as_mut()) {
			let id = builder.id_of(&segment);
			let kind = NodeKind::Input { name: name.to_owned() };
			if let Some(node) = builder.add_node(id.clone(), kind, Vec::new(), span) {
				let value = builder.add_output(node, id, shape);
				builder.link(*handle, value);
				self.graph_input(name, Some(value));
			}
		}
		tensor
	}

	fn graph_input(&mut self, name: &str, value: Option<crate::graph::ValueId>) {
		if let Some(builder) = self.store.graph.as_mut() {
			builder.graph.inputs.push((name.to_owned(), value));
		}
	}
}
