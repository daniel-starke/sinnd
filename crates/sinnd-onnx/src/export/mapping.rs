//! The ONNX mapping of an op from its annotations (interop §2.2): `@onnx(op, domain=, version=)`
//! names the operator, `@onnx_inputs(...)` lists the node inputs, `@onnx_attr(...)` the
//! attributes. Ops without `@onnx` use their decomposition (std ops, interop §4.4) or become
//! custom ops (interop §4.6); so do ops whose `version` exceeds the configured opset.
//!
//! Attribute values follow interop §4.5: ints, floats and strings as they are, `bool` as `0`/`1`,
//! symbols as strings of their name, tuples and concrete shapes as lists; `nothing` leaves the
//! attribute out. `value` of `Constant`/`ConstantOfShape` is a tensor in the element type of
//! interop §2.3.

use super::{CUSTOM_DOMAIN, Exporter, Lower, Unit};
use crate::onnx::{AttributeProto, DataType, TensorProto};
use sinnd::ast::{Expr, ExprKind};
use sinnd::diag::Code;
use sinnd::interop::{annotation, arguments, evaluate};
use sinnd::modules::{DefinitionId, ModuleKey, StdModule};
use sinnd::source::Span;
use sinnd::statics::{FloatValue, Int, Value};

/// How an op is exported.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Mapping {
	/// A node of an ONNX operator.
	Operator { op_type: String, domain: String },
	/// The decomposition layer of a std op (interop §4.4).
	Decompose { module: StdModule, name: String },
	/// A custom-domain node named after the op (interop §4.6).
	Custom { op_type: String, domain: String },
}

/// One node input from `@onnx_inputs` (interop §2.2).
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum InputSpec {
	/// The tensors of a tensor input (several for a variadic one).
	Tensor(String),
	/// A `param` or `state` of the op.
	Param(String),
	Empty,
	Static(Value),
}

/// Returns the std module of a definition, if it is in one.
pub(crate) fn std_module(unit: &Unit, definition: DefinitionId) -> Option<StdModule> {
	match &unit.program.module(definition.module)?.key {
		ModuleKey::Std(module) => Some(*module),
		ModuleKey::File(_) => None,
	}
}

fn string_of(value: &Value) -> Option<&str> {
	match value {
		Value::Str(text) | Value::Symbol(text) => Some(text),
		_ => None,
	}
}

impl Exporter<'_> {
	/// The mapping of an op call with the static `names` of the call (interop §2.2, §4.4, §4.6).
	pub fn mapping(
		&mut self,
		unit: &Unit,
		definition: DefinitionId,
		names: &[(String, Value)],
		span: Span,
	) -> Lower<Mapping> {
		let Some(op) = unit.program.definition(definition) else {
			return Err(self.error(Code::ExportUnsupported, span, "the op has no definition"));
		};
		let name = op.name.name.clone();
		let std = std_module(unit, definition);
		let has_decomposition = std.is_some_and(|module| self.has_decomposition(module, &name));
		let decompose = |module: Option<StdModule>| Mapping::Decompose {
			module: module.unwrap_or(StdModule::Core),
			name: name.clone(),
		};
		if let Some(onnx) = annotation(op, "onnx") {
			let mut op_type = None;
			let mut domain = String::new();
			let mut version = None;
			for (arg, expr) in arguments(onnx) {
				let value = self.annotation_value(unit, definition, &[], expr)?;
				match (arg, &value) {
					(None, _) => op_type = string_of(&value).map(str::to_owned),
					(Some("domain"), _) => {
						domain = string_of(&value).unwrap_or_default().to_owned()
					}
					(Some("version"), Value::Int(Int::Concrete(v))) => version = Some(*v),
					_ => {}
				}
			}
			let Some(op_type) = op_type else {
				return Err(self.error(
					Code::InvalidInteropAnnotation,
					onnx.span,
					"`@onnx` needs the operator name as a string",
				));
			};
			if domain == "ai.onnx" {
				domain.clear();
			}
			// interop §2.2: hyper-parameters whose meaning differs from the operator's
			if let Some(condition) = annotation(op, "onnx_decompose_if") {
				let condition_args = arguments(condition);
				let [(None, expr)] = condition_args.as_slice() else {
					return Err(self.error(
						Code::InvalidInteropAnnotation,
						condition.span,
						"`@onnx_decompose_if` needs one condition",
					));
				};
				match self.annotation_value(unit, definition, names, expr)? {
					Value::Bool(Some(true)) if has_decomposition => return Ok(decompose(std)),
					Value::Bool(Some(true)) => return self.custom(&name, String::new(), span),
					Value::Bool(Some(false)) => {}
					_ => {
						return Err(self.error(
							Code::InvalidInteropAnnotation,
							expr.span,
							"the condition of `@onnx_decompose_if` must be a static `bool`",
						));
					}
				}
			}
			if domain.is_empty() {
				// interop §2.2: `version` is the opset that introduced the op
				if version.is_some_and(|version| version > self.options.opset) {
					if has_decomposition {
						return Ok(decompose(std));
					}
					return self.custom(&name, String::new(), span);
				}
			} else {
				let version = version.unwrap_or(1);
				let entry = self.domains.entry(domain.clone()).or_insert(version);
				*entry = (*entry).max(version);
			}
			return Ok(Mapping::Operator { op_type, domain });
		}
		if has_decomposition {
			return Ok(decompose(std));
		}
		self.custom(&name, String::new(), span)
	}

	/// A custom op (interop §4.6), or an error if custom ops are disabled (interop §6).
	fn custom(&mut self, name: &str, domain: String, span: Span) -> Lower<Mapping> {
		if !self.options.custom_ops {
			return Err(self.report(
				sinnd::diag::Diagnostic::new(
					Code::NoOnnxMapping,
					span,
					format!("op `{name}` has no ONNX mapping and custom ops are disabled"),
				)
				.with_help("add `@onnx(...)` to the op, or export without `--no-custom-ops`"),
			));
		}
		let domain = if domain.is_empty() { CUSTOM_DOMAIN.to_owned() } else { domain };
		self.warn(
			Code::CustomOpExported,
			span,
			format!("op `{name}` has no ONNX mapping; exported as custom op `{domain}.{name}`"),
		);
		self.domains.entry(domain.clone()).or_insert(1);
		Ok(Mapping::Custom { op_type: name.to_owned(), domain })
	}

	/// Evaluates an annotation argument over the static names of the call.
	pub fn annotation_value(
		&mut self,
		unit: &Unit,
		definition: DefinitionId,
		names: &[(String, Value)],
		expr: &Expr,
	) -> Lower<Value> {
		evaluate(&unit.program, definition.module, names, expr).map_err(|error| {
			let name = unit.program.definition(definition).map_or("?", |d| d.name.name.as_str());
			self.error(
				Code::InvalidInteropAnnotation,
				error.span,
				format!("the interop annotation of `{name}` cannot be evaluated: {}", error.kind),
			)
		})
	}

	/// The node inputs from `@onnx_inputs`, and the names it uses; `None` without the annotation.
	pub fn input_specs(
		&mut self,
		unit: &Unit,
		definition: DefinitionId,
		names: &[(String, Value)],
		tensor_inputs: &[String],
		params: &[String],
	) -> Lower<Option<(Vec<InputSpec>, Vec<String>)>> {
		let Some(op) = unit.program.definition(definition) else { return Ok(None) };
		let Some(inputs) = annotation(op, "onnx_inputs") else { return Ok(None) };
		let mut specs = Vec::new();
		let mut used = Vec::new();
		for (_, expr) in arguments(inputs) {
			sinnd::ast::collect_names(expr, &mut used);
			let spec = match &expr.kind {
				ExprKind::Name(name) if tensor_inputs.contains(name) => {
					InputSpec::Tensor(name.clone())
				}
				ExprKind::Name(name) if params.contains(name) => InputSpec::Param(name.clone()),
				ExprKind::Nothing => InputSpec::Empty,
				ExprKind::Name(name)
					if is_body_param(op, name) && !names.iter().any(|(known, _)| known == name) =>
				{
					// a `param` of an inactive branch (interop §2.2)
					InputSpec::Empty
				}
				_ => match self.annotation_value(unit, definition, names, expr)? {
					Value::Nothing => InputSpec::Empty,
					value => InputSpec::Static(value),
				},
			};
			specs.push(spec);
		}
		Ok(Some((specs, used)))
	}

	/// The attributes of an op node (interop §2.2, §4.5): from `@onnx_attr`, else every
	/// hyper-parameter not in `used`.
	pub fn attributes(
		&mut self,
		unit: &Unit,
		node: &sinnd::graph::Node,
		used: &[String],
		int_type: DataType,
	) -> Lower<Vec<AttributeProto>> {
		let sinnd::graph::NodeKind::Op { definition, hparams, statics, .. } = &node.kind else {
			return Ok(Vec::new());
		};
		let (definition, span) = (*definition, node.span);
		let names: Vec<(String, Value)> = hparams.iter().chain(statics).cloned().collect();
		let names = names.as_slice();
		let Some(op) = unit.program.definition(definition) else { return Ok(Vec::new()) };
		let mut values: Vec<(String, Value)> = Vec::new();
		match annotation(op, "onnx_attr") {
			Some(attrs) => {
				for (name, expr) in arguments(attrs) {
					let Some(name) = name else { continue };
					let value = self.annotation_value(unit, definition, names, expr)?;
					values.push((name.to_owned(), value));
				}
			}
			None => {
				for (name, value) in hparams {
					if !used.contains(name) {
						values.push((name.clone(), value.clone()));
					}
				}
			}
		}
		let mut attributes = Vec::with_capacity(values.len());
		for (name, value) in values {
			// the static names of an op body are unknown only where a rank is (spec §5.3)
			if contains_unknown(&value) {
				return Err(self.error(
					Code::ExportNeedsRank,
					span,
					format!(
						"the attribute `{name}` of `{}` needs the rank of its inputs, which is unknown",
						op.name.name
					),
				));
			}
			if let Some(attribute) = self.attribute_of(&name, &value, int_type, span)? {
				attributes.push(attribute);
			}
		}
		Ok(attributes)
	}

	/// One attribute (interop §4.5); `None` for `nothing`.
	pub fn attribute_of(
		&mut self,
		name: &str,
		value: &Value,
		int_type: DataType,
		span: Span,
	) -> Lower<Option<AttributeProto>> {
		let concrete = |exporter: &mut Self| {
			exporter.error(
				Code::ExportNeedsConcrete,
				span,
				format!("the attribute `{name}` needs a concrete value, found `{value}`"),
			)
		};
		if name == "value" {
			return match self.constant_tensor(value, int_type) {
				Some(tensor) => Ok(Some(AttributeProto::tensor(name, tensor))),
				None => Err(concrete(self)),
			};
		}
		Ok(Some(match value {
			Value::Nothing => return Ok(None),
			Value::Int(Int::Concrete(int)) => AttributeProto::int(name, *int),
			Value::Float(FloatValue::Concrete(float)) => AttributeProto::float(name, *float as f32),
			Value::Bool(Some(flag)) => AttributeProto::int(name, i64::from(*flag)),
			Value::Str(text) | Value::Symbol(text) => AttributeProto::string(name, text),
			Value::Shape(shape) => {
				match shape.dims().and_then(|dims| dims.iter().map(Int::concrete).collect()) {
					Some(ints) => AttributeProto::ints(name, ints),
					None => return Err(concrete(self)),
				}
			}
			Value::Tuple(items) => {
				if let Some(ints) =
					items.iter().map(Value::concrete_int).collect::<Option<Vec<_>>>()
				{
					AttributeProto::ints(name, ints)
				} else if let Some(floats) = items.iter().map(float_of).collect::<Option<Vec<_>>>()
				{
					AttributeProto::floats(name, floats)
				} else if let Some(strings) =
					items.iter().map(string_of).collect::<Option<Vec<_>>>()
				{
					AttributeProto::strings(name, &strings)
				} else {
					return Err(concrete(self));
				}
			}
			_ => return Err(concrete(self)),
		}))
	}

	/// The tensor of the `value` attribute of `Constant` and `ConstantOfShape` (interop §2.3):
	/// bools are `bool`, floats the real type, ints `int_type`.
	fn constant_tensor(&self, value: &Value, int_type: DataType) -> Option<TensorProto> {
		let mut dims = Vec::new();
		let mut flat = Vec::new();
		flatten(value, 0, &mut dims, &mut flat)?;
		let real = self.options.real_type;
		let values = if flat.iter().all(|v| matches!(v, Value::Bool(Some(_)))) && !flat.is_empty() {
			let bools = flat.iter().map(|v| matches!(v, Value::Bool(Some(true)))).collect();
			(DataType::BOOL, super::weights::Values::Bool(bools))
		} else if let Some(ints) = flat.iter().map(Value::concrete_int).collect::<Option<Vec<_>>>()
		{
			(int_type, super::weights::Values::Int(ints))
		} else {
			let floats = flat.iter().map(float_of).collect::<Option<Vec<_>>>()?;
			(real, super::weights::Values::Float(floats.into_iter().map(f64::from).collect()))
		};
		Some(super::weights::tensor(values.0, dims, &values.1))
	}
}

fn contains_unknown(value: &Value) -> bool {
	match value {
		Value::Unknown => true,
		Value::Tuple(items) => items.iter().any(contains_unknown),
		_ => false,
	}
}

/// The rectangular dims and flat values of a nested tuple (spec §6.5).
fn flatten(value: &Value, depth: usize, dims: &mut Vec<i64>, flat: &mut Vec<Value>) -> Option<()> {
	match value {
		Value::Tuple(items) => {
			let length = items.len() as i64;
			match dims.get(depth) {
				Some(&known) if known != length => return None,
				Some(_) => {}
				None => dims.push(length),
			}
			for item in items {
				flatten(item, depth + 1, dims, flat)?;
			}
			Some(())
		}
		scalar => {
			if depth != dims.len() {
				return None;
			}
			flat.push(scalar.clone());
			Some(())
		}
	}
}

fn float_of(value: &Value) -> Option<f32> {
	match value {
		Value::Float(FloatValue::Concrete(float)) => Some(*float as f32),
		Value::Int(Int::Concrete(int)) => Some(*int as f32),
		_ => None,
	}
}

/// Returns `true` if the body of `op` declares a `param` or `state` named `name`.
fn is_body_param(op: &sinnd::ast::Definition, name: &str) -> bool {
	use sinnd::ast::{Conditional, Else, Stmt, StmtKind};
	fn branches(conditional: &Conditional, name: &str) -> bool {
		search(&conditional.then_body.stmts, name)
			|| match &conditional.else_branch {
				Some(Else::Block(block)) => search(&block.stmts, name),
				Some(Else::Chain(chain)) => branches(chain, name),
				None => false,
			}
	}
	fn search(stmts: &[Stmt], name: &str) -> bool {
		stmts.iter().any(|stmt| match &stmt.kind {
			StmtKind::Param { name: declared, .. } => declared.name == name,
			StmtKind::If(conditional) => branches(conditional, name),
			_ => false,
		})
	}
	op.body.as_ref().is_some_and(|body| search(&body.stmts, name))
}
