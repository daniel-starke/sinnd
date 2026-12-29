//! The ONNX operators of the standard library, read from its `@onnx` annotations (interop §2.2),
//! and the mapping of one ONNX node back to a std op call (interop §5.1). For every candidate op
//! with the node's operator, the node inputs are matched with `@onnx_inputs` (or the default
//! order: tensor inputs, then `param`s and `state`s), the hyper-parameters are solved from the
//! attributes and static inputs ([`super::solve`]), and the call is elaborated with
//! [`sinnd::elaborate::elaborate_op`]. The candidate is taken only if its annotations, evaluated
//! forward as the exporter does, give the node's attributes and static inputs back; absent ONNX
//! attributes count with their ONNX defaults ([`super::attrs::default`]).

use super::attrs::{Attr, current_spelling, default};
use super::fold::{Folded, Item};
use crate::onnx::{AttributeProto, NodeProto};
use sinnd::ast::{Definition, DefinitionKind, Else, Expr, ExprKind, ParamKind, Stmt, StmtKind};
use sinnd::diag::Diagnostics;
use sinnd::elaborate::{LayerInput, elaborate_op};
use sinnd::graph::{Graph, NodeKind};
use sinnd::interop::{annotation, arguments, evaluate};
use sinnd::modules::{DefinitionId, ModuleKey, Program, StdModule};
use sinnd::semantics::Semantics;
use sinnd::semantics::types::TypeSpec;
use sinnd::solve::{Solver, coerce, loose_eq};
use sinnd::statics::{FloatExpr, FloatValue, Int, ShapeValue, Value};
use std::collections::BTreeMap;

/// Ops the importer maps with own rules (interop §4.3): the recurrent layers, whose weights the
/// exporter repacks.
const OWN_RULES: &[&str] = &["RNN", "GRU", "LSTM"];

/// What the importer knows about one node input.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct InputFact {
	/// The input names a value.
	pub present: bool,
	pub shape: ShapeValue,
	pub folded: Option<Folded>,
	/// An initializer or graph input that may become a `param` or `state` (interop §5.1).
	pub weight: bool,
}

/// How a node input is used by the mapped op call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Use {
	/// The tensor input of this name (an element of it, for a variadic input).
	Tensor(String),
	Param(String, ParamKind),
	/// A static value of the call (interop §2.2); the input is folded away.
	Static,
	Unused,
}

/// A node mapped to a std op call.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Mapped {
	pub op: DefinitionId,
	pub module: StdModule,
	pub name: String,
	/// The hyper-parameters to write, without those equal to their defaults.
	pub hparams: Vec<(String, Value)>,
	/// Every hyper-parameter with its elaborated value.
	pub all: Vec<(String, Value)>,
	/// How every node input is used.
	pub uses: Vec<Use>,
	/// The shapes of the op outputs, one per tensor of a variadic output.
	pub outputs: Vec<ShapeValue>,
}

/// One input slot of an op from its interop annotations.
enum Spec<'a> {
	Tensor { name: &'a str, variadic: bool, optional: bool },
	Param(&'a str),
	Empty,
	Static(&'a Expr),
}

/// The `param` and `state` declarations of an op body with the static conditions they are in.
fn params_of(stmts: &[Stmt], conditions: &mut Vec<(Expr, bool)>, out: &mut Vec<Declared>) {
	for stmt in stmts {
		match &stmt.kind {
			StmtKind::Param { kind, name, shape } => out.push(Declared {
				name: name.name.clone(),
				kind: *kind,
				shape: shape.clone(),
				conditions: conditions.clone(),
			}),
			StmtKind::If(conditional) => {
				let mut current = Some(conditional);
				let mut negated = Vec::new();
				while let Some(branch) = current {
					conditions.extend(negated.iter().cloned());
					conditions.push((branch.condition.clone(), true));
					params_of(&branch.then_body.stmts, conditions, out);
					conditions.pop();
					conditions.truncate(conditions.len() - negated.len());
					negated.push((branch.condition.clone(), false));
					current = match &branch.else_branch {
						Some(Else::Block(block)) => {
							conditions.extend(negated.iter().cloned());
							params_of(&block.stmts, conditions, out);
							conditions.truncate(conditions.len() - negated.len());
							None
						}
						Some(Else::Chain(chain)) => Some(chain),
						None => None,
					};
				}
			}
			_ => {}
		}
	}
}

#[derive(Debug, Clone)]
struct Declared {
	name: String,
	kind: ParamKind,
	shape: Option<sinnd::ast::Shape>,
	conditions: Vec<(Expr, bool)>,
}

/// The std program and its ops by ONNX operator.
pub(crate) struct Catalog {
	pub program: Program,
	pub semantics: Semantics,
	by_type: BTreeMap<String, Vec<DefinitionId>>,
	cache: BTreeMap<String, Option<Mapped>>,
}

/// The module of a std definition.
pub(crate) fn std_module(program: &Program, id: DefinitionId) -> Option<StdModule> {
	match program.module(id.module)?.key {
		ModuleKey::Std(module) => Some(module),
		ModuleKey::File(_) => None,
	}
}

fn string_value(value: &Value) -> Option<&str> {
	match value {
		Value::Str(text) | Value::Symbol(text) => Some(text),
		_ => None,
	}
}

impl Catalog {
	pub fn new(program: Program, semantics: Semantics) -> Catalog {
		let mut by_type: BTreeMap<String, Vec<DefinitionId>> = BTreeMap::new();
		for id in program.definition_ids() {
			let Some(definition) = program.definition(id) else { continue };
			if definition.kind != DefinitionKind::Op
				|| std_module(&program, id).is_none()
				|| OWN_RULES.contains(&definition.name.name.as_str())
			{
				continue;
			}
			let Some(onnx) = annotation(definition, "onnx") else { continue };
			let mut op_type = None;
			let mut standard = true;
			for (name, expr) in arguments(onnx) {
				let Ok(value) = evaluate(&program, id.module, &[], expr) else { continue };
				match name {
					None => op_type = string_value(&value).map(str::to_owned),
					Some("domain") => {
						standard = matches!(string_value(&value), Some("" | "ai.onnx"))
					}
					_ => {}
				}
			}
			if let (Some(op_type), true) = (op_type, standard) {
				by_type.entry(op_type).or_default().push(id);
			}
		}
		Catalog { program, semantics, by_type, cache: BTreeMap::new() }
	}

	/// Returns `true` if some std op maps to the default-domain operator `op_type`.
	pub fn knows(&self, op_type: &str) -> bool {
		self.by_type.contains_key(op_type)
	}

	/// Maps a default-domain node to the first std op whose annotations give it back. Ops with an
	/// output for every named node output come first (`MaxPoolIndexed` before `MaxPool` for a
	/// `MaxPool` with indices); the others still map, and unused extra outputs are dropped.
	///
	/// @param[in] node - the node
	/// @param[in] facts - what is known about each node input
	/// @param[in] opset - the opset of the default domain
	pub fn map(&mut self, node: &NodeProto, facts: &[InputFact], opset: i64) -> Option<Mapped> {
		let normalized = resize_with_axes(node, facts)
			.or_else(|| dft_with_axis(node, facts, opset))
			.or_else(|| reshape_with_dims(node, facts));
		let (node, facts) = match &normalized {
			Some((node, facts)) => (node, facts.as_slice()),
			None => (node, facts),
		};
		let float_range = range_with_float_step(node, facts);
		let facts = float_range.as_deref().unwrap_or(facts);
		let named = node.output.iter().filter(|name| !name.is_empty()).count();
		let key = format!("{}|{:?}|{:?}|{named}", node.op_type, node.attribute, facts);
		if let Some(known) = self.cache.get(&key) {
			return known.clone();
		}
		let mut candidates = self.by_type.get(&node.op_type).cloned().unwrap_or_default();
		let program = &self.program;
		candidates.sort_by_key(|&id| {
			program.definition(id).is_none_or(|op| op.signature.outputs.len() < named)
		});
		let mapped = candidates.into_iter().find_map(|id| self.try_candidate(id, node, facts));
		self.cache.insert(key, mapped.clone());
		mapped
	}

	fn try_candidate(
		&self,
		id: DefinitionId,
		node: &NodeProto,
		facts: &[InputFact],
	) -> Option<Mapped> {
		let program = &self.program;
		let op = program.definition(id)?;
		let module = std_module(program, id)?;
		let mut declared = Vec::new();
		if let Some(body) = &op.body {
			params_of(&body.stmts, &mut Vec::new(), &mut declared);
		}
		let specs = specs_of(op, &declared)?;
		let attributes: BTreeMap<&str, Attr> = node
			.attribute
			.iter()
			.map(|a| (a.name.as_str(), current_spelling(&node.op_type, &a.name, Attr::of(a))))
			.collect();
		let spatial = spatial_axes(facts, &attributes);
		let weight_dims = facts.get(1).and_then(|fact| fact.shape.dims().map(<[Int]>::to_vec));
		let default_of = |name: &str| -> Option<Attr> {
			if matches!(node.op_type.as_str(), "Conv" | "ConvTranspose" | "DeformConv")
				&& name == "kernel_shape"
			{
				// ONNX infers the kernel from the weight
				let dims = weight_dims.as_ref()?;
				let kernel: Option<Vec<i64>> = dims.get(2..)?.iter().map(Int::concrete).collect();
				return kernel.map(Attr::Ints);
			}
			default(&node.op_type, name, spatial)
		};
		// match the node inputs with the slots of the op
		let mut solver = Solver::new(program, id.module, op);
		let mut uses = vec![Use::Unused; facts.len()];
		let mut tensor_inputs: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
		let mut statics = Vec::new();
		// the conditions of the params the node has
		let mut holding: Vec<&(Expr, bool)> = Vec::new();
		let mut position = 0usize;
		let remaining_slots = |index: usize| specs.len().saturating_sub(index + 1);
		for (index, spec) in specs.iter().enumerate() {
			match spec {
				Spec::Tensor { name, variadic: true, .. } => {
					let count = facts.len().saturating_sub(position + remaining_slots(index));
					for offset in 0..count {
						let at = position + offset;
						if !facts.get(at)?.present {
							return None;
						}
						uses[at] = Use::Tensor((*name).to_owned());
						tensor_inputs.entry(name).or_default().push(at);
					}
					position += count;
				}
				Spec::Tensor { name, optional, .. } => {
					match facts.get(position).filter(|fact| fact.present) {
						Some(_) => {
							uses[position] = Use::Tensor((*name).to_owned());
							tensor_inputs.entry(name).or_default().push(position);
						}
						None if *optional => {}
						None => return None,
					}
					position += 1;
				}
				Spec::Param(name) => {
					let present = facts.get(position).filter(|fact| fact.present);
					let param = declared.iter().find(|d| d.name == *name)?;
					if let Some(fact) = present {
						if !fact.weight {
							return None;
						}
						uses[position] = Use::Param((*name).to_owned(), param.kind);
						// hyper-parameters that only shapes mention (`out` of `Conv`)
						if let (Some(shape), Some(dims)) = (&param.shape, fact.shape.dims())
							&& !unify_param_dims(&mut solver, &shape.dims, dims)
						{
							return None;
						}
					}
					// a param of a static branch is there iff its conditions hold
					if present.is_some() {
						for (condition, polarity) in &param.conditions {
							if !solver.unify(condition, &Value::Bool(Some(*polarity))) {
								return None;
							}
						}
						holding.extend(&param.conditions);
					} else {
						// the condition that no param before it shows to hold is the false one
						let open: Vec<&(Expr, bool)> =
							param.conditions.iter().filter(|c| !holding.contains(c)).collect();
						match open.as_slice() {
							[] => return None,
							[(condition, polarity)]
								if !solver.unify(condition, &Value::Bool(Some(!polarity))) =>
							{
								return None;
							}
							_ => {}
						}
					}
					position += 1;
				}
				Spec::Empty => {
					if facts.get(position).is_some_and(|fact| fact.present) {
						return None;
					}
					position += 1;
				}
				Spec::Static(expr) => {
					match facts.get(position).filter(|fact| fact.present) {
						Some(fact) => {
							let value = fact.folded.as_ref()?.to_value()?;
							if !solver.unify(expr, &value) {
								return None;
							}
							uses[position] = Use::Static;
							statics.push((position, *expr));
						}
						None => {
							if !solver.unify(expr, &Value::Nothing) {
								return None;
							}
						}
					}
					position += 1;
				}
			}
		}
		if facts.iter().skip(position).any(|fact| fact.present) {
			return None;
		}
		// attributes
		let attr_annotation = annotation(op, "onnx_attr");
		let mut used_names = Vec::new();
		if let Some(inputs) = annotation(op, "onnx_inputs") {
			for (_, expr) in arguments(inputs) {
				sinnd::ast::collect_names(expr, &mut used_names);
			}
		}
		match attr_annotation {
			Some(attrs) => {
				for (name, expr) in arguments(attrs) {
					let Some(name) = name else { continue };
					let given = attributes.get(name).cloned().or_else(|| default_of(name));
					if let Some(value) = given.as_ref().and_then(Attr::to_value)
						&& !solver.unify(expr, &value)
					{
						return None;
					}
				}
			}
			None => {
				for (name, attr) in &attributes {
					let is_hparam = op.signature.hparams.iter().any(|h| h.name.name == *name);
					if is_hparam && !used_names.iter().any(|used| used == name) {
						let value = attr.to_value()?;
						let expr = Expr { kind: ExprKind::Name((*name).to_owned()), span: op.span };
						if !solver.unify(&expr, &value) {
							return None;
						}
					}
				}
			}
		}
		let defaults: BTreeMap<&str, bool> = op
			.signature
			.hparams
			.iter()
			.map(|h| (h.name.name.as_str(), h.default.is_some()))
			.collect();
		let mut hparams = solver.finish(&defaults)?;
		hparams.retain(|(name, _)| defaults.contains_key(name.as_str()));
		// elaborate the call and check it forward
		let inputs = layer_inputs(op, &tensor_inputs, facts);
		let mut diagnostics = Diagnostics::new();
		let graph =
			elaborate_op(program, &self.semantics, id, &inputs, &hparams, &mut diagnostics)?;
		if diagnostics.has_errors() {
			return None;
		}
		let (all_hparams, op_statics, params) = graph.nodes.iter().find_map(|n| match &n.kind {
			NodeKind::Op { hparams, statics, params, .. } => {
				Some((hparams.clone(), statics.clone(), params.clone()))
			}
			_ => None,
		})?;
		let matched: Vec<&str> = uses
			.iter()
			.filter_map(|u| match u {
				Use::Param(name, _) => Some(name.as_str()),
				_ => None,
			})
			.collect();
		if params.len() != matched.len()
			|| params.iter().any(|(name, _)| !matched.contains(&name.as_str()))
		{
			return None;
		}
		// a param shape with variadic dims was only matched at its ends
		for (position, used) in uses.iter().enumerate() {
			let Use::Param(name, _) = used else { continue };
			let elaborated = params
				.iter()
				.find(|(param, _)| param == name)
				.and_then(|(_, value)| graph.value(*value))
				.and_then(|info| info.shape.dims());
			let actual = facts.get(position).and_then(|fact| fact.shape.dims());
			if let (Some(elaborated), Some(actual)) = (elaborated, actual)
				&& !concrete_dims_agree(elaborated, actual)
			{
				return None;
			}
		}
		let names: Vec<(String, Value)> = all_hparams.iter().chain(&op_statics).cloned().collect();
		if !self.forward_matches(
			id,
			node,
			&attributes,
			&names,
			&all_hparams,
			&used_names,
			&default_of,
		) {
			return None;
		}
		for (position, expr) in &statics {
			let forward = evaluate(program, id.module, &names, expr).ok()?;
			let source = facts.get(*position)?.folded.as_ref()?;
			if !static_matches(&forward, source, node.op_type == "Reshape") {
				return None;
			}
		}
		let outputs = graph_outputs(&graph);
		let hparams = readable_hparams(program, id, op, &hparams, &names);
		Some(Mapped {
			op: id,
			module,
			name: op.name.name.clone(),
			hparams,
			all: all_hparams,
			uses,
			outputs,
		})
	}

	/// The attributes the annotations give for the elaborated call equal those of the node.
	#[allow(clippy::too_many_arguments)]
	fn forward_matches(
		&self,
		id: DefinitionId,
		node: &NodeProto,
		attributes: &BTreeMap<&str, Attr>,
		names: &[(String, Value)],
		hparams: &[(String, Value)],
		used_names: &[String],
		default_of: &dyn Fn(&str) -> Option<Attr>,
	) -> bool {
		let Some(op) = self.program.definition(id) else { return false };
		// interop §2.2: the exporter never writes the operator where the condition holds
		if let Some(condition) = annotation(op, "onnx_decompose_if") {
			let condition_args = arguments(condition);
			let [(None, expr)] = condition_args.as_slice() else { return false };
			if !matches!(
				evaluate(&self.program, id.module, names, expr),
				Ok(Value::Bool(Some(false)))
			) {
				return false;
			}
		}
		let mut forward: BTreeMap<String, Attr> = BTreeMap::new();
		let values: Vec<(String, Value)> = match annotation(op, "onnx_attr") {
			Some(attrs) => {
				let mut values = Vec::new();
				for (name, expr) in arguments(attrs) {
					let Some(name) = name else { continue };
					match evaluate(&self.program, id.module, names, expr) {
						Ok(value) => values.push((name.to_owned(), value)),
						Err(_) => return false,
					}
				}
				values
			}
			None => {
				hparams.iter().filter(|(name, _)| !used_names.contains(name)).cloned().collect()
			}
		};
		for (name, value) in values {
			match attribute_of(&name, &value) {
				Some(Some(attr)) => {
					forward.insert(name, attr);
				}
				Some(None) => {}
				None => return false,
			}
		}
		if node.op_type == "Reshape" {
			// the exporter keeps a literal 0 dim with `allowzero` (interop §3.3)
			let zero = names.iter().any(|(name, value)| {
				name == "shape"
					&& matches!(value, Value::Shape(shape) if shape.dims().is_some_and(|d| d.contains(&Int::Concrete(0))))
			});
			if zero {
				forward.insert("allowzero".to_owned(), Attr::Int(1));
			}
		}
		let mut keys: Vec<&str> = forward.keys().map(String::as_str).collect();
		keys.extend(attributes.keys().copied());
		keys.sort_unstable();
		keys.dedup();
		keys.into_iter().all(|name| {
			let ours = forward.get(name).cloned().or_else(|| default_of(name));
			let theirs = attributes.get(name).cloned().or_else(|| default_of(name));
			match (ours, theirs) {
				(None, None) => true,
				(Some(a), Some(b)) => a.same(&b),
				_ => false,
			}
		})
	}
}

/// The slots of an op: `@onnx_inputs`, else the tensor inputs, then `param`s and `state`s.
/// Unifies the declared dims of a `param` with the dims of its ONNX weight. Dims after a variadic
/// one (`[C, unit_dims...]` of `PReLU`) are matched from the end; the variadic dims themselves are
/// checked after elaboration.
fn unify_param_dims(solver: &mut Solver, declared: &[sinnd::ast::Dim], actual: &[Int]) -> bool {
	let is_variadic = |dim: &sinnd::ast::Dim| {
		matches!(dim, sinnd::ast::Dim::Variadic(_) | sinnd::ast::Dim::Any(_))
	};
	let (front, back) = match declared.iter().position(is_variadic) {
		Some(at) => {
			let back = declared.get(at + 1..).unwrap_or_default();
			if back.iter().any(is_variadic) || actual.len() < at + back.len() {
				return false;
			}
			let actual_back = actual.get(actual.len() - back.len()..).unwrap_or_default();
			(
				declared.get(..at).unwrap_or_default().iter().zip(actual),
				back.iter().zip(actual_back),
			)
		}
		None if declared.len() == actual.len() => (declared.iter().zip(actual), [].iter().zip(&[])),
		None => return false,
	};
	front.chain(back).all(|(dim, actual)| match dim {
		sinnd::ast::Dim::Expr(expr) if !matches!(actual, Int::Unknown) => {
			solver.unify(expr, &Value::Int(actual.clone()))
		}
		_ => true,
	})
}

/// Two shapes have the same rank and agree in every dim that both know concretely.
fn concrete_dims_agree(a: &[Int], b: &[Int]) -> bool {
	a.len() == b.len()
		&& a.iter().zip(b).all(|pair| match pair {
			(Int::Concrete(x), Int::Concrete(y)) => x == y,
			_ => true,
		})
}

fn specs_of<'a>(op: &'a Definition, declared: &'a [Declared]) -> Option<Vec<Spec<'a>>> {
	let tensor = |name: &str| op.signature.inputs.iter().find(|input| input.name.name == name);
	let Some(inputs) = annotation(op, "onnx_inputs") else {
		let mut specs: Vec<Spec<'a>> = op
			.signature
			.inputs
			.iter()
			.map(|input| Spec::Tensor {
				name: &input.name.name,
				variadic: input.variadic,
				optional: input.optional,
			})
			.collect();
		specs.extend(declared.iter().map(|d| Spec::Param(&d.name)));
		return Some(specs);
	};
	let mut specs = Vec::new();
	for (_, expr) in arguments(inputs) {
		specs.push(match &expr.kind {
			ExprKind::Name(name) if tensor(name).is_some() => {
				let input = tensor(name)?;
				Spec::Tensor {
					name: &input.name.name,
					variadic: input.variadic,
					optional: input.optional,
				}
			}
			ExprKind::Name(name) if declared.iter().any(|d| d.name == *name) => {
				let declared = declared.iter().find(|d| d.name == *name)?;
				Spec::Param(&declared.name)
			}
			ExprKind::Nothing => Spec::Empty,
			_ => Spec::Static(expr),
		});
	}
	Some(specs)
}

/// The number of spatial axes of a convolution or pool: from the rank of the input or weight,
/// else from `kernel_shape`.
fn spatial_axes(facts: &[InputFact], attributes: &BTreeMap<&str, Attr>) -> Option<usize> {
	for fact in facts.iter().take(2) {
		if let Some(rank) = fact.shape.dims().map(<[Int]>::len).filter(|&rank| rank >= 2) {
			return Some(rank - 2);
		}
	}
	match attributes.get("kernel_shape") {
		Some(Attr::Ints(kernel)) => Some(kernel.len()),
		_ => None,
	}
}

fn layer_inputs(
	op: &Definition,
	tensor_inputs: &BTreeMap<&str, Vec<usize>>,
	facts: &[InputFact],
) -> Vec<LayerInput> {
	op.signature
		.inputs
		.iter()
		.map(|input| {
			let positions = tensor_inputs.get(input.name.name.as_str());
			let shapes: Vec<ShapeValue> = positions
				.map(|positions| {
					positions
						.iter()
						.filter_map(|&at| facts.get(at).map(|fact| fact.shape.clone()))
						.collect()
				})
				.unwrap_or_default();
			match (input.variadic, shapes.first()) {
				(true, _) => LayerInput::Variadic(shapes),
				(false, Some(shape)) => LayerInput::Tensor(shape.clone()),
				(false, None) => LayerInput::Absent,
			}
		})
		.collect()
}

/// The output shapes of an elaborated op call.
fn graph_outputs(graph: &Graph) -> Vec<ShapeValue> {
	graph
		.outputs
		.iter()
		.map(|(_, value)| {
			graph.value(*value).map_or_else(ShapeValue::unknown, |info| info.shape.clone())
		})
		.collect()
}

/// An attribute from a static value, as the exporter writes it (interop §4.5): `Some(None)` for
/// `nothing`, `None` if the value cannot be an attribute.
pub(crate) fn attribute_of(name: &str, value: &Value) -> Option<Option<Attr>> {
	if name == "value" {
		let mut dims = Vec::new();
		let mut flat = Vec::new();
		flatten(value, 0, &mut dims, &mut flat)?;
		let elements = if flat.iter().all(|v| matches!(v, Value::Bool(Some(_)))) && !flat.is_empty()
		{
			super::tensor::Elements::Bool(
				flat.iter().map(|v| matches!(v, Value::Bool(Some(true)))).collect(),
			)
		} else if let Some(ints) = flat.iter().map(Value::concrete_int).collect::<Option<Vec<_>>>()
		{
			super::tensor::Elements::Int(ints)
		} else {
			super::tensor::Elements::Float(flat.iter().map(float_of).collect::<Option<_>>()?)
		};
		return Some(Some(Attr::Tensor(super::tensor::TensorData { dims, elements })));
	}
	Some(Some(match value {
		Value::Nothing => return Some(None),
		Value::Int(Int::Concrete(int)) => Attr::Int(*int),
		Value::Float(FloatValue::Concrete(float)) => Attr::Float(*float),
		Value::Bool(Some(flag)) => Attr::Int(i64::from(*flag)),
		Value::Str(text) | Value::Symbol(text) => Attr::Str(text.clone()),
		Value::Shape(shape) => {
			Attr::Ints(shape.dims()?.iter().map(Int::concrete).collect::<Option<_>>()?)
		}
		Value::Tuple(items) => {
			if let Some(ints) = items.iter().map(Value::concrete_int).collect::<Option<Vec<_>>>() {
				Attr::Ints(ints)
			} else if let Some(floats) = items.iter().map(float_of).collect::<Option<Vec<_>>>() {
				Attr::Floats(floats)
			} else {
				Attr::Strings(
					items
						.iter()
						.map(|item| string_value(item).map(str::to_owned))
						.collect::<Option<_>>()?,
				)
			}
		}
		_ => return None,
	}))
}

fn float_of(value: &Value) -> Option<f64> {
	match value {
		Value::Float(FloatValue::Concrete(float)) => Some(*float),
		Value::Int(Int::Concrete(int)) => Some(*int as f64),
		_ => None,
	}
}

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

/// A static input value of the elaborated call equals the folded node input: `nothing` is no
/// input, `_` of a `Reshape` shape is `-1`.
fn static_matches(forward: &Value, source: &Folded, reshape: bool) -> bool {
	fn items(value: &Value, reshape: bool, out: &mut Vec<Item>) -> bool {
		match value {
			Value::Int(Int::Unknown) if reshape => out.push(Item::Int(Int::Concrete(-1))),
			Value::Int(Int::Unknown) => return false,
			Value::Int(int) => out.push(Item::Int(int.clone())),
			Value::Float(FloatValue::Concrete(float)) => out.push(Item::Float(*float)),
			Value::Bool(Some(flag)) => out.push(Item::Bool(*flag)),
			Value::Tuple(values) => return values.iter().all(|v| items(v, reshape, out)),
			Value::Shape(shape) => match shape.dims() {
				Some(dims) => {
					for dim in dims {
						if !items(&Value::Int(dim.clone()), reshape, out) {
							return false;
						}
					}
				}
				None => return false,
			},
			_ => return false,
		}
		true
	}
	let mut ours = Vec::new();
	if !items(forward, reshape, &mut ours) || ours.len() != source.items.len() {
		return false;
	}
	ours.iter().zip(&source.items).all(|(a, b)| {
		let as_value = |item: &Item| match item {
			Item::Int(int) => Value::Int(int.clone()),
			Item::Float(float) => Value::Float(FloatValue::Concrete(*float)),
			Item::SymbolicFloat(expr) => Value::Float(FloatValue::Symbolic(expr.clone())),
			Item::Bool(flag) => Value::Bool(Some(*flag)),
		};
		loose_eq(&as_value(a), &as_value(b))
	})
}

/// A `Reshape` whose shape copies dims of the input with 0 (no `allowzero`), with these dims
/// instead, the form of std `Reshape` (interop §3.3).
fn reshape_with_dims(node: &NodeProto, facts: &[InputFact]) -> Option<(NodeProto, Vec<InputFact>)> {
	let allows_zero =
		|attribute: &AttributeProto| attribute.name == "allowzero" && attribute.i != 0;
	if node.op_type != "Reshape" || node.attribute.iter().any(allows_zero) {
		return None;
	}
	let dims = facts.first()?.shape.dims()?.to_vec();
	let mut facts = facts.to_vec();
	let target = facts.get_mut(1)?.folded.as_mut()?;
	let mut copied = false;
	for (axis, item) in target.items.iter_mut().enumerate() {
		if *item == Item::Int(Int::Concrete(0)) {
			let dim =
				dims.get(axis).filter(|dim| !dim.is_unknown() && dim.concrete() != Some(0))?;
			*item = Item::Int(dim.clone());
			copied = true;
		}
	}
	copied.then(|| (node.clone(), facts))
}

/// A `Resize` without `axes` whose scales or sizes keep the batch and channel dims, as
/// `Resize` with `axes` of the spatial dims, the form of std `Resize` (interop §4.3).
fn resize_with_axes(node: &NodeProto, facts: &[InputFact]) -> Option<(NodeProto, Vec<InputFact>)> {
	if node.op_type != "Resize" || node.attribute.iter().any(|attribute| attribute.name == "axes") {
		return None;
	}
	let dims = facts.first()?.shape.dims()?.to_vec();
	let rank = dims.len();
	if rank < 3 {
		return None;
	}
	let mut facts = facts.to_vec();
	let mut trimmed = false;
	for (index, fact) in facts.iter_mut().enumerate().skip(2) {
		let Some(folded) = fact.folded.as_mut().filter(|_| fact.present) else { continue };
		if folded.dims.len() != 1 || folded.items.len() != rank {
			return None;
		}
		let keeps = |position: usize| match (&folded.items[position], index) {
			(Item::Float(scale), 2) => *scale == 1.0,
			(Item::Int(Int::Concrete(1)), 2) => true,
			(Item::Int(size), 3) => *size == dims[position],
			_ => false,
		};
		if !(keeps(0) && keeps(1)) {
			return None;
		}
		*folded = Folded::vector(folded.items[2..].to_vec());
		fact.shape = ShapeValue::Ranked(vec![Int::Concrete(rank as i64 - 2)]);
		trimmed = true;
	}
	if !trimmed {
		return None;
	}
	let mut node = node.clone();
	let axes = (2..rank as i64).collect();
	node.attribute.push(crate::onnx::AttributeProto::ints("axes", axes));
	Some((node, facts))
}

/// A `DFT` without the input `axis` of opset 20 in the form of std `DFT`, which always has it
/// (interop §4.3): before, `axis` was an attribute (default 1); an absent input means -2.
fn dft_with_axis(
	node: &NodeProto,
	facts: &[InputFact],
	opset: i64,
) -> Option<(NodeProto, Vec<InputFact>)> {
	if node.op_type != "DFT" || facts.get(2).is_some_and(|fact| fact.present) {
		return None;
	}
	let mut node = node.clone();
	let axis = if opset < 20 {
		let attribute = node.attribute.iter().position(|attribute| attribute.name == "axis");
		attribute.map_or(1, |index| node.attribute.remove(index).i)
	} else {
		-2
	};
	let absent =
		InputFact { present: false, shape: ShapeValue::unknown(), folded: None, weight: false };
	let mut facts = facts.to_vec();
	facts.resize(2, absent);
	facts.push(InputFact {
		present: true,
		shape: ShapeValue::Ranked(Vec::new()),
		folded: Some(Folded::scalar(Item::Int(Int::Concrete(axis)))),
		weight: false,
	});
	Some((node, facts))
}

/// The inputs of a float `Range` with whole bounds as ints and a float step, the form
/// `arange(T, step=1.0)` of float positions: one float argument makes the result a float.
fn range_with_float_step(node: &NodeProto, facts: &[InputFact]) -> Option<Vec<InputFact>> {
	if node.op_type != "Range" || facts.len() != 3 {
		return None;
	}
	let whole = |item: &Item| match item {
		Item::Float(float) if float.fract() == 0.0 && float.abs() < 9.0e15 => {
			Some(Int::Concrete(*float as i64))
		}
		Item::SymbolicFloat(FloatExpr::Dim(dim)) => Some(Int::Symbolic(dim.clone())),
		_ => None,
	};
	let mut facts = facts.to_vec();
	for fact in facts.iter_mut().take(2) {
		let folded = fact.folded.as_mut()?;
		let [item] = folded.items.as_mut_slice() else { return None };
		*item = Item::Int(whole(item)?);
	}
	Some(facts)
}

/// The hyper-parameters of `op` that its body passes to `spread` (spec §6.4), such as the
/// `kernel` of `Conv`: a shorter tuple that spreads to the same values reads the same.
fn spread_hparams(op: &Definition) -> Vec<String> {
	fn visit(expr: &Expr, found: &mut Vec<String>) {
		if let ExprKind::Call { callee, args } = &expr.kind
			&& matches!(&callee.kind, ExprKind::Name(name) if name == "spread")
			&& let Some(sinnd::ast::Arg::Positional(first)) = args.items.first()
			&& let ExprKind::Name(name) = &first.kind
		{
			found.push(name.clone());
		}
	}
	fn walk(stmts: &[Stmt], found: &mut Vec<String>) {
		for stmt in stmts {
			match &stmt.kind {
				StmtKind::Let { value: sinnd::ast::Value::Expr(expr), .. } => visit(expr, found),
				StmtKind::If(conditional) => {
					let mut current = conditional;
					loop {
						walk(&current.then_body.stmts, found);
						match &current.else_branch {
							None => break,
							Some(Else::Block(block)) => {
								walk(&block.stmts, found);
								break;
							}
							Some(Else::Chain(next)) => current = next,
						}
					}
				}
				_ => {}
			}
		}
	}
	let mut found = Vec::new();
	if let Some(body) = &op.body {
		walk(&body.stmts, &mut found);
	}
	found
}

/// The shortest tuple that `spread` turns into `value` (spec §6.4): equal values become one, a
/// tuple of two equal halves its half.
fn shortest_spread(value: Value) -> Value {
	let Value::Tuple(items) = &value else { return value };
	if items.is_empty() {
		return value;
	}
	if items.iter().all(|item| loose_eq(item, &items[0])) {
		return items[0].clone();
	}
	let half = items.len() / 2;
	if items.len() % 2 == 0 && items[..half].iter().zip(&items[half..]).all(|(a, b)| loose_eq(a, b))
	{
		return shortest_spread(Value::Tuple(items[..half].to_vec()));
	}
	value
}

/// The hyper-parameters to write: those equal to their default are left out, and a tuple of
/// equal ints becomes the int (spec §5.2: a scalar is promoted to a tuple).
pub(crate) fn readable_hparams(
	program: &Program,
	id: DefinitionId,
	op: &Definition,
	solved: &[(String, Value)],
	names: &[(String, Value)],
) -> Vec<(String, Value)> {
	let mut result = Vec::new();
	let spread = spread_hparams(op);
	for hparam in &op.signature.hparams {
		let name = &hparam.name.name;
		let Some((_, value)) = solved.iter().find(|(solved, _)| solved == name) else { continue };
		let elaborated = names.iter().find(|(known, _)| known == name).map(|(_, v)| v);
		let spec = hparam.ty.as_ref().map_or(TypeSpec::Any, TypeSpec::from_ast);
		if spread.contains(name) {
			let value = match &spec {
				TypeSpec::Variadic(item) => prefer_ints_spread(value.clone(), item),
				_ => value.clone(),
			};
			let value = shortest_spread(value);
			let default = hparam
				.default
				.as_ref()
				.and_then(|default| evaluate(program, id.module, names, default).ok())
				.map(shortest_spread);
			if !default.is_some_and(|default| loose_eq(&default, &value)) {
				result.push((name.clone(), value));
			}
			continue;
		}
		if let (Some(default), Some(elaborated)) = (&hparam.default, elaborated) {
			let default = evaluate(program, id.module, names, default).ok();
			if let Some(default) = default.map(|d| coerce(promote(d, &spec), &spec))
				&& loose_eq(&default, elaborated)
				&& !(chooses_float(&spec) && is_int(&default) && !is_int(elaborated))
			{
				continue;
			}
		}
		let value = match &spec {
			TypeSpec::Tuple(items) => simplify(prefer_ints(value.clone(), items)),
			_ => value.clone(),
		};
		result.push((name.clone(), value));
	}
	result
}

/// A float for an `int | float` hyper-parameter differs from an equal int: `arange(T, step=1.0)`
/// gives floats.
fn chooses_float(spec: &TypeSpec) -> bool {
	matches!(spec, TypeSpec::Union(types)
		if types.contains(&TypeSpec::Int) && types.contains(&TypeSpec::Float))
}

fn is_int(value: &Value) -> bool {
	matches!(value, Value::Int(_))
}

/// A scalar default of a tuple type, promoted to the tuple (spec §5.2).
fn promote(value: Value, spec: &TypeSpec) -> Value {
	match (spec, &value) {
		(TypeSpec::Tuple(items), Value::Int(_) | Value::Float(_) | Value::Bool(_)) => {
			Value::Tuple(vec![value; items.len()])
		}
		_ => value,
	}
}

/// Turns the integral float slots of a tuple whose declared slot type is `int | float` (the
/// `scale` of `Resize`) into ints, so that `2.0` reads as `2` (spec §5.2: an int is accepted for a
/// float).
fn prefer_ints(value: Value, slots: &[TypeSpec]) -> Value {
	let Value::Tuple(items) = value else { return value };
	let accepts_int = |slot: &TypeSpec| match slot {
		TypeSpec::Union(alternatives) => alternatives.contains(&TypeSpec::Int),
		_ => false,
	};
	let items = items
		.into_iter()
		.zip(slots)
		.map(|(item, slot)| match item {
			Value::Float(FloatValue::Concrete(float))
				if accepts_int(slot) && float.fract() == 0.0 && float.abs() < 9.0e15 =>
			{
				Value::Int(Int::Concrete(float as i64))
			}
			item => item,
		})
		.collect();
	Value::Tuple(items)
}

/// [`prefer_ints`] for the elements of a variable-length tuple of type `item`.
fn prefer_ints_spread(value: Value, item: &TypeSpec) -> Value {
	let length = match &value {
		Value::Tuple(items) => items.len(),
		_ => return value,
	};
	prefer_ints(value, &vec![item.clone(); length])
}

fn simplify(value: Value) -> Value {
	match &value {
		Value::Tuple(items)
			if !items.is_empty()
				&& matches!(items[0], Value::Int(Int::Concrete(_)))
				&& items.iter().all(|item| *item == items[0]) =>
		{
			items[0].clone()
		}
		_ => value,
	}
}
