//! The nodes that elaboration adds for calls, operators, indexing, constants and parameters
//! (spec §8.5, §9, §10, §15.1), and the instances that own the parameters (spec §9.2).

use super::builder::{Builder, Home, Naming};
use super::{MAX_ELABORATION_DEPTH, MAX_ELABORATION_WORK, MAX_NODES};
use crate::ast::{
	BinaryOp, Block, Definition, Else, Expr, ExprKind, Ident, ParamKind, Stmt, StmtKind, UnaryOp,
};
use crate::diag::{Code, Diagnostic};
use crate::graph::{InstanceId, LayerValue, NodeId, NodeInput, NodeKind, ValueId};
use crate::modules::{DefinitionId, StdModule};
use crate::rearrange::SizedDim;
use crate::shapes::walker::Walker;
use crate::shapes::{LayerInfo, conflict};
use crate::source::Span;
use crate::statics::{
	EvalError, EvalErrorKind, LayerRef, ShapeValue, TensorIndex, TensorOperator, TensorRef, Value,
};

/// What the application of a definition gives the node of the call.
pub(crate) struct Applied {
	/// The tensors of every input, by input name: one per element of a variadic input, `None` for
	/// an absent optional input.
	inputs: Vec<(String, Vec<Option<TensorRef>>)>,
	hparams: Vec<(String, Value)>,
	/// Other static names of the body (spec §5.3).
	statics: Vec<(String, Value)>,
	/// The parameters of an op, with their shapes.
	params: Vec<(String, ParamKind, ShapeValue)>,
	outputs: Vec<String>,
}

/// The `std.core` op and the chart spelling of an operator (spec §8.5).
fn operator_op(operator: TensorOperator, operands: &[Value]) -> (&'static str, Option<String>) {
	let spelled = |op: BinaryOp| Some(op.as_str().to_owned());
	match operator {
		TensorOperator::Binary(op) => {
			let name = match op {
				// spec §8.1: tensor * tensor is MatMul, scaling with a static scalar is Mul
				BinaryOp::Mul if operands.iter().all(|v| matches!(v, Value::Tensor(_))) => "MatMul",
				BinaryOp::Mul | BinaryOp::DotMul(_) => "Mul",
				BinaryOp::Add | BinaryOp::DotAdd => "Add",
				BinaryOp::Sub | BinaryOp::DotSub => "Sub",
				BinaryOp::Div | BinaryOp::DotDiv => "Div",
				BinaryOp::DotPow | BinaryOp::Pow => "Pow",
				BinaryOp::DotEq | BinaryOp::Eq => "Equal",
				BinaryOp::DotNotEq(_) | BinaryOp::NotEq(_) => "NotEqual",
				BinaryOp::DotLess | BinaryOp::Less => "Less",
				BinaryOp::DotLessEq(_) | BinaryOp::LessEq(_) => "LessEqual",
				BinaryOp::DotGreater | BinaryOp::Greater => "Greater",
				BinaryOp::DotGreaterEq(_) | BinaryOp::GreaterEq(_) => "GreaterEqual",
				BinaryOp::DotAnd | BinaryOp::And => "And",
				BinaryOp::DotOr | BinaryOp::Or => "Or",
				BinaryOp::FloorDiv | BinaryOp::Rem => "Div",
			};
			(name, spelled(op))
		}
		TensorOperator::Unary(op) => {
			let name = match op {
				UnaryOp::Neg | UnaryOp::Plus => "Neg",
				UnaryOp::Not => "Not",
				UnaryOp::Sqrt => "sqrt",
			};
			(name, Some(op.as_str().to_owned()))
		}
		TensorOperator::Transpose => ("Transpose", Some("'".to_owned())),
		TensorOperator::Math(function) => (function.name(), None),
	}
}

/// Returns `true` if every dim of a shape is concrete (spec §7.4: shapes of `param`/`state`).
fn is_concrete(shape: &ShapeValue) -> bool {
	matches!(shape, ShapeValue::Ranked(dims) if dims.iter().all(|dim| dim.concrete().is_some()))
}

/// The expression without redundant parentheses.
fn strip_parens(mut expr: &Expr) -> &Expr {
	while let ExprKind::Paren(inner) = &expr.kind {
		expr = inner;
	}
	expr
}

/// Finds the declaration of the `param` or `state` `name` in a body, with the docstring after it
/// (spec §14).
fn param_in<'b>(block: &'b Block, name: &str) -> Option<(&'b Stmt, Option<&'b str>)> {
	block.stmts.iter().enumerate().find_map(|(index, stmt)| match &stmt.kind {
		StmtKind::Param { name: declared, .. } if declared.name == name => {
			let doc = match block.stmts.get(index + 1).map(|next| &next.kind) {
				Some(StmtKind::Doc(doc)) => Some(doc.value.as_str()),
				_ => None,
			};
			Some((stmt, doc))
		}
		StmtKind::If(conditional) => {
			let mut current = conditional;
			loop {
				if let Some(found) = param_in(&current.then_body, name) {
					return Some(found);
				}
				match &current.else_branch {
					None => return None,
					Some(Else::Block(block)) => return param_in(block, name),
					Some(Else::Chain(next)) => current = next,
				}
			}
		}
		StmtKind::Group { body, .. } => param_in(body, name),
		_ => None,
	})
}

impl Walker<'_, '_> {
	fn builder(&mut self) -> Option<&mut Builder> {
		self.store.graph.as_mut()
	}

	/// Checks the limits of elaboration before a statement; reports the first excess.
	pub(crate) fn within_limits(&mut self, span: Span) -> bool {
		let work = self.store.work;
		let Some(builder) = self.store.graph.as_mut() else { return true };
		if !builder.too_large && work <= MAX_ELABORATION_WORK {
			return true;
		}
		builder.too_large = true;
		let message = if work > MAX_ELABORATION_WORK {
			format!("the elaboration runs more than {MAX_ELABORATION_WORK} statements")
		} else {
			format!("the elaborated graph has more than {MAX_NODES} nodes")
		};
		self.report(
			Diagnostic::new(Code::GraphTooLarge, span, message)
				.with_note("the limit stops elaborations that do not end"),
		);
		false
	}

	pub(crate) fn recursion_too_deep(&mut self, id: DefinitionId, span: Span) {
		let name = self.ctx.program.definition(id).map(|d| d.name.name.clone()).unwrap_or_default();
		self.forward(
			Diagnostic::new(
				Code::RecursionTooDeep,
				span,
				format!("layers are applied more than {MAX_ELABORATION_DEPTH} levels deep"),
			)
			.with_note(format!("while applying `{name}`"))
			.with_help("a static condition must end the recursion (spec §5.4)"),
		);
	}

	// --- values ---

	/// The graph value of a tensor; a static scalar becomes a constant node (spec §8.5).
	fn graph_value(&mut self, value: &Value, span: Span) -> Option<ValueId> {
		match value {
			Value::Tensor(tensor) => self.store.graph.as_ref()?.value_of(*tensor),
			Value::Int(_) | Value::Float(_) | Value::Bool(_) => match self.constant(value, span) {
				Value::Tensor(tensor) => self.store.graph.as_ref()?.value_of(tensor),
				_ => None,
			},
			_ => None,
		}
	}

	/// A static scalar used as a tensor: a constant of shape `[]` (spec §6.1, §8.5).
	pub(crate) fn constant(&mut self, scalar: &Value, span: Span) -> Value {
		let tensor = self.new_tensor(ShapeValue::Ranked(Vec::new()));
		let Value::Tensor(handle) = tensor else { return tensor };
		let Some(builder) = self.builder() else { return tensor };
		let segment = builder.segment("Const");
		let id = builder.id_of(&segment);
		let kind = NodeKind::Const { value: scalar.clone() };
		if let Some(node) = builder.add_node(id.clone(), kind, Vec::new(), span) {
			let value = builder.add_output(node, id, ShapeValue::Ranked(Vec::new()));
			builder.link(handle, value);
		}
		tensor
	}

	/// Links the tensor `new` to the value of `old`, whose shape a declaration refined.
	pub(crate) fn same_value(&mut self, old: TensorRef, new: TensorRef, shape: ShapeValue) {
		let Some(builder) = self.builder() else { return };
		let shape = builder.runtime_dims(shape);
		if let Some(slot) = self.store.tensors.get_mut(new.0 as usize) {
			*slot = shape.clone();
		}
		let Some(builder) = self.builder() else { return };
		if let Some(value) = builder.value_of(old) {
			builder.link(new, value);
			builder.set_shape(value, shape);
		}
	}

	/// Adds an output of `node` for `tensor`.
	fn output(&mut self, node: NodeId, name: String, tensor: &Value) -> Option<ValueId> {
		let Value::Tensor(handle) = tensor else { return None };
		let shape = self.shape(*handle);
		let builder = self.builder()?;
		let shape = builder.runtime_dims(shape);
		if let Some(slot) = self.store.tensors.get_mut(handle.0 as usize) {
			*slot = shape.clone();
		}
		let builder = self.builder()?;
		let value = builder.add_output(node, name, shape);
		builder.link(*handle, value);
		Some(value)
	}

	/// A static value for the graph: layer values of the store become [`LayerValue`]s.
	fn graph_static(&mut self, value: Value) -> Value {
		match value {
			Value::Layer(layer) => {
				if let Some(index) =
					self.store.graph.as_ref().and_then(|b| b.has_layer_value(layer))
				{
					return Value::Layer(LayerRef(index));
				}
				let info = self.store.layers.get(layer.0 as usize).cloned();
				let (definition, hparams, instance) = match info {
					Some(info) => {
						let hparams = info
							.hparams
							.into_iter()
							.map(|arg| (arg.name.map(|name| name.name), arg.value))
							.collect::<Vec<_>>();
						(info.definition, hparams, info.instance)
					}
					None => (None, Vec::new(), None),
				};
				let hparams = hparams
					.into_iter()
					.map(|(name, value)| (name, self.graph_static(value)))
					.collect();
				let info = LayerValue { definition, hparams, instance };
				match self.builder() {
					Some(builder) => Value::Layer(LayerRef(builder.layer_value(layer, info))),
					None => Value::Unknown,
				}
			}
			Value::Tuple(items) => {
				Value::Tuple(items.into_iter().map(|item| self.graph_static(item)).collect())
			}
			Value::Tensor(_) => Value::Unknown,
			other => other,
		}
	}

	// --- naming (spec §15.1) ---

	/// Evaluates the right side of `name = expr`: its top-level node takes the name. Returns the
	/// value and whether a node took the name.
	pub(crate) fn eval_named(&mut self, expr: &Expr, name: &str) -> (Value, bool) {
		let span = strip_parens(expr).span;
		let naming = Naming { span, name: name.to_owned(), used: false };
		let previous = self.builder().and_then(|builder| builder.set_naming(Some(naming)));
		let value = self.eval(expr);
		let naming = self.builder().and_then(|builder| builder.set_naming(previous));
		(value, naming.is_some_and(|naming| naming.used))
	}

	/// Counts a binding of `name` that names no node, so that later ids count it (spec §6.2).
	pub(crate) fn count_binding(&mut self, name: &str) {
		if name != "_"
			&& let Some(builder) = self.builder()
		{
			builder.segment(name);
		}
	}

	/// The inputs of a layer body are its first bindings (spec §6.2).
	pub(crate) fn count_inputs(&mut self) {
		let definition = self.definition;
		for input in &definition.signature.inputs {
			self.count_binding(&input.name.name);
		}
	}

	// --- operators and indexing ---

	fn core_op(&self, name: &str) -> Option<DefinitionId> {
		self.ctx.program.std_definition(StdModule::Core, name)
	}

	/// The `std.core` op of an operator (spec §8.5).
	pub(crate) fn operator_definition(
		&self,
		operator: TensorOperator,
		operands: &[Value],
	) -> Option<DefinitionId> {
		self.core_op(operator_op(operator, operands).0)
	}

	/// The node of an operator applied to tensors (spec §8.5).
	pub(crate) fn operator_node(
		&mut self,
		operator: TensorOperator,
		operands: &[Value],
		result: &Value,
		span: Span,
	) {
		let (name, spelling) = operator_op(operator, operands);
		let Some(definition) = self.core_op(name) else { return };
		let input_names: Vec<String> = self
			.ctx
			.semantics
			.signatures
			.get(&definition)
			.map(|signature| signature.inputs.iter().map(|input| input.name.clone()).collect())
			.unwrap_or_default();
		let statics = self.operator_statics(definition, operands, span);
		let mut inputs = Vec::with_capacity(operands.len());
		for (index, operand) in operands.iter().enumerate() {
			let value = self.graph_value(operand, span);
			let name = input_names.get(index).cloned().unwrap_or_else(|| format!("x{index}"));
			inputs.push(NodeInput { name, value });
		}
		let Some(builder) = self.builder() else { return };
		let segment = builder.named_segment(span, name);
		let id = builder.id_of(&segment);
		let kind = NodeKind::Op {
			definition,
			instance: None,
			operator: spelling,
			hparams: Vec::new(),
			statics,
			params: Vec::new(),
		};
		if let Some(node) = builder.add_node(id.clone(), kind, inputs, span) {
			self.output(node, id, result);
		}
	}

	/// The node of tensor indexing (spec §11).
	pub(crate) fn index_node(
		&mut self,
		tensor: TensorRef,
		indices: Vec<TensorIndex>,
		result: &Value,
		span: Span,
	) {
		let Some(builder) = self.builder() else { return };
		let value = builder.value_of(tensor);
		let segment = builder.named_segment(span, "Index");
		let id = builder.id_of(&segment);
		let inputs = vec![NodeInput { name: "x".to_owned(), value }];
		if let Some(node) = builder.add_node(id.clone(), NodeKind::Index { indices }, inputs, span)
		{
			self.output(node, id, result);
		}
	}

	/// The node of `Rearrange(x, from, to)` (spec §7.5).
	pub(crate) fn rearrange_node(
		&mut self,
		tensor: TensorRef,
		from: Vec<SizedDim>,
		to: Vec<SizedDim>,
		result: &Value,
		span: Span,
	) {
		let Some(builder) = self.builder() else { return };
		let value = builder.value_of(tensor);
		let segment = builder.named_segment(span, crate::rearrange::NAME);
		let id = builder.id_of(&segment);
		let inputs = vec![NodeInput { name: "x".to_owned(), value }];
		let kind = NodeKind::Rearrange { from, to };
		if let Some(node) = builder.add_node(id.clone(), kind, inputs, span) {
			self.output(node, id, result);
		}
	}

	// --- calls (spec §9) ---

	/// The name of the instance of a shared layer value, for the node of its call.
	fn shared_name(&self, info: Option<&LayerInfo>) -> Option<(InstanceId, String)> {
		let instance = info?.instance?;
		let builder = self.store.graph.as_ref()?;
		let path = builder.graph.instance(instance)?.path.clone();
		let name = builder.instance_names.get(&instance).cloned().unwrap_or(path);
		Some((instance, name))
	}

	/// Opens the sub-graph node of a layer call and its body; returns the node.
	pub(crate) fn open_layer(
		&mut self,
		id: DefinitionId,
		info: Option<&LayerInfo>,
		span: Span,
	) -> Option<NodeId> {
		let name = self.ctx.program.definition(id)?.name.name.clone();
		let shared = self.shared_name(info);
		let builder = self.store.graph.as_mut()?;
		// spec §15.1: a layer call is named after its callee, a shared instance after its `let`
		let segment = builder.segment(shared.as_ref().map_or(name.as_str(), |(_, name)| name));
		let instance = match shared {
			Some((instance, _)) => instance,
			None => {
				let key = builder.relative_of(&segment);
				let path = builder.anonymous_path(&segment);
				builder.instance(&key, path, Some(id), false)
			}
		};
		let node_id = builder.id_of(&segment);
		let kind =
			NodeKind::Layer { definition: id, instance, hparams: Vec::new(), statics: Vec::new() };
		let node = builder.add_node(node_id, kind, Vec::new(), span)?;
		builder.open_body(node, &segment, Some(instance));
		Some(node)
	}

	/// Records the tensors of the inputs before the body runs.
	pub(crate) fn capture_inputs(&mut self) {
		let definition = self.definition;
		let mut inputs = Vec::with_capacity(definition.signature.inputs.len());
		for input in &definition.signature.inputs {
			let tensors = match self.lookup(&input.name.name) {
				Some(Value::Tensor(tensor)) => vec![Some(*tensor)],
				Some(Value::Tuple(items)) => items
					.iter()
					.map(|item| match item {
						Value::Tensor(tensor) => Some(*tensor),
						_ => None,
					})
					.collect(),
				_ => vec![None],
			};
			inputs.push((input.name.name.clone(), tensors));
		}
		self.input_tensors = inputs;
	}

	/// The static names of a body after its static statements: shape symbols and `let` values,
	/// without the signature names and parameters (for interop annotations, interop §2.2, and
	/// `@dims`, spec §13).
	fn body_statics(&self) -> Vec<(String, Value)> {
		let definition = self.definition;
		let mut statics = Vec::new();
		let Some(root) = self.frames.first() else { return statics };
		for (name, value) in root {
			let is_signature = definition.signature.inputs.iter().any(|i| i.name.name == *name)
				|| definition.signature.hparams.iter().any(|hparam| hparam.name.name == *name);
			let is_static = !value.holds_tensor_or_layer();
			if !is_signature && is_static && !self.params.contains_key(name) {
				statics.push((name.clone(), value.clone()));
			}
		}
		statics
	}

	/// The static names of the op of an operator (interop §2.2). Operators get their shapes from
	/// Rust rules (spec §8.1), so the body of the op runs here only for its `let` values, without
	/// building nodes or reporting problems.
	fn operator_statics(
		&mut self,
		definition: DefinitionId,
		operands: &[Value],
		span: Span,
	) -> Vec<(String, Value)> {
		let graph = self.store.graph.take();
		let depth = self.depth + 1;
		let statics = match Walker::new(self.ctx, &mut *self.store, definition, Some(span), depth) {
			Some(mut callee) => {
				callee.suppressed += 1;
				let args = operands
					.iter()
					.map(|value| crate::statics::CallArg {
						name: None,
						value: value.clone(),
						span,
						splat: false,
					})
					.collect();
				let (inputs, hparams) = callee.bind_arguments(args);
				callee.instantiate(inputs, hparams);
				callee.body_statics()
			}
			None => Vec::new(),
		};
		self.store.graph = graph;
		statics
	}

	/// Collects what the node of this application needs, after the callee ran.
	pub(crate) fn applied(&mut self) -> Applied {
		let definition = self.definition;
		let inputs = std::mem::take(&mut self.input_tensors);
		let root = self.frames.first().cloned().unwrap_or_default();
		let hparams: Vec<(String, Value)> = definition
			.signature
			.hparams
			.iter()
			.map(|hparam| {
				let name = hparam.name.name.clone();
				let value = root.get(&name).cloned().unwrap_or(Value::Unknown);
				(name, value)
			})
			.collect();
		let statics = self.body_statics();
		let params = self
			.param_kinds
			.iter()
			.map(|(name, kind)| {
				let shape = self.params.get(name).cloned().unwrap_or_else(ShapeValue::unknown);
				(name.clone(), *kind, shape)
			})
			.collect();
		let outputs = definition.signature.outputs.iter().map(|o| o.name.name.clone()).collect();
		Applied { inputs, hparams, statics, params, outputs }
	}

	fn node_inputs(&mut self, applied: &Applied) -> Vec<NodeInput> {
		let mut inputs = Vec::new();
		let Some(builder) = self.store.graph.as_ref() else { return inputs };
		for (name, tensors) in &applied.inputs {
			for tensor in tensors {
				let value = tensor.and_then(|tensor| builder.value_of(tensor));
				inputs.push(NodeInput { name: name.clone(), value });
			}
		}
		inputs
	}

	pub(crate) fn graph_static_value(&mut self, value: Value) -> Value {
		self.graph_static(value)
	}

	fn graph_hparams(&mut self, hparams: Vec<(String, Value)>) -> Vec<(String, Value)> {
		hparams.into_iter().map(|(name, value)| (name, self.graph_static(value))).collect()
	}

	/// Closes the body of a layer call: the node gets its inputs and hyper-parameters, and the
	/// values of the outputs of the body are its outputs.
	pub(crate) fn close_layer(&mut self, node: NodeId, applied: Applied, outputs: Value) -> Value {
		let inputs = self.node_inputs(&applied);
		let hparams = self.graph_hparams(applied.hparams);
		let statics = self.graph_hparams(applied.statics);
		let values: Vec<ValueId> = {
			let tensors: Vec<TensorRef> = match &outputs {
				Value::Tensor(tensor) => vec![*tensor],
				Value::Tuple(items) => items
					.iter()
					.filter_map(|item| match item {
						Value::Tensor(tensor) => Some(*tensor),
						_ => None,
					})
					.collect(),
				_ => Vec::new(),
			};
			let builder = self.store.graph.as_ref();
			tensors.iter().filter_map(|t| builder.and_then(|b| b.value_of(*t))).collect()
		};
		let Some(builder) = self.builder() else { return outputs };
		builder.close();
		if let Some(info) = builder.node_mut(node) {
			info.inputs = inputs;
			info.outputs = values;
			if let NodeKind::Layer { hparams: hparams_slot, statics: statics_slot, .. } =
				&mut info.kind
			{
				*hparams_slot = hparams;
				*statics_slot = statics;
			}
		}
		outputs
	}

	/// Adds the node of an op call (spec §9.1) with its parameters, owned by a fresh or shared
	/// instance (spec §9.2).
	pub(crate) fn op_node(
		&mut self,
		id: DefinitionId,
		info: Option<&LayerInfo>,
		applied: Applied,
		outputs: Value,
		span: Span,
	) -> Value {
		let Some(name) = self.ctx.program.definition(id).map(|d| d.name.name.clone()) else {
			return outputs;
		};
		let inputs = self.node_inputs(&applied);
		let hparams = self.graph_hparams(applied.hparams);
		let statics = self.graph_hparams(applied.statics);
		let shared = self.shared_name(info);
		let Some(builder) = self.builder() else { return outputs };
		// spec §15.1: the binding name, else the `let` name of a shared instance, else the op name
		let key = shared.as_ref().map_or(name.as_str(), |(_, name)| name.as_str()).to_owned();
		let segment = builder.named_segment(span, &key);
		let node_id = builder.id_of(&segment);
		let instance = match &shared {
			Some((instance, _)) => *instance,
			None => {
				let key = builder.relative_of(&segment);
				let path = builder.anonymous_path(&segment);
				builder.instance(&key, path, Some(id), false)
			}
		};
		let mut params = Vec::with_capacity(applied.params.len());
		for (param, kind, shape) in applied.params {
			if let Some(value) = self.builder().and_then(|b| b.param(instance, &param)) {
				// spec §9.2: every application of a shared instance has the same parameters
				if let Some(builder) = self.builder()
					&& let Some(first) = builder.graph.values.get(value.0 as usize)
					&& conflict(&shape, &first.shape).is_some()
				{
					let path = builder.param_path(instance, &param);
					let message = format!(
						"parameter `{path}` of a shared instance has shape {} from its first application, found {shape}",
						first.shape
					);
					self.report(Diagnostic::new(Code::SharedParamMismatch, span, message));
					return outputs;
				}
				params.push((param, value));
				continue;
			}
			if !is_concrete(&shape) {
				let kind_text = kind.as_str();
				let error = EvalErrorKind::NotConcrete {
					context: format!("the shape of `{kind_text} {param}` of `{name}`"),
					found: shape.to_string(),
				};
				self.report_eval(&EvalError::new(error, span));
				return outputs;
			}
			let Some(builder) = self.builder() else { return outputs };
			let member_path = builder.param_path(instance, &param);
			let kind = NodeKind::Param { kind, name: param.clone(), instance, member_path };
			// the parameters of a shared instance stand where it is bound
			let node = match builder.instance_homes.contains_key(&instance) {
				true => builder.add_home_node(instance, &param, kind, span),
				false => builder.add_node(format!("{node_id}/{param}"), kind, Vec::new(), span),
			};
			let Some(node) = node else { return outputs };
			let param_id = builder.graph.node(node).map(|n| n.id.clone()).unwrap_or_default();
			self.describe_param(id, &param, node);
			let Some(builder) = self.builder() else { return outputs };
			let value = builder.add_output(node, param_id, shape);
			builder.add_param(instance, &param, value);
			params.push((param, value));
		}
		let kind = NodeKind::Op {
			definition: id,
			instance: Some(instance),
			operator: None,
			hparams,
			statics,
			params,
		};
		let Some(builder) = self.builder() else { return outputs };
		let Some(node) = builder.add_node(node_id.clone(), kind, inputs, span) else {
			return outputs;
		};
		match &outputs {
			Value::Tensor(_) => {
				self.output(node, node_id, &outputs);
			}
			Value::Tuple(items) => {
				let variadic = applied.outputs.len() == 1;
				for (index, item) in items.iter().enumerate() {
					let output = match (variadic, applied.outputs.get(index)) {
						(true, _) => {
							format!("{}[{index}]", applied.outputs.first().map_or("", |o| o))
						}
						(false, Some(name)) => name.clone(),
						(false, None) => index.to_string(),
					};
					self.output(node, format!("{node_id}:{output}"), item);
				}
			}
			_ => {}
		}
		outputs
	}

	/// The outputs of a layer body that ran in full (spec §5.1): the last bindings of the output
	/// names, checked against the declared shapes.
	pub(crate) fn layer_outputs(&mut self) -> Value {
		let definition = self.definition;
		let mut values = Vec::with_capacity(definition.signature.outputs.len());
		for output in &definition.signature.outputs {
			let value = self.lookup(&output.name.name).cloned().unwrap_or(Value::Unknown);
			if let (Some(shape), Value::Tensor(tensor)) = (&output.shape, &value) {
				let declared = self.eval_shape(shape);
				let found = self.shape(*tensor);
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
			values.push(match value {
				Value::Tensor(_) => value,
				_ => Value::Unknown,
			});
		}
		match <[Value; 1]>::try_from(values) {
			Ok([single]) => single,
			Err(values) => {
				if let Some(Value::Tensor(first)) = values.first() {
					let names = definition.signature.outputs.iter().map(|o| o.name.name.clone());
					self.store.outputs.insert(*first, names.collect());
				}
				Value::Tuple(values)
			}
		}
	}

	// --- instances and parameters (spec §9.2, §10) ---

	/// `let name = <layer value>`: a shared instance, the same one in every application of the
	/// enclosing body.
	pub(crate) fn share_instance(&mut self, info: LayerInfo, name: &str) -> Value {
		let Some(builder) = self.store.graph.as_mut() else { return Value::Unknown };
		let key = builder.let_key(name);
		let path = builder.let_path(name);
		let instance = builder.instance(&key, path, info.definition, true);
		if let Some(layer) = builder.instance_layers.get(&instance) {
			return Value::Layer(*layer);
		}
		builder.instance_names.insert(instance, name.to_owned());
		let container = builder.scope().and_then(|scope| scope.container);
		let home = Home {
			container,
			id: builder.id_of(name),
			position: builder.graph.children(container).len(),
		};
		builder.instance_homes.insert(instance, home);
		let handle = LayerRef(u32::try_from(self.store.layers.len()).unwrap_or(u32::MAX));
		self.store.layers.push(LayerInfo {
			shared: true,
			state: None,
			instance: Some(instance),
			..info
		});
		if let Some(builder) = self.store.graph.as_mut() {
			builder.instance_layers.insert(instance, handle);
		}
		Value::Layer(handle)
	}

	/// A `param` or `state` of a layer or model body: a node owned by the instance of the body,
	/// created once per instance.
	pub(crate) fn param_node(&mut self, kind: ParamKind, name: &Ident, tensor: &Value, span: Span) {
		if self.is_application() {
			// the parameters of an op belong to the node of its call
			return;
		}
		let Value::Tensor(handle) = tensor else { return };
		let shape = self.shape(*handle);
		let Some(builder) = self.builder() else { return };
		let owner = builder.owner();
		let segment = builder.segment(&name.name);
		if let Some(value) = builder.param(owner, &name.name) {
			builder.link(*handle, value);
			return;
		}
		if !is_concrete(&shape) {
			let error = EvalErrorKind::NotConcrete {
				context: format!("the shape of `{} {}`", kind.as_str(), name.name),
				found: shape.to_string(),
			};
			self.report_eval(&EvalError::new(error, span));
			return;
		}
		let Some(builder) = self.builder() else { return };
		let id = builder.id_of(&segment);
		let member_path = builder.param_path(owner, &name.name);
		let node_kind =
			NodeKind::Param { kind, name: name.name.clone(), instance: owner, member_path };
		let Some(node) = builder.add_node(id.clone(), node_kind, Vec::new(), span) else { return };
		let value = builder.add_output(node, id, shape);
		builder.link(*handle, value);
		builder.add_param(owner, &name.name, value);
	}

	/// Gives the node of a parameter of an op the annotations (e.g. `@init`, spec §13) and the
	/// docstring of its declaration.
	fn describe_param(&mut self, op: DefinitionId, param: &str, node: NodeId) {
		let Some(body) = self.ctx.program.definition(op).and_then(|d| d.body.as_ref()) else {
			return;
		};
		let Some((stmt, doc)) = param_in(body, param) else { return };
		let annotations = self.annotations(&stmt.annotations);
		if let Some(node) = self.builder().and_then(|builder| builder.node_mut(node)) {
			node.annotations = annotations;
			node.doc = doc.map(str::to_owned);
		}
	}

	/// `instance.name` for a parameter of a shared instance while elaborating (spec §9.2).
	pub(crate) fn member_param(
		&mut self,
		info: &LayerInfo,
		name: &str,
		shape: Option<&ShapeValue>,
	) -> Option<Value> {
		let instance = info.instance?;
		let builder = self.store.graph.as_ref()?;
		let value = match builder.param(instance, name) {
			Some(value) => value,
			None => {
				// not applied yet: the parameter is made now (spec §9.2)
				let shape = shape?.clone();
				let definition = self.ctx.program.definition(info.definition?)?;
				let kind = definition_param_kind(definition, name)?;
				self.instance_param(instance, kind, name, shape)?
			}
		};
		let shape = self.store.graph.as_ref()?.graph.value(value)?.shape.clone();
		let tensor = self.new_tensor(shape);
		if let (Value::Tensor(handle), Some(builder)) = (&tensor, self.builder()) {
			builder.link(*handle, value);
		}
		Some(tensor)
	}

	fn instance_param(
		&mut self,
		instance: InstanceId,
		kind: ParamKind,
		name: &str,
		shape: ShapeValue,
	) -> Option<ValueId> {
		if !is_concrete(&shape) {
			return None;
		}
		let span = self.call.unwrap_or(self.definition.span);
		let builder = self.builder()?;
		let path = builder.param_path(instance, name);
		let node_kind =
			NodeKind::Param { kind, name: name.to_owned(), instance, member_path: path.clone() };
		let node = builder.add_home_node(instance, name, node_kind, span)?;
		let id = builder.graph.node(node).map(|n| n.id.clone()).unwrap_or_default();
		let value = builder.add_output(node, id, shape);
		builder.add_param(instance, name, value);
		Some(value)
	}
}

/// Whether `name` is a `param` or `state` of a definition.
fn definition_param_kind(definition: &Definition, name: &str) -> Option<ParamKind> {
	match param_in(definition.body.as_ref()?, name)?.0.kind {
		StmtKind::Param { kind, .. } => Some(kind),
		_ => None,
	}
}
