//! Statements and control flow while elaborating: annotations and docstrings of statements
//! (spec §13, §14), `group` clusters, unrolled `for` loops, `scan` and `while` frames with their
//! carried values and stacked results, and `cond` lanes (spec §12).

use super::MAX_UNROLL;
use crate::ast::{
	Block, Conditional, Else, Expr, Loop, LoopKind, LoopOption, Pattern, Stmt, StmtKind,
};
use crate::diag::{Code, Diagnostic};
use crate::graph::{
	Annotation, Carried, LoopBody, Merged, NodeId, NodeInput, NodeKind, Producer, ValueId,
};
use crate::shapes::walker::{Frame, Walker, insert_axis, pattern_names, remove_axis, yield_count};
use crate::shapes::{MAX_PASSES, merge_shapes};
use crate::source::Span;
use crate::statics::{
	EvalError, EvalErrorKind, Evaluator, Int, ShapeValue, TensorRef, Value, elements,
};
use std::collections::BTreeSet;

/// The kind of a loop with a shared body.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LoopFrame {
	Scan,
	While,
}

impl Walker<'_, '_> {
	fn container_children(&self) -> (Option<NodeId>, usize) {
		let Some(builder) = self.store.graph.as_ref() else { return (None, 0) };
		let container = builder.scope().and_then(|scope| scope.container);
		(container, builder.graph.children(container).len())
	}

	/// Runs one statement while elaborating: the nodes it makes get its annotations (spec §13) and
	/// a docstring after it (spec §14).
	pub(crate) fn elaborate_stmt(&mut self, stmt: &Stmt) {
		if let StmtKind::Doc(doc) = &stmt.kind {
			if let (Some(node), Some(builder)) = (self.last_item.take(), self.store.graph.as_mut())
				&& let Some(node) = builder.node_mut(node)
				&& node.doc.is_none()
			{
				node.doc = Some(doc.value.clone());
			}
			return;
		}
		self.last_item = None;
		let (container, before) = self.container_children();
		self.stmt(stmt);
		let created: Vec<NodeId> = match self.store.graph.as_ref() {
			Some(builder) => {
				builder.graph.children(container).get(before..).unwrap_or(&[]).to_vec()
			}
			None => Vec::new(),
		};
		let mut main = match created.as_slice() {
			[single] => Some(*single),
			_ => None,
		};
		if !stmt.annotations.is_empty() && !created.is_empty() {
			let annotations = self.annotations(&stmt.annotations);
			let target = match created.as_slice() {
				[single] => Some(*single),
				_ => self.cluster(container, before, &created, stmt.span),
			};
			if let Some(node) = target.and_then(|n| self.store.graph.as_mut()?.node_mut(n)) {
				node.annotations = annotations;
			}
			main = target;
		}
		// spec §14: a docstring after a `param`, `state`, `let` or assignment documents it
		self.last_item = match &stmt.kind {
			StmtKind::Param { name, .. } => self.producer_of(&name.name),
			StmtKind::Assign { targets, .. } => match targets.names.as_slice() {
				[target] if main.is_none() => self.producer_of(&target.name),
				_ => main,
			},
			StmtKind::Let { .. } => main,
			_ => None,
		};
	}

	/// The node that produced the tensor bound to `name`.
	fn producer_of(&self, name: &str) -> Option<NodeId> {
		let Some(Value::Tensor(tensor)) = self.lookup(name) else { return None };
		let builder = self.store.graph.as_ref()?;
		let value = builder.value_of(*tensor)?;
		match builder.graph.value(value)?.producer {
			Producer::Node { node, .. } => Some(node),
			Producer::Body { .. } => None,
		}
	}

	/// Evaluates annotation arguments; they are static and never change semantics, so errors give
	/// unknown values and no nodes are made.
	pub(crate) fn annotations(
		&mut self,
		annotations: &[crate::ast::Annotation],
	) -> Vec<Annotation> {
		let graph = self.store.graph.take();
		let mut result = Vec::with_capacity(annotations.len());
		for annotation in annotations {
			let mut args = Vec::new();
			for arg in annotation.args.iter().flat_map(|args| &args.items) {
				let (name, expr) = match arg {
					crate::ast::Arg::Positional(expr) => (None, expr),
					crate::ast::Arg::Named { name, value, .. } => (Some(name.name.clone()), value),
				};
				let mut evaluator = Evaluator::new(self);
				evaluator.set_lenient(true);
				let value = evaluator.eval(expr).unwrap_or(Value::Unknown);
				let value = match value {
					Value::Tensor(_) | Value::Layer(_) => Value::Unknown,
					other => other,
				};
				args.push((name, value));
			}
			result.push(Annotation {
				name: annotation.name.name.clone(),
				args,
				span: annotation.span,
			});
		}
		self.store.graph = graph;
		result
	}

	/// Moves the nodes `created` of an annotated statement into an anonymous cluster (spec §13).
	fn cluster(
		&mut self,
		container: Option<NodeId>,
		before: usize,
		created: &[NodeId],
		span: Span,
	) -> Option<NodeId> {
		let builder = self.store.graph.as_mut()?;
		let segment = builder.segment("@cluster");
		let id = builder.id_of(&segment);
		let cluster = builder.add_node(id, NodeKind::Cluster, Vec::new(), span)?;
		let children = match container {
			Some(container) => &mut builder.node_mut(container)?.children,
			None => &mut builder.graph.roots,
		};
		children.retain(|child| !created.contains(child) && *child != cluster);
		let position = before.min(children.len());
		children.insert(position, cluster);
		for node in created {
			if let Some(node) = builder.node_mut(*node) {
				node.parent = Some(cluster);
			}
		}
		builder.node_mut(cluster)?.children = created.to_vec();
		Some(cluster)
	}

	/// `group "title" { ... }` (spec §12.8): a cluster with a path segment and no scope.
	pub(crate) fn group(&mut self, title: &str, body: &Block, span: Span) {
		let opened = self.store.graph.as_mut().and_then(|builder| {
			let segment = builder.segment(title);
			let id = builder.id_of(&segment);
			let node = builder.add_node(
				id,
				NodeKind::Group { title: title.to_owned() },
				Vec::new(),
				span,
			)?;
			builder.open_cluster(node, Some(&segment));
			Some(())
		});
		self.block(&body.stmts);
		if opened.is_some()
			&& let Some(builder) = self.store.graph.as_mut()
		{
			builder.close();
		}
	}

	// --- cond (spec §12.3) ---

	/// `cond c { ... } else ... { ... }`: a frame with one lane per branch, plus a pass-through
	/// lane without `else`. Names visible after it are outputs of the frame.
	pub(crate) fn elaborate_cond(&mut self, conditional: &Conditional) {
		let mut lanes: Vec<(Option<&Expr>, &Block)> = Vec::new();
		let mut current = conditional;
		loop {
			lanes.push((Some(&current.condition), &current.then_body));
			match &current.else_branch {
				None => break,
				Some(Else::Block(block)) => {
					lanes.push((None, block));
					break;
				}
				Some(Else::Chain(next)) => current = next,
			}
		}
		let exhaustive = lanes.last().is_some_and(|(condition, _)| condition.is_none());
		let mut inputs = Vec::new();
		for (condition, _) in &lanes {
			if let Some(condition) = condition {
				let value = self.eval(condition);
				let value = match value {
					Value::Tensor(tensor) => {
						self.store.graph.as_ref().and_then(|b| b.value_of(tensor))
					}
					_ => None,
				};
				inputs.push(NodeInput { name: "condition".to_owned(), value });
			}
		}
		if self.has_errors() {
			return;
		}
		let Some(builder) = self.store.graph.as_mut() else { return };
		let segment = builder.segment("cond");
		let id = builder.id_of(&segment);
		let span = conditional.condition.span;
		let Some(frame) =
			builder.add_node(id.clone(), NodeKind::Cond { merged: Vec::new() }, inputs, span)
		else {
			return;
		};
		builder.open_cluster(frame, None);
		let lane_count = lanes.len() + usize::from(!exhaustive);
		let mut frames: Vec<Frame> = Vec::with_capacity(lanes.len());
		for index in 0..lane_count {
			let lane_segment = format!("{segment}[{index}]");
			let Some(builder) = self.store.graph.as_mut() else { return };
			let lane_id = builder.id_of(&lane_segment);
			let body_span = lanes.get(index).map_or(span, |(_, block)| block.span);
			let Some(lane) =
				builder.add_node(lane_id, NodeKind::Lane { index }, Vec::new(), body_span)
			else {
				return;
			};
			let Some((_, block)) = lanes.get(index) else { continue };
			builder.open_body(lane, &lane_segment, None);
			frames.push(self.branch(block));
			if let Some(builder) = self.store.graph.as_mut() {
				builder.close();
			}
		}
		if let Some(builder) = self.store.graph.as_mut() {
			builder.close();
		}
		// spec §12.3: visible are the names every lane binds or that were bound before
		let names: BTreeSet<String> =
			frames.iter().flat_map(|frame| frame.keys().cloned()).collect();
		let mut merged_list = Vec::new();
		for name in names {
			let outer = self.lookup(&name).cloned();
			let mut values: Vec<Option<Value>> = frames
				.iter()
				.map(|frame| frame.get(&name).cloned().or_else(|| outer.clone()))
				.collect();
			if !exhaustive {
				values.push(outer.clone());
			}
			let Some(values) = values.into_iter().collect::<Option<Vec<Value>>>() else { continue };
			self.check_branch_ranks(&name, &values, span);
			let tensors: Option<Vec<TensorRef>> = values
				.iter()
				.map(|value| match value {
					Value::Tensor(tensor) => Some(*tensor),
					_ => None,
				})
				.collect();
			let Some(tensors) = tensors else {
				let mut merged = values.first().cloned().unwrap_or(Value::Unknown);
				for value in values.iter().skip(1) {
					merged = self.merge_values(&merged, value);
				}
				self.bind(&name, merged);
				continue;
			};
			if tensors.windows(2).all(|pair| pair[0] == pair[1]) {
				if let Some(tensor) = tensors.first() {
					self.bind(&name, Value::Tensor(*tensor));
				}
				continue;
			}
			let mut shape = self.shape(tensors[0]);
			for tensor in tensors.iter().skip(1) {
				shape = merge_shapes(&shape, &self.shape(*tensor));
			}
			let lane_values: Vec<ValueId> = tensors
				.iter()
				.filter_map(|tensor| self.store.graph.as_ref().and_then(|b| b.value_of(*tensor)))
				.collect();
			let merged = self.new_tensor(shape.clone());
			if let (Value::Tensor(handle), Some(builder)) = (&merged, self.store.graph.as_mut()) {
				let value = builder.add_output(frame, format!("{id}:{name}"), shape);
				builder.link(*handle, value);
			}
			merged_list.push(Merged { name: name.clone(), lanes: lane_values });
			self.bind(&name, merged);
		}
		if let Some(NodeKind::Cond { merged }) =
			self.store.graph.as_mut().and_then(|b| b.node_mut(frame)).map(|node| &mut node.kind)
		{
			*merged = merged_list;
		}
	}

	// --- loops (spec §12.4 to §12.7) ---

	/// Elaborates a loop whose results are bound to `targets`.
	pub(crate) fn elaborate_loop(&mut self, lp: &Loop, targets: &[&str]) -> Value {
		match &lp.kind {
			LoopKind::For { pattern, iterable } => {
				self.elaborate_for(pattern, iterable, &lp.body, lp.span)
			}
			LoopKind::Scan { pattern, sequence, options } => {
				let frame = LoopFrame::Scan;
				self.shared_body(
					frame,
					Some((pattern, sequence)),
					None,
					options,
					&lp.body,
					targets,
					lp.span,
				)
			}
			LoopKind::While { condition, options } => {
				let frame = LoopFrame::While;
				self.shared_body(frame, None, Some(condition), options, &lp.body, targets, lp.span)
			}
		}
	}

	/// spec §12.5: `for` is unrolled, one iteration frame with fresh counters per element.
	fn elaborate_for(
		&mut self,
		pattern: &Pattern,
		iterable: &Expr,
		body: &Block,
		span: Span,
	) -> Value {
		let value = self.eval(iterable);
		if self.has_errors() {
			return Value::Unknown;
		}
		let items = match elements(&value, "`for`") {
			Ok(items) => items,
			Err(kind) => {
				self.report_eval(&EvalError::new(kind, iterable.span));
				return Value::Unknown;
			}
		};
		if items.len() > MAX_UNROLL {
			self.report(Diagnostic::new(
				Code::UnrollTooLarge,
				iterable.span,
				format!(
					"`for` has {} iterations, more than {MAX_UNROLL} are not unrolled",
					items.len()
				),
			));
			return Value::Unknown;
		}
		let count = items.len();
		let opened = self.store.graph.as_mut().and_then(|builder| {
			let segment = builder.segment("for");
			let id = builder.id_of(&segment);
			let frame = builder.add_node(id, NodeKind::For { count }, Vec::new(), span)?;
			builder.open_cluster(frame, None);
			Some(segment)
		});
		let Some(segment) = opened else {
			self.within_limits(span);
			return Value::Unknown;
		};
		let mut columns: Vec<Vec<Value>> = vec![Vec::new(); yield_count(&body.stmts)];
		for (index, item) in items.into_iter().enumerate() {
			let iteration = format!("{segment}[{index}]");
			let Some(builder) = self.store.graph.as_mut() else { break };
			let id = builder.id_of(&iteration);
			let Some(node) =
				builder.add_node(id, NodeKind::Iteration { index }, Vec::new(), body.span)
			else {
				self.within_limits(span);
				break;
			};
			builder.open_body(node, &iteration, None);
			self.frames.push(Frame::new());
			self.yields.push(None);
			self.bind_pattern(pattern, item);
			self.block(&body.stmts);
			let yielded = self.yields.pop().flatten();
			let frame = self.frames.pop().unwrap_or_default();
			self.carry(frame);
			if let Some(builder) = self.store.graph.as_mut() {
				builder.close();
			}
			if let Some(yielded) = yielded {
				for (column, value) in columns.iter_mut().zip(yielded) {
					column.push(value);
				}
			}
			if self.has_errors() {
				break;
			}
		}
		if let Some(builder) = self.store.graph.as_mut() {
			builder.close();
		}
		match <[Vec<Value>; 1]>::try_from(columns) {
			Ok([single]) => Value::Tuple(single),
			Err(columns) => Value::Tuple(columns.into_iter().map(Value::Tuple).collect()),
		}
	}

	/// A loop option evaluated as a concrete axis.
	fn axis_option(&mut self, options: &[LoopOption], loop_name: &str) -> (Value, Option<i64>) {
		let Some(option) = options.iter().find(|option| option.name.name == "axis") else {
			return (Value::Int(Int::Concrete(0)), Some(0));
		};
		let value = self.eval(&option.value);
		match value.concrete_int() {
			Some(axis) => (value, Some(axis)),
			None => {
				if !self.has_errors() {
					let kind = EvalErrorKind::NotConcrete {
						context: format!("the `axis` of `{loop_name}`"),
						found: value.to_string(),
					};
					self.report_eval(&EvalError::new(kind, option.value.span));
				}
				(value, None)
			}
		}
	}

	/// `scan` and `while` (spec §12.6, §12.7): one shared body in a frame. Names bound before the
	/// loop and rebound in the body are carried: inside the body they start as body values, the
	/// frame outputs their final values. The body runs again until the carried shapes reach a
	/// fixpoint; dims that change between iterations become `_`.
	#[allow(clippy::too_many_arguments)]
	fn shared_body(
		&mut self,
		kind: LoopFrame,
		scan: Option<(&Pattern, &Expr)>,
		condition: Option<&Expr>,
		options: &[LoopOption],
		body: &Block,
		targets: &[&str],
		span: Span,
	) -> Value {
		let loop_name = if kind == LoopFrame::Scan { "scan" } else { "while" };
		let (axis_value, axis) = self.axis_option(options, loop_name);
		let reverse = match options.iter().find(|option| option.name.name == "reverse") {
			Some(option) => self.eval(&option.value),
			None => Value::Bool(Some(false)),
		};
		let max = options
			.iter()
			.find(|option| option.name.name == "max")
			.map(|option| self.eval(&option.value));
		// the sequences of `scan` and the shapes of their elements
		let mut sequences: Vec<(TensorRef, ShapeValue)> = Vec::new();
		let mut length = Int::Unknown;
		let mut tuple_pattern = false;
		if let Some((_, sequence)) = scan {
			let value = self.eval(sequence);
			tuple_pattern = matches!(value, Value::Tuple(_));
			let items = match value {
				Value::Tuple(items) => items,
				other => vec![other],
			};
			for (index, item) in items.into_iter().enumerate() {
				let Value::Tensor(tensor) = item else { continue };
				let shape = self.shape(tensor);
				let (element, dim) = match axis.map(|axis| remove_axis(&shape, axis)) {
					Some(Ok(split)) => split,
					Some(Err(kind)) => {
						self.report_eval(&EvalError::new(kind, sequence.span));
						(ShapeValue::unknown(), Int::Unknown)
					}
					None => (ShapeValue::unknown(), Int::Unknown),
				};
				if index == 0 {
					length = dim;
				} else if length.equals(&dim) == Some(false) {
					self.report(
						Diagnostic::new(
							Code::SequenceLengths,
							sequence.span,
							format!(
								"the sequences of `scan` have the lengths {length} and {dim} along the scanned axis"
							),
						)
						.with_note("`scan` iterates over sequences of equal length"),
					);
				}
				sequences.push((tensor, element));
			}
		}
		if self.has_errors() {
			return Value::Unknown;
		}
		// spec §12.4: carried are the tensors bound before the loop and rebound in its body
		let mut pattern_bound = Vec::new();
		if let Some((pattern, _)) = scan {
			pattern_names(pattern, &mut pattern_bound);
		}
		let mut carried: Vec<(String, TensorRef)> = Vec::new();
		for name in assigned_names(body) {
			if pattern_bound.contains(&name) {
				continue;
			}
			if let Some(Value::Tensor(tensor)) = self.lookup(&name) {
				carried.push((name, *tensor));
			}
		}
		let mut inputs = Vec::new();
		{
			let Some(builder) = self.store.graph.as_ref() else { return Value::Unknown };
			for ((tensor, _), name) in
				sequences.iter().zip(pattern_bound.iter().chain(std::iter::repeat(&String::new())))
			{
				let name = if name.is_empty() { "sequence".to_owned() } else { name.clone() };
				inputs.push(NodeInput { name, value: builder.value_of(*tensor) });
			}
			for (name, tensor) in &carried {
				inputs.push(NodeInput { name: name.clone(), value: builder.value_of(*tensor) });
			}
		}
		let Some(builder) = self.store.graph.as_mut() else { return Value::Unknown };
		let segment = builder.segment(loop_name);
		let id = builder.id_of(&segment);
		let frame_kind = match kind {
			LoopFrame::Scan => {
				NodeKind::Scan { axis: axis_value.clone(), reverse, body: LoopBody::default() }
			}
			LoopFrame::While => NodeKind::While {
				max,
				axis: axis_value.clone(),
				condition: None,
				body: LoopBody::default(),
			},
		};
		let Some(frame) = builder.add_node(id.clone(), frame_kind, inputs, span) else {
			return Value::Unknown;
		};
		let mut shapes: Vec<ShapeValue> =
			carried.iter().map(|(_, tensor)| self.shape(*tensor)).collect();
		let mut passes = 0;
		let (body_info, condition_value, yielded) = loop {
			passes += 1;
			let Some(builder) = self.store.graph.as_mut() else { return Value::Unknown };
			let mark = builder.mark();
			let diagnostics = self.diagnostics.len();
			builder.open_body(frame, &segment, None);
			self.frames.push(Frame::new());
			self.yields.push(None);
			let mut body_info = LoopBody::default();
			// the elements of the sequences
			if let Some((pattern, _)) = scan {
				let mut element_values = Vec::with_capacity(sequences.len());
				for (index, (_, shape)) in sequences.iter().enumerate() {
					let name =
						pattern_bound.get(index).cloned().unwrap_or_else(|| index.to_string());
					let (tensor, value) = self.body_value(frame, &name, shape.clone());
					element_values.push(tensor);
					if let Some(value) = value {
						body_info.elements.push(value);
					}
				}
				let element = match <[Value; 1]>::try_from(element_values) {
					Ok([single]) if !tuple_pattern => single,
					Ok([single]) => Value::Tuple(vec![single]),
					Err(values) => Value::Tuple(values),
				};
				self.bind_pattern(pattern, element);
			}
			let mut inner = Vec::with_capacity(carried.len());
			for ((name, _), shape) in carried.iter().zip(&shapes) {
				let (tensor, value) = self.body_value(frame, name, shape.clone());
				self.bind(name, tensor.clone());
				inner.push((tensor, value));
			}
			let condition_value = condition.and_then(|condition| match self.eval(condition) {
				Value::Tensor(tensor) => self.store.graph.as_ref().and_then(|b| b.value_of(tensor)),
				_ => None,
			});
			self.block(&body.stmts);
			let yielded = self.yields.pop().flatten();
			let names = self.frames.pop().unwrap_or_default();
			if let Some(builder) = self.store.graph.as_mut() {
				builder.close();
			}
			let mut changed = false;
			for (index, ((name, _), (start, start_value))) in carried.iter().zip(&inner).enumerate()
			{
				let last = names.get(name).cloned().unwrap_or_else(|| start.clone());
				let last_shape = match &last {
					Value::Tensor(tensor) => self.shape(*tensor),
					_ => ShapeValue::unknown(),
				};
				let last_value = match &last {
					Value::Tensor(tensor) => {
						self.store.graph.as_ref().and_then(|b| b.value_of(*tensor))
					}
					_ => None,
				};
				if let (Some(inner), Some(last)) = (start_value, last_value) {
					body_info.carried.push(Carried { name: name.clone(), inner: *inner, last });
				}
				let Some(current) = shapes.get(index).cloned() else { continue };
				let mut merged = merge_shapes(&current, &last_shape);
				if passes >= MAX_PASSES && merged != current {
					merged = ShapeValue::unknown();
				}
				if merged != current {
					changed = true;
					if let Some(slot) = shapes.get_mut(index) {
						*slot = merged;
					}
				}
			}
			if changed && passes <= MAX_PASSES && !self.has_errors() {
				if let Some(builder) = self.store.graph.as_mut() {
					builder.truncate(mark);
				}
				self.diagnostics.truncate(diagnostics);
				continue;
			}
			break (body_info, condition_value, yielded);
		};
		let mut body_info = body_info;
		// the frame outputs: the final carried values, then the stacked results
		let mut results = Vec::new();
		for ((name, _), shape) in carried.iter().zip(&shapes) {
			let tensor = self.new_tensor(shape.clone());
			if let (Value::Tensor(handle), Some(builder)) = (&tensor, self.store.graph.as_mut()) {
				let value = builder.add_output(frame, format!("{id}:{name}"), shape.clone());
				builder.link(*handle, value);
			}
			self.bind(name, tensor);
		}
		let length = if kind == LoopFrame::Scan { length } else { Int::Unknown };
		for (index, value) in yielded.unwrap_or_default().into_iter().enumerate() {
			let Value::Tensor(tensor) = value else {
				results.push(Value::Unknown);
				continue;
			};
			let shape = match axis {
				Some(axis) => insert_axis(&self.shape(tensor), axis, length.clone()),
				None => ShapeValue::unknown(),
			};
			if let Some(value) = self.store.graph.as_ref().and_then(|b| b.value_of(tensor)) {
				body_info.yields.push(value);
			}
			let name =
				targets.get(index).map_or_else(|| index.to_string(), |target| (*target).to_owned());
			let stacked = self.new_tensor(shape.clone());
			if let (Value::Tensor(handle), Some(builder)) = (&stacked, self.store.graph.as_mut()) {
				let value = builder.add_output(frame, format!("{id}:{name}"), shape);
				builder.link(*handle, value);
			}
			results.push(stacked);
		}
		if let Some(node) = self.store.graph.as_mut().and_then(|b| b.node_mut(frame)) {
			match &mut node.kind {
				NodeKind::Scan { body, .. } => *body = body_info,
				NodeKind::While { body, condition, .. } => {
					*body = body_info;
					*condition = condition_value;
				}
				_ => {}
			}
		}
		match <[Value; 1]>::try_from(results) {
			Ok([single]) => single,
			Err(results) if results.is_empty() => Value::Unknown,
			Err(results) => Value::Tuple(results),
		}
	}

	/// A value inside a loop body named `name`: a scanned element or a carried value at the start
	/// of an iteration.
	fn body_value(
		&mut self,
		frame: NodeId,
		name: &str,
		shape: ShapeValue,
	) -> (Value, Option<ValueId>) {
		let tensor = self.new_tensor(shape.clone());
		let Value::Tensor(handle) = tensor else { return (tensor, None) };
		let Some(builder) = self.store.graph.as_mut() else { return (tensor, None) };
		let segment = builder.segment(name);
		let id = builder.id_of(&segment);
		let value = builder.add_value(id, shape, Producer::Body { frame });
		builder.link(handle, value);
		(tensor, Some(value))
	}
}

/// The names that the assignments of a block bind, in order of their first binding (spec §12.4:
/// the candidates for carried values).
fn assigned_names(block: &Block) -> Vec<String> {
	fn visit(block: &Block, names: &mut Vec<String>) {
		for stmt in &block.stmts {
			match &stmt.kind {
				StmtKind::Assign { targets, value, .. } => {
					for target in &targets.names {
						if target.name != "_" && !names.contains(&target.name) {
							names.push(target.name.clone());
						}
					}
					if let crate::ast::Value::Loop(lp) = value {
						visit(&lp.body, names);
					}
				}
				StmtKind::If(conditional) | StmtKind::Cond(conditional) => {
					let mut current = conditional;
					loop {
						visit(&current.then_body, names);
						match &current.else_branch {
							None => break,
							Some(Else::Block(block)) => {
								visit(block, names);
								break;
							}
							Some(Else::Chain(next)) => current = next,
						}
					}
				}
				StmtKind::Loop(lp) => visit(&lp.body, names),
				StmtKind::Group { body, .. } => visit(body, names),
				_ => {}
			}
		}
	}
	let mut names = Vec::new();
	visit(block, &mut names);
	names
}
