//! Chart of one definition as written, from its definition view (spec §2): symbolic shapes,
//! every static branch (an `if` frame with one lane per branch) and loops drawn once, with their
//! carried values as back-edges. Calls and operators become nodes when the definition view knows
//! their callee (spec §8.5, §9); layer calls are single nodes. Static expressions are no nodes;
//! static scalars used as tensors are constants. Names are resolved in source order: an
//! assignment rebinds a name for the statements after it (spec §6.2), names bound in branches are
//! merged after them (spec §12.3) and names rebound in a loop body are carried (spec §12.4).

use super::{
	Chart, Edge, Edges, Endpoint, Item, ItemId, ItemKind, Style, call_label, display_name,
};
use sinnd::ast::{
	Arg, Args, Block, Conditional, Definition, DefinitionKind, Else, Expr, ExprKind, Index, Loop,
	LoopKind, ParamKind, Pattern, Stmt, StmtKind, Targets, Value as AstValue,
};
use sinnd::format::{format_expr, format_pattern};
use sinnd::modules::Program;
use sinnd::semantics::builtins::Builtin;
use sinnd::view::DefinitionView;
use std::collections::{BTreeMap, BTreeSet};

/// Builds the chart of the definition of `view`.
///
/// @param[in] program - the program of the definition, for callee names
/// @param[in] view - the definition view
pub fn definition_chart(program: &Program, view: &DefinitionView<'_>) -> Chart {
	let definition = view.definition;
	let mut builder = Builder {
		program,
		view,
		prefix: definition.name.name.clone(),
		chart: Chart {
			title: definition.name.name.clone(),
			doc: definition.docstring().map(|doc| doc.value.clone()),
			..Chart::default()
		},
		edges: Edges::default(),
		used_ids: BTreeSet::new(),
		scopes: vec![BTreeMap::new()],
		collapse: None,
		hidden: 0,
		frames: Vec::new(),
	};
	builder.signature_inputs(definition);
	if let Some(body) = &definition.body {
		builder.block(body, None);
	}
	builder.signature_outputs(definition);
	builder.chart
}

/// Where a tensor comes from.
#[derive(Debug, Clone, PartialEq)]
enum Origin {
	Item(Endpoint),
	/// The value of a carried name at the start of an iteration of loop frame `frame`: its
	/// consumers get back-edges from the end of the body.
	Carried {
		frame: usize,
		name: String,
	},
}

/// A tensor source with the label of its edges.
#[derive(Debug, Clone, PartialEq)]
struct Source {
	origin: Origin,
	name: Option<String>,
	shape: Option<String>,
}

/// The value of an expression.
#[derive(Debug, Clone, PartialEq)]
enum Flow {
	Static,
	/// A tensor; several sources after branches merge.
	Tensor(Vec<Source>),
	/// The outputs of a multi-output call or a tuple, by output name.
	Multi(Vec<(String, Vec<Source>)>),
}

impl Flow {
	fn sources(self) -> Vec<Source> {
		match self {
			Flow::Static => Vec::new(),
			Flow::Tensor(sources) => sources,
			Flow::Multi(parts) => parts.into_iter().flat_map(|(_, sources)| sources).collect(),
		}
	}
}

/// A loop frame under construction.
struct LoopFrame {
	/// Consumers of carried values at the start of an iteration: name, consumer.
	pending: Vec<(String, Endpoint)>,
	yields: Option<Vec<Flow>>,
}

struct Builder<'a, 'p> {
	program: &'p Program,
	view: &'a DefinitionView<'p>,
	prefix: String,
	chart: Chart,
	edges: Edges,
	used_ids: BTreeSet<String>,
	/// Tensor names: one scope per open branch or loop body.
	scopes: Vec<BTreeMap<String, Vec<Source>>>,
	/// A collapsed container that stands for every node made inside it.
	collapse: Option<ItemId>,
	/// Inside `@hidden` statements: nodes pass their inputs through.
	hidden: usize,
	frames: Vec<LoopFrame>,
}

/// The names that assignments in `block` bind, also in nested blocks.
fn assigned_names(block: &Block, names: &mut BTreeSet<String>) {
	for stmt in &block.stmts {
		match &stmt.kind {
			StmtKind::Assign { targets, .. } => {
				names.extend(targets.names.iter().map(|target| target.name.clone()));
			}
			StmtKind::If(conditional) | StmtKind::Cond(conditional) => {
				let mut current = conditional;
				loop {
					assigned_names(&current.then_body, names);
					match &current.else_branch {
						None => break,
						Some(Else::Block(block)) => {
							assigned_names(block, names);
							break;
						}
						Some(Else::Chain(next)) => current = next,
					}
				}
			}
			StmtKind::Loop(lp) => assigned_names(&lp.body, names),
			StmtKind::Group { body, .. } => assigned_names(body, names),
			_ => {}
		}
	}
}

/// The expression without redundant parentheses.
fn unparenthesized(mut expr: &Expr) -> &Expr {
	while let ExprKind::Paren(inner) = &expr.kind {
		expr = inner;
	}
	expr
}

/// The count of the `@repeat(n)` of a callee (spec §13) as written: `n` with a hyper-parameter
/// replaced by its argument of the call (hyper-parameters are named, spec §9.1) or its default.
fn call_repeat(callee: &Definition, args: &Args) -> Option<String> {
	let annotation = sinnd::interop::annotation(callee, "repeat")?;
	let [(None, expr)] = sinnd::interop::arguments(annotation)[..] else { return None };
	let expr = unparenthesized(expr);
	let text = match &expr.kind {
		ExprKind::Name(name) => {
			let position = callee.signature.hparams.iter().position(|h| h.name.name == *name);
			let named = args.items.iter().find_map(|arg| match arg {
				Arg::Named { name: arg_name, value, .. } if arg_name.name == *name => Some(value),
				_ => None,
			});
			let default = position.and_then(|p| callee.signature.hparams.get(p)?.default.as_ref());
			named.or(default).map_or_else(|| name.clone(), format_expr)
		}
		_ => format_expr(expr),
	};
	(text != "1").then_some(text)
}

/// The iteration count of a `for` over `0:n` (spec §12.5), as written: `n`.
fn loop_count(iterable: &Expr) -> Option<String> {
	match &unparenthesized(iterable).kind {
		ExprKind::Range { start, step: None, stop }
			if matches!(unparenthesized(start).kind, ExprKind::Int(0)) =>
		{
			Some(format_expr(stop))
		}
		_ => None,
	}
}

impl Builder<'_, '_> {
	fn unique_id(&mut self, segment: &str) -> String {
		let mut id = format!("{}/{segment}", self.prefix);
		let mut number = 2;
		while self.used_ids.contains(&id) {
			id = format!("{}/{segment}#{number}", self.prefix);
			number += 1;
		}
		self.used_ids.insert(id.clone());
		id
	}

	fn add(&mut self, item: Item, parent: Option<ItemId>) -> ItemId {
		self.chart.add(item, parent)
	}

	fn lookup(&self, name: &str) -> Option<Vec<Source>> {
		self.scopes.iter().rev().find_map(|scope| scope.get(name)).cloned()
	}

	fn bind(&mut self, name: &str, sources: Vec<Source>) {
		if name == "_" {
			return;
		}
		if let Some(scope) = self.scopes.last_mut() {
			scope.insert(name.to_owned(), sources);
		}
	}

	/// The sources with the label of the binding at `span`.
	fn labeled(&self, sources: Vec<Source>, name: &str, span: sinnd::source::Span) -> Vec<Source> {
		let shape = self
			.view
			.binding(span)
			.and_then(|binding| binding.shape.as_ref())
			.map(ToString::to_string);
		sources
			.into_iter()
			.map(|source| Source {
				name: Some(display_name(name).to_owned()),
				shape: shape.clone(),
				..source
			})
			.collect()
	}

	/// Connects `source` to `to`; carried sources wait for the end of their loop body.
	fn emit(&mut self, source: &Source, to: Endpoint, back: bool) {
		match &source.origin {
			Origin::Item(from) => self.edges.connect(
				&mut self.chart,
				Edge {
					from: *from,
					to,
					name: source.name.clone(),
					shape: source.shape.clone(),
					back,
				},
			),
			Origin::Carried { frame, name } => {
				if let Some(frame) = self.frames.get_mut(*frame) {
					frame.pending.push((name.clone(), to));
				}
			}
		}
	}

	/// Adds a node with tensor `inputs` (port name, sources) and returns the sources of its
	/// outputs. Hidden nodes pass their inputs through; inside a collapsed container the
	/// container stands for the node.
	fn node(
		&mut self,
		mut item: Item,
		inputs: Vec<(String, Vec<Source>)>,
		outputs: Vec<String>,
		parent: Option<ItemId>,
	) -> Vec<Vec<Source>> {
		if self.hidden > 0 {
			let through: Vec<Source> =
				inputs.into_iter().flat_map(|(_, sources)| sources).collect();
			return outputs.iter().map(|_| through.clone()).collect();
		}
		if let Some(container) = self.collapse {
			for (_, sources) in &inputs {
				for source in sources {
					self.emit(source, Endpoint { item: container, port: None }, false);
				}
			}
			let source = Source {
				origin: Origin::Item(Endpoint { item: container, port: None }),
				name: None,
				shape: None,
			};
			return outputs.iter().map(|_| vec![source.clone()]).collect();
		}
		item.inputs = inputs.iter().map(|(name, _)| name.clone()).collect();
		item.outputs.clone_from(&outputs);
		let id = self.add(item, parent);
		for (port, (_, sources)) in inputs.iter().enumerate() {
			for source in sources {
				self.emit(source, Endpoint { item: id, port: Some(port) }, false);
			}
		}
		(0..outputs.len())
			.map(|port| {
				vec![Source {
					origin: Origin::Item(Endpoint { item: id, port: Some(port) }),
					name: None,
					shape: None,
				}]
			})
			.collect()
	}

	/// Adds a container (or, inside a collapsed container, nothing) and returns it.
	fn container(&mut self, item: Item, parent: Option<ItemId>) -> Option<ItemId> {
		if self.hidden > 0 || self.collapse.is_some() {
			return None;
		}
		Some(self.add(item, parent))
	}

	fn signature_inputs(&mut self, definition: &Definition) {
		for input in &definition.signature.inputs {
			let style = Style::from_ast(&input.annotations);
			let label = if input.variadic {
				format!("{}...", input.name.name)
			} else {
				input.name.name.clone()
			};
			let id = self.unique_id(&input.name.name);
			let mut item = Item::new(id.clone(), ItemKind::Input, label);
			item.tooltip.push(id);
			style.decorate(&mut item);
			if style.hidden {
				self.bind(&input.name.name, Vec::new());
				continue;
			}
			item.outputs.push(input.name.name.clone());
			let item = self.add(item, None);
			let source = Source {
				origin: Origin::Item(Endpoint { item, port: Some(0) }),
				name: None,
				shape: None,
			};
			let sources = self.labeled(vec![source], &input.name.name, input.name.span);
			self.bind(&input.name.name, sources);
		}
	}

	fn signature_outputs(&mut self, definition: &Definition) {
		if definition.kind == DefinitionKind::Op {
			return;
		}
		for output in &definition.signature.outputs {
			let id = self.unique_id(&format!("output:{}", output.name.name));
			let mut item = Item::new(id, ItemKind::Output, output.name.name.clone());
			item.inputs.push(output.name.name.clone());
			let item = self.add(item, None);
			for source in self.lookup(&output.name.name).unwrap_or_default() {
				self.emit(&source, Endpoint { item, port: Some(0) }, false);
			}
		}
	}

	fn block(&mut self, block: &Block, parent: Option<ItemId>) {
		let mut previous: Option<ItemId> = None;
		for stmt in &block.stmts {
			if let StmtKind::Doc(doc) = &stmt.kind {
				// spec §14: a string after an item documents it
				if let Some(item) = previous.and_then(|id| self.chart.item_mut(id)) {
					item.tooltip.extend(doc.value.lines().map(str::to_owned));
				}
				previous = None;
				continue;
			}
			previous = self.stmt(stmt, parent);
		}
	}

	/// Runs a statement; returns its item if it made exactly one.
	fn stmt(&mut self, stmt: &Stmt, parent: Option<ItemId>) -> Option<ItemId> {
		let style = Style::from_ast(&stmt.annotations);
		if style.hidden {
			self.hidden += 1;
		}
		let siblings = self.chart.children(parent).len();
		self.stmt_kind(stmt, parent, &style);
		if style.hidden {
			self.hidden -= 1;
			return None;
		}
		let made = self.chart.children(parent).len().saturating_sub(siblings);
		let decorated = style.label.is_some() || style.note.is_some() || style.color.is_some();
		match made {
			0 => None,
			1 => {
				let id = *self.chart.children(parent).last()?;
				if let Some(item) = self.chart.item_mut(id) {
					style.decorate(item);
				}
				Some(id)
			}
			_ if decorated => {
				// spec §13: the nodes of an annotated statement form a cluster
				let cluster_id = self.unique_id("@cluster");
				let mut cluster = Item::new(cluster_id.clone(), ItemKind::Cluster, String::new());
				cluster.tooltip.push(cluster_id);
				style.decorate(&mut cluster);
				Some(self.chart.wrap(parent, siblings, cluster))
			}
			_ => None,
		}
	}

	fn stmt_kind(&mut self, stmt: &Stmt, parent: Option<ItemId>, style: &Style) {
		match &stmt.kind {
			StmtKind::Param { kind, name, .. } => {
				let item_kind = match kind {
					ParamKind::Param => ItemKind::Param,
					ParamKind::State => ItemKind::State,
				};
				let id = self.unique_id(&name.name);
				let mut item = Item::new(id.clone(), item_kind, name.name.clone());
				item.tooltip.push(id);
				let outputs = self.node(item, Vec::new(), vec![name.name.clone()], parent);
				let sources = outputs.into_iter().next().unwrap_or_default();
				let sources = self.labeled(sources, &name.name, name.span);
				self.bind(&name.name, sources);
			}
			StmtKind::Assign { targets, value, .. } => self.assign(targets, value, parent),
			StmtKind::If(conditional) => self.branches(conditional, false, parent, style),
			StmtKind::Cond(conditional) => self.branches(conditional, true, parent, style),
			StmtKind::Loop(lp) => {
				self.run_loop(lp, parent, style);
			}
			StmtKind::Yield(expr) => {
				let flows = match &unparenthesized(expr).kind {
					ExprKind::Tuple(items) => {
						items.iter().map(|item| self.expr(item, parent, None)).collect()
					}
					_ => vec![self.expr(expr, parent, None)],
				};
				if let Some(frame) = self.frames.last_mut() {
					frame.yields = Some(flows);
				}
			}
			StmtKind::Group { title, body } => {
				let id = self.unique_id(&title.value);
				let mut item = Item::new(id.clone(), ItemKind::Group, title.value.clone());
				item.tooltip.push(id);
				item.collapsed = style.collapsed.unwrap_or(false);
				let container = self.container(item, parent);
				self.with_body(
					container,
					style,
					|builder, parent| builder.block(body, parent),
					parent,
				);
			}
			StmtKind::Doc(_)
			| StmtKind::Let { .. }
			| StmtKind::ShapeDecl { .. }
			| StmtKind::OutputShapes { .. }
			| StmtKind::Assert { .. } => {}
		}
	}

	/// Runs `body` inside `container`: its children go there, or into the container itself if it
	/// is collapsed.
	fn with_body(
		&mut self,
		container: Option<ItemId>,
		style: &Style,
		body: impl FnOnce(&mut Self, Option<ItemId>),
		parent: Option<ItemId>,
	) {
		let collapsed = container.is_some() && style.collapsed == Some(true);
		let saved = self.collapse;
		if collapsed {
			self.collapse = container;
		}
		body(self, container.or(parent));
		self.collapse = saved;
	}

	fn assign(&mut self, targets: &Targets, value: &AstValue, parent: Option<ItemId>) {
		let single = match targets.names.as_slice() {
			[target] if !targets.parenthesized => Some(target),
			_ => None,
		};
		let hint = single.and_then(|target| self.view.binding(target.span)).map(|b| b.id.clone());
		let flow = match value {
			AstValue::Expr(expr) => self.expr(expr, parent, hint),
			AstValue::Loop(lp) => self.run_loop(lp, parent, &Style::default()),
		};
		match single {
			Some(target) => {
				let sources = self.labeled(flow.sources(), &target.name, target.span);
				self.bind(&target.name, sources);
			}
			None => {
				let parts: Vec<Vec<Source>> = match flow {
					Flow::Multi(parts) if parts.len() == targets.names.len() => {
						parts.into_iter().map(|(_, sources)| sources).collect()
					}
					other => {
						let sources = other.sources();
						targets.names.iter().map(|_| sources.clone()).collect()
					}
				};
				for (target, sources) in targets.names.iter().zip(parts) {
					let sources = self.labeled(sources, &target.name, target.span);
					self.bind(&target.name, sources);
				}
			}
		}
	}

	/// `if` (all branches, spec §2) or `cond` (spec §12.3): one lane per branch; names bound in
	/// the branches are merged after them.
	fn branches(
		&mut self,
		conditional: &Conditional,
		dynamic: bool,
		parent: Option<ItemId>,
		style: &Style,
	) {
		let mut chain: Vec<(Option<&Expr>, &Block)> = Vec::new();
		let mut current = conditional;
		loop {
			chain.push((Some(&current.condition), &current.then_body));
			match &current.else_branch {
				None => break,
				Some(Else::Block(block)) => {
					chain.push((None, block));
					break;
				}
				Some(Else::Chain(next)) => current = next,
			}
		}
		let exhaustive = chain.last().is_some_and(|(condition, _)| condition.is_none());
		let keyword = if dynamic { "cond" } else { "if" };
		let id = self.unique_id(keyword);
		let kind = if dynamic { ItemKind::Cond } else { ItemKind::If };
		let mut item = Item::new(id.clone(), kind, keyword.to_owned());
		item.tooltip.push(id.clone());
		item.collapsed = style.collapsed.unwrap_or(false);
		// the conditions of `cond` are tensors read by the frame
		let mut conditions = Vec::new();
		if dynamic {
			for (condition, _) in &chain {
				if let Some(condition) = condition {
					conditions.push((
						format_expr(condition),
						self.expr(condition, parent, None).sources(),
					));
				}
			}
		}
		let container = self.container(item, parent);
		if let Some(container) = container {
			if let Some(item) = self.chart.item_mut(container) {
				item.inputs = conditions.iter().map(|(text, _)| text.clone()).collect();
			}
			for (port, (_, sources)) in conditions.iter().enumerate() {
				for source in sources {
					self.emit(source, Endpoint { item: container, port: Some(port) }, false);
				}
			}
		}
		let saved = self.collapse;
		if container.is_some() && style.collapsed == Some(true) {
			self.collapse = container;
		}
		let mut branch_scopes = Vec::new();
		for (index, (condition, block)) in chain.iter().enumerate() {
			let label = condition.map_or_else(|| "else".to_owned(), format_expr);
			let lane = container.and_then(|container| {
				if self.collapse.is_some() {
					return None;
				}
				let mut lane = Item::new(
					format!("{id}[{index}]"),
					ItemKind::Lane { index, pass_through: false },
					label,
				);
				lane.tooltip.push(lane.id.clone());
				Some(self.add(lane, Some(container)))
			});
			self.scopes.push(BTreeMap::new());
			self.block(block, lane.or(container).or(parent));
			branch_scopes.push(self.scopes.pop().unwrap_or_default());
		}
		if dynamic
			&& !exhaustive
			&& let Some(container) = container
			&& self.collapse.is_none()
		{
			let index = chain.len();
			let mut lane = Item::new(
				format!("{id}[{index}]"),
				ItemKind::Lane { index, pass_through: true },
				"pass-through".to_owned(),
			);
			lane.tooltip.push(lane.id.clone());
			self.add(lane, Some(container));
		}
		self.collapse = saved;
		let names: BTreeSet<String> =
			branch_scopes.iter().flat_map(|scope| scope.keys().cloned()).collect();
		for name in names {
			let outer = self.lookup(&name);
			let mut merged: Vec<Source> = Vec::new();
			let mut complete = true;
			for scope in &branch_scopes {
				match scope.get(&name).cloned().or_else(|| outer.clone()) {
					Some(sources) => merged.extend(sources),
					None => complete = false,
				}
			}
			if !exhaustive {
				match &outer {
					Some(sources) => merged.extend(sources.iter().cloned()),
					None => complete = false,
				}
			}
			// spec §12.3: visible after the branches if bound before or in every branch
			if complete {
				let mut unique = Vec::new();
				for source in merged {
					if !unique.contains(&source) {
						unique.push(source);
					}
				}
				self.bind(&name, unique);
			}
		}
	}

	/// Draws a loop once; returns its `yield` values.
	fn run_loop(&mut self, lp: &Loop, parent: Option<ItemId>, style: &Style) -> Flow {
		let (keyword, kind, header) = match &lp.kind {
			LoopKind::For { pattern, iterable } => (
				"for",
				ItemKind::For { count: None, unrolled: false },
				format!("{} in {}", format_pattern(pattern), format_expr(iterable)),
			),
			LoopKind::Scan { pattern, sequence, options } => {
				let mut header =
					format!("{} in {}", format_pattern(pattern), format_expr(sequence));
				for option in options {
					header.push_str(&format!(
						", {}={}",
						option.name.name,
						format_expr(&option.value)
					));
				}
				("scan", ItemKind::Scan, header)
			}
			LoopKind::While { condition, options } => {
				let mut header = format_expr(condition);
				for option in options {
					header.push_str(&format!(
						", {}={}",
						option.name.name,
						format_expr(&option.value)
					));
				}
				("while", ItemKind::While, header)
			}
		};
		// the sequences of `scan` are read outside the frame
		let sequences = match &lp.kind {
			LoopKind::Scan { sequence, .. } => Some(self.expr(sequence, parent, None)),
			_ => None,
		};
		let id = self.unique_id(keyword);
		let mut item = Item::new(id.clone(), kind, keyword.to_owned());
		item.subtitle = Some(header);
		if let LoopKind::For { iterable, .. } = &lp.kind {
			item.repeat = loop_count(iterable);
		}
		item.tooltip.push(id);
		item.collapsed = style.collapsed.unwrap_or(false);
		let container = self.container(item, parent);
		let saved = self.collapse;
		if container.is_some() && style.collapsed == Some(true) {
			self.collapse = container;
		}
		let body_parent = container.or(parent);
		let mut carried = BTreeSet::new();
		assigned_names(&lp.body, &mut carried);
		let carried: Vec<String> =
			carried.into_iter().filter(|name| self.lookup(name).is_some()).collect();
		let frame = self.frames.len();
		self.frames.push(LoopFrame { pending: Vec::new(), yields: None });
		self.scopes.push(BTreeMap::new());
		for name in &carried {
			let mut sources = self.lookup(name).unwrap_or_default();
			let label = sources.first().map(|s| (s.name.clone(), s.shape.clone()));
			let (label_name, label_shape) = label.unwrap_or((Some(name.clone()), None));
			sources.push(Source {
				origin: Origin::Carried { frame, name: name.clone() },
				name: label_name,
				shape: label_shape,
			});
			self.bind(name, sources);
		}
		match &lp.kind {
			LoopKind::Scan { pattern, .. } => {
				self.bind_scan_pattern(pattern, sequences.unwrap_or(Flow::Static));
			}
			LoopKind::While { condition, .. } => {
				let sources = self.expr(condition, body_parent, None).sources();
				if let Some(container) = container {
					// spec §12.7: the condition decides whether the next iteration runs
					for source in &sources {
						self.emit(source, Endpoint { item: container, port: None }, true);
					}
				}
			}
			LoopKind::For { pattern, iterable } => {
				// a tuple of tensors (`for f in feats`): its elements flow into the frame
				if let ExprKind::Name(name) = &iterable.kind
					&& let Some(sources) = self.lookup(name).filter(|sources| !sources.is_empty())
				{
					self.bind_scan_pattern(pattern, Flow::Tensor(sources));
				}
			}
		}
		self.block(&lp.body, body_parent);
		let body = self.scopes.pop().unwrap_or_default();
		let frame_state = self.frames.pop();
		self.collapse = saved;
		let own = |source: &Source| matches!(&source.origin, Origin::Carried { frame: f, .. } if *f == frame);
		for name in &carried {
			let Some(last) = body.get(name) else { continue };
			let last: Vec<Source> = last.iter().filter(|source| !own(source)).cloned().collect();
			if let Some(state) = &frame_state {
				for (pending, consumer) in &state.pending {
					if pending == name {
						for source in &last {
							self.emit(source, *consumer, true);
						}
					}
				}
			}
			self.bind(name, last);
		}
		match frame_state.and_then(|state| state.yields) {
			Some(mut flows) if flows.len() == 1 => flows.pop().unwrap_or(Flow::Static),
			Some(flows) => Flow::Multi(
				flows
					.into_iter()
					.enumerate()
					.map(|(i, flow)| (i.to_string(), flow.sources()))
					.collect(),
			),
			None => Flow::Static,
		}
	}

	fn bind_scan_pattern(&mut self, pattern: &Pattern, flow: Flow) {
		match pattern {
			Pattern::Name(ident) => {
				let sources = self.labeled(flow.sources(), &ident.name, ident.span);
				self.bind(&ident.name, sources);
			}
			Pattern::Tuple(patterns, _) => {
				let parts: Vec<Flow> = match flow {
					Flow::Multi(parts) if parts.len() == patterns.len() => {
						parts.into_iter().map(|(_, sources)| Flow::Tensor(sources)).collect()
					}
					other => {
						let sources = other.sources();
						patterns.iter().map(|_| Flow::Tensor(sources.clone())).collect()
					}
				};
				for (pattern, part) in patterns.iter().zip(parts) {
					self.bind_scan_pattern(pattern, part);
				}
			}
		}
	}

	/// A constant node for a static scalar used as a tensor (spec §8.5).
	fn constant(&mut self, expr: &Expr, parent: Option<ItemId>) -> Vec<Source> {
		let id = self.unique_id("Const");
		let mut item = Item::new(id.clone(), ItemKind::Const, format_expr(expr));
		item.tooltip.push(id);
		self.node(item, Vec::new(), vec![String::new()], parent)
			.into_iter()
			.next()
			.unwrap_or_default()
	}

	/// An operand of a tensor operator: a tensor, or a static scalar as a constant.
	fn operand(&mut self, expr: &Expr, parent: Option<ItemId>) -> Vec<Source> {
		match self.expr(expr, parent, None) {
			Flow::Static => self.constant(expr, parent),
			flow => flow.sources(),
		}
	}

	/// The node id: the binding name for the whole right side, else `segment`.
	fn node_id(&mut self, hint: Option<String>, segment: &str) -> String {
		match hint {
			Some(binding) if !self.used_ids.contains(&format!("{}/{binding}", self.prefix)) => {
				self.unique_id(&binding)
			}
			_ => self.unique_id(segment),
		}
	}

	fn operator(
		&mut self,
		expr: &Expr,
		symbol: &str,
		operands: &[&Expr],
		parent: Option<ItemId>,
		hint: Option<String>,
	) -> Flow {
		let Some(callee) = self.view.callees.get(&expr.span).copied() else { return Flow::Static };
		let callee_name =
			self.program.definition(callee).map_or_else(|| "?".to_owned(), |d| d.name.name.clone());
		let inputs: Vec<(String, Vec<Source>)> = operands
			.iter()
			.enumerate()
			.map(|(index, operand)| (index.to_string(), self.operand(operand, parent)))
			.collect();
		let id = self.node_id(hint, &callee_name);
		let mut item = Item::new(id.clone(), ItemKind::Operator, symbol.to_owned());
		item.tooltip = vec![id, callee_name];
		let names = callee_input_names(self.program, callee);
		let inputs = inputs
			.into_iter()
			.enumerate()
			.map(|(index, (name, sources))| (names.get(index).cloned().unwrap_or(name), sources))
			.collect();
		let outputs = self.node(item, inputs, vec![String::new()], parent);
		Flow::Tensor(outputs.into_iter().next().unwrap_or_default())
	}

	fn expr(&mut self, expr: &Expr, parent: Option<ItemId>, hint: Option<String>) -> Flow {
		match &expr.kind {
			ExprKind::Paren(inner) => self.expr(inner, parent, hint),
			ExprKind::Name(name) => match self.lookup(name) {
				Some(sources) => Flow::Tensor(sources),
				None => Flow::Static,
			},
			ExprKind::Unary { op, operand } => {
				self.operator(expr, op.as_str(), &[operand], parent, hint)
			}
			ExprKind::Binary { op, lhs, rhs } => {
				self.operator(expr, op.as_str(), &[lhs, rhs], parent, hint)
			}
			ExprKind::Transpose(operand) => self.operator(expr, "'", &[operand], parent, hint),
			ExprKind::Call { callee, args } => self.call(expr, callee, args, parent, hint),
			ExprKind::Index { base, indices } => {
				let Flow::Tensor(sources) = self.expr(base, parent, None) else {
					return Flow::Static;
				};
				let parts: Vec<String> = indices
					.iter()
					.map(|index| match index {
						Index::Expr(expr) => format_expr(expr),
						Index::Full(_) => ":".to_owned(),
						Index::Rest(_) => "...".to_owned(),
					})
					.collect();
				let id = self.node_id(hint, "Index");
				let mut item =
					Item::new(id.clone(), ItemKind::Index, format!("[{}]", parts.join(", ")));
				item.tooltip.push(id);
				let outputs =
					self.node(item, vec![("x".to_owned(), sources)], vec![String::new()], parent);
				Flow::Tensor(outputs.into_iter().next().unwrap_or_default())
			}
			ExprKind::Member { base, name } => match self.expr(base, parent, None) {
				Flow::Multi(parts) => parts
					.into_iter()
					.find(|(output, _)| *output == name.name)
					.map_or(Flow::Static, |(_, sources)| Flow::Tensor(sources)),
				_ => Flow::Static,
			},
			ExprKind::Tuple(items) => {
				let parts: Vec<(String, Vec<Source>)> = items
					.iter()
					.enumerate()
					.map(|(index, item)| {
						(index.to_string(), self.expr(item, parent, None).sources())
					})
					.collect();
				if parts.iter().all(|(_, sources)| sources.is_empty()) {
					Flow::Static
				} else {
					Flow::Multi(parts)
				}
			}
			ExprKind::Splat(inner) => self.expr(inner, parent, None),
			_ => Flow::Static,
		}
	}

	fn call(
		&mut self,
		expr: &Expr,
		callee: &Expr,
		args: &Args,
		parent: Option<ItemId>,
		hint: Option<String>,
	) -> Flow {
		if args.semicolon == Some(0) {
			// spec §9.2: a layer value
			return Flow::Static;
		}
		let definition = self.view.callees.get(&expr.span).copied();
		let callee_definition = definition.and_then(|id| self.program.definition(id));
		let input_names =
			definition.map(|id| callee_input_names(self.program, id)).unwrap_or_default();
		let variadic = callee_definition
			.and_then(|d| d.signature.inputs.iter().position(|input| input.variadic));
		let fixed_inputs = callee_definition.map_or(0, |d| d.signature.inputs.len());
		let mut inputs: Vec<(String, Vec<Source>)> = Vec::new();
		let mut statics: Vec<String> = Vec::new();
		let mut positional = 0;
		for (index, arg) in args.items.iter().enumerate() {
			let before_semicolon = args.semicolon.is_none_or(|semicolon| index < semicolon);
			match arg {
				Arg::Positional(value) => {
					let flow = self.expr(value, parent, None);
					let slot = match variadic {
						Some(at) if positional >= at => at,
						_ => positional,
					};
					let tensor_slot = before_semicolon && slot < fixed_inputs;
					match flow {
						Flow::Static if tensor_slot && variadic != Some(slot) => {
							let sources = self.constant(value, parent);
							inputs.push((
								input_names.get(slot).cloned().unwrap_or_default(),
								sources,
							));
							positional += 1;
						}
						Flow::Static => {
							statics.push(format_expr(value));
							positional = fixed_inputs.max(positional + 1);
						}
						flow => {
							let name = input_names.get(slot).cloned().unwrap_or_default();
							inputs.push((name, flow.sources()));
							if variadic != Some(slot) {
								positional += 1;
							}
						}
					}
				}
				Arg::Named { name, value, .. } => match self.expr(value, parent, None) {
					Flow::Static => statics.push(format!("{}={}", name.name, format_expr(value))),
					flow => inputs.push((name.name.clone(), flow.sources())),
				},
			}
		}
		let (kind, label, outputs, shared) = match callee_definition {
			Some(callee_definition) => {
				// a static math function called with static arguments computes a static value
				if callee_definition.kind == DefinitionKind::Op
					&& !callee_definition.signature.inputs.is_empty()
					&& inputs.iter().all(|(_, sources)| sources.is_empty())
				{
					return Flow::Static;
				}
				let kind = match callee_definition.kind {
					DefinitionKind::Op => ItemKind::Op,
					_ => ItemKind::Layer,
				};
				// the port of a single output has no name, as in the elaborated view
				let mut outputs: Vec<String> = callee_definition
					.signature
					.outputs
					.iter()
					.map(|o| o.name.name.clone())
					.collect();
				if outputs.len() == 1 {
					outputs[0].clear();
				}
				let shared = self.shared_instance(callee);
				(kind, callee_definition.name.name.clone(), outputs, shared)
			}
			// spec §7.5: the builtin op `Rearrange`, whose patterns are static arguments
			None if matches!(&callee.kind, ExprKind::Name(name) if name == sinnd::rearrange::NAME)
				&& !inputs.is_empty() =>
			{
				if let Some(first) = inputs.first_mut() {
					first.0 = "x".to_owned();
				}
				(ItemKind::Op, sinnd::rearrange::NAME.to_owned(), vec![String::new()], None)
			}
			None => {
				// a call of a layer value that the definition view does not know (spec §9.3)
				let builtin = matches!(&callee.kind, ExprKind::Name(name) if Builtin::from_name(name).is_some());
				if builtin || inputs.is_empty() {
					return Flow::Static;
				}
				let shared = self.shared_instance(callee);
				(ItemKind::Layer, format_expr(callee), vec![String::new()], shared)
			}
		};
		let id = self.node_id(hint, &label);
		// spec §13: `@dims(n)` of the callee with the symbolic names of this call
		let shown = match definition {
			Some(definition) => {
				let names = self.view.call_statics.get(&expr.span).map_or(&[][..], Vec::as_slice);
				call_label(self.program, definition, names)
			}
			None => label.clone(),
		};
		let mut item = Item::new(id.clone(), kind.clone(), shown);
		item.collapsed = kind == ItemKind::Layer;
		item.shared = shared;
		item.repeat = callee_definition.and_then(|callee| call_repeat(callee, args));
		item.tooltip = vec![
			id,
			if statics.is_empty() { label } else { format!("{label}({})", statics.join(", ")) },
		];
		let results = self.node(item, inputs, outputs.clone(), parent);
		match <[Vec<Source>; 1]>::try_from(results) {
			Ok([single]) => Flow::Tensor(single),
			Err(results) => Flow::Multi(outputs.into_iter().zip(results).collect()),
		}
	}

	/// The `let` name of a shared instance that `callee` names (spec §9.2).
	fn shared_instance(&self, callee: &Expr) -> Option<String> {
		let ExprKind::Name(name) = &callee.kind else { return None };
		let body = self.view.definition.body.as_ref()?;
		let mut found = false;
		visit_lets(body, &mut |pattern| {
			if matches!(pattern, Pattern::Name(ident) if ident.name == *name) {
				found = true;
			}
		});
		found.then(|| name.clone())
	}
}

/// Calls `f` with the pattern of every `let` in `block` and its nested blocks.
fn visit_lets(block: &Block, f: &mut impl FnMut(&Pattern)) {
	for stmt in &block.stmts {
		match &stmt.kind {
			StmtKind::Let { pattern, .. } => f(pattern),
			StmtKind::If(conditional) | StmtKind::Cond(conditional) => {
				let mut current = conditional;
				loop {
					visit_lets(&current.then_body, f);
					match &current.else_branch {
						None => break,
						Some(Else::Block(block)) => {
							visit_lets(block, f);
							break;
						}
						Some(Else::Chain(next)) => current = next,
					}
				}
			}
			StmtKind::Loop(lp) => visit_lets(&lp.body, f),
			StmtKind::Group { body, .. } => visit_lets(body, f),
			_ => {}
		}
	}
}

/// The tensor input names of a definition.
fn callee_input_names(program: &Program, id: sinnd::modules::DefinitionId) -> Vec<String> {
	program
		.definition(id)
		.map(|d| d.signature.inputs.iter().map(|input| input.name.name.clone()).collect())
		.unwrap_or_default()
}

#[cfg(test)]
mod tests;
