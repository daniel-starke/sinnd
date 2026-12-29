//! Emitting the import IR as SiNND definitions (interop §5.1, §5.3): one statement per node in
//! the order of the ONNX graph, std op calls with their operator spellings where SiNND has them
//! (spec §8.5), weights as `param`/`state` declarations, constants as literals or `const(...)`,
//! and the ONNX names of values that are no identifiers in `@onnx_name`. A chain of single-use
//! values rebinds one name (`x = ...`, `x = ...`) instead of naming every ONNX value.

use super::build::{InputUse, live_nodes, value_use};
use super::catalog::{Mapped, Use};
use super::fold::Folded;
use super::ir::{Body, Generated, Kind, Node, Origin, ValueIx};
use super::names::{Namespace, base_name, sanitize};
use super::{Importer, Lower};
use crate::onnx::DataType;
use sinnd::ast::*;
use sinnd::diag::Code;
use sinnd::modules::StdModule;
use sinnd::source::Span;
use sinnd::statics::{FloatValue, Int, ShapeValue, TensorIndex, Value as StaticValue};
use std::collections::BTreeMap;

/// Constants with at most this many elements become `const(...)`, larger ones a `state`
/// (interop §5.1).
pub(crate) const MAX_CONST_ELEMENTS: usize = 16;

/// AST constructors; every node gets the span of the import.
pub(crate) struct Ast {
	pub span: Span,
}

impl Ast {
	pub fn ident(&self, name: &str) -> Ident {
		Ident { name: name.to_owned(), span: self.span }
	}

	pub fn expr(&self, kind: ExprKind) -> Expr {
		Expr { kind, span: self.span }
	}

	pub fn name(&self, name: &str) -> Expr {
		self.expr(ExprKind::Name(name.to_owned()))
	}

	pub fn string(&self, text: &str) -> StrLit {
		StrLit { value: text.to_owned(), triple: text.contains('\n'), span: self.span }
	}

	pub fn call(&self, callee: &str, positional: Vec<Expr>, named: Vec<(String, Expr)>) -> Expr {
		let mut items: Vec<Arg> = positional.into_iter().map(Arg::Positional).collect();
		items.extend(named.into_iter().map(|(name, value)| Arg::Named {
			name: self.ident(&name),
			value,
			punned: false,
		}));
		let args = Args { items, semicolon: None, span: self.span };
		self.expr(ExprKind::Call { callee: Box::new(self.name(callee)), args })
	}

	pub fn binary(&self, op: BinaryOp, lhs: Expr, rhs: Expr) -> Expr {
		self.expr(ExprKind::Binary { op, lhs: Box::new(lhs), rhs: Box::new(rhs) })
	}

	pub fn unary(&self, op: UnaryOp, operand: Expr) -> Expr {
		self.expr(ExprKind::Unary { op, operand: Box::new(operand) })
	}

	pub fn stmt(&self, kind: StmtKind) -> Stmt {
		Stmt { annotations: Vec::new(), kind, span: self.span }
	}

	pub fn assign(&self, targets: Vec<String>, value: Expr) -> Stmt {
		let parenthesized = targets.len() > 1;
		let names = targets.iter().map(|name| self.ident(name)).collect();
		self.stmt(StmtKind::Assign {
			targets: Targets { names, parenthesized },
			shape: None,
			value: sinnd::ast::Value::Expr(value),
		})
	}

	pub fn annotation(&self, name: &str, args: Option<Vec<Arg>>) -> Annotation {
		Annotation {
			name: self.ident(name),
			args: args.map(|items| Args { items, semicolon: None, span: self.span }),
			span: self.span,
		}
	}

	pub fn block(&self, stmts: Vec<Stmt>) -> Block {
		Block { stmts, span: self.span }
	}

	/// A static value as an expression; `None` for values without literal form.
	pub fn value(
		&self,
		value: &StaticValue,
		parse: &mut dyn FnMut(&str) -> Option<Expr>,
	) -> Option<Expr> {
		Some(match value {
			StaticValue::Int(Int::Concrete(int)) if *int < 0 => {
				self.unary(UnaryOp::Neg, self.expr(ExprKind::Int(int.checked_neg()?)))
			}
			StaticValue::Int(Int::Concrete(int)) => self.expr(ExprKind::Int(*int)),
			StaticValue::Int(Int::Symbolic(_)) | StaticValue::Float(FloatValue::Symbolic(_)) => {
				parse(&value.to_string())?
			}
			StaticValue::Int(Int::Unknown) => return None,
			StaticValue::Float(FloatValue::Concrete(float)) if float.is_nan() => return None,
			StaticValue::Float(FloatValue::Concrete(float)) if float.is_infinite() => {
				let inf = self.name("inf");
				if *float < 0.0 { self.unary(UnaryOp::Neg, inf) } else { inf }
			}
			StaticValue::Float(FloatValue::Concrete(float))
				if *float < 0.0 || (*float == 0.0 && float.is_sign_negative()) =>
			{
				self.unary(UnaryOp::Neg, self.expr(ExprKind::Float(-float)))
			}
			StaticValue::Float(FloatValue::Concrete(float)) => self.expr(ExprKind::Float(*float)),
			StaticValue::Bool(Some(flag)) => self.expr(ExprKind::Bool(*flag)),
			StaticValue::Str(text) => self.expr(ExprKind::Str(self.string(text))),
			StaticValue::Symbol(name) => self.expr(ExprKind::Symbol(name.clone())),
			StaticValue::Nothing => self.expr(ExprKind::Nothing),
			StaticValue::Tuple(items) => {
				let items =
					items.iter().map(|item| self.value(item, parse)).collect::<Option<_>>()?;
				self.expr(ExprKind::Tuple(items))
			}
			StaticValue::Shape(shape) => self.expr(ExprKind::Shape(self.shape(shape, parse)?)),
			_ => return None,
		})
	}

	/// A shape literal; unknown dims are `_`.
	pub fn shape(
		&self,
		shape: &ShapeValue,
		parse: &mut dyn FnMut(&str) -> Option<Expr>,
	) -> Option<Shape> {
		let dims = shape.dims()?;
		let mut out = Vec::with_capacity(dims.len());
		for dim in dims {
			out.push(match dim {
				Int::Unknown => Dim::Unknown(self.span),
				dim => Dim::Expr(self.value(&StaticValue::Int(dim.clone()), parse)?),
			});
		}
		Some(Shape { dims: out, span: self.span })
	}
}

/// One emitted body: statements and the names of its values.
#[derive(Default)]
pub(crate) struct BodyNames {
	/// The expression of every value that has one: a name or a literal.
	pub exprs: BTreeMap<ValueIx, Expr>,
	/// The variable bound to every value.
	pub vars: BTreeMap<ValueIx, String>,
	/// The name of every shared instance (spec §9.2) declared so far, by instance.
	pub instances: BTreeMap<usize, String>,
}

/// The state of emitting one body.
pub(crate) struct EmitState {
	pub names: BodyNames,
	/// The value each variable holds.
	pub holder: BTreeMap<String, ValueIx>,
	/// The uses of every value not emitted yet.
	pub remaining: Vec<usize>,
	/// The preferred name of every value.
	pub hints: Vec<String>,
}

/// The value an alias stands for (`Cast`, output `Identity`s): its first input, transitively.
pub(crate) fn alias_root(body: &Body, mut value: ValueIx) -> ValueIx {
	for _ in 0..body.nodes.len() {
		let Some(Origin::Node { node, .. }) = body.value(value).map(|d| &d.origin) else { break };
		match body.nodes.get(*node) {
			Some(producer) if producer.kind == Kind::Alias => {
				match producer.inputs.first().copied().flatten() {
					Some(input) => value = input,
					None => break,
				}
			}
			_ => break,
		}
	}
	value
}

/// The state of emitting one definition.
pub(crate) struct DefinitionCx {
	pub names: Namespace,
	/// Names that may not be rebound: params and states.
	pub fixed: std::collections::BTreeSet<String>,
	/// Names reserved for values of the body: its outputs.
	pub own: std::collections::BTreeSet<String>,
	/// Constants too large for `const(...)`, declared as `state` at the top of the definition.
	pub hoisted: Vec<Stmt>,
}

impl Importer<'_> {
	/// Parses a static expression written by `Display` (symbolic dims).
	pub fn parse_expr(&mut self, text: &str) -> Option<Expr> {
		let source = self.map.add("<import>", text.to_owned());
		let mut diagnostics = sinnd::diag::Diagnostics::new();
		let expr = sinnd::parser::parse_expression(source, text, 0, &mut diagnostics)?;
		let mut names = Vec::new();
		collect_names(&expr, &mut names);
		self.static_names.extend(names);
		Some(expr)
	}

	pub fn ast(&self) -> Ast {
		Ast { span: self.span }
	}

	/// The expression of a static value.
	pub fn value_expr(&mut self, value: &StaticValue) -> Option<Expr> {
		let ast = self.ast();
		ast.value(value, &mut |text| self.parse_expr(text))
	}

	pub fn shape_ast(&mut self, shape: &ShapeValue) -> Option<Shape> {
		let ast = self.ast();
		ast.shape(shape, &mut |text| self.parse_expr(text))
	}

	/// The annotation of `sinnd.<name>` metadata: arguments that are static literals, else one
	/// string (interop §3.5).
	pub fn annotation_of(&mut self, name: &str, text: &str) -> Annotation {
		let ast = self.ast();
		if text.is_empty() {
			return ast.annotation(name, None);
		}
		let source_text = format!("f({text})");
		let source = self.map.add("<import>", source_text.clone());
		let mut diagnostics = sinnd::diag::Diagnostics::new();
		let parsed = sinnd::parser::parse_expression(source, &source_text, 0, &mut diagnostics);
		if let Some(Expr { kind: ExprKind::Call { args, .. }, .. }) = parsed {
			let literal = args.items.iter().all(|arg| match arg {
				Arg::Positional(expr) | Arg::Named { value: expr, .. } => is_literal(expr),
			});
			if literal && args.semicolon.is_none() {
				return ast.annotation(name, Some(args.items));
			}
		}
		let string = ast.expr(ExprKind::Str(ast.string(text)));
		ast.annotation(name, Some(vec![Arg::Positional(string)]))
	}

	/// Emits the statements of `body`; the values of `outer` are visible by their expressions.
	/// `outputs` names the body outputs (model outputs, branch results); `None` leaves them to
	/// the caller.
	pub fn emit_body(
		&mut self,
		body: &Body,
		cx: &mut DefinitionCx,
		outer: &BTreeMap<String, Expr>,
		inputs: &[(ValueIx, String)],
		outputs: &[String],
	) -> Lower<(Vec<Stmt>, BodyNames)> {
		let ast = self.ast();
		let live = live_nodes(body);
		let mut names = BodyNames::default();
		for (value, name) in inputs {
			names.exprs.insert(*value, ast.name(name));
			names.vars.insert(*value, name.clone());
		}
		let mut stmts: Vec<(Vec<String>, Stmt)> = Vec::new();
		// values seen from outside, weights, literals
		for (index, data) in body.values.iter().enumerate() {
			if data.origin == Origin::Outer
				&& let Some(expr) = outer.get(&data.onnx)
			{
				names.exprs.insert(index, expr.clone());
			}
			if let Some(expr) = self.literal(data.folded.as_ref()) {
				names.exprs.insert(index, expr);
			}
		}
		for (value, weight) in &body.weights {
			let Some(data) = body.value(*value) else { continue };
			let Some(kind) = weight.param_kind() else { continue };
			if names.exprs.contains_key(value) {
				continue;
			}
			let name = cx.names.claim(&sanitize(&data.onnx, "w"));
			cx.fixed.insert(name.clone());
			let shape = self.shape_ast(&data.shape);
			let mut stmt = ast.stmt(StmtKind::Param { kind, name: ast.ident(&name), shape });
			if name != data.onnx {
				let text = ast.expr(ExprKind::Str(ast.string(&data.onnx)));
				stmt.annotations
					.push(ast.annotation("onnx_name", Some(vec![Arg::Positional(text)])));
			}
			stmts.push((Vec::new(), stmt));
			if !data.doc.is_empty() {
				stmts.push((Vec::new(), ast.stmt(StmtKind::Doc(ast.string(&data.doc)))));
			}
			names.exprs.insert(*value, ast.name(&name));
			names.vars.insert(*value, name);
		}
		// constants too large for `const(...)` are `state`s (interop §5.1)
		let mut hoisted_nodes = Vec::new();
		for (index, node) in body.nodes.iter().enumerate() {
			if node.kind != Kind::Constant || !live.get(index).copied().unwrap_or(false) {
				continue;
			}
			let Some(output) = node.outputs.first().copied().flatten() else { continue };
			let Some(data) = body.value(output) else { continue };
			if names.exprs.contains_key(&output)
				|| data.folded.as_ref().is_some_and(|f| f.items.len() <= MAX_CONST_ELEMENTS)
			{
				continue;
			}
			let name = cx.names.claim(&base_name(&data.onnx, "constant"));
			cx.fixed.insert(name.clone());
			let shape = self.shape_ast(&data.shape);
			let mut stmt =
				ast.stmt(StmtKind::Param { kind: ParamKind::State, name: ast.ident(&name), shape });
			let note = ast.expr(ExprKind::Str(ast.string("constant")));
			stmt.annotations.push(ast.annotation("note", Some(vec![Arg::Positional(note)])));
			cx.hoisted.push(stmt);
			names.exprs.insert(output, ast.name(&name));
			names.vars.insert(output, name);
			hoisted_nodes.push(index);
		}
		// an alias counts for its source
		let roots: Vec<ValueIx> =
			(0..body.values.len()).map(|value| alias_root(body, value)).collect();
		let root = |value: ValueIx| roots.get(value).copied().unwrap_or(value);
		// the remaining uses of every value, for rebinding
		let mut remaining = vec![0usize; body.values.len()];
		for (index, node) in body.nodes.iter().enumerate() {
			if !live.get(index).copied().unwrap_or(false) || !emits(node) {
				continue;
			}
			for (position, input) in node.inputs.iter().enumerate() {
				if let Some(value) = input
					&& value_use(body, node, position) != InputUse::Static
					&& let Some(slot) = remaining.get_mut(root(*value))
				{
					*slot += 1;
				}
			}
			if let Kind::Size { tensor, .. } = node.kind
				&& let Some(slot) = remaining.get_mut(root(tensor))
			{
				*slot += 1;
			}
		}
		for &output in &body.outputs {
			if let Some(slot) = remaining.get_mut(root(output)) {
				*slot += 1;
			}
		}
		// an output computed through aliases names the value it aliases
		let output_names: BTreeMap<ValueIx, String> = body
			.outputs
			.iter()
			.zip(outputs)
			.rev()
			.map(|(value, name)| {
				let source = root(*value);
				let computed =
					matches!(body.value(source).map(|d| &d.origin), Some(Origin::Node { .. }))
						&& !names.exprs.contains_key(&source);
				(if computed { source } else { *value }, name.clone())
			})
			.collect();
		let hints = self.name_hints(body, &live, &output_names);
		// the variable that holds each value, and the value each variable holds
		let mut holder: BTreeMap<String, ValueIx> = BTreeMap::new();
		for (value, var) in &names.vars {
			holder.insert(var.clone(), *value);
		}
		let mut state = EmitState { names, holder, remaining, hints };
		for (index, node) in body.nodes.iter().enumerate() {
			if !live.get(index).copied().unwrap_or(false) {
				continue;
			}
			// aliases take the expression of their input
			if node.kind == Kind::Alias {
				if let (Some(Some(output)), Some(Some(input))) =
					(node.outputs.first(), node.inputs.first())
					&& let Some(expr) = state.names.exprs.get(input).cloned()
				{
					state.names.exprs.insert(*output, expr);
					if let Some(var) = state.names.vars.get(input).cloned() {
						state.names.vars.insert(*output, var);
					}
				}
				continue;
			}
			if !emits(node) || hoisted_nodes.contains(&index) {
				continue;
			}
			// inputs are read before the targets are bound
			for (position, input) in node.inputs.iter().enumerate() {
				if let Some(value) = input
					&& value_use(body, node, position) != InputUse::Static
					&& let Some(slot) = state.remaining.get_mut(root(*value))
				{
					*slot = slot.saturating_sub(1);
				}
			}
			if let Kind::Size { tensor, .. } = node.kind
				&& let Some(slot) = state.remaining.get_mut(root(tensor))
			{
				*slot = slot.saturating_sub(1);
			}
			let mut emitted = match &node.kind {
				Kind::Cond { .. } | Kind::Scan { .. } | Kind::While { .. } => {
					self.control_stmts(body, node, &mut state, cx)?
				}
				// interop §3.3: a run-time dim of a tensor, by name
				Kind::Size { tensor, axis, name } => {
					let Some(tensor) = state.names.exprs.get(tensor).cloned() else {
						return Err(self.error(
							Code::ImportUnsupported,
							format!("the input of node `{}` has no SiNND expression", node.name),
						));
					};
					let axis = ast.expr(ExprKind::Int(*axis));
					let size = ast.call("size", vec![tensor, axis], Vec::new());
					vec![ast.stmt(StmtKind::Let {
						pattern: Pattern::Name(ast.ident(name)),
						value: sinnd::ast::Value::Expr(size),
					})]
				}
				_ => {
					// spec §9.2: a shared instance is declared before its first call
					if let (Some(instance), Kind::Std(mapped)) =
						(body.instance_of(index), &node.kind)
						&& !state.names.instances.contains_key(&instance)
					{
						let name = cx.names.claim(&instance_name(body, node, &mapped.name));
						cx.fixed.insert(name.clone());
						let named = self.hparam_args(mapped, node)?;
						let mut value = ast.call(&mapped.name, Vec::new(), named);
						if let ExprKind::Call { args, .. } = &mut value.kind {
							args.semicolon = Some(0);
						}
						let stmt = ast.stmt(StmtKind::Let {
							pattern: Pattern::Name(ast.ident(&name)),
							value: sinnd::ast::Value::Expr(value),
						});
						stmts.push((node.group.clone(), stmt));
						state.names.instances.insert(instance, name);
					}
					let instance =
						body.instance_of(index).and_then(|i| state.names.instances.get(&i));
					let value_expr =
						self.node_expr(body, node, &state.names, instance.map(String::as_str))?;
					let result_count = result_count(self, node);
					let mut targets = Vec::with_capacity(result_count);
					for (position, output) in node.outputs.iter().enumerate().take(result_count) {
						let name = match output {
							Some(output) => {
								self.target(body, *output, position, &mut state, cx, root(*output))
							}
							None => "_".to_owned(),
						};
						targets.push(name);
					}
					while targets.len() < result_count {
						targets.push("_".to_owned());
					}
					let mut stmt =
						ast.assign(targets.clone(), value_expr.unwrap_or_else(|| ast.name("_")));
					// spec §6.3: a shape SiNND cannot infer is stated where the ONNX model has it
					let single =
						node.outputs.first().copied().flatten().filter(|_| targets.len() == 1);
					if let (Some(output), StmtKind::Assign { shape, .. }) = (single, &mut stmt.kind)
						&& targets[0] != "_"
						&& let Some(data) = body.value(output).filter(|d| d.annotate)
					{
						*shape = self.shape_ast(&data.shape);
					}
					vec![stmt]
				}
			};
			if let Some(last) = emitted.last_mut() {
				let instance = body.instance_of(index).and_then(|i| state.names.instances.get(&i));
				last.annotations = self.node_annotations(node, body, instance.map(String::as_str));
			}
			for stmt in emitted {
				stmts.push((node.group.clone(), stmt));
			}
			let doc: Vec<&str> =
				node.doc.lines().filter(|line| !line.starts_with("sinnd.")).collect();
			if !doc.is_empty() {
				let text = doc.join(
					"
",
				);
				stmts.push((node.group.clone(), ast.stmt(StmtKind::Doc(ast.string(&text)))));
			}
		}
		let names = state.names;
		Ok((group_statements(&ast, stmts), names))
	}

	/// The target name of node output `output`: `_` for literals and unused values, else a binding
	/// name from the hint of the value.
	pub fn target(
		&mut self,
		body: &Body,
		output: ValueIx,
		position: usize,
		state: &mut EmitState,
		cx: &mut DefinitionCx,
		root: ValueIx,
	) -> String {
		let ast = self.ast();
		if state.names.exprs.contains_key(&output)
			&& body.value(output).is_some_and(|d| d.folded.is_some())
		{
			// a literal: no binding needed
			return "_".to_owned();
		}
		if state.remaining.get(root).copied().unwrap_or(0) == 0 {
			return "_".to_owned();
		}
		let hint = state.hints.get(output).cloned().unwrap_or_else(|| format!("v{position}"));
		let name = self.binding_name(cx, &hint, &state.holder, &state.remaining);
		state.holder.insert(name.clone(), output);
		state.names.exprs.insert(output, ast.name(&name));
		state.names.vars.insert(output, name.clone());
		name
	}

	/// A name for a new binding: `base` if free, reserved for the body (an output) or if its value
	/// is no longer needed (rebinding, interop §5.3), else a fresh one.
	pub fn binding_name(
		&mut self,
		cx: &mut DefinitionCx,
		base: &str,
		holder: &BTreeMap<String, ValueIx>,
		remaining: &[usize],
	) -> String {
		match holder.get(base) {
			Some(&held) => {
				if remaining.get(held).copied().unwrap_or(1) == 0 && !cx.fixed.contains(base) {
					return base.to_owned();
				}
			}
			None if cx.own.contains(base) => return base.to_owned(),
			None => {}
		}
		cx.names.claim(base)
	}

	/// The preferred name of every value: its ONNX name, or for a value named after an op
	/// (`Mul`, `Index`, ...) that only one node reads, the name of that node's result, so chains
	/// of single-use values rebind one name (interop §5.3). Outputs take their output names.
	fn name_hints(
		&self,
		body: &Body,
		live: &[bool],
		output_names: &BTreeMap<ValueIx, String>,
	) -> Vec<String> {
		let mut readers: Vec<Vec<usize>> = vec![Vec::new(); body.values.len()];
		for (index, node) in body.nodes.iter().enumerate() {
			if !live.get(index).copied().unwrap_or(false) || !emits(node) {
				continue;
			}
			for (position, input) in node.inputs.iter().enumerate() {
				if let Some(value) = input
					&& value_use(body, node, position) != InputUse::Static
					&& let Some(slot) = readers.get_mut(*value)
					&& !slot.contains(&index)
				{
					slot.push(index);
				}
			}
		}
		let mut hints: Vec<String> =
			body.values.iter().map(|data| base_name(&data.onnx, "v")).collect();
		let anonymous =
			|name: &str| self.namespace.is_taken(name) || matches!(name, "Index" | "Const" | "v");
		for (value, name) in output_names {
			if let Some(slot) = hints.get_mut(*value) {
				slot.clone_from(name);
			}
		}
		for node in body.nodes.iter().rev() {
			for output in node.outputs.iter().flatten() {
				if output_names.contains_key(output) {
					continue;
				}
				let Some(hint) = hints.get(*output).cloned() else { continue };
				if !anonymous(&hint) {
					continue;
				}
				// control flow binds its results in its bodies; they name nothing before it
				let reader = match readers.get(*output).map(Vec::as_slice) {
					Some([reader]) => body
						.nodes
						.get(*reader)
						.filter(|r| {
							!matches!(
								r.kind,
								Kind::Cond { .. } | Kind::Scan { .. } | Kind::While { .. }
							)
						})
						.and_then(|r| r.outputs.first().copied().flatten()),
					_ => None,
				};
				let chained = reader.and_then(|r| hints.get(r).cloned()).filter(|h| !anonymous(h));
				let hint = chained.unwrap_or_else(|| {
					let mut lower = hint.clone();
					if let Some(first) = lower.get(0..1) {
						lower.replace_range(0..1, &first.to_lowercase());
					}
					if anonymous(&lower) { format!("{lower}_") } else { lower }
				});
				if let Some(slot) = hints.get_mut(*output) {
					*slot = hint;
				}
			}
		}
		hints
	}

	/// The annotations of the statement of a node; the params of a call of the shared instance
	/// `instance` need no `@onnx_name` where the member path gives their ONNX name.
	fn node_annotations(
		&mut self,
		node: &Node,
		_body: &Body,
		instance: Option<&str>,
	) -> Vec<Annotation> {
		let mut annotations = Vec::new();
		for (name, text) in &node.annotations {
			annotations.push(self.annotation_of(name, text));
		}
		if node.raised {
			let ast = self.ast();
			let text = ast.expr(ExprKind::Str(ast.string("raised")));
			annotations.push(ast.annotation("note", Some(vec![Arg::Positional(text)])));
		}
		if let Kind::Std(mapped) = &node.kind {
			let ast = self.ast();
			let mut args = Vec::new();
			for (position, used) in mapped.uses.iter().enumerate() {
				let Use::Param(param, _) = used else { continue };
				let onnx =
					node.inputs.get(position).copied().flatten().and_then(|v| _body.value(v));
				// interop §3.6: the member path of a param of a shared instance
				let member_path = instance.map(|instance| format!("{instance}.{param}"));
				if let Some(data) = onnx.filter(|data| {
					!node.group.is_empty() || member_path.as_ref() != Some(&data.onnx)
				}) {
					let text = ast.expr(ExprKind::Str(ast.string(&data.onnx)));
					args.push(Arg::Named { name: ast.ident(param), value: text, punned: false });
				}
			}
			if !args.is_empty() {
				annotations.push(ast.annotation("onnx_name", Some(args)));
			}
		}
		annotations
	}

	/// The hyper-parameters of a std op call as named arguments.
	fn hparam_args(&mut self, mapped: &Mapped, node: &Node) -> Lower<Vec<(String, Expr)>> {
		let mut named = Vec::with_capacity(mapped.hparams.len());
		for (name, value) in &mapped.hparams {
			let Some(expr) = self.value_expr(value) else {
				return Err(self.error(
					Code::ImportUnsupported,
					format!(
						"the value `{value}` of `{name}` of node `{}` has no SiNND form",
						node.name
					),
				));
			};
			named.push((name.clone(), expr));
		}
		Ok(named)
	}

	/// A literal for a folded scalar (rank 0), used where the value is read (spec §8.5).
	pub fn literal(&mut self, folded: Option<&Folded>) -> Option<Expr> {
		let folded = folded?;
		if folded.rank() != 0 {
			return None;
		}
		let value = folded.to_value()?;
		if matches!(value, StaticValue::Int(Int::Unknown)) {
			return None;
		}
		self.value_expr(&value)
	}

	/// The right side of the statement of a node; `instance` names the shared instance a std op
	/// call goes through.
	pub fn node_expr(
		&mut self,
		body: &Body,
		node: &Node,
		names: &BodyNames,
		instance: Option<&str>,
	) -> Lower<Option<Expr>> {
		let ast = self.ast();
		let input = |position: usize| -> Option<Expr> {
			node.inputs.get(position).copied().flatten().and_then(|v| names.exprs.get(&v).cloned())
		};
		let missing = |importer: &mut Self, position: usize| {
			let name = node
				.inputs
				.get(position)
				.copied()
				.flatten()
				.and_then(|v| body.value(v))
				.map_or("?", |d| d.onnx.as_str())
				.to_owned();
			importer.error(
				Code::ImportUnsupported,
				format!("the value `{name}` of node `{}` has no SiNND expression", node.name),
			)
		};
		Ok(Some(match &node.kind {
			Kind::Std(mapped) => {
				let Some(op) = self.catalog.program.definition(mapped.op) else { return Ok(None) };
				let signature_inputs: Vec<(String, bool)> = op
					.signature
					.inputs
					.iter()
					.map(|input| (input.name.name.clone(), input.variadic))
					.collect();
				let mut positional = Vec::new();
				let mut literal_operands = Vec::new();
				let mut named = Vec::new();
				let mut gap = false;
				for (name, variadic) in &signature_inputs {
					let positions: Vec<usize> = mapped
						.uses
						.iter()
						.enumerate()
						.filter(|(_, used)| matches!(used, Use::Tensor(n) if n == name))
						.map(|(position, _)| position)
						.collect();
					if positions.is_empty() {
						gap = true;
						continue;
					}
					for position in positions {
						let Some(expr) = input(position) else {
							return Err(missing(self, position));
						};
						if gap && !variadic {
							named.push((name.clone(), expr));
						} else {
							let literal = node
								.inputs
								.get(position)
								.copied()
								.flatten()
								.and_then(|v| body.value(v))
								.is_some_and(super::build::is_literal);
							literal_operands.push(literal);
							positional.push(expr);
						}
					}
				}
				// a call of a shared instance takes the tensors only (spec §9.2)
				if let Some(instance) = instance {
					return Ok(Some(ast.call(instance, positional, named)));
				}
				if let Some(expr) = operator_form(
					&ast,
					mapped.module,
					&mapped.name,
					&positional,
					&literal_operands,
					&named,
					body,
					node,
				) {
					return Ok(Some(expr));
				}
				named.extend(self.hparam_args(mapped, node)?);
				ast.call(&mapped.name, positional, named)
			}
			Kind::Index(indices) => {
				let Some(base) = input(0) else { return Err(missing(self, 0)) };
				let mut items = Vec::with_capacity(indices.len());
				for index in indices {
					items.push(match index {
						TensorIndex::Full => Index::Full(self.span),
						TensorIndex::Rest => Index::Rest(self.span),
						TensorIndex::Single(value) => match self.value_expr(value) {
							Some(expr) => Index::Expr(expr),
							None => return Err(missing(self, 0)),
						},
						TensorIndex::Slice { range, to_end } => {
							let start = self.value_expr(&StaticValue::Int(range.start.clone()));
							let stop = match to_end {
								true => Some(ast.expr(ExprKind::End)),
								false => self.value_expr(&StaticValue::Int(range.stop.clone())),
							};
							let step = match range.step {
								Int::Concrete(1) => None,
								ref step => Some(self.value_expr(&StaticValue::Int(step.clone()))),
							};
							let (Some(start), Some(stop)) = (start, stop) else {
								return Err(missing(self, 0));
							};
							let step = match step {
								Some(Some(step)) => Some(Box::new(step)),
								Some(None) => return Err(missing(self, 0)),
								None => None,
							};
							let is_full =
								matches!(start.kind, ExprKind::Int(0)) && *to_end && step.is_none();
							if is_full {
								Index::Full(self.span)
							} else {
								Index::Expr(ast.expr(ExprKind::Range {
									start: Box::new(start),
									step,
									stop: Box::new(stop),
								}))
							}
						}
					});
				}
				ast.expr(ExprKind::Index { base: Box::new(base), indices: items })
			}
			Kind::Generated { op, hparams } => {
				let Some(generated) = self.generated.get(*op).cloned() else { return Ok(None) };
				let mut positional = Vec::new();
				let mut named = Vec::new();
				let mut gap = false;
				for position in 0..generated.inputs.len() {
					match input(position) {
						Some(expr) if gap => named.push((format!("x{position}"), expr)),
						Some(expr) => positional.push(expr),
						None if node.inputs.get(position).copied().flatten().is_some() => {
							return Err(missing(self, position));
						}
						None => gap = true,
					}
				}
				for (name, value) in hparams {
					let Some(expr) = self.value_expr(value) else {
						return Err(self.error(
							Code::ImportUnsupported,
							format!(
								"the attribute `{name}` of node `{}` has no SiNND form",
								node.name
							),
						));
					};
					named.push((name.clone(), expr));
				}
				ast.call(&generated.name, positional, named)
			}
			Kind::Layer { layer, hparams } => {
				let Some(name) = self.layers.get(*layer).map(|l| l.name.clone()) else {
					return Ok(None);
				};
				let mut positional = Vec::new();
				for position in 0..node.inputs.len() {
					match input(position) {
						Some(expr) => positional.push(expr),
						None => positional.push(ast.expr(ExprKind::Nothing)),
					}
				}
				let mut named = Vec::new();
				for (name, value) in hparams {
					if let Some(expr) = self.value_expr(value) {
						named.push((name.clone(), expr));
					}
				}
				ast.call(&name, positional, named)
			}
			Kind::Constant => {
				let output = node.outputs.first().copied().flatten();
				let folded = output.and_then(|v| body.value(v)).and_then(|d| d.folded.clone());
				match folded.as_ref().and_then(Folded::to_value) {
					Some(value)
						if folded.as_ref().is_some_and(|f| f.items.len() <= MAX_CONST_ELEMENTS) =>
					{
						let Some(expr) = self.value_expr(&value) else {
							return Err(missing(self, 0));
						};
						ast.call("const", Vec::new(), vec![("value".to_owned(), expr)])
					}
					_ => return Ok(None),
				}
			}
			Kind::Alias
			| Kind::Raised
			| Kind::Size { .. }
			| Kind::Cond { .. }
			| Kind::Scan { .. }
			| Kind::While { .. } => {
				return Ok(None);
			}
		}))
	}

	/// The model or layer signature output names of a body: sanitized ONNX names, unique.
	pub fn output_names(&mut self, body: &Body, cx: &mut DefinitionCx) -> Vec<String> {
		body.outputs
			.iter()
			.map(|&value| {
				let onnx = body.value(value).map_or("y", |d| d.onnx.as_str());
				let name = cx.names.claim(&sanitize(onnx, "y"));
				cx.own.insert(name.clone());
				name
			})
			.collect()
	}

	/// `y = Identity(...)` for outputs that no node binds under their name.
	pub fn output_fixups(
		&mut self,
		body: &Body,
		names: &BodyNames,
		outputs: &[String],
		stmts: &mut Vec<Stmt>,
	) -> Lower<()> {
		let ast = self.ast();
		for (value, name) in body.outputs.iter().zip(outputs) {
			let named = |expr: &Expr| matches!(&expr.kind, ExprKind::Name(n) if n == name);
			if names.vars.get(value) == Some(name) || names.exprs.get(value).is_some_and(named) {
				continue;
			}
			let Some(expr) = names.exprs.get(value).cloned() else {
				let onnx = body.value(*value).map_or("?", |d| d.onnx.as_str()).to_owned();
				return Err(self.error(
					Code::ImportUnsupported,
					format!("the graph output `{onnx}` has no SiNND expression"),
				));
			};
			// spec §6.2: a name can be bound to another tensor without a node
			let value = match expr.kind {
				ExprKind::Name(_) => expr,
				_ => ast.call("Identity", vec![expr], Vec::new()),
			};
			stmts.push(ast.assign(vec![name.clone()], value));
		}
		Ok(())
	}

	/// The `op` declaration of a generated op (interop §5.1).
	pub fn generated_definition(&mut self, generated: &Generated) -> Definition {
		let ast = self.ast();
		let mut annotations = Vec::new();
		let mut onnx_args =
			vec![Arg::Positional(ast.expr(ExprKind::Str(ast.string(&generated.op_type))))];
		if !generated.domain.is_empty() {
			onnx_args.push(Arg::Named {
				name: ast.ident("domain"),
				value: ast.expr(ExprKind::Str(ast.string(&generated.domain))),
				punned: false,
			});
		}
		annotations.push(ast.annotation("onnx", Some(onnx_args)));
		if generated.attributes.iter().any(|a| a.hparam != a.onnx) {
			let args = generated
				.attributes
				.iter()
				.map(|a| Arg::Named {
					name: ast.ident(&a.onnx),
					value: ast.name(&a.hparam),
					punned: false,
				})
				.collect();
			annotations.push(ast.annotation("onnx_attr", Some(args)));
		}
		// spec §5.1: optional inputs follow the required ones
		let first_absent = generated.inputs.iter().position(|&absent| absent).unwrap_or(usize::MAX);
		let inputs = generated
			.inputs
			.iter()
			.enumerate()
			.map(|(index, _)| Input {
				annotations: Vec::new(),
				name: ast.ident(&format!("x{index}")),
				variadic: false,
				shape: None,
				optional: index >= first_absent,
				span: self.span,
			})
			.collect();
		let hparams = generated
			.attributes
			.iter()
			.map(|a| HyperParam {
				name: ast.ident(&a.hparam),
				ty: self.type_ast(a.ty),
				default: None,
				span: self.span,
			})
			.collect();
		let outputs = (0..generated.outputs.max(1))
			.map(|index| Output {
				name: ast.ident(&if generated.outputs <= 1 {
					"y".to_owned()
				} else {
					format!("y{index}")
				}),
				variadic: false,
				shape: None,
				span: self.span,
			})
			.collect();
		Definition {
			annotations,
			kind: DefinitionKind::Op,
			name: ast.ident(&generated.name),
			signature: Signature {
				inputs,
				semicolon: !generated.attributes.is_empty(),
				hparams,
				outputs,
				outputs_parenthesized: true,
			},
			body: None,
			span: self.span,
		}
	}

	fn type_ast(&mut self, text: &str) -> Option<Type> {
		let ast = self.ast();
		let kind = |name: &str| match name {
			"int" => Some(TypeKind::Int),
			"float" => Some(TypeKind::Float),
			"string" => Some(TypeKind::String),
			"array" => Some(TypeKind::Array),
			_ => None,
		};
		if let Some(inner) = text.strip_prefix('(').and_then(|t| t.strip_suffix("...)")) {
			let item = Type { kind: kind(inner)?, span: ast.span };
			return Some(Type { kind: TypeKind::Variadic(Box::new(item)), span: ast.span });
		}
		Some(Type { kind: kind(text)?, span: ast.span })
	}

	/// The signature input of a body input: name, shape, `@dtype` and `@onnx_name`.
	pub fn signature_input(
		&mut self,
		body: &Body,
		value: ValueIx,
		cx: &mut DefinitionCx,
	) -> (Input, String) {
		let ast = self.ast();
		let data = body.value(value).cloned();
		let onnx = data.as_ref().map_or("x".to_owned(), |d| d.onnx.clone());
		let name = cx.names.claim(&sanitize(&onnx, "x"));
		let mut annotations = Vec::new();
		if let Some(data) = &data {
			let dtype = data.dtype;
			if dtype != DataType::FLOAT
				&& dtype != DataType::UNDEFINED
				&& let Some(type_name) = dtype.name()
			{
				let symbol = ast.expr(ExprKind::Symbol(type_name.to_owned()));
				annotations.push(ast.annotation("dtype", Some(vec![Arg::Positional(symbol)])));
			}
		}
		if name != onnx {
			let text = ast.expr(ExprKind::Str(ast.string(&onnx)));
			annotations.push(ast.annotation("onnx_name", Some(vec![Arg::Positional(text)])));
		}
		let shape = data.as_ref().and_then(|d| self.shape_ast(&d.shape));
		let input = Input {
			annotations,
			name: ast.ident(&name),
			variadic: false,
			shape,
			optional: false,
			span: self.span,
		};
		(input, name)
	}
}

/// Number of results a node's statement binds.
fn result_count(importer: &Importer<'_>, node: &Node) -> usize {
	match &node.kind {
		Kind::Std(mapped) => mapped.outputs.len().max(1),
		Kind::Generated { op, .. } => importer.generated.get(*op).map_or(1, |g| g.outputs.max(1)),
		_ => node.outputs.len().max(1),
	}
}

/// Returns `true` for nodes that give a statement.
fn emits(node: &Node) -> bool {
	!matches!(node.kind, Kind::Alias | Kind::Raised)
		&& !(node.kind == Kind::Constant && node.outputs.iter().all(Option::is_none))
}

/// Returns `true` for static literal expressions (annotation arguments, interop §3.5).
fn is_literal(expr: &Expr) -> bool {
	match &expr.kind {
		ExprKind::Int(_)
		| ExprKind::Float(_)
		| ExprKind::Str(_)
		| ExprKind::Symbol(_)
		| ExprKind::Bool(_)
		| ExprKind::Nothing => true,
		ExprKind::Unary { op: UnaryOp::Neg, operand } => is_literal(operand),
		ExprKind::Tuple(items) => items.iter().all(is_literal),
		ExprKind::Paren(inner) => is_literal(inner),
		_ => false,
	}
}

/// The operator spelling of a std.core op call (spec §8.5), if it has one.
#[allow(clippy::too_many_arguments)]
fn operator_form(
	ast: &Ast,
	module: StdModule,
	name: &str,
	positional: &[Expr],
	literals: &[bool],
	named: &[(String, Expr)],
	body: &Body,
	node: &Node,
) -> Option<Expr> {
	if module != StdModule::Core || !named.is_empty() {
		return None;
	}
	let static_at = |index: usize| literals.get(index).copied().unwrap_or(false);
	let shapes_equal = || {
		let shape = |position: usize| {
			node.inputs
				.get(position)
				.copied()
				.flatten()
				.and_then(|v| body.value(v))
				.map(|d| &d.shape)
		};
		match (shape(0), shape(1)) {
			(Some(a), Some(b)) => {
				a.dims().is_some() && a == b && !a.dims().is_some_and(|d| d.contains(&Int::Unknown))
			}
			_ => false,
		}
	};
	match positional {
		[operand] => {
			let op = match name {
				"Neg" => UnaryOp::Neg,
				"Not" => UnaryOp::Not,
				"Transpose" => {
					return Some(ast.expr(ExprKind::Transpose(Box::new(operand.clone()))));
				}
				_ => return None,
			};
			if static_at(0) {
				return None;
			}
			Some(ast.unary(op, operand.clone()))
		}
		[a, b] => {
			let (static_a, static_b) = (static_at(0), static_at(1));
			if static_a && static_b {
				return None;
			}
			let op = match name {
				"Add" if !static_a && !static_b && shapes_equal() => BinaryOp::Add,
				"Add" => BinaryOp::DotAdd,
				"Sub" if !static_a && !static_b && shapes_equal() => BinaryOp::Sub,
				"Sub" => BinaryOp::DotSub,
				"Mul" if static_a || static_b => BinaryOp::Mul,
				"Mul" => BinaryOp::DotMul(sinnd::token::Spelling::Ascii),
				"Div" if static_b => BinaryOp::Div,
				"Div" => BinaryOp::DotDiv,
				"Pow" => BinaryOp::DotPow,
				"MatMul" if !static_a && !static_b => BinaryOp::Mul,
				"Equal" => BinaryOp::DotEq,
				"NotEqual" => BinaryOp::DotNotEq(sinnd::token::Spelling::Ascii),
				"Less" => BinaryOp::DotLess,
				"LessEqual" => BinaryOp::DotLessEq(sinnd::token::Spelling::Ascii),
				"Greater" => BinaryOp::DotGreater,
				"GreaterEqual" => BinaryOp::DotGreaterEq(sinnd::token::Spelling::Ascii),
				"And" => BinaryOp::DotAnd,
				"Or" => BinaryOp::DotOr,
				_ => return None,
			};
			Some(ast.binary(op, a.clone(), b.clone()))
		}
		_ => None,
	}
}

/// Wraps statements of equal group paths into `group` statements (spec §12.8).
fn group_statements(ast: &Ast, stmts: Vec<(Vec<String>, Stmt)>) -> Vec<Stmt> {
	fn build(ast: &Ast, items: &[(Vec<String>, Stmt)], depth: usize) -> Vec<Stmt> {
		let mut out = Vec::new();
		let mut index = 0;
		while index < items.len() {
			let (path, stmt) = &items[index];
			match path.get(depth) {
				None => {
					out.push(stmt.clone());
					index += 1;
				}
				Some(title) => {
					let end = items[index..]
						.iter()
						.position(|(other, _)| other.get(depth) != Some(title))
						.map_or(items.len(), |offset| index + offset);
					let inner = build(ast, &items[index..end], depth + 1);
					out.push(ast.stmt(StmtKind::Group {
						title: ast.string(title),
						body: ast.block(inner),
					}));
					index = end;
				}
			}
		}
		out
	}
	build(ast, &stmts, 0)
}

/// The name of a shared instance: the common member of the ONNX names of its params
/// (`norm` of `norm.scale` and `norm.bias`, so a re-export gives the same member paths), else
/// the op name in lower case.
fn instance_name(body: &Body, node: &Node, op: &str) -> String {
	let Kind::Std(mapped) = &node.kind else { return op.to_lowercase() };
	let prefixes: Vec<Option<&str>> = mapped
		.uses
		.iter()
		.enumerate()
		.filter(|(_, used)| matches!(used, Use::Param(..)))
		.map(|(position, _)| {
			let data = node.inputs.get(position).copied().flatten().and_then(|v| body.value(v))?;
			data.onnx.rsplit_once('.').map(|(prefix, _)| prefix)
		})
		.collect();
	match prefixes.first() {
		Some(Some(prefix)) if prefixes.iter().all(|other| other == &Some(*prefix)) => {
			base_name(prefix, &op.to_lowercase())
		}
		_ => op.to_lowercase(),
	}
}
