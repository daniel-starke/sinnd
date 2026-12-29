//! Text dump of an AST as S-expressions, without spans. It is the `--dump ast` format of
//! `sinnd-check` and the golden output of parser tests: two files have the same AST if their dumps
//! are equal. Statements of a block stand on their own lines; expressions stay on one line.

use super::*;
use std::fmt::Write;

/// Dumps `file`, keeping redundant parentheses as `(paren ...)`.
///
/// @param[in] file - parsed or generated file
pub fn dump(file: &File) -> String {
	Dumper { out: String::new(), indent: 0, parens: true }.file(file)
}

/// Dumps `file` without redundant parentheses, so ASTs that differ only in parenthesization
/// compare equal.
///
/// @param[in] file - parsed or generated file
pub fn dump_without_parens(file: &File) -> String {
	Dumper { out: String::new(), indent: 0, parens: false }.file(file)
}

struct Dumper {
	out: String,
	indent: usize,
	parens: bool,
}

impl Dumper {
	fn file(mut self, file: &File) -> String {
		self.out.push_str("(file");
		self.indent += 1;
		for import in &file.imports {
			self.line();
			self.import(import);
		}
		for definition in &file.definitions {
			self.line();
			self.definition(definition);
		}
		self.out.push_str(")\n");
		self.out
	}

	fn line(&mut self) {
		self.out.push('\n');
		for _ in 0..self.indent {
			self.out.push_str("  ");
		}
	}

	fn text(&mut self, text: &str) {
		self.out.push_str(text);
	}

	fn string(&mut self, value: &str) {
		let _ = write!(self.out, "{value:?}");
	}

	fn import(&mut self, import: &Import) {
		self.text("(import ");
		match &import.module {
			Module::Path(parts) => {
				let path: Vec<_> = parts.iter().map(|p| p.name.as_str()).collect();
				self.text(&path.join("."));
			}
			Module::File(file) => self.string(&file.value),
		}
		match &import.items {
			ImportItems::All => {}
			ImportItems::Alias(alias) => {
				let _ = write!(self.out, " (as {})", alias.name);
			}
			ImportItems::Names(names) => {
				self.text(" (names");
				for name in names {
					let _ = write!(self.out, " {}", name.name);
				}
				self.text(")");
			}
		}
		self.text(")");
	}

	fn annotations(&mut self, annotations: &[Annotation]) {
		for annotation in annotations {
			let _ = write!(self.out, " (@{}", annotation.name.name);
			if let Some(args) = &annotation.args {
				self.args(args);
			}
			self.text(")");
		}
	}

	fn definition(&mut self, definition: &Definition) {
		let _ = write!(self.out, "({} {}", definition.kind.as_str(), definition.name.name);
		self.annotations(&definition.annotations);
		self.indent += 1;
		let signature = &definition.signature;
		for input in &signature.inputs {
			self.line();
			self.text("(input");
			self.annotations(&input.annotations);
			let _ = write!(self.out, " {}", input.name.name);
			if input.variadic {
				self.text("...");
			}
			if let Some(shape) = &input.shape {
				self.text(" ");
				self.shape(shape);
			}
			if input.optional {
				self.text(" (= nothing)");
			}
			self.text(")");
		}
		if signature.semicolon {
			self.line();
			self.text(";");
		}
		for hparam in &signature.hparams {
			self.line();
			let _ = write!(self.out, "(hparam {}", hparam.name.name);
			if let Some(ty) = &hparam.ty {
				self.text(" ");
				self.ty(ty);
			}
			if let Some(default) = &hparam.default {
				self.text(" (= ");
				self.expr(default);
				self.text(")");
			}
			self.text(")");
		}
		self.line();
		self.text(if signature.outputs_parenthesized { "(outputs" } else { "(output" });
		for output in &signature.outputs {
			let _ = write!(self.out, " ({}", output.name.name);
			if output.variadic {
				self.text("...");
			}
			if let Some(shape) = &output.shape {
				self.text(" ");
				self.shape(shape);
			}
			self.text(")");
		}
		self.text(")");
		if let Some(body) = &definition.body {
			self.line();
			self.block(body);
		}
		self.indent -= 1;
		self.text(")");
	}

	fn ty(&mut self, ty: &Type) {
		match &ty.kind {
			TypeKind::Int => self.text("int"),
			TypeKind::Float => self.text("float"),
			TypeKind::Bool => self.text("bool"),
			TypeKind::String => self.text("string"),
			TypeKind::Shape => self.text("shape"),
			TypeKind::Array => self.text("array"),
			TypeKind::Layer => self.text("layer"),
			TypeKind::Enum(symbols) => {
				self.text("(enum");
				for symbol in symbols {
					let _ = write!(self.out, " :{}", symbol.name);
				}
				self.text(")");
			}
			TypeKind::Tuple(items) => self.types("tuple", items),
			TypeKind::Union(items) => self.types("union", items),
			TypeKind::Variadic(item) => {
				self.text("(variadic ");
				self.ty(item);
				self.text(")");
			}
			TypeKind::Paren(inner) if !self.parens => self.ty(inner),
			TypeKind::Paren(inner) => {
				self.text("(paren ");
				self.ty(inner);
				self.text(")");
			}
		}
	}

	fn types(&mut self, head: &str, items: &[Type]) {
		let _ = write!(self.out, "({head}");
		for item in items {
			self.text(" ");
			self.ty(item);
		}
		self.text(")");
	}

	fn shape(&mut self, shape: &Shape) {
		self.text("(shape");
		for dim in &shape.dims {
			self.text(" ");
			match dim {
				Dim::Expr(expr) => self.expr(expr),
				Dim::Unknown(_) => self.text("_"),
				Dim::Any(_) => self.text("..."),
				Dim::Variadic(name) => {
					let _ = write!(self.out, "{}...", name.name);
				}
			}
		}
		self.text(")");
	}

	fn args(&mut self, args: &Args) {
		for (index, arg) in args.items.iter().enumerate() {
			if args.semicolon == Some(index) {
				self.text(" ;");
			}
			self.text(" ");
			match arg {
				Arg::Positional(expr) => self.expr(expr),
				Arg::Named { name, value, .. } => {
					let _ = write!(self.out, "(= {} ", name.name);
					self.expr(value);
					self.text(")");
				}
			}
		}
		if args.semicolon == Some(args.items.len()) {
			self.text(" ;");
		}
	}

	fn expr(&mut self, expr: &Expr) {
		match &expr.kind {
			ExprKind::Int(value) => {
				let _ = write!(self.out, "{value}");
			}
			ExprKind::Float(value) => {
				let _ = write!(self.out, "{value:?}");
			}
			ExprKind::Str(literal) => self.string(&literal.value),
			ExprKind::Symbol(name) => {
				let _ = write!(self.out, ":{name}");
			}
			ExprKind::Bool(value) => {
				let _ = write!(self.out, "{value}");
			}
			ExprKind::Nothing => self.text("nothing"),
			ExprKind::End => self.text("end"),
			ExprKind::Name(name) => self.text(name),
			ExprKind::Paren(inner) if !self.parens => self.expr(inner),
			ExprKind::Paren(inner) => self.node("paren", &[inner]),
			ExprKind::Tuple(items) => {
				self.text("(tuple");
				for item in items {
					self.text(" ");
					self.expr(item);
				}
				self.text(")");
			}
			ExprKind::Shape(shape) => self.shape(shape),
			ExprKind::Unary { op, operand } => self.node(op.as_str(), &[operand]),
			ExprKind::Binary { op, lhs, rhs } => self.node(op.as_str(), &[lhs, rhs]),
			ExprKind::Juxtapose { coefficient, operand } => {
				self.node("juxt", &[coefficient, operand]);
			}
			ExprKind::Range { start, step: Some(step), stop } => {
				self.node("range", &[start, step, stop]);
			}
			ExprKind::Range { start, step: None, stop } => self.node("range", &[start, stop]),
			ExprKind::Call { callee, args } => {
				self.text("(call ");
				self.expr(callee);
				self.args(args);
				self.text(")");
			}
			ExprKind::Index { base, indices } => {
				self.text("(index ");
				self.expr(base);
				for index in indices {
					self.text(" ");
					match index {
						Index::Expr(expr) => self.expr(expr),
						Index::Full(_) => self.text(":"),
						Index::Rest(_) => self.text("..."),
					}
				}
				self.text(")");
			}
			ExprKind::Member { base, name } => {
				self.text("(. ");
				self.expr(base);
				let _ = write!(self.out, " {})", name.name);
			}
			ExprKind::Transpose(inner) => self.node("'", &[inner]),
			ExprKind::Splat(inner) => self.node("...", &[inner]),
		}
	}

	fn node(&mut self, head: &str, operands: &[&Expr]) {
		let _ = write!(self.out, "({head}");
		for operand in operands {
			self.text(" ");
			self.expr(operand);
		}
		self.text(")");
	}

	fn block(&mut self, block: &Block) {
		self.text("(block");
		self.indent += 1;
		for stmt in &block.stmts {
			self.line();
			self.stmt(stmt);
		}
		self.indent -= 1;
		self.text(")");
	}

	fn pattern(&mut self, pattern: &Pattern) {
		match pattern {
			Pattern::Name(name) => self.text(&name.name),
			Pattern::Tuple(items, _) => {
				self.text("(tuple");
				for item in items {
					self.text(" ");
					self.pattern(item);
				}
				self.text(")");
			}
		}
	}

	fn value(&mut self, value: &Value) {
		match value {
			Value::Expr(expr) => self.expr(expr),
			Value::Loop(looping) => self.looping(looping),
		}
	}

	fn stmt(&mut self, stmt: &Stmt) {
		let head = match &stmt.kind {
			StmtKind::Doc(_) => "doc",
			StmtKind::Let { .. } => "let",
			StmtKind::Param { kind, .. } => kind.as_str(),
			StmtKind::Assign { .. } => "assign",
			StmtKind::ShapeDecl { .. } => "decl",
			StmtKind::OutputShapes { .. } => "shapes",
			StmtKind::If(_) => "if",
			StmtKind::Cond(_) => "cond",
			StmtKind::Loop(_) => "loop",
			StmtKind::Yield(_) => "yield",
			StmtKind::Group { .. } => "group",
			StmtKind::Assert { .. } => "assert",
		};
		let _ = write!(self.out, "({head}");
		self.annotations(&stmt.annotations);
		self.text(" ");
		match &stmt.kind {
			StmtKind::Doc(doc) => self.string(&doc.value),
			StmtKind::Let { pattern, value } => {
				self.pattern(pattern);
				self.text(" ");
				self.value(value);
			}
			StmtKind::Param { name, shape, .. } => {
				self.text(&name.name);
				if let Some(shape) = shape {
					self.text(" ");
					self.shape(shape);
				}
			}
			StmtKind::Assign { targets, shape, value } => {
				if targets.parenthesized {
					self.text("(targets");
					for name in &targets.names {
						let _ = write!(self.out, " {}", name.name);
					}
					self.text(")");
				} else {
					let names: Vec<_> = targets.names.iter().map(|n| n.name.as_str()).collect();
					self.text(&names.join(" "));
				}
				if let Some(shape) = shape {
					self.text(" ");
					self.shape(shape);
				}
				self.text(" ");
				self.value(value);
			}
			StmtKind::ShapeDecl { name, shape } => {
				self.text(&name.name);
				self.text(" ");
				self.shape(shape);
			}
			StmtKind::OutputShapes { name, shapes } => {
				self.text(&name.name);
				self.text(" ");
				self.expr(shapes);
			}
			StmtKind::If(conditional) | StmtKind::Cond(conditional) => {
				self.conditional(conditional);
			}
			StmtKind::Loop(looping) => self.looping(looping),
			StmtKind::Yield(expr) => self.expr(expr),
			StmtKind::Group { title, body } => {
				self.string(&title.value);
				self.text(" ");
				self.block(body);
			}
			StmtKind::Assert { condition, message } => {
				self.expr(condition);
				if let Some(message) = message {
					self.text(" ");
					self.string(&message.value);
				}
			}
		}
		self.text(")");
	}

	fn conditional(&mut self, conditional: &Conditional) {
		self.expr(&conditional.condition);
		self.text(" ");
		self.block(&conditional.then_body);
		match &conditional.else_branch {
			None => {}
			Some(Else::Block(block)) => {
				self.text(" (else ");
				self.block(block);
				self.text(")");
			}
			Some(Else::Chain(chained)) => {
				self.text(" (else-chain ");
				self.conditional(chained);
				self.text(")");
			}
		}
	}

	fn looping(&mut self, looping: &Loop) {
		match &looping.kind {
			LoopKind::For { pattern, iterable } => {
				self.text("(for ");
				self.pattern(pattern);
				self.text(" ");
				self.expr(iterable);
			}
			LoopKind::Scan { pattern, sequence, options } => {
				self.text("(scan ");
				self.pattern(pattern);
				self.text(" ");
				self.expr(sequence);
				self.options(options);
			}
			LoopKind::While { condition, options } => {
				self.text("(while ");
				self.expr(condition);
				self.options(options);
			}
		}
		self.text(" ");
		self.block(&looping.body);
		self.text(")");
	}

	fn options(&mut self, options: &[LoopOption]) {
		for option in options {
			let _ = write!(self.out, " (= {} ", option.name.name);
			self.expr(&option.value);
			self.text(")");
		}
	}
}

/// Dumps one expression on one line, for tests.
#[cfg(test)]
pub(crate) fn dump_expr(expr: &Expr) -> String {
	let mut dumper = Dumper { out: String::new(), indent: 0, parens: true };
	dumper.expr(expr);
	dumper.out
}

/// Dumps one statement, for tests.
#[cfg(test)]
pub(crate) fn dump_stmt(stmt: &Stmt) -> String {
	let mut dumper = Dumper { out: String::new(), indent: 0, parens: true };
	dumper.stmt(stmt);
	dumper.out
}
