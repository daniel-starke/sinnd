//! Formatter: prints an AST as canonical SiNND text. Spacing and indentation (4 spaces per
//! block) are canonical; operator spellings (spec §8.4), parentheses and literals stay as written.
//! Given the source the AST was parsed from, the formatter also keeps comments, the line breaks
//! inside statements and up to one blank line between statements. Without source (ASTs built by
//! tools) it prints every statement on one line and adds the parentheses that precedence needs.

use crate::ast::*;
use crate::source::Span;

/// Columns per indentation level.
pub const INDENT_WIDTH: usize = 4;

/// The source text an AST was parsed from, with the comment spans of the parser.
#[derive(Debug, Clone, Copy)]
pub struct FormatSource<'a> {
	pub text: &'a str,
	pub comments: &'a [Span],
}

/// Formats `file`. With `source`, comments, line breaks inside statements, blank lines and the
/// spelling of literals are taken from it; it must be the text `file` was parsed from.
///
/// @param[in] file - file to print
/// @param[in] source - source text and comments of a parsed file, `None` for generated ASTs
pub fn format(file: &File, source: Option<FormatSource<'_>>) -> String {
	let mut printer = Printer::new(source);
	printer.file(file);
	printer.out
}

/// Formats a shape in canonical form, e.g. `[N, 2C, H / 2]` for messages.
///
/// @param[in] shape - shape to print
pub fn format_shape(shape: &Shape) -> String {
	let mut printer = Printer::new(None);
	printer.shape(shape);
	printer.out
}

/// Formats an expression in canonical form on one line, e.g. `x[:, 0:T]` for chart labels.
///
/// @param[in] expr - expression to print
pub fn format_expr(expr: &Expr) -> String {
	let mut printer = Printer::new(None);
	printer.expr(expr);
	printer.out
}

/// Formats a binding pattern in canonical form, e.g. `(i, c)`.
///
/// @param[in] pattern - pattern to print
pub fn format_pattern(pattern: &Pattern) -> String {
	let mut printer = Printer::new(None);
	printer.pattern(pattern);
	printer.out
}

impl<'a> Printer<'a> {
	fn new(source: Option<FormatSource<'a>>) -> Self {
		Printer {
			out: String::new(),
			text: source.map(|s| s.text),
			comments: source.map_or(&[], |s| s.comments),
			next_comment: 0,
			cursor: Some(0),
			indent: 0,
			column: 0,
			line_indent: 0,
			pending_indent: 0,
			at_line_start: true,
			pending_space: false,
			statement_indent: 0,
			continuations: Vec::new(),
		}
	}
}

/// Role of a token for continuation lines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
	Normal,
	/// `(` or `[`: continuation lines inside align to it or indent one level.
	Open,
	/// `)` or `]`
	Close,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Style {
	/// A token follows the bracket on its line: continuation lines align after the bracket.
	Align,
	/// A line break directly follows the bracket: continuation lines indent one level.
	Block,
}

/// An open bracket of the current statement.
#[derive(Debug, Clone, Copy)]
struct Continuation {
	/// Column after the bracket.
	align: usize,
	/// Indentation of the line with the bracket; a closing bracket on its own line gets it.
	opened_line_indent: usize,
	style: Option<Style>,
}

struct Printer<'a> {
	out: String,
	text: Option<&'a str>,
	comments: &'a [Span],
	next_comment: usize,
	/// Source offset after the last printed token whose source position is known.
	cursor: Option<usize>,
	/// Block level.
	indent: usize,
	/// Characters on the current output line.
	column: usize,
	/// Indentation of the current output line.
	line_indent: usize,
	/// Indentation of the next line, written with its first token.
	pending_indent: usize,
	at_line_start: bool,
	pending_space: bool,
	statement_indent: usize,
	continuations: Vec<Continuation>,
}

impl Printer<'_> {
	// --- output ---

	fn write_raw(&mut self, text: &str) {
		if self.at_line_start {
			self.out.extend(std::iter::repeat_n(' ', self.pending_indent));
			self.line_indent = self.pending_indent;
			self.column = self.pending_indent;
			self.at_line_start = false;
		} else if self.pending_space {
			self.out.push(' ');
			self.column += 1;
		}
		self.pending_space = false;
		self.out.push_str(text);
		match text.rfind('\n') {
			Some(index) => self.column = text.get(index + 1..).map_or(0, |t| t.chars().count()),
			None => self.column += text.chars().count(),
		}
	}

	fn newline(&mut self) {
		self.out.push('\n');
		self.at_line_start = true;
		self.column = 0;
		self.pending_space = false;
	}

	fn space(&mut self) {
		self.pending_space = true;
	}

	fn block_indent(&self) -> usize {
		self.indent * INDENT_WIDTH
	}

	/// Indentation of a continuation line inside the current statement.
	fn continuation_indent(&self, role: Role) -> usize {
		match self.continuations.last() {
			Some(open) if role == Role::Close => open.opened_line_indent,
			Some(Continuation { style: Some(Style::Block), opened_line_indent, .. }) => {
				opened_line_indent + INDENT_WIDTH
			}
			Some(open) => open.align,
			None => self.statement_indent + INDENT_WIDTH,
		}
	}

	// --- source tracking ---

	/// Returns the source text of `span`, if the source is known.
	fn source_text(&self, span: Span) -> Option<&str> {
		self.text?.get(span.start..span.end).filter(|text| !text.is_empty())
	}

	/// Finds `token` at the next non-blank, non-comment position after the cursor.
	fn sync(&self, token: &str) -> Option<(usize, usize)> {
		self.sync_from(self.cursor?, token)
	}

	/// Finds `token` at the next non-blank, non-comment position at or after `offset`.
	fn sync_from(&self, mut offset: usize, token: &str) -> Option<(usize, usize)> {
		let text = self.text?;
		loop {
			let rest = text.get(offset..)?;
			let trimmed = rest.trim_start_matches([' ', '\t', '\r', '\n']);
			offset += rest.len() - trimmed.len();
			if trimmed.starts_with('#') {
				offset += trimmed.find('\n').unwrap_or(trimmed.len());
				continue;
			}
			if !trimmed.starts_with(token) {
				return None;
			}
			let word_like = token.chars().last().is_some_and(|c| c.is_alphanumeric() || c == '_');
			let next = trimmed.get(token.len()..).and_then(|t| t.chars().next());
			if word_like && next.is_some_and(|c| c.is_alphanumeric() || c == '_') {
				return None;
			}
			return Some((offset, offset + token.len()));
		}
	}

	/// Returns the next comment that starts before `to`.
	fn comment_before(&self, to: usize) -> Option<Span> {
		self.comments.get(self.next_comment).copied().filter(|c| c.start < to)
	}

	fn comment_text(&self, comment: Span) -> &str {
		self.text.and_then(|t| t.get(comment.start..comment.end)).unwrap_or("#").trim_end()
	}

	/// Visual column (tabs to multiples of the indent width) of a source offset.
	fn source_column(&self, offset: usize) -> usize {
		let Some(text) = self.text else { return 0 };
		let before = text.get(..offset).unwrap_or("");
		let line = before.rfind('\n').and_then(|i| before.get(i + 1..)).unwrap_or(before);
		line.chars().fold(0, |column, ch| {
			if ch == '\t' { (column / INDENT_WIDTH + 1) * INDENT_WIDTH } else { column + 1 }
		})
	}

	fn count_newlines(&self, from: usize, to: usize) -> usize {
		self.text.and_then(|t| t.get(from..to)).map_or(0, |t| t.matches('\n').count())
	}

	/// Writes a comment after code on the current line, aligned to its source column if possible.
	fn trailing_comment(&mut self, comment: Span) {
		let target = self.source_column(comment.start);
		let padding = target.saturating_sub(self.column).max(1);
		self.out.extend(std::iter::repeat_n(' ', padding));
		let text = self.comment_text(comment).to_owned();
		self.out.push_str(&text);
		self.column += padding + text.chars().count();
		self.next_comment += 1;
	}

	fn own_line_comment(&mut self, comment: Span, indent: usize) {
		self.pending_indent = indent;
		let text = self.comment_text(comment).to_owned();
		self.write_raw(&text);
		self.next_comment += 1;
		self.newline();
	}

	/// Handles the source between two tokens of one statement: comments and a line break the
	/// author wrote are kept.
	fn inline_gap(&mut self, from: usize, to: usize, role: Role) {
		let has_break = self.count_newlines(from, to) > 0;
		if !has_break && self.comment_before(to).is_none() {
			return;
		}
		if role != Role::Close
			&& let Some(open) = self.continuations.last_mut()
			&& open.style.is_none()
		{
			open.style = Some(Style::Block);
		}
		let indent = self.continuation_indent(role);
		let mut last = from;
		let mut line_has_code = !self.at_line_start;
		while let Some(comment) = self.comment_before(to) {
			if line_has_code && self.count_newlines(last, comment.start) == 0 {
				self.trailing_comment(comment);
				self.newline();
			} else {
				if line_has_code {
					self.newline();
				}
				self.own_line_comment(comment, indent);
			}
			line_has_code = false;
			last = comment.end;
		}
		if line_has_code {
			self.newline();
		}
		self.pending_indent = indent;
	}

	/// Starts a new line before a statement or top-level item at `to`, keeping the comments
	/// before it and up to `max_blank` blank lines (at least `min_blank` after the previous item).
	fn line_gap(&mut self, to: Option<usize>, min_blank: usize, max_blank: usize) {
		let at_file_start = self.out.is_empty();
		let indent = self.block_indent();
		let (Some(from), Some(to)) = (self.cursor, to.filter(|_| self.text.is_some())) else {
			if !at_file_start {
				self.newline();
				for _ in 0..min_blank {
					self.newline();
				}
			}
			self.pending_indent = indent;
			return;
		};
		let mut last = from.min(to);
		let mut first_separation = true;
		let separate = |printer: &mut Self, newlines: usize, first: &mut bool| {
			if printer.out.is_empty() {
				return;
			}
			let blanks = newlines.saturating_sub(1);
			let blanks = if *first {
				blanks.clamp(min_blank, max_blank.max(min_blank))
			} else {
				blanks.min(1)
			};
			*first = false;
			if !printer.at_line_start {
				printer.newline();
			}
			for _ in 0..blanks {
				printer.newline();
			}
		};
		while let Some(comment) = self.comment_before(to) {
			let newlines = self.count_newlines(last, comment.start);
			if newlines == 0 && !self.at_line_start && !at_file_start {
				self.trailing_comment(comment);
			} else {
				separate(self, newlines, &mut first_separation);
				self.own_line_comment(comment, indent);
			}
			last = comment.end;
		}
		let newlines = self.count_newlines(last, to);
		separate(self, newlines, &mut first_separation);
		self.cursor = Some(to);
		self.pending_indent = indent;
	}

	/// Writes the comments before `to` at the current block indentation; used before `}`.
	fn flush_comments(&mut self, to: Option<usize>) {
		let (Some(_), Some(to)) = (self.cursor, to) else { return };
		if self.comment_before(to).is_none() {
			return;
		}
		self.line_gap(Some(to), 0, 0);
		if !self.at_line_start {
			self.newline();
		}
	}

	// --- tokens ---

	fn emit(&mut self, text: &str, position: Option<(usize, usize)>, role: Role) {
		match position {
			Some((start, end)) => {
				if let Some(from) = self.cursor.filter(|&cursor| cursor <= start) {
					self.inline_gap(from, start, role);
				}
				self.cursor = Some(end.max(self.cursor.unwrap_or(0)));
			}
			None => self.cursor = None,
		}
		if role != Role::Close
			&& let Some(open) = self.continuations.last_mut()
			&& open.style.is_none()
		{
			open.style = Some(Style::Align);
		}
		self.write_raw(text);
		match role {
			Role::Open => self.continuations.push(Continuation {
				align: self.column,
				opened_line_indent: self.line_indent,
				style: None,
			}),
			Role::Close => {
				self.continuations.pop();
			}
			Role::Normal => {}
		}
	}

	/// A token whose span is known (names, literals).
	fn word(&mut self, text: &str, span: Span) {
		let position = self.text.map(|_| (span.start, span.end));
		self.emit(text, position, Role::Normal);
	}

	/// Punctuation or a keyword, located in the source by scanning from the cursor.
	fn punct(&mut self, text: &str) {
		let position = self.sync(text);
		self.emit(text, position, Role::Normal);
	}

	fn open(&mut self, text: &str) {
		let position = self.sync(text);
		self.emit(text, position, Role::Open);
	}

	fn close(&mut self, text: &str) {
		let position = self.sync(text);
		self.emit(text, position, Role::Close);
	}

	fn keyword(&mut self, text: &str) {
		self.punct(text);
		self.space();
	}

	fn ident(&mut self, ident: &Ident) {
		self.word(&ident.name, ident.span);
	}

	/// `, ` between list items.
	fn comma(&mut self) {
		self.punct(",");
		self.space();
	}

	/// `text` with a space on both sides.
	fn spaced(&mut self, text: &str) {
		self.space();
		self.punct(text);
		self.space();
	}

	fn string(&mut self, literal: &StrLit) {
		let text = match self.source_text(literal.span) {
			// output uses LF also for a CRLF source
			Some(raw) if raw.starts_with('"') => raw.replace("\r\n", "\n"),
			_ => quote(&literal.value, literal.triple),
		};
		self.word(&text, literal.span);
	}

	// --- file level ---

	fn file(&mut self, file: &File) {
		for import in &file.imports {
			self.line_gap(Some(import.span.start), 0, 1);
			self.import(import);
		}
		for (index, definition) in file.definitions.iter().enumerate() {
			let min_blank = usize::from(index > 0 || !file.imports.is_empty());
			self.line_gap(Some(definition.span.start), min_blank, 1);
			self.definition(definition);
		}
		let end = self.text.map(str::len);
		while self.text.is_some() && self.comment_before(usize::MAX).is_some() {
			self.line_gap(end, 0, 1);
		}
		if !self.out.is_empty() && !self.out.ends_with('\n') {
			self.newline();
		}
	}

	fn begin_statement(&mut self) {
		self.continuations.clear();
		self.statement_indent = self.block_indent();
	}

	fn import(&mut self, import: &Import) {
		self.begin_statement();
		self.keyword("import");
		match &import.module {
			Module::Path(parts) => {
				for (index, part) in parts.iter().enumerate() {
					if index > 0 {
						self.punct(".");
					}
					self.ident(part);
				}
			}
			Module::File(file) => self.string(file),
		}
		match &import.items {
			ImportItems::All => {}
			ImportItems::Alias(alias) => {
				self.spaced("as");
				self.ident(alias);
			}
			ImportItems::Names(names) => {
				self.punct(":");
				self.space();
				for (index, name) in names.iter().enumerate() {
					if index > 0 {
						self.comma();
					}
					self.ident(name);
				}
			}
		}
	}

	/// Annotations before an item; each is followed by a line break if the source has one there,
	/// else by a space (or a line break for definitions without source).
	fn annotations(
		&mut self,
		annotations: &[Annotation],
		item_start: Option<usize>,
		break_default: bool,
	) {
		for (index, annotation) in annotations.iter().enumerate() {
			self.annotation(annotation);
			let next = annotations.get(index + 1).map(|a| a.span.start).or(item_start);
			let source_break = match (self.text, self.cursor, next) {
				(Some(_), Some(cursor), Some(next)) => {
					self.count_newlines(cursor.min(next), next) > 0
						|| self.comment_before(next).is_some()
				}
				_ => break_default,
			};
			if source_break {
				self.line_gap(next, 0, 0);
			} else {
				self.space();
			}
		}
	}

	fn annotation(&mut self, annotation: &Annotation) {
		self.punct("@");
		self.ident(&annotation.name);
		if let Some(args) = &annotation.args {
			self.args(args);
		}
	}

	fn definition(&mut self, definition: &Definition) {
		self.begin_statement();
		let keyword_start = definition
			.annotations
			.last()
			.and_then(|last| self.sync_from(last.span.end, definition.kind.as_str()))
			.map(|(start, _)| start);
		self.annotations(&definition.annotations, keyword_start, true);
		self.begin_statement();
		self.keyword(definition.kind.as_str());
		self.ident(&definition.name);
		self.signature(&definition.signature);
		if let Some(body) = &definition.body {
			self.space();
			self.block(body);
		}
	}

	fn signature(&mut self, signature: &Signature) {
		self.open("(");
		for (index, input) in signature.inputs.iter().enumerate() {
			if index > 0 {
				self.comma();
			}
			self.input(input);
		}
		if signature.semicolon {
			self.punct(";");
			if !signature.hparams.is_empty() {
				self.space();
			}
		}
		for (index, hparam) in signature.hparams.iter().enumerate() {
			if index > 0 {
				self.comma();
			}
			self.hparam(hparam);
		}
		self.close(")");
		self.spaced("->");
		if signature.outputs_parenthesized {
			self.open("(");
		}
		for (index, output) in signature.outputs.iter().enumerate() {
			if index > 0 {
				self.comma();
			}
			self.ident(&output.name);
			if output.variadic {
				self.punct("...");
			}
			if let Some(shape) = &output.shape {
				self.type_colon();
				self.shape(shape);
			}
		}
		if signature.outputs_parenthesized {
			self.close(")");
		}
	}

	/// `: ` before a shape or type.
	fn type_colon(&mut self) {
		self.punct(":");
		self.space();
	}

	fn input(&mut self, input: &Input) {
		for annotation in &input.annotations {
			self.annotation(annotation);
			self.space();
		}
		self.ident(&input.name);
		if input.variadic {
			self.punct("...");
		}
		if let Some(shape) = &input.shape {
			self.type_colon();
			self.shape(shape);
		}
		if input.optional {
			self.spaced("=");
			self.punct("nothing");
		}
	}

	fn hparam(&mut self, hparam: &HyperParam) {
		self.ident(&hparam.name);
		if let Some(ty) = &hparam.ty {
			self.type_colon();
			self.ty(ty);
		}
		if let Some(default) = &hparam.default {
			self.spaced("=");
			self.expr(default);
		}
	}

	fn ty(&mut self, ty: &Type) {
		match &ty.kind {
			TypeKind::Int => self.word("int", ty.span),
			TypeKind::Float => self.word("float", ty.span),
			TypeKind::Bool => self.word("bool", ty.span),
			TypeKind::String => self.word("string", ty.span),
			TypeKind::Shape => self.word("shape", ty.span),
			TypeKind::Array => self.word("array", ty.span),
			TypeKind::Layer => self.word("layer", ty.span),
			TypeKind::Enum(symbols) => {
				self.punct("enum");
				self.open("(");
				for (index, symbol) in symbols.iter().enumerate() {
					if index > 0 {
						self.comma();
					}
					let span = Span::new(
						symbol.span.source,
						symbol.span.start.saturating_sub(1),
						symbol.span.end,
					);
					self.word(&format!(":{}", symbol.name), span);
				}
				self.close(")");
			}
			TypeKind::Tuple(items) => {
				self.open("(");
				for (index, item) in items.iter().enumerate() {
					if index > 0 {
						self.comma();
					}
					self.ty(item);
				}
				if items.len() == 1 {
					self.punct(",");
				}
				self.close(")");
			}
			TypeKind::Variadic(item) => {
				self.open("(");
				self.ty(item);
				self.punct("...");
				self.close(")");
			}
			TypeKind::Union(members) => {
				for (index, member) in members.iter().enumerate() {
					if index > 0 {
						self.spaced("|");
					}
					if matches!(member.kind, TypeKind::Union(_)) {
						self.open("(");
						self.ty(member);
						self.close(")");
					} else {
						self.ty(member);
					}
				}
			}
			TypeKind::Paren(inner) => {
				self.open("(");
				self.ty(inner);
				self.close(")");
			}
		}
	}

	fn shape(&mut self, shape: &Shape) {
		self.open("[");
		for (index, dim) in shape.dims.iter().enumerate() {
			if index > 0 {
				self.comma();
			}
			match dim {
				Dim::Expr(expr) => self.expr(expr),
				Dim::Unknown(span) => self.word("_", *span),
				Dim::Any(span) => self.word("...", *span),
				Dim::Variadic(name) => {
					self.ident(name);
					self.punct("...");
				}
			}
		}
		self.close("]");
	}

	// --- statements ---

	fn block(&mut self, block: &Block) {
		let inline = match self.source_text(block.span) {
			Some(raw) => {
				block.stmts.len() <= 1
					&& !raw.contains('\n')
					&& self.comment_before(block.span.end).is_none()
			}
			None => block.stmts.is_empty(),
		};
		let saved_continuations = std::mem::take(&mut self.continuations);
		let saved_statement_indent = self.statement_indent;
		self.punct("{");
		if inline {
			for stmt in &block.stmts {
				self.space();
				self.begin_statement();
				self.stmt(stmt);
				self.space();
			}
			self.punct("}");
		} else {
			self.indent += 1;
			for (index, stmt) in block.stmts.iter().enumerate() {
				self.line_gap(Some(stmt_start(stmt)), 0, if index == 0 { 0 } else { 1 });
				self.begin_statement();
				self.stmt(stmt);
			}
			let close = self.text.map(|_| block.span.end.saturating_sub(1));
			self.flush_comments(close);
			self.indent -= 1;
			if !self.at_line_start {
				self.newline();
			}
			self.pending_indent = self.block_indent();
			if let Some(close) = close {
				self.cursor = self.cursor.map(|cursor| cursor.max(close));
			}
			self.punct("}");
		}
		self.continuations = saved_continuations;
		self.statement_indent = saved_statement_indent;
	}

	fn stmt(&mut self, stmt: &Stmt) {
		self.annotations(&stmt.annotations, Some(stmt.span.start), false);
		self.begin_statement();
		match &stmt.kind {
			StmtKind::Doc(doc) => self.string(doc),
			StmtKind::Let { pattern, value } => {
				self.keyword("let");
				self.pattern(pattern);
				self.spaced("=");
				self.value(value);
			}
			StmtKind::Param { kind, name, shape } => {
				self.keyword(kind.as_str());
				self.ident(name);
				if let Some(shape) = shape {
					self.type_colon();
					self.shape(shape);
				}
			}
			StmtKind::Assign { targets, shape, value } => {
				if targets.parenthesized {
					self.open("(");
				}
				for (index, name) in targets.names.iter().enumerate() {
					if index > 0 {
						self.comma();
					}
					self.ident(name);
				}
				if targets.parenthesized {
					self.close(")");
				}
				if let Some(shape) = shape {
					self.type_colon();
					self.shape(shape);
				}
				self.spaced("=");
				self.value(value);
			}
			StmtKind::ShapeDecl { name, shape } => {
				self.ident(name);
				self.type_colon();
				self.shape(shape);
			}
			StmtKind::OutputShapes { name, shapes } => {
				self.ident(name);
				self.type_colon();
				self.expr(shapes);
			}
			StmtKind::If(conditional) => self.conditional("if", conditional),
			StmtKind::Cond(conditional) => self.conditional("cond", conditional),
			StmtKind::Loop(looping) => self.looping(looping),
			StmtKind::Yield(expr) => {
				self.keyword("yield");
				self.expr(expr);
			}
			StmtKind::Group { title, body } => {
				self.keyword("group");
				self.string(title);
				self.space();
				self.block(body);
			}
			StmtKind::Assert { condition, message } => {
				self.keyword("assert");
				self.expr(condition);
				if let Some(message) = message {
					self.comma();
					self.string(message);
				}
			}
		}
	}

	fn value(&mut self, value: &Value) {
		match value {
			Value::Expr(expr) => self.expr(expr),
			Value::Loop(looping) => self.looping(looping),
		}
	}

	fn pattern(&mut self, pattern: &Pattern) {
		match pattern {
			Pattern::Name(name) => self.ident(name),
			Pattern::Tuple(items, _) => {
				self.open("(");
				for (index, item) in items.iter().enumerate() {
					if index > 0 {
						self.comma();
					}
					self.pattern(item);
				}
				self.close(")");
			}
		}
	}

	fn conditional(&mut self, keyword: &str, conditional: &Conditional) {
		self.keyword(keyword);
		self.expr(&conditional.condition);
		self.space();
		self.block(&conditional.then_body);
		match &conditional.else_branch {
			None => {}
			Some(Else::Block(block)) => {
				self.spaced("else");
				self.block(block);
			}
			Some(Else::Chain(chained)) => {
				self.spaced("else");
				self.conditional(keyword, chained);
			}
		}
	}

	fn looping(&mut self, looping: &Loop) {
		match &looping.kind {
			LoopKind::For { pattern, iterable } => {
				self.keyword("for");
				self.pattern(pattern);
				self.spaced("in");
				self.expr(iterable);
			}
			LoopKind::Scan { pattern, sequence, options } => {
				self.keyword("scan");
				self.pattern(pattern);
				self.spaced("in");
				self.expr(sequence);
				self.loop_options(options);
			}
			LoopKind::While { condition, options } => {
				self.keyword("while");
				self.expr(condition);
				self.loop_options(options);
			}
		}
		self.space();
		self.block(&looping.body);
	}

	fn loop_options(&mut self, options: &[LoopOption]) {
		for option in options {
			self.comma();
			self.ident(&option.name);
			self.punct("=");
			self.expr(&option.value);
		}
	}

	// --- expressions ---

	fn args(&mut self, args: &Args) {
		self.open("(");
		for (index, arg) in args.items.iter().enumerate() {
			if args.semicolon == Some(index) {
				self.punct(";");
				self.space();
			} else if index > 0 {
				self.comma();
			}
			match arg {
				Arg::Positional(expr) => self.expr(expr),
				Arg::Named { name, punned: true, .. } => self.ident(name),
				Arg::Named { name, value, .. } => {
					self.ident(name);
					self.punct("=");
					self.expr(value);
				}
			}
		}
		if args.semicolon == Some(args.items.len()) {
			self.punct(";");
		}
		self.close(")");
	}

	/// Prints `expr`, in parentheses if it binds weaker than `min`.
	fn operand(&mut self, expr: &Expr, min: Precedence) {
		if precedence_of(expr) < min {
			self.open("(");
			self.expr(expr);
			self.close(")");
		} else {
			self.expr(expr);
		}
	}

	fn expr(&mut self, expr: &Expr) {
		match &expr.kind {
			ExprKind::Int(value) => {
				let text = self.number_text(expr.span).unwrap_or_else(|| value.to_string());
				self.word(&text, expr.span);
			}
			ExprKind::Float(value) => {
				let text = self.number_text(expr.span).unwrap_or_else(|| format_float(*value));
				self.word(&text, expr.span);
			}
			ExprKind::Str(literal) => self.string(literal),
			ExprKind::Symbol(name) => self.word(&format!(":{name}"), expr.span),
			ExprKind::Bool(value) => self.word(if *value { "true" } else { "false" }, expr.span),
			ExprKind::Nothing => self.word("nothing", expr.span),
			ExprKind::End => self.word("end", expr.span),
			ExprKind::Name(name) => self.word(name, expr.span),
			ExprKind::Paren(inner) => {
				self.open("(");
				self.expr(inner);
				self.close(")");
			}
			ExprKind::Tuple(items) => {
				self.open("(");
				for (index, item) in items.iter().enumerate() {
					if index > 0 {
						self.comma();
					}
					self.expr(item);
				}
				if items.len() == 1 {
					self.punct(",");
				}
				self.close(")");
			}
			ExprKind::Shape(shape) => self.shape(shape),
			ExprKind::Unary { op, operand } => {
				self.punct(op.as_str());
				self.operand(operand, Precedence::Prefix);
			}
			ExprKind::Binary { op, lhs, rhs } => self.binary(*op, lhs, rhs),
			ExprKind::Juxtapose { coefficient, operand } => {
				let numeric = matches!(coefficient.kind, ExprKind::Int(v) if v >= 0)
					|| matches!(coefficient.kind, ExprKind::Float(v) if v.is_sign_positive());
				if !numeric {
					// not expressible as juxtaposition (only for generated ASTs)
					self.operand(coefficient, Precedence::Multiplicative);
					self.spaced("*");
					self.operand(operand, Precedence::Prefix);
					return;
				}
				self.expr(coefficient);
				if juxtaposable(operand) {
					self.expr(operand);
				} else {
					self.open("(");
					self.expr(operand);
					self.close(")");
				}
			}
			ExprKind::Range { start, step, stop } => {
				self.operand(start, Precedence::Additive);
				if let Some(step) = step {
					self.punct(":");
					self.operand(step, Precedence::Additive);
				}
				self.punct(":");
				self.operand(stop, Precedence::Additive);
			}
			ExprKind::Call { callee, args } => {
				// `2(x)` would be a juxtaposition
				if matches!(callee.kind, ExprKind::Int(_) | ExprKind::Float(_)) {
					self.open("(");
					self.expr(callee);
					self.close(")");
				} else {
					self.operand(callee, Precedence::Postfix);
				}
				self.args(args);
			}
			ExprKind::Index { base, indices } => {
				self.operand(base, Precedence::Postfix);
				self.open("[");
				for (index, item) in indices.iter().enumerate() {
					if index > 0 {
						self.comma();
					}
					match item {
						Index::Expr(expr) => self.expr(expr),
						Index::Full(span) => self.word(":", *span),
						Index::Rest(span) => self.word("...", *span),
					}
				}
				self.close("]");
			}
			ExprKind::Member { base, name } => {
				self.operand(base, Precedence::Postfix);
				self.punct(".");
				self.ident(name);
			}
			ExprKind::Transpose(base) => {
				self.operand(base, Precedence::Postfix);
				self.punct("'");
			}
			ExprKind::Splat(inner) => {
				self.expr(inner);
				self.punct("...");
			}
		}
	}

	fn binary(&mut self, op: BinaryOp, lhs: &Expr, rhs: &Expr) {
		let precedence = op.precedence();
		match precedence {
			Precedence::Power => {
				self.operand(lhs, Precedence::Postfix);
				self.punct(op.as_str());
				// spec §8.3: the exponent may start with a prefix operator
				self.operand(rhs, Precedence::Prefix);
			}
			Precedence::Comparison => {
				self.operand(lhs, Precedence::Range);
				self.spaced(op.as_str());
				self.operand(rhs, Precedence::Range);
			}
			_ => {
				self.operand(lhs, precedence);
				self.spaced(op.as_str());
				self.operand(rhs, tighter(precedence));
			}
		}
	}

	/// Returns the source spelling of a numeric literal, if known.
	fn number_text(&self, span: Span) -> Option<String> {
		self.source_text(span)
			.filter(|raw| raw.starts_with(|c: char| c.is_ascii_digit()))
			.map(str::to_owned)
	}
}

/// Returns the start of a statement including its annotations.
fn stmt_start(stmt: &Stmt) -> usize {
	stmt.annotations.first().map_or(stmt.span.start, |a| a.span.start)
}

/// Precedence as an operand; negative literals (only in generated ASTs) print with a `-` and
/// bind like prefix operators.
fn precedence_of(expr: &Expr) -> Precedence {
	match expr.kind {
		ExprKind::Int(value) if value < 0 => Precedence::Prefix,
		ExprKind::Float(value) if value.is_sign_negative() => Precedence::Prefix,
		_ => expr.precedence(),
	}
}

/// Returns the next tighter precedence of a left-associative binary operator level.
fn tighter(level: Precedence) -> Precedence {
	match level {
		Precedence::Or => Precedence::And,
		Precedence::And => Precedence::Comparison,
		Precedence::Comparison => Precedence::Range,
		Precedence::Range => Precedence::Additive,
		Precedence::Additive => Precedence::Multiplicative,
		_ => Precedence::Prefix,
	}
}

/// Returns `true` if `operand` can directly follow a numeric literal as juxtaposition (spec
/// §3.5): it must bind at least like `^` and start with `(` or a letter. A leading `_` would be a
/// digit separator, and `e`/`E` before a digit an exponent.
fn juxtaposable(operand: &Expr) -> bool {
	if precedence_of(operand) < Precedence::Power {
		return false;
	}
	let mut first = operand;
	loop {
		match &first.kind {
			ExprKind::Binary { lhs: base, .. }
			| ExprKind::Call { callee: base, .. }
			| ExprKind::Index { base, .. }
			| ExprKind::Member { base, .. }
			| ExprKind::Transpose(base) => first = base,
			ExprKind::Paren(_) | ExprKind::Tuple(_) => return true,
			ExprKind::Name(name) => {
				let mut chars = name.chars();
				let leading = chars.next();
				let exponent = matches!(leading, Some('e' | 'E'))
					&& chars.next().is_some_and(|c| c.is_ascii_digit());
				return leading.is_some_and(char::is_alphabetic) && !exponent;
			}
			_ => return false,
		}
	}
}

/// Formats a float so that it lexes as a float again: the shortest representation that reads
/// back as the same value, with a `.` or an exponent. Non-finite values cannot be written as
/// literals and print as `nan`/`inf` names.
pub fn format_float(value: f64) -> String {
	if value.is_nan() {
		return "nan".to_owned();
	}
	if value.is_infinite() {
		return if value > 0.0 { "inf".to_owned() } else { "-inf".to_owned() };
	}
	// `{:?}` of `f64` is the shortest round-trip form and always has a `.` or an exponent
	format!("{value:?}")
}

/// Writes a string literal with the escapes of spec §3.5.
pub(crate) fn quote(value: &str, triple: bool) -> String {
	let quotes = if triple { "\"\"\"" } else { "\"" };
	let mut out = String::from(quotes);
	for ch in value.chars() {
		match ch {
			'\\' => out.push_str("\\\\"),
			'"' => out.push_str("\\\""),
			'\n' if triple => out.push('\n'),
			'\n' => out.push_str("\\n"),
			'\r' => out.push_str("\\r"),
			'\t' => out.push_str("\\t"),
			c if c.is_control() => out.push_str(&format!("\\u{{{:x}}}", u32::from(c))),
			c => out.push(c),
		}
	}
	out.push_str(quotes);
	out
}

#[cfg(test)]
mod tests;
