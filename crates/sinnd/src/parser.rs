//! Parser: recursive descent over the lexer's tokens into the [`ast`](crate::ast) (spec App. A),
//! with precedence climbing for expressions (spec §8.3). It recovers from syntax errors at the
//! next statement or definition, limits the nesting depth, and does not report follow-up errors of
//! the lexer's errors (spec §3.2 brackets, invalid characters).

use crate::ast::*;
use crate::diag::{Code, Diagnostic, Diagnostics};
use crate::lexer::lex;
use crate::source::{SourceId, Span};
use crate::token::{Keyword, Token, TokenKind};

/// Maximum nesting depth of brackets, blocks and operator chains. Deeper input is reported as
/// [`Code::NestingTooDeep`], which bounds the recursion of the parser and of every later pass
/// over the AST.
pub const MAX_NESTING_DEPTH: usize = 128;

/// Result of parsing one file.
#[derive(Debug, Clone, PartialEq)]
pub struct Parsed {
	/// The file; items with syntax errors are left out.
	pub file: File,
	/// Spans of all `#` comments, for the formatter.
	pub comments: Vec<Span>,
}

/// Lexes and parses `text`, the content of file `source`, and reports problems to `diagnostics`.
/// Never fails: the result holds every item that parsed.
///
/// @param[in] source - id of the file, used for the spans
/// @param[in] text - file content
/// @param[in,out] diagnostics - receives lexical and syntax errors
pub fn parse(source: SourceId, text: &str, diagnostics: &mut Diagnostics) -> Parsed {
	let (mut parser, comments) = Parser::new(source, text, diagnostics);
	let file = parser.file();
	Parsed { file, comments }
}

/// Parses the static expression that starts at byte `start` of `text` and runs to its end, e.g.
/// the value of a `-D name=value` command-line argument (the whole argument is the source, so
/// diagnostics show it). Returns `None` after reporting a syntax error.
///
/// @param[in] source - id of the text, used for the spans
/// @param[in] text - text with the expression
/// @param[in] start - byte offset of the expression in `text`
/// @param[in,out] diagnostics - receives lexical and syntax errors
pub fn parse_expression(
	source: SourceId,
	text: &str,
	start: usize,
	diagnostics: &mut Diagnostics,
) -> Option<Expr> {
	let errors = diagnostics.error_count();
	let (mut parser, _) = Parser::new(source, text, diagnostics);
	while parser.start() < start && !parser.at(&TokenKind::Eof) {
		parser.bump();
	}
	parser.item_start = start;
	let expr = parser.expr().ok()?;
	parser.skip_newlines();
	if !parser.at(&TokenKind::Eof) {
		let _ = parser.expected("the end of the value");
		return None;
	}
	(parser.diagnostics.error_count() == errors).then_some(expr)
}

impl<'a> Parser<'a> {
	fn new(
		source: SourceId,
		text: &str,
		diagnostics: &'a mut Diagnostics,
	) -> (Parser<'a>, Vec<Span>) {
		let lexer_count = diagnostics.items().len();
		let lexed = lex(source, text, diagnostics);
		let lexer_errors =
			diagnostics.items().iter().skip(lexer_count).map(|d| d.span.start).collect();
		let unclosed_bracket =
			diagnostics.items().iter().skip(lexer_count).any(|d| d.code == Code::UnclosedBracket);
		let eof = Token { kind: TokenKind::Eof, span: Span::at(source, text.len()) };
		let parser = Parser {
			source,
			tokens: lexed.tokens,
			eof,
			pos: 0,
			depth: 0,
			nesting_reported: false,
			item_start: 0,
			lexer_errors,
			unclosed_bracket,
			diagnostics,
		};
		(parser, lexed.comments)
	}
}

/// Marks a syntax error that was reported (or suppressed); the caller recovers.
#[derive(Debug)]
struct Failed;

type ParseResult<T> = Result<T, Failed>;

struct Parser<'a> {
	source: SourceId,
	tokens: Vec<Token>,
	/// Returned for positions past the end; the lexer always ends with an `Eof` token anyway.
	eof: Token,
	pos: usize,
	depth: usize,
	nesting_reported: bool,
	/// Start offset of the statement, import or definition being parsed.
	item_start: usize,
	/// Start offsets of the errors reported by the lexer.
	lexer_errors: Vec<usize>,
	unclosed_bracket: bool,
	diagnostics: &'a mut Diagnostics,
}

const STATEMENT_HELP: &str = "an expression is not a statement; bind its result with `=`";

impl Parser<'_> {
	// --- tokens ---

	fn token(&self, ahead: usize) -> &Token {
		self.tokens.get(self.pos.saturating_add(ahead)).unwrap_or(&self.eof)
	}

	fn peek(&self) -> &TokenKind {
		&self.token(0).kind
	}

	fn peek_at(&self, ahead: usize) -> &TokenKind {
		&self.token(ahead).kind
	}

	/// The current token's kind without the strings of names and literals: cheap to copy for a
	/// `match` that looks only at the kind.
	fn peek_shallow(&self) -> TokenKind {
		match self.peek() {
			TokenKind::Ident(_) => TokenKind::Ident(String::new()),
			TokenKind::Symbol(_) => TokenKind::Symbol(String::new()),
			TokenKind::Str { triple, .. } => {
				TokenKind::Str { value: String::new(), triple: *triple }
			}
			other => other.clone(),
		}
	}

	/// Moves the kind with its strings out of the current token, which the caller then consumes:
	/// the parser never goes back to a consumed token. `Eof` stays.
	fn take_kind(&mut self) -> TokenKind {
		match self.tokens.get_mut(self.pos) {
			Some(token) if token.kind != TokenKind::Eof => {
				std::mem::replace(&mut token.kind, TokenKind::Juxtapose)
			}
			_ => TokenKind::Eof,
		}
	}

	fn at(&self, kind: &TokenKind) -> bool {
		self.peek() == kind
	}

	fn at_keyword(&self, keyword: Keyword) -> bool {
		self.at(&TokenKind::Keyword(keyword))
	}

	fn start(&self) -> usize {
		self.token(0).span.start
	}

	/// Consumes the current token and returns its span. `Eof` is never consumed.
	fn bump(&mut self) -> Span {
		let span = self.token(0).span;
		if self.pos + 1 < self.tokens.len() {
			self.pos += 1;
		}
		span
	}

	fn eat(&mut self, kind: &TokenKind) -> Option<Span> {
		if self.at(kind) { Some(self.bump()) } else { None }
	}

	fn previous_end(&self) -> usize {
		self.pos.checked_sub(1).and_then(|i| self.tokens.get(i)).map_or(0, |t| t.span.end)
	}

	fn span_from(&self, start: usize) -> Span {
		Span::new(self.source, start, self.previous_end())
	}

	fn skip_newlines(&mut self) {
		while self.eat(&TokenKind::Newline).is_some() {}
	}

	// --- errors ---

	/// Reports a syntax error unless the lexer already reported an error (e.g. a bracket error or
	/// an invalid character) in the current item, or the error is at the end of a file with an
	/// unclosed bracket: such errors are follow-ups of the lexical error.
	fn report_syntax(&mut self, diagnostic: Diagnostic) -> Failed {
		let at_end = matches!(self.peek(), TokenKind::Eof);
		let follows_lexer_error = self
			.lexer_errors
			.iter()
			.any(|&offset| offset >= self.item_start && offset <= diagnostic.span.end);
		if !(follows_lexer_error || at_end && self.unclosed_bracket) {
			self.diagnostics.push(diagnostic);
		}
		Failed
	}

	fn expected_diagnostic(&self, expected: &str) -> Diagnostic {
		Diagnostic::new(
			Code::UnexpectedToken,
			self.token(0).span,
			format!("expected {expected}, found {}", self.peek()),
		)
	}

	fn expected(&mut self, expected: &str) -> Failed {
		let diagnostic = self.expected_diagnostic(expected);
		self.report_syntax(diagnostic)
	}

	fn expected_with_help(&mut self, expected: &str, help: &str) -> Failed {
		let diagnostic = self.expected_diagnostic(expected).with_help(help);
		self.report_syntax(diagnostic)
	}

	fn expect(&mut self, kind: &TokenKind) -> ParseResult<Span> {
		match self.eat(kind) {
			Some(span) => Ok(span),
			None => Err(self.expected(&kind.to_string())),
		}
	}

	/// Enters one nesting level; every successful `enter` is paired with a `leave`.
	fn enter(&mut self) -> ParseResult<()> {
		if self.depth < MAX_NESTING_DEPTH {
			self.depth += 1;
			return Ok(());
		}
		Err(self.nesting_too_deep())
	}

	fn leave(&mut self, levels: usize) {
		self.depth = self.depth.saturating_sub(levels);
	}

	#[cold]
	#[inline(never)]
	fn nesting_too_deep(&mut self) -> Failed {
		if !self.nesting_reported {
			self.nesting_reported = true;
			let diagnostic = Diagnostic::new(
				Code::NestingTooDeep,
				self.token(0).span,
				format!("nesting is deeper than {MAX_NESTING_DEPTH} levels"),
			)
			.with_help("split the expression or block into several statements or layers");
			self.diagnostics.push(diagnostic);
		}
		Failed
	}

	/// Runs `parse` one nesting level deeper.
	fn nested<T>(&mut self, parse: impl FnOnce(&mut Self) -> ParseResult<T>) -> ParseResult<T> {
		self.enter()?;
		let result = parse(self);
		self.leave(1);
		result
	}

	/// Skips to the end of the current statement: past the next line break or up to the `}` of
	/// the enclosing block, skipping nested blocks.
	fn recover_statement(&mut self) {
		let mut depth = 0usize;
		loop {
			match self.peek() {
				TokenKind::Eof => return,
				TokenKind::RBrace if depth == 0 => return,
				TokenKind::RBrace => depth -= 1,
				TokenKind::LBrace => depth += 1,
				TokenKind::Newline if depth == 0 => {
					self.bump();
					return;
				}
				_ => {}
			}
			self.bump();
		}
	}

	/// Skips to the end of the current top-level item, also over stray `}`.
	fn recover_item(&mut self) {
		let mut depth = 0usize;
		loop {
			match self.peek() {
				TokenKind::Eof => return,
				TokenKind::RBrace => depth = depth.saturating_sub(1),
				TokenKind::LBrace => depth += 1,
				TokenKind::Newline if depth == 0 => {
					self.bump();
					return;
				}
				_ => {}
			}
			self.bump();
		}
	}

	// --- names and literals ---

	fn ident(&mut self, what: &str) -> ParseResult<Ident> {
		if let TokenKind::Ident(_) = self.peek() {
			let TokenKind::Ident(name) = self.take_kind() else { return Err(Failed) };
			let span = self.bump();
			Ok(Ident { name, span })
		} else {
			Err(self.expected(what))
		}
	}

	fn string_literal(&mut self, what: &str) -> ParseResult<StrLit> {
		if let TokenKind::Str { .. } = self.peek() {
			let TokenKind::Str { value, triple } = self.take_kind() else { return Err(Failed) };
			let span = self.bump();
			Ok(StrLit { value, triple, span })
		} else {
			Err(self.expected(what))
		}
	}

	// --- file level ---

	fn file(&mut self) -> File {
		let mut file = File { imports: Vec::new(), definitions: Vec::new() };
		loop {
			self.skip_newlines();
			self.item_start = self.start();
			match self.peek() {
				TokenKind::Eof => break,
				TokenKind::Keyword(Keyword::Import) => match self.import() {
					Ok(import) => {
						if let Some(first) = file.definitions.first() {
							self.diagnostics.push(
								Diagnostic::new(
									Code::ImportAfterDefinition,
									import.span,
									"`import` must come before all definitions",
								)
								.with_label(first.name.span, "first definition"),
							);
						}
						file.imports.push(import);
					}
					Err(Failed) => self.recover_item(),
				},
				_ => match self.definition() {
					Ok(definition) => file.definitions.push(definition),
					Err(Failed) => self.recover_item(),
				},
			}
		}
		file
	}

	/// Expects the line break (or end of file) after a top-level item.
	fn end_of_item(&mut self) -> ParseResult<()> {
		match self.peek() {
			TokenKind::Newline => {
				self.bump();
				Ok(())
			}
			TokenKind::Eof => Ok(()),
			_ => Err(self.expected("line break")),
		}
	}

	fn import(&mut self) -> ParseResult<Import> {
		let start = self.start();
		self.bump();
		let module = if let TokenKind::Str { .. } = self.peek() {
			Module::File(self.string_literal("module")?)
		} else {
			let mut parts = vec![self.ident("module name or file name string")?];
			while self.eat(&TokenKind::Dot).is_some() {
				parts.push(self.ident("module name")?);
			}
			Module::Path(parts)
		};
		let items = if self.eat(&TokenKind::Keyword(Keyword::As)).is_some() {
			let alias = self.ident("alias name")?;
			if self.at(&TokenKind::Colon) {
				// spec §4: qualified access and selected names exclude each other
				return Err(self.expected_with_help(
					"line break",
					"an import has either `as <alias>` or `: <names>`; use two imports for both",
				));
			}
			ImportItems::Alias(alias)
		} else if self.eat(&TokenKind::Colon).is_some() {
			let mut names = vec![self.ident("imported name")?];
			while self.eat(&TokenKind::Comma).is_some() {
				names.push(self.ident("imported name")?);
			}
			ImportItems::Names(names)
		} else {
			ImportItems::All
		};
		let span = self.span_from(start);
		self.end_of_item()?;
		Ok(Import { module, items, span })
	}

	fn annotation(&mut self) -> ParseResult<Annotation> {
		let start = self.start();
		self.bump();
		let name = self.ident("annotation name")?;
		// spec §13: arguments only with `(` directly after the name, so `@hidden (a, b) = f(x)`
		// annotates a destructuring
		let args = if self.at(&TokenKind::LParen) && self.start() == name.span.end {
			Some(self.call_args()?)
		} else {
			None
		};
		Ok(Annotation { name, args, span: self.span_from(start) })
	}

	/// Parses annotations before an item; each may be followed by a line break (spec §13).
	fn annotations(&mut self) -> ParseResult<Vec<Annotation>> {
		let mut annotations = Vec::new();
		while self.at(&TokenKind::At) {
			annotations.push(self.annotation()?);
			self.eat(&TokenKind::Newline);
		}
		Ok(annotations)
	}

	fn dangling_annotation(&mut self, annotations: &[Annotation], message: &str) -> Failed {
		let span = match (annotations.first(), annotations.last()) {
			(Some(first), Some(last)) => first.span.to(last.span),
			_ => self.token(0).span,
		};
		self.diagnostics.push(Diagnostic::new(Code::DanglingAnnotation, span, message));
		Failed
	}

	fn definition(&mut self) -> ParseResult<Definition> {
		let start = self.start();
		let annotations = self.annotations()?;
		let kind = match self.peek() {
			TokenKind::Keyword(Keyword::Model) => DefinitionKind::Model,
			TokenKind::Keyword(Keyword::Layer) => DefinitionKind::Layer,
			TokenKind::Keyword(Keyword::Op) => DefinitionKind::Op,
			TokenKind::Keyword(Keyword::Import) if !annotations.is_empty() => {
				return Err(self.dangling_annotation(
					&annotations,
					"an annotation cannot be attached to an `import`",
				));
			}
			TokenKind::Eof if !annotations.is_empty() => {
				return Err(self.dangling_annotation(&annotations, "annotation without an item"));
			}
			_ => return Err(self.expected("definition (`op`, `layer` or `model`)")),
		};
		self.bump();
		let name = self.ident("definition name")?;
		let signature = self.signature()?;
		let body = match self.peek() {
			TokenKind::LBrace => Some(self.block()?),
			TokenKind::Newline if self.peek_at(1) == &TokenKind::LBrace => Some(self.block()?),
			TokenKind::Newline | TokenKind::Eof => {
				if kind != DefinitionKind::Op {
					self.diagnostics.push(
						Diagnostic::new(
							Code::MissingBody,
							self.token(0).span,
							format!("`{}` `{}` needs a body", kind.as_str(), name.name),
						)
						.with_label(name.span, "defined here")
						.with_help("only an `op` may omit `{ ... }`"),
					);
				}
				None
			}
			_ if kind == DefinitionKind::Op => return Err(self.expected("`{` or line break")),
			_ => return Err(self.expected("`{`")),
		};
		let span = self.span_from(start);
		self.end_of_item()?;
		Ok(Definition { annotations, kind, name, signature, body, span })
	}

	fn signature(&mut self) -> ParseResult<Signature> {
		self.expect(&TokenKind::LParen)?;
		let mut inputs = Vec::new();
		if !self.at(&TokenKind::Semicolon) && !self.at(&TokenKind::RParen) {
			loop {
				inputs.push(self.input()?);
				if self.eat(&TokenKind::Comma).is_none() {
					break;
				}
			}
		}
		let semicolon = self.eat(&TokenKind::Semicolon).is_some();
		let mut hparams = Vec::new();
		if semicolon && !self.at(&TokenKind::RParen) {
			loop {
				hparams.push(self.hparam()?);
				if self.eat(&TokenKind::Comma).is_none() {
					break;
				}
			}
		}
		if !self.at(&TokenKind::RParen) {
			let expected = if semicolon { "`,` or `)`" } else { "`,`, `;` or `)`" };
			return Err(self.expected(expected));
		}
		self.bump();
		if !self.at(&TokenKind::Arrow) {
			return Err(self.expected_with_help(
				"`->`",
				"a signature lists its outputs after `->`, e.g. `-> (y: [N, D])`",
			));
		}
		self.bump();
		let mut outputs = Vec::new();
		let outputs_parenthesized = self.eat(&TokenKind::LParen).is_some();
		if outputs_parenthesized {
			loop {
				outputs.push(self.output()?);
				if self.eat(&TokenKind::Comma).is_none() {
					break;
				}
			}
			self.expect(&TokenKind::RParen)?;
		} else {
			outputs.push(self.output()?);
		}
		Ok(Signature { inputs, semicolon, hparams, outputs, outputs_parenthesized })
	}

	fn input(&mut self) -> ParseResult<Input> {
		let start = self.start();
		let mut annotations = Vec::new();
		while self.at(&TokenKind::At) {
			annotations.push(self.annotation()?);
		}
		let name = self.ident("input name")?;
		let variadic = self.eat(&TokenKind::Ellipsis).is_some();
		let shape = match self.eat(&TokenKind::Colon) {
			Some(_) => Some(self.input_shape()?),
			None => None,
		};
		let optional = self.eat(&TokenKind::Assign).is_some();
		if optional && self.eat(&TokenKind::Keyword(Keyword::Nothing)).is_none() {
			return Err(self.expected_with_help(
				"`nothing`",
				"a tensor input can only default to `nothing`; hyper-parameters follow the `;`",
			));
		}
		Ok(Input { annotations, name, variadic, shape, optional, span: self.span_from(start) })
	}

	fn hparam(&mut self) -> ParseResult<HyperParam> {
		let start = self.start();
		let name = self.ident("hyper-parameter name")?;
		let ty = match self.eat(&TokenKind::Colon) {
			Some(_) => Some(self.ty()?),
			None => None,
		};
		let default = match self.eat(&TokenKind::Assign) {
			Some(_) => Some(self.expr()?),
			None if ty.is_none() => return Err(self.expected("`:` or `=`")),
			None => None,
		};
		Ok(HyperParam { name, ty, default, span: self.span_from(start) })
	}

	fn output(&mut self) -> ParseResult<Output> {
		let start = self.start();
		let name = self.ident("output name")?;
		let variadic = self.eat(&TokenKind::Ellipsis).is_some();
		let shape = match self.eat(&TokenKind::Colon) {
			Some(_) if variadic => {
				return Err(self.expected_with_help(
					"`,` or `)`",
					"the op body declares the element shapes of a variadic output, e.g. `ys: shapes`",
				));
			}
			Some(_) => Some(self.shape()?),
			None => None,
		};
		Ok(Output { name, variadic, shape, span: self.span_from(start) })
	}

	// --- types ---

	/// `type = basetype { "|" basetype }` (spec §5.2).
	fn ty(&mut self) -> ParseResult<Type> {
		let start = self.start();
		let first = self.base_type()?;
		if !self.at(&TokenKind::Pipe) {
			return Ok(first);
		}
		let mut members = vec![first];
		while self.eat(&TokenKind::Pipe).is_some() {
			members.push(self.base_type()?);
		}
		Ok(Type { kind: TypeKind::Union(members), span: self.span_from(start) })
	}

	fn base_type(&mut self) -> ParseResult<Type> {
		let start = self.start();
		let kind = match self.peek().clone() {
			TokenKind::Keyword(Keyword::Layer) => {
				self.bump();
				TypeKind::Layer
			}
			TokenKind::Ident(name) => {
				let kind = match name.as_str() {
					"int" => TypeKind::Int,
					"float" => TypeKind::Float,
					"bool" => TypeKind::Bool,
					"string" => TypeKind::String,
					"shape" => TypeKind::Shape,
					"array" => TypeKind::Array,
					"enum" => {
						self.bump();
						return self.enum_type(start);
					}
					_ => {
						let diagnostic = Diagnostic::new(
							Code::UnknownType,
							self.token(0).span,
							format!("unknown hyper-parameter type `{name}`"),
						)
						.with_help(
							"types are `int`, `float`, `bool`, `string`, `shape`, `array`, `layer`, \
							 `enum(:a, ...)`, tuples `(T1, T2)`, `(T...)` and unions `T1 | T2`",
						);
						return Err(self.report_syntax(diagnostic));
					}
				};
				self.bump();
				kind
			}
			TokenKind::LParen => {
				self.bump();
				return self.nested(|p| p.paren_type(start));
			}
			_ => return Err(self.expected("type")),
		};
		Ok(Type { kind, span: self.span_from(start) })
	}

	fn enum_type(&mut self, start: usize) -> ParseResult<Type> {
		self.expect(&TokenKind::LParen)?;
		let mut symbols = Vec::new();
		loop {
			if let TokenKind::Symbol(name) = self.peek() {
				let name = name.clone();
				let span = self.bump();
				// the symbol name without its `:`
				symbols
					.push(Ident { name, span: Span::new(span.source, span.start + 1, span.end) });
			} else {
				return Err(self.expected("symbol such as `:same`"));
			}
			if self.eat(&TokenKind::Comma).is_none() {
				break;
			}
		}
		self.expect(&TokenKind::RParen)?;
		Ok(Type { kind: TypeKind::Enum(symbols), span: self.span_from(start) })
	}

	/// After `(`: `(T)` groups, `(T,)` and `(T1, T2, ...)` are tuples, `(T...)` is variadic.
	fn paren_type(&mut self, start: usize) -> ParseResult<Type> {
		let first = self.ty()?;
		let kind = if self.eat(&TokenKind::Ellipsis).is_some() {
			self.expect(&TokenKind::RParen)?;
			TypeKind::Variadic(Box::new(first))
		} else if self.eat(&TokenKind::Comma).is_some() {
			let mut items = vec![first];
			if !self.at(&TokenKind::RParen) {
				loop {
					items.push(self.ty()?);
					if self.eat(&TokenKind::Comma).is_none() {
						break;
					}
				}
			}
			self.expect(&TokenKind::RParen)?;
			TypeKind::Tuple(items)
		} else if self.eat(&TokenKind::RParen).is_some() {
			TypeKind::Paren(Box::new(first))
		} else {
			return Err(self.expected("`,`, `...` or `)`"));
		};
		Ok(Type { kind, span: self.span_from(start) })
	}

	// --- shapes ---

	/// `[dim, ...]` (spec §7.1) outside signature inputs: it may splat several bound shapes.
	fn shape(&mut self) -> ParseResult<Shape> {
		self.shape_with(false)
	}

	/// `[dim, ...]` of a signature input: it binds symbols, so it has at most one `...` or `X...`
	/// (spec §7.1).
	fn input_shape(&mut self) -> ParseResult<Shape> {
		self.shape_with(true)
	}

	fn shape_with(&mut self, binding: bool) -> ParseResult<Shape> {
		if !self.at(&TokenKind::LBracket) {
			return Err(self.expected("shape `[...]`"));
		}
		self.enter()?;
		let result = self.shape_inner(binding);
		self.leave(1);
		result
	}

	fn shape_inner(&mut self, binding: bool) -> ParseResult<Shape> {
		let start = self.start();
		self.bump();
		let mut dims = Vec::new();
		let mut variadic_reported = false;
		if self.eat(&TokenKind::RBracket).is_none() {
			loop {
				let dim = self.dim()?;
				let limited = |dim: &Dim| match dim {
					Dim::Any(_) => true,
					Dim::Variadic(_) => binding,
					_ => false,
				};
				if limited(&dim) && dims.iter().any(limited) && !variadic_reported {
					variadic_reported = true;
					let message = if binding {
						"an input shape has at most one `...` or `X...` dimension"
					} else {
						"a shape has at most one `...` dimension"
					};
					self.diagnostics.push(Diagnostic::new(
						Code::MultipleVariadicDims,
						dim.span(),
						message,
					));
				}
				dims.push(dim);
				if self.eat(&TokenKind::Comma).is_none() {
					self.expect(&TokenKind::RBracket)?;
					break;
				}
			}
		}
		Ok(Shape { dims, span: self.span_from(start) })
	}

	fn dim(&mut self) -> ParseResult<Dim> {
		if let Some(span) = self.eat(&TokenKind::Ellipsis) {
			return Ok(Dim::Any(span));
		}
		if matches!(self.peek(), TokenKind::Ident(name) if name == "_")
			&& matches!(self.peek_at(1), TokenKind::Comma | TokenKind::RBracket)
		{
			return Ok(Dim::Unknown(self.bump()));
		}
		let expr = self.binary(Precedence::Or)?;
		if !self.at(&TokenKind::Ellipsis) {
			return Ok(Dim::Expr(expr));
		}
		match expr.kind {
			ExprKind::Name(name) => {
				self.bump();
				Ok(Dim::Variadic(Ident { name, span: expr.span }))
			}
			_ => {
				let diagnostic = Diagnostic::new(
					Code::MisplacedSplat,
					self.token(0).span,
					"only a name can be splatted into a shape",
				)
				.with_help("bind the shape with `let` first, e.g. `let S = ...` and `[S..., D]`");
				Err(self.report_syntax(diagnostic))
			}
		}
	}

	// --- expressions ---

	/// Parses an expression; a splat `...` after it is an error.
	fn expr(&mut self) -> ParseResult<Expr> {
		let expr = self.binary(Precedence::Or)?;
		if self.at(&TokenKind::Ellipsis) {
			return Err(self.misplaced_splat());
		}
		Ok(expr)
	}

	fn misplaced_splat(&mut self) -> Failed {
		let diagnostic = Diagnostic::new(
			Code::MisplacedSplat,
			self.token(0).span,
			"`...` (splat) is only allowed in call arguments and shape literals",
		);
		self.report_syntax(diagnostic)
	}

	/// Parses a positional argument, which may be a splat `xs...`.
	fn arg_expr(&mut self) -> ParseResult<Expr> {
		let expr = self.binary(Precedence::Or)?;
		match self.eat(&TokenKind::Ellipsis) {
			Some(span) => {
				let span = expr.span.to(span);
				Ok(Expr { kind: ExprKind::Splat(Box::new(expr)), span })
			}
			None => Ok(expr),
		}
	}

	/// Returns the binary operator at the current token, `None` for `:` and non-operators.
	fn binary_op(&self) -> Option<BinaryOp> {
		use crate::ast::BinaryOp as B;
		Some(match self.peek() {
			TokenKind::Plus => B::Add,
			TokenKind::Minus => B::Sub,
			TokenKind::Star => B::Mul,
			TokenKind::Slash => B::Div,
			TokenKind::FloorDiv => B::FloorDiv,
			TokenKind::Percent => B::Rem,
			TokenKind::DotPlus => B::DotAdd,
			TokenKind::DotMinus => B::DotSub,
			TokenKind::DotStar(spelling) => B::DotMul(*spelling),
			TokenKind::DotSlash => B::DotDiv,
			TokenKind::EqEq => B::Eq,
			TokenKind::NotEq(spelling) => B::NotEq(*spelling),
			TokenKind::Less => B::Less,
			TokenKind::LessEq(spelling) => B::LessEq(*spelling),
			TokenKind::Greater => B::Greater,
			TokenKind::GreaterEq(spelling) => B::GreaterEq(*spelling),
			TokenKind::DotEqEq => B::DotEq,
			TokenKind::DotNotEq(spelling) => B::DotNotEq(*spelling),
			TokenKind::DotLess => B::DotLess,
			TokenKind::DotLessEq(spelling) => B::DotLessEq(*spelling),
			TokenKind::DotGreater => B::DotGreater,
			TokenKind::DotGreaterEq(spelling) => B::DotGreaterEq(*spelling),
			TokenKind::AndAnd => B::And,
			TokenKind::OrOr => B::Or,
			TokenKind::DotAnd => B::DotAnd,
			TokenKind::DotOr => B::DotOr,
			_ => return None,
		})
	}

	/// Parses operators of precedence `min` and above (spec §8.3 levels 5 to 10) by precedence
	/// climbing. Every operator of a chain is one nesting level, as it nests the tree one deeper.
	/// The expression parser keeps few and small frames per level, since nesting recurses.
	fn binary(&mut self, min: Precedence) -> ParseResult<Expr> {
		let mut lhs = self.unary()?;
		let mut levels = 0;
		let result = loop {
			let (op, precedence) = match self.binary_op() {
				Some(op) => (Some(op), op.precedence()),
				None if self.at(&TokenKind::Colon) => (None, Precedence::Range),
				None => break Ok(lhs),
			};
			if precedence < min {
				break Ok(lhs);
			}
			if let Err(failed) = self.enter() {
				break Err(failed);
			}
			levels += 1;
			let combined = match op {
				Some(op) => self.binary_rhs(op, lhs),
				None => self.range(lhs),
			};
			match combined {
				Ok(expr) => lhs = expr,
				Err(failed) => break Err(failed),
			}
		};
		self.leave(levels);
		result
	}

	/// At the operator after `lhs`: parses the right operand of a left-associative or (for
	/// comparisons, spec §8.2) non-associative operator.
	fn binary_rhs(&mut self, op: BinaryOp, lhs: Expr) -> ParseResult<Expr> {
		let precedence = op.precedence();
		let lhs_is_comparison = matches!(
			&lhs.kind,
			ExprKind::Binary { op, .. } if op.precedence() == Precedence::Comparison
		);
		if precedence == Precedence::Comparison && lhs_is_comparison {
			return Err(self.chained_comparison());
		}
		self.bump();
		let rhs = self.binary(next_precedence(precedence))?;
		let span = lhs.span.to(rhs.span);
		Ok(Expr { kind: ExprKind::Binary { op, lhs: Box::new(lhs), rhs: Box::new(rhs) }, span })
	}

	#[cold]
	#[inline(never)]
	fn chained_comparison(&mut self) -> Failed {
		let diagnostic = Diagnostic::new(
			Code::ChainedComparison,
			self.token(0).span,
			"comparisons do not chain",
		)
		.with_help("combine two comparisons with `&&`, e.g. `a < b && b < c`");
		self.report_syntax(diagnostic)
	}

	/// At the `:` after `start`: `start:stop` or `start:step:stop` (spec §11).
	fn range(&mut self, start: Expr) -> ParseResult<Expr> {
		if matches!(start.kind, ExprKind::Range { .. }) {
			return Err(self.expected_with_help(
				"end of the range",
				"a range is `start:stop` or `start:step:stop`",
			));
		}
		self.bump();
		let second = self.binary(Precedence::Additive)?;
		let (step, stop) = if self.eat(&TokenKind::Colon).is_some() {
			(Some(Box::new(second)), self.binary(Precedence::Additive)?)
		} else {
			(None, second)
		};
		let span = start.span.to(stop.span);
		Ok(Expr {
			kind: ExprKind::Range { start: Box::new(start), step, stop: Box::new(stop) },
			span,
		})
	}

	/// Prefix operators `-`, `+`, `!`, `√` (spec §8.3 level 4), then numeric juxtaposition or
	/// `^`.
	fn unary(&mut self) -> ParseResult<Expr> {
		let op = match self.peek() {
			TokenKind::Minus => UnaryOp::Neg,
			TokenKind::Plus => UnaryOp::Plus,
			TokenKind::Bang => UnaryOp::Not,
			TokenKind::Sqrt => UnaryOp::Sqrt,
			TokenKind::Int(_) | TokenKind::Float(_) if self.peek_at(1) == &TokenKind::Juxtapose => {
				self.enter()?;
				let result = self.juxtaposition();
				self.leave(1);
				return result;
			}
			_ => return self.power(),
		};
		self.enter()?;
		let start = self.bump();
		let result = self.unary().map(|operand| {
			let span = start.to(operand.span);
			Expr { kind: ExprKind::Unary { op, operand: Box::new(operand) }, span }
		});
		self.leave(1);
		result
	}

	/// Numeric juxtaposition `2C` (spec §3.5, §8.3 level 3): a numeric literal times a power
	/// expression.
	fn juxtaposition(&mut self) -> ParseResult<Expr> {
		let coefficient = self.primary()?;
		self.bump();
		let operand = self.power()?;
		let span = coefficient.span.to(operand.span);
		let kind =
			ExprKind::Juxtapose { coefficient: Box::new(coefficient), operand: Box::new(operand) };
		Ok(Expr { kind, span })
	}

	/// `^` and `.^`, right associative (spec §8.3 level 2). The exponent may start with a prefix
	/// operator (`2^-i`), and a juxtaposition in it binds to the exponent (`2^3C` is `2^(3C)`).
	fn power(&mut self) -> ParseResult<Expr> {
		let base = self.postfix()?;
		let op = match self.peek() {
			TokenKind::Caret => BinaryOp::Pow,
			TokenKind::DotCaret => BinaryOp::DotPow,
			_ => return Ok(base),
		};
		self.enter()?;
		self.bump();
		let result = self.unary().map(|exponent| {
			let span = base.span.to(exponent.span);
			Expr {
				kind: ExprKind::Binary { op, lhs: Box::new(base), rhs: Box::new(exponent) },
				span,
			}
		});
		self.leave(1);
		result
	}

	/// Calls, indexing, member access and transpose (spec §8.3 level 1).
	fn postfix(&mut self) -> ParseResult<Expr> {
		let mut expr = self.primary()?;
		let mut levels = 0;
		let result = loop {
			let is_postfix = matches!(
				self.peek(),
				TokenKind::LParen | TokenKind::LBracket | TokenKind::Dot | TokenKind::Transpose
			);
			if !is_postfix {
				break Ok(expr);
			}
			if let Err(failed) = self.enter() {
				break Err(failed);
			}
			levels += 1;
			match self.postfix_operator(expr) {
				Ok(next) => expr = next,
				Err(failed) => break Err(failed),
			}
		};
		self.leave(levels);
		result
	}

	fn postfix_operator(&mut self, base: Expr) -> ParseResult<Expr> {
		let start = base.span.start;
		let kind = match self.peek() {
			TokenKind::LParen => {
				let args = self.call_args()?;
				ExprKind::Call { callee: Box::new(base), args }
			}
			TokenKind::LBracket => {
				let indices = self.indices()?;
				ExprKind::Index { base: Box::new(base), indices }
			}
			TokenKind::Dot => {
				self.bump();
				let name = self.ident("member name")?;
				ExprKind::Member { base: Box::new(base), name }
			}
			_ => {
				self.bump();
				ExprKind::Transpose(Box::new(base))
			}
		};
		Ok(Expr { kind, span: self.span_from(start) })
	}

	fn primary(&mut self) -> ParseResult<Expr> {
		let start = self.start();
		let current = match self.peek() {
			TokenKind::Str { .. } | TokenKind::Symbol(_) | TokenKind::Ident(_) => self.take_kind(),
			other => other.clone(),
		};
		let kind = match current {
			TokenKind::Int(value) => ExprKind::Int(value),
			TokenKind::Float(value) => ExprKind::Float(value),
			TokenKind::Str { value, triple } => {
				let span = self.bump();
				return Ok(Expr { kind: ExprKind::Str(StrLit { value, triple, span }), span });
			}
			TokenKind::Symbol(name) => ExprKind::Symbol(name),
			TokenKind::Keyword(Keyword::True) => ExprKind::Bool(true),
			TokenKind::Keyword(Keyword::False) => ExprKind::Bool(false),
			TokenKind::Keyword(Keyword::Nothing) => ExprKind::Nothing,
			TokenKind::Keyword(Keyword::End) => ExprKind::End,
			TokenKind::Ident(name) => ExprKind::Name(name),
			TokenKind::LParen => {
				self.enter()?;
				let result = self.paren_or_tuple();
				self.leave(1);
				return result;
			}
			TokenKind::LBracket => {
				let shape = self.shape()?;
				let span = shape.span;
				return Ok(Expr { kind: ExprKind::Shape(shape), span });
			}
			TokenKind::Colon => {
				return Err(self.expected_with_help(
					"expression",
					"a range needs a start, e.g. `0:n`; only `:` alone selects a whole axis",
				));
			}
			_ => return Err(self.expected("expression")),
		};
		self.bump();
		Ok(Expr { kind, span: self.span_from(start) })
	}

	/// After `(`: `()`, `(e)`, `(e,)` or `(a, b, ...)`.
	fn paren_or_tuple(&mut self) -> ParseResult<Expr> {
		let start = self.start();
		self.bump();
		if self.eat(&TokenKind::RParen).is_some() {
			return Ok(Expr { kind: ExprKind::Tuple(Vec::new()), span: self.span_from(start) });
		}
		let first = self.expr()?;
		if self.eat(&TokenKind::RParen).is_some() {
			return Ok(Expr {
				kind: ExprKind::Paren(Box::new(first)),
				span: self.span_from(start),
			});
		}
		if self.eat(&TokenKind::Comma).is_none() {
			return Err(self.expected("`,` or `)`"));
		}
		let mut items = vec![first];
		if self.eat(&TokenKind::RParen).is_none() {
			loop {
				items.push(self.expr()?);
				if self.eat(&TokenKind::Comma).is_none() {
					self.expect(&TokenKind::RParen)?;
					break;
				}
			}
		}
		Ok(Expr { kind: ExprKind::Tuple(items), span: self.span_from(start) })
	}

	/// `(args)` of a call or annotation (spec §9.1): positional and named arguments, then
	/// optionally `;` and named arguments only.
	fn call_args(&mut self) -> ParseResult<Args> {
		let start = self.start();
		self.bump();
		let mut items = Vec::new();
		let mut semicolon = None;
		if self.eat(&TokenKind::Semicolon).is_some() {
			semicolon = Some(0);
		}
		if !self.at(&TokenKind::RParen) {
			loop {
				// spec §9.1: a keyword directly before `=` names an argument too (`group=groups`)
				let name = match self.peek() {
					TokenKind::Ident(name) => Some(name.clone()),
					TokenKind::Keyword(keyword) => Some(keyword.as_str().to_owned()),
					_ => None,
				};
				let name = name.filter(|_| self.peek_at(1) == &TokenKind::Assign);
				if let Some(name) = name {
					let name = Ident { name, span: self.bump() };
					self.bump();
					let value = self.expr()?;
					items.push(Arg::Named { name, value, punned: false });
				} else if semicolon.is_some() {
					// spec §9.1: a bare name after the `;` is short for `name=name`
					let TokenKind::Ident(name) = self.peek().clone() else {
						return Err(self.expected_with_help(
							"named argument `name=value` or `name`",
							"only named arguments may follow the `;`",
						));
					};
					let span = self.bump();
					let name = Ident { name, span };
					let value = Expr { kind: ExprKind::Name(name.name.clone()), span };
					items.push(Arg::Named { name, value, punned: true });
				} else {
					items.push(Arg::Positional(self.arg_expr()?));
				}
				if self.eat(&TokenKind::Comma).is_some() {
					continue;
				}
				if semicolon.is_none() && self.eat(&TokenKind::Semicolon).is_some() {
					semicolon = Some(items.len());
					if self.at(&TokenKind::RParen) {
						break;
					}
					continue;
				}
				break;
			}
		}
		if !self.at(&TokenKind::RParen) {
			return Err(self.expected("`,` or `)`"));
		}
		self.bump();
		Ok(Args { items, semicolon, span: self.span_from(start) })
	}

	/// `[index, ...]` (spec §11).
	fn indices(&mut self) -> ParseResult<Vec<Index>> {
		self.bump();
		let mut indices = Vec::new();
		loop {
			let is_full = self.at(&TokenKind::Colon)
				&& matches!(self.peek_at(1), TokenKind::Comma | TokenKind::RBracket);
			if is_full {
				indices.push(Index::Full(self.bump()));
			} else if let Some(span) = self.eat(&TokenKind::Ellipsis) {
				indices.push(Index::Rest(span));
			} else {
				indices.push(Index::Expr(self.expr()?));
			}
			if self.eat(&TokenKind::Comma).is_none() {
				self.expect(&TokenKind::RBracket)?;
				return Ok(indices);
			}
		}
	}

	// --- statements ---

	/// `{ statements }`
	fn block(&mut self) -> ParseResult<Block> {
		if self.at(&TokenKind::Newline) && self.peek_at(1) == &TokenKind::LBrace {
			// reported once, then parsed as if the `{` were on the line before
			let diagnostic = self
				.expected_diagnostic("`{`")
				.with_help("the `{` of a block must be on the line that opens it");
			self.report_syntax(diagnostic);
			self.bump();
		}
		if !self.at(&TokenKind::LBrace) {
			return Err(self.expected("`{`"));
		}
		let saved_item_start = self.item_start;
		let result = self.nested(Self::block_inner);
		self.item_start = saved_item_start;
		result
	}

	fn block_inner(&mut self) -> ParseResult<Block> {
		let start = self.start();
		self.bump();
		let mut stmts = Vec::new();
		loop {
			self.skip_newlines();
			match self.peek() {
				TokenKind::RBrace => {
					self.bump();
					return Ok(Block { stmts, span: self.span_from(start) });
				}
				TokenKind::Eof => return Err(self.expected("`}`")),
				_ => {
					self.item_start = self.start();
					match self.statement() {
						Ok(stmt) => stmts.push(stmt),
						Err(Failed) => self.recover_statement(),
					}
				}
			}
		}
	}

	/// Expects the end of a statement: a line break, or the `}` of the block (not consumed).
	fn end_of_statement(&mut self) -> ParseResult<()> {
		match self.peek() {
			TokenKind::Newline => {
				self.bump();
				Ok(())
			}
			TokenKind::RBrace | TokenKind::Eof => Ok(()),
			_ => Err(self.expected("line break after the statement")),
		}
	}

	fn statement(&mut self) -> ParseResult<Stmt> {
		let annotations = self.annotations()?;
		if !annotations.is_empty() && matches!(self.peek(), TokenKind::RBrace | TokenKind::Eof) {
			return Err(self.dangling_annotation(&annotations, "annotation without an item"));
		}
		let start = self.start();
		let kind = self.statement_kind()?;
		let span = self.span_from(start);
		self.end_of_statement()?;
		Ok(Stmt { annotations, kind, span })
	}

	fn statement_kind(&mut self) -> ParseResult<StmtKind> {
		match self.peek_shallow() {
			TokenKind::Keyword(Keyword::Let) => {
				self.bump();
				let pattern = self.pattern()?;
				self.expect(&TokenKind::Assign)?;
				let value_start = self.token(0).span;
				let value = self.value()?;
				if let Value::Loop(Loop {
					kind: LoopKind::Scan { .. } | LoopKind::While { .. },
					..
				}) = &value
				{
					self.diagnostics.push(
						Diagnostic::new(
							Code::LetLoop,
							value_start,
							"`let` can only bind a `for` loop",
						)
						.with_note("`scan` and `while` produce tensors at runtime")
						.with_help("bind the result with `=` instead"),
					);
				}
				Ok(StmtKind::Let { pattern, value })
			}
			TokenKind::Keyword(keyword @ (Keyword::Param | Keyword::State)) => {
				self.bump();
				let kind =
					if keyword == Keyword::Param { ParamKind::Param } else { ParamKind::State };
				let name = self.ident("parameter name")?;
				let shape = match self.eat(&TokenKind::Colon) {
					Some(_) => Some(self.shape()?),
					None => None,
				};
				Ok(StmtKind::Param { kind, name, shape })
			}
			TokenKind::Keyword(Keyword::If) => Ok(StmtKind::If(self.conditional(Keyword::If)?)),
			TokenKind::Keyword(Keyword::Cond) => {
				Ok(StmtKind::Cond(self.conditional(Keyword::Cond)?))
			}
			TokenKind::Keyword(Keyword::For | Keyword::Scan | Keyword::While) => {
				Ok(StmtKind::Loop(self.looping()?))
			}
			TokenKind::Keyword(Keyword::Yield) => {
				self.bump();
				Ok(StmtKind::Yield(self.expr()?))
			}
			TokenKind::Keyword(Keyword::Group) => {
				self.bump();
				let title = self.string_literal("group title string")?;
				let body = self.block()?;
				Ok(StmtKind::Group { title, body })
			}
			TokenKind::Keyword(Keyword::Assert) => {
				self.bump();
				let condition = self.expr()?;
				let message = match self.eat(&TokenKind::Comma) {
					Some(_) => Some(self.string_literal("message string")?),
					None => None,
				};
				Ok(StmtKind::Assert { condition, message })
			}
			TokenKind::Keyword(Keyword::Else) => Err(self.expected_with_help(
				"statement",
				"`else` must follow the `}` of the branch on the same line",
			)),
			TokenKind::Str { .. } => Ok(StmtKind::Doc(self.string_literal("docstring")?)),
			TokenKind::Ident(_) => self.name_statement(),
			TokenKind::LParen => {
				let targets = self.tuple_targets()?;
				if self.at(&TokenKind::Colon) {
					let diagnostic = Diagnostic::new(
						Code::ShapeOnDestructuring,
						self.token(0).span,
						"only a single target can have a shape annotation",
					)
					.with_help("declare the shapes on their own lines, e.g. `h: [N, H]`");
					return Err(self.report_syntax(diagnostic));
				}
				self.expect(&TokenKind::Assign)?;
				let value = self.value()?;
				Ok(StmtKind::Assign { targets, shape: None, value })
			}
			_ => Err(self.expected("statement")),
		}
	}

	/// A statement starting with a name: `x = ...`, `x: shape = ...`, `x: shape` or `ys: shapes`.
	fn name_statement(&mut self) -> ParseResult<StmtKind> {
		let follows = self.peek_at(1).clone();
		if !matches!(follows, TokenKind::Assign | TokenKind::Colon) {
			let name = self.ident("name")?;
			let message = format!("expected `=` or `:` after `{}`, found {follows}", name.name);
			let diagnostic = Diagnostic::new(Code::UnexpectedToken, self.token(0).span, message)
				.with_help(STATEMENT_HELP);
			return Err(self.report_syntax(diagnostic));
		}
		let name = self.ident("name")?;
		let shape = match self.eat(&TokenKind::Colon) {
			// spec §5.3: element shapes of a variadic output
			Some(_) if !self.at(&TokenKind::LBracket) => {
				let shapes = self.expr()?;
				return Ok(StmtKind::OutputShapes { name, shapes });
			}
			Some(_) => Some(self.shape()?),
			None => None,
		};
		if self.eat(&TokenKind::Assign).is_none() {
			return match shape {
				Some(shape) => Ok(StmtKind::ShapeDecl { name, shape }),
				None => Err(self.expected("`=`")),
			};
		}
		let value = self.value()?;
		let targets = Targets { names: vec![name], parenthesized: false };
		Ok(StmtKind::Assign { targets, shape, value })
	}

	/// `(a, _, c)`
	fn tuple_targets(&mut self) -> ParseResult<Targets> {
		self.bump();
		let mut names = Vec::new();
		loop {
			names.push(self.ident("target name")?);
			if self.eat(&TokenKind::Comma).is_none() {
				break;
			}
		}
		self.expect(&TokenKind::RParen)?;
		Ok(Targets { names, parenthesized: true })
	}

	/// Right-hand side of `=` or `let`: a loop or an expression.
	fn value(&mut self) -> ParseResult<Value> {
		match self.peek() {
			TokenKind::Keyword(Keyword::For | Keyword::Scan | Keyword::While) => {
				Ok(Value::Loop(self.looping()?))
			}
			_ => Ok(Value::Expr(self.expr()?)),
		}
	}

	fn pattern(&mut self) -> ParseResult<Pattern> {
		if !self.at(&TokenKind::LParen) {
			return Ok(Pattern::Name(self.ident("name or `(`")?));
		}
		self.nested(|p| {
			let start = p.start();
			p.bump();
			let mut items = Vec::new();
			loop {
				items.push(p.pattern()?);
				if p.eat(&TokenKind::Comma).is_none() {
					break;
				}
			}
			p.expect(&TokenKind::RParen)?;
			Ok(Pattern::Tuple(items, p.span_from(start)))
		})
	}

	/// `if`/`cond` with `else` chains of the same keyword (spec §12.2, §12.3).
	fn conditional(&mut self, keyword: Keyword) -> ParseResult<Conditional> {
		self.nested(|p| {
			p.bump();
			let condition = p.expr()?;
			let then_body = p.block()?;
			let else_branch = if p.eat(&TokenKind::Keyword(Keyword::Else)).is_none() {
				None
			} else if p.at_keyword(keyword) {
				Some(Else::Chain(Box::new(p.conditional(keyword)?)))
			} else if p.at(&TokenKind::LBrace) {
				Some(Else::Block(p.block()?))
			} else {
				return Err(p.expected(&format!("`{{` or `{}`", keyword.as_str())));
			};
			Ok(Conditional { condition, then_body, else_branch })
		})
	}

	/// `for`, `scan` or `while` (spec §12.5 to §12.7).
	fn looping(&mut self) -> ParseResult<Loop> {
		let start = self.start();
		let keyword = self.peek_shallow();
		self.bump();
		let kind = match keyword {
			TokenKind::Keyword(Keyword::For) => {
				let pattern = self.pattern()?;
				self.expect(&TokenKind::Keyword(Keyword::In))?;
				LoopKind::For { pattern, iterable: self.expr()? }
			}
			TokenKind::Keyword(Keyword::Scan) => {
				let pattern = self.pattern()?;
				self.expect(&TokenKind::Keyword(Keyword::In))?;
				let sequence = self.expr()?;
				LoopKind::Scan { pattern, sequence, options: self.loop_options()? }
			}
			_ => {
				let condition = self.expr()?;
				LoopKind::While { condition, options: self.loop_options()? }
			}
		};
		let body = self.block()?;
		Ok(Loop { kind, body, span: self.span_from(start) })
	}

	fn loop_options(&mut self) -> ParseResult<Vec<LoopOption>> {
		let mut options = Vec::new();
		while self.eat(&TokenKind::Comma).is_some() {
			let name = self.ident("option name")?;
			self.expect(&TokenKind::Assign)?;
			options.push(LoopOption { name, value: self.expr()? });
		}
		Ok(options)
	}
}

/// Returns the next tighter precedence level of the binary operators.
fn next_precedence(level: Precedence) -> Precedence {
	match level {
		Precedence::Or => Precedence::And,
		Precedence::And => Precedence::Comparison,
		Precedence::Comparison => Precedence::Range,
		Precedence::Range => Precedence::Additive,
		Precedence::Additive => Precedence::Multiplicative,
		_ => Precedence::Prefix,
	}
}

#[cfg(test)]
mod tests;
