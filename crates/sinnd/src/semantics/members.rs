//! Members of a definition for member paths (spec §9.2): its `param`s and `state`s, and its
//! `let`-bound instances and instance tuples, which a path may pass through. Collected from the
//! body as written, including static `if` branches and groups; names bound inside loops and
//! `cond` branches are local to them and cannot be reached.

use crate::ast::{
	Args, Block, Else, Expr, ExprKind, LoopKind, ParamKind, Pattern, StmtKind, Value,
};
use crate::modules::{DefinitionId, Lookup, Program, QualifiedLookup};
use std::collections::BTreeMap;

/// One member of a definition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Member {
	Param(ParamKind),
	/// A `let`-bound instance; `None` if its definition is not known before elaboration (e.g. a
	/// `layer` hyper-parameter).
	Instance(Option<DefinitionId>),
	/// A `let`-bound `for` that yields layer values (spec §12.5).
	InstanceTuple(Option<DefinitionId>),
}

/// Collects the members of definition `id`.
///
/// @param[in] program - the program
/// @param[in] id - the definition
pub fn members(program: &Program, id: DefinitionId) -> BTreeMap<String, Member> {
	let mut members = BTreeMap::new();
	let Some(definition) = program.definition(id) else { return members };
	let hparams: Vec<&str> =
		definition.signature.hparams.iter().map(|hparam| hparam.name.name.as_str()).collect();
	let collector = Collector { program, id, hparams };
	if let Some(body) = &definition.body {
		collector.block(body, &mut members);
	}
	members
}

struct Collector<'a> {
	program: &'a Program,
	id: DefinitionId,
	hparams: Vec<&'a str>,
}

impl Collector<'_> {
	fn block(&self, block: &Block, members: &mut BTreeMap<String, Member>) {
		for stmt in &block.stmts {
			match &stmt.kind {
				StmtKind::Param { kind, name, .. } => {
					add(members, &name.name, Member::Param(*kind));
				}
				StmtKind::Let { pattern: Pattern::Name(name), value } => {
					let member = match value {
						Value::Expr(expr) => self.instance(expr).map(Member::Instance),
						Value::Loop(lp) => match &lp.kind {
							LoopKind::For { .. } => yielded(&lp.body)
								.and_then(|e| self.instance(e))
								.map(Member::InstanceTuple),
							_ => None,
						},
					};
					if let Some(member) = member {
						add(members, &name.name, member);
					}
				}
				StmtKind::If(conditional) => {
					let mut current = conditional;
					loop {
						self.block(&current.then_body, members);
						match &current.else_branch {
							None => break,
							Some(Else::Block(block)) => {
								self.block(block, members);
								break;
							}
							Some(Else::Chain(next)) => current = next,
						}
					}
				}
				StmtKind::Group { body, .. } => self.block(body, members),
				_ => {}
			}
		}
	}

	/// Returns `Some(definition)` if `expr` makes a layer value: `Name(; ...)`, a bare definition
	/// name, or a `layer` hyper-parameter (`Some(None)`).
	fn instance(&self, expr: &Expr) -> Option<Option<DefinitionId>> {
		match &expr.kind {
			ExprKind::Paren(inner) => self.instance(inner),
			ExprKind::Call { callee, args: Args { semicolon: Some(0), .. } } => {
				Some(self.definition_of(callee))
			}
			ExprKind::Name(name) if self.hparams.contains(&name.as_str()) => Some(None),
			ExprKind::Name(_) | ExprKind::Member { .. } => self.definition_of(expr).map(Some),
			ExprKind::Index { .. } => Some(None),
			_ => None,
		}
	}

	fn definition_of(&self, callee: &Expr) -> Option<DefinitionId> {
		match &callee.kind {
			ExprKind::Name(name) if !self.hparams.contains(&name.as_str()) => {
				match self.program.lookup(self.id.module, name) {
					Lookup::Found(id) => Some(id),
					_ => None,
				}
			}
			ExprKind::Member { base, name } => match &base.kind {
				ExprKind::Name(alias) => {
					match self.program.lookup_qualified(self.id.module, alias, &name.name) {
						QualifiedLookup::Found(id) => Some(id),
						_ => None,
					}
				}
				_ => None,
			},
			_ => None,
		}
	}
}

/// Returns the expression of the top-level `yield` of a loop body.
fn yielded(body: &Block) -> Option<&Expr> {
	body.stmts.iter().find_map(|stmt| match &stmt.kind {
		StmtKind::Yield(expr) => Some(expr),
		StmtKind::Group { body, .. } => yielded(body),
		_ => None,
	})
}

/// Adds a member; a name bound to different members in different branches is not known before
/// elaboration.
fn add(members: &mut BTreeMap<String, Member>, name: &str, member: Member) {
	match members.get(name) {
		None => {
			members.insert(name.to_owned(), member);
		}
		Some(existing) if *existing == member => {}
		Some(Member::Instance(_)) | Some(Member::InstanceTuple(_)) => {
			let unknown = match member {
				Member::InstanceTuple(_) => Member::InstanceTuple(None),
				_ => Member::Instance(None),
			};
			members.insert(name.to_owned(), unknown);
		}
		Some(Member::Param(_)) => {}
	}
}
