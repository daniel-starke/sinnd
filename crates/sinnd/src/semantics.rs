//! Static semantics: resolves the names of every definition of a [`Program`] and checks the rules
//! that need no elaboration (spec §5 to §14): signatures, one namespace per definition with
//! immutable static names and tensor rebinding, strict static typing, operator dispatch by value
//! kind, call binding, layer values, member paths, `op` body restrictions, the scoping of `if`,
//! `cond` and loops, and docstring placement.
//!
//! Everything that depends on concrete hyper-parameter values (static `if` conditions, `for`
//! ranges, shapes, `assert`) is left to elaboration; values not known here are accepted.

pub mod builtins;
mod check;
mod expr;
pub mod members;
pub mod signature;
pub mod types;

use crate::diag::Diagnostics;
use crate::modules::{DefinitionId, Program};
use crate::source::Span;
use check::Checker;
use signature::SignatureInfo;
use std::collections::BTreeMap;

/// Result of the static checks of a program.
#[derive(Debug, Clone, Default)]
pub struct Semantics {
	/// The signature of every definition.
	pub signatures: BTreeMap<DefinitionId, SignatureInfo>,
	/// What the checker learned about every definition.
	pub definitions: BTreeMap<DefinitionId, DefinitionInfo>,
}

/// Facts about one definition.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DefinitionInfo {
	/// Every tensor binding (input, `param`, `state`, `=` target, `scan` variable) in source
	/// order, with its id in the definition view (spec §6.2).
	pub bindings: Vec<TensorBinding>,
}

/// One tensor binding.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorBinding {
	/// The bound name.
	pub span: Span,
	/// `x` for the first binding of `x`, then `x#2`, `x#3`, ...
	pub id: String,
}

/// Checks every definition of every module of `program` and reports problems to `diagnostics`.
/// Callers check only programs that loaded without errors: items left out after syntax errors
/// would give follow-up errors.
///
/// @param[in] program - the loaded program
/// @param[in,out] diagnostics - receives errors and warnings
pub fn check_program(program: &Program, diagnostics: &mut Diagnostics) -> Semantics {
	let signatures: BTreeMap<DefinitionId, SignatureInfo> = program
		.definition_ids()
		.filter_map(|id| Some((id, SignatureInfo::new(program.definition(id)?))))
		.collect();
	let mut members = BTreeMap::new();
	let mut definitions = BTreeMap::new();
	for id in program.definition_ids() {
		let Some(definition) = program.definition(id) else { continue };
		let checker = Checker::new(program, &signatures, &mut members, diagnostics, id, definition);
		definitions.insert(id, checker.check());
	}
	Semantics { signatures, definitions }
}

#[cfg(test)]
mod tests;
