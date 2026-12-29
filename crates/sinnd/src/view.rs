//! Definition view (spec §2): one definition as written, with symbolic hyper-parameters and every
//! static branch, resolved but not elaborated. Charts of a single layer draw it from the AST with
//! the facts collected here: the stable id and the shape of every tensor binding (spec §6.2,
//! §7) and the definition that every call and operator applies (spec §8.5, §9).

pub mod dump;

use crate::ast::Definition;
use crate::modules::{DefinitionId, Program};
use crate::semantics::Semantics;
use crate::shapes::walker::Walker;
use crate::shapes::{Context, Store, ViewRecord};
use crate::source::Span;
use crate::statics::{ShapeValue, Value};
use std::collections::BTreeMap;

/// The definition view of one definition.
#[derive(Debug, Clone, PartialEq)]
pub struct DefinitionView<'p> {
	pub id: DefinitionId,
	pub definition: &'p Definition,
	/// Every tensor binding (input, `param`, `state`, `=` target) in source order.
	pub bindings: Vec<ViewBinding>,
	/// The definition of every call and operator, by the span of the expression. Calls of layer
	/// values that are hyper-parameters are not known in the definition view.
	pub callees: BTreeMap<Span, DefinitionId>,
	/// The static names of the callee of every call after its static statements, with symbolic
	/// values: hyper-parameters, shape symbols and `let` values, by the span of the call (for
	/// `@dims`, spec §13).
	pub call_statics: BTreeMap<Span, Vec<(String, Value)>>,
}

/// A tensor binding of a definition view.
#[derive(Debug, Clone, PartialEq)]
pub struct ViewBinding {
	/// The bound name.
	pub span: Span,
	/// `x`, `x#2`, ... (spec §6.2)
	pub id: String,
	/// The shape with symbolic hyper-parameters and shape symbols; `None` if not known, e.g. for
	/// the `scan` variables.
	pub shape: Option<ShapeValue>,
}

impl DefinitionView<'_> {
	/// Returns the binding of the name at `span`.
	pub fn binding(&self, span: Span) -> Option<&ViewBinding> {
		self.bindings.iter().find(|binding| binding.span == span)
	}
}

/// Builds the definition view of definition `id`. Callers use programs that passed the static
/// semantics and the shape checks without errors.
///
/// @param[in] program - the loaded program
/// @param[in] semantics - result of the static semantics
/// @param[in] id - the definition
pub fn definition_view<'p>(
	program: &'p Program,
	semantics: &Semantics,
	id: DefinitionId,
) -> Option<DefinitionView<'p>> {
	let definition = program.definition(id)?;
	let info = semantics.definitions.get(&id)?;
	let context = Context { program, semantics };
	let mut store = Store { view: Some(ViewRecord::default()), ..Store::default() };
	let mut walker = Walker::definition(&context, &mut store, id)?;
	walker.check_definition();
	drop(walker);
	let record = store.view.take().unwrap_or_default();
	let bindings = info
		.bindings
		.iter()
		.map(|binding| ViewBinding {
			span: binding.span,
			id: binding.id.clone(),
			shape: record.shapes.get(&binding.span).cloned(),
		})
		.collect();
	Some(DefinitionView {
		id,
		definition,
		bindings,
		callees: record.callees,
		call_statics: record.statics,
	})
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::diag::{Diagnostics, render_all};
	use crate::modules::{MemoryLoader, load_program};
	use crate::semantics::check_program;
	use crate::source::SourceMap;

	/// The view of definition `name` of `text`: `id: shape` of every binding and the callee names
	/// by source text.
	fn view(text: &str, name: &str) -> (Vec<String>, Vec<String>) {
		let mut map = SourceMap::new();
		let mut diagnostics = Diagnostics::new();
		let program = load_program(
			"t.sinnd",
			text.as_bytes().to_vec(),
			&mut MemoryLoader::new(),
			&mut map,
			&mut diagnostics,
		);
		let semantics = check_program(&program, &mut diagnostics);
		assert!(!diagnostics.has_errors(), "{}", render_all(&map, &diagnostics));
		let id = program
			.definition_ids()
			.find(|id| program.definition(*id).is_some_and(|d| d.name.name == name))
			.unwrap();
		let view = definition_view(&program, &semantics, id).unwrap();
		let bindings = view
			.bindings
			.iter()
			.map(|b| match &b.shape {
				Some(shape) => format!("{}: {shape}", b.id),
				None => b.id.clone(),
			})
			.collect();
		let callees = view
			.callees
			.iter()
			.map(|(span, callee)| {
				let source = &map.text(span.source)[span.start..span.end];
				let callee = program.definition(*callee).unwrap();
				format!("{source} -> {}", callee.name.name)
			})
			.collect();
		(bindings, callees)
	}

	/// spec §2: all static branches, symbolic hyper-parameters.
	#[test]
	fn definition_view_has_all_branches_and_symbolic_shapes_2() {
		let text = "import std.nn\n\nlayer L(x: [N, D]; out: int, deep: bool) -> y {\n    param w: [D, out]\n    y = x * w\n    if deep {\n        y = ReLU(y)\n    } else {\n        y = Linear(y, out=out)\n    }\n}\n";
		let (bindings, callees) = view(text, "L");
		assert_eq!(
			bindings,
			["x: [N, D]", "w: [D, out]", "y: [N, out]", "y#2: [N, out]", "y#3: [N, out]"]
		);
		assert_eq!(callees, ["x * w -> MatMul", "ReLU(y) -> ReLU", "Linear(y, out=out) -> Linear"]);
	}
}
