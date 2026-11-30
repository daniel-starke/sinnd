//! Elaboration (spec §2): instantiates a model with concrete hyper-parameters (defaults and `-D`
//! values), resolves static `if`, unrolls `for`, checks `assert`s and shapes with the strict static
//! evaluator (spec §7.4) and builds the [graph IR](crate::graph).
//!
//! Elaboration reuses the walker of the shape checks: the model body and the bodies of all layers
//! it calls run in full, ops are applied through their signatures (spec §5.3), and every call,
//! operator, index and constant becomes a node. Ids follow spec §15.1, member paths interop §3.6.
//!
//! Callers elaborate only programs that passed the static semantics and the shape checks without
//! errors. The first error ends the elaboration; warnings (undecidable `assert`s) do not.
//!
//! [`elaborate_layer`] elaborates one layer on its own, with given input shapes and
//! hyper-parameter values: exporters use it for the decompositions of interop §4.4.

pub(crate) mod builder;
mod control;
mod model;
mod nodes;

use crate::ast::{Expr, Ident};
use crate::diag::Diagnostics;
use crate::graph::Graph;
use crate::modules::{DefinitionId, Program};
use crate::semantics::Semantics;
use crate::shapes::walker::Walker;
use crate::shapes::{Context, Store};
use crate::statics::{ShapeValue, Value};
use builder::Builder;
use std::collections::BTreeSet;

/// Most nested layer applications (spec §5.4: tools cap the recursion depth).
pub const MAX_ELABORATION_DEPTH: usize = 64;
/// Most iterations of one `for` loop.
pub const MAX_UNROLL: usize = 4096;
/// Most statements run, op bodies included.
pub const MAX_ELABORATION_WORK: u64 = 1 << 24;
/// The stack of the elaboration thread: deep layer nesting (up to [`MAX_ELABORATION_DEPTH`])
/// recurses through the walker, more than the default stacks of main threads allow.
const STACK_SIZE: usize = 256 << 20;

pub use builder::MAX_NODES;

/// A hyper-parameter value supplied by the tool (`-D name=value`), a static expression.
#[derive(Debug, Clone, PartialEq)]
pub struct Override {
	pub name: Ident,
	pub value: Expr,
}

/// Elaborates the model `model` of `program` with the hyper-parameter values `overrides`. Reports
/// errors and warnings to `diagnostics`; returns the graph if there were no errors.
///
/// @param[in] program - the loaded program
/// @param[in] semantics - result of the static semantics
/// @param[in] model - the model, e.g. from [`Program::select_model`]
/// @param[in] overrides - hyper-parameter values that replace defaults
/// @param[in,out] diagnostics - receives errors and warnings
pub fn elaborate(
	program: &Program,
	semantics: &Semantics,
	model: DefinitionId,
	overrides: &[Override],
	diagnostics: &mut Diagnostics,
) -> Option<Graph> {
	on_large_stack(|| {
		run(program, semantics, model, diagnostics, |walker| walker.elaborate_model(overrides))
	})
}

/// The tensor argument of one input of a layer elaborated with [`elaborate_layer`].
#[derive(Debug, Clone, PartialEq)]
pub enum LayerInput {
	/// An optional input that is not given.
	Absent,
	Tensor(ShapeValue),
	/// The elements of a variadic input.
	Variadic(Vec<ShapeValue>),
}

/// Elaborates the layer `layer` of `program` on its own, as the root of the graph: the inputs have
/// the shapes `inputs` (one entry per input of the signature, symbolic dims allowed) and the
/// hyper-parameters the values `hparams` (all of them, as the graph IR of a call lists them). The
/// graph has one input node per tensor (named after the input, `xs[i]` for a variadic element);
/// its `param`s and `state`s belong to the root instance, so their member paths are bare names.
/// Exporters elaborate the decomposition layers of interop §4.4 this way.
///
/// @param[in] program - the loaded program that defines the layer
/// @param[in] semantics - result of the static semantics of `program`
/// @param[in] layer - the layer
/// @param[in] inputs - the shapes of the tensor inputs
/// @param[in] hparams - the hyper-parameter values by name
/// @param[in,out] diagnostics - receives errors and warnings
pub fn elaborate_layer(
	program: &Program,
	semantics: &Semantics,
	layer: DefinitionId,
	inputs: &[LayerInput],
	hparams: &[(String, Value)],
	diagnostics: &mut Diagnostics,
) -> Option<Graph> {
	on_large_stack(|| {
		run(program, semantics, layer, diagnostics, |walker| {
			walker.elaborate_layer_root(inputs, hparams)
		})
	})
}

/// Elaborates one call of the op `op` of `program` on its own: input nodes of the shapes `inputs`
/// (one entry per input of the signature), then the op node with the hyper-parameters `hparams`
/// (those not given take their defaults or are inferred from the shapes, spec §5.1), its `param`s
/// and `state`s and the static names of its body. The graph outputs are the op outputs, one entry
/// per tensor of a variadic output. Importers use it to check the ONNX mapping of an op call
/// (interop §5.1).
///
/// @param[in] program - the loaded program that defines the op
/// @param[in] semantics - result of the static semantics of `program`
/// @param[in] op - the op
/// @param[in] inputs - the shapes of the tensor inputs
/// @param[in] hparams - hyper-parameter values by name
/// @param[in,out] diagnostics - receives errors and warnings
pub fn elaborate_op(
	program: &Program,
	semantics: &Semantics,
	op: DefinitionId,
	inputs: &[LayerInput],
	hparams: &[(String, Value)],
	diagnostics: &mut Diagnostics,
) -> Option<Graph> {
	run(program, semantics, op, diagnostics, |walker| walker.elaborate_op_root(inputs, hparams))
}

/// Runs `task` on a thread with a large stack; where threads are not available, on the current
/// one.
fn on_large_stack<T: Send>(mut task: impl FnMut() -> T + Send) -> T {
	let ran = std::thread::scope(|scope| {
		let handle = std::thread::Builder::new()
			.stack_size(STACK_SIZE)
			.spawn_scoped(scope, &mut task)
			.ok()?;
		Some(match handle.join() {
			Ok(result) => result,
			Err(payload) => std::panic::resume_unwind(payload),
		})
	});
	match ran {
		Some(result) => result,
		None => task(),
	}
}

fn run(
	program: &Program,
	semantics: &Semantics,
	root: DefinitionId,
	diagnostics: &mut Diagnostics,
	body: impl FnOnce(&mut Walker<'_, '_>),
) -> Option<Graph> {
	let definition = program.definition(root)?;
	let context = Context { program, semantics };
	let mut store =
		Store { graph: Some(Builder::new(root, &definition.name.name)), ..Store::default() };
	let mut walker = Walker::new(&context, &mut store, root, None, 0)?;
	walker.full_body = true;
	body(&mut walker);
	let found = walker.into_diagnostics();
	let mut seen = BTreeSet::new();
	let mut failed = false;
	for diagnostic in found {
		// unrolled loops and shared bodies may find the same problem more than once
		let key = (diagnostic.code, diagnostic.span, diagnostic.message.clone());
		if seen.insert(key) {
			failed |= diagnostic.severity == crate::diag::Severity::Error;
			diagnostics.push(diagnostic);
		}
	}
	let builder = store.graph.take()?;
	if failed {
		return None;
	}
	Some(builder.graph)
}

#[cfg(test)]
mod tests;
