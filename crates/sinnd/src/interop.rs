//! Support for exporters (interop §2.2): the interop annotations of a definition and the
//! evaluation of their arguments, static expressions over the hyper-parameters, shape symbols and
//! `let` values of an op call as the graph IR records them.

use crate::ast::{Annotation, Arg, Definition, Expr};
use crate::modules::{Lookup, ModuleId, ModuleKey, Program, StdModule};
use crate::semantics::builtins::Builtin;
use crate::statics::{EvalError, Evaluator, Function, MathFunction, Resolved, Value};

/// Returns the first annotation `@name` of a definition.
///
/// @param[in] definition - the definition
/// @param[in] name - annotation name without `@`
pub fn annotation<'d>(definition: &'d Definition, name: &str) -> Option<&'d Annotation> {
	definition.annotations.iter().find(|annotation| annotation.name.name == name)
}

/// The arguments of an annotation: positional ones with `None`, named ones with their name.
///
/// @param[in] annotation - the annotation
pub fn arguments(annotation: &Annotation) -> Vec<(Option<&str>, &Expr)> {
	let Some(args) = &annotation.args else { return Vec::new() };
	args.items
		.iter()
		.map(|arg| match arg {
			Arg::Positional(expr) => (None, expr),
			Arg::Named { name, value, .. } => (Some(name.name.as_str()), value),
		})
		.collect()
}

/// Names of an op call, then the names visible in the module of the op.
struct NameEnv<'a> {
	program: &'a Program,
	module: ModuleId,
	names: &'a [(String, Value)],
}

impl crate::statics::Env for NameEnv<'_> {
	fn resolve(&mut self, name: &str) -> Resolved {
		if let Some((_, value)) = self.names.iter().find(|(known, _)| known == name) {
			return Resolved::Value(value.clone());
		}
		match self.program.lookup(self.module, name) {
			Lookup::Found(id) => {
				let is_core = self
					.program
					.module(id.module)
					.is_some_and(|module| module.key == ModuleKey::Std(StdModule::Core));
				let definition = self.program.definition(id);
				// spec §6.4: the math ops of `std.core` compute static values
				match definition.and_then(|d| MathFunction::from_name(&d.name.name)) {
					Some(math) if is_core => Resolved::Function(Function::Math(math)),
					_ => Resolved::Definition(id),
				}
			}
			Lookup::Ambiguous(_) => Resolved::NotFound,
			Lookup::NotFound => match Builtin::from_name(name) {
				Some(builtin) => Resolved::Function(Function::Builtin(builtin)),
				None => Resolved::NotFound,
			},
		}
	}
}

/// Evaluates an annotation argument (interop §2.2) with the strict evaluator: `names` are the
/// hyper-parameters, shape symbols and `let` values of the op call; other names resolve in
/// `module`, the module of the op, and to the builtins.
///
/// @param[in] program - the program of the op
/// @param[in] module - the module of the op
/// @param[in] names - the static names of the call
/// @param[in] expr - the expression
pub fn evaluate(
	program: &Program,
	module: ModuleId,
	names: &[(String, Value)],
	expr: &Expr,
) -> Result<Value, EvalError> {
	let mut env = NameEnv { program, module, names };
	Evaluator::new(&mut env).eval(expr)
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::diag::Diagnostics;
	use crate::modules::{MemoryLoader, load_program};
	use crate::source::SourceMap;
	use crate::statics::Int;

	/// interop §2.2: annotation expressions see the names of the call, `std.core` math and builtins
	#[test]
	fn evaluates_annotation_arguments_2_2() {
		let mut map = SourceMap::new();
		let mut diagnostics = Diagnostics::new();
		let text = "@onnx_attr(a=ifelse(flag, 1, 0), b=(pad[0], pad[1], pad[0]), c=max(k, 2))\nop F(x; flag: bool, pad: (int, int), k: int) -> (y) {\n}\n";
		let program = load_program(
			"t.sinnd",
			text.as_bytes().to_vec(),
			&mut MemoryLoader::new(),
			&mut map,
			&mut diagnostics,
		);
		let Lookup::Found(id) = program.lookup(program.root(), "F") else { panic!("F") };
		let definition = program.definition(id).expect("F");
		let names = [
			("flag".to_owned(), Value::Bool(Some(true))),
			("pad".to_owned(), Value::Tuple(vec![Value::Int(1.into()), Value::Int(2.into())])),
			("k".to_owned(), Value::Int(Int::Concrete(5))),
		];
		let annotation = annotation(definition, "onnx_attr").expect("@onnx_attr");
		let values: Vec<_> = arguments(annotation)
			.into_iter()
			.map(|(name, expr)| {
				let value = evaluate(&program, id.module, &names, expr).expect("a value");
				format!("{}={value}", name.unwrap_or("_"))
			})
			.collect();
		assert_eq!(values, ["a=1", "b=(1, 2, 1)", "c=5"]);
	}
}
