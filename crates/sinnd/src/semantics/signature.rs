//! Signatures as seen by callers (spec §5.1, §9.1): tensor inputs, hyper-parameters with their
//! types, and outputs of every definition. Built from the AST alone, before any body is checked,
//! so calls can be bound in any order of the definitions.

use super::types::TypeSpec;
use crate::ast::{Definition, DefinitionKind, Dim, ExprKind, Shape};

/// The caller's view of a definition.
#[derive(Debug, Clone, PartialEq)]
pub struct SignatureInfo {
	pub kind: DefinitionKind,
	pub name: String,
	pub inputs: Vec<InputInfo>,
	pub hparams: Vec<HParamInfo>,
	pub outputs: Vec<OutputInfo>,
}

/// A tensor input.
#[derive(Debug, Clone, PartialEq)]
pub struct InputInfo {
	pub name: String,
	/// `= nothing`
	pub optional: bool,
	/// `name...`
	pub variadic: bool,
}

/// A hyper-parameter.
#[derive(Debug, Clone, PartialEq)]
pub struct HParamInfo {
	pub name: String,
	/// Declared type, or inferred from a literal default.
	pub ty: TypeSpec,
	/// The default is `nothing`.
	pub optional: bool,
	/// A default other than `nothing`.
	pub has_default: bool,
	/// The name is a dim of an input shape, so an application infers it (spec §5.1, §7.2).
	pub inferable: bool,
}

impl HParamInfo {
	/// Returns `true` if a call must supply the value: no default and not inferable.
	pub fn required(&self) -> bool {
		!self.optional && !self.has_default && !self.inferable
	}
}

/// An output.
#[derive(Debug, Clone, PartialEq)]
pub struct OutputInfo {
	pub name: String,
	/// `ys...` (spec §5.1)
	pub variadic: bool,
}

impl SignatureInfo {
	/// Builds the signature of a definition.
	///
	/// @param[in] definition - the definition
	pub fn new(definition: &Definition) -> SignatureInfo {
		let signature = &definition.signature;
		let inputs = signature
			.inputs
			.iter()
			.map(|input| InputInfo {
				name: input.name.name.clone(),
				optional: input.optional,
				variadic: input.variadic,
			})
			.collect();
		let shapes: Vec<&Shape> =
			signature.inputs.iter().filter_map(|input| input.shape.as_ref()).collect();
		let hparams = signature
			.hparams
			.iter()
			.map(|hparam| {
				let optional = hparam
					.default
					.as_ref()
					.is_some_and(|default| default.kind == ExprKind::Nothing);
				let ty = match (&hparam.ty, &hparam.default) {
					(Some(ty), _) => TypeSpec::from_ast(ty),
					(None, Some(default)) => TypeSpec::from_literal(default),
					(None, None) => TypeSpec::Any,
				};
				let name = hparam.name.name.as_str();
				HParamInfo {
					name: name.to_owned(),
					ty,
					optional,
					has_default: hparam.default.is_some() && !optional,
					inferable: shapes.iter().any(|shape| shape_names_dim(shape, name)),
				}
			})
			.collect();
		let outputs = signature
			.outputs
			.iter()
			.map(|output| OutputInfo { name: output.name.name.clone(), variadic: output.variadic })
			.collect();
		SignatureInfo {
			kind: definition.kind,
			name: definition.name.name.clone(),
			inputs,
			hparams,
			outputs,
		}
	}

	/// Returns the input called `name`.
	///
	/// @param[in] name - input name
	pub fn input(&self, name: &str) -> Option<(usize, &InputInfo)> {
		self.inputs.iter().enumerate().find(|(_, input)| input.name == name)
	}

	/// Returns the hyper-parameter called `name`.
	///
	/// @param[in] name - hyper-parameter name
	pub fn hparam(&self, name: &str) -> Option<(usize, &HParamInfo)> {
		self.hparams.iter().enumerate().find(|(_, hparam)| hparam.name == name)
	}

	/// Returns the output names as a list for messages: `` `h`, `c` ``.
	pub fn output_list(&self) -> String {
		quoted_list(self.outputs.iter().map(|output| output.name.as_str()))
	}
}

/// Returns `` `a`, `b` `` for messages.
///
/// @param[in] names - names to list
pub fn quoted_list<'a>(names: impl IntoIterator<Item = &'a str>) -> String {
	names.into_iter().map(|name| format!("`{name}`")).collect::<Vec<_>>().join(", ")
}

/// Returns `true` if `name` is a whole dim (`name`) or a splat (`name...`) of `shape`.
fn shape_names_dim(shape: &Shape, name: &str) -> bool {
	shape.dims.iter().any(|dim| match dim {
		Dim::Expr(expr) => matches!(&expr.kind, ExprKind::Name(dim_name) if dim_name == name),
		Dim::Variadic(ident) => ident.name == name,
		Dim::Unknown(_) | Dim::Any(_) => false,
	})
}
