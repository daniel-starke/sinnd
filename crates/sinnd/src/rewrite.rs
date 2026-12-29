//! Graph rewriting for inspection (spec §15.3): every subgraph of an elaborated [`Graph`] that
//! computes the same as a rewrite rule, a `layer` marked `@rewrite`, becomes a call of that layer:
//! a collapsible layer node whose children are the matched nodes. Nothing is fused or dropped, the
//! inner nodes keep their annotations and member paths, and only the view changes; exporters never
//! rewrite.
//!
//! A rule body is the pattern ([`pattern`]): it is matched backwards from an anchor node of a
//! body, the producer of the rule's first output, which solves the hyper-parameters of the rule
//! ([`crate::solve`]). The match only proposes: the rule is then elaborated with the solved
//! hyper-parameters and the input shapes of the match, and its graph must equal the matched nodes
//! node by node ([`compare`]). A match is replaced ([`apply`]) only if it stays inside one body,
//! no value computed inside it is read outside, its `param`s and `state`s are read only by it and
//! it calls no shared instance. Rules are tried largest first, anchors from the last node of a
//! body to the first, and passes repeat until nothing changes, so a rule that calls the layer of
//! another rule matches after it.

mod apply;
mod compare;
mod pattern;

use crate::ast::{Definition, DefinitionKind, Else, Stmt, StmtKind, Value as AstValue};
use crate::diag::{Code, Diagnostic, Diagnostics};
use crate::elaborate::{LayerInput, elaborate_layer};
use crate::graph::{Graph, NodeId, NodeKind};
use crate::modules::{DefinitionId, ModuleId, Program};
use crate::semantics::Semantics;
use crate::sort::sort_by_key;
use crate::source::Span;
use crate::statics::{ShapeValue, Value};
use apply::Readers;
use std::collections::BTreeSet;

/// Most passes over a graph.
pub const MAX_PASSES: usize = 8;

/// Name of the annotation that marks a rewrite rule.
pub const REWRITE_ANNOTATION: &str = "rewrite";

/// The note that marks a rewritten node (spec §15.3).
pub const REWRITTEN_NOTE: &str = "rewritten";

/// The rewrite rules of a program, largest pattern first.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Rules {
	layers: Vec<DefinitionId>,
}

impl Rules {
	/// Returns the rule layers in the order they are tried.
	pub fn layers(&self) -> &[DefinitionId] {
		&self.layers
	}

	/// Returns `true` if there is no rule.
	pub fn is_empty(&self) -> bool {
		self.layers.is_empty()
	}
}

/// Collects the rewrite rules of the modules `modules` of `program`: their layers marked
/// `@rewrite`. Reports `@rewrite` on other definitions, rules with constructs that patterns cannot
/// match, and modules without any rule. Rules with errors are left out.
///
/// @param[in] program - the program with the rule files, e.g. from
///   [`crate::modules::load_program_with`]
/// @param[in] modules - the modules of the rule files
/// @param[in,out] diagnostics - receives the problems of the rules
pub fn collect_rules(
	program: &Program,
	modules: &[ModuleId],
	diagnostics: &mut Diagnostics,
) -> Rules {
	let mut seen = BTreeSet::new();
	let mut rules: Vec<(usize, DefinitionId)> = Vec::new();
	for &module in modules {
		if !seen.insert(module) {
			continue;
		}
		let Some(loaded) = program.module(module) else { continue };
		let mut found = false;
		for (index, definition) in loaded.parsed.file.definitions.iter().enumerate() {
			let Some(annotation) = crate::interop::annotation(definition, REWRITE_ANNOTATION)
			else {
				continue;
			};
			found = true;
			if definition.kind != DefinitionKind::Layer || definition.body.is_none() {
				diagnostics.push(
					Diagnostic::new(
						Code::RewriteNotLayer,
						annotation.span,
						format!(
							"`@rewrite` needs a layer; `{}` is {}",
							definition.name.name,
							match definition.kind {
								DefinitionKind::Op => "an `op`",
								_ => "a `model`",
							}
						),
					)
					.with_label(definition.name.span, "declared here")
					.with_help("write the pattern as the body of a `layer`"),
				);
				continue;
			}
			if let Some((span, construct)) = unsupported(definition) {
				diagnostics.push(
					Diagnostic::new(
						Code::RewriteUnsupported,
						span,
						format!("rewrite rule `{}` cannot match {construct}", definition.name.name),
					)
					.with_help(
						"patterns consist of single-target assignments, shape assertions, `param`, \
						 `state`, `let`, `assert` and static `if`",
					),
				);
				continue;
			}
			let size = definition.body.as_ref().map_or(0, |body| statement_count(&body.stmts));
			rules.push((size, DefinitionId { module, index }));
		}
		if !found {
			let name = loaded.key.display_name().to_owned();
			diagnostics.push(
				Diagnostic::new(
					Code::NoRewriteRule,
					Span::at(loaded.source, 0),
					format!("`{name}` defines no rewrite rule"),
				)
				.with_help("mark the layers that are rules with `@rewrite`"),
			);
		}
	}
	// spec §15.3: larger patterns first, in file order among equals
	sort_by_key(&mut rules, |(size, _)| std::cmp::Reverse(*size));
	Rules { layers: rules.into_iter().map(|(_, id)| id).collect() }
}

/// The first construct of a rule that patterns cannot match, with its span.
fn unsupported(definition: &Definition) -> Option<(Span, &'static str)> {
	let signature = &definition.signature;
	if let Some(input) = signature.inputs.iter().find(|input| input.variadic) {
		return Some((input.span, "a variadic input"));
	}
	if let Some(output) = signature.outputs.iter().find(|output| output.variadic) {
		return Some((output.span, "a variadic output"));
	}
	unsupported_in(&definition.body.as_ref()?.stmts)
}

fn unsupported_in(stmts: &[Stmt]) -> Option<(Span, &'static str)> {
	for stmt in stmts {
		let found = match &stmt.kind {
			StmtKind::Doc(_)
			| StmtKind::Param { .. }
			| StmtKind::ShapeDecl { .. }
			| StmtKind::OutputShapes { .. }
			| StmtKind::Assert { .. }
			| StmtKind::Let { value: AstValue::Expr(_), .. } => None,
			StmtKind::Let { value: AstValue::Loop(_), .. } => Some("a loop"),
			StmtKind::Assign { value: AstValue::Loop(_), .. } => Some("a loop"),
			StmtKind::Assign { targets, .. }
				if targets.names.len() != 1 || targets.parenthesized =>
			{
				Some("a destructuring assignment")
			}
			StmtKind::Assign { .. } => None,
			StmtKind::If(conditional) => {
				let mut current = Some(conditional);
				let mut inner = None;
				while let Some(branch) = current {
					inner = inner.or_else(|| unsupported_in(&branch.then_body.stmts));
					current = match &branch.else_branch {
						Some(Else::Block(block)) => {
							inner = inner.or_else(|| unsupported_in(&block.stmts));
							None
						}
						Some(Else::Chain(chain)) => Some(chain),
						None => None,
					};
				}
				if inner.is_some() {
					return inner;
				}
				None
			}
			StmtKind::Cond(_) => Some("a `cond`"),
			StmtKind::Loop(_) => Some("a loop"),
			StmtKind::Yield(_) => Some("a `yield`"),
			StmtKind::Group { .. } => Some("a `group`"),
		};
		if let Some(construct) = found {
			return Some((stmt.span, construct));
		}
	}
	None
}

/// The number of statements of a body, those of all branches of static `if`s included.
fn statement_count(stmts: &[Stmt]) -> usize {
	stmts
		.iter()
		.map(|stmt| match &stmt.kind {
			StmtKind::If(conditional) => {
				let mut count = 1;
				let mut current = Some(conditional);
				while let Some(branch) = current {
					count += statement_count(&branch.then_body.stmts);
					current = match &branch.else_branch {
						Some(Else::Block(block)) => {
							count += statement_count(&block.stmts);
							None
						}
						Some(Else::Chain(chain)) => Some(chain),
						None => None,
					};
				}
				count
			}
			_ => 1,
		})
		.sum()
}

/// Rewrites `graph` in place with `rules` (spec §15.3) and returns the number of replaced
/// matches. `graph` must have been elaborated from `program`, which also holds the rules.
///
/// @param[in] program - the program of the graph and the rules
/// @param[in] semantics - result of the static semantics of `program`
/// @param[in] rules - the rules, from [`collect_rules`]
/// @param[in,out] graph - the elaborated graph
pub fn rewrite(
	program: &Program,
	semantics: &Semantics,
	rules: &Rules,
	graph: &mut Graph,
) -> usize {
	let mut created = Vec::new();
	if rules.is_empty() {
		return 0;
	}
	for _ in 0..MAX_PASSES {
		let mut changed = false;
		let mut readers = Readers::new(graph);
		for body in bodies(graph) {
			let anchors: Vec<NodeId> = graph.children(body).to_vec();
			for anchor in anchors.into_iter().rev() {
				// an earlier match of this pass may have moved the anchor
				if graph.node(anchor).is_none_or(|node| node.parent != body) {
					continue;
				}
				for &rule in rules.layers() {
					if let Some(node) =
						try_rule(program, semantics, rule, graph, &readers, body, anchor)
					{
						created.push(node);
						changed = true;
						readers = Readers::new(graph);
						break;
					}
				}
			}
		}
		if !changed {
			break;
		}
	}
	apply::number(graph, &created);
	created.len()
}

/// Every body of a graph: the model body, then the containers in node order.
fn bodies(graph: &Graph) -> Vec<Option<NodeId>> {
	let mut bodies = vec![None];
	for (index, node) in graph.nodes.iter().enumerate() {
		let container = matches!(
			node.kind,
			NodeKind::Layer { .. }
				| NodeKind::Iteration { .. }
				| NodeKind::Scan { .. }
				| NodeKind::While { .. }
				| NodeKind::Lane { .. }
				| NodeKind::Group { .. }
				| NodeKind::Cluster
		);
		if container && let Ok(index) = u32::try_from(index) {
			bodies.push(Some(NodeId(index)));
		}
	}
	bodies
}

/// Tries one rule at one anchor; replaces the match and returns the new node if it matches.
fn try_rule(
	program: &Program,
	semantics: &Semantics,
	rule: DefinitionId,
	graph: &mut Graph,
	readers: &Readers,
	body: Option<NodeId>,
	anchor: NodeId,
) -> Option<NodeId> {
	let definition = program.definition(rule)?;
	// the body of a call of the rule, e.g. of an earlier match, equals the rule already
	if let Some(NodeKind::Layer { definition: called, .. }) =
		body.and_then(|body| graph.node(body)).map(|node| &node.kind)
		&& *called == rule
	{
		return None;
	}
	let node = graph.node(anchor)?;
	match &node.kind {
		NodeKind::Op { .. } | NodeKind::Index { .. } | NodeKind::Rearrange { .. } => {}
		// a call of the rule itself, e.g. a match of an earlier pass, is no new match
		NodeKind::Layer { definition: called, .. } if *called != rule => {}
		_ => return None,
	}
	let &anchor_value = node.outputs.first()?;
	let found = pattern::match_rule(program, rule, definition, graph, body, anchor_value)?;
	let inputs: Vec<LayerInput> = definition
		.signature
		.inputs
		.iter()
		.map(|input| match found.inputs.get(&input.name.name) {
			Some(&value) => LayerInput::Tensor(
				graph.value(value).map_or_else(ShapeValue::unknown, |info| info.shape.clone()),
			),
			None => LayerInput::Absent,
		})
		.collect();
	let mut discarded = Diagnostics::new();
	let elaborated =
		elaborate_layer(program, semantics, rule, &inputs, &found.given, &mut discarded)?;
	if discarded.has_errors() {
		return None;
	}
	let pairs = compare::compare(&elaborated, graph, &found, body)?;
	let plan = apply::plan(graph, readers, body, definition, &found, &pairs)?;
	let hparams = found.hparams.clone();
	apply::replace(graph, rule, definition, &found, hparams, plan, &elaborated, &pairs)
}

/// What a match of a rule found in the graph.
#[derive(Debug, Clone)]
struct Found {
	/// The value of every tensor input of the rule that the match has.
	inputs: std::collections::BTreeMap<String, crate::graph::ValueId>,
	/// The value of every `param` and `state` of the rule body.
	params: std::collections::BTreeMap<String, (crate::graph::ValueId, crate::ast::ParamKind)>,
	/// The value of every output of the rule.
	outputs: std::collections::BTreeMap<String, crate::graph::ValueId>,
	/// The nodes the pattern met.
	nodes: BTreeSet<NodeId>,
	/// The hyper-parameter values to elaborate the rule with.
	given: Vec<(String, Value)>,
	/// The hyper-parameters of the new node in declaration order, with the values of the graph.
	hparams: Vec<(String, Value)>,
}

#[cfg(test)]
mod tests;
