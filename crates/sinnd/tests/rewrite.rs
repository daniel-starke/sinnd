//! Graph rewriting (spec §15.3) over the models of the ```` ```sinnd ```` blocks of
//! `doc/sinnd-spec.md` and `doc/sinnd-interop.md`: every elaborated model is flattened (the calls
//! of the layers of its file are removed, their nodes lifted into the body around them), and the
//! flat graph is rewritten with these layers as rules. Rewriting must find layers again, keep
//! the structure of the graph consistent, only wrap nodes (lifting the new nodes out gives the
//! flat graph back), give the original graph back where it finds every call, and give the same
//! result on every run. A random test checks the same on random rules and models that use
//! their bodies.

use sinnd::diag::{Diagnostics, render_all};
use sinnd::elaborate::elaborate;
use sinnd::graph::dump::dump;
use sinnd::graph::{Graph, NodeId, NodeKind, Producer};
use sinnd::modules::{MemoryLoader, load_program_with};
use sinnd::rewrite::{REWRITTEN_NOTE, collect_rules, rewrite};
use sinnd::semantics::check_program;
use sinnd::shapes::check_shapes;
use sinnd::source::SourceMap;
use sinnd_testing::{Lcg, for_each_case, random_iterations};
use std::collections::BTreeSet;

/// The complete files of the documents that define a model.
fn models() -> Vec<(String, String)> {
	let documents = [
		("doc/sinnd-spec.md", include_str!("../../../doc/sinnd-spec.md")),
		("doc/sinnd-interop.md", include_str!("../../../doc/sinnd-interop.md")),
	];
	let mut files = Vec::new();
	for (document, text) in documents {
		let text = text.replace("\r\n", "\n");
		let mut lines = text.lines().enumerate();
		while let Some((index, line)) = lines.next() {
			if line != "```sinnd" {
				continue;
			}
			let mut code = String::new();
			for (_, line) in lines.by_ref() {
				if line.starts_with("```") {
					break;
				}
				code.push_str(line);
				code.push('\n');
			}
			if code.lines().any(|line| line.starts_with("model ")) {
				files.push((format!("{document}:{}", index + 1), code));
			}
		}
	}
	files
}

/// Removes the layer nodes of `graph` (all of them, or those `only` names); their children take
/// their places.
fn lift(graph: &Graph, only: Option<&BTreeSet<NodeId>>) -> Graph {
	let removed = |node: NodeId| {
		matches!(graph.node(node).map(|n| &n.kind), Some(NodeKind::Layer { .. }))
			&& only.is_none_or(|only| only.contains(&node))
	};
	let mut index = vec![None; graph.nodes.len()];
	let mut kept = 0u32;
	for (old, slot) in index.iter_mut().enumerate() {
		if !removed(NodeId(old as u32)) {
			*slot = Some(NodeId(kept));
			kept += 1;
		}
	}
	let map = |node: NodeId| index[node.0 as usize].expect("kept node");
	let expand = |children: &[NodeId]| -> Vec<NodeId> {
		let mut out = Vec::new();
		let mut stack: Vec<NodeId> = children.iter().rev().copied().collect();
		while let Some(node) = stack.pop() {
			if removed(node) {
				stack.extend(graph.nodes[node.0 as usize].children.iter().rev().copied());
			} else {
				out.push(map(node));
			}
		}
		out
	};
	let mut lifted = graph.clone();
	lifted.nodes = Vec::new();
	for (old, node) in graph.nodes.iter().enumerate() {
		if removed(NodeId(old as u32)) {
			continue;
		}
		let mut node = node.clone();
		let mut parent = node.parent;
		while let Some(id) = parent.filter(|&id| removed(id)) {
			parent = graph.nodes[id.0 as usize].parent;
		}
		node.parent = parent.map(map);
		node.children = expand(&node.children);
		lifted.nodes.push(node);
	}
	lifted.roots = expand(&graph.roots);
	for value in &mut lifted.values {
		if let Producer::Node { node, output } = value.producer {
			value.producer = Producer::Node { node: map(node), output };
		} else if let Producer::Body { frame } = value.producer {
			value.producer = Producer::Body { frame: map(frame) };
		}
	}
	lifted
}

/// The nodes of a graph without ids and value names, which rewriting changes, and without the
/// order of siblings, which only has to stay topological ([`check_topological`]).
fn structure(graph: &Graph) -> String {
	let mut out = String::new();
	for (index, info) in graph.nodes.iter().enumerate() {
		let mut kind = format!("{:?}", info.kind);
		if let NodeKind::Param { name, .. } = &info.kind {
			kind = format!("param {name}");
		}
		let mut children = info.children.clone();
		children.sort();
		out.push_str(&format!(
			"{index} in {:?}: {kind} {:?} -> {:?} {children:?}
",
			info.parent, info.inputs, info.outputs
		));
	}
	let mut roots = graph.roots.clone();
	roots.sort();
	out.push_str(&format!(
		"roots {roots:?}
"
	));
	for value in &graph.values {
		out.push_str(&format!(
			"{} {:?}
",
			value.shape, value.producer
		));
	}
	out
}

/// Every node of a body reads only values made before it in the body or outside it.
fn check_topological(graph: &Graph, context: &str) {
	let mut bodies = vec![graph.roots.clone()];
	bodies.extend(graph.nodes.iter().map(|node| node.children.clone()));
	for children in bodies {
		let position = |node: NodeId| {
			let mut current = node;
			loop {
				if let Some(at) = children.iter().position(|&child| child == current) {
					return Some(at);
				}
				current = graph.nodes[current.0 as usize].parent?;
			}
		};
		for (at, &child) in children.iter().enumerate() {
			let mut stack = vec![child];
			while let Some(node) = stack.pop() {
				let info = &graph.nodes[node.0 as usize];
				stack.extend(info.children.iter().copied());
				let mut read: Vec<_> = info.inputs.iter().filter_map(|input| input.value).collect();
				if let NodeKind::Op { params, .. } = &info.kind {
					read.extend(params.iter().map(|(_, value)| *value));
				}
				for value in read {
					let Producer::Node { node: producer, .. } =
						graph.values[value.0 as usize].producer
					else {
						continue;
					};
					if let Some(made) = position(producer) {
						assert!(made <= at, "{context}: {} reads a later value", info.id);
					}
				}
			}
		}
	}
}

fn check_consistent(graph: &Graph, context: &str) {
	let mut seen = vec![false; graph.nodes.len()];
	let mut stack: Vec<(Option<NodeId>, NodeId)> = graph.roots.iter().map(|&n| (None, n)).collect();
	while let Some((parent, node)) = stack.pop() {
		let info = &graph.nodes[node.0 as usize];
		assert_eq!(info.parent, parent, "{context}: parent of {}", info.id);
		assert!(!std::mem::replace(&mut seen[node.0 as usize], true), "{context}: {}", info.id);
		stack.extend(info.children.iter().map(|&child| (Some(node), child)));
	}
	assert!(seen.iter().all(|&reached| reached), "{context}: unreachable nodes");
	let ids: BTreeSet<&str> = graph.nodes.iter().map(|node| node.id.as_str()).collect();
	assert_eq!(ids.len(), graph.nodes.len(), "{context}: ids are unique");
}

#[test]
fn rewriting_finds_the_layers_of_flattened_examples_15_3() {
	let mut found = Vec::new();
	for (name, code) in models() {
		// every layer of the file is a rule
		let rules_text: String = code
			.lines()
			.map(|line| match line.starts_with("layer ") {
				true => format!("@rewrite\n{line}\n"),
				false => format!("{line}\n"),
			})
			.collect();
		let mut map = SourceMap::new();
		let mut diagnostics = Diagnostics::new();
		// the file is its own rule file: the rules are the layers the model calls
		let (program, rule_modules) = load_program_with(
			"model.sinnd",
			rules_text.clone().into_bytes(),
			vec![("model.sinnd".to_owned(), rules_text.into_bytes())],
			&mut MemoryLoader::new(),
			&mut map,
			&mut diagnostics,
		);
		let semantics = check_program(&program, &mut diagnostics);
		check_shapes(&program, &semantics, &mut diagnostics);
		// rules with loops or several outputs are reported and left out
		let rules = collect_rules(&program, &rule_modules, &mut Diagnostics::new());
		for model in program.definition_ids().filter(|id| id.module == program.root()) {
			let Some(definition) = program.definition(model) else { continue };
			if definition.kind != sinnd::ast::DefinitionKind::Model {
				continue;
			}
			let mut discarded = Diagnostics::new();
			let Some(graph) = elaborate(&program, &semantics, model, &[], &mut discarded) else {
				continue;
			};
			// the calls of the rule layers
			let calls: BTreeSet<NodeId> = graph
				.nodes
				.iter()
				.enumerate()
				.filter(|(_, node)| {
					matches!(&node.kind, NodeKind::Layer { definition, .. }
						if rules.layers().contains(definition))
				})
				.map(|(index, _)| NodeId(index as u32))
				.collect();
			let flat = lift(&graph, Some(&calls));
			let context = format!("{name} {}", definition.name.name);
			check_consistent(&flat, &context);
			let mut rewritten = flat.clone();
			let replaced = rewrite(&program, &semantics, &rules, &mut rewritten);
			found.push((definition.name.name.clone(), replaced, calls.len()));
			check_consistent(&rewritten, &context);
			check_topological(&rewritten, &context);
			let made: BTreeSet<NodeId> =
				(flat.nodes.len()..rewritten.nodes.len()).map(|i| NodeId(i as u32)).collect();
			assert_eq!(made.len(), replaced, "{context}: one node per match");
			// only wrapping: lifting the new nodes out gives the flat graph back
			assert_eq!(
				structure(&lift(&rewritten, Some(&made))),
				structure(&flat),
				"{context}: rewriting changed the graph"
			);
			if replaced == calls.len() {
				// every call found again: the original graph, up to the marks of rewriting
				let marks = format!(" @note(\"{REWRITTEN_NOTE}\") @collapsed");
				let found = dump(&rewritten, &program).replace(&marks, "");
				assert_eq!(found, dump(&graph, &program), "{context}: not the original graph");
			}
			let mut again = flat.clone();
			rewrite(&program, &semantics, &rules, &mut again);
			assert_eq!(
				dump(&again, &program),
				dump(&rewritten, &program),
				"{context}: determinism"
			);
		}
	}
	// three blocks of ResNet-18 have a `@label` cluster (spec §13), a border no match crosses
	let expected = [("Encoder", 6, 6), ("ResNet18", 5, 8), ("GPT", 24, 24), ("GreedyDecode", 6, 6)];
	let expected: Vec<_> = expected.iter().map(|(n, f, c)| (n.to_string(), *f, *c)).collect();
	assert_eq!(found, expected, "rewrites found, calls");
}

/// Expressions of random statements over `[N, 4]` tensors: the text with operand slots `{0}`,
/// `{1}` and the number of operands.
const EXPRESSIONS: [(&str, usize); 7] = [
	("sigmoid({0})", 1),
	("tanh({0})", 1),
	("{0} .* {1}", 2),
	("{0} .+ {1}", 2),
	("{0} .* 2.0", 1),
	("Linear({0}, out=4)", 1),
	("abs({0} .- {1})", 2),
];

fn random_expression(random: &mut Lcg, operands: &[String]) -> String {
	let (text, count) = EXPRESSIONS[random.index(EXPRESSIONS.len())];
	let mut text = text.to_owned();
	for slot in 0..count {
		let operand = &operands[random.index(operands.len())];
		text = text.replace(&format!("{{{slot}}}"), operand);
	}
	text
}

/// A random rule: statements over the input `x`, temporaries `t0`, `t1`, ... and the output `y`,
/// optionally with a `param p`.
fn random_rule(random: &mut Lcg, index: usize) -> (String, Vec<(String, String)>, bool) {
	let with_param = random.below(4) == 0;
	let mut names = vec!["x".to_owned()];
	let mut statements = Vec::new();
	let count = 1 + random.index(3);
	for step in 0..count {
		let target = if step + 1 == count { "y".to_owned() } else { format!("t{step}") };
		let expression = if with_param && step == 0 {
			format!("{} * p", names[random.index(names.len())])
		} else {
			random_expression(random, &names)
		};
		statements.push((target.clone(), expression));
		names.push(target);
	}
	let mut text = format!("@rewrite\nlayer R{index}(x: [N, 4]) -> (y: [N, 4]) {{\n");
	if with_param {
		text.push_str("    param p: [4, 4]\n");
	}
	for (target, expression) in &statements {
		text.push_str(&format!("    {target} = {expression}\n"));
	}
	text.push_str("}\n\n");
	(text, statements, with_param)
}

/// A random file: rules, and a model that uses their bodies among random statements, rebinding,
/// clusters and loops, and reads inner values of the copies at random.
fn random_file(random: &mut Lcg) -> String {
	let mut text = String::from("import std.nn\n\n");
	let mut rules = Vec::new();
	for index in 0..1 + random.index(3) {
		let (rule, statements, with_param) = random_rule(random, index);
		text.push_str(&rule);
		rules.push((statements, with_param));
	}
	text.push_str("model M(a: [N, 4]) -> (out: [N, 4]) {\n");
	let mut names = vec!["a".to_owned()];
	let mut fresh = 0;
	let mut fresh_name = || {
		fresh += 1;
		format!("v{fresh}")
	};
	for _ in 0..1 + random.index(6) {
		match random.below(6) {
			0..=2 => {
				let (statements, with_param) = &rules[random.index(rules.len())];
				let input = names[random.index(names.len())].clone();
				let mut renamed = vec![("x".to_owned(), input)];
				if *with_param {
					let param = fresh_name();
					text.push_str(&format!("    param {param}: [4, 4]\n"));
					renamed.push(("p".to_owned(), param));
				}
				for (target, expression) in statements {
					let name = fresh_name();
					// whole names only: replace through a token split
					let expression: String = expression
						.split_inclusive(|c: char| !c.is_alphanumeric() && c != '_')
						.map(|token| {
							let word: String = token
								.chars()
								.take_while(|c| c.is_alphanumeric() || *c == '_')
								.collect();
							match renamed.iter().find(|(from, _)| *from == word) {
								Some((_, to)) => token.replacen(&word, to, 1),
								None => token.to_owned(),
							}
						})
						.collect();
					text.push_str(&format!("    {name} = {expression}\n"));
					renamed.push((target.clone(), name.clone()));
					names.push(name);
				}
			}
			3 => {
				let name = fresh_name();
				text.push_str(&format!("    {name} = {}\n", random_expression(random, &names)));
				names.push(name);
			}
			4 => {
				let name = fresh_name();
				let operand = &names[random.index(names.len())];
				text.push_str(&format!("    @label(\"l\") {name} = tanh(sigmoid({operand}))\n"));
				names.push(name);
			}
			_ => {
				let name = names[random.index(names.len())].clone();
				text.push_str(&format!(
					"    for i in 0:2 {{\n        {name} = abs({name})\n    }}\n"
				));
			}
		}
	}
	text.push_str(&format!("    out = {}\n}}\n", names[random.index(names.len())]));
	text
}

#[test]
fn random_rewrites_only_wrap_nodes_15_3() {
	let matches = std::sync::atomic::AtomicUsize::new(0);
	for_each_case(153, random_iterations(300), |_, random| {
		let text = random_file(random);
		let mut map = SourceMap::new();
		let mut diagnostics = Diagnostics::new();
		let (program, rule_modules) = load_program_with(
			"t.sinnd",
			text.clone().into_bytes(),
			vec![("t.sinnd".to_owned(), text.clone().into_bytes())],
			&mut MemoryLoader::new(),
			&mut map,
			&mut diagnostics,
		);
		let semantics = check_program(&program, &mut diagnostics);
		check_shapes(&program, &semantics, &mut diagnostics);
		let rules = collect_rules(&program, &rule_modules, &mut diagnostics);
		assert!(!diagnostics.has_errors(), "{text}\n{}", render_all(&map, &diagnostics));
		let model = program.select_model(None, &mut diagnostics).expect("one model");
		let graph = elaborate(&program, &semantics, model, &[], &mut diagnostics).expect("graph");
		let mut rewritten = graph.clone();
		let replaced = rewrite(&program, &semantics, &rules, &mut rewritten);
		matches.fetch_add(replaced, std::sync::atomic::Ordering::Relaxed);
		check_consistent(&rewritten, &text);
		check_topological(&rewritten, &text);
		let made: BTreeSet<NodeId> =
			(graph.nodes.len()..rewritten.nodes.len()).map(|i| NodeId(i as u32)).collect();
		assert_eq!(made.len(), replaced, "{text}");
		assert_eq!(structure(&lift(&rewritten, Some(&made))), structure(&graph), "{text}");
		let mut again = graph.clone();
		rewrite(&program, &semantics, &rules, &mut again);
		assert_eq!(again, rewritten, "{text}");
	});
	assert!(matches.into_inner() > 0, "the random files have matches");
}
