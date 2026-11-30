use super::*;
use crate::chart::ChartOptions;
use crate::chart::testing::{definition, elaborated};
use crate::text::ApproximateMeasure;
use sinnd_testing::{Lcg, for_each_case, random_iterations};

const MLP: &str = "import std.nn\n\nlayer Block(x: [N, D]; out: int) -> (y) {\n    y = ReLU(Linear(x, out=out))\n}\n\nmodel M(x: [N, 16]) -> (y) {\n    h = Block(x, out=32)\n    y = Linear(h, out=10)\n}\n";

const LOOP: &str = "import std.nn\n\nmodel M(x: [N, 8]) -> (y) {\n    for i in 0:3 {\n        x = x + ReLU(x)\n    }\n    y = ReLU(x)\n}\n";

const WHILE: &str = "model M(tok: [N, 1]) -> (seq: [N, _]) {\n    seq = tok\n    while !All(seq .== 0), max=4 {\n        seq = Concat(seq, tok, axis=1)\n    }\n}\n";

fn both_directions(chart: &Chart) -> [Layout; 2] {
	[Direction::TopBottom, Direction::LeftRight].map(|direction| {
		let result = layout(chart, &LayoutOptions { direction }, &mut ApproximateMeasure);
		let problems = result.problems(chart);
		assert!(problems.is_empty(), "{direction:?}: {}\n{}", problems.join("\n"), chart.dump());
		result
	})
}

fn rect(chart: &Chart, layout: &Layout, id: &str) -> Rect {
	layout.items[chart.find(id).unwrap().0 as usize].unwrap()
}

#[test]
fn nodes_follow_the_data_flow() {
	let chart = elaborated(MLP, ChartOptions::default());
	let [down, right] = both_directions(&chart);
	let (input, block, output) = (
		rect(&chart, &down, "M/x"),
		rect(&chart, &down, "M/Block"),
		rect(&chart, &down, "M/output:y"),
	);
	assert!(input.bottom() < block.y && block.bottom() < output.y);
	let (input, block) = (rect(&chart, &right, "M/x"), rect(&chart, &right, "M/Block"));
	assert!(input.right() < block.x);
	assert!(down.title.is_some());
}

/// A value entering a container passes one port on its top border, shared by its edges.
#[test]
fn edges_cross_container_borders_at_ports() {
	let chart = elaborated(MLP, ChartOptions::default());
	let [down, _] = both_directions(&chart);
	let block = rect(&chart, &down, "M/Block");
	let into_block: Vec<&Wire> = down
		.wires
		.iter()
		.filter(|wire| wire.points.last().is_some_and(|end| (end.y - block.y).abs() < 1e-6))
		.collect();
	assert_eq!(into_block.len(), 1);
	assert!(!into_block[0].arrow);
	let inner_start = into_block[0].points.last().unwrap();
	assert!(down.wires.iter().any(|wire| wire.points[0] == *inner_start && wire.arrow));
	assert!(!down.labels.is_empty());
}

/// spec §12.4: carried values are back-edges right of the loop body.
#[test]
fn loops_draw_back_edges_12_4() {
	let chart = elaborated(LOOP, ChartOptions::default());
	let [down, _] = both_directions(&chart);
	let frame = rect(&chart, &down, "M/for");
	let back: Vec<&Wire> = down.wires.iter().filter(|wire| wire.back).collect();
	assert!(!back.is_empty());
	for wire in back {
		assert!(
			wire.points
				.iter()
				.all(|point| frame.contains(&Rect::new(point.x, point.y, 0.0, 0.0), 0.01))
		);
	}
}

/// spec §12.7: the condition of `while` ends on the top border of its frame.
#[test]
fn while_conditions_end_on_the_frame_12_7() {
	let chart = elaborated(WHILE, ChartOptions::default());
	let [down, _] = both_directions(&chart);
	let frame = rect(&chart, &down, "M/while");
	assert!(down.wires.iter().any(|wire| wire.back
		&& wire.arrow
		&& wire.points.last().is_some_and(|end| (end.y - frame.y).abs() < 1e-6)));
}

#[test]
fn definition_views_lay_out() {
	let chart = definition(
		"import std.nn\n\nlayer L(x: [N, D]; out: int, deep: bool) -> y {\n    param w: [D, out]\n    y = x * w\n    if deep {\n        y = ReLU(y)\n    } else {\n        y = Linear(y, out=out)\n    }\n}\n",
		"L",
	);
	let [down, _] = both_directions(&chart);
	// the lanes of the `if` lie side by side
	let (then, otherwise) = (rect(&chart, &down, "L/if[0]"), rect(&chart, &down, "L/if[1]"));
	assert!(then.right() <= otherwise.x || otherwise.right() <= then.x);
}

#[test]
fn layouts_are_deterministic() {
	for text in [MLP, LOOP, WHILE] {
		let chart = elaborated(text, ChartOptions { expand: usize::MAX });
		let options = LayoutOptions::default();
		assert_eq!(
			layout(&chart, &options, &mut ApproximateMeasure),
			layout(&chart, &options, &mut ApproximateMeasure)
		);
	}
}

#[test]
fn empty_and_malformed_charts_do_not_panic() {
	let empty = Chart::default();
	let result = layout(&empty, &LayoutOptions::default(), &mut ApproximateMeasure);
	assert!(result.problems(&empty).is_empty());
	let mut chart = elaborated(MLP, ChartOptions::default());
	// a cycle in the tree, an edge to a missing item, a missing port
	let block = chart.find("M/Block").unwrap();
	let inner = chart.find("M/Block/Linear").unwrap();
	chart.items[inner.0 as usize].children.push(block);
	chart.edges.push(crate::chart::Edge {
		from: crate::chart::Endpoint { item: ItemId(9999), port: None },
		to: crate::chart::Endpoint { item: inner, port: Some(7) },
		name: None,
		shape: None,
		back: false,
	});
	chart.edges.push(crate::chart::Edge {
		from: crate::chart::Endpoint { item: inner, port: Some(3) },
		to: crate::chart::Endpoint { item: block, port: Some(9) },
		name: Some("z".into()),
		shape: None,
		back: true,
	});
	let _ = layout(&chart, &LayoutOptions::default(), &mut ApproximateMeasure);
}

/// A random chart: random kinds, nesting, ports, names, back-edges, and edges between any
/// items (into and out of containers, to ancestors, to themselves, to missing ports).
fn random_chart(random: &mut Lcg) -> Chart {
	use crate::chart::{Edge, Endpoint, Item, ItemKind};
	let kinds = [
		ItemKind::Input,
		ItemKind::Output,
		ItemKind::Op,
		ItemKind::Operator,
		ItemKind::Const,
		ItemKind::Param,
		ItemKind::Layer,
		ItemKind::Group,
		ItemKind::Cluster,
		ItemKind::For { count: Some(3), unrolled: false },
		ItemKind::Scan,
		ItemKind::While,
		ItemKind::Cond,
		ItemKind::Lane { index: 0, pass_through: true },
	];
	let mut chart = Chart { title: "random".into(), ..Chart::default() };
	let count = 1 + random.index(30);
	for index in 0..count {
		let kind = kinds[random.index(kinds.len())].clone();
		let mut item = Item::new(format!("i{index}"), kind, "x".repeat(random.index(12)));
		item.inputs = (0..random.index(4)).map(|port| format!("p{port}")).collect();
		item.outputs = (0..random.index(3)).map(|port| format!("o{port}")).collect();
		item.collapsed = random.below(4) == 0;
		if random.below(5) == 0 {
			item.subtitle = Some("sub title".into());
		}
		if random.below(7) == 0 {
			item.shared = Some("s".into());
		}
		let containers: Vec<ItemId> = chart
			.items
			.iter()
			.enumerate()
			.filter(|(_, item)| item.is_container())
			.map(|(index, _)| ItemId(index as u32))
			.collect();
		let parent = match random.below(3) {
			0 => None,
			_ if containers.is_empty() => None,
			_ => Some(containers[random.index(containers.len())]),
		};
		chart.add(item, parent);
	}
	for _ in 0..random.index(3 * count + 1) {
		let port = |random: &mut Lcg| match random.below(3) {
			0 => None,
			_ => Some(random.index(5)),
		};
		let edge = Edge {
			from: Endpoint { item: ItemId(random.index(count) as u32), port: port(random) },
			to: Endpoint { item: ItemId(random.index(count) as u32), port: port(random) },
			name: (random.below(2) == 0).then(|| "v".into()),
			shape: (random.below(2) == 0).then(|| "[N, 16]".into()),
			back: random.below(4) == 0,
		};
		chart.edges.push(edge);
	}
	chart
}

#[test]
fn random_charts_lay_out_consistently() {
	for_each_case(0x5EED, random_iterations(300), |case, random| {
		let chart = random_chart(random);
		for direction in [Direction::TopBottom, Direction::LeftRight] {
			let result = layout(&chart, &LayoutOptions { direction }, &mut ApproximateMeasure);
			let problems = result.problems(&chart);
			assert!(
				problems.is_empty(),
				"case {case}, {direction:?}: {}
{}",
				problems.join(
					"
"
				),
				chart.dump()
			);
			let _ = crate::svg::write_svg(&chart, &result, &crate::svg::SvgOptions::default());
		}
	});
}
