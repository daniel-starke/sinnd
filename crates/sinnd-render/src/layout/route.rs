//! Orthogonal edge routing of one level, in the layout frame (layers from top to bottom), after
//! the design of the orthogonal router of npp-toolbox: edges leave nodes at their bottom ports,
//! run straight down through the layers and turn in horizontal tracks in the gaps between
//! layers. Runs of the same value starting at the same point share a track, so a value that
//! fans out draws as one branching line. Ports of nodes slide along their side onto the line of
//! a run that would otherwise jog by less than the node allows. Gaps grow to fit their tracks.
//! Back-edges (loop carried values, cycles) leave the bottom of their source, run up in channels
//! right of the content and enter the top of their target.

use super::level::{LevelEdge, Placement, Role, Stop, VertexKind};
use crate::geometry::{Point, Rect};
use crate::theme::{
	ARROW_WIDTH, BACK_EDGE_SPACING, EDGE_LABEL_GAP, LABEL_LAYER_SPACING, LAYER_SPACING,
	NODE_RADIUS, PORT_SPACING, TRACK_SPACING,
};
use sinnd::sort::{sort_by, sort_by_key};
use std::collections::BTreeMap;

/// Positions closer than this are the same.
const EPSILON: f64 = 1e-6;
/// The cost of a track order that makes two runs overlap, compared with one crossing.
const OVERLAP_COST: u32 = 100;
/// Rounds of neighbor swaps when ordering the tracks of a gap.
const SWAP_ROUNDS: usize = 32;
/// Ports keep this distance to the ends of their side: the rounded corner and the arrowhead.
const PORT_INSET: f64 = NODE_RADIUS + ARROW_WIDTH / 2.0;
/// A sliding port keeps this distance to the other ports of its side.
const PORT_GAP: f64 = PORT_SPACING / 2.0;

/// A routed level in the layout frame.
#[derive(Debug, Clone, Default)]
pub(crate) struct LevelLayout {
	/// The box of each node.
	pub nodes: Vec<Rect>,
	/// The route of each edge from border to border; empty if it could not be routed.
	pub routes: Vec<Vec<Point>>,
	/// The text box of each edge label.
	pub labels: Vec<Option<Rect>>,
	/// Everything drawn.
	pub bounds: Rect,
}

/// The horizontal run of one edge in a gap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Run {
	/// Between two stations of a trunk.
	Trunk { bundle: usize, stop: usize },
	/// From the trunk of a forward edge to its target.
	Branch(usize),
	/// From the source of a back-edge to its channel.
	BackSource(usize),
	/// From the channel of a back-edge to its target.
	BackTarget(usize),
}

/// Runs in one track: vertical lines leave the track upwards at `tops` and downwards at
/// `bottoms`.
#[derive(Debug, Clone)]
struct Group {
	/// Runs of one value from one point share a group.
	key: Option<(u32, f64)>,
	tops: Vec<f64>,
	bottoms: Vec<f64>,
	runs: Vec<Run>,
}

impl Group {
	fn low(&self) -> f64 {
		self.tops.iter().chain(&self.bottoms).copied().fold(f64::INFINITY, f64::min)
	}

	fn high(&self) -> f64 {
		self.tops.iter().chain(&self.bottoms).copied().fold(f64::NEG_INFINITY, f64::max)
	}

	fn overlaps(&self, other: &Group) -> bool {
		self.low() <= other.high() + EPSILON && other.low() <= self.high() + EPSILON
	}

	fn strictly_inside(&self, x: f64) -> bool {
		x > self.low() + EPSILON && x < self.high() - EPSILON
	}

	/// The crossings and overlaps when `self` runs in a track above `other`.
	fn cost_above(&self, other: &Group) -> u32 {
		let mut cost = 0;
		// lines of `other` going up pass the track of `self`
		cost += other.tops.iter().filter(|x| self.strictly_inside(**x)).count() as u32;
		// lines of `self` going down pass the track of `other`
		cost += self.bottoms.iter().filter(|x| other.strictly_inside(**x)).count() as u32;
		for bottom in &self.bottoms {
			for top in &other.tops {
				if (bottom - top).abs() <= EPSILON {
					cost += OVERLAP_COST;
				}
			}
		}
		cost
	}

	/// The sort key of the first track order: runs to the right with larger x on top, runs to
	/// the left with smaller x, so that parallel runs do not cross.
	fn order_key(&self) -> f64 {
		let top = self.tops.first().copied().unwrap_or_else(|| self.low());
		let bottom = if self.bottoms.is_empty() {
			self.high()
		} else {
			self.bottoms.iter().sum::<f64>() / self.bottoms.len() as f64
		};
		if bottom > top { -top } else { top }
	}
}

/// The vertical extent of a layer that holds nodes or labels.
#[derive(Debug, Clone, Copy, Default)]
struct Layer {
	extent: f64,
	content: bool,
	top: f64,
}

impl Layer {
	fn bottom(&self) -> f64 {
		self.top + self.extent
	}

	fn center(&self) -> f64 {
		self.top + self.extent / 2.0
	}
}

/// A stop of a forward edge on a layer.
#[derive(Debug, Clone, Copy)]
struct Station {
	vertex: usize,
	layer: usize,
	x: f64,
}

/// A back-edge to route: its source and target port positions and its layers.
#[derive(Debug, Clone, Copy)]
struct Back {
	edge: usize,
	source_x: f64,
	source_layer: usize,
	/// `None`: the top border.
	target: Option<(f64, usize)>,
	channel: f64,
}

/// Routes the edges of a placed level.
pub(crate) fn route(edges: &[LevelEdge], placement: &Placement) -> LevelLayout {
	// layers: the ranks with nodes or labels
	let mut layer_of_rank: Vec<Option<usize>> = vec![None; placement.ranks.len()];
	let mut layers: Vec<Layer> = Vec::new();
	for (rank, vertices) in placement.ranks.iter().enumerate() {
		let mut extent = 0.0;
		let mut content = false;
		let mut used = false;
		for vertex in vertices {
			let vertex = &placement.vertices[*vertex];
			match vertex.kind {
				VertexKind::Node(_, role) => {
					used = true;
					content |= role.is_content();
				}
				VertexKind::Dummy { label: true } => used = true,
				VertexKind::Dummy { label: false } => {}
			}
			extent = f64::max(extent, vertex.along);
		}
		if used {
			layer_of_rank[rank] = Some(layers.len());
			layers.push(Layer { extent, content, top: 0.0 });
		}
	}
	let layer_count = layers.len();
	let vertex_layer = |vertex: usize| -> Option<usize> {
		placement.vertices.get(vertex).and_then(|v| layer_of_rank.get(v.rank).copied().flatten())
	};

	// stations of the trunks on layers; dummies on ranks without a layer drop out, the edges may
	// turn in the gap around them
	let station = |stop: &Stop| -> Option<Station> {
		Some(Station {
			vertex: stop.vertex,
			layer: vertex_layer(stop.vertex)?,
			x: placement.vertices.get(stop.vertex)?.x + stop.offset,
		})
	};
	let mut trunks: Vec<Vec<Station>> = Vec::with_capacity(placement.bundles.len());
	// the number of trunk stations up to each trunk dummy
	let mut stations_upto: Vec<Vec<usize>> = Vec::with_capacity(placement.bundles.len());
	for bundle in &placement.bundles {
		let mut list: Vec<Station> = station(&bundle.source).into_iter().collect();
		let mut upto = Vec::with_capacity(bundle.trunk.len());
		for stop in &bundle.trunk {
			list.extend(station(stop));
			upto.push(list.len());
		}
		trunks.push(list);
		stations_upto.push(upto);
	}
	let mut bundle_values = vec![0u32; placement.bundles.len()];
	// a routable forward edge: its trunk stations (count) and its target station
	let mut branches: Vec<Option<(usize, usize, Station)>> = vec![None; edges.len()];
	for (index, chain) in placement.chains.iter().enumerate() {
		let Some(chain) = chain else { continue };
		let Some(trunk) = trunks.get(chain.bundle) else { continue };
		if trunk.is_empty() {
			continue;
		}
		let count = match chain.depth {
			0 => 1,
			depth => stations_upto[chain.bundle].get(depth - 1).copied().unwrap_or(1),
		};
		if let Some(target) = station(&chain.target) {
			branches[index] = Some((chain.bundle, count, target));
			bundle_values[chain.bundle] = edges[index].value;
		}
	}

	// back-edges: everything that is no forward edge, in channels right of the content
	let content_right =
		placement.vertices.iter().map(|vertex| vertex.x + vertex.across / 2.0).fold(0.0, f64::max);
	let node_x = |node: usize, offset: f64| -> Option<(f64, usize)> {
		let vertex = *placement.node_vertices.get(node)?;
		Some((placement.vertices[vertex].x + offset, vertex_layer(vertex)?))
	};
	let mut backs: Vec<Back> = Vec::new();
	for (index, edge) in edges.iter().enumerate() {
		if branches[index].is_some() {
			continue;
		}
		let Some((source_x, source_layer)) = node_x(edge.from, edge.from_offset) else { continue };
		let target = match edge.to {
			Some(to) => match node_x(to, edge.to_offset) {
				Some(target) => Some(target),
				None => continue,
			},
			None => None,
		};
		backs.push(Back { edge: index, source_x, source_layer, target, channel: 0.0 });
	}
	// shorter back-edges run in the inner channels
	let span = |back: &Back| {
		(back.source_layer + 1).saturating_sub(back.target.map_or(0, |(_, layer)| layer))
	};
	sort_by_key(&mut backs, |back| (span(back), back.edge));
	for (order, back) in backs.iter_mut().enumerate() {
		back.channel = content_right + BACK_EDGE_SPACING * (order + 1) as f64;
	}
	slide_ports(placement, edges, &mut trunks, &mut branches, &backs);

	// the runs of every gap; gap `i` is above layer `i`, gap `layer_count` below the last one
	let mut gaps: Vec<Vec<Group>> = vec![Vec::new(); layer_count + 1];
	let add = |gaps: &mut Vec<Vec<Group>>,
	           gap: usize,
	           key: Option<(u32, f64)>,
	           tops: &[f64],
	           bottoms: &[f64],
	           run: Run| {
		let Some(groups) = gaps.get_mut(gap) else { return };
		if let Some((value, x)) = key
			&& let Some(group) = groups.iter_mut().find(|group| {
				group.key.is_some_and(|(v, gx)| v == value && (gx - x).abs() <= EPSILON)
			}) {
			group.tops.extend_from_slice(tops);
			group.bottoms.extend_from_slice(bottoms);
			group.runs.push(run);
			return;
		}
		groups.push(Group { key, tops: tops.to_vec(), bottoms: bottoms.to_vec(), runs: vec![run] });
	};
	let jog = |gaps: &mut Vec<Vec<Group>>, value: u32, upper: Station, lower: Station, run: Run| {
		if (upper.x - lower.x).abs() > EPSILON {
			add(gaps, upper.layer + 1, Some((value, upper.x)), &[upper.x], &[lower.x], run);
		}
	};
	for (bundle, list) in trunks.iter().enumerate() {
		for (stop, pair) in list.windows(2).enumerate() {
			jog(&mut gaps, bundle_values[bundle], pair[0], pair[1], Run::Trunk { bundle, stop });
		}
	}
	for (index, branch) in branches.iter().enumerate() {
		let Some((bundle, count, target)) = *branch else { continue };
		let Some(&last) = trunks[bundle].get(count - 1) else { continue };
		jog(&mut gaps, bundle_values[bundle], last, target, Run::Branch(index));
	}
	for back in &backs {
		let value = edges[back.edge].value;
		add(
			&mut gaps,
			back.source_layer + 1,
			Some((value, back.source_x)),
			&[back.source_x, back.channel],
			&[],
			Run::BackSource(back.edge),
		);
		if let Some((target_x, target_layer)) = back.target {
			add(
				&mut gaps,
				target_layer,
				None,
				&[],
				&[back.channel, target_x],
				Run::BackTarget(back.edge),
			);
		}
	}

	// tracks and gap sizes, then the layers stacked
	let mut tracks: BTreeMap<Run, (usize, usize)> = BTreeMap::new();
	let mut gap_sizes = vec![0.0; layer_count + 1];
	let mut track_counts = vec![0usize; layer_count + 1];
	for (gap, groups) in gaps.into_iter().enumerate() {
		let assigned = assign_tracks(groups);
		let count = assigned.iter().map(|(_, track)| track + 1).max().unwrap_or(0);
		for (group, track) in assigned {
			for run in group.runs {
				tracks.insert(run, (gap, track));
			}
		}
		let needed = if count > 0 { (count + 1) as f64 * TRACK_SPACING } else { 0.0 };
		let minimum = if gap == 0 || gap == layer_count {
			0.0
		} else if layers[gap - 1].content && layers[gap].content {
			LAYER_SPACING
		} else {
			LABEL_LAYER_SPACING
		};
		gap_sizes[gap] = needed.max(minimum);
		track_counts[gap] = count;
	}
	let mut y = 0.0;
	for (index, layer) in layers.iter_mut().enumerate() {
		y += gap_sizes[index];
		layer.top = y;
		y += layer.extent;
	}
	let track_y = |gap: usize, track: usize| -> f64 {
		let top = if gap == 0 { 0.0 } else { layers[gap - 1].bottom() };
		let count = track_counts[gap];
		let used = count.saturating_sub(1) as f64 * TRACK_SPACING;
		top + (gap_sizes[gap] - used) / 2.0 + track as f64 * TRACK_SPACING
	};

	// boxes of the vertices
	let vertex_rect = |vertex: usize| -> Rect {
		let v = &placement.vertices[vertex];
		let center = vertex_layer(vertex).map_or(0.0, |layer| layers[layer].center());
		Rect::centered(v.x, center, v.across, v.along)
	};
	let node_rects: Vec<Rect> = placement.node_vertices.iter().map(|v| vertex_rect(*v)).collect();
	let mut bounds: Option<Rect> = None;
	let mut extend = |rect: Rect| bounds = Some(bounds.map_or(rect, |bounds| bounds.union(&rect)));
	for rect in &node_rects {
		extend(*rect);
	}
	let role = |vertex: usize| match placement.vertices.get(vertex).map(|v| v.kind) {
		Some(VertexKind::Node(_, role)) => Some(role),
		_ => None,
	};

	// the routes
	// the points of each trunk, and how many of them lead to each trunk station
	let mut trunk_points: Vec<(Vec<Point>, Vec<usize>)> = Vec::with_capacity(trunks.len());
	for (bundle, list) in trunks.iter().enumerate() {
		let Some(first) = list.first() else {
			trunk_points.push((Vec::new(), Vec::new()));
			continue;
		};
		let start = vertex_rect(first.vertex);
		let start_y =
			if role(first.vertex) == Some(Role::Entry) { start.y } else { start.bottom() };
		let mut points = vec![Point::new(first.x, start_y)];
		let mut upto = vec![1];
		for (stop, pair) in list.windows(2).enumerate() {
			if let Some(&(gap, track)) = tracks.get(&Run::Trunk { bundle, stop }) {
				let y = track_y(gap, track);
				points.push(Point::new(pair[0].x, y));
				points.push(Point::new(pair[1].x, y));
			}
			upto.push(points.len());
		}
		trunk_points.push((points, upto));
	}
	let mut routes = vec![Vec::new(); edges.len()];
	for (index, branch) in branches.iter().enumerate() {
		let Some((bundle, count, target)) = *branch else { continue };
		let (points, upto) = &trunk_points[bundle];
		let (Some(&used), Some(&last)) = (upto.get(count - 1), trunks[bundle].get(count - 1))
		else {
			continue;
		};
		let mut route: Vec<Point> = points[..used].to_vec();
		if let Some(&(gap, track)) = tracks.get(&Run::Branch(index)) {
			let y = track_y(gap, track);
			route.push(Point::new(last.x, y));
			route.push(Point::new(target.x, y));
		}
		let end = vertex_rect(target.vertex);
		let end_y = if role(target.vertex) == Some(Role::Exit) { end.bottom() } else { end.y };
		route.push(Point::new(target.x, end_y));
		routes[index] = simplify(route);
	}
	let top = layers.first().map_or(0.0, |layer| layer.top);
	for back in &backs {
		let Some(&source_vertex) = placement.node_vertices.get(edges[back.edge].from) else {
			continue;
		};
		let Some(&(gap, track)) = tracks.get(&Run::BackSource(back.edge)) else { continue };
		let source_track = track_y(gap, track);
		let mut points = vec![
			Point::new(back.source_x, vertex_rect(source_vertex).bottom()),
			Point::new(back.source_x, source_track),
			Point::new(back.channel, source_track),
		];
		match (back.target, edges[back.edge].to) {
			(Some((target_x, _)), Some(to)) => {
				let Some(&(gap, track)) = tracks.get(&Run::BackTarget(back.edge)) else { continue };
				let Some(&target_vertex) = placement.node_vertices.get(to) else { continue };
				let target_track = track_y(gap, track);
				points.push(Point::new(back.channel, target_track));
				points.push(Point::new(target_x, target_track));
				points.push(Point::new(target_x, vertex_rect(target_vertex).y));
			}
			_ => points.push(Point::new(back.channel, top)),
		}
		routes[back.edge] = simplify(points);
	}
	for point in routes.iter().flatten() {
		extend(Rect::new(point.x, point.y, 0.0, 0.0));
	}

	// labels: the text right of the line through the label vertex
	let mut labels = vec![None; edges.len()];
	for (index, vertex) in placement.label_vertices.iter().enumerate() {
		let Some(vertex) = *vertex else { continue };
		if branches.get(index).is_none_or(Option::is_none) {
			continue;
		}
		let rect = vertex_rect(vertex);
		let text = Rect::new(
			rect.x + EDGE_LABEL_GAP,
			rect.y,
			(rect.width - EDGE_LABEL_GAP).max(0.0),
			rect.height,
		);
		extend(text);
		labels[index] = Some(text);
	}
	LevelLayout { nodes: node_rects, routes, labels, bounds: bounds.unwrap_or_default() }
}

/// A port on the bottom (sources) or top (targets) side of a vertex.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Port {
	/// The source of a bundle: the first station of its trunk.
	Source(usize),
	/// The target of a forward edge.
	Target(usize),
	BackSource(usize),
	BackTarget(usize),
}

/// The ports of every vertex: bottom side, top side.
type SidePorts = (Vec<Vec<Port>>, Vec<Vec<Port>>);

/// Slides the ports of nodes along their side onto the line of the run they connect to, so that
/// a jog smaller than the node draws as a straight line from a port off the center. A port moves
/// only if all its runs continue on one line, it stays clear of the corners and keeps its order
/// and distance to the other ports of its side; a port shared by several runs stays.
fn slide_ports(
	placement: &Placement,
	edges: &[LevelEdge],
	trunks: &mut [Vec<Station>],
	branches: &mut [Option<(usize, usize, Station)>],
	backs: &[Back],
) {
	let count = placement.vertices.len();
	let (mut bottom, mut top): SidePorts = (vec![Vec::new(); count], vec![Vec::new(); count]);
	let mut direct: Vec<Vec<usize>> = vec![Vec::new(); trunks.len()];
	for (bundle, list) in trunks.iter().enumerate() {
		if let Some(first) = list.first() {
			bottom[first.vertex].push(Port::Source(bundle));
		}
	}
	for (edge, branch) in branches.iter().enumerate() {
		let Some((bundle, stations, target)) = branch else { continue };
		top[target.vertex].push(Port::Target(edge));
		if *stations == 1 {
			direct[*bundle].push(edge);
		}
	}
	for (index, back) in backs.iter().enumerate() {
		let edge = &edges[back.edge];
		if let Some(&vertex) = placement.node_vertices.get(edge.from) {
			bottom[vertex].push(Port::BackSource(index));
		}
		if let Some(&vertex) = edge.to.and_then(|to| placement.node_vertices.get(to)) {
			top[vertex].push(Port::BackTarget(index));
		}
	}
	let position = |trunks: &[Vec<Station>],
	                branches: &[Option<(usize, usize, Station)>],
	                port: Port|
	 -> Option<f64> {
		match port {
			Port::Source(bundle) => trunks.get(bundle)?.first().map(|station| station.x),
			Port::Target(edge) => branches.get(edge)?.map(|(_, _, target)| target.x),
			Port::BackSource(index) => backs.get(index).map(|back| back.source_x),
			Port::BackTarget(index) => backs.get(index)?.target.map(|(x, _)| x),
		}
	};
	let movable = |vertex: usize| {
		placement.vertices.get(vertex).is_some_and(|v| {
			!v.fixed_ports && matches!(v.kind, VertexKind::Node(_, role) if role.is_content())
		})
	};
	let has_room = |trunks: &[Vec<Station>],
	                branches: &[Option<(usize, usize, Station)>],
	                vertex: usize,
	                side: &[Port],
	                own: Port,
	                current: f64,
	                wanted: f64|
	 -> bool {
		let center = placement.vertices[vertex].x;
		let reach = placement.vertices[vertex].across / 2.0 - PORT_INSET;
		if (wanted - center).abs() > reach {
			return false;
		}
		side.iter().filter(|port| **port != own).all(|port| {
			let Some(other) = position(trunks, branches, *port) else { return true };
			let before = other - current;
			let after = other - wanted;
			before.abs() > EPSILON
				&& before.signum() == after.signum()
				&& after.abs() >= PORT_GAP.min(before.abs()) - EPSILON
		})
	};
	// sources: onto the next station of the trunk and the targets of the direct branches
	for bundle in 0..trunks.len() {
		let Some(&first) = trunks[bundle].first() else { continue };
		if !movable(first.vertex) {
			continue;
		}
		let mut next = trunks[bundle].get(1).map(|station| station.x).into_iter().chain(
			direct[bundle].iter().filter_map(|edge| branches[*edge].map(|(_, _, target)| target.x)),
		);
		let Some(wanted) = next.next() else { continue };
		if (wanted - first.x).abs() <= EPSILON || next.any(|x| (x - wanted).abs() > EPSILON) {
			continue;
		}
		let side = &bottom[first.vertex];
		if has_room(trunks, branches, first.vertex, side, Port::Source(bundle), first.x, wanted) {
			trunks[bundle][0].x = wanted;
		}
	}
	// targets: onto the station they branch off at
	for edge in 0..branches.len() {
		let Some((bundle, stations, target)) = branches[edge] else { continue };
		let Some(wanted) = trunks[bundle].get(stations - 1).map(|station| station.x) else {
			continue;
		};
		if !movable(target.vertex) || (wanted - target.x).abs() <= EPSILON {
			continue;
		}
		let side = &top[target.vertex];
		if has_room(trunks, branches, target.vertex, side, Port::Target(edge), target.x, wanted)
			&& let Some((_, _, target)) = &mut branches[edge]
		{
			target.x = wanted;
		}
	}
}

/// Orders the groups of a gap into tracks, the top track is 0: groups whose runs overlap get
/// different tracks, in the order with the fewest crossings found.
fn assign_tracks(mut groups: Vec<Group>) -> Vec<(Group, usize)> {
	sort_by(&mut groups, |a, b| a.order_key().total_cmp(&b.order_key()).then(a.runs.cmp(&b.runs)));
	for _ in 0..groups.len().min(SWAP_ROUNDS) {
		let mut changed = false;
		for position in 1..groups.len() {
			let (above, below) = (&groups[position - 1], &groups[position]);
			if above.overlaps(below) && below.cost_above(above) < above.cost_above(below) {
				groups.swap(position - 1, position);
				changed = true;
			}
		}
		if !changed {
			break;
		}
	}
	let mut assigned: Vec<(Group, usize)> = Vec::with_capacity(groups.len());
	for group in groups {
		let track = assigned
			.iter()
			.filter(|(other, _)| other.overlaps(&group))
			.map(|(_, track)| track + 1)
			.max()
			.unwrap_or(0);
		assigned.push((group, track));
	}
	assigned
}

/// Drops repeated points and the middle of three points on one line.
pub(crate) fn simplify(points: Vec<Point>) -> Vec<Point> {
	let mut result: Vec<Point> = Vec::with_capacity(points.len());
	for point in points {
		if result.last().is_some_and(|last| {
			(last.x - point.x).abs() <= EPSILON && (last.y - point.y).abs() <= EPSILON
		}) {
			continue;
		}
		if result.len() >= 2 {
			let (a, b) = (result[result.len() - 2], result[result.len() - 1]);
			let vertical = (a.x - b.x).abs() <= EPSILON && (b.x - point.x).abs() <= EPSILON;
			let horizontal = (a.y - b.y).abs() <= EPSILON && (b.y - point.y).abs() <= EPSILON;
			// only when the middle point lies between the others: a line doubling back keeps it
			let between = if vertical {
				(b.y - a.y) * (point.y - b.y) >= 0.0
			} else {
				(b.x - a.x) * (point.x - b.x) >= 0.0
			};
			if (vertical || horizontal) && between {
				result.pop();
			}
		}
		result.push(point);
	}
	result
}

#[cfg(test)]
mod tests {
	use super::super::level::{LevelEdge, LevelNode, Role, place};
	use super::*;

	fn node(across: f64) -> LevelNode {
		LevelNode { across, along: 20.0, role: Role::Normal, fixed_ports: false }
	}

	fn edge(from: usize, to: usize, value: u32) -> LevelEdge {
		LevelEdge {
			from,
			from_offset: 0.0,
			to: Some(to),
			to_offset: 0.0,
			label: None,
			back: false,
			value,
		}
	}

	fn layout(nodes: &[LevelNode], edges: &[LevelEdge]) -> LevelLayout {
		route(edges, &place(nodes, edges))
	}

	fn is_orthogonal(points: &[Point]) -> bool {
		points
			.windows(2)
			.all(|p| (p[0].x - p[1].x).abs() <= EPSILON || (p[0].y - p[1].y).abs() <= EPSILON)
	}

	#[test]
	fn a_chain_is_straight_and_ends_on_borders() {
		let nodes = [node(40.0), node(40.0)];
		let result = layout(&nodes, &[edge(0, 1, 0)]);
		let route = &result.routes[0];
		assert_eq!(route.len(), 2);
		assert_eq!(route[0].y, result.nodes[0].bottom());
		assert_eq!(route[1].y, result.nodes[1].y);
		assert!(result.nodes[1].y - result.nodes[0].bottom() >= LAYER_SPACING);
	}

	#[test]
	fn fan_out_shares_a_track() {
		let nodes = [node(40.0), node(40.0), node(40.0), node(40.0)];
		let result = layout(&nodes, &[edge(0, 1, 7), edge(0, 2, 7), edge(0, 3, 7)]);
		let track_ys: Vec<f64> =
			result.routes.iter().filter(|route| route.len() == 4).map(|route| route[1].y).collect();
		assert!(!track_ys.is_empty());
		assert!(track_ys.windows(2).all(|pair| pair[0] == pair[1]), "{track_ys:?}");
		assert!(result.routes.iter().all(|route| is_orthogonal(route)));
	}

	#[test]
	fn back_edges_run_right_of_the_content() {
		let nodes = [node(40.0), node(40.0)];
		let mut back = edge(1, 0, 1);
		back.back = true;
		let result = layout(&nodes, &[edge(0, 1, 0), back]);
		let route = &result.routes[1];
		assert_eq!(route.len(), 6, "{route:?}");
		assert!(is_orthogonal(route));
		let right = result.nodes[0].right().max(result.nodes[1].right());
		assert!(route[2].x > right);
		assert_eq!(route[0].y, result.nodes[1].bottom());
		assert_eq!(route[5].y, result.nodes[0].y);
		// self loops too
		let mut own = edge(0, 0, 0);
		own.back = true;
		let result = layout(&nodes[..1], &[own]);
		assert_eq!(result.routes[0].len(), 6);
	}

	#[test]
	fn edges_to_the_top_border_end_at_the_first_layer() {
		let nodes = [LevelNode { role: Role::Header, ..node(30.0) }, node(40.0)];
		let border = LevelEdge { to: None, back: true, ..edge(1, 0, 0) };
		let result = layout(&nodes, &[border]);
		let route = &result.routes[0];
		assert_eq!(route.last().unwrap().y, result.nodes[0].y);
	}

	#[test]
	fn simplify_drops_collinear_points() {
		let points = vec![
			Point::new(0.0, 0.0),
			Point::new(0.0, 5.0),
			Point::new(0.0, 10.0),
			Point::new(0.0, 10.0),
			Point::new(5.0, 10.0),
		];
		assert_eq!(
			simplify(points),
			[Point::new(0.0, 0.0), Point::new(0.0, 10.0), Point::new(5.0, 10.0)]
		);
		let back = vec![Point::new(0.0, 0.0), Point::new(0.0, 10.0), Point::new(0.0, 5.0)];
		assert_eq!(simplify(back.clone()), back);
	}

	#[test]
	fn ports_slide_onto_a_slightly_offset_line() {
		let nodes = [node(40.0), node(40.0)];
		let edges = [edge(0, 1, 0)];
		let mut placement = place(&nodes, &edges);
		placement.vertices[placement.node_vertices[1]].x += 3.0;
		let result = route(&edges, &placement);
		let route = &result.routes[0];
		assert_eq!(route.len(), 2, "{route:?}");
		// one of the ports moved off its center, within its node
		assert!(result.nodes.iter().any(|rect| (rect.center_x() - route[0].x).abs() > 1.0));
		assert!(result.nodes.iter().all(|rect| rect.x < route[0].x && route[0].x < rect.right()));
		// too far for the node: a jog
		placement.vertices[placement.node_vertices[1]].x += 30.0;
		assert_eq!(route_of(&edges, &placement).len(), 4);
	}

	#[test]
	fn container_ports_do_not_slide() {
		let nodes = [node(40.0), LevelNode { fixed_ports: true, ..node(40.0) }];
		let edges = [edge(0, 1, 0)];
		let mut placement = place(&nodes, &edges);
		placement.vertices[placement.node_vertices[0]].x += 3.0;
		let route = route_of(&edges, &placement);
		// the source slides onto the container port, which stays at its center
		assert_eq!(route.len(), 2, "{route:?}");
		let target = placement.vertices[placement.node_vertices[1]].x;
		assert!((route[1].x - target).abs() <= EPSILON, "{route:?}");
	}

	fn route_of(edges: &[LevelEdge], placement: &Placement) -> Vec<Point> {
		route(edges, placement).routes.swap_remove(0)
	}
}
