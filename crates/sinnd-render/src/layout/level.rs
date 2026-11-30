//! The layered layout of one level: the items directly inside one container (or the top level),
//! with containers already laid out as boxes. It works in the layout frame, where the layers run
//! from top to bottom (`across` is x, `along` is y): cycle removal, layering (longest path, with
//! sources moved down to their first consumer), dummy vertices for long edges and edge labels,
//! crossing reduction (barycenter sweeps, the best order kept) and coordinate assignment
//! (weighted placement towards the neighbors, solved exactly per layer as an isotonic
//! regression, then straightened paths and aligned nearly vertical segments).
//! [`super::route`] then stacks the layers and routes the edges.

use crate::theme::{EDGE_LABEL_GAP, EDGE_SPACING, NODE_SPACING};
use sinnd::sort::{sort_by, sort_by_key};

/// What a node of a level is; the role decides its layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Role {
	Normal,
	/// A model input: in the first layer.
	Source,
	/// A model output: in the last layer.
	Sink,
	/// Where a value enters the container: on the top border.
	Entry,
	/// Where a value leaves the container: on the bottom border.
	Exit,
	/// The header of the container: first in the top layer.
	Header,
}

impl Role {
	/// Border ports pass edges through: they keep small gaps to their neighbors.
	fn is_compact(self) -> bool {
		matches!(self, Role::Entry | Role::Exit)
	}

	fn is_top(self) -> bool {
		matches!(self, Role::Entry | Role::Header)
	}

	fn is_bottom(self) -> bool {
		matches!(self, Role::Exit | Role::Sink)
	}

	/// A real node, which needs layer spacing to its neighbors.
	pub(crate) fn is_content(self) -> bool {
		matches!(self, Role::Normal | Role::Source | Role::Sink)
	}
}

/// A node of a level.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LevelNode {
	pub across: f64,
	pub along: f64,
	pub role: Role,
	/// The ports are given by the content (an expanded container): the router may not move them.
	pub fixed_ports: bool,
}

/// An edge of a level, from the bottom side of a node to the top side of a node.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct LevelEdge {
	pub from: usize,
	/// The position of the port on the bottom side, from the center.
	pub from_offset: f64,
	/// `None`: the top border of the level (the condition of a `while`).
	pub to: Option<usize>,
	pub to_offset: f64,
	/// The size of the edge label in the layout frame.
	pub label: Option<(f64, f64)>,
	/// A loop back-edge.
	pub back: bool,
	/// Edges of the same value share their runs.
	pub value: u32,
}

/// A vertex: a node or a dummy on a layer between the ends of a long edge.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Vertex {
	pub across: f64,
	pub along: f64,
	pub rank: usize,
	pub kind: VertexKind,
	/// Position of the center across the layers.
	pub x: f64,
	/// See [`LevelNode::fixed_ports`]; dummies have no ports.
	pub fixed_ports: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VertexKind {
	Node(usize, Role),
	/// A dummy; `label` for the one carrying the label of its edge, whose line runs along its
	/// left side.
	Dummy {
		label: bool,
	},
}

impl Vertex {
	fn is_compact(&self) -> bool {
		match self.kind {
			VertexKind::Node(_, role) => role.is_compact(),
			VertexKind::Dummy { .. } => true,
		}
	}

	fn is_dummy(&self) -> bool {
		matches!(self.kind, VertexKind::Dummy { .. })
	}
}

/// A vertex of an edge with the position of the edge relative to its center.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Stop {
	pub vertex: usize,
	pub offset: f64,
}

/// The result of layering, ordering and coordinate assignment.
#[derive(Debug, Clone)]
pub(crate) struct Placement {
	pub vertices: Vec<Vertex>,
	/// The vertex of each node.
	pub node_vertices: Vec<usize>,
	/// The vertices of each layer, in order.
	pub ranks: Vec<Vec<usize>>,
	/// The bundles of the forward edges.
	pub bundles: Vec<Bundle>,
	/// The bundle of each forward edge; `None` for back-edges.
	pub chains: Vec<Option<Chain>>,
	/// The label vertex of each edge.
	pub label_vertices: Vec<Option<usize>>,
}

/// The forward edges of one value from one port share a trunk: one dummy per layer down to the
/// deepest target, so a value that fans out to many consumers costs one dummy per layer.
#[derive(Debug, Clone)]
pub(crate) struct Bundle {
	pub source: Stop,
	/// Dummies on the layers below the source.
	pub trunk: Vec<Stop>,
}

/// A forward edge: it follows the trunk of its bundle for `depth` dummies and branches off to
/// its target.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Chain {
	pub bundle: usize,
	pub depth: usize,
	pub target: Stop,
}

impl Placement {
	/// The stop the edge branches off at: the last trunk dummy it follows, or the source.
	pub(crate) fn branch_stop(&self, chain: &Chain) -> Option<Stop> {
		let bundle = self.bundles.get(chain.bundle)?;
		match chain.depth {
			0 => Some(bundle.source),
			depth => bundle.trunk.get(depth - 1).copied(),
		}
	}
}

/// Sweeps of the crossing reduction, and how many may pass without improvement.
const MAX_SWEEPS: usize = 24;
const STALE_SWEEPS: usize = 4;
/// Rounds of coordinate assignment.
const PLACEMENT_ROUNDS: usize = 24;
/// The weight of a node without neighbors on the side a round looks at: it stays roughly where
/// it is.
const IDLE_WEIGHT: f64 = 0.01;
/// Segments whose ends differ less than this are vertical.
const STRAIGHT: f64 = 1e-6;
/// Alignment moves a vertex less than this.
const ALIGN_DISTANCE: f64 = NODE_SPACING;
/// Alignment may take this much of the spacing between neighbors in a layer: invisible, but it
/// removes the sub-pixel jogs left by the placement.
const SNAP_DISTANCE: f64 = 0.5;
/// Rounds of alignment over all segments.
const ALIGN_ROUNDS: usize = 4;
/// Alignment moves at most this many vertices joined by vertical segments together.
const ALIGN_UNIT_LIMIT: usize = 64;

/// Layers, orders and places the nodes and edges of a level.
pub(crate) fn place(nodes: &[LevelNode], edges: &[LevelEdge]) -> Placement {
	let forward = forward_edges(nodes, edges);
	let ranks = assign_ranks(nodes, edges, &forward);
	let mut placement = build_vertices(nodes, edges, &forward, &ranks);
	order(&mut placement);
	assign_coordinates(&mut placement);
	placement
}

/// The edges that take part in layering: not back-edges, not self loops, not closing a cycle
/// (found by a depth-first search in node order) and not leaving a border port in the wrong
/// direction.
fn forward_edges(nodes: &[LevelNode], edges: &[LevelEdge]) -> Vec<bool> {
	let mut forward: Vec<bool> = edges
		.iter()
		.map(|edge| {
			let Some(to) = edge.to else { return false };
			let (Some(source), Some(target)) = (nodes.get(edge.from), nodes.get(to)) else {
				return false;
			};
			!edge.back
				&& edge.from != to
				&& !target.role.is_top()
				&& !matches!(source.role, Role::Exit | Role::Header)
		})
		.collect();
	let mut outgoing: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];
	for (index, edge) in edges.iter().enumerate() {
		if forward[index] {
			outgoing[edge.from].push(index);
		}
	}
	// 0: unvisited, 1: on the stack, 2: done
	let mut state = vec![0u8; nodes.len()];
	for start in 0..nodes.len() {
		if state[start] != 0 {
			continue;
		}
		state[start] = 1;
		let mut stack: Vec<(usize, usize)> = vec![(start, 0)];
		while let Some(top) = stack.last_mut() {
			let (node, next) = *top;
			top.1 += 1;
			let Some(&edge) = outgoing[node].get(next) else {
				state[node] = 2;
				stack.pop();
				continue;
			};
			let Some(target) = edges[edge].to else { continue };
			match state[target] {
				0 => {
					state[target] = 1;
					stack.push((target, 0));
				}
				1 => forward[edge] = false,
				_ => {}
			}
		}
	}
	forward
}

/// Layers of the nodes: longest path from the sources with two layers per edge (the layer in
/// between holds the edge label); sources move down to just above their first consumer; inputs
/// stay at the top, outputs and exits go to the bottom.
fn assign_ranks(nodes: &[LevelNode], edges: &[LevelEdge], forward: &[bool]) -> Vec<usize> {
	let mut incoming = vec![0usize; nodes.len()];
	let mut outgoing: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];
	let mut predecessors = vec![0usize; nodes.len()];
	for (index, edge) in edges.iter().enumerate() {
		if let (true, Some(to)) = (forward[index], edge.to) {
			incoming[to] += 1;
			predecessors[to] += 1;
			outgoing[edge.from].push(index);
		}
	}
	let has_top = nodes.iter().any(|node| node.role.is_top());
	let base = if has_top { 2 } else { 0 };
	let mut rank: Vec<usize> =
		nodes.iter().map(|node| if node.role.is_top() { 0 } else { base }).collect();
	// Kahn's algorithm in node order
	let mut topological = Vec::with_capacity(nodes.len());
	let mut queue: std::collections::VecDeque<usize> =
		(0..nodes.len()).filter(|node| incoming[*node] == 0).collect();
	while let Some(node) = queue.pop_front() {
		topological.push(node);
		for &edge in &outgoing[node] {
			let Some(to) = edges[edge].to else { continue };
			rank[to] = rank[to].max(rank[node] + 2);
			incoming[to] -= 1;
			if incoming[to] == 0 {
				queue.push_back(to);
			}
		}
	}
	for &node in topological.iter().rev() {
		if nodes[node].role != Role::Normal || predecessors[node] != 0 {
			continue;
		}
		let first_consumer =
			outgoing[node].iter().filter_map(|edge| edges[*edge].to).map(|to| rank[to]).min();
		if let Some(first) = first_consumer {
			rank[node] = rank[node].max(first.saturating_sub(2));
		}
	}
	let deepest = nodes
		.iter()
		.zip(&rank)
		.filter(|(node, _)| !node.role.is_bottom() && !node.role.is_top())
		.map(|(_, rank)| *rank)
		.max();
	let bottom = deepest.map_or(base, |deepest| deepest + 2);
	for (node, rank) in nodes.iter().zip(rank.iter_mut()) {
		if node.role.is_bottom() {
			*rank = (*rank).max(bottom);
		}
	}
	rank
}

/// The vertices of the nodes and the dummies of the forward edges, bundled by value and port. A
/// forward edge that does not span at least two layers (after outputs moved down) is routed like
/// a back-edge.
fn build_vertices(
	nodes: &[LevelNode],
	edges: &[LevelEdge],
	forward: &[bool],
	ranks: &[usize],
) -> Placement {
	let mut vertices: Vec<Vertex> = nodes
		.iter()
		.enumerate()
		.map(|(index, node)| Vertex {
			across: node.across.max(0.0),
			along: node.along.max(0.0),
			rank: ranks[index],
			kind: VertexKind::Node(index, node.role),
			x: 0.0,
			fixed_ports: node.fixed_ports,
		})
		.collect();
	let node_vertices: Vec<usize> = (0..nodes.len()).collect();
	// the edges of each bundle: source node, port offset (bits) and value
	let mut groups: std::collections::BTreeMap<(usize, u64, u32), Vec<usize>> = Default::default();
	let mut chains: Vec<Option<Chain>> = vec![None; edges.len()];
	for (index, edge) in edges.iter().enumerate() {
		if let (true, Some(to)) = (forward[index], edge.to)
			&& ranks[to] >= ranks[edge.from] + 2
		{
			groups
				.entry((edge.from, edge.from_offset.to_bits(), edge.value))
				.or_default()
				.push(index);
		}
	}
	let mut bundles = Vec::with_capacity(groups.len());
	let mut label_vertices = vec![None; edges.len()];
	// bundles in the order of their first edge
	let mut groups: Vec<Vec<usize>> = groups.into_values().collect();
	sort_by_key(&mut groups, |members| members[0]);
	for members in groups {
		let first = &edges[members[0]];
		let source_rank = ranks[first.from];
		let deepest = members.iter().filter_map(|edge| edges[*edge].to).map(|to| ranks[to]).max();
		let Some(deepest) = deepest else { continue };
		let labelled = members.iter().copied().find(|edge| edges[*edge].label.is_some());
		let mut trunk = Vec::with_capacity(deepest - source_rank - 1);
		for rank in source_rank + 1..deepest {
			let vertex = vertices.len();
			let label = rank == source_rank + 1 && labelled.is_some();
			let (across, along) = match labelled.and_then(|edge| edges[edge].label) {
				Some((across, along)) if label => (across + EDGE_LABEL_GAP, along),
				_ => (0.0, 0.0),
			};
			vertices.push(Vertex {
				across,
				along,
				rank,
				kind: VertexKind::Dummy { label },
				x: 0.0,
				fixed_ports: true,
			});
			if label && let Some(edge) = labelled {
				label_vertices[edge] = Some(vertex);
			}
			trunk.push(Stop { vertex, offset: -across / 2.0 });
		}
		let bundle = bundles.len();
		bundles
			.push(Bundle { source: Stop { vertex: first.from, offset: first.from_offset }, trunk });
		for edge in members {
			let Some(to) = edges[edge].to else { continue };
			chains[edge] = Some(Chain {
				bundle,
				depth: ranks[to] - source_rank - 1,
				target: Stop { vertex: to, offset: edges[edge].to_offset },
			});
		}
	}
	let rank_count = vertices.iter().map(|vertex| vertex.rank + 1).max().unwrap_or(0);
	Placement {
		vertices,
		node_vertices,
		ranks: vec![Vec::new(); rank_count],
		bundles,
		chains,
		label_vertices,
	}
}

/// A segment of an edge between neighboring layers, as the ordering and placement see it.
#[derive(Debug, Clone, Copy)]
struct Segment {
	upper: usize,
	upper_offset: f64,
	lower: usize,
	lower_offset: f64,
}

/// The segments of the trunks and the branches; branches to the same target port are one.
fn segments(placement: &Placement) -> Vec<Segment> {
	let segment = |upper: Stop, lower: Stop| Segment {
		upper: upper.vertex,
		upper_offset: upper.offset,
		lower: lower.vertex,
		lower_offset: lower.offset,
	};
	let mut result = Vec::new();
	for bundle in &placement.bundles {
		let mut previous = bundle.source;
		for stop in &bundle.trunk {
			result.push(segment(previous, *stop));
			previous = *stop;
		}
	}
	let mut branches = std::collections::BTreeSet::new();
	for chain in placement.chains.iter().flatten() {
		let Some(branch) = placement.branch_stop(chain) else { continue };
		if branches.insert((branch.vertex, chain.target.vertex, chain.target.offset.to_bits())) {
			result.push(segment(branch, chain.target));
		}
	}
	result
}

/// The neighbors of every vertex above and below it: vertex, own port offset, their port
/// offset.
type Neighbors = Vec<Vec<(usize, f64, f64)>>;

fn neighbors(placement: &Placement, segments: &[Segment]) -> (Neighbors, Neighbors) {
	let count = placement.vertices.len();
	let mut above: Neighbors = vec![Vec::new(); count];
	let mut below: Neighbors = vec![Vec::new(); count];
	for segment in segments {
		above[segment.lower].push((segment.upper, segment.lower_offset, segment.upper_offset));
		below[segment.upper].push((segment.lower, segment.upper_offset, segment.lower_offset));
	}
	(above, below)
}

/// The position of a port as a fraction of a vertex order position, for barycenters and
/// crossing counts: ports on the left of a node sort before ports on its right.
fn port_fraction(vertex: &Vertex, offset: f64) -> f64 {
	if vertex.across > 0.0 { (offset / vertex.across).clamp(-0.5, 0.5) * 0.5 } else { 0.0 }
}

/// Orders the vertices of each layer: a depth-first order to start, then barycenter sweeps
/// down and up; the order with the fewest crossings wins.
fn order(placement: &mut Placement) {
	let segments = segments(placement);
	let (above, below) = neighbors(placement, &segments);
	// initial order: depth-first from the vertices in layer and index order
	let mut by_rank: Vec<usize> = (0..placement.vertices.len()).collect();
	sort_by_key(&mut by_rank, |vertex| (placement.vertices[*vertex].rank, *vertex));
	let mut visited = vec![false; placement.vertices.len()];
	for start in by_rank {
		if visited[start] {
			continue;
		}
		let mut stack = vec![start];
		while let Some(vertex) = stack.pop() {
			if visited[vertex] {
				continue;
			}
			visited[vertex] = true;
			placement.ranks[placement.vertices[vertex].rank].push(vertex);
			for (next, _, _) in below[vertex].iter().rev() {
				if !visited[*next] {
					stack.push(*next);
				}
			}
		}
	}
	pin_header(placement);
	let mut position = vec![0usize; placement.vertices.len()];
	let update = |placement: &Placement, position: &mut Vec<usize>| {
		for rank in &placement.ranks {
			for (index, vertex) in rank.iter().enumerate() {
				position[*vertex] = index;
			}
		}
	};
	update(placement, &mut position);
	let mut best = placement.ranks.clone();
	let mut counter = CrossingCounter::default();
	let mut best_crossings = counter.count(placement, &segments, &position);
	let mut keyed: Vec<(f64, usize)> = Vec::new();
	let mut stale = 0;
	for sweep in 0..MAX_SWEEPS {
		if best_crossings == 0 {
			break;
		}
		let downward = sweep % 2 == 0;
		let rank_count = placement.ranks.len();
		for step in 1..rank_count {
			let rank = if downward { step } else { rank_count - 1 - step };
			let neighbors = if downward { &above } else { &below };
			keyed.clear();
			keyed.extend(placement.ranks[rank].iter().map(|&vertex| {
				let list = &neighbors[vertex];
				if list.is_empty() {
					return (position[vertex] as f64, vertex);
				}
				let sum: f64 = list
					.iter()
					.map(|(other, _, offset)| {
						position[*other] as f64
							+ port_fraction(&placement.vertices[*other], *offset)
					})
					.sum();
				(sum / list.len() as f64, vertex)
			}));
			sort_by(&mut keyed, |a, b| a.0.total_cmp(&b.0));
			for (slot, (_, vertex)) in placement.ranks[rank].iter_mut().zip(&keyed) {
				*slot = *vertex;
			}
			pin_header(placement);
			for (index, vertex) in placement.ranks[rank].iter().enumerate() {
				position[*vertex] = index;
			}
		}
		let count = counter.count(placement, &segments, &position);
		if count < best_crossings {
			best_crossings = count;
			best.clone_from(&placement.ranks);
			stale = 0;
		} else {
			stale += 1;
			if stale >= STALE_SWEEPS {
				break;
			}
		}
	}
	placement.ranks = best;
}

/// Moves the header to the front of the first layer.
fn pin_header(placement: &mut Placement) {
	let vertices = &placement.vertices;
	if let Some(first) = placement.ranks.first_mut()
		&& let Some(index) = first
			.iter()
			.position(|vertex| matches!(vertices[*vertex].kind, VertexKind::Node(_, Role::Header)))
	{
		let header = first.remove(index);
		first.insert(0, header);
	}
}

/// Counts the crossings between the segments of neighboring layers, with buffers reused over
/// the sweeps.
#[derive(Default)]
struct CrossingCounter {
	/// The segments as rank, upper and lower position.
	pairs: Vec<(usize, f64, f64)>,
	lower: Vec<f64>,
	buffer: Vec<f64>,
}

impl CrossingCounter {
	fn count(&mut self, placement: &Placement, segments: &[Segment], position: &[usize]) -> u64 {
		self.pairs.clear();
		for segment in segments {
			let upper = &placement.vertices[segment.upper];
			let lower = &placement.vertices[segment.lower];
			self.pairs.push((
				upper.rank,
				position[segment.upper] as f64 + port_fraction(upper, segment.upper_offset),
				position[segment.lower] as f64 + port_fraction(lower, segment.lower_offset),
			));
		}
		sort_by(&mut self.pairs, |a, b| {
			a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)).then(a.2.total_cmp(&b.2))
		});
		let mut total = 0;
		for rank in self.pairs.chunk_by(|a, b| a.0 == b.0) {
			self.lower.clear();
			self.lower.extend(rank.iter().map(|pair| pair.2));
			self.buffer.clear();
			self.buffer.resize(self.lower.len(), 0.0);
			total += merge_count(&mut self.lower, &mut self.buffer);
		}
		total
	}
}

/// The pairs `(a, b)`, `(c, d)` with `a < c` and `b > d`, by merge sort.
#[cfg(test)]
fn count_inversions(pairs: &mut [(f64, f64)]) -> u64 {
	sort_by(pairs, |a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
	let mut lower: Vec<f64> = pairs.iter().map(|pair| pair.1).collect();
	let mut buffer = vec![0.0; lower.len()];
	merge_count(&mut lower, &mut buffer)
}

fn merge_count(values: &mut [f64], buffer: &mut [f64]) -> u64 {
	let len = values.len();
	if len < 2 {
		return 0;
	}
	let middle = len / 2;
	let mut count = {
		let (left, right) = values.split_at_mut(middle);
		let (left_buffer, right_buffer) = buffer.split_at_mut(middle);
		merge_count(left, left_buffer) + merge_count(right, right_buffer)
	};
	let (mut i, mut j, mut k) = (0, middle, 0);
	while i < middle && j < len {
		if values[j] < values[i] {
			// every remaining value of the left half is greater
			count += (middle - i) as u64;
			buffer[k] = values[j];
			j += 1;
		} else {
			buffer[k] = values[i];
			i += 1;
		}
		k += 1;
	}
	while i < middle {
		buffer[k] = values[i];
		i += 1;
		k += 1;
	}
	while j < len {
		buffer[k] = values[j];
		j += 1;
		k += 1;
	}
	values.copy_from_slice(&buffer[..len]);
	count
}

/// The smallest distance between the centers of neighbors in a layer.
fn separation(left: &Vertex, right: &Vertex) -> f64 {
	let gap = if left.is_compact() || right.is_compact() { EDGE_SPACING } else { NODE_SPACING };
	(left.across + right.across) / 2.0 + gap
}

/// The weight of a segment: long edges (between dummies) pull hardest, so they run straight.
fn segment_weight(a: &Vertex, b: &Vertex) -> f64 {
	match (a.is_dummy(), b.is_dummy()) {
		(true, true) => 8.0,
		(false, false) => 1.0,
		_ => 2.0,
	}
}

/// Places the vertices across the layers: rounds alternately pull each layer towards its
/// neighbors above and below, the last two towards both; each layer is solved exactly.
fn assign_coordinates(placement: &mut Placement) {
	let segments = segments(placement);
	let (above, below) = neighbors(placement, &segments);
	for rank in &placement.ranks {
		let mut x = 0.0;
		for (index, &vertex) in rank.iter().enumerate() {
			if index > 0 {
				x += separation(&placement.vertices[rank[index - 1]], &placement.vertices[vertex]);
			}
			placement.vertices[vertex].x = x;
		}
	}
	let rank_count = placement.ranks.len();
	let mut scratch = RankScratch::default();
	for round in 0..PLACEMENT_ROUNDS {
		let both = round + 4 >= PLACEMENT_ROUNDS;
		let downward = round % 2 == 0;
		for step in 0..rank_count {
			let rank = if downward { step } else { rank_count - 1 - step };
			place_rank(placement, rank, &mut scratch, |vertex| match (both, downward) {
				(true, _) => [&above[vertex], &below[vertex]],
				(false, true) => [&above[vertex], &[]],
				(false, false) => [&below[vertex], &[]],
			});
		}
	}
	straighten(placement);
	align(placement);
	place_header(placement);
	let left = placement
		.vertices
		.iter()
		.map(|vertex| vertex.x - vertex.across / 2.0)
		.fold(f64::INFINITY, f64::min);
	if left.is_finite() {
		for vertex in &mut placement.vertices {
			vertex.x -= left;
		}
	}
}

/// Straightens paths of one-to-one links (a vertex with one edge down to a vertex with one
/// edge up), such as long edges and chains of single-input nodes: their vertices move onto one
/// line where their layers have room, longest paths first. The line is the one of the
/// candidates (the current line of each vertex) that moves the vertices least.
fn straighten(placement: &mut Placement) {
	let segments = segments(placement);
	let count = placement.vertices.len();
	let mut position = vec![0usize; count];
	for rank in &placement.ranks {
		for (index, vertex) in rank.iter().enumerate() {
			position[*vertex] = index;
		}
	}
	let mut up = vec![0usize; count];
	let mut down: Vec<Vec<usize>> = vec![Vec::new(); count];
	for (index, segment) in segments.iter().enumerate() {
		up[segment.lower] += 1;
		down[segment.upper].push(index);
	}
	let link_below = |vertex: usize| -> Option<&Segment> {
		match down[vertex].as_slice() {
			[segment] if up[segments[*segment].lower] == 1 => Some(&segments[*segment]),
			_ => None,
		}
	};
	let mut linked_above = vec![false; count];
	for vertex in 0..count {
		if let Some(segment) = link_below(vertex) {
			linked_above[segment.lower] = true;
		}
	}
	// paths: vertex and its shift relative to the first one
	let mut paths: Vec<Vec<(usize, f64)>> = Vec::new();
	for (start, linked) in linked_above.iter().enumerate() {
		if *linked || link_below(start).is_none() {
			continue;
		}
		let mut path = vec![(start, 0.0)];
		let mut current = start;
		let mut shift = 0.0;
		while let Some(segment) = link_below(current) {
			if path.len() > count {
				break;
			}
			shift += segment.upper_offset - segment.lower_offset;
			current = segment.lower;
			path.push((current, shift));
		}
		paths.push(path);
	}
	sort_by_key(&mut paths, |path| (std::cmp::Reverse(path.len()), path[0].0));
	for path in paths {
		straighten_path(placement, &position, &path);
	}
}

/// Straightens one path: the line that fits the longest run of consecutive vertices (with the
/// least movement among equally long runs) takes that run; the parts before and after it are
/// straightened the same way.
fn straighten_path(placement: &mut Placement, position: &[usize], path: &[(usize, f64)]) {
	let mut pending: Vec<&[(usize, f64)]> = vec![path];
	while let Some(part) = pending.pop() {
		if part.len() < 2 {
			continue;
		}
		let vertices = &placement.vertices;
		let fits = |vertex: usize, x: f64| fits_in_rank(placement, position, vertex, x);
		// the best run: (length, cost, start, line)
		let mut best: Option<(usize, f64, usize, f64)> = None;
		let mut lines: Vec<f64> =
			part.iter().map(|(vertex, shift)| vertices[*vertex].x - shift).collect();
		sort_by(&mut lines, f64::total_cmp);
		lines.dedup_by(|a, b| (*a - *b).abs() <= 1e-9);
		for line in lines {
			let mut run_start = 0;
			for end in 0..=part.len() {
				let fitting = part
					.get(end)
					.is_some_and(|(other, other_shift)| fits(*other, line + other_shift));
				if fitting {
					continue;
				}
				let length = end - run_start;
				if length >= 2 {
					let cost: f64 = part[run_start..end]
						.iter()
						.map(|(other, other_shift)| (vertices[*other].x - line - other_shift).abs())
						.sum();
					let better = best.is_none_or(|(best_length, best_cost, _, _)| {
						length > best_length || (length == best_length && cost < best_cost - 1e-9)
					});
					if better {
						best = Some((length, cost, run_start, line));
					}
				}
				run_start = end + 1;
			}
		}
		let Some((length, _, run_start, line)) = best else { continue };
		for (vertex, shift) in &part[run_start..run_start + length] {
			placement.vertices[*vertex].x = line + shift;
		}
		pending.push(&part[run_start + length..]);
		pending.push(&part[..run_start]);
	}
}

/// Aligns the ends of nearly vertical segments, which the weighted placement leaves at its
/// compromise between all neighbors: the closest segments first, one end moves onto the line of
/// the other (a dummy before a node, else the end with fewer segments). It moves together with
/// everything joined to it by vertical segments, if all of that fits between its neighbors in
/// the layers and more segments become vertical than before.
fn align(placement: &mut Placement) {
	let segments = segments(placement);
	let count = placement.vertices.len();
	let mut position = vec![0usize; count];
	for rank in &placement.ranks {
		for (index, vertex) in rank.iter().enumerate() {
			position[*vertex] = index;
		}
	}
	let mut touching: Vec<Vec<usize>> = vec![Vec::new(); count];
	for (index, segment) in segments.iter().enumerate() {
		touching[segment.upper].push(index);
		touching[segment.lower].push(index);
	}
	let mut candidates: Vec<(f64, usize)> = Vec::new();
	let mut unit: Vec<usize> = Vec::new();
	let mut in_unit = vec![false; count];
	for _ in 0..ALIGN_ROUNDS {
		candidates.clear();
		candidates.extend(segments.iter().enumerate().filter_map(|(index, segment)| {
			let distance = jog(&placement.vertices, segment).abs();
			(distance > STRAIGHT && distance < ALIGN_DISTANCE).then_some((distance, index))
		}));
		sort_by(&mut candidates, |a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
		let mut moved = false;
		for &(_, index) in &candidates {
			let segment = segments[index];
			let distance = jog(&placement.vertices, &segment);
			if distance.abs() <= STRAIGHT || distance.abs() >= ALIGN_DISTANCE {
				continue;
			}
			let mut ends = [
				(segment.upper, segment.lower, distance),
				(segment.lower, segment.upper, -distance),
			];
			sort_by_key(&mut ends, |(vertex, _, _)| {
				(!placement.vertices[*vertex].is_dummy(), touching[*vertex].len(), *vertex)
			});
			for (vertex, other, shift) in ends {
				collect_unit(placement, &segments, &touching, vertex, &mut unit, &mut in_unit);
				let accepted = !in_unit[other]
					&& unit.len() <= ALIGN_UNIT_LIMIT
					&& unit
						.iter()
						.all(|member| unit_fits(placement, &position, &in_unit, *member, shift))
					&& gains_straight(placement, &segments, &touching, &unit, &in_unit, shift);
				if accepted {
					for member in &unit {
						placement.vertices[*member].x += shift;
					}
				}
				for member in unit.drain(..) {
					in_unit[member] = false;
				}
				if accepted {
					moved = true;
					break;
				}
			}
		}
		if !moved {
			break;
		}
	}
}

/// How far the lower end of a segment lies right of its upper end.
fn jog(vertices: &[Vertex], segment: &Segment) -> f64 {
	vertices[segment.lower].x + segment.lower_offset
		- vertices[segment.upper].x
		- segment.upper_offset
}

/// The vertices joined to `start` by vertical segments (at most one more than the limit).
fn collect_unit(
	placement: &Placement,
	segments: &[Segment],
	touching: &[Vec<usize>],
	start: usize,
	unit: &mut Vec<usize>,
	in_unit: &mut [bool],
) {
	unit.push(start);
	in_unit[start] = true;
	let mut next = 0;
	while let Some(&vertex) = unit.get(next) {
		next += 1;
		for index in &touching[vertex] {
			let segment = &segments[*index];
			let neighbor = if segment.upper == vertex { segment.lower } else { segment.upper };
			if in_unit[neighbor] || jog(&placement.vertices, segment).abs() > STRAIGHT {
				continue;
			}
			unit.push(neighbor);
			in_unit[neighbor] = true;
			if unit.len() > ALIGN_UNIT_LIMIT {
				return;
			}
		}
	}
}

/// Whether a member of a unit moved by `shift` keeps the separation to its neighbors outside
/// the unit, less [`SNAP_DISTANCE`].
fn unit_fits(
	placement: &Placement,
	position: &[usize],
	in_unit: &[bool],
	vertex: usize,
	shift: f64,
) -> bool {
	let vertices = &placement.vertices;
	let own = &vertices[vertex];
	let x = own.x + shift;
	let Some(rank) = placement.ranks.get(own.rank) else { return false };
	let index = position[vertex];
	let left_ok = index == 0 || in_unit[rank[index - 1]] || {
		let left = &vertices[rank[index - 1]];
		x - left.x >= separation(left, own) - SNAP_DISTANCE - 1e-9
	};
	let right_ok = rank.get(index + 1).is_none_or(|right| {
		in_unit[*right] || {
			let right = &vertices[*right];
			right.x - x >= separation(own, right) - SNAP_DISTANCE - 1e-9
		}
	});
	left_ok && right_ok
}

/// Whether moving the unit by `shift` makes more of the segments leaving it vertical.
fn gains_straight(
	placement: &Placement,
	segments: &[Segment],
	touching: &[Vec<usize>],
	unit: &[usize],
	in_unit: &[bool],
	shift: f64,
) -> bool {
	let (mut before, mut after) = (0usize, 0usize);
	for member in unit {
		for index in &touching[*member] {
			let segment = &segments[*index];
			if in_unit[segment.upper] == in_unit[segment.lower] {
				continue;
			}
			let distance = jog(&placement.vertices, segment);
			let moved = if in_unit[segment.upper] { distance - shift } else { distance + shift };
			before += usize::from(distance.abs() <= STRAIGHT);
			after += usize::from(moved.abs() <= STRAIGHT);
		}
	}
	after > before
}

/// Whether `vertex` at `x` keeps the separation to its neighbors in its layer.
fn fits_in_rank(placement: &Placement, position: &[usize], vertex: usize, x: f64) -> bool {
	let vertices = &placement.vertices;
	let own = &vertices[vertex];
	let Some(rank) = placement.ranks.get(own.rank) else { return false };
	let index = position[vertex];
	let left_ok = index == 0 || {
		let left = &vertices[rank[index - 1]];
		x - left.x >= separation(left, own) - 1e-9
	};
	let right_ok = rank.get(index + 1).is_none_or(|right| {
		let right = &vertices[*right];
		right.x - x >= separation(own, right) - 1e-9
	});
	left_ok && right_ok
}

/// Moves the header next to the content: it has no edges, so the placement leaves it where it
/// started.
fn place_header(placement: &mut Placement) {
	let Some(first) = placement.ranks.first() else { return };
	let Some(&header) = first.first() else { return };
	if !matches!(placement.vertices[header].kind, VertexKind::Node(_, Role::Header)) {
		return;
	}
	let content_left = placement
		.vertices
		.iter()
		.enumerate()
		.filter(|(index, vertex)| *index != header && !vertex.is_dummy())
		.map(|(_, vertex)| vertex.x - vertex.across / 2.0)
		.fold(f64::INFINITY, f64::min);
	if !content_left.is_finite() {
		return;
	}
	let own = placement.vertices[header];
	let mut x = content_left + own.across / 2.0;
	if let Some(&right) = first.get(1) {
		let right = placement.vertices[right];
		x = x.min(right.x - separation(&own, &right));
	}
	placement.vertices[header].x = x;
}

/// Buffers of [`place_rank`], reused for all layers and rounds.
#[derive(Default)]
struct RankScratch {
	desired: Vec<f64>,
	weights: Vec<f64>,
	separations: Vec<f64>,
	offsets: Vec<f64>,
	blocks: Vec<(f64, f64, usize)>,
	placed: Vec<f64>,
}

fn place_rank<'n>(
	placement: &mut Placement,
	rank: usize,
	scratch: &mut RankScratch,
	neighbors_of: impl Fn(usize) -> [&'n [(usize, f64, f64)]; 2],
) {
	let vertices = &placement.ranks[rank];
	let RankScratch { desired, weights, separations, offsets, blocks, placed } = scratch;
	desired.clear();
	weights.clear();
	separations.clear();
	for (index, &vertex) in vertices.iter().enumerate() {
		let own = &placement.vertices[vertex];
		let mut sum = 0.0;
		let mut weight = 0.0;
		for list in neighbors_of(vertex) {
			for (other, own_offset, other_offset) in list {
				let other_vertex = &placement.vertices[*other];
				let w = segment_weight(own, other_vertex);
				sum += w * (other_vertex.x + other_offset - own_offset);
				weight += w;
			}
		}
		if weight > 0.0 {
			desired.push(sum / weight);
			weights.push(weight);
		} else {
			desired.push(own.x);
			weights.push(IDLE_WEIGHT);
		}
		if index > 0 {
			separations.push(separation(&placement.vertices[vertices[index - 1]], own));
		}
	}
	isotonic_placement_into(desired, weights, separations, offsets, blocks, placed);
	for (vertex, x) in vertices.iter().zip(placed.iter()) {
		placement.vertices[*vertex].x = *x;
	}
}

/// The positions `x` closest to `desired` (weighted least squares) with
/// `x[i + 1] - x[i] >= separations[i]`: with `y[i] = x[i] - offset[i]` this is an isotonic
/// regression, solved by pooling adjacent violators.
#[cfg(test)]
fn isotonic_placement(desired: &[f64], weights: &[f64], separations: &[f64]) -> Vec<f64> {
	let mut result = Vec::new();
	let (mut offsets, mut blocks) = (Vec::new(), Vec::new());
	isotonic_placement_into(desired, weights, separations, &mut offsets, &mut blocks, &mut result);
	result
}

/// [`isotonic_placement`] into `result`, with buffers for the offsets and the blocks.
fn isotonic_placement_into(
	desired: &[f64],
	weights: &[f64],
	separations: &[f64],
	offsets: &mut Vec<f64>,
	blocks: &mut Vec<(f64, f64, usize)>,
	result: &mut Vec<f64>,
) {
	offsets.clear();
	blocks.clear();
	result.clear();
	let mut offset = 0.0;
	for index in 0..desired.len() {
		if index > 0 {
			offset += separations.get(index - 1).copied().unwrap_or(0.0);
		}
		offsets.push(offset);
	}
	// blocks: weighted sum, weight, length
	for index in 0..desired.len() {
		let weight = weights[index];
		blocks.push((weight * (desired[index] - offsets[index]), weight, 1));
		while blocks.len() >= 2 {
			let (last_sum, last_weight, last_len) = blocks[blocks.len() - 1];
			let (sum, weight, len) = blocks[blocks.len() - 2];
			if sum / weight <= last_sum / last_weight {
				break;
			}
			blocks.pop();
			let merged = blocks.len() - 1;
			blocks[merged] = (sum + last_sum, weight + last_weight, len + last_len);
		}
	}
	for &(sum, weight, len) in blocks.iter() {
		let value = sum / weight;
		for _ in 0..len {
			result.push(value + offsets[result.len()]);
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	fn node(across: f64) -> LevelNode {
		LevelNode { across, along: 20.0, role: Role::Normal, fixed_ports: false }
	}

	fn edge(from: usize, to: usize) -> LevelEdge {
		LevelEdge {
			from,
			from_offset: 0.0,
			to: Some(to),
			to_offset: 0.0,
			label: None,
			back: false,
			value: from as u32,
		}
	}

	#[test]
	fn ranks_follow_longest_paths_and_sources_move_down() {
		let nodes = [node(40.0), node(40.0), node(40.0), node(40.0)];
		// 0 -> 1 -> 2, 3 -> 2: the source 3 moves next to its consumer
		let edges = [edge(0, 1), edge(1, 2), edge(3, 2)];
		let forward = forward_edges(&nodes, &edges);
		assert_eq!(assign_ranks(&nodes, &edges, &forward), [0, 2, 4, 2]);
	}

	#[test]
	fn cycles_and_back_edges_do_not_layer() {
		let nodes = [node(40.0), node(40.0)];
		let mut back = edge(1, 0);
		back.back = true;
		let edges = [edge(0, 1), edge(1, 0), back, edge(1, 1)];
		assert_eq!(forward_edges(&nodes, &edges), [true, false, false, false]);
	}

	#[test]
	fn borders_and_outputs_take_the_outer_layers() {
		let mut nodes = vec![node(40.0), node(40.0), node(40.0)];
		nodes.push(LevelNode { role: Role::Entry, ..node(0.0) });
		nodes.push(LevelNode { role: Role::Exit, ..node(0.0) });
		nodes.push(LevelNode { role: Role::Sink, ..node(40.0) });
		let edges = [edge(3, 0), edge(0, 1), edge(1, 4), edge(0, 5), edge(2, 1)];
		let forward = forward_edges(&nodes, &edges);
		assert_eq!(assign_ranks(&nodes, &edges, &forward), [2, 4, 2, 0, 6, 6]);
	}

	#[test]
	fn inversions() {
		assert_eq!(count_inversions(&mut [(0.0, 1.0), (1.0, 0.0)]), 1);
		assert_eq!(count_inversions(&mut [(0.0, 0.0), (0.0, 1.0), (1.0, 1.0)]), 0);
		assert_eq!(count_inversions(&mut [(0.0, 2.0), (1.0, 1.0), (2.0, 0.0)]), 3);
	}

	#[test]
	fn isotonic_placement_keeps_order_and_separation() {
		assert_eq!(isotonic_placement(&[0.0, 0.0], &[1.0, 1.0], &[10.0]), [-5.0, 5.0]);
		assert_eq!(isotonic_placement(&[0.0, 100.0], &[1.0, 1.0], &[10.0]), [0.0, 100.0]);
		// the heavier one moves less
		assert_eq!(isotonic_placement(&[0.0, 0.0], &[3.0, 1.0], &[8.0]), [-2.0, 6.0]);
	}

	#[test]
	fn crossing_reduction_untangles_a_swap() {
		// 0, 1 on top; 2, 3 below with 0 -> 3 and 1 -> 2: one of the layers swaps
		let nodes = [node(40.0), node(40.0), node(40.0), node(40.0)];
		let edges = [edge(0, 3), edge(1, 2)];
		let placement = place(&nodes, &edges);
		let segments = segments(&placement);
		let mut position = vec![0; placement.vertices.len()];
		for rank in &placement.ranks {
			for (index, vertex) in rank.iter().enumerate() {
				position[*vertex] = index;
			}
		}
		assert_eq!(CrossingCounter::default().count(&placement, &segments, &position), 0);
	}

	#[test]
	fn chains_align_straight() {
		let nodes = [node(40.0), node(80.0), node(40.0)];
		let placement = place(&nodes, &[edge(0, 1), edge(1, 2)]);
		let x: Vec<f64> =
			placement.node_vertices.iter().map(|v| placement.vertices[*v].x).collect();
		assert!((x[0] - x[1]).abs() < 1e-9 && (x[1] - x[2]).abs() < 1e-9, "{x:?}");
	}

	#[test]
	fn long_edges_get_dummies_and_labels() {
		let nodes = [node(40.0), node(40.0), node(40.0)];
		let mut labeled = edge(0, 2);
		labeled.label = Some((30.0, 10.0));
		let placement = place(&nodes, &[edge(0, 1), edge(1, 2), labeled]);
		// the edges from node 0 share a trunk down to node 2
		let chain = placement.chains[2].unwrap();
		assert_eq!(chain.depth, 3);
		assert_eq!(placement.bundles[chain.bundle].trunk.len(), 3);
		assert_eq!(placement.chains[0].unwrap().bundle, chain.bundle);
		let label = placement.label_vertices[2].unwrap();
		assert_eq!(placement.vertices[label].rank, 1);
		assert_eq!(placement.vertices[label].across, 30.0 + EDGE_LABEL_GAP);
	}

	#[test]
	fn near_vertical_segments_align() {
		// the sources lie further apart than the input ports of node 2: the placement leaves a
		// jog of 7 on both inputs, the alignment moves node 2 under one of them
		let nodes = [node(80.0), node(80.0), node(100.0)];
		let edges = [
			LevelEdge { to_offset: -40.0, ..edge(0, 2) },
			LevelEdge { to_offset: 40.0, ..edge(1, 2) },
		];
		let placement = place(&nodes, &edges);
		let segments = segments(&placement);
		let into_node = |target: usize| {
			segments
				.iter()
				.filter(|s| s.lower == target && jog(&placement.vertices, s).abs() <= STRAIGHT)
				.count()
		};
		assert_eq!(into_node(placement.node_vertices[2]), 1);
	}
}
