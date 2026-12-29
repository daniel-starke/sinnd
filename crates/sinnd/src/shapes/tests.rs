//! Unit tests of shape checking: the inferred shapes of the names of a definition, and the
//! errors of the rules of the spec sections named in the test names.

use super::walker::Walker;
use super::*;
use crate::diag::render_all;
use crate::modules::{MemoryLoader, load_program};
use crate::semantics::check_program;
use crate::source::SourceMap;
use crate::testing::{Lcg, random_iterations};

/// Loads and checks `text`; returns the codes and the rendered diagnostics. The static semantics
/// must accept it.
fn run(text: &str) -> (Vec<Code>, String) {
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
	assert!(!diagnostics.has_errors(), "semantic errors:\n{}", render_all(&map, &diagnostics));
	check_shapes(&program, &semantics, &mut diagnostics);
	let codes = diagnostics.items().iter().map(|d| d.code).collect();
	(codes, render_all(&map, &diagnostics))
}

#[track_caller]
fn accepts(text: &str) {
	let (codes, rendered) = run(text);
	assert!(codes.is_empty(), "unexpected diagnostics:\n{rendered}");
}

#[track_caller]
fn rejects(text: &str, code: Code) -> String {
	let (codes, rendered) = run(text);
	assert!(codes.contains(&code), "expected {code}, got:\n{rendered}");
	rendered
}

/// The shapes of the tensors bound at the end of the body of definition `name` of `text`.
fn shapes(text: &str, name: &str) -> BTreeMap<String, String> {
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
	assert!(!diagnostics.has_errors(), "semantic errors:\n{}", render_all(&map, &diagnostics));
	let context = Context { program: &program, semantics: &semantics };
	let id = program
		.definition_ids()
		.find(|id| {
			id.module == program.root() && program.definition(*id).unwrap().name.name == name
		})
		.unwrap();
	let mut store = Store::default();
	let mut walker = Walker::definition(&context, &mut store, id).unwrap();
	walker.check_definition();
	let frame = walker.frames[0].clone();
	frame
		.into_iter()
		.filter_map(|(name, value)| match value {
			Value::Tensor(tensor) => Some((name, walker.shape(tensor).to_string())),
			Value::Tuple(items) => {
				let shapes: Vec<String> = items
					.iter()
					.map(|item| match item {
						Value::Tensor(tensor) => walker.shape(*tensor).to_string(),
						other => other.to_string(),
					})
					.collect();
				Some((name, format!("({})", shapes.join(", "))))
			}
			_ => None,
		})
		.collect()
}

#[track_caller]
fn shape_of(text: &str, definition: &str, name: &str) -> String {
	let shapes = shapes(text, definition);
	shapes.get(name).cloned().unwrap_or_else(|| panic!("no tensor `{name}` in {shapes:?}"))
}

/// A layer `T` with the given inputs and body, importing std.nn.
fn layer(inputs: &str, statements: &str) -> String {
	let indented: String = statements.lines().map(|line| format!("    {line}\n")).collect();
	format!("import std.nn\n\nlayer T({inputs}) -> y {{\n{indented}}}\n")
}

#[track_caller]
fn infers(inputs: &str, statements: &str, name: &str, expected: &str) {
	let text = layer(inputs, statements);
	accepts(&text);
	assert_eq!(shape_of(&text, "T", name), expected, "{text}");
}

#[test]
fn op_signatures_give_output_shapes_7_3() {
	infers("x: [N, 3, 32, 32]", "y = Conv(x, out=16, kernel=3, pad=1)", "y", "[N, 16, 32, 32]");
	infers("x: [N, 3, 32, 32]", "y = Conv(x, out=16, kernel=3, stride=2)", "y", "[N, 16, 15, 15]");
	infers("x: [N, T, D]", "y = Linear(x, out=64)", "y", "[N, T, 64]");
	infers("x: [N, D]; k: int", "y = Linear(x, out=k)", "y", "[N, k]");
	infers(
		"x: [N, C, H, W]",
		"y = MaxPool(x, kernel=2)",
		"y",
		"[N, C, (H - 2) ÷ 2 + 1, (W - 2) ÷ 2 + 1]",
	);
	infers(
		"x: [N, C, 9, 8]",
		"(y, i) = MaxPoolIndexed(x, kernel=2, ceil=true)
z = i",
		"z",
		"[N, C, 5, 4]",
	);
	infers(
		"x: [N, C, 9, 8]",
		"(y, i) = MaxPoolIndexed(x, kernel=2)
z = MaxUnpool(y, i, size=(9, 8))",
		"z",
		"[N, C, 9, 8]",
	);
	infers(
		"x: [N, C, H, W]",
		"y = Resize(x, size=(7, 7), mode=:linear, coordinates=:align_corners)",
		"y",
		"[N, C, 7, 7]",
	);
	// spec §6.4: a float `scale` gives `floor(in * scale)`, an integer one stays symbolic
	infers(
		"x: [N, C, 9, 8]",
		"y = Resize(x, scale=(2.5, 1.5), mode=:cubic)",
		"y",
		"[N, C, 22, 12]",
	);
	infers("x: [N, C, H, W]", "y = Resize(x, scale=(2, 2))", "y", "[N, C, 2H, 2W]");
	// any number of spatial dims: one value for all, one per dim, or begins and ends of `pad`
	infers("x: [N, 3, 10]", "y = Conv(x, out=4, kernel=3, pad=(2, 0))", "y", "[N, 4, 10]");
	infers(
		"x: [N, 3, 8, 9, 10]",
		"y = Conv(x, out=4, kernel=(3, 1, 1), stride=2)",
		"y",
		"[N, 4, 3, 5, 5]",
	);
	infers(
		"x: [N, 3, 79, 224, 224]",
		"y = MaxPool(x, kernel=(1, 3, 3), stride=(1, 2, 2), pad=(0, 0, 0, 0, 1, 1))",
		"y",
		"[N, 3, 79, 112, 112]",
	);
	infers(
		"x: [N, 3, 8, 7, 7]",
		"y = AvgPool(x, kernel=(2, 7, 7), stride=1)",
		"y",
		"[N, 3, 7, 1, 1]",
	);
	infers("x: [N, 3, 4, 5, 6]", "y = Resize(x, scale=2, mode=:linear)", "y", "[N, 3, 8, 10, 12]");
	infers(
		"x: [N, 3, 4, 5, 6], g: [N, 2, 3, 4, 3]",
		"y = GridSample(x, g)",
		"y",
		"[N, 3, 2, 3, 4]",
	);
	infers(
		"x: [N, 3, 4, 5, 6]",
		"y = ConvTranspose(x, out=2, kernel=2, stride=2)",
		"y",
		"[N, 2, 8, 10, 12]",
	);
	infers("x: [N, 3, 4, 5, 6]", "y = GlobalAvgPool(x)", "y", "[N, 3]");
	infers(
		"x: [N, C, 37, 37]",
		"y = Resize(x, size=(28, 37), mode=:cubic, antialias=true)",
		"y",
		"[N, C, 28, 37]",
	);
	infers("x: [N, 8, 4]", "y = Flatten(x)", "y", "[N, 32]");
	infers("x: [N, 8, 4]", "y = Reshape(x, [N, _])", "y", "[N, 32]");
	infers("x: [N, T, D]", "y = Permute(x, (0, 2, 1))", "y", "[N, D, T]");
	infers("x: [N, 1, D]", "y = Squeeze(x, axis=1)", "y", "[N, D]");
	infers("x: [N, D]", "y = Unsqueeze(x, axis=-1)", "y", "[N, D, 1]");
	infers("x: [N, D]", "y = Sum(x, axes=1)", "y", "[N]");
	infers("x: [N, D]", "y = ArgMax(x, axis=-1)", "y", "[N]");
	infers("x: [N, C, H, W]", "y = LocalResponseNorm(x, size=5)", "y", "[N, C, H, W]");
	infers("x: [N, C, H, W]", "y = HardSigmoid(x)", "y", "[N, C, H, W]");
	infers("x: [N, C, H, W]", "y = HardSwish(x)", "y", "[N, C, H, W]");
	infers("x: [N, D]", "y = Softplus(x)", "y", "[N, D]");
	infers("x: [N, D]", "y = Mish(x)", "y", "[N, D]");
	infers("x: [N, D]", "y = QuickGELU(x)", "y", "[N, D]");
	infers("x: [N, D]", "y = L2Normalize(x)", "y", "[N, D]");
	infers("x: [N, T, D]", "y = L2Normalize(x; axis=1, eps=1e-6, guard=:add)", "y", "[N, T, D]");
	infers("x: [N, C, H, W]", "y = ELU(x, alpha=0.5)", "y", "[N, C, H, W]");
	infers(
		"x: [N, 4, H, W], k: [4, 3, 2, 3]",
		"y = ConvolveTranspose(x, k, stride=2, pad=(0, 1, 0, 1), groups=2)",
		"y",
		"[N, 6, 2H, 2W - 1]",
	);
	infers("x: [N, D]", "y = atan(x)", "y", "[N, D]");
	infers("x: [N, D], z: [D]", "y = atan2(x, z)", "y", "[N, D]");
	// spec §6.5: floats if any argument is a float, with the same number of values
	infers("x: [N, T]", "y = arange(T)", "y", "[T]");
	infers("x: [N, T]", "y = arange(T, step=1.0)", "y", "[T]");
	infers("x: [N, T]", "y = arange(T, step=2)", "y", "[cdiv(T, 2)]");
	infers("x: [N, T]", "y = arange(-1, start=T - 1, step=-1)", "y", "[T]");
	infers("x: [N, T]", "y = arange(1.0, step=0.25)", "y", "[4]");
	infers("x: [N, T]", "y = arange(0, start=5.0, step=-2)", "y", "[3]");
	for op in ["floor", "ceil", "round", "sign"] {
		infers("x: [N, D]", &format!("y = {op}(x)"), "y", "[N, D]");
	}
	infers("x: [N, G, D, D]", "y = Det(x)", "y", "[N, G]");
	infers("x: [N, D, D]", "y = Inverse(x)", "y", "[N, D, D]");
	infers(
		"x: [N, 4, H, W], k: [6, 2, 3, 3]",
		"y = Convolve(x, k, pad=(1, 1), stride=(2, 2), groups=2)",
		"y",
		"[N, 6, (H - 1) ÷ 2 + 1, (W - 1) ÷ 2 + 1]",
	);
	infers(
		"x: [N, 8, 16, 16], o: [N, 18, 8, 8], m: [N, 9, 8, 8]",
		"y = DeformConv(x, o, m, out=4, kernel=(3, 3), stride=(2, 2), pad=(1, 1))",
		"y",
		"[N, 4, 8, 8]",
	);
	infers(
		"x: [N, 8, H, W], o: [N, 36, H, W]",
		"y = DeformConv(x, o, out=6, kernel=(3, 3), pad=(1, 1), offset_groups=2, groups=2)",
		"y",
		"[N, 6, H, W]",
	);
	infers("x: [N, 3, 224, 224]", "y = PatchEmbed(x, dim=768, patch=16)", "y", "[N, 196, 768]");
	infers(
		"x: [C, H, W], i: [P, 2], u: [P, W]",
		"y = ScatterND(x, i, u, reduction=:add)",
		"y",
		"[C, H, W]",
	);
	infers("x: [N, T, 8], i: [N, K, 8]", "y = GatherElements(x, i, axis=1)", "y", "[N, K, 8]");
	infers("x: [N, T], i: [N, K]", "y = GatherElements(x, i, axis=-1)", "y", "[N, K]");
	infers("x: [N, 8, H, W], g: [N, 5, 7, 2]", "y = GridSample(x, g)", "y", "[N, 8, 5, 7]");
	infers("x: [N, T, 2]", "y = DFT(x)", "y", "[N, T, 2]");
	infers("x: [N, T, 8, 1]", "y = DFT(x, axis=1, onesided=true)", "y", "[N, T ÷ 2 + 1, 8, 2]");
	infers("x: [N, 9, 2]", "y = DFT(x, axis=-2, length=16, inverse=true)", "y", "[N, 16, 2]");
	infers("x: [N, T, 9]", "(y, im) = RFFT(x)", "y", "[N, T, 5]");
	infers("x: [N, T, 9]", "(re, y) = RFFT(x, axis=1, length=2T)", "y", "[N, T + 1, 9]");
	infers("a: [N, K, 8], b: [N, K, 8]", "y = IRFFT(a, b, axis=1)", "y", "[N, 2K - 2, 8]");
	infers("a: [N, 5], b: [N, 5]", "y = IRFFT(a, b, length=9)", "y", "[N, 9]");
	infers(
		"x: [N, T], w: [16]",
		"y = STFT(Unsqueeze(x, axis=-1), w, hop=4)",
		"y",
		"[N, (T - 16) ÷ 4 + 1, 9, 2]",
	);
	infers("x: [N, 40, 2]", "y = STFT(x, hop=5, length=10, onesided=false)", "y", "[N, 7, 10, 2]");
	infers("a: [N, F, 9], b: [N, F, 9], w: [16]", "y = ISTFT(a, b, w, hop=4)", "y", "[N, 4F - 4]");
	infers(
		"a: [N, 7, 6], b: [N, 7, 6], w: [10]",
		"y = ISTFT(a, b, w, hop=5, center=false)",
		"y",
		"[N, 40]",
	);
	infers(
		"q: [N, Q, 32], r: [N, Q, 2, 4], v: [N, 20, 32]",
		"y = MultiScaleDeformableAttention(q, r, v, levels=((4, 4), (2, 2)), heads=4, points=2)",
		"y",
		"[N, Q, 32]",
	);
	infers("x: [N, D]", "y = random_uniform(shape=[2, 3])", "y", "[2, 3]");
	infers("x: [N, D]", "y = random_normal(shape=[N, 4], seed=1.0)", "y", "[N, 4]");
	infers("x: [N, D]", "y = random_uniform_like(x, low=-1.0)", "y", "[N, D]");
	infers("x: [N, D]", "y = random_normal_like(x)", "y", "[N, D]");
	infers(
		"x: [N, 8, 14, 14], r: [R, 5]",
		"y = RoiPool(x, r, size=(7, 7), scale=0.0625)",
		"y",
		"[R, 8, 7, 7]",
	);
	infers(
		"x: [N, 8, 14, 14], r: [R, 4], i: [R]",
		"y = RoiAlign(x, r, i, size=(2, 3))",
		"y",
		"[R, 8, 2, 3]",
	);
	infers(
		"b: [N, K, 4], s: [N, C, K]",
		"y = NonMaxSuppression(b, s, max_boxes=100, iou_threshold=0.5)",
		"y",
		"[_, 3]",
	);
	infers("x: [N, D]", "(y, i) = TopK(x, k=2)", "y", "[N, 2]");
	infers("x: [N, D]", "(v, y) = TopK(x, k=3, axis=0, largest=false)", "y", "[3, D]");
	infers("x: [N, T, 8]", "y = MixtureOfExperts(x, experts=4, k=2)", "y", "[N, T, 8]");
	infers("x: [N, T, 8]", "y = GatedMLP(x, hidden=12)", "y", "[N, T, 8]");
	infers(
		"x: [N, T, 8]",
		"y = MixtureOfExperts(x, experts=8, gate=:sigmoid, groups=4, top_groups=2, shared=MLP)",
		"y",
		"[N, T, 8]",
	);
	infers("x: [N, 8]", "y = MixtureOfExperts(x, experts=4, router_bias=true)", "y", "[N, 8]");
	infers("x: [N, 36, H, W]", "y = PixelShuffle(x, factor=3)", "y", "[N, 4, 3H, 3W]");
	infers("x: [N, 4, 6, 8]", "y = PixelUnshuffle(x, factor=2)", "y", "[N, 16, 3, 4]");
	infers("t: [N]", "y = TimestepEmbedding(t, dim=8)", "y", "[N, 8]");
	infers("x: [N, T]", "y = SinusoidalPositions(arange(T), dim=8)", "y", "[T, 8]");
	infers("x: [N, T]", "y = SinusoidalPositions(x, dim=6, order=:cos_sin)", "y", "[N, T, 6]");
	infers("c: [N, 6]", "y = Modulation(c, dim=4, chunks=3)", "y", "[N, 3, 4]");
	infers("x: [N, L, 4], a: [N, 4], b: [N, 4]", "y = Modulate(x, a, b)", "y", "[N, L, 4]");
	infers(
		"u: [N, L, D], d: [N, L, D], A: [D, 16], B: [N, L, 16], C: [N, L, 16]",
		"y = SelectiveScan(u, d, A, B, C, reverse=true)",
		"y",
		"[N, L, D]",
	);
	infers(
		"q: [N, L, 4, 8], v: [N, L, 4, 6], b: [N, L, 4], g: [N, L, 4, 1]",
		"y = DeltaRule(q, q, v, b, g)",
		"y",
		"[N, L, 4, 6]",
	);
	infers(
		"q: [N, L, 4, 8], v: [N, L, 4, 6], g: [N, L, 4, 8]",
		"y = GatedLinearAttention(q, q, v, g)",
		"y",
		"[N, L, 4, 6]",
	);
	infers("x: [N, 8, H, W]", "y = InstanceNorm(x, affine=false)", "y", "[N, 8, H, W]");
	infers("x: [N, T, 8]", "y = LayerNorm(x, affine=false)", "y", "[N, T, 8]");
	infers("x: [N, 8, H, W]", "y = LayerNorm(x, axis=1, use_bias=false)", "y", "[N, 8, H, W]");
	infers("x: [N, 8, H, W]", "y = PReLU(x)", "y", "[N, 8, H, W]");
	infers("x: [N, 8]", "y = PReLU(x)", "y", "[N, 8]");
	infers("x: [N]", "y = zeros([N, 4])", "y", "[N, 4]");
	infers("x: [T]", "y = CausalMask(T)", "y", "[T, T]");
	infers(
		"q: [N, T, 32], k: [N, S, 8], v: [N, S, 12]",
		"y = ScaledDotProductAttention(q, k, v, heads=8, kv_heads=2, window=4, softcap=50.0)",
		"y",
		"[N, T, 48]",
	);
	infers(
		"x: [N, T, 32], c: [N, T, 4], s: [N, T, 4]",
		"y = RotaryEmbedding(x, c, s, heads=4, dim=8)",
		"y",
		"[N, T, 32]",
	);
	infers("p: [N, T]", "(c, y) = RotaryCache(p, dim=16)", "y", "[N, T, 8]");
	infers("x: [T, S]", "y = AlibiBias(heads=8, rows=T, cols=S)", "y", "[8, T, S]");
	infers("x: [T, S]", "y = RelativePositionBias(heads=8, rows=T, cols=S)", "y", "[8, T, S]");
	infers("d: [N, T, T]", "y = RelativePositionBuckets(d, buckets=64)", "y", "[N, T, T]");
	infers("x: [N, 4, T, M]", "y = RelativeShift(x)", "y", "[N, 4, T, M]");
	infers("x: [N, 4, T, 2 * T - 1]", "y = RelativeShift(x, cols=T)", "y", "[N, 4, T, T]");
	infers("x: [E, 8], i: [E], h: [V, 3]", "y = SegmentReduce(x, i, size=V)", "y", "[V, 8]");
	infers(
		"x: [N, E, 8], i: [E], h: [V, 3]",
		"y = SegmentReduce(x, i, size=2V, axis=-2, reduction=:mean)",
		"y",
		"[N, 2V, 8]",
	);
	infers("x: [E], i: [E]", "y = SegmentReduce(x, i, size=9, reduction=:max)", "y", "[9]");
	infers("x: [N, 8, E], i: [E]", "y = SegmentSoftmax(x, i, size=9, axis=2)", "y", "[N, 8, E]");
	infers("x: [N, T, 7]", "(y, t) = SeriesDecomposition(x)", "y", "[N, T, 7]");
	infers("x: [N, T, 7]", "(s, y) = SeriesDecomposition(x, window=24)", "y", "[N, T, 7]");
	infers("x: [N, T, 7]", "(y, mean, std) = SeriesNorm(x)", "y", "[N, T, 7]");
	infers("x: [N, T, 7]", "(z, y, std) = SeriesNorm(x)", "y", "[N, 1, 7]");
	infers("x: [N, T]", "(z, mean, y) = SeriesNorm(x, axis=-1, guard=:add)", "y", "[N, 1]");
	infers("x", "y = const(((1, 2, 3), (4, 5, 6)))", "y", "[2, 3]");
	infers("x: [N, D]", "y = Embedding(x, num=10, dim=8)", "y", "[N, D, 8]");
}

#[test]
fn variadic_inputs_and_outputs_5_1() {
	infers("a: [N, 2], b: [N, 3]", "y = Concat(a, b, axis=1)", "y", "[N, 5]");
	infers("a: [N, 2], b: [N, 2]", "y = Stack(a, b, axis=0)", "y", "[2, N, 2]");
	infers("x: [N, 6]", "(a, b) = Split(x, (2, 4), axis=1)\ny = a", "b", "[N, 4]");
	infers("x: [N, 6]", "parts = Split(x, (2, 4), axis=-1)\ny = x", "parts", "([N, 2], [N, 4])");
	// spec §5.1: the symbols of a variadic input shape unify across its elements
	let text = layer("a: [N, 2], b: [M, 3]", "y = Stack(a, b)");
	rejects(&text, Code::InputShapeMismatch);
}

#[test]
fn recurrent_directions_concatenate_the_states() {
	infers("x: [N, T, 4]", "(y, h) = GRU(x, hidden=6)", "y", "[N, T, 6]");
	infers("x: [N, T, 4]", "(ys, y) = RNN(x, hidden=6, direction=:reverse)", "y", "[N, 6]");
	let both = "direction=:bidirectional";
	infers("x: [N, T, 4]", &format!("(y, h) = GRU(x, hidden=6, {both})"), "y", "[N, T, 12]");
	infers(
		"x: [N, T, 4], h0: [N, 12], c0: [N, 12]",
		&format!("(ys, h, y) = LSTM(x, h0, c0, hidden=6, {both})"),
		"y",
		"[N, 12]",
	);
	let text = layer(
		"x: [N, T, 4], h0: [N, 6], c0: [N, 12]",
		&format!("(y, h, c) = LSTM(x, h0, c0, hidden=6, {both})"),
	);
	let rendered = rejects(&text, Code::AssertionFailed);
	assert!(rendered.contains("`h0` needs `hidden` values per direction"), "{rendered}");
}

#[test]
fn hparams_in_input_shapes_are_checked_or_inferred_7_2() {
	infers("x: [N, 4], h: [N, 8]", "y = RNNCell(x, h, hidden=8)", "y", "[N, 8]");
	infers("x: [N, 4], h: [N, 8]; k: int", "y = MLP(x, hidden=k)", "y", "[N, 4]");
	let text = layer("x: [N, 4], h: [N, 8]", "y = RNNCell(x, h, hidden=6)");
	let rendered = rejects(&text, Code::InputShapeMismatch);
	assert!(
		rendered.contains("dim 1 of input `h` of `RNNCell` must be `hidden` = 6, found 8"),
		"{rendered}"
	);
	let text = layer("x: [N, 4]", "y = PixelShuffle(x, factor=2)");
	let rendered = rejects(&text, Code::InputShapeMismatch);
	assert!(rendered.contains("has shape [N, 4], but must have rank 4"), "{rendered}");
	let text = layer("x: [N, 4]", "y = Conv(x, out=4, kernel=3)");
	let rendered = rejects(&text, Code::AssertionFailed);
	assert!(rendered.contains("`Conv` needs at least one spatial dim"), "{rendered}");
}

#[test]
fn operators_8_1() {
	infers("a: [N, T, D], w: [D, E]", "y = a * w", "y", "[N, T, E]");
	infers("a: [B, M, K], b: [K]", "y = a * b", "y", "[B, M]");
	infers("a: [K], b: [K, N]", "y = a * b", "y", "[N]");
	infers("a: [H, 1, M, K], b: [4, K, N]", "y = a * b", "y", "[H, 4, M, N]");
	infers("a: [N, D]", "y = 2 * a + 1", "y", "[N, D]");
	infers("a: [N, D], b: [D]", "y = a .+ b", "y", "[N, D]");
	infers("a: [N, 1], b: [1, D]", "y = a .* b", "y", "[N, D]");
	infers("a: [N, T, D]", "y = a'", "y", "[N, D, T]");
	infers("a: [N, D]", "y = -√a ./ 2", "y", "[N, D]");
	infers("a: [N, D], b: [N, D]", "y = a .< b .| !(a .== b)", "y", "[N, D]");
	infers("a: [N, D]", "y = max(a, 0)", "y", "[N, D]");
	let matmul = rejects(&layer("a: [2, 3], b: [2, 3]", "y = a * b"), Code::MatMulShapes);
	assert!(matmul.contains("shapes [2, 3] * [2, 3] are not matmul-compatible"), "{matmul}");
	assert!(matmul.contains("use `.*` for elementwise multiplication"), "{matmul}");
	rejects(&layer("a: [N, 3], b: [4, D]", "y = a * b"), Code::MatMulShapes);
	let added = rejects(&layer("a: [N, D], b: [D]", "y = a + b"), Code::UndottedShapes);
	assert!(added.contains("use `.+` to broadcast"), "{added}");
	rejects(&layer("a: [N, 3], b: [N, 4]", "y = a - b"), Code::UndottedShapes);
	rejects(&layer("a: [N, 3], b: [N, 4]", "y = a .+ b"), Code::BroadcastMismatch);
	rejects(&layer("a: [D]", "y = a'"), Code::TransposeRank);
	// two different shape symbols are different dims for the guard rails (spec §8.1)
	let symbolic = rejects(&layer("a: [N, D], b: [N, D]", "y = a * b"), Code::MatMulShapes);
	assert!(symbolic.contains("shapes [N, D] * [N, D] are not matmul-compatible"), "{symbolic}");
	rejects(&layer("a: [N, D], b: [M, D]", "y = a + b"), Code::UndottedShapes);
	// other undecidable equalities are accepted (spec §7.3): hyper-parameters, dim expressions,
	// and broadcasting
	accepts(&layer("a: [N, D]; k: int", "y = Linear(a, out=k) + a"));
	accepts(&layer("a: [N, D], b: [D, E]; k: int", "y = Reshape(a, [N, k]) * b"));
	accepts(&layer("a: [N, H], b: [N, W]", "y = a[:, 1:end] + b"));
	accepts(&layer("a: [N, D], b: [M, D]", "y = a .+ b"));
}

#[test]
fn indexing_and_slicing_11() {
	infers("x: [N, T, D]", "y = x[:, 0, :]", "y", "[N, D]");
	infers("x: [N, T, D]", "y = x[:, 1:end, :]", "y", "[N, T - 1, D]");
	infers("x: [N, T, D]", "y = x[:, 0:T-1]", "y", "[N, T - 1, D]");
	infers("x: [N, T, D]", "y = x[..., -1]", "y", "[N, T]");
	infers("x: [N, 10]", "y = x[:, 0:2:end]", "y", "[N, 5]");
	infers("x: [N, T, D]", "y = x[0]", "y", "[T, D]");
	infers("x: [S..., D]", "y = x[..., 0:2]", "y", "[..., 2]");
	rejects(&layer("x: [N, 4]", "y = x[:, 4]"), Code::InvalidIndex);
	rejects(&layer("x: [N, 4]", "y = x[:, 0:5]"), Code::InvalidIndex);
	rejects(&layer("x: [N, 4]", "y = x[0, 0, 0]"), Code::InvalidIndex);
}

#[test]
fn declared_shapes_are_checked_6_3() {
	infers("x: [N, D]", "y: [N, D] = ReLU(x)", "y", "[N, D]");
	infers("x: [N, D, S...]", "y: [N, D, 4] = ReLU(x)", "y", "[N, D, 4]");
	rejects(&layer("x: [N, 4]", "y: [N, 5] = ReLU(x)"), Code::ShapeMismatch);
	rejects(&layer("x: [N, 4]", "y = ReLU(x)\ny: [N, 4, 1]"), Code::ShapeMismatch);
	rejects(
		"import std.nn\n\nlayer T(x: [N, 4]) -> (y: [N, 5]) {\n    y = ReLU(x)\n}\n",
		Code::ShapeMismatch,
	);
	accepts(
		"import std.nn\n\nlayer T(x: [N, H]) -> (y: [N, H / 2]) {\n    y = MaxPool(Unsqueeze(Unsqueeze(x, axis=0), axis=0), kernel=2)[0, 0]\n}\n",
	);
}

#[test]
fn static_if_branches_merge_12_2() {
	let text = layer(
		"x: [N, D]; wide: bool",
		"if wide {\n    y = Linear(x, out=8)\n} else {\n    y = Linear(x, out=4)\n}",
	);
	accepts(&text);
	assert_eq!(shape_of(&text, "T", "y"), "[N, _]");
	// errors in branches that may never be active are left to elaboration
	accepts(&layer(
		"x: [3, 4]; depth: int",
		"y = x\nif depth == 0 {\n    assert false\n    y = x * x\n}",
	));
	rejects(&layer("x: [3, 4]", "y = x\nif true {\n    y = x * x\n}"), Code::MatMulShapes);
}

#[test]
fn cond_merges_dims_and_rejects_ranks_12_3() {
	let text = layer("x: [N, T, D], c", "cond c {\n    y = x\n} else {\n    y = x[:, 0:1, :]\n}");
	accepts(&text);
	assert_eq!(shape_of(&text, "T", "y"), "[N, _, D]");
	rejects(
		&layer("x: [N, T, D], c", "cond c {\n    y = x\n} else {\n    y = x[:, 0, :]\n}"),
		Code::BranchRankMismatch,
	);
}

#[test]
fn loops_12_5_12_6_12_7() {
	// a known iterable runs per element
	let text = layer(
		"x: [N, 3, 32, 32]",
		"for w in (8, 16) {\n    x = Conv(x, out=w, kernel=3, pad=1)\n}\ny = x",
	);
	assert_eq!(shape_of(&text, "T", "y"), "[N, 16, 32, 32]");
	let text = layer("x: [N, D]", "ys = for i in 0:3 {\n    yield Linear(x, out=i + 1)\n}\ny = x");
	assert_eq!(shape_of(&text, "T", "ys"), "([N, 1], [N, 2], [N, 3])");
	// otherwise carried values that change become `_`
	let text =
		layer("x: [N, D]; depth: int", "for i in 0:depth {\n    x = Linear(x, out=8)\n}\ny = x");
	assert_eq!(shape_of(&text, "T", "y"), "[N, _]");
	let text = layer("x: [N, D]; depth: int", "for i in 0:depth {\n    x = ReLU(x)\n}\ny = x");
	assert_eq!(shape_of(&text, "T", "y"), "[N, D]");
	// scan removes the axis in the body and stacks along it
	let text = layer(
		"x: [N, T, I]",
		"let cell = RNNCell(; hidden=8)\nh = zeros([N, 8])\nys = scan xt in x, axis=1 {\n    h = cell(xt, h)\n    yield h\n}\ny = ys",
	);
	accepts(&text);
	assert_eq!(shape_of(&text, "T", "ys"), "[N, T, 8]");
	rejects(
		&layer(
			"x: [N, 4, I], z: [N, 5, I]",
			"y = x\nys = scan (a, b) in (x, z), axis=1 {\n    yield a .+ b\n}",
		),
		Code::SequenceLengths,
	);
	rejects(
		&layer("x: [N, T]", "ys = scan xt in x, axis=2 {\n    yield xt\n}\ny = ys"),
		Code::InvalidAxis,
	);
	// while stacks with an unknown length
	let text = layer(
		"x: [N]",
		"done = full([N], false)\nys = while !All(done), max=8, axis=1 {\n    done = done .| (x .== 0)\n    yield x\n}\ny = ys",
	);
	accepts(&text);
	assert_eq!(shape_of(&text, "T", "ys"), "[N, _]");
}

#[test]
fn shared_instances_bind_shapes_at_first_application_9_2() {
	let text = layer(
		"a: [N, 4], b: [N, 4]",
		"let lin = Linear(; out=8)\np = lin(a)\nq = lin(b)\nw = lin.weight\ny = p",
	);
	accepts(&text);
	assert_eq!(shape_of(&text, "T", "w"), "[4, 8]");
	rejects(
		&layer("a: [N, 4], b: [N, 5]", "let lin = Linear(; out=8)\np = lin(a)\nq = lin(b)\ny = p"),
		Code::InputShapeMismatch,
	);
	// symbols that no parameter shape depends on bind per application
	let text = layer(
		"a: [N, 8, 16, 16], b: [N, 8, 8, 12]",
		"let conv = Conv(; out=4, kernel=3, pad=1)\np = conv(a)\nq = conv(b)\ny = p",
	);
	accepts(&text);
	assert_eq!(shape_of(&text, "T", "q"), "[N, 4, 8, 12]");
	let text = layer(
		"a: [N, T, 4], b: [M, 4]",
		"let mlp = MLP(; hidden=8)\np = mlp(a)\nq = mlp(b)\ny = p",
	);
	assert_eq!(shape_of(&text, "T", "q"), "[M, 4]");
	let text = layer(
		"t: [N, T]",
		"let embed = Embedding(; num=100, dim=16)\ne = embed(t)\ny = e * embed.weight'",
	);
	assert_eq!(shape_of(&text, "T", "y"), "[N, T, 100]");
	let text = layer(
		"x: [N, 2]",
		"(h, c) = LSTMCell(x, zeros([N, 4]), zeros([N, 4]), hidden=4)\ny = LSTMCell(x, h, c, hidden=4).c",
	);
	assert_eq!(shape_of(&text, "T", "y"), "[N, 4]");
}

#[test]
fn shared_instances_keep_what_loop_variables_depend_on_9_2() {
	let text = |statics: &str, condition: &str| {
		format!(
			"import std.nn\n\nlayer L(x: [N, T, D]) -> (y: [N, T, D]) {{\n    y = x\n    {statics}\n    if {condition} {{\n        y = Linear(y, out=D)\n    }}\n}}\n\nlayer M(a: [N, 6, 8], b: [N, 5, 8]) -> (p, q) {{\n    let l = L\n    p = l(a)\n    q = l(b)\n}}\n"
		)
	};
	accepts(&text("let steps = for i in 0:3 {\n        yield 2i\n    }", "sum(steps) > 4"));
	// the condition depends on `T` through the range or the elements of the loop
	for steps in ["0:T {\n        yield i", "0:3 {\n        let k = i * T\n        yield k"] {
		rejects(
			&text(&format!("let steps = for i in {steps}\n    }}"), "sum(steps) > 4"),
			Code::InputShapeMismatch,
		);
	}
}

#[test]
fn op_body_errors_are_reported_at_the_call_5_3() {
	let rendered = rejects(
		&layer("x: [N, 3, H, W]", "y = Conv(x, out=4, kernel=1, groups=2)"),
		Code::AssertionFailed,
	);
	assert!(rendered.contains("in `Conv`"), "{rendered}");
	rejects(&layer("x: [N, 6]", "(a, b) = Split(x, (2, 3), axis=1)\ny = a"), Code::AssertionFailed);
	rejects(
		&layer("x: [C, 4, 5], i: [P, 2], u: [P, 4]", "y = ScatterND(x, i, u)"),
		Code::AssertionFailed,
	);
	rejects(&layer("x: [N, 6], i: [N]", "y = GatherElements(x, i)"), Code::AssertionFailed);
	for (inputs, call) in [
		("x: [N, 12]", "y = DFT(x)"),
		("x: [N, 12, 2]", "y = DFT(x, axis=2)"),
		("x: [N, 12, 2]", "y = DFT(x, onesided=true)"),
		("x: [N, 12]", "y = IRFFT(x, x, length=20)"),
		("x: [N, 12, 1]", "y = STFT(x, hop=4)"),
		("x: [N, 12, 1], w: [4]", "y = STFT(x, w, hop=4, length=5)"),
		("x: [N, 12, 2], w: [4]", "y = STFT(x, w, hop=4)"),
		("x: [N, 12, 8], w: [16]", "y = ISTFT(x, x, w, hop=4)"),
		("x: [6, 5], i: [5]", "y = SegmentReduce(x, i, size=4)"),
		("x: [6, 5], i: [6]", "y = SegmentSoftmax(x, i, size=4, axis=1)"),
		("x: [N, 6, 5]", "(y, t) = SeriesDecomposition(x, window=0)"),
	] {
		rejects(&layer(inputs, call), Code::AssertionFailed);
	}
	rejects(
		&layer("x: [4, 6], i: [3, 2]", "y = GatherElements(x, i, axis=1)"),
		Code::AssertionFailed,
	);
	rejects(&layer("x: [N, 6]", "y = Reshape(x, [N, 4])"), Code::InexactDivision);
	rejects(&layer("x: [N, 6]", "y = Reshape(x, [_, _])"), Code::AmbiguousFill);
}

#[test]
fn unknown_written_dims_are_opaque_in_the_definition_view_7_4() {
	// the elements of a variable-length tuple are unknown when the layer is checked on its own
	let text = "import std.nn

layer T(x: [N, S]; sizes: ((int, int)...)) -> y {
    		let size = sizes[0]
    y = Reshape(x, [N, size[0], size[1]])
}
";
	accepts(text);
	assert_eq!(shape_of(text, "T", "y"), "[N, size[0], size[1]]");
	let filled = "import std.nn

layer T(x: [N, S]; sizes: (int...)) -> y {
    		y = Reshape(x, [N, sizes[0], _])
}
";
	accepts(filled);
}

#[test]
fn size_of_an_unknown_value_is_unknown_in_the_definition_view_6_4() {
	// the elements of a variadic input are unknown when the layer is checked on its own
	let text = "import std.nn

layer T(xs...; target: int) -> y {
    let C = size(xs[target], 1)
    y = Conv(xs[0], out=C, kernel=1)
}

model M(a: [1, 2, 3, 4], b: [1, 5, 3, 4]) -> y {
    y = T(a, b, target=1)
}
";
	accepts(text);
}

#[test]
fn static_evaluation_errors_6_4() {
	rejects(&layer("x", "let a = 9223372036854775807 + 1\ny = x"), Code::IntegerOverflow);
	rejects(&layer("x", "let a = 1 ÷ 0\ny = x"), Code::DivisionByZero);
	rejects(&layer("x", "let a = 7 / 2\ny = x"), Code::InexactDivision);
	rejects(&layer("x", "let a = 2^-1\ny = x"), Code::NegativeExponent);
	rejects(&layer("x", "let a = zip((1, 2), (1,))\ny = x"), Code::ZipLengths);
	rejects(&layer("x", "let a = remove([1, 2], 3)\ny = x"), Code::InvalidAxis);
	rejects(
		&layer("x", "let a = for i in 0:100000 {\n    yield i\n}\ny = x"),
		Code::EvaluationLimit,
	);
	rejects(&layer("x", "assert 1 > 2, \"never\"\ny = x"), Code::AssertionFailed);
	rejects(&layer("x", "let a = broadcast([2], [3])\ny = x"), Code::BroadcastMismatch);
	// symbolic hyper-parameters are accepted where only concrete values could fail
	accepts(&layer("x; n: int, m: int", "let a = n / m\nassert n > m\nlet b = (1, 2)[n]\ny = x"));
}

#[test]
fn spec_examples_infer_their_shapes_16() {
	let text = "import std.nn\n\nlayer Attention(x: [N, T, D]; heads: int, causal: bool = false) -> (y: [N, T, D]) {\n    let Dh = D / heads\n    q = Permute(Reshape(Linear(x, out=D), [N, T, heads, Dh]), (0, 2, 1, 3))\n    k = Permute(Reshape(Linear(x, out=D), [N, T, heads, Dh]), (0, 2, 1, 3))\n    v = Permute(Reshape(Linear(x, out=D), [N, T, heads, Dh]), (0, 2, 1, 3))\n    s = q * k' / √Dh\n    if causal {\n        s = s .+ CausalMask(T)\n    }\n    a = Softmax(s, axis=-1) * v\n    y = Linear(Reshape(Permute(a, (0, 2, 1, 3)), [N, T, D]), out=D)\n}\n";
	accepts(text);
	let shapes = shapes(text, "Attention");
	assert_eq!(shapes["q"], "[N, heads, T, D / heads]");
	assert_eq!(shapes["s"], "[N, heads, T, T]");
	assert_eq!(shapes["a"], "[N, heads, T, D / heads]");
	assert_eq!(shapes["y"], "[N, T, D]");
}

/// A random block of assignments, loops and branches over `x`, `z` and `w`.
fn random_block(random: &mut Lcg, expressions: &[&str], depth: u32) -> String {
	let mut block = String::new();
	for _ in 0..1 + random.below(4) {
		let target = random.pick(&["x", "z", "w"]).unwrap();
		let expression = random.pick(expressions).unwrap();
		let assignment = format!(
			"{target} = {expression}
"
		);
		if depth == 0 {
			block.push_str(&assignment);
			continue;
		}
		let inner = random_block(random, expressions, depth - 1);
		block.push_str(&match random.below(8) {
			0 => format!(
				"for i in 0:n {{
{inner}}}
"
			),
			1 => format!(
				"for i in 0:3 {{
{inner}}}
"
			),
			2 => format!(
				"if n > 2 {{
{inner}}} else {{
{assignment}}}
"
			),
			3 => format!(
				"cond c {{
{inner}}} else {{
{assignment}}}
"
			),
			4 => format!(
				"ws = scan xt in x, axis=0 {{
{inner}yield xt
}}
"
			),
			5 => format!(
				"ws = while c, max=3 {{
c = ReLU(c)
{inner}yield x
}}
"
			),
			_ => assignment,
		});
	}
	block
}

/// Random statements over a few tensors and std ops, also in loops and branches: the checker
/// never panics and terminates.
#[test]
fn random_programs_do_not_panic() {
	let expressions = [
		"x",
		"z",
		"x * z",
		"x + z",
		"x .+ z",
		"x'",
		"x[0]",
		"x[:, 1:end]",
		"Linear(x, out=3)",
		"ReLU(x)",
		"Concat(x, z, axis=1)",
		"Reshape(x, [_])",
		"Sum(x, axes=0)",
		"x * z'",
		"Conv(x, out=2, kernel=1)",
		"Permute(x, (1, 0))",
		"Unsqueeze(x, axis=0)",
		"-x",
		"Squeeze(x, axis=0)",
		"Softmax(x)",
		"x .* 2",
		"Stack(x, z)",
		"zeros([N, 2])",
	];
	let shapes = ["[N, D]", "[N, 4]", "[2, 3]", "[S..., D]", "[N, T, 4]", "[4]", "[]"];
	let mut random = Lcg::new(11);
	// each iteration loads and checks the std modules, so a long run uses a twentieth of the
	// count; the small generator repeats its programs long before that
	let iterations = random_iterations(4000) / 20;
	let mut checked = 0;
	for _ in 0..iterations {
		let block = random_block(&mut random, &expressions, 2);
		let x = random.pick(&shapes).unwrap();
		let z = random.pick(&shapes).unwrap();
		let inputs = format!("x: {x}, z: {z}, c; n: int");
		let text = layer(
			&inputs,
			&format!(
				"w = x
{block}y = x"
			),
		);
		let mut map = SourceMap::new();
		let mut diagnostics = Diagnostics::new();
		let program = load_program(
			"t.sinnd",
			text.into_bytes(),
			&mut MemoryLoader::new(),
			&mut map,
			&mut diagnostics,
		);
		let semantics = check_program(&program, &mut diagnostics);
		// like the apps: shapes are checked only after error-free static semantics
		if !diagnostics.has_errors() {
			checked += 1;
			check_shapes(&program, &semantics, &mut diagnostics);
		}
	}
	assert!(checked * 4 > iterations, "only {checked} programs pass the static semantics");
}

/// spec §8.5: the operators map to `std.core` ops, whose bodies declare the same shape rules for
/// exporters as the operator rules of the checker.
#[test]
fn operator_rules_agree_with_std_core_ops_8_5() {
	let cases = [
		("a: [N, T, D], b: [D, E]", "a * b", "MatMul(a, b)"),
		("a: [B, M, K], b: [K]", "a * b", "MatMul(a, b)"),
		("a: [K], b: [K, N]", "a * b", "MatMul(a, b)"),
		("a: [K], b: [K]", "a * b", "MatMul(a, b)"),
		("a: [H, 1, M, K], b: [4, K, N]", "a * b", "MatMul(a, b)"),
		("a: [N, 1], b: [1, D]", "a .* b", "Mul(a, b)"),
		("a: [N, D], b: [D]", "a .+ b", "Add(a, b)"),
		("a: [S..., D], b: [D]", "a .- b", "Sub(a, b)"),
		("a: [N, D], b: [N, D]", "a .< b", "Less(a, b)"),
		("a: [N, T, D], b", "a'", "Transpose(a)"),
		("a: [S..., M, K], b", "a'", "Transpose(a)"),
		("a: [N, D], b: [N, 1]", "max(a, b)", "max(a, b)"),
		("a: [N, D], b", "-a", "Neg(a)"),
	];
	for (inputs, operator, op) in cases {
		let by_operator = shape_of(&layer(inputs, &format!("y = {operator}")), "T", "y");
		let by_op = shape_of(&layer(inputs, &format!("y = {op}")), "T", "y");
		assert_eq!(by_operator, by_op, "{inputs}: {operator} vs {op}");
	}
}
