"""Helpers for checking a kb SiNND block numerically against a reference (import as a module).

Run verification scripts as `python -I <script>` with `sys.path.insert(0, "E:/Temp/sinnd/scripts")`
(-I drops the script directory from the path). Typical flow:

    import kb_verify as kv
    onnx_path = kv.export("kb-cache/x/x.sinnd", "kb-cache/x/x.onnx", model="X")
    sd = kv.load_checkpoint("model.safetensors")             # released weights, name -> array
    mapping = kv.auto_map(onnx_path, sd)                     # first-use order vs. checkpoint order
    kv.print_mapping(mapping, only_suspicious=True)
    patched = kv.fill(onnx_path, [m.value for m in mapping], suffix="released")
    out = kv.run(patched, img=kv.image("val2017/000000039769.jpg", 224, 224))
    kv.report("logits", out["y"], own_transcription(...))

Without released weights use `kv.random_fill(onnx_path, seed)`, which scales weights by fan-in so
activations neither vanish nor saturate, and feed the returned arrays to the transcription in the
same order with `kv.Stream`.

ONNX initializers of a `sinnd-onnx --weights zeros` export are in the block's first-use order and
named by member path (`for[0]/Block/Conv#2.weight`, `.../BatchNorm.mean`); `Linear` weights are
`[in, out]` (torch stores `[out, in]`).
"""
import os
import re
import subprocess
import sys

import numpy as np

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
BIN = os.path.join(REPO, "target", "release")
STATE_SUFFIXES = (".mean", ".var")  # BatchNorm running statistics: not parameters


def tool(name):
    exe = os.path.join(BIN, name + (".exe" if os.name == "nt" else ""))
    if not os.path.exists(exe):
        sys.exit(f"{exe} missing: run `cargo build --release`")
    return exe


def export(sinnd_path, onnx_path, model=None, extra=()):
    """Exports with `--weights zeros` (initializers in first-use order) and returns onnx_path."""
    cmd = [tool("sinnd-onnx"), sinnd_path, "-o", onnx_path, "--weights", "zeros", *extra]
    if model:
        cmd += ["-m", model]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if result.returncode != 0:
        sys.exit(result.stderr[-3000:])
    return onnx_path


def initializers(onnx_path):
    import onnx

    model = onnx.load(onnx_path, load_external_data=False)
    return [(i.name, tuple(i.dims)) for i in model.graph.initializer]


def param_count(onnx_path, exclude=STATE_SUFFIXES):
    total = 0
    for name, shape in initializers(onnx_path):
        if not name.endswith(tuple(exclude)):
            total += int(np.prod(shape, dtype=np.int64))
    return total


def param_count_by_prefix(onnx_path, depth=1, exclude=STATE_SUFFIXES):
    """Parameter counts grouped by the first `depth` path segments (for comparing with a reference
    that reports per-module counts)."""
    groups = {}
    for name, shape in initializers(onnx_path):
        if name.endswith(tuple(exclude)):
            continue
        key = "/".join(re.sub(r"\.[^./]+$", "", name).split("/")[:depth])
        groups[key] = groups.get(key, 0) + int(np.prod(shape, dtype=np.int64))
    return groups


def load_checkpoint(path, key=None):
    """Name -> float32 array from .safetensors, .pth/.pt/.bin (torch, weights_only), .npz or .h5
    (Keras/TF: datasets by path). `key` selects a nested dict (e.g. "model", "ema.module")."""
    if path.endswith(".safetensors"):
        from safetensors.numpy import load_file

        sd = load_file(path)
    elif path.endswith((".pth", ".pt", ".bin", ".ckpt")):
        import torch

        sd = torch.load(path, map_location="cpu", weights_only=True)
        for part in (key or "").split("."):
            if part:
                sd = sd[part]
        sd = {k: v.float().numpy() for k, v in sd.items() if hasattr(v, "numpy")}
    elif path.endswith(".npz"):
        sd = dict(np.load(path))
    elif path.endswith((".h5", ".hdf5")):
        import h5py

        sd = {}
        with h5py.File(path, "r") as f:
            f.visititems(lambda n, o: sd.__setitem__(n, o[()]) if hasattr(o, "shape") else None)
    else:
        sys.exit(f"unknown checkpoint format: {path}")
    return {k: np.asarray(v, dtype=np.float32) for k, v in sd.items()
            if "num_batches_tracked" not in k}


class Mapped:
    def __init__(self, init, shape, source, value, note):
        self.init, self.shape, self.source, self.value, self.note = init, shape, source, value, note


ROLE = [
    (r"\.mean$", r"(running_mean|moving_mean|\.mean)$"),
    (r"\.var$", r"(running_var|moving_variance|\.var)$"),
    (r"BatchNorm[^.]*\.scale$|Norm[^.]*\.scale$", r"(weight|gamma|scale)$"),
    (r"\.bias$", r"(bias|beta)$"),
]


def _role_ok(init_name, source_name):
    for ours, theirs in ROLE:
        if re.search(ours, init_name):
            return re.search(theirs, source_name) is not None
    return not re.search(r"(running_mean|running_var|moving_|bias|beta)$", source_name)


def natural_order(names, priority=()):
    """Sorts checkpoint names into a likely use order: numeric segments numerically
    (`layer.10` after `layer.2`) and segments matching `priority` regexes first, in that order,
    e.g. `priority=("query", "key", "value")` for alphabetically stored safetensors."""
    leaf_order = ("weight", "gamma", "bias", "beta", "running_mean", "moving_mean", "running_var",
                  "moving_variance")

    def key(name):
        parts = []
        segments = name.split(".")
        leaf = segments[-1] if segments[-1] in leaf_order else None
        if leaf:
            segments = segments[:-1]
        for segment in segments:
            if segment.isdigit():
                parts.append((0, int(segment), ""))
                continue
            rank = next((i for i, p in enumerate(priority) if re.search(p, segment)), None)
            parts.append((1, rank, segment) if rank is not None else (2, 0, segment))
        # leaves after every child module segment, in torch's registration order
        parts.append((3, leaf_order.index(leaf) if leaf else -1, ""))
        return parts

    return sorted(names, key=key)


def matmul_weights(onnx_path):
    """Names of 2-D initializers consumed by MatMul/Gemm (also inside Loop/Scan/If bodies): SiNND
    stores them `[in, out]`, torch `[out, in]`."""
    import onnx

    model = onnx.load(onnx_path, load_external_data=False)
    names = set()

    def visit(graph):
        for node in graph.node:
            if node.op_type in ("MatMul", "Gemm"):
                names.update(node.input[1:2])
            for attribute in node.attribute:
                if attribute.g.node:
                    visit(attribute.g)
                for sub in attribute.graphs:
                    visit(sub)

    visit(model.graph)
    return names


def auto_map(onnx_path, checkpoint, torch_layout=True, window=64, skip=(), names=None):
    """Assigns checkpoint tensors to the ONNX initializers by walking both in order.

    For each initializer it takes the first unused checkpoint tensor, from the first unused one up
    to `window` past the last match, whose role suffix fits (BatchNorm mean/var/scale/bias) and
    whose shape equals the initializer's. With `torch_layout`, 2-D weights that feed a MatMul are
    transposed first (torch `[out, in]`, square ones too). Every assignment that skipped tensors is
    marked; review with `print_mapping(..., only_suspicious=True)`. Equal-shaped tensors used in a
    different order than stored are mapped wrongly without notice: the numerical comparison
    catches that, then override with `fix` or pass a corrected `names` order.
    `skip` holds regexes of checkpoint names to ignore (training-only heads, EMA copies, ...).
    `names` gives the checkpoint order to walk (default: stored order; safetensors files store
    names alphabetically, so pass `natural_order(checkpoint, priority=...)` for them).
    """
    names = [k for k in (names or checkpoint) if not any(re.search(s, k) for s in skip)]
    transposed = matmul_weights(onnx_path) if torch_layout else set()
    used = [False] * len(names)
    first_unused = 0
    last_match = 0
    result = []
    for init, shape in initializers(onnx_path):
        found = None
        for j in range(first_unused, min(len(names), max(first_unused, last_match) + window)):
            if used[j] or not _role_ok(init, names[j]):
                continue
            value = checkpoint[names[j]]
            note = ""
            if init in transposed and value.ndim == 2:
                value, note = np.ascontiguousarray(value.T), "T"
            if value.shape == shape:
                found = (j, value, note)
            elif value.size == int(np.prod(shape)) and value.squeeze().shape == tuple(
                    d for d in shape if d != 1):
                found = (j, value.reshape(shape), (note + " reshape").strip())
            if found:
                break
        if not found:
            result.append(Mapped(init, shape, None, None, "MISSING"))
            continue
        j, value, note = found
        skipped = sum(1 for k in range(first_unused, j) if not used[k])
        if skipped:
            note = (note + f" skipped {skipped}").strip()
        used[j] = True
        last_match = j
        while first_unused < len(names) and used[first_unused]:
            first_unused += 1
        result.append(Mapped(init, shape, names[j], value, note))
    unused = [n for n, u in zip(names, used) if not u]
    if unused:
        print(f"unused checkpoint tensors: {len(unused)}: {unused[:8]}")
    return result


def fix(mapping, init_regex, checkpoint, source, transform=None):
    """Overrides the source of every initializer matching `init_regex`."""
    for m in mapping:
        if re.search(init_regex, m.init):
            value = checkpoint[source]
            m.value = transform(value) if transform else value
            m.source, m.note = source, "fixed"


def print_mapping(mapping, only_suspicious=False, limit=25):
    shown = 0
    for i, m in enumerate(mapping):
        if only_suspicious and m.note in ("", "T"):
            continue
        if shown == limit:
            print("     ... (first problem rows only; fix the order, then rerun)")
            break
        shown += 1
        print(f"{i:4} {m.init} {list(m.shape)} <- {m.source} {m.note}")
    missing = sum(1 for m in mapping if m.value is None)
    print(f"{len(mapping)} initializers, {missing} missing")


def fill(onnx_path, values, suffix="filled"):
    """Writes `values` (first-use order) into a copy of the export; returns its path."""
    import onnx
    from onnx import numpy_helper

    model = onnx.load(onnx_path)
    inits = list(model.graph.initializer)
    if len(inits) != len(values):
        sys.exit(f"{len(inits)} initializers, {len(values)} values")
    for init, value in zip(inits, values):
        if value is None:
            sys.exit(f"no value for {init.name}")
        value = np.array(value, dtype=np.float32, order="C")  # ascontiguousarray makes 0-d 1-d
        if tuple(init.dims) != value.shape:
            sys.exit(f"{init.name}: export {tuple(init.dims)}, value {value.shape}")
        init.CopyFrom(numpy_helper.from_array(value, init.name))
    out = re.sub(r"\.onnx$", f".{suffix}.onnx", onnx_path)
    onnx.save(model, out)
    return out


def random_values(onnx_path, seed=0):
    """Fan-in scaled random weights (BatchNorm statistics and affine near identity)."""
    rng = np.random.default_rng(seed)
    values = []
    for name, shape in initializers(onnx_path):
        if name.endswith(".mean"):
            v = rng.normal(0, 0.1, shape)
        elif name.endswith(".var"):
            v = rng.uniform(0.5, 1.5, shape)
        elif name.endswith(".scale"):
            v = rng.uniform(0.2, 0.6, shape)  # keeps deep residual stacks from growing
        elif name.endswith(".bias") or len(shape) <= 1:
            v = rng.normal(0, 0.1, shape)
        elif "Linear" in name and len(shape) == 2:
            v = rng.normal(0, 1 / np.sqrt(shape[0]), shape)  # [in, out]
        else:
            fan_in = int(np.prod(shape[1:]))
            v = rng.normal(0, 1.0 / np.sqrt(fan_in), shape)
        values.append(v.astype(np.float32))
    return values


def random_fill(onnx_path, seed=0):
    """Returns (patched path, values in first-use order)."""
    values = random_values(onnx_path, seed)
    return fill(onnx_path, values, suffix=f"s{seed}"), values


class Stream:
    """Hands out the initializer values in first-use order to an own transcription."""

    def __init__(self, values, names=None):
        self.values, self.names, self.index = list(values), names, 0

    def take(self, shape=None):
        value = self.values[self.index]
        if shape is not None and tuple(value.shape) != tuple(shape):
            name = self.names[self.index] if self.names else self.index
            raise ValueError(f"initializer {name}: {value.shape}, transcription wants {shape}")
        self.index += 1
        return value

    def done(self):
        assert self.index == len(self.values), f"used {self.index} of {len(self.values)}"


def run(onnx_path, **feeds):
    """Runs the model in onnxruntime; returns output name -> array."""
    import onnx
    import onnxruntime as ort

    options = ort.SessionOptions()
    nodes = onnx.load(onnx_path, load_external_data=False).graph.node
    if any(n.op_type == "ScatterND" and any(a.name == "reduction" for a in n.attribute)
           for n in nodes):
        options.intra_op_num_threads = 1  # wrong with repeated indices on several (interop §4.3)
    session = ort.InferenceSession(onnx_path, options, providers=["CPUExecutionProvider"])
    names = [o.name for o in session.get_outputs()]
    return dict(zip(names, session.run(None, {k: np.asarray(v) for k, v in feeds.items()})))


def image(path, height, width, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225),
          scale=1 / 255, bgr=False):
    """NCHW float32 batch of one image, resized bilinearly (PIL)."""
    from PIL import Image

    img = Image.open(path).convert("RGB").resize((width, height), Image.BILINEAR)
    x = np.asarray(img, dtype=np.float32)
    if bgr:
        x = x[..., ::-1]
    x = (x * scale - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def report(label, ours, reference, atol=1e-4, rtol=1e-3):
    ours = np.asarray(ours, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if ours.shape != reference.shape:
        print(f"{label}: SHAPE {ours.shape} vs {reference.shape}")
        return False
    diff = np.abs(ours - reference)
    ok = bool(np.all(diff <= atol + rtol * np.abs(reference)))
    worst = np.unravel_index(int(np.argmax(diff)), diff.shape) if diff.size else ()
    print(f"{label}: {'OK' if ok else 'DIFF'} max {diff.max() if diff.size else 0:.3g} at {worst},"
          f" ref range [{reference.min() if reference.size else 0:.3g},"
          f" {reference.max() if reference.size else 0:.3g}]")
    return ok
