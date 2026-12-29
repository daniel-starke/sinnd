---
name: Sparse Transformer
aliases: [Sparse Transformers, Sparse Attention]
authors: [Rewon Child, Scott Gray, Alec Radford, Ilya Sutskever]
organization: [OpenAI]
published: 2019-04-23
field: language
fields: [generative/image, audio]
tags: [transformer, decoder-only, autoregressive, sparse-attention, factorized-attention, long-context, image-generation, audio, density-estimation]
parameters:
  CIFAR-10: 59M
  Enwik8: 95M
  ImageNet-64: 152M
  Classical music: 152M
license: MIT (distribution_augmentation, code of the CIFAR-10 model)
sinnd: faithful
---

# Sparse Transformer

The Sparse Transformer replaces dense self-attention with factorized sparse patterns whose cost
grows as `O(n √n)`, so one decoder-only transformer architecture models sequences of tens of
thousands of bytes — images, text and raw audio — and sets the density-modelling state of the art on
Enwik8, CIFAR-10 and ImageNet-64 in 2019.

## Purpose and applications

Autoregressive transformers were limited by attention: `n` positions cost `n²` weightings per layer,
which becomes intractable for sequences of tens of thousands of bytes. The paper starts from an
observation (Fig. 2): most layers of a dense 128-layer network trained on CIFAR-10 learn sparse
attention maps, many of them local or split into a row and a column pattern, so a fixed sparse
pattern may cost much less without losing much. It then factorizes attention into two steps — one
local, one strided or over block summaries — chosen so that any two positions are still connected by
a path of two steps, which keeps the global receptive field of a transformer layer while cutting the
work to `O(n √n)`.

That trade-off is what made transformers viable for byte-level generation of images and audio, and
the factorized patterns became a reference point for later long-context attention such as the
sliding windows of Longformer, BigBird and Mistral. The transformer of DALL·E is a 64-layer sparse
transformer of this family.

## Key innovations

- **Factorized self-attention**: `p` attention steps whose index sets `A¹, …, Aᵖ` each hold about
  `n^(1/p)` positions, chosen so that every input reaches every later output over `p` steps (§4.2).
  The cost is `O(n · n^(1/p))` instead of `O(n²)`, `O(n √n)` for the paper's `p = 2`, and the
  receptive field stays global.
- **Strided pattern**: `A¹ᵢ = {t, …, i}` with `t = max(0, i - l)` plus
  `A²ᵢ = {j : (i - j) mod l = 0}` (§4.3, Fig. 3b) — a band and every `l`-th column, for data with a
  periodic structure such as images (rows of pixels) and music.
- **Fixed pattern**: `A¹ᵢ = {j : ⌊j/l⌋ = ⌊i/l⌋}` plus the last `c` columns of every block,
  `A²ᵢ = {j : j mod l ∈ {l - c, …, l - 1}}` (§4.3, Fig. 3c) — a few summary cells per block that
  every later block can read, for data without periodic structure such as text.
- **Three ways to spend `p`**: one pattern per residual block in a cycle (Eq. 6, the released
  models), one head over the union of the sets (merged, Eq. 7), or one pattern per head with
  `1/nh`-wide matrices (Eq. 8).
- **Deep pre-activation residual block**: `Hₖ = Hₖ₋₁ + a + b` with `a = attention(norm(H))` and
  `b = ff(norm(H + a))`, GELU `x ⊙ sigmoid(1.702 x)` and the output projections of both sub-layers
  scaled by `1/√(2N)` at initialization (§5.2), for stacks of more than a hundred layers.
- **Memory instead of compute**: recomputing the attention and feed-forward blocks in the backward
  pass (§5.4), block-sparse GPU kernels whose softmax is fused (§5.5) and mixed-precision training
  (§5.6).

## Architecture

One stream of byte embeddings plus position embeddings passes through `N` identical residual blocks
and a final layer norm, and an unbiased projection emits one categorical distribution per byte. In
the CIFAR-10 model the position embeddings are *data* embeddings (Eq. 15): a row, a column and a
channel table, chosen by the position of the byte in the 32x32x3 image, added to the byte embedding.
Because byte `i` is predicted from the bytes before it, the sequence moves one place to the right
before the blocks and a learned vector takes the first place.

| Stage | Operation | Output shape |
|---|---|---|
| Input | 3,072 raw bytes of one image (32x32x3, row-major) | `[N, 3072]` |
| Embedding | byte table plus row, column and channel tables (Eq. 15) | `[N, 3072, 256]` |
| Shift | the learned start vector, then the first 3,071 embeddings | `[N, 3072, 256]` |
| 128 blocks | 32 cycles of `strided, local, local, local`: norm, 2-head attention over a 96-position pattern with half-width queries and keys, residual; norm, 256→512→256 GELU network, residual | `[N, 3072, 256]` |
| Head | final layer norm (eps 1e-6), unbiased projection to 256 byte logits | `[N, 3072, 256]` |

The reference variant is the CIFAR-10 model of §7.1, for which weights were released later as
`c10-58m-baseline`: `d = 256`, 128 blocks, 2 heads, `qk_ratio` 0.5, `mlp_multiple` 2.0,
`local_attn_ctx` 96, vocabulary 256. At 3,072 bytes the strided pattern splits the sequence into 32
blocks of 96, so its transposed form is a causal attention over 32 positions per offset.

## Features

- Byte in, byte distribution out: no tokenizer, one vocabulary of 256 for text, images and audio;
  3,072 tokens of CIFAR-10, 12,288 of Enwik8, 65,536 to 1,048,576 of music at 12 kHz.
- `O(n √n)` attention and a global receptive field in two steps; the paper trains models of 3M
  parameters at 1,048,576 tokens up to 300M at 12,288.
- Unconditional sampling at temperature 1.0 (Fig. 1 and 5); no conditioning, no task head and no
  other graph at inference besides the dense (or block-sparse) attention kernels.
- Training in half precision with weights stored in single precision; only sampling casts queries
  and keys to single precision, since their product can overflow (§5.6). Recomputation of the blocks
  keeps the activation memory of very deep stacks low enough for a V100.
- Weights of the CIFAR-10 model are available: the authors' follow-up work on distribution
  augmentation (ICML 2020) released `c10-58m-baseline.npz` (715 MB), a model of the same 59M
  configuration trained without augmentation, with the TensorFlow code that builds and evaluates it.

## Compute and data

- **Training data:** CIFAR-10 (48,000 train and 2,000 validation images in the release's split),
  Enwik8 (first 90M bytes train, last 10M validation and test), downsampled ImageNet-64 and the
  classical music corpus of Dieleman et al. at 12 kHz.
- **Training cost:** Adam with a 5,000-step linear warm-up, gradient clipping 1.0, weight decay 0.01
  and a cosine learning-rate decay on 8 V100s unless noted; the ImageNet-64 model trained for seven
  days on 64 V100s (§6-7.3).
- **Results:** CIFAR-10 2.80 bits per byte (2.798 ± 0.004 over three seeds; PixelSNAIL 2.85) at 59M
  parameters and a training iteration of 0.38 s against 0.54 s for dense attention at 3,072 tokens
  (Table 1-2); Enwik8 0.99 bits per byte (0.992 ± 0.001) at 95M with the fixed pattern, matching a
  Transformer-XL of more than twice the size, at 0.55 s per iteration against 1.31 s for dense
  attention (Tables 1-2); ImageNet-64 3.44 (SPN 150M 3.52) at 152M; classical music 1.97 bits per
  byte at 152M and 65,536 tokens, 2.99 at 3M and 1,048,576 tokens (Table 4).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Enwik8 model | 2019 | fixed pattern, 30 layers, 8 heads, `d = 512`, stride 128, `c = 32`, merged heads, 0.99 bpb | — |
| ImageNet-64 | 2019 | strided pattern, 48 layers, 16 heads, `d = 512`, stride 128, 12,288 tokens, 152M | — |
| ImageNet-64, 300M | 2019 | twice the layers, used for the paper's samples (Fig. 5) | — |
| Classical music | 2019 | 65,536-token context, and 262,144 / 1,048,576 tokens at reduced capacity (Table 4) | — |
| Merged heads | 2019 | Eq. 7: one attention over the union of both index sets | — |
| Per-head patterns | 2019 | Eq. 8: one pattern per head, matrices `1/nh` as wide | — |
| Image Transformer | 2018 | local 1-D and 2-D windows for image generation, no global path | — |
| Longformer | 2020 | band plus dilated band plus global tokens over 4,096-token documents | [Longformer](longformer.md) |
| BigBird | 2020 | band, global tokens and random block attention | — |
| Mistral 7B | 2023 | the sliding window alone, with a rolling cache for constant memory | [Mistral 7B](mistral.md) |

## Lineage

- **Predecessors:** [Transformer](transformer.md) (the decoder-only block and the attention it
  factorizes), [PixelCNN](pixelcnn.md) and Image Transformer (autoregressive image generation and
  local attention), Deeper Self-Attention (Al-Rfou et al., 2018) and
  [Transformer-XL](transformer-xl.md) (deep and long-context language modelling).
- **Successors:** [Longformer](longformer.md), BigBird, ETC and the long-context encoder line;
  [DALL·E](dall-e.md) (a 64-layer sparse transformer over image tokens); the sliding-window decoders
  of [Mistral](mistral.md) and the local layers of later hybrid models.

## Strengths and weaknesses

### Strengths

- `O(n √n)` attention with an exact global receptive field in two steps: a position 3,000 tokens
  away is two hops away, not out of range as with a plain window.
- Better density estimates than dense attention at the same size on the datasets where both were
  trained — 2.80 against 2.82 bits per byte on CIFAR-10 — at 70 % of the iteration time.
- One architecture for bytes of text, pixels and audio, with the pattern chosen per modality rather
  than the network.
- The residual block and initialization changes apply to any deep transformer, sparse or not; the
  dense 128-layer baseline of the paper uses them too.

### Weaknesses

- The pattern is fixed per dataset and must be chosen by hand: strided attention failed on Enwik8
  (1.13 against 0.99 bits per byte for the fixed pattern), and text needed the fixed pattern with
  merged heads.
- The speed needs custom block-sparse GPU kernels; the same function written as a dense masked
  attention still computes all `n²` scores.
- The paper's own repository is archived and holds only the attention kernels, and of the paper's
  models only the CIFAR-10 configuration has public weights.
- Connection is only through two steps: an exact long-range comparison or copy that a single dense
  layer could make needs the intervening summary positions to carry the information.
- Data embeddings tie the model to a fixed grid and ordering, and the sampling loop needs one graph
  step per byte.

## SiNND

```sinnd
import std.nn

layer SparseAttention(x: [N, T, D]; heads: int, context: int, pattern: enum(:local, :strided))
    -> (y: [N, T, D]) {
    """
    One of the two steps of the factorized attention (paper §4.3). `:local` lets a byte read the
    `context` bytes before it, `:strided` every `context`-th byte before it. Together they connect
    every pair of positions. Queries and keys are half as wide as the values.
    """
    q = Linear(x, out=D / 2)
    k = Linear(x, out=D / 2)
    v = Linear(x, out=D)
    if pattern == :strided {
        # the released code transposes the two parts of the position, so that the stride becomes
        # a neighborhood and the causal mask is the usual one
        q = Rearrange(q, [N, (blocks, context), E], [(N, context), blocks, E])
        k = Rearrange(k, [N, (blocks, context), E], [(N, context), blocks, E])
        v = Rearrange(v, [N, (blocks, context), D], [(N, context), blocks, D])
    }
    a = ScaledDotProductAttention(q, k, v; heads, causal=true,
                                  window=ifelse(pattern == :local, context, nothing))
    if pattern == :strided {
        a = Rearrange(a, [(N, context), blocks, D], [N, (blocks, context), D])
    }
    y = Linear(a, out=D)
}

layer SparseBlock(x: [N, T, D]; heads: int, context: int, hidden: int,
                  pattern: enum(:local, :strided)) -> (y: [N, T, D]) {
    """
    Residual block of §5.2: both the attention and the feed-forward network read a normalized
    state and are added at the end, so the gradient of every block comes straight from the output.
    """
    a = SparseAttention(LayerNorm(x); heads, context, pattern)
    b = MLP(LayerNorm(x + a); hidden, act=QuickGELU)
    y = x + a + b
}

model SparseTransformer(@dtype(:int64) bytes: [N, T]; dim: int = 256, layers: int = 128,
                        heads: int = 2, hidden: int = 512, context: int = 96, size: int = 32,
                        channels: int = 3, vocab: int = 256) -> (logits: [N, T, vocab]) {
    """
    The CIFAR-10 model of §7.1 (released as `c10-58m-baseline`): an image is the sequence of its
    3,072 bytes in the order row, column, colour, and `logits[:, i]` scores byte `i` from the
    bytes before it. The attention patterns of the blocks repeat as strided, local, local, local.
    `T` must be a multiple of `context`.
    """
    param start: [1, 1, dim]
    """The state of the first byte, which has no predecessor (`sos` of the released code)."""
    pixel = FloorDiv(arange(T), channels)
    x = Embedding(bytes; num=vocab, dim)
    group "Positions" {
        x = x .+ Embedding(FloorDiv(pixel, size); num=size, dim)
        x = x .+ Embedding(Mod(pixel, size); num=size, dim)
        x = x .+ Embedding(Mod(arange(T), channels); num=channels, dim)
    }
    # byte `i` is predicted from the bytes before it, so the sequence moves one place to the right
    x = Concat(Expand(start, [N, 1, dim]), x[:, 0:T - 1], axis=1)
    for i in 0:layers {
        if i % 4 == 0 {
            x = SparseBlock(x; heads, context, hidden, pattern=:strided)
        } else {
            x = SparseBlock(x; heads, context, hidden, pattern=:local)
        }
    }
    logits = Linear(LayerNorm(x, eps=1e-6), out=vocab, use_bias=false)
}
```

- **Fidelity:** faithful to the released `c10-58m-baseline`, the CIFAR-10 model of §7.1 with the
  hyper-parameters `c10-58m` (= `c10_sparse`) of `hyperparams.py`: 59,196,928 parameters, as many as
  the checkpoint, the paper's "59M" of Table 1 for 2.80 bits per byte. Per block 461,312 (attention
  197,376, feed-forward 262,912, two layer norms 1,024), the 128 blocks 59,047,936, the embeddings
  82,688 (65,536 bytes, 8,192 rows, 8,192 columns, 768 channels), the start vector 256, the final
  layer norm 512 and the logits 65,536.
- **Start vector and shift:** byte `i` is predicted from the bytes before it, so the released code
  concatenates a learned `sos` vector of shape `[1, 1, dim]` with the embeddings of the first
  `T - 1` bytes (`sos_token/sos` in `train.py`); the block does the same with `Expand` and `Concat`.
  Without that shift the model would read the byte it predicts.
- **Patterns:** `:local` is `A¹` as `ScaledDotProductAttention`'s causal `window = context`, i.e.
  the keys `i - context < j <= i`; the release's `b` mode masks with `ctx = min(n - 1, bandwidth -
  1)`, the same `context` keys. The paper's prose writes `A¹ᵢ = {t, …, i}` with `t = max(0, i - l)`,
  which is one key more. `:strided` is `A² = {j : (i - j) mod context = 0, j <= i}`, written as the
  `strided_transpose` of the archived code: `Rearrange` makes the `context`-position blocks the
  batch and the block index the sequence, so a causal attention there keeps `j = b' · context + r`
  with `b' <= b`. `T` must therefore be a multiple of `context` (32 blocks at 3,072). `context = 96`
  is the release's `local_attn_ctx`; the paper only says "close to `√n`", which would be 55 for
  3,072.
- **Cycle:** one pattern per residual block, `strided, local, local, local` (Eq. 6), exactly
  `attention_layers = 'bT,b,b,b'` of the release. The merged variant (Eq. 7) and one pattern per
  head (Eq. 8) are not in the block; the 150M CIFAR-10 and ImageNet-64 models of the release cycle
  layers as well, as `b,bT,b,b`. The fixed pattern of the text model, `A¹ᵢ = {j : ⌊j/l⌋ = ⌊i/l⌋}`
  and `A²ᵢ = {j : j mod l ∈ {l - c, …, l - 1}}` with `c = 32`, is left out as well.
- **Widths and embeddings:** `qk_ratio` 0.5 makes queries and keys 128 channels (64 per head) and
  values 256, and the scores are divided by `√64` of the head width, as the release does;
  `mlp_multiple` 2.0 makes the network 512 wide and its activation is `quick_gelu`,
  `x · sigmoid(1.702 x)`. Positions are the three data embeddings of Eq. 15, from `arange`,
  `FloorDiv` and `Mod` on the sequence index; the release transposes CIFAR-10 to 32x32x3 before
  flattening, so `i = (row · 32 + col) · 3 + channel`. The CIFAR-10 files themselves are
  channel-planar, so raw batches need that transpose outside the graph.
- **Initialization and training, left out:** `post_w` and `mlp_w2` are scaled by `1/√(2N)` (the
  release multiplies the variances by `0.5 / n_layer`), the byte table with a standard deviation of
  0.01 and the logit matrix with zeros; residual dropout 0.25, weight decay 0.01, the 140 training
  epochs of the release (120 in the paper), mixed precision, recomputation and the block-sparse
  kernels are training-time, not graph.
- **Std ops:** `Linear`, `Rearrange`, `ScaledDotProductAttention`, `LayerNorm`, `MLP`, `QuickGELU`,
  `FloorDiv`, `arange`, `Embedding`, `Mod`, `Concat`, `Expand`.
- **Local layers:** `SparseAttention` (one of the two factorized steps) and `SparseBlock` (norm,
  attention, norm, feed-forward, both added to the input).
- **ONNX:** exports with `sinnd-onnx` at opset 23 / IR 11 in 5,535 nodes: the strided layers are 32
  `Attention` nodes, the 96 windowed ones a masked `Softmax` over all scores, so the graph does not
  save their work. With the moving average of the released `c10-58m-baseline` weights, which the
  release evaluates with, the export in onnxruntime matches a transcription of `train.py` within
  1.4e-4 on logits of range −16 to 28, and an 8-layer, 16-wide copy with random weights within
  2.6e-7 for three geometries. The first 256 test images of CIFAR-10 cost 2.80 bits per byte, the
  value the paper reports for the whole test set.

## References

- **Paper:** Rewon Child, Scott Gray, Alec Radford, Ilya Sutskever, "Generating Long Sequences with
  Sparse Transformers", 2019. <https://arxiv.org/abs/1904.10509>
- **Code:** <https://github.com/openai/sparse_attention> (archived, no license; `attention.py` holds
  `get_attn_mask` and `strided_transpose`)
- **Reference implementation:** <https://github.com/openai/distribution_augmentation> (`train.py`
  builds the model, `hyperparams.py` holds `c10-58m`, MIT), with the released weights
  <https://openaipublic.blob.core.windows.net/distribution-augmentation-assets/models/c10-58m-baseline.npz>
- **Further reading:** Niki Parmar et al., "Image Transformer", ICML 2018,
  <https://arxiv.org/abs/1802.05751>; Iz Beltagy et al., "Longformer: The Long-Document
  Transformer", 2020, <https://arxiv.org/abs/2004.05150>; Manzil Zaheer et al., "Big Bird:
  Transformers for Longer Sequences", NeurIPS 2020, <https://arxiv.org/abs/2007.14062>; Heewoo Jun
  et al., "Distribution Augmentation for Generative Modeling", ICML 2020,
  <https://proceedings.mlr.press/v119/jun20a.html>
