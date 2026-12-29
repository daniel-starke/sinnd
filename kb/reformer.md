---
name: Reformer
aliases: [The Efficient Transformer]
authors: [Nikita Kitaev, Łukasz Kaiser, Anselm Levskaya]
organization: [Google Research]
published: 2020-01-13
venue: ICLR 2020
field: language
tags: [transformer, self-attention, sparse-attention, lsh, locality-sensitive-hashing, reversible, revnet, long-context, autoregressive, language-model]
parameters:
  reformer-crime-and-punishment: 2.7M
  enwik8 (12 layers): 209M
license: Apache-2.0
sinnd: faithful
---

# Reformer

Reformer keeps the Transformer block but makes it trainable on sequences of 64K tokens: attention
only compares a query with the keys that hash into its locality-sensitive bucket, and the layers are
reversible, so the activations of a layer are recomputed from the next one instead of being stored.

## Purpose and applications

A Transformer's memory grows with three factors (§1): the activations of every layer
(`b · l · d_model` per layer), the wide intermediate vector of the feed-forward network
(`b · l · d_ff`), and the quadratic attention matrix (`b · n_h · l²`). For a 16-layer big
Transformer at 64K tokens the paper's count of activations alone is 16 GB (§3), which is why
long-context models were built by scaling the compute, not the context. Reformer attacks the three
factors separately and keeps the model architecture of Vaswani et al.: locality-sensitive hashing
(LSH) reduces attention to a few keys per query, reversible residual layers (RevNets) remove the
depth factor, and chunking the feed-forward network removes the `d_ff` factor so that one layer at a
time fits in memory. The result trains on a single accelerator core at a fraction of the cost (Table
3), and the individual pieces — shared query-key projections, reversible blocks, hashed attention,
axial position encodings — were picked up by later long-context models.

## Key innovations

- **LSH attention**: query and key vectors are hashed with an angular locality-sensitive hash,
  `h(x) = arg max([xR; -xR])` for a random rotation `R` (Andoni et al., 2015), so that nearby
  vectors share a bucket with high probability. Queries are then sorted by bucket and split into
  chunks of `m = 2 l / n_buckets`; every chunk attends to itself and to the chunk before, which
  replaces the dense `l × l` matrix by `O(l · m)` work and memory (§2).
- **Shared query-key projection and no self-attention**: queries and keys come from one weight
  matrix (`Q = K`) and the keys are length-normalized, which makes one hash serve both sides. The
  dot product of a vector with itself dominates in this setting, so a position may not attend to
  itself unless no other target is valid (§2, Figure 2); the causal mask then also removes the
  wraparound of the first chunk.
- **Multi-round hashing**: `n_rounds` independent rotations reduce the probability that similar
  items land in different buckets; the rounds run in parallel and their outputs are combined with
  the softmax weights of their log-partition functions (Eq. (6), Appendix A). Accuracy improves with
  the number of rounds, and evaluation can use more rounds than training: a model trained with four
  rounds reaches 99.9 % of the duplication task with four rounds, 100 % with eight and 91.9 % with
  one (Table 2).
- **Reversible layers**: a RevNet layer (Gomez et al., 2017) maps a pair `(x₁, x₂)` to
  `(y₁, y₂) = (x₁ + F(x₂), x₂ + G(y₁))` and is inverted by subtracting the residuals, with the
  attention as `F` and the feed-forward network as `G` (§3, Eq. (7)-(9)). Both halves have the width
  `d_model`, so a reversible Transformer has the same parameter count as the regular one, and
  activations are recomputed layer by layer in the backward pass instead of stored.
- **Chunked feed-forward and logits**: the feed-forward network is position-independent, so it is
  computed on `c` chunks of the sequence (Eq. (10)); the output log-probabilities are chunked once
  the vocabulary is larger than the width. Together with reversibility the activation memory becomes
  `max(b · l · d_model, b · n_h · l · n_r · (4 l / n_c)²)`, independent of depth (Table 3).
- **Axial (factorized) position encodings**: instead of one learned row per position, the position
  is written as a pair of indices and two embedding tables of `512 × 64` and `1024 × 192` rows are
  concatenated; 524,288 positions cost 229,376 values instead of 524,288 × 256, and the tables are
  sliced to the columns a batch needs (reference implementation).

## Architecture

Reformer is the pre-norm Transformer with three changes: the layer norms move inside the residual
branches, attention is local or hashed, and the position embedding is factorized. A reversible layer
holds two tensors of the model width; each layer normalizes the second half, runs the attention on
it, adds the result to the first half, normalizes that, and adds the feed-forward output to the
second half (Eq. (9)). The encoder concatenates the two halves at the end and applies one layer norm
over `2 · d_model`, which the LM head decodes. Reference variant:
`google/reformer-crime-and-punishment`, a decoder over SentencePiece tokens with 6 layers that
alternate local and LSH attention, width 256, 2 heads of 64, a 512-wide feed-forward network, chunks
of 64 tokens, 8,192 buckets (64 × 128), one hash round, an axial table of `512 × 1024` positions
with 64 + 192 dims, and a 320-piece vocabulary.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids and a padding mask, `T` a multiple of 64 | `[N, T]` |
| Embedding | 320-way table + factorized axial position encoding | `[N, T, 256]` |
| Reversible layers ×6 | `Y₁ = X₁ + Attn(X₂)`, `Y₂ = X₂ + FF(Y₁)`; attention alternates local and LSH | 2 × `[N, T, 256]` |
| Final norm | layer norm over the concatenation of both halves | `[N, T, 512]` |
| LM head | linear to the vocabulary, untied | `[N, T, 320]` |

Attention per layer: the projections of the normalized half, split into heads. A local layer uses
separate query, key and value matrices and attends to a chunk of 64 tokens and the chunk before. An
LSH layer uses one projection for query and key, hashes it into 8,192 buckets, sorts the sequence by
bucket, and attends within 64 sorted positions and the 64 before, with the causal mask expressed
over the *original* position indices of the sorted entries and the self-attention excluded. The
output projection of both layers has no bias and is added to the first half.

## Features

- 64K tokens of context with `O(l · n_rounds · (4 l / n_c)²)` attention memory (Table 1), i.e.
  linear in the length for fixed chunk size; the reference implementation chunks at 64 or 128
  tokens.
- Memory per layer is constant in depth: only the pair of activations and one layer's parameters are
  live, and parameters can be swapped to CPU when a layer is not computing.
- The hash assignment is data dependent and, with `hash_seed` unset, redrawn from the global RNG at
  every forward pass — the model is an ensemble over hashings during training, and results differ
  slightly between passes.
- Factorized position encodings: `512 × 1024` rows cover 524,288 positions at 229k parameters;
  positions beyond the sequence length stay unused, and the table is sliced to the needed columns.
- Released checkpoint for text generation: Dostoevsky's *Crime and Punishment* with a 320-piece
  SentencePiece table, trained with the authors' notebook and converted to
  `ReformerModelWithLMHead`; `transformers` also provides
  `ReformerForMaskedLM`/`ReformerForSequenceClassification` and cached incremental decoding with
  stored buckets.

## Compute and data

- **Training data:** enwik8 (100M characters) chunked into 64K-token subsequences, ImageNet 64x64,
  and WMT 2014 English-German; the ablations use 3-layer models with `d_model` 1024, `d_ff` 4096, 8
  heads and a batch of 8 sequences, trained with Adafactor on 8 TPU v3 cores (§5).
- **Training cost:** one 64K-token sequence costs what a regular Transformer spends on a much
  shorter one; the paper's 20-layer models train on a single core, where the Transformer baselines
  do not fit (Figure 5).
- **Results:** WMT 2014 En-De: reversible Transformer base after 100K steps 27.6 BLEU (27.4 / 26.9
  sacreBLEU uncased / cased), base after 500K steps without weight sharing 28.0 (27.9 / 27.4), big
  after 300K steps 29.1 (28.9 / 28.4), against Vaswani et al.'s 27.3 and 28.4 (Table 4). enwik8: a
  12-layer Reformer reaches 1.19 bits/dim after 20K steps with dropout 0.1, and 1.05 bits/dim with
  longer training (§5). Figures 3 and 5 show that shared query-key attention and reversible layers
  cost no accuracy, and that LSH attention keeps its speed as the length grows while full attention
  does not.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Reformer (base/big, WMT) | 2020 | reversible encoder-decoder, no LSH because the sentences are shorter than a chunk | — |
| Multi-round LSH | 2020 | `n_rounds` rotations, outputs weighted by their log-partition functions | — |
| Local attention layers | 2020 | the reference config's `attn_layers` picks `local` or `lsh` per layer | — |
| Routing Transformer | 2020 | k-means clustering of queries and keys instead of hashing | — |
| Performer / Linear Transformer | 2020 | kernel feature maps replace the hashing; linear attention without sorting | [Linear Transformer](linear-transformer.md) |
| BigBird | 2020 | window + global + random tokens, also linear in the length | — |
| Longformer | 2020 | sliding window plus task-chosen global tokens; no hashing and no reversibility | [Longformer](longformer.md) |
| Sparse Transformer | 2019 | fixed strided and fixed attention patterns, the sparse baseline Reformer approximates | [Sparse Transformer](sparse-transformer.md) |

## Lineage

- **Predecessors:** [Transformer](transformer.md) (the block and its wiring),
  [Sparse Transformer](sparse-transformer.md) (sparse attention patterns), RevNets (Gomez et al.,
  2017, reversible residual layers) and the angular LSH of Andoni et al. (2015).
- **Successors:** the efficient-attention line — Routing Transformer, Performer, Linformer, BigBird
  and [Longformer](longformer.md); shared query-key projections and hashed attention are still used
  in long-context decoders and retrieval models.

## Strengths and weaknesses

### Strengths

- Reduces all three memory factors of the Transformer at once, so a 20-layer model on 64K tokens
  trains on one core.
- Keeps the Transformer block: the same parameters, residual wiring and training recipe, and the
  reversible pair has the same parameter count as a regular layer.
- The number of hash rounds is a cost/accuracy knob that can be raised at evaluation time, and the
  paper's ablations show shared QK and reversibility cost nothing in accuracy.
- Factorized position encodings and chunked feed-forward make long sequences cheap without a new
  kernel.

### Weaknesses

- LSH attention is an approximation: with one round it misses keys that hash elsewhere, and the
  accuracy depends on the data distribution (Table 2: 52.5% for a full-attention model evaluated
  with one round against 100% with eight).
- The hash buckets and their sort are data dependent, so the graph is not static: caching,
  quantization and export need the buckets fixed, and the reference redraws the rotations per
  forward pass unless `hash_seed` is set.
- Reversible layers make the backward pass recompute activations, which costs time, and the
  implementation in the reference is a custom autograd function.
- Superseded on most benchmarks by dense long-context decoders with sliding windows, RoPE scaling
  and grouped-query attention, which keep exact attention.

## SiNND

```sinnd
import std.nn

layer WithPrevious(x: [N, H, B, C, E]) -> (y: [N, H, B, 2C, E]) {
    """Every chunk behind the chunk before it; the last chunk stands before the first one."""
    y = Concat(Concat(x[:, :, B - 1:B], x[:, :, 0:B - 1], axis=2), x, axis=3)
}

layer ChunkedAttention(q: [N, H, S, W], k: [N, H, S, W], v: [N, H, S, W],
                       @dtype(:int64) place: [N, H, S], visible: [N, H, S];
                       chunk: int, others: bool) -> (y: [N, H, S, W], total: [N, H, S]) {
    """
    Causal attention inside each chunk and to the chunk before it (paper, Equation 5). `place` is
    the position of every entry in the text. With `others` a token attends to itself only if it
    has no other target. `total` is the logarithm of the sum in the softmax.
    """
    query = Rearrange(place, [N, H, (B, chunk)], [N, H, B, chunk, 1])
    key = WithPrevious(query)'
    seen = WithPrevious(Rearrange(visible, [N, H, (B, chunk)], [N, H, B, chunk, 1]))'
    keys = WithPrevious(Rearrange(k, [N, H, (B, chunk), W], [N, H, B, chunk, W]))
    values = WithPrevious(Rearrange(v, [N, H, (B, chunk), W], [N, H, B, chunk, W]))
    scores = Rearrange(q, [N, H, (B, chunk), W], [N, H, B, chunk, W]) * keys'
    scores = Where((key .<= query) .& (seen .> 0), scores, -1e9)
    if others {
        scores = Where(key .== query, -1e5, scores)
    }
    y = Rearrange(Softmax(scores) * values, [N, H, B, chunk, W], [N, H, (B, chunk), W])
    top = Max(scores, axes=-1, keepdims=true)
    total = Reshape(log(Sum(exp(scores .- top), axes=-1, keepdims=true)) + top, [N, H, S])
}

layer LocalAttention(x: [N, T, D], visible: [N, T]; heads: int, width: int, chunk: int)
    -> (y: [N, T, D]) {
    """Attention between neighbors: the text is cut into chunks as it is."""
    q = Rearrange(Linear(x, out=heads * width, use_bias=false), [N, T, (heads, width)], [N, heads, T, width])
    k = Rearrange(Linear(x, out=heads * width, use_bias=false), [N, T, (heads, width)], [N, heads, T, width])
    v = Rearrange(Linear(x, out=heads * width, use_bias=false), [N, T, (heads, width)], [N, heads, T, width])
    place = Expand(arange(T), [N, heads, T])
    visible = Expand(Unsqueeze(visible, axis=1), [N, heads, T])
    (a, _) = ChunkedAttention(q, k / sqrt(width), v, place, visible; chunk, others=false)
    y = Linear(Rearrange(a, [N, heads, T, width], [N, T, (heads, width)]), out=D, use_bias=false)
}

layer NearestAxis(x: [S..., R]) -> (y: [S...]) {
    """The hash of the paper, `argmax([xR; -xR])`, of the rotated vectors `xR`."""
    y = ArgMax(Concat(x, -x, axis=-1), axis=-1)
}

layer HashedAttention(x: [N, T, D], visible: [N, T]; heads: int, width: int, chunk: int,
                      buckets: (int, int), rounds: int) -> (y: [N, T, D]) {
    """
    LSH attention (paper §2): queries and keys are the same vectors, so similar ones fall into the
    same bucket of a random hash. Sorted by bucket they are neighbors, and attention in chunks
    finds them. Several `rounds` of hashing are weighted by the sums of their softmax.
    """
    let (R, L) = (sum(buckets) ÷ 2, rounds * T)
    q = Rearrange(Linear(x, out=heads * width, use_bias=false), [N, T, (heads, width)], [N, heads, T, width])
    v = Rearrange(Linear(x, out=heads * width, use_bias=false), [N, T, (heads, width)], [N, heads, T, width])
    group "Hash" {
        rotated = q * random_normal(shape=[heads, width, rounds * R])
        rotated = Rearrange(rotated, [N, heads, T, (rounds, R)], [N, heads, rounds, T, R])
        (first, second) = Split(rotated, (buckets[0] ÷ 2, buckets[1] ÷ 2), axis=-1)
        bucket = NearestAxis(first) + buckets[0] * NearestAxis(second)
        bucket = Where(Rearrange(visible, [N, T], [N, 1, 1, T]) .> 0, bucket, prod(buckets))
        bucket = bucket .+ (prod(buckets) + 1) * Reshape(arange(rounds), [rounds, 1])
    }
    group "Sort by bucket" {
        order = ArgSort(Rearrange(bucket, [N, heads, rounds, T], [N, heads, (rounds, T)]))
        place = Mod(order, T)
        rows = Expand(Unsqueeze(place, axis=3), [N, heads, L, width])
        sq = GatherElements(q, rows, axis=2)
        sv = GatherElements(v, rows, axis=2)
        seen = GatherElements(Expand(Unsqueeze(visible, axis=1), [N, heads, T]), place, axis=2)
    }
    k = sq ./ sqrt(Mean(sq .* sq, axes=-1, keepdims=true) .+ 1e-6) / sqrt(width)
    (a, total) = ChunkedAttention(sq, k, sv, place, seen; chunk, others=true)
    group "Back to the text" {
        back = ArgSort(order)
        a = GatherElements(a, Expand(Unsqueeze(back, axis=3), [N, heads, L, width]), axis=2)
        a = Rearrange(a, [N, heads, (rounds, T), width], [N, heads, rounds, T, width])
        weight = Reshape(GatherElements(total, back, axis=2), [N, heads, rounds, T, 1])
        a = Sum(a .* Softmax(weight, axis=2), axes=2)
    }
    y = Linear(Rearrange(a, [N, heads, T, width], [N, T, (heads, width)]), out=D, use_bias=false)
}

model Reformer(@dtype(:int64) ids: [N, T], @dtype(:int64) mask: [N, T]; vocab: int = 320,
               dim: int = 256, layers: int = 6, heads: int = 2, width: int = 64,
               hidden: int = 512, chunk: int = 64, buckets: (int, int) = (64, 128),
               rounds: int = 1, grid: (int, int) = (512, 1024), first: int = 64)
    -> (logits: [N, T, vocab]) {
    """
    Language model trained on "Crime and Punishment": reversible layers (paper §3) with local and
    LSH attention in turn. `T` is a multiple of `chunk`; tokens with `mask` 0 are padding. A
    position `p` is the pair of row `p ÷ grid[1]` and column `p % grid[1]`, each with a table.
    """
    visible = Where(mask .== 0, 0.0, 1.0)
    row = Embedding(FloorDiv(arange(T), grid[1]); num=grid[0], dim=first)
    column = Embedding(Mod(arange(T), grid[1]); num=grid[1], dim=dim - first)
    x2 = Embedding(ids; num=vocab, dim) .+ Concat(row, column, axis=-1)
    x1 = x2
    for i in 0:layers {
        # invertible: x2 = y2 - F(y1), x1 = y1 - A(x2)
        h = LayerNorm(x2, eps=1e-12)
        if i % 2 == 0 {
            x1 = x1 + LocalAttention(h, visible; heads, width, chunk)
        } else {
            x1 = x1 + HashedAttention(h, visible; heads, width, chunk, buckets, rounds)
        }
        x2 = x2 + MLP(LayerNorm(x1, eps=1e-12); hidden, act=ReLU)
    }
    logits = Linear(LayerNorm(Concat(x1, x2, axis=-1), eps=1e-12), out=vocab)
}
```

- **Fidelity:** faithful to `google/reformer-crime-and-punishment` (`ReformerModelWithLMHead`):
  2,748,224 parameters = the checkpoint's 2,748,544 minus the unused `lm_head.bias` (320), a
  duplicate that the tied-weight bookkeeping keeps beside the `decoder.bias` the model uses. Widths,
  layers, head size, feed-forward width, chunk length, bucket factors, axial shape and layer-norm
  eps are those of the release; `first + (dim - first)` is the split of the axial dimensions. Left
  out: dropout (identity at inference), the cached decoding of the reference and the memory-only
  machinery — the chunked feed-forward, the parameter swapping and the reversible backward pass,
  which change nothing in the forward equations but are why the paper fits 20 layers on one core.
  `T` must be a multiple of `chunk` and larger than it; the reference pads to that and falls back to
  dense attention for shorter inputs.
- **Hashing:** the rotations are drawn by `random_normal` inside the layer, like the reference,
  which redraws them at every forward pass unless `hash_seed` is set. The 8,192 buckets are the two
  factors 64 and 128 of the release: each half of the rotation gives an `argmax([xR; -xR])`, and the
  two are combined as `b₆₄ + 64 · b₁₂₈`. Padding goes into a bucket of its own, and every round gets
  its own range of bucket numbers, so one sort orders all rounds at once.
- **Sorting:** `ArgSort` is stable, so positions in one bucket keep their order, as
  `_stable_argsort` of the reference ensures. The permutation and its inverse are applied with
  `GatherElements` along the sequence axis, which `Gather` cannot do per batch and head. The rounds
  are weighted by `Softmax` over the logarithms of their softmax sums, the combination of Equation
  6.
- **Masks:** the causal mask compares the original positions of the sorted entries, and a token may
  attend to itself only if nothing else is left (`-1e5` against `-1e9` for the rest, the float32
  values of the reference); `-inf` would make a row of only masked keys a NaN.
- **Keys:** the LSH keys are the queries, normalized by their length and divided by `√W`; local
  attention has its own key projection and only divides.
- **Std ops:** `Concat`, `Rearrange`, `Where`, `Softmax`, `Max`, `Reshape`, `log`, `Sum`, `exp`,
  `Linear`, `Expand`, `arange`, `Unsqueeze`, `sqrt`, `ArgMax`, `random_normal`, `Split`, `ArgSort`,
  `Mod`, `GatherElements`, `Mean`, `Embedding`, `FloorDiv`, `LayerNorm`, `MLP`, `ReLU`.
- **Local layers:** `WithPrevious` (a chunk with the chunk before it), `ChunkedAttention` (the
  attention of both kinds, with the logarithm of its softmax sum), `NearestAxis` (the hash),
  `LocalAttention` and `HashedAttention`.
- **ONNX:** exports with `sinnd-onnx` at opset 23 / IR 11 in 580 nodes (81 `Reshape`, 49 `MatMul`,
  15 `GatherElements`, 9 `Softmax`). With the released weights and the rotations of a fixed seed fed
  into the graph, the export in onnxruntime matches `ReformerModelWithLMHead` within 3.1e-5 on
  logits of range −41 to 24 at `T` = 128, 512 and 2,048 for three hash seeds, with the same argmax
  everywhere, and a 4-layer, 32-wide copy within 2.4e-6 with one hash round. With four rounds that
  copy differs by up to 5.6e-3 at the first positions, where every key but the token itself is
  masked and the rounds are weighted by nearly equal sums. Greedy continuation of *"A few months
  later"* gives English prose in the style of the training text.

## References

- **Paper:** Nikita Kitaev, Łukasz Kaiser, Anselm Levskaya, "Reformer: The Efficient Transformer",
  ICLR 2020. <https://arxiv.org/abs/2001.04451>
- **Code:** <https://github.com/google/trax/tree/master/trax/models/reformer> (Apache-2.0)
- **Reference implementation:** `ReformerModelWithLMHead` in Hugging Face `transformers` with the
  released checkpoint <https://huggingface.co/google/reformer-crime-and-punishment>
- **Further reading:** Aidan N. Gomez, Mengye Ren, Raquel Urtasun, Roger B. Grosse, "The Reversible
  Residual Network: Backpropagation Without Storing Activations", NeurIPS 2017,
  <https://arxiv.org/abs/1707.04585>; Alexandr Andoni, Piotr Indyk, Thijs Laarhoven, Ilya
  Razenshteyn, Ludwig Schmidt, "Practical and Optimal LSH for Angular Distance", NeurIPS 2015,
  <https://arxiv.org/abs/1509.02897>; Aurko Roy, Mohammad Saffar, Ashish Vaswani, David Grangier,
  "Efficient Content-Based Sparse Attention with Routing Transformers", TACL 2021,
  <https://arxiv.org/abs/2003.05997>
