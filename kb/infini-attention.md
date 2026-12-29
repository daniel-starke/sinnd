---
name: Infini-attention
aliases: [Infini-Transformer]
authors: [Tsendsuren Munkhdalai, Manaal Faruqui, Siddharth Gopal]
organization: [Google]
published: 2024-04-10
field: language
fields: [sequence]
tags: [transformer, decoder-only, attention, linear-attention, compressive-memory, segment-recurrence, delta-rule, long-context, streaming, language-model, autoregressive]
parameters:
  Small LM (12 layers, §4.2): 266.9M
  LLM for passkey retrieval: 1B
  LLM for book summaries: 8B
sinnd: simplified
---

# Infini-attention

Infini-attention adds a compressive memory to the vanilla attention layer: the query, key and value
projections of the current segment also read and update a fixed-size per-head associative matrix,
and a learned scalar gate per head mixes the long-term memory with the exact local causal attention
inside the segment. This keeps the Transformer's quadratic cost only inside a segment while carrying
a bounded state across arbitrarily many segments, which the paper uses to adapt 1B and 8B language
models to a 1M-token passkey task and 500K-token book summarization.

## Purpose and applications

Standard self-attention stores a key and a value for every token, so its key-value cache grows with
the context and its compute with the square of it. Long-context work either restricts attention to a
local window, adds a sparse pattern, compresses old activations into a summary, or replaces softmax
attention by a linear kernel with a constant state. Infini-attention keeps a segment of exact causal
attention so short-range modeling is unchanged, and writes every segment's keys and values into an
associative matrix memory with linear-attention retrieval. The memory is bounded at
`d_key × (d_value + 1)` values per head and layer, independent of the length, and the same layer can
process a text in a streaming fashion by passing the memory and its normalizer from one segment to
the next.

The two intended uses are training long-context language models from scratch (the PG19 and
arXiv-math experiments) and cheap continual pre-training of existing decoder LLMs (the 1B passkey
and 8B book-summarization experiments), because only the attention sublayer changes and the existing
query, key and value projections are reused.

## Key innovations

- **Compressive memory inside attention** (§3.1.2): each head keeps an associative matrix
  `M ∈ R^{d_key × d_value}` and a normalizer `z ∈ R^{d_key}`. The same unrotated `Q`, `K`, `V`
  projections used by dot-product attention serve the memory, so the layer adds no new projections
  and only one gate scalar per head. Retrieval is linear attention with the feature map
  `σ(x) = ELU(x) + 1` of Katharopoulos et al., `A_mem = σ(Q) M / (σ(Q) z)` (Eq. 7).
- **Segment-level recurrence** (§3.1.2, Eq. 8): a forward pass is cut into segments of `N` tokens
  (2,048 in the experiments). Segment `s` reads `M_{s-1}, z_{s-1}`, then adds its own bindings,
  `M_s = M_{s-1} + σ(K)^T V` and `z_s = z_{s-1} + Σ_t σ(K_t)`. The memory holds an unbounded context
  in a constant `d_key (d_value + 1)` state per head and layer (`1.6M` values for the 12-layer
  model, a 114x compression over the 65K-entry memory of Memorizing Transformers).
- **Delta update rule** (§3.1.2, Eq. 9): retrieve the value already stored for the current keys,
  subtract it from the new values, and write the error,
  `M_s = M_{s-1} + σ(K)^T (V - σ(K) M_{s-1} / (σ(K) z_{s-1}))`. A binding that the memory already
  has is not added again; the normalizer keeps the update of Eq. 8.
- **Gated long-term injection** (§3.1.2, Eq. 10):
  `A = sigmoid(β) ⊙ A_mem + (1 - sigmoid(β)) ⊙ A_dot` with one learned scalar `β` per head. After
  training the heads split into short-range heads (`sigmoid(β) ≈ 0`), memory heads (`≈ 1`) and mixed
  heads (`≈ 0.5`, Figure 3), and every layer keeps at least one short-range head.
- **Position embeddings only for local attention** (§4.1): the memory keys and queries receive no
  position embedding so the long-term memory stores position-free associations; position embeddings
  are applied to `Q` and `K` only after the memory read and update.

## Architecture

Reference variant: the small Infini-Transformer language model of §4.2, which follows the setup of
Memorizing Transformers — 12 decoder layers with 8 attention heads of 128 channels, a feed-forward
network with 4,096 hidden channels, segments of 2,048 tokens and training inputs of 32,768 tokens
(16 steps of the memory). The paper does not describe norms, activation, positions and vocabulary;
the table shows the choices of the block.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids | `[N, T]` |
| Embedding | 32,000-entry token table | `[N, T, 1024]` |
| 12 blocks | pre-norm; Infini-attention over 8 heads of 128 (`M` `[8, 128, 128]` and `z` `[8, 128]` per block), residual; norm and 4,096-wide feed-forward, residual | `[N, T, 1024]` |
| Final norm | RMS norm | `[N, T, 1024]` |
| Output | untied linear projection to the 32,000-token vocabulary | `[N, T, 32000]` |

Inside one Infini-attention layer the tokens are cut into segments and scanned in order with
`M = 0`, `z = 0`. For each segment, the memory read (Eq. 7) and the memory write with the linear
(Eq. 8) or delta (Eq. 9) update run on the unrotated projections; `z` accumulates
`Σ_t (ELU(K_t) + 1)` over the keys. Local causal scaled dot-product attention runs inside the
segment on the `Q`, `K` rotated with position embeddings. The per-head gate `sigmoid(β)` mixes the
two outputs (Eq. 10), the heads are concatenated, and one output projection gives the layer output
(Eq. 11).

## Features

- **Bounded memory, unbounded context:** the state per head and layer is `d_key × d_value` for `M`
  plus `d_key` for `z`, `132,096` values per layer and `1,585,152` (`1.6M`) for the 12-layer model;
  Memorizing Transformers with a memory of 65K tokens need 183M values, 114 times as many.
- **Plug-in adaptation:** the memory reuses the standard `Q`, `K`, `V` projections and adds one gate
  scalar per head, so replacing multi-head attention in an existing LLM needs no new weight
  matrices; continual pre-training adapts a 1B LLM on 4K inputs to 1M-token passkey retrieval and an
  8B LLM to 500K-token book summarization.
- **Streaming inference:** segments are processed one after another and only `M` and `z` pass
  between them, so long documents need constant memory and compute per token beyond the local
  segment window; gradients can be checkpointed per segment during training.
- **Exact local attention:** every segment still runs ordinary causal softmax attention over 2,048
  tokens, and the long-term context is injected through a per-head learned gate rather than
  replacing softmax attention everywhere.
- **Two update rules:** Linear (`M ← M + σ(K)^T V`) is the simplest; Linear + Delta also subtracts
  the currently stored value. The delta rule is slightly worse on PG19 (9.67 against 9.65) and
  better on arXiv-math (2.23 against 2.24), passkey at 1M (100/100/100 against 96/94/100 after
  fine-tuning) and BookSum (ROUGE 18.5 against 18.0).
- **No official code or weights:** the 1B and 8B language models that were adapted are not named.
  Several independent implementations exist.

## Compute and data

- **Training data:** PG19 books and arXiv-math for the small language models; PG19, arXiv-math and
  C4 documents longer than 4K tokens for continual pre-training of the 1B and 8B LLMs; synthetic
  passkey retrieval and the BookSum book-summarization benchmark for the long-context evaluations.
- **Training setup:** segment length `N = 2,048` in every attention layer; 32,768-token inputs for
  the small models (16 memory steps), increased to 100,000 tokens on arXiv-math. Adafactor with
  learning rate 0.01 (small models) or 1e-4 (LLM continual pre-training), 1,000-step warmup, cosine
  decay, batch 64 and gradient checkpointing after each segment. The 1B passkey setup continues
  pre-training on 4K inputs for 30K steps and fine-tunes on 5K inputs for 400 steps; the 8B model
  continues pre-training on 8K inputs for 30K steps and fine-tunes on 32K BookSum inputs, generating
  with temperature 0.5, top-p 0.95 and 1,024 decoding steps at 500K input.
- **Results (small models, Table 2):** average token-level perplexity PG19 9.65 (Linear) and 9.67
  (Linear + Delta), against 11.88 for Transformer-XL, 11.37 for Memorizing Transformers, 13.27 for
  RMT. On arXiv-math they reach 2.24 and 2.23, against 2.42, 2.26 and 2.55. Training on 100K-token
  sequences improves arXiv-math to 2.21 and 2.20.
- **Results (LLM adaptation):** 1B passkey retrieval after 400 fine-tuning steps on 5K inputs:
  Linear + Delta reaches 100/100/100 token-level accuracy at 1M tokens for a passkey at the
  start/middle/end (Linear 96/94/100). Without fine-tuning it finds only a passkey at the end
  (7/6/97). 8B BookSum: ROUGE overall 18.5 (Linear + Delta) and 18.0 (Linear), against 16.2 for
  BART, 16.9 for BART + Unlimiformer, 16.3 for PRIMERA and 17.2 for PRIMERA + Unlimiformer; summary
  quality rises as the input grows from 16K to 500K tokens (Figure 4).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Infini-attention (Linear) | 2024 | plain associative update `M ← M + σ(K)^T V`, no delta correction; PG19 9.65, arXiv-math 2.24, 1M passkey 96/94/100, BookSum 18.0 | — |
| 1B LLM adaptation | 2024 | multi-head attention of an existing 1B LLM replaced by Infini-attention, 4K continual pre-training and 5K passkey fine-tuning to 1M tokens | — |
| 8B LLM adaptation | 2024 | existing 8B LLM, 8K continual pre-training, 32K BookSum fine-tuning, evaluated at 500K tokens | — |
| Transformer-XL | 2019 | caches the previous segment's keys and values for every layer; memory grows with the window and attention covers `mem + segment` | [Transformer-XL](transformer-xl.md) |
| Memorizing Transformers | 2022 | kNN retrieval from a growing cache of past key/value pairs in one layer (65K tokens, 183M entries), no compression | — |
| Compressive Transformer | 2019 | compresses old cached states with a lossy network into a second cache whose size still depends on the segment window | — |
| Recurrent Memory Transformer | 2022 | summarizes each segment into learned `[mem]` prompt tokens passed to the next segment instead of a matrix memory | [Recurrent Memory Transformer](recurrent-memory-transformer.md) |
| Linear Transformer / Performer | 2020 | kernel feature maps make attention linear over the whole sequence with one constant state and no local softmax window | [Linear Transformer](linear-transformer.md) |
| LongNet | 2023 | dilated sparse softmax attention over multiple segment lengths and dilation rates; linear cost but no compressed memory and still stores selected keys and values | [LongNet](longnet.md) |
| Gated DeltaNet | 2024 | delta rule for every token, with a decay that depends on the input and without attention | [Gated DeltaNet](gated-deltanet.md) |

## Lineage

- **Predecessors:** [Transformer](transformer.md) (the local causal attention kept per segment),
  [Transformer-XL](transformer-xl.md) (segment-level recurrence), Compressive Transformer and
  Memorizing Transformers (long-context caches and external memories),
  [Linear Transformer](linear-transformer.md) and "Transformers are RNNs" (Katharopoulos et al.,
  2020: the `ELU(x) + 1` feature map and normalization of linear attention), and fast-weight /
  delta-rule memory (Munkhdalai et al., Metalearned Neural Memory 2019; Schlag et al., 2020, 2021).
- **Successors:** none that keep the layer unchanged. [Titans](titans.md) also combines attention
  with a memory of the past that is updated while reading.

## Strengths and weaknesses

### Strengths

- Constant-size state per layer in the sequence length: `d_key (d_value + 1)` values per head,
  `1.6M` for the 12-layer model, with streaming segment-by-segment processing.
- Reuses the existing `Q`, `K`, `V` projections and local attention, so it is a drop-in replacement
  for multi-head attention that needs only one learned gate scalar per head.
- Strong long-context results at small scale (PG19 9.65 against 11.88 for Transformer-XL and 11.37
  for Memorizing Transformers) and a working 1M-token passkey result for a 1B LLM and 500K-token
  book summarization for an 8B LLM, with only 400 fine-tuning steps for passkey.

### Weaknesses

- The memory is an associative matrix of `d_key × d_value` per head; it compresses all old segments
  into that fixed matrix, so exact retrieval of every earlier token is impossible and the delta rule
  needs an extra retrieval pass before each write.
- The small-model evidence is 12-layer models trained from scratch; the 1B/8B results need continual
  pre-training, and the 8B model is not otherwise specified. Engineers of Hugging Face could not
  reproduce the retrieval with Llama 3 8B; the gates hardly moved from their start.
- The paper does not describe the block around the attention: norms, activation and positions are
  open.
- No official implementation, training code or trained checkpoints from the authors; the passkey and
  BookSum improvements depend on task fine-tuning and are not available as a ready-to-use model.

## SiNND

```sinnd
import std.nn

layer Recall(x: [N, H, T, K], memory: [N, H, K, V], total: [N, H, 1, K]) -> (y: [N, H, T, V]) {
    """Reads values from the memory with positive queries or keys (paper Eq. 7)."""
    # before the first segment the memory is empty and gives zeros
    y = x * memory ./ max(x * total', 1e-6)
}

layer InfiniAttention(x: [N, T, D]; heads: int, segment: int, delta: bool, theta: float)
    -> (y: [N, T, D]) {
    """
    Infini-attention (paper §3.1): causal attention inside every segment, and a memory of all
    segments before it. The memory is one matrix per head, to which every segment adds the
    products of its keys and values (Eq. 8), or of its keys and what the memory does not know yet
    (`delta`, Eq. 9). It uses the same queries, keys and values as the attention, but without
    positions. One learned gate per head mixes both (Eq. 10).
    """
    let C = D / heads
    let S = (T + segment - 1) ÷ segment
    param gate: [heads, 1, 1]
    q = Linear(x, out=D, use_bias=false)
    k = Linear(x, out=D, use_bias=false)
    v = Linear(x, out=D, use_bias=false)
    parts = Pad(Stack(q, k, v, axis=2), pads=(0, 0, 0, 0, 0, S * segment - T, 0, 0))
    let kinds = 3
    parts = Rearrange(parts, [N, (S, segment), kinds, (heads, C)],
                      [N, S, kinds, heads, segment, C])
    (c, s) = RotaryCache(Unsqueeze(arange(segment, step=1.0), axis=0); dim=C, theta)
    c = Expand(Unsqueeze(c, axis=1), [N, heads, segment, C / 2])
    s = Expand(Unsqueeze(s, axis=1), [N, heads, segment, C / 2])
    share = Sigmoid(gate)
    memory = zeros([N, heads, C, C])
    total = zeros([N, heads, 1, C])
    out = scan part in parts, axis=1 {
        (q_s, k_s, v_s) = (part[:, 0], part[:, 1], part[:, 2])
        q_pos = ELU(q_s) + 1.0
        k_pos = ELU(k_s) + 1.0
        far = Recall(q_pos, memory, total)
        if delta {
            new = v_s - Recall(k_pos, memory, total)
        } else {
            new = v_s
        }
        memory = memory + k_pos' * new
        total = total + Sum(k_pos, axes=2, keepdims=true)
        near = Attend(q_s, k_s, v_s, c, s)
        yield share .* far .+ (1.0 - share) .* near
    }
    out = Rearrange(out, [N, S, heads, segment, C], [N, (S, segment), (heads, C)])[:, 0:T]
    y = Linear(out, out=D, use_bias=false)
}

layer Attend(q: [N, H, T, C], k: [N, H, T, C], v: [N, H, T, C], cos_cache: [N, H, T, R],
             sin_cache: [N, H, T, R]) -> (y: [N, H, T, C]) {
    """Causal attention with rotary positions, one head per entry of the second dim."""
    c = Rearrange(cos_cache, [N, H, T, R], [(N, H), T, R])
    s = Rearrange(sin_cache, [N, H, T, R], [(N, H), T, R])
    q = RotaryEmbedding(Rearrange(q, [N, H, T, C], [(N, H), T, C]), c, s; heads=1, interleaved=true)
    k = RotaryEmbedding(Rearrange(k, [N, H, T, C], [(N, H), T, C]), c, s; heads=1, interleaved=true)
    a = ScaledDotProductAttention(q, k, Rearrange(v, [N, H, T, C], [(N, H), T, C]); causal=true)
    y = Rearrange(a, [(N, H), T, C], [N, H, T, C])
}

model InfiniTransformer(@dtype(:int64) ids: [N, T]; vocab: int = 32000, dim: int = 1024,
                        layers: int = 12, heads: int = 8, hidden: int = 4096,
                        segment: int = 2048, delta: bool = true, theta: float = 10000.0,
                        eps: float = 1e-6) -> (logits: [N, T, vocab]) {
    """
    The small language model of the paper (§4.2). `logits[:, t]` scores the token after
    `ids[:, t]`.

    Args:
        segment: tokens that the attention sees at once.
        delta: adds only what the memory does not know yet ("Linear + Delta" of the paper).
    """
    param words: [vocab, dim]
    h = Gather(words, ids)
    for i in 0:layers {
        h = h + InfiniAttention(RMSNorm(h; eps); heads, segment, delta, theta)
        h = h + GatedMLP(RMSNorm(h; eps); hidden)
    }
    logits = Linear(RMSNorm(h; eps), out=vocab, use_bias=false)
}
```

- **Fidelity:** simplified: the attention follows Equations 5 to 11, but the paper describes the
  model around it only by layers, heads and the width of the feed-forward network. The block takes
  RMS norms before each part, SwiGLU, rotary positions and an output layer of its own, as in
  [LLaMA](llama.md); the vocabulary of 32,000 is that of Memorizing Transformers. Left out:
  generation.
- **Start of the memory:** the paper does not say what the first segment reads. The block starts
  with an empty memory, which gives zeros.
- **Scale of the scores:** Equation 6 divides by the root of the model width, the block by that of
  the channels per head as usual.
- **Any length:** the last segment may be shorter than the others; the block fills it with zeros,
  which no token sees.
- **Checked:** there are no released weights. With random weights at small sizes the scores differ
  by at most 3.3e-6 (range -3 to 4) from the equations computed head by head, with both update rules
  and texts of one to four segments.
- **Parameters:** 266,888,288: 12 blocks of 16,779,272, token table and output layer with 32,768,000
  each and the last norm. The memory has 1,585,152 values, the 1.6M of Table 2.
- **Std ops:** `max`, `Linear`, `Pad`, `Stack`, `Rearrange`, `RotaryCache`, `Unsqueeze`, `arange`,
  `Expand`, `Sigmoid`, `zeros`, `ELU`, `Sum`, `RotaryEmbedding`, `ScaledDotProductAttention`,
  `Gather`, `RMSNorm`, `GatedMLP`.
- **Local layers:** `Recall` (reading the memory), `InfiniAttention` and `Attend` (attention within
  a segment).
- **ONNX:** exports with `sinnd-onnx`: 510 nodes, 12 of them `Scan` loops over the segments.

## References

- **Paper:** Tsendsuren Munkhdalai, Manaal Faruqui, Siddharth Gopal, "Leave No Context Behind:
  Efficient Infinite Context Transformers with Infini-attention", 2024.
  <https://arxiv.org/abs/2404.07143>
- **Code:** none by the authors
- **Reference implementation:** unofficial: <https://github.com/Beomi/InfiniTransformer> (Llama and
  Gemma) and <https://github.com/lucidrains/infini-transformer-pytorch>
- **Further reading:** Yuhuai Wu, Markus N. Rabe, DeLesley Hutchins, Christian Szegedy, "Memorizing
  Transformers", ICLR 2022 <https://arxiv.org/abs/2203.08913>; Imanol Schlag, Tsendsuren Munkhdalai,
  Jürgen Schmidhuber, "Learning Associative Inference Using Fast Weight Memory", ICLR 2021
  <https://arxiv.org/abs/2011.07831>; Hugging Face, "A failed experiment: Infini-Attention, and why
  we should keep trying?", 2024 <https://huggingface.co/blog/infini-attention>
