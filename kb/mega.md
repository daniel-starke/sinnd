---
name: Mega
aliases: [MEGA, Moving Average Equipped Gated Attention]
authors: [Xuezhe Ma, Chunting Zhou, Xiang Kong, Junxian He, Liangke Gui, et al.]
organization: [University of Southern California, Meta AI, Carnegie Mellon University, Shanghai Jiao Tong University]
published: 2022-09-21
venue: ICLR 2023
field: language
fields: [sequence]
tags: [gated-attention, moving-average, ema, state-space, single-head-attention, long-context, decoder-only, language-model]
parameters:
  Mega (enwik8): 39.1M
  Mega (WikiText-103): 252M
license: MIT
sinnd: faithful
---

# Mega

Mega (moving average equipped gated attention) puts a learned exponential moving average in front of
a single-head gated attention: every channel keeps a few damped averages of its own past, the
attention reads the averaged sequence, and two GRU-like gates blend the result with the input. It
reaches 18.07 perplexity on WikiText-103 at 252M parameters — better than Transformer-XL (18.30) and
S4 (20.95) — at nine times the inference speed of a Transformer, and 1.02 bits per character on
enwik8 with 39M parameters.

## Purpose and applications

Attention has a weak inductive bias on sequences: it has to learn locality, and it stores a key and
a value for every position, so its cost and its cache grow with the length. Recurrent and state
space models ([S4](s4.md), TCN, RNNs) carry the past in a fixed-size state but cannot look up a
particular earlier position. Mega combines the two on the cheap side: the exponential moving average
is a diagonal linear recurrence whose weights decay by lag, computed as a causal convolution over
the whole sequence; the attention then runs inside short chunks of the averaged representation, so
its context is already compressed and the chunks stay short.

The design was built for long-context sequence modeling across modalities and was evaluated on all
of them: the Long Range Arena (1K to 16K-token sequences of text, images and paths), language
modeling (WikiText-103, enwik8), machine translation (WMT'16), image classification (ImageNet-1k)
and raw-audio classification. Its successor Megalodon turns the same block into a language model
with 7B parameters.

## Key innovations

- **Multi-dimensional damped EMA** (Section 3.1, Eq. 3-5): the plain EMA
  `y_t = α ⊙ x_t + (1 - α) ⊙ y_t-1` is relaxed in two ways. Damping decouples the weights of the
  current and the previous step, `y_t = α ⊙ x_t + (1 - α ⊙ δ) ⊙ y_t-1` with a learned `δ`, and every
  channel `j` expands its scalar input into `h` averages of its own,
  `h_j = α_j ⊙ β_j x_j + (1 - α_j ⊙ δ_j) ⊙ h_j`, read back by one vector `η_j`. Since `η` is applied
  only at the output, the recurrence is a causal convolution with the per-channel kernel
  `η_j β_j α_j q_j^k`, `q_j = 1 - α_j δ_j`, which the release evaluates with an FFT. The release
  also adds the input with a learned weight per channel and passes the sum through a SiLU, which the
  paper does not mention.
- **Gated single-head attention** (Section 3.2-3.3): the shared representation `Z = siLU(X' W_z)` of
  the Gated Attention Unit (Flash) is built from the EMA output `X'`, not from the input; query and
  key are `Z` with a learned factor and offset per channel, and the value comes from the input. One
  head of attention is gated by a SiLU reset gate `γ ⊙ O`, so the model keeps one attention matrix
  instead of `heads` of them; Theorem 1 shows that a single head with such a gate is as expressive
  as multi-head attention.
- **GRU-style output gates** (Eq. 12-15): an update gate `ϕ = σ(X' W_ϕ)` replaces the residual
  connection, `Y = ϕ ⊙ Ĥ + (1 - ϕ) ⊙ X`, so the block learns per channel how much of the candidate
  to take; the candidate adds a direct projection of the EMA output,
  `Ĥ = siLU(X' W_h + (γ ⊙ O) U_h)`.
- **Laplace attention function** (Eq. 16, Appendix C): a bounded, smooth stand-in for the squared
  ReLU of Flash, `0.5 (1 + erf((x - μ) / (σ √2)))` with `μ = √(1/2)`, `σ = √(1/4π)`, whose range and
  gradient are bounded and whose curve tracks `relu²` over the useful range.
- **Mega-chunk** (Section 3.5): attention is applied inside fixed chunks of `c` positions and the
  EMA carries the context across them, which turns the quadratic cost into a linear one with a small
  quality loss (85.66 against 88.21 average on the LRA suite).

## Architecture

Mega is a pre-normalized decoder of Mega blocks. A block is the Mega sub-layer — normalization, the
EMA and the gated attention, with the update gate in place of the residual — followed by a
position-wise feed-forward network of `2 d` hidden channels behind its own normalization and the
plain residual. Reference variant: the enwik8 base model of the release (`mega_lm_enwik8_base`,
`--decoder-n-dim 16 --rel-pos-bias rotary`), 12 blocks of width 512, 128 channels of shared
representation, 1,024 value and feed-forward channels, an EMA of 16 averages per channel, chunks of
2,048 bytes in training and 4,096 in the evaluation, and the release's vocabulary of 208 symbols.

| Stage | Operation | Output shape |
|---|---|---|
| Input | byte ids, read in chunks of `C` | `[N, T]` |
| Embedding | tied byte table scaled by `√512` | `[N, C, 512]` |
| Normalization | LayerNorm feeding the sub-layer | `[N, C, 512]` |
| EMA | 16 damped averages per channel, state `h` | `[N, C, 512]`, `h: [N, 512, 16]` |
| Shared `Z` | `siLU(W_z · X')` and its gates | `[N, C, 128]` |
| Query, key | `Z` with a factor and an offset per channel | `[N, C, 128]` |
| Value | `siLU(W_v · X)` | `[N, C, 1024]` |
| Attention | one head, causal, plus the rotary relative bias | `[N, C, 1024]` |
| Candidate | reset gate `γ`, `W_h`, update gate `ϕ` | `[N, C, 512]` |
| Feed-forward | 1,024 channels, SiLU, own norm and residual | `[N, C, 512]` |
| Output | normalization without weights, tied byte table | `[N, T, 208]` |

The relative position bias is the release's rotary one: `b[m, s] = ⟨ρ_m α, ρ_s β⟩`, two learned
128-channel vectors rotated by their positions, which depends on the distance `m - s` only. The
model for WikiText-103 has 16 blocks of width 1,024, 256 channels of queries and keys, and vectors
for rarer words that are 4 and 16 times narrower.

## Features

- Linear in the length outside attention: the EMA is a causal convolution per channel (an FFT in the
  release, a loop with 16 values per channel here), so a chunk sees arbitrarily far back through a
  state that does not grow with the context.
- Length extrapolation twice over: the EMA state crosses chunk borders at any length, and the rotary
  relative bias needs no learned table, so the models are evaluated with twice the chunk of the
  training, 2,048 words (WikiText-103) and 4,096 bytes (enwik8). On WikiText-103 the perplexity
  falls up to 25K words of context, although training used at most 6,144 (Appendix D.3).
- One attention head, not `heads`: the gate supplies the expressiveness, and the cost of the
  attention matrix is one `[T, T]` per layer rather than one per head.
- A fixed decoding state: the EMA state (16 values per channel) plus the current chunk's keys and
  values, instead of those of the whole text.
- Dropout 0.3 in training on WikiText-103, 0.1 on enwik8.
- Released checkpoints: WikiText-103 at 252M and enwik8 at 39M, plus two models for raw Speech
  Commands and the LRA models (MIT).

## Compute and data

- **Training data:** the Long Range Arena (ListOps, byte-level Text and Retrieval, pixel Image,
  Pathfinder and Path-X), WikiText-103 (103M tokens, 267,744 symbols in the release), enwik8 (100M
  bytes, a 208-symbol byte dictionary in the release), WMT'16 En-De (4.5M sentence pairs),
  ImageNet-1k and raw Speech Commands.
- **Training cost:** WikiText-103 on 24 40GB A100s with a batch of 6,144 tokens per GPU and 400K
  updates (AdamW, `5e-3`, linear decay after a 24K-step warmup, weight decay 0.1, dropout 0.3);
  enwik8 on 8 40GB A100s with 8,192 tokens per GPU and the same schedule and optimizer.
- **Results:** WikiText-103, 252M parameters: 18.07 perplexity at 48k tokens per second, against
  18.66 at 5.6k for a 247M Transformer with adaptive inputs, 18.30 for a 257M Transformer-XL and
  20.95 for S4 at 249M. enwik8, 39M: 1.02 bits per character against 1.06 for a 41M Transformer-XL.
  LRA: 88.21 average accuracy against 86.09 for S4-v2 and 59.24 for a replicated Transformer, with
  Mega-chunk at 85.66 for 5.5x the training speed and 0.13x the memory. WMT'16: 29.18 tokenized and
  28.47 SacreBLEU En-De (Mega-base, six plus six layers), against 27.97 and 27.33 for
  Transformer-base. ImageNet-1k: 82.3% top-1 at 90M parameters against 81.8% for DeiT-B at 86M.
  Speech Commands raw audio: 96.92% (300K) and 97.30% (476K), against 97.50% for S4 (300K).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Mega-chunk | 2022 | §3.5: attention inside chunks of `c` positions, the EMA across them; linear in the length, 85.66 LRA average | — |
| Mega (LRA) | 2022 | small task models: 4 to 8 blocks of 64 to 160 channels, the Laplace attention function on the image, path and audio tasks, layer or scale normalization after the residual for text, batch normalization before each part for images | — |
| Mega (WMT'16) | 2022 | encoder-decoder of six plus six 512-wide layers, bidirectional EMA in the encoder, a gated cross-attention sub-layer | — |
| Mega (ImageNet) | 2022 | a vision transformer trained like DeiT-B: 90M parameters, 82.3% top-1 | — |
| Megalodon | 2024 | complex EMA, timestep normalization, normalized attention and a two-hop residual; 7B parameters trained on 2T tokens in chunks of 4,096, training loss 1.70 against 1.75 for Llama 2 7B | — |
| S4 / S4D | 2021 | not a variant: linear recurrences with complex states and a HiPPO initialization, without attention | [S4](s4.md) |

## Lineage

- **Predecessors:** the [Transformer](transformer.md) block and its gated single-head form, the
  Gated Attention Unit of the Flash model (Hua et al., 2022), the exponential moving average of time
  series analysis (Hunter, 1986), and the state space models [S4](s4.md) and S4D, whose state
  recurrence Mega restricts to `(0, 1)` and initializes without HiPPO.
- **Successors:** Megalodon, which adds a complex EMA, normalization over time and in the attention,
  and another residual to train a language model with 7B parameters.

## Strengths and weaknesses

### Strengths

- Cheap long context: the EMA has a state of `16 · D` values per layer and the attention reads one
  chunk, so the cost is linear in the length.
- With one block design as good as or better than the Transformers and S4 it was compared with on
  five types of data, except for S4 on raw speech at equal size.
- One attention head and no positional table: the gate replaces the heads and the rotary bias
  extrapolates to longer chunks.
- 48k against 5.6k tokens per second in the evaluation on WikiText-103, compared with a Transformer.

### Weaknesses

- Still quadratic inside the chunk: Mega-chunk buys linear cost with 2.5 points of the LRA average,
  and the pixel task needs a large chunk (about 75% with `c = 16`, Figure 4).
- The attention matrix and the full `[T, T]` rotary bias are materialized per layer, which is
  memory-hungry at long chunks.

- The released models are small, and Megalodon-7B is the only large one that was reported.

## SiNND

```sinnd
import std.nn

layer MovingAverage(x: [N, T, D], h: [N, D, C]) -> (y: [N, T, D], next_h: [N, D, C]) {
    """
    Damped moving average (paper Eq. 5): every channel has `C` averages of its past, each with a
    weight `a` for the new value and a factor `1 - a d` for the old average. `h` are the averages
    before the first place. The output adds the input with a weight per channel, which is not in
    the paper, and passes a SiLU.
    """
    param weight: [D, C]
    param damping: [D, C]
    param expansion: [D, C]
    param readout: [D, C]
    param skip: [D]
    a = Sigmoid(weight)
    decay = 1.0 - a .* Sigmoid(damping)
    entry = a .* expansion
    means = scan x_t in x, axis=1 {
        h = Unsqueeze(x_t, axis=2) .* entry .+ h .* decay
        yield Sum(h .* readout, axes=2)
    }
    y = SiLU(means * C^-0.5 + x .* skip)
    next_h = h
}

layer Rotated(cos_cache: [K, H], sin_cache: [K, H]) -> (y: [K, 2H]) {
    """One learned vector, turned by the angles of every place."""
    param vector: [2H]
    y = Concat(vector[0:H] .* cos_cache .- vector[H:end] .* sin_cache,
               vector[H:end] .* cos_cache .+ vector[0:H] .* sin_cache, axis=1)
}

layer GatedAttention(x: [N, T, D], h: [N, D, C], keys: [N, S, Z], values: [N, S, V], mask: [T, K],
                     cos_cache: [K, R], sin_cache: [K, R])
    -> (y: [N, T, D], next_h: [N, D, C], next_keys: [N, K, Z], next_values: [N, K, V]) {
    """
    Gated attention over moving averages (paper Eq. 6 to 15). Queries and keys are the same `Z`
    channels of the averages, scaled and shifted, the values come from the input. One head sees
    the `S` places before `x` and `x` itself; its scores get a bias that depends on the distance
    only. The reset gate multiplies the result, the update gate mixes it with the input.
    """
    param scale: [2, Z]
    param shift: [2, Z]
    n = LayerNorm(x)
    v = SiLU(Linear(n, out=V))
    (m, next_h) = MovingAverage(n, h)
    (update, shared, candidate) = Split(Linear(m, out=2D + Z + V), (D, Z + V, D), axis=-1)
    (z, reset) = Split(SiLU(shared), (Z, V), axis=-1)
    q = z .* scale[0] .+ shift[0]
    next_keys = Concat(keys, z .* scale[1] .+ shift[1], axis=1)
    next_values = Concat(values, v, axis=1)
    bias = Rotated(cos_cache, sin_cache)[S:end] * Rotated(cos_cache, sin_cache)'
    o = Softmax(q * next_keys' * Z^-0.5 .+ bias .+ mask) * next_values
    y = SiLU(candidate + Linear(o .* reset, out=D))
    y = x + Sigmoid(update) .* (y - x)
}

layer Decoder(x: [N, T, D], h: [L, N, D, C], keys: [L, N, S, Z], values: [L, N, S, V], mask: [T, K])
    -> (y: [N, T, D], next_h: [L, N, D, C], next_keys: [L, N, K, Z], next_values: [L, N, K, V]) {
    """`L` blocks of gated attention and a feed-forward network, and a norm without weights."""
    (c, s) = RotaryCache(Unsqueeze(arange(K, step=1.0), axis=0), dim=Z)
    (means, all_keys, all_values) = for i in 0:L {
        (x, h_i, k_i, v_i) = GatedAttention(x, h[i], keys[i], values[i], mask, c[0], s[0])
        x = x + MLP(LayerNorm(x); hidden=V, act=SiLU)
        yield (h_i, k_i, v_i)
    }
    y = LayerNorm(x, affine=false)
    next_h = Stack(means..., axis=0)
    next_keys = Stack(all_keys..., axis=0)
    next_values = Stack(all_values..., axis=0)
}

layer Reader(x: [N, T, D]; layers: int, shared: int, hidden: int, averages: int, chunk: int)
    -> (y: [N, T, D]) {
    """
    Reads a text in chunks (paper §3.5): the attention sees the places of its chunk only, the
    moving averages run on through the whole text.
    """
    let G = (T + chunk - 1) ÷ chunk
    chunks = Rearrange(Pad(x, pads=(0, 0, 0, 0, G * chunk - T, 0)), [N, (G, chunk), D],
                       [N, G, chunk, D])
    place = arange(chunk)
    mask = Where(place .> Unsqueeze(place, axis=1), -inf, 0.0)
    no_keys = zeros([layers, N, 0, shared])
    no_values = zeros([layers, N, 0, hidden])
    h = zeros([layers, N, D, averages])
    let decoder = Decoder(;)
    parts = scan part in chunks, axis=1 {
        (part_y, h, _, _) = decoder(part, h, no_keys, no_values, mask)
        yield part_y
    }
    y = Rearrange(parts, [N, G, chunk, D], [N, (G, chunk), D])[:, 0:T]
}

model Mega(@dtype(:int64) ids: [N, T]; vocab: int = 208, dim: int = 512, layers: int = 12,
           shared: int = 128, hidden: int = 1024, averages: int = 16, chunk: int = 4096)
    -> (logits: [N, T, vocab]) {
    """
    Mega for the bytes of enwik8 with the chunks of the evaluation (2,048 in training).
    `logits[:, t]` scores the byte after `ids[:, t]`.

    Args:
        shared: channels of the queries and keys.
        hidden: channels of the values and of the feed-forward network.
        averages: moving averages per channel.
        chunk: places that the attention reads at once.
    """
    param words: [vocab, dim]
    y = Reader(Gather(words, ids) * sqrt(dim); layers, shared, hidden, averages, chunk)
    logits = y * words'
}

model MegaWikiText(@dtype(:int64) ids: [N, T]; vocab: int = 267744,
                   cutoffs: (int...) = (20000, 60000), shrink: int = 4, dim: int = 1024,
                   layers: int = 16, shared: int = 256, hidden: int = 2048, averages: int = 16,
                   chunk: int = 2048) -> (log_prob: [N, T, vocab]) {
    """
    Mega for the words of WikiText-103, sorted by frequency. Every cluster of rarer words has
    vectors `shrink` times narrower than the one before.
    """
    let bounds = [0, cutoffs..., vocab]
    let clusters = len(cutoffs) + 1
    let tables = for i in 0:clusters {
        yield Embedding(; num=bounds[i + 1] - bounds[i], dim=dim ÷ shrink^i)
    }
    let projections = for i in 0:clusters {
        yield Linear(; out=dim, use_bias=false)
    }
    group "Adaptive embedding" {
        x = zeros([N, T, dim])
        for i in 0:clusters {
            inside = (ids .>= bounds[i]) .& (ids .< bounds[i + 1])
            row = min(max(ids - bounds[i], 0), bounds[i + 1] - bounds[i] - 1)
            x = Where(Unsqueeze(inside, axis=2), projections[i](tables[i](row)), x)
        }
    }
    y = Reader(x * sqrt(dim); layers, shared, hidden, averages, chunk)
    group "Adaptive softmax" {
        # the first cluster also holds the probability of each other cluster
        head = LogSoftmax(Concat(y * tables[0].weight',
                                 Linear(y, out=clusters - 1, use_bias=false), axis=2))
        parts = for i in 0:clusters {
            if i == 0 {
                part = head[..., 0:bounds[1]]
            } else {
                part = LogSoftmax(y * projections[i].weight' * tables[i].weight')
                part = part .+ head[..., bounds[1] + i - 1:bounds[1] + i]
            }
            yield part
        }
        log_prob = Concat(parts..., axis=2)
    }
}

model MegaGenerate(@dtype(:int64) prompt: [N, P]; vocab: int = 208, dim: int = 512,
                   layers: int = 12, shared: int = 128, hidden: int = 1024, averages: int = 16,
                   chunk: int = 4096, max_new: int = 256) -> (output: [N, P + max_new]) {
    """
    Continues every prompt by the `max_new` most probable bytes. Every step reads one byte, the
    moving averages, and the keys and values of the bytes before it in the same chunk.
    """
    param words: [vocab, dim]
    let decoder = Decoder(;)
    tokens = Concat(prompt, Expand(arange(1), [N, max_new]), axis=1)
    h = zeros([layers, N, dim, averages])
    keys = zeros([layers, N, chunk - 1, shared])
    values = zeros([layers, N, chunk - 1, hidden])
    distance = arange(-1, start=chunk - 1, step=-1)
    step = arange(1)
    more = full([1], true)
    while Any(more), max=P + max_new - 1 {
        x = Gather(words, Gather(tokens, step, axis=1)) * sqrt(dim)
        mask = Where(distance .> Mod(step, chunk), -inf, 0.0)
        (y, h, keys, values) = decoder(x, h, keys, values, Unsqueeze(mask, axis=0))
        keys = keys[:, :, 1:end]
        values = values[:, :, 1:end]
        step = step + 1
        next = Unsqueeze(ArgMax(y[:, 0] * words', axis=-1), axis=1)
        tokens = Where((arange(P + max_new) .== step) .& (step .>= P), next, tokens)
        more = step .< P + max_new - 1
    }
    output = tokens
}
```

- **Fidelity:** faithful to the released models for enwik8 (`Mega`) and WikiText-103
  (`MegaWikiText`), with the chunks of the evaluation, 4,096 and 2,048 places. Left out: dropout and
  padding within a batch, and the variants for other tasks (Laplace attention, averages in both
  directions, cross-attention).
- **Moving averages:** the block runs them step by step from chunk to chunk, the release as a
  convolution of up to 8,192 places in training. The names in the paper and the code differ: `delta`
  of the code is `α` of Equation 5 and `alpha` its damping `δ`.
- **Checked:** with the released weights both models agree with a transcription of the release and
  give the same most probable symbol everywhere: for 6,000 bytes of the enwik8 test data the scores
  differ by at most 2.2e-4 (range -18 to 22), for the first 2,500 words of WikiText-103 the log
  probabilities by at most 1.4e-4 (range -41 to 0). These texts give 1.12 bits per character and a
  perplexity of 18.8. `MegaGenerate` gives the same bytes as the transcription run on the whole text
  again for every byte.
- **Parameters:** 39,137,792 for enwik8 and 252,237,824 for WikiText-103, as in the checkpoints.
- **Std ops:** `Sigmoid`, `Unsqueeze`, `Sum`, `SiLU`, `Concat`, `LayerNorm`, `Linear`, `Split`,
  `Softmax`, `RotaryCache`, `arange`, `MLP`, `Stack`, `Rearrange`, `Pad`, `Where`, `zeros`,
  `Gather`, `sqrt`, `Embedding`, `min`, `max`, `LogSoftmax`, `Expand`, `full`, `Any`, `Mod`,
  `ArgMax`.
- **Local layers:** `MovingAverage`, `Rotated` (half of the position bias), `GatedAttention`,
  `Decoder` and `Reader` (the loop over the chunks).
- **ONNX:** all three models export with `sinnd-onnx`: `Mega` has 57 nodes around a `Scan` over the
  chunks, whose body holds one more `Scan` per layer, `MegaWikiText` 117 and `MegaGenerate` 34
  around a `Loop`.

## References

- **Paper:** Xuezhe Ma, Chunting Zhou, Xiang Kong, Junxian He, Liangke Gui, Graham Neubig, Jonathan
  May, Luke Zettlemoyer, "Mega: Moving Average Equipped Gated Attention", ICLR 2023.
  <https://arxiv.org/abs/2209.10655>
- **Code:** <https://github.com/facebookresearch/mega> (a fork of fairseq); models for images
  <https://github.com/XuezheMax/mega-image>
- **Reference implementation:** released models for enwik8
  <https://dl.fbaipublicfiles.com/mega/enwik8.zip> and WikiText-103
  <https://dl.fbaipublicfiles.com/mega/wt103.zip>
- **Further reading:** Xuezhe Ma et al., "Megalodon: Efficient LLM Pretraining and Inference with
  Unlimited Context Length", 2024 <https://arxiv.org/abs/2404.08801>; Weizhe Hua, Zihang Dai,
  Hanxiao Liu, Quoc V. Le, "Transformer Quality in Linear Time", ICML 2022
  <https://arxiv.org/abs/2202.10447>
