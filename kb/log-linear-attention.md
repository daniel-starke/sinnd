---
name: Log-Linear Attention
aliases: [Log-Linear Gated DeltaNet, Log-Linear Mamba-2]
authors: [Han Guo, Songlin Yang, Tarushii Goel, Eric P. Xing, Tri Dao, et al.]
organization: [Massachusetts Institute of Technology, Princeton University, Together AI, Carnegie Mellon University, MBZUAI, GenBio AI]
published: 2025-06-05
venue: ICLR 2026
field: sequence
fields: [language]
tags: [linear-attention, hierarchical-matrix, fenwick-tree, log-linear, matrix-state, recurrent, subquadratic, chunk-scan, multi-scale, data-dependent-gating, depthwise-convolution, l2-normalization, output-gate, language-model, decoder]
parameters:
  Log-Linear Gated DeltaNet: 796M
  Log-Linear Mamba-2: 825M
  
license: MIT (weights)
sinnd: faithful
---

# Log-Linear Attention

Log-linear attention replaces the single state of linear attention and state space models by a set
of states that grows with the logarithm of the text length: recent tokens have small states of their
own, distant ones share large ones, and every token weights them anew. Training costs `O(T log T)`,
a decoding step `O(log T)` in time and memory. Applied to Mamba-2 and Gated DeltaNet it improves
perplexity and most tests of recall at about 800M parameters.

## Purpose and applications

Linear attention, Mamba-2 and Gated DeltaNet train with matmul-rich chunkwise algorithms and decode
in constant time and memory, but they compress the whole past into one fixed-size state (Section 1).
That state limits associative recall and long-context retrieval: Gated DeltaNet, for example, scores
perfectly on S-NIAH-1 at 16K in the paper's setup but falls from 95.8 to 5.0 on S-NIAH-2 and from
66.2 to 6.0 on S-NIAH-3 between 4K and 16K (Table 4). Softmax attention keeps every token and pays
quadratic compute and linear memory for it. Log-linear attention takes a middle position: it
partitions the prefix into at most `O(log T)` disjoint power-of-two buckets with a Fenwick tree
(Section 3.1), so recent tokens keep fine resolution while distant tokens share a coarser state. The
scheme applies to existing layers of linear attention: the paper builds Log-Linear Mamba-2 and
Log-Linear Gated DeltaNet (Section 3.4) and suggests xLSTM and MesaNet as next ones. The aim is
language models that find more in long texts.

## Key innovations

- **Logarithmically growing state set** (Section 3.1, Eq. 3): instead of one matrix state `S_t`, the
  layer keeps `S^(ell)_t` for levels `ell = 0 .. L - 1`. Level 0 holds the current token; level
  `ell >= 1` has size `2^(ell-1)`. The output is `sum_ell lambda^(ell)_t q_t' S^(ell)_t`, with
  weights `lambda^(ell)_t ≥ 0` computed from the current token. With equal weights this is ordinary
  linear attention.
- **Hierarchical mask and matrix view** (Section 3.1, Eq. 4): in parallel form the causal mask is
  replaced by the hierarchical mask `M_H` whose entry `(t, s)` selects the bucket level of source
  `s` relative to target `t`. `M_H` is a hierarchical matrix, whose blocks away from the diagonal
  have low rank, which is why products with it are fast.
- **Fenwick recurrence** (Section 3.2): states evolve online in `O(log T)` memory. The current token
  enters level 0 as `v_t k_t'`; buckets up to `lssb(t)` merge and promote one level coarser; higher
  levels pass through unchanged. A power-of-two position expands the hierarchy by one bucket. In the
  gated variants every existing state first passes through its linear attention transition, and the
  promoted bucket is the gated sum of the lower buckets.
- **Chunkwise parallel scan** (Section 3.3, Algorithm 1): the sequence is split into chunks of `C`
  tokens. Levels inside a chunk are computed densely, every one of the `O(log(T/C))` other levels
  with one run of the chunkwise algorithm of the base layer.
- **Log-linear Mamba-2 and Gated DeltaNet** (Section 3.4): positive per-head per-level weights
  `lambda = softplus(L * l_proj(x))`, with a learnable per-head-per-level `L` initialized to ones
  and a bias-free `l_proj` to `heads * levels` outputs, are added to Mamba-2 and Gated DeltaNet
  while keeping their default block layouts, decay parameterizations and hyper-parameters. This adds
  less than 3% parameters to Mamba-2 and less than 0.4% to Gated DeltaNet.

## Architecture

Reference variant: the released Log-Linear Gated DeltaNet: 21 blocks of width 1,536 with 6 heads of
192 channels for queries and keys and 384 for values, and 15 buckets, enough for 16,384 tokens.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids, 32,000 tokens | `[N, T]` |
| Embedding | learned 32,000 x 1,536 table, not shared with the output | `[N, T, 1536]` |
| 21 blocks | RMS norm; linear 1,536 → 1,152 + 1,152 + 2,304, causal depthwise convolution with kernel 4, SiLU; queries and keys scaled to length 1 | `[N, T, 6, 192]` twice, `[N, T, 6, 384]` |
| | decay `α` and writing strength `β` as in Gated DeltaNet | `[N, T, 6]` each |
| | bucket weights `λ = softplus(L · linear(x))` with a learned factor `L` per head and bucket | `[N, T, 6, 15]` |
| | recurrence over the buckets, `Σ_l λ_l S_lᵀ q` | `[N, T, 6, 384]`, state `[N, 6, 15, 192, 384]` |
| | RMS norm per head, multiply by `SiLU` of a linear map of the input, linear 2,304 → 1,536, residual | `[N, T, 1536]` |
| | RMS norm; SwiGLU 1,536 → 4,096 → 1,536, residual | `[N, T, 1536]` |
| Output | RMS norm, linear 1,536 → 32,000 | `[N, T, 32000]` |

**Buckets.** Before token `t` (from 0) is stored, the `t` earlier tokens are spread over the buckets
like the ones in the binary number `t`: bucket `l ≥ 1` holds `2^(l - 1)` consecutive tokens if bit
`l - 1` of `t` is set and nothing otherwise, with the oldest tokens in the largest bucket. Going
from one token to the next is adding 1: if `2^j` is the largest power of two that divides `t`, the
buckets 0 to `j` are added up in bucket `j + 1` and become empty. Then every bucket goes through the
step of the base layer (decay, and for Gated DeltaNet the delta rule without the new value), and
bucket 0 takes the new token, `β k vᵀ`.

**Log-Linear Mamba-2** has the same blocks with the mixer of [Mamba-2](mamba.md): 48 heads of 64
channels with a state of 128, no delta rule, and queries and keys (`C` and `B`) shared by all heads.

## Features

- **Decoder-only language model:** trained on sequences of 16K tokens, without positional encoding.
- **Logarithmic decoding state per layer:** for the reference 15-level configuration, a layer holds
  `6 * 15 * 192 * 384 = 6,635,520` values and all 21 layers 139,345,920 (557.4 MB in 32 bits), 15
  times as much as Gated DeltaNet without buckets (37.2 MB).
- **Context limit:** the number of buckets is fixed by the weights; 15 buckets hold 16,384 tokens.
- **Released checkpoints:** `hanguo/log-linear-attention` has both models of the paper, Log-Linear
  Gated DeltaNet (795,690,462 parameters) and Log-Linear Mamba-2 (825,465,312), base models under
  MIT. The code repository has no license file.
- **Implementation:** Triton kernels for GPUs; the one for Log-Linear Mamba-2 is faster than
  FlashAttention-2 beyond 8K tokens.

## Compute and data

- **Training data:** 50B tokens of the dataset Long-Data-Collections, in sequences of 16K tokens.
  The compared models have the same width and number of layers: a Transformer with 693M parameters
  (778M with 24 layers), Mamba-2 with 802M and Gated DeltaNet with 793M.
- **Training cost:** one run per 700M-800M model on 8×A100 or 8×H100 GPUs over several days, global
  batch about 524K tokens for 95K steps. The paper notes that compute limits allowed only one run
  per model and no tuning of the lambda parameterization or hyper-parameters.
- **Results:** Log-Linear Gated DeltaNet reaches WikiText perplexity 21.44, LAMBADA perplexity 18.08
  and a zero-shot commonsense average of 45.6, against 21.73 / 19.71 / 45.0 for Gated DeltaNet and
  21.56 / 22.14 / 44.0 for the 21-layer Transformer (24-layer Transformer: 21.13 / 21.17 / 45.6;
  Table 6, Table 3 differs in the last digit). Log-Linear Mamba-2 reaches 22.11 / 21.86 / 44.9
  against 22.44 / 24.14 / 44.8 for Mamba-2. On MQAR at dimension 16 / 32 / 64 (Table 2): Gated
  DeltaNet 38.4 / 79.0 / ≥99 and Log-Linear Gated DeltaNet 40.0 / 84.4 / ≥99; Mamba-2 46.9 / 75.1 /
  89.6 and Log-Linear Mamba-2 55.9 / 76.5 / 92.9; the Transformer is ≥99 on all three. On
  multi-needle NIAH at 4K / 8K / 16K (Table 4), Log-Linear Gated DeltaNet improves MK-NIAH from 23.0
  / 21.2 / 5.2 to 49.4 / 27.8 / 10.2, MQ-NIAH from 21.6 / 16.9 / 7.2 to 34.9 / 22.0 / 9.8, and
  MV-NIAH from 16.2 / 14.5 / 7.0 to 31.4 / 25.0 / 13.3. On LongBench (Table 8) it averages 16.7
  against 18.7 for Gated DeltaNet, improving 8 of 14 tasks. Per-position loss on Book3 is lower than
  both linear baselines across the 16K context (Figure 5).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Log-Linear Mamba-2 | 2025 | Buckets for the state of Mamba-2 (second model of the block) | — |
| Gated DeltaNet | 2024 | Base layer with one state per head | [Gated DeltaNet](gated-deltanet.md) |
| Mamba-2 | 2024 | Base layer with one state per head | [Mamba](mamba.md) |
| Hyena | 2023 | Also `O(T log T)` in training, by Fourier transforms, but with memory linear in the length for decoding | [Hyena](hyena.md) |

## Lineage

- **Predecessors:** [Mamba](mamba.md) (Mamba-2's SSD recurrence, scalar decay and per-head
  `A_log`/`dt_bias` parameterization), [Gated DeltaNet](gated-deltanet.md) (the gated delta rule and
  its block design), [RetNet](retnet.md) and [Gated Linear Attention](gated-linear-attention.md)
  (chunkwise algorithms for matrix states), hierarchical matrices from numerical mathematics, and
  the Fenwick tree (1994), a data structure for running sums with the same buckets.
- **Successors:** none known; the paper names [xLSTM](xlstm.md) and MesaNet as candidates.

## Strengths and weaknesses

### Strengths

- **General:** it can be added to any layer of linear attention with a chunkwise algorithm, with few
  parameters (less than 0.4% for Gated DeltaNet, 3% for Mamba-2).
- **Better long-context behavior at log-linear cost:** both variants improve WikiText, LAMBADA, the
  commonsense average and the loss at all positions of long texts; Log-Linear Gated DeltaNet also
  finds more in all tests with several needles, where it reaches for example 49.4 instead of 23.0 at
  4K tokens (MK-NIAH).
- **Efficient:** `O(T log T)` in training and `O(log T)` per token in decoding, against `O(T²)` and
  `O(T)` for attention (Table 1).

### Weaknesses

- **Larger state:** with 15 buckets the state takes 557 MB per text, 15 times that of Gated
  DeltaNet, and every token updates and reads all of it.
- **Complex to implement:** fast training needs kernels written for each base layer, and it stays
  slower than Mamba-2 (Figure 4).
- **Mixed results:** the paper still sees a clear gap to Transformers, and every model was trained
  only once. On LongBench Log-Linear Gated DeltaNet is worse than its base (average 16.7 against
  18.7), and on S-NIAH-3 at 4K tokens too (48.8 against 66.2).
- **Fixed inductive bias:** the Fenwick partition gives recent tokens finer memory and compresses
  distant tokens more aggressively, which may not suit every task.

## SiNND

```sinnd
import std.nn

layer CausalConv(x: [N, T, W], window: [N, C, W]; use_bias: bool)
    -> (y: [N, T, W], next_window: [N, C, W]) {
    """
    Depthwise convolution over the current and the `C` previous steps, then SiLU; `window` holds
    the inputs before `x`.
    """
    text = Concat(window, x, axis=1)
    y = SiLU(Conv(text'; out=W, kernel=C + 1, groups=W, use_bias)')
    next_window = text[:, T:end]
}

layer BucketAttention(q: [N, T, H, K], k: [N, T, H, K], v: [N, T, H, V], keep: [N, T, H],
                      strength: [N, T, H], weight: [N, T, H, L], buckets: [N, H, L, K, V],
                      @dtype(:float32) start: [1]; delta: bool)
    -> (y: [N, T, H, V], last: [N, H, L, K, V]) {
    """
    Log-linear attention as a recurrence (paper §3.2). The past is cut into buckets with a state
    of their own: bucket 0 holds the current token, bucket `l` the sum over `2^(l - 1)` earlier
    tokens or nothing, as in a binary counter. Before token `t` is stored, the buckets 0 to `j`
    merge into bucket `j + 1`, where `2^j` is the largest power of two that divides `t`. The output
    is the sum of `q' S` over the buckets with one `weight` each. With `delta` every state also
    loses what it holds for the key, as in Gated DeltaNet. `start` is the position of the first token.
    """
    let sizes = for l in 0:L {
        yield 2.0^l
    }
    let halves = for l in 0:L {
        yield 2.0^max(l - 1, 0)
    }
    position = Expand(start + arange(T, step=1.0), [1, T])
    y = scan (q_t, k_t, v_t, keep_t, strength_t, weight_t, t) in (q, k, v, keep, strength, weight,
                                                                  position), axis=1 {
        parts = t ./ const(sizes)
        half_parts = t ./ const(halves)
        # buckets 0 to j become empty, bucket j + 1 takes their sum, the others stay
        empty = Reshape(floor(parts) .== parts, [L, 1, 1])
        fills = Reshape(floor(half_parts) .== half_parts, [L, 1, 1])
        buckets = Where(empty, 0.0, Where(fills, CumSum(buckets, axis=2), buckets))
        key = Reshape(k_t, [N, H, 1, K, 1])
        strength_t = Reshape(strength_t, [N, H, 1, 1, 1])
        if delta {
            held = Sum(key .* buckets, axes=3, keepdims=true)
            buckets = buckets - strength_t .* key .* held
        }
        buckets = Reshape(keep_t, [N, H, 1, 1, 1]) .* buckets
        now = strength_t .* key .* Reshape(v_t, [N, H, 1, 1, V])
        buckets = Where(Reshape(arange(L), [L, 1, 1]) .== 0, now, buckets)
        read = Sum(Reshape(q_t, [N, H, 1, K, 1]) .* buckets, axes=3)
        yield Sum(Unsqueeze(weight_t, axis=-1) .* read, axes=2)
    }
    last = buckets
}

layer BucketWeights(x: [N, T, D]; heads: int, levels: int) -> (y: [N, T, heads, levels]) {
    """Positive weight of every bucket for every head, from the current token."""
    param slope: [heads, levels]
    y = Linear(x, out=heads * levels, use_bias=false)
    y = Softplus(slope .* Rearrange(y, [N, T, (heads, levels)], [N, T, heads, levels]))
}

layer GatedDeltaMixer(x: [N, T, D], window: [N, C, W], buckets: [N, H, L, K, V],
                      @dtype(:float32) start: [1]; eps: float)
    -> (y: [N, T, D], next_window: [N, C, W], last: [N, H, L, K, V]) {
    """
    Log-linear Gated DeltaNet (paper §3.4): the layer of Gated DeltaNet, but with the buckets in
    place of the single state.
    """
    assert W == H * (2K + V), "`window` holds queries, keys and values"
    param A_log: [H]
    param dt_bias: [H]
    qkv = Linear(x, out=W, use_bias=false)
    (qkv, next_window) = CausalConv(qkv, window; use_bias=false)
    (q, k, v) = Split(qkv, (H * K, H * K, H * V), axis=-1)
    q = L2Normalize(Rearrange(q, [N, T, (H, K)], [N, T, H, K]), eps=1e-6, guard=:inside)
    k = L2Normalize(Rearrange(k, [N, T, (H, K)], [N, T, H, K]), eps=1e-6, guard=:inside)
    v = Rearrange(v, [N, T, (H, V)], [N, T, H, V])
    keep = exp(-exp(A_log) .* Softplus(Linear(x, out=H, use_bias=false) .+ dt_bias))
    strength = Sigmoid(Linear(x, out=H, use_bias=false))
    weight = BucketWeights(x; heads=H, levels=L)
    (heads, last) = BucketAttention(q, k, v, keep, strength, weight, buckets, start; delta=true)
    heads = Rearrange(RMSNorm(heads; eps), [N, T, H, V], [N, T, (H, V)])
    y = Linear(SiLU(Linear(x, out=H * V, use_bias=false)) .* heads, out=D, use_bias=false)
}

layer Mamba2Mixer(x: [N, T, D], window: [N, C, W], buckets: [N, H, L, K, V],
                  @dtype(:float32) start: [1]; eps: float)
    -> (y: [N, T, D], next_window: [N, C, W], last: [N, H, L, K, V]) {
    """
    Log-linear Mamba-2 (paper §3.4): the layer of Mamba-2, whose matrices `C` and `B` are the
    queries and keys of all heads, with the buckets in place of the single state.
    """
    let inner = H * V
    param A_log: [H]
    param dt_bias: [H]
    param skip: [H]
    gate = Linear(x, out=inner, use_bias=false)
    ubc = Linear(x, out=W, use_bias=false)
    rate = Linear(x, out=H, use_bias=false)
    (ubc, next_window) = CausalConv(ubc, window; use_bias=true)
    (u, B, c) = Split(ubc, (inner, K, K), axis=-1)
    u = Rearrange(u, [N, T, (H, V)], [N, T, H, V])
    q = Expand(Unsqueeze(c, axis=2), [N, T, H, K])
    k = Expand(Unsqueeze(B, axis=2), [N, T, H, K])
    delta = Softplus(rate .+ dt_bias)
    keep = exp(-exp(A_log) .* delta)
    weight = BucketWeights(x; heads=H, levels=L)
    (heads, last) = BucketAttention(q, k, u, keep, delta, weight, buckets, start; delta=false)
    heads = heads + Unsqueeze(skip, axis=-1) .* u
    heads = Rearrange(heads, [N, T, H, V], [N, T, (H, V)])
    y = Linear(RMSNorm(heads .* SiLU(gate); eps), out=D, use_bias=false)
}

layer Decoder(x: [N, T, D], windows: [layers, N, C, W], states: [layers, N, H, L, K, V],
              @dtype(:float32) start: [1]; layers: int, hidden: int, mixer: layer, eps: float)
    -> (y: [N, T, D], next_windows: [layers, N, C, W], next_states: [layers, N, H, L, K, V]) {
    """
    `layers` blocks of a mixer and SwiGLU, each after a normalization, and the final norm. `start`
    is the position of the first token.
    """
    (ws, bs) = for i in 0:layers {
        (a, w, b) = mixer(RMSNorm(x; eps), windows[i], states[i], start)
        x = x + a
        x = x + GatedMLP(RMSNorm(x; eps); hidden)
        yield (w, b)
    }
    y = RMSNorm(x; eps)
    next_windows = Stack(ws..., axis=0)
    next_states = Stack(bs..., axis=0)
}

model LogLinearGatedDeltaNet(@dtype(:int64) ids: [N, T]; vocab: int = 32000, dim: int = 1536,
                             layers: int = 21, heads: int = 6, keys: int = 192,
                             values: int = 384, levels: int = 15, kernel: int = 4,
                             hidden: int = 4096, eps: float = 1e-6) -> (logits: [N, T, vocab]) {
    """
    Log-Linear Gated DeltaNet. `logits[:, t]` scores the token after `ids[:, t]`.

    Args:
        keys: width of a query and of a key per head.
        values: width of a value per head.
        levels: number of buckets, enough for texts of `2^(levels - 1)` tokens.
    """
    param words: [vocab, dim]
    windows = zeros([layers, N, kernel - 1, heads * (2 * keys + values)])
    states = zeros([layers, N, heads, levels, keys, values])
    (y, _, _) = Decoder(Gather(words, ids), windows, states, zeros([1]); layers, hidden,
                        mixer=GatedDeltaMixer(; eps), eps)
    logits = Linear(y, out=vocab, use_bias=false)
}

model LogLinearMamba2(@dtype(:int64) ids: [N, T]; vocab: int = 32000, dim: int = 1536,
                      layers: int = 21, heads: int = 48, keys: int = 128, values: int = 64,
                      levels: int = 15, kernel: int = 4, hidden: int = 4096, eps: float = 1e-5)
    -> (logits: [N, T, vocab]) {
    """Log-Linear Mamba-2. `logits[:, t]` scores the token after `ids[:, t]`."""
    param words: [vocab, dim]
    windows = zeros([layers, N, kernel - 1, heads * values + 2 * keys])
    states = zeros([layers, N, heads, levels, keys, values])
    (y, _, _) = Decoder(Gather(words, ids), windows, states, zeros([1]); layers, hidden,
                        mixer=Mamba2Mixer(; eps), eps)
    logits = Linear(y, out=vocab, use_bias=false)
}

model LogLinearGenerate(@dtype(:int64) prompt: [N, P]; vocab: int = 32000, dim: int = 1536,
                        layers: int = 21, heads: int = 6, keys: int = 192, values: int = 384,
                        levels: int = 15, kernel: int = 4, hidden: int = 4096, eps: float = 1e-6,
                        max_new: int = 128, eos: int = 2) -> (output: [N, P + max_new]) {
    """
    Continues every prompt with the most probable tokens of Log-Linear Gated DeltaNet until </s>
    or by `max_new` tokens. After the prompt every step reads only the last token, the buckets and
    the inputs of the last three steps. The prompts of a batch have the same length.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, hidden, mixer=GatedDeltaMixer(; eps), eps)
    let head = Linear(; out=vocab, use_bias=false)
    windows = zeros([layers, N, kernel - 1, heads * (2 * keys + values)])
    states = zeros([layers, N, heads, levels, keys, values])
    (y, windows, states) = decoder(Gather(words, prompt), windows, states, zeros([1]))
    token = ArgMax(head(y[:, P - 1]), axis=-1)
    tokens = Concat(prompt, Expand(arange(eos + 1, start=eos), [N, max_new]), axis=1)
    tokens = Where(arange(P + max_new) .== P, Unsqueeze(token, axis=1), tokens)
    ended = token .== eos
    step = arange(P + 1.0, start=P, step=1.0)
    while !All(ended), max=max_new - 1 {
        (y, windows, states) = decoder(Gather(words, Unsqueeze(token, axis=1)), windows, states,
                                       step)
        token = Where(ended, eos, ArgMax(head(y[:, 0]), axis=-1))
        step = step + 1.0
        tokens = Where(arange(P + max_new, step=1.0) .== step, Unsqueeze(token, axis=1), tokens)
        ended = ended .| (token .== eos)
    }
    output = tokens
}
```

- **Fidelity:** faithful to both released models. `LogLinearGenerate` generates with Log-Linear
  Gated DeltaNet; `LogLinearMamba2` works the same way. The official code multiplies the queries by
  `1 / √192` and divides the bucket weights by it, which cancels. Left out: the chunkwise algorithm,
  which computes the same function, and other ways to compute the weights that the released models
  do not use.
- **Checked:** with the released weights the scores differ by at most 8.4e-5 (Log-Linear Gated
  DeltaNet, range -16 to 22) and 3.6e-5 (Log-Linear Mamba-2, range -20 to 21) from the recurrence of
  the official code, for texts of 1 to 60 tokens, with the same most probable token everywhere.
  `LogLinearGenerate` gives the same tokens as this recurrence run on the whole text again for every
  token.
- **Parameters:** 795,690,462 for Log-Linear Gated DeltaNet and 825,465,312 for Log-Linear Mamba-2,
  as in the released files: token table and output matrix 49,152,000 each, 21 blocks of 33,208,806
  or 34,626,656 and the last norm.
- **Std ops:** `Concat`, `SiLU`, `Conv`, `Expand`, `arange`, `const`, `Reshape`, `floor`,
  `Where`, `CumSum`, `Sum`, `Unsqueeze`, `Linear`, `Softplus`, `Rearrange`, `Split`, `L2Normalize`,
  `exp`, `Sigmoid`, `RMSNorm`, `GatedMLP`, `Stack`, `zeros`, `Gather`, `ArgMax`, `All`.
- **Local layers:** `CausalConv`, `BucketAttention`, `BucketWeights`, `GatedDeltaMixer`,
  `Mamba2Mixer` and `Decoder`.
- **ONNX:** all three models export with `sinnd-onnx`: `LogLinearGatedDeltaNet` has 1,396 nodes and
  21 `Scan` loops (2,344 nodes with the loop bodies), `LogLinearMamba2` 1,248 (2,091) and
  `LogLinearGenerate` 1,429 (4,618). The weights exceed the 2 GiB of a protobuf file and need
  `--external-data`.

## References

- **Paper:** Han Guo, Songlin Yang, Tarushii Goel, Eric P. Xing, Tri Dao, Yoon Kim, "Log-Linear
  Attention", ICLR 2026. <https://arxiv.org/abs/2506.04761>
- **Code:** <https://github.com/HanGuo97/log-linear-attention>
- **Reference implementation:** the official code; released models
  <https://huggingface.co/hanguo/log-linear-attention>
- **Further reading:** Songlin Yang, Jan Kautz, Ali Hatamizadeh, "Gated Delta Networks: Improving
  Mamba2 with Delta Rule", ICLR 2025. <https://arxiv.org/abs/2412.06464>; Tri Dao, Albert Gu,
  "Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space
  Duality", ICML 2024 (Mamba-2). <https://arxiv.org/abs/2405.21060>
