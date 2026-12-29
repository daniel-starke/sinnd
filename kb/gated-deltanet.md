---
name: Gated DeltaNet
aliases: [Gated Delta Networks, GDN, GatedDeltaNet]
authors: [Songlin Yang, Jan Kautz, Ali Hatamizadeh]
organization: [MIT CSAIL, NVIDIA]
published: 2024-12-09
venue: ICLR 2025
field: sequence
fields: [language]
tags: [linear-attention, delta-rule, gated-delta-rule, gated-linear-attention, matrix-state, recurrent, linear-time, constant-memory, depthwise-convolution, l2-normalization, output-gate, language-model, decoder, hybrid, sliding-window-attention]
parameters:
  Gated DeltaNet 1.3B: 1.31B
  Gated DeltaNet 1.3B (FLA): 1.47B
license: NVIDIA Source Code License-NC (official code), MIT (Flash Linear Attention)
sinnd: faithful
---

# Gated DeltaNet

Gated DeltaNet adds a data-dependent scalar decay to the delta rule of DeltaNet: a forget gate can
erase the matrix state quickly after a context switch, while the delta update still writes each new
key-value pair precisely. It comes with a hardware-efficient chunkwise training algorithm and beats
Mamba2 and DeltaNet at 400M and 1.3B parameters; hybrids that alternate the layer with a 2K
sliding-window attention layer add local context and beat a Transformer++ baseline on the paper's
retrieval and long-context benchmarks.

## Purpose and applications

Linear-attention language models keep a fixed-size matrix state per head and run in linear time, but
two established updates have complementary weaknesses (Section 1). Mamba2 multiplies the state by a
data-dependent scalar decay and adds `v_t k_t'`, which clears memory quickly but forgets all
associations equally. DeltaNet replaces an old pair softly through the delta rule,
`S_t = S_t-1 (I - beta_t k_t k_t') + beta_t v_t k_t'`, which gives precise associative recall but
cannot clear many associations at once. The gated delta rule combines both in Equation 10,
`S_t = S_t-1 (alpha_t (I - beta_t k_t k_t')) + beta_t v_t k_t'` with `alpha_t` in `(0, 1)`, and the
paper reads it as one step of online gradient descent with an adaptive weight decay on the
fast-weight matrix `S` (Table 1). A single-needle case study shows the two halves separately:
without decay DeltaNet retains a passkey at 8K tokens (98.8%) but collapses on changing values at 4K
(22.4%), Mamba2 retains the passkey at only 30.4%, and the gated rule keeps 91.8% and 27.6%, with
92.2% on numbers in a haystack at 4K against 18.6% for DeltaNet and 56.2% for Mamba2 (Table 2). The
layer replaces attention in language models. Qwen3-Next, Qwen3.5 and Olmo Hybrid use it for most of
their layers, and Kimi Delta Attention is a variant of it.

## Key innovations

- **Gated delta rule** (Section 3.1, Equation 10):
  `S_t = S_t-1 (alpha_t (I - beta_t k_t k_t')) + beta_t v_t k_t'`, where `alpha_t` in `(0, 1)` is a
  learned decay and `beta_t` the writing strength. Setting `alpha_t = 1` gives DeltaNet; without the
  correction term it is the rule of Mamba2. Table 1 writes the five rules as online learning
  objectives and shows Gated DeltaNet's objective
  `||S_t - alpha_t S_t-1||_F^2 - 2 <S_t k_t, beta_t (v_t - alpha_t S_t-1 k_t)>`, which adds an
  adaptive weight decay to DeltaNet's regression loss.
- **Chunkwise training with diagonal gating** (Section 3.3, Equations 11-13): the recurrence is
  expanded inside chunks of `C` tokens, the cumulative decay `gamma` is applied to queries, keys,
  `W` and the incoming state, and the generalized Householder products are compressed with the WY
  representation and a UT transform. The resulting chunk algorithm consists of matmuls, runs on
  tensor cores and is about as fast as that of DeltaNet.
- **Delta-rule block design** (Section 3.4, Figure 1, Table S.1): queries, keys and values pass a
  depthwise short causal convolution with `SiLU`, queries and keys get L2 normalization, the output
  is normalized and gated, and the decay uses Mamba2's per-head parameterization. The 400M ablation
  drops perplexity from 30.87 to 27.35 with the gated rule, 28.95 without the short convolution,
  29.12 without the output gate and 27.55 without output normalization; L2 normalization with `SiLU`
  is the best feature map, L1 with ReLU the worst (30.79).
- **Hybrid token mixers** (Section 3.4, Appendix B.2): `GatedDeltaNet-H1` alternates Gated DeltaNet
  layers with 2K sliding-window attention, `GatedDeltaNet-H2` stacks Mamba2, Gated DeltaNet and
  sliding-window attention; the best order is Mamba2, Gated DeltaNet, SWA (Table S.2). The hybrids
  beat the purely recurrent models and Samba in retrieval (Table 4) and on LongBench (Table 5).

## Architecture

Reference variant: `GatedDeltaNet_1.3B` of the official code: 16 blocks of width 2,400 with 9 heads
of 200 channels for queries and keys and 400 for values.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids of the Llama 2 tokenizer, 32,000 tokens | `[N, T]` |
| Embedding | learned 32,000 x 2,400 table, shared with the output | `[N, T, 2400]` |
| 16 blocks | RMS norm; linear 2,400 → 1,800 + 1,800 + 3,600, causal depthwise convolution with kernel 4, SiLU | `[N, T, 9, 200]` twice, `[N, T, 9, 400]` |
| | scale queries and keys to length 1 | `[N, T, 9, 200]` twice |
| | decay `α = exp(-exp(A) softplus(..))` and writing strength `β = sigmoid(..)` | `[N, T, 9]` each |
| | gated delta rule | `[N, T, 9, 400]`, state `[N, 9, 200, 400]` |
| | RMS norm per head, multiply by `SiLU` of a linear map of the input, linear 3,600 → 2,400, residual | `[N, T, 2400]` |
| | RMS norm; SwiGLU 2,400 → 5,888 → 2,400, residual | `[N, T, 2400]` |
| Output | RMS norm, product with the token table | `[N, T, 32000]` |

Written with the state `M = Sᵀ` of `200 x 400` numbers per head, one step is `M' = α M`,
`M = M' + β k (v - M'ᵀ k)ᵀ` and the output `Mᵀ q`: the state fades, then the value stored for the
key moves towards the new value. `A` is a learned number per head. The queries are divided by
`√200`, which matters only for the `eps` of the norm that follows. The projection to `β` has a bias
in the official code. There is no positional encoding.

For generation a layer keeps the states and the last three inputs of the convolutions.

## Features

- **Decoder-only language model:** trained on sequences of 4K tokens, without positional embedding;
  the hybrids have attention in a window of 2,048 tokens.
- **Constant-size state:** a `200 x 400` matrix per head, 720,000 values per layer and 11.52M values
  (46.1 MB in 32 bits) for all 16 layers, independent of the context length; the short convolutions
  add 21,600 values per layer.
- **Variants:** the official code defines `GatedDeltaNet_0.4B` (11 blocks, width 1,536),
  `GatedDeltaNet_H1_0.4B`, `GatedDeltaNet_1.3B` and `GatedDeltaNet_H1_1.3B` (18 blocks, width 2,304,
  MLP 6,144); H2 is only in the paper.
- **Weights and code:** NVIDIA releases only code, for non-commercial use, and recommends the faster
  kernels of Flash Linear Attention (FLA, MIT). `m-a-p/1.3B-100B-GatedDeltaNet-pure` is a released
  model with FLA's layer: 24 blocks of width 2,048, 8 heads of 256 channels for queries, keys and
  values, a separate output matrix and no bias for `β`.

## Compute and data

- **Training data:** 100B tokens sampled from FineWeb-Edu for the 1.3B models (400M ablations: 15B),
  Llama 2 tokenizer, sequences of 4,096 tokens.
- **Training cost:** AdamW with peak learning rate 4e-4, weight decay 0.1, gradient clipping 1.0,
  cosine annealing after a 1B-token warm-up, global batch 0.5M tokens. The paper reports no GPU
  count or wall-clock time; Figure 3 measures 1.3B training throughput on one H100, where Gated
  DeltaNet is as fast as DeltaNet and 2-3K tokens/s slower than Mamba2; the hybrids are faster than
  the models with one kind of layer.
- **Results:** 1.3B Gated DeltaNet reaches WikiText perplexity 16.42 and LAMBADA perplexity 12.17,
  and a zero-shot common-sense average of 55.32 (Mamba2 16.56 / 12.56 / 54.89, DeltaNet 17.71 /
  16.88 / 52.14, Transformer++ 18.53 / 18.32 / 52.25, Gated DeltaNet-H1 16.07 / 12.12 / 56.40, H2
  15.91 / 12.55 / 56.18; Table 3). On real-world recall tasks it averages 30.6 accuracy against 29.8
  for Mamba2 and 37.0 for Transformer++, while H1 and H2 reach 39.0 and 40.1 (Table 4). On
  LongBench's 14 tasks it averages 16.6, H1 17.8 and H2 18.4 against 15.9 for Samba and 11.0 for
  Transformer++ (Table 5). On the S-NIAH suite at 1.3B it scores 98.4 / 88.4 / 91.4 / 91.8 at 1K /
  2K / 4K / 8K on S-NIAH-1, 100.0 / 99.8 / 92.2 / 29.6 on S-NIAH-2 and 86.6 / 84.2 / 27.6 at 1K / 2K
  / 4K on S-NIAH-3 (Table 2), and on six benchmarks with up to 20K tokens it has the lowest overall
  perplexity of the recurrent models.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Gated DeltaNet-H1 | 2024 | Alternates Gated DeltaNet with 2K sliding-window attention; official `GatedDeltaNet_H1_1.3B`: 18 blocks, width 2,304, MLP 6,144, `gated_delta_per_layer = 2` | — |
| Gated DeltaNet-H2 | 2024 | Stacks Mamba2, Gated DeltaNet and sliding-window attention; the Mamba2 -> Gated DeltaNet -> SWA order is best (Table S.2, 500M model) | — |
| Gated DeltaNet 0.4B / H1 0.4B | 2024 | Official configs: 11 blocks of width 1,536 (H1: 12 blocks), MLP 6,144, window 2,048 | — |
| FLA 1.3B | 2025 | Layer of Flash Linear Attention: no bias for `β`; the released model has 24 blocks of width 2,048 with 8 heads of 256 channels | — |
| Qwen3-Next | 2025 | Three Gated DeltaNet layers per layer of gated attention, and mixture-of-experts networks | [Qwen3-Next](qwen3-next.md) |
| Kimi Linear | 2025 | One decay per key channel (Kimi Delta Attention); three such layers per attention layer | [Kimi Linear](kimi-linear.md) |
| Log-Linear Gated DeltaNet | 2025 | Several states per head for parts of the past of growing length | [Log-Linear Attention](log-linear-attention.md) |
| DeltaNet | 2024 | No decay (`alpha_t = 1`) | — |
| Mamba-2 | 2024 | Decay per head without the delta rule | [Mamba](mamba.md) |

## Lineage

- **Predecessors:** DeltaNet (Schlag et al., 2021; Yang et al., 2024, with the chunkwise training
  algorithm), [Gated Linear Attention](gated-linear-attention.md) (matrix state with a decay that
  depends on the token), [Mamba](mamba.md) (the decay of Mamba-2) and [RetNet](retnet.md) (norm and
  gate after the recurrence).
- **Successors:** [Qwen3-Next](qwen3-next.md) and Qwen3.5 (Gated DeltaNet layers in a 3:1 hybrid),
  [Kimi Linear](kimi-linear.md) (Kimi Delta Attention),
  [Log-Linear Attention](log-linear-attention.md) and Olmo Hybrid.

## Strengths and weaknesses

### Strengths

- The gated delta rule combines the two useful memory operations: rapid erasure through `alpha_t`
  and targeted replacement through the delta correction. At 1.3B it beats Mamba2 and DeltaNet on
  language modeling (WikiText 16.42), common-sense reasoning (55.32 average) and synthetic recall
  (S-NIAH-2 92.2 at 4K against 56.2 and 18.6).
- Constant memory per text (46.1 MB in 32 bits at 1.3B) and constant time per token.
- The training algorithm consists of matrix products and is as fast as that of DeltaNet.
- Combined with attention in a window of 2K tokens it is stronger still: H1 and H2 reach 39.0 and
  40.1 on real-world recall against 37.0 for Transformer++ and 30.6 for the pure model, and 17.8 and
  18.4 on LongBench.

### Weaknesses

- A fixed `200 x 400` matrix per head limits precise memory: S-NIAH-2 falls from 99.8 at 2K to 29.6
  at 8K and S-NIAH-3 from 84.2 at 2K to 27.6 at 4K; on real-world retrieval the pure model trails
  Transformer++ (30.6 against 37.0) and needs the hybrid attention layers.
- The state is large for a recurrence, 720,000 values per layer at 1.3B.
- Fast training needs special kernels; Mamba2 trains slightly faster.
- There are no official weights, and the official code may not be used commercially.

## SiNND

```sinnd
import std.nn

layer CausalConv(x: [N, T, W], window: [N, C, W]) -> (y: [N, T, W], next_window: [N, C, W]) {
    """
    Depthwise convolution over the current and the `C` previous steps, then SiLU; `window` holds
    the inputs before `x`.
    """
    text = Concat(window, x, axis=1)
    y = SiLU(Conv(text', out=W, kernel=C + 1, groups=W, use_bias=false)')
    next_window = text[:, T:end]
}

layer GatedDeltaRule(q: [N, T, H, K], k: [N, T, H, K], v: [N, T, H, V], keep: [N, T, H],
                     strength: [N, T, H], memory: [N, H, K, V])
    -> (y: [N, T, H, V], last: [N, H, K, V]) {
    """
    Gated delta rule (paper Eq. 10, with the transposed state `M` of `K × V` per head). The state
    fades by the factor `keep`, then the value it holds for the key `k` moves towards `v` by
    `strength`: `M' = keep M` and `M = M' + strength k (v - k' M')'`; the output is `q' M`. The
    recurrence starts from `memory`, and `last` is the final state.
    """
    y = scan (q_t, k_t, v_t, keep_t, strength_t) in (q, k, v, keep, strength), axis=1 {
        memory = Reshape(keep_t, [N, H, 1, 1]) .* memory
        key = Unsqueeze(k_t, axis=-1)
        change = Unsqueeze(strength_t, axis=-1) .* (v_t - Sum(key .* memory, axes=-2))
        memory = memory + key .* Unsqueeze(change, axis=-2)
        yield Sum(Unsqueeze(q_t, axis=-1) .* memory, axes=-2)
    }
    last = memory
}

layer GatedDeltaMixer(x: [N, T, D], window: [N, C, W], memory: [N, H, K, V]; strength_bias: bool,
                      eps: float) -> (y: [N, T, D], next_window: [N, C, W], last: [N, H, K, V]) {
    """
    Token mixer (paper Figure 1): queries, keys and values pass a short convolution, queries and
    keys are scaled to length 1. The decay is that of Mamba-2, one number per head and token. Every
    head is normalized on its own and multiplied by a gate.
    """
    assert W == H * (2K + V), "`window` holds queries, keys and values"
    param A_log: [H]
    param dt_bias: [H]
    (qkv, next_window) = CausalConv(Linear(x, out=W, use_bias=false), window)
    (q, k, v) = Split(qkv, (H * K, H * K, H * V), axis=-1)
    q = L2Normalize(Rearrange(q, [N, T, (H, K)], [N, T, H, K]), eps=1e-6, guard=:inside)
    k = L2Normalize(Rearrange(k, [N, T, (H, K)], [N, T, H, K]), eps=1e-6, guard=:inside)
    v = Rearrange(v, [N, T, (H, V)], [N, T, H, V])
    rate = Softplus(Linear(x, out=H, use_bias=false) .+ dt_bias)
    keep = exp(-exp(A_log) .* rate)
    strength = Sigmoid(Linear(x, out=H, use_bias=strength_bias))
    (heads, last) = GatedDeltaRule(q * K^-0.5, k, v, keep, strength, memory)
    heads = Rearrange(RMSNorm(heads; eps), [N, T, H, V], [N, T, (H, V)])
    y = Linear(SiLU(Linear(x, out=H * V, use_bias=false)) .* heads, out=D, use_bias=false)
}

layer Decoder(x: [N, T, D], windows: [layers, N, C, W], states: [layers, N, H, K, V]; layers: int,
              hidden: int, strength_bias: bool, eps: float)
    -> (y: [N, T, D], next_windows: [layers, N, C, W], next_states: [layers, N, H, K, V]) {
    """
    `layers` blocks of the gated delta rule and SwiGLU, each after a normalization, and the final
    norm.
    """
    (ws, ms) = for i in 0:layers {
        (a, w, m) = GatedDeltaMixer(RMSNorm(x; eps), windows[i], states[i]; strength_bias, eps)
        x = x + a
        x = x + GatedMLP(RMSNorm(x; eps); hidden)
        yield (w, m)
    }
    y = RMSNorm(x; eps)
    next_windows = Stack(ws..., axis=0)
    next_states = Stack(ms..., axis=0)
}

layer Vocabulary(ids: [B...] = nothing, y: [B..., dim] = nothing; vocab: int, dim: int,
                 tied: bool) -> (out: [B..., R]) {
    """Vectors of the tokens `ids`, or scores of all tokens for `y`, with the same table if `tied`."""
    let R = ifelse(isnothing(y), dim, vocab)
    param words: [vocab, dim]
    if isnothing(y) {
        out = Gather(words, ids)
    } else if tied {
        out = y * words'
    } else {
        param scores: [vocab, dim]
        out = y * scores'
    }
}

model GatedDeltaNet(@dtype(:int64) ids: [N, T]; vocab: int = 32000, dim: int = 2400,
                    layers: int = 16, heads: int = 9, keys: int = 200, values: int = 400,
                    kernel: int = 4, hidden: int = 5888, strength_bias: bool = true,
                    tied: bool = true, eps: float = 1e-5) -> (logits: [N, T, vocab]) {
    """
    Gated DeltaNet 1.3B. `logits[:, t]` scores the token after `ids[:, t]`.

    Args:
        keys: width of a query and of a key per head.
        values: width of a value per head.
        tied: score the tokens with the token table instead of a table of its own.
    """
    let vocabulary = Vocabulary(; vocab, dim, tied)
    windows = zeros([layers, N, kernel - 1, heads * (2 * keys + values)])
    states = zeros([layers, N, heads, keys, values])
    (y, _, _) = Decoder(vocabulary(ids), windows, states; layers, hidden, strength_bias, eps)
    logits = vocabulary(nothing, y)
}

model GatedDeltaNetGenerate(@dtype(:int64) prompt: [N, P]; vocab: int = 32000, dim: int = 2400,
                            layers: int = 16, heads: int = 9, keys: int = 200,
                            values: int = 400, kernel: int = 4, hidden: int = 5888,
                            strength_bias: bool = true, tied: bool = true, eps: float = 1e-5,
                            max_new: int = 128, eos: int = 2) -> (output: [N, P + max_new]) {
    """
    Continues every prompt with the most probable tokens until </s> or by `max_new` tokens. After
    the prompt every step reads only the last token: the states and the inputs of the last three
    steps are all that is kept. The prompts of a batch have the same length.
    """
    let vocabulary = Vocabulary(; vocab, dim, tied)
    let decoder = Decoder(; layers, hidden, strength_bias, eps)
    windows = zeros([layers, N, kernel - 1, heads * (2 * keys + values)])
    states = zeros([layers, N, heads, keys, values])
    (y, windows, states) = decoder(vocabulary(prompt), windows, states)
    token = ArgMax(vocabulary(nothing, y[:, P - 1:P])[:, 0], axis=-1)
    tokens = Concat(prompt, Expand(arange(eos + 1, start=eos), [N, max_new]), axis=1)
    tokens = Where(arange(P + max_new) .== P, Unsqueeze(token, axis=1), tokens)
    ended = token .== eos
    step = arange(P + 2, start=P + 1)
    while !All(ended), max=max_new - 1 {
        (y, windows, states) = decoder(vocabulary(Unsqueeze(token, axis=1)), windows, states)
        token = Where(ended, eos, ArgMax(vocabulary(nothing, y)[:, 0], axis=-1))
        tokens = Where(arange(P + max_new) .== step, Unsqueeze(token, axis=1), tokens)
        ended = ended .| (token .== eos)
        step = step + 1
    }
    output = tokens
}
```

- **Fidelity:** faithful to `GatedDeltaNet_1.3B` of the official code. The released FLA model is the
  same block with `dim=2048`, `layers=24`, `heads=8`, `keys=256`, `values=256`, `hidden=5632`,
  `eps=1e-6`, `strength_bias=false` and `tied=false`. Left out: the chunkwise algorithm, which
  computes the same function, and the hybrids with attention.
- **Checked:** with the weights of the released FLA model the scores differ by at most 8.7e-5 (range
  -15 to 25) from the reference recurrence of FLA, for texts of 1 to 200 tokens, with the same most
  probable token everywhere, and `GatedDeltaNetGenerate` gives the same tokens as this recurrence
  run on the whole text again for every token. The official layout agrees to 3.1e-5 (range -30 to
  55) at a small size with random weights.
- **Recurrence:** std has the layer `DeltaRule` for the same recurrence; the block writes it out
  because generation has to start from a given state and return the last one. The three convolutions
  of the official code are one convolution over all channels.
- **Parameters:** 1,309,295,632: token table 76,800,000, 16 blocks of 77,030,827 and the last norm.
  The official layer also stores 9 numbers per block that it does not use. The released FLA model
  has 1,466,344,000 with such numbers and 1,466,343,808 without.
- **Std ops:** `Concat`, `SiLU`, `Conv`, `Reshape`, `Unsqueeze`, `Sum`, `Linear`, `Split`,
  `L2Normalize`, `Rearrange`, `Softplus`, `exp`, `Sigmoid`, `RMSNorm`, `GatedMLP`, `Stack`,
  `Gather`, `zeros`, `ArgMax`, `Expand`, `arange`, `Where`, `All`.
- **Local layers:** `CausalConv`, `GatedDeltaRule`, `GatedDeltaMixer`, `Decoder` and `Vocabulary`.
- **ONNX:** both models export with `sinnd-onnx`: `GatedDeltaNet` has 955 nodes and 16 `Scan` loops
  (1,227 nodes with the loop bodies), `GatedDeltaNetGenerate` 988 (2,477). The weights exceed the 2
  GiB of a protobuf file and need `--external-data`.

## References

- **Paper:** Songlin Yang, Jan Kautz, Ali Hatamizadeh, "Gated Delta Networks: Improving Mamba2 with
  Delta Rule", ICLR 2025. <https://arxiv.org/abs/2412.06464>
- **Code:** <https://github.com/NVlabs/GatedDeltaNet> (NVIDIA Source Code License-NC)
- **Reference implementation:** Flash Linear Attention
  <https://github.com/fla-org/flash-linear-attention> (MIT), released model
  <https://huggingface.co/m-a-p/1.3B-100B-GatedDeltaNet-pure>
- **Further reading:** Songlin Yang et al., "Parallelizing Linear Transformers with the Delta Rule
  over Sequence Length", NeurIPS 2024 (DeltaNet). <https://arxiv.org/abs/2406.06484>; Imanol Schlag,
  Kazuki Irie, Jürgen Schmidhuber, "Linear Transformers Are Secretly Fast Weight Programmers", ICML
  2021. <https://arxiv.org/abs/2102.11174>
