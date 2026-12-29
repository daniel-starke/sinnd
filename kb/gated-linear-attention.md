---
name: Gated Linear Attention
aliases: [GLA, GLA Transformer, Gated Linear Attention Transformer]
authors: [Songlin Yang, Bailin Wang, Yikang Shen, Rameswar Panda, Yoon Kim]
organization: [Massachusetts Institute of Technology, MIT-IBM Watson AI Lab]
published: 2023-12-11
venue: ICML 2024
field: sequence
fields: [language]
tags: [linear-attention, gated, recurrence, matrix-state, data-dependent-decay, hardware-efficient, chunkwise, linear-time, constant-memory, language-model, decoder]
parameters:
  GLA 340M: 341.7M
  GLA 1.3B: 1.37B
  GLA 2.7B: 2.70B
license: MIT
sinnd: faithful
---

# Gated Linear Attention

Gated Linear Attention (GLA) replaces the fixed decay of RetNet-style linear attention with a
data-dependent gate on every key channel of the recurrent matrix state. The paper also introduces
FlashLinearAttention, an I/O-aware chunkwise algorithm that trains the layer faster than
FlashAttention-2 even at short lengths. GLA Transformers match a LLaMA-style Transformer at 340M and
1.3B parameters, beat RetNet and Mamba on recall-intensive tasks and length extrapolation, and
decode with a constant-size state.

## Purpose and applications

Linear attention computes the same causal sum in two ways: a parallel form like attention and a
recurrence with a matrix state `S` of size `d_k x d_v` per head. The recurrence costs linear time in
the sequence length and keeps no growing key-value cache, but linear attention is weaker than
softmax attention, partly because its state has no forget gate. RetNet adds a single fixed decay per
head, and Mamba makes the decay depend on the input, but in a form that cannot be computed with
matrix products, the fastest operation of GPUs, which limits the size of its state.

GLA finds the middle ground: the gate is a low-rank projection followed by a sigmoid raised to
`1/16`, one value per key channel, applied along the rows of the matrix state. This keeps a
chunkwise form with matrix products, allows large states and adds forgetting that depends on the
token at a small cost in parameters. The training algorithm and its library Flash Linear Attention
(FLA) became the base of many later layers, such as Gated DeltaNet and Kimi Delta Attention.

## Key innovations

- **Data-dependent per-key-channel gate** (Sections 4.1 and Table 1): the state update is
  `S_t = diag(α_t) S_{t-1} + k_t^T v_t` with `α_t = σ(x_t W_α^1 W_α^2 + b_α)^(1/τ)`, rank 16 and
  temperature `τ = 16`. It sits between RetNet's data-independent scalar decay and a full
  outer-product gate, so each key channel has its own learned forgetting rate while the value
  dimension shares it. The temperature moves the gates closer to one, so that the model forgets
  slowly.
- **Hardware-efficient chunkwise training (FlashLinearAttention)** (Section 3 and 4.2-4.3): the
  recurrence splits into chunk-level state passing and intra-chunk attention-like products.
  Secondary-level sub-chunks compute cross-sub-chunk terms with half-precision matmuls and only the
  diagonal sub-chunks in full precision, where the log-space decay needs exact arithmetic; a closed
  form for the gradient of `log α_t` avoids storing the states of all tokens. The algorithm for
  plain linear attention is faster than FlashAttention-2 (Figure 2), and GLA trains faster than
  Mamba (Figure 6).
- **GLA Transformer block** (Section 4.4): multi-head GLA with query/key dimension `d/2` and value
  dimension `d`, four heads at all reported scales, per-head normalization after the recurrence, a
  swish output gate and an output projection, interleaved with a SwiGLU feed-forward network in
  pre-norm residual blocks. The model has no position embeddings.

## Architecture

Reference variant: the released 1.3B model: 24 blocks of width 2,048 with 4 heads of 256 channels
for queries and keys and 512 for values.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids of the Mistral tokenizer, 32,000 tokens | `[N, T]` |
| Embedding | learned 32,000 x 2,048 table, not shared with the output | `[N, T, 2048]` |
| 24 blocks | RMS norm; queries and keys 2,048 → 1,024 each, values 2,048 → 2,048 | `[N, T, 4, 256]` twice, `[N, T, 4, 512]` |
| | forget gate: linear 2,048 → 16 → 1,024, sigmoid, power 1/16 | `[N, T, 4, 256]` |
| | recurrence `S_t = diag(α_t) S_t-1 + k_tᵀ v_t`, `o_t = q_t S_t` | `[N, T, 4, 512]`, state `[N, 4, 256, 512]` |
| | RMS norm per head, multiply by `SiLU` of a linear map of the input, linear 2,048 → 2,048, residual | `[N, T, 2048]` |
| | RMS norm; SwiGLU 2,048 → 5,632 → 2,048, residual | `[N, T, 2048]` |
| Output | RMS norm, linear 2,048 → 32,000 | `[N, T, 32000]` |

Queries are divided by `√256`. Only the second matrix of the forget gate has a bias. The paper
writes layer norms and a bias in the output gate; the authors' small stand-alone module has a layer
norm without learned scale after each head and that bias, while the released models use RMS norms,
one learned scale of 512 channels for all heads and no bias.

## Features

- **Constant-state decoding:** each layer keeps one `256 x 512` matrix per head, 524,288 floats (2
  MiB in 32 bits), 48 MiB for the 24 layers of the 1.3B model, independent of the length of the
  text.
- **No positional encoding:** position enters only through the order of the recurrence and the
  decay.
- **Long-context training and extrapolation:** trained on sequences of 2,048 tokens, GLA
  extrapolates better than Mamba and RetNet at most positions of PG19 and keeps its quality up to
  18K tokens on SlimPajama; training on 8K tokens, or on 24K with gradients cut every 2K, improves
  it further.
- **Released checkpoints:** `fla-hub/gla-340M-15B` (341,707,776 parameters), `fla-hub/gla-1.3B-100B`
  (1,365,514,240) and `fla-hub/gla-2.7B-100B` (2,703,583,744), base models named after their number
  of training tokens.
- **Implementation:** FLA has Triton kernels for the chunkwise and the recurrent form.

## Compute and data

- **Training data:** a 100B-token subset of SlimPajama, tokenized with the Mistral tokenizer (32,000
  pieces), sequences of 2,048 tokens.
- **Training setup:** 340M models train on 15B tokens with batch size 0.5M tokens, 1.3B models on
  100B tokens with batch size 2M tokens; AdamW with maximum learning rate 3e-4, cosine schedule with
  0.5B/1B-token warmup, initial and final learning rate 3e-5, weight decay 0.01 and gradient
  clipping 1.0. The baselines use the same data and token budgets.
- **Results:** 1.3B GLA reaches WikiText perplexity 17.22 (Transformer++ 16.85), LAMBADA perplexity
  14.47 (13.44) and an average zero-shot accuracy of 51.0 (50.9); 340M GLA reaches WikiText
  perplexity 28.65 (Transformer++ 28.39) and average 41.5 (41.2) (Table 2). On recall-intensive
  tasks the 1.3B model reaches 19.9 FDA, 50.6 SWDE and 42.6 SQuAD, ahead of RetNet (14.3, 42.8,
  34.7) and Mamba (6.2, 41.4, 35.2) but below Transformer++ on FDA (27.4) and SWDE (66.6); on SQuAD
  it beats Transformer++ (31.5) (Table 3). In the ablation with 340M parameters and 7B tokens the
  training perplexity is 14.77 for GLA, 23.21 without a gate, 16.55 with a data-independent scalar
  decay, 15.56 with a data-dependent scalar gate, 15.29 with 8 heads and 14.61 with 1 head (Table
  4).
- **Efficiency:** the kernel for plain linear attention is faster than FlashAttention-2 even at 1K
  tokens (Figure 2). On an H100 the 1.3B GLA trains faster than Mamba, with an advantage that grows
  beyond 4,096 tokens (Figure 6).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| GLA 340M | 2023 | Width 1,024, 24 layers, 4 heads of 128 / 256 channels, 15B training tokens | — |
| GLA 2.7B | 2024 | Width 2,560, 32 layers; not in the paper | — |
| GLA with short convolution | 2024 | FLA option `use_short_conv` adds causal depthwise width-4 convolutions with SiLU on q, k and v; off in the released checkpoint | — |
| HGRN2 | 2024 | The key is one minus the forget gate, whose lower bound grows with the layer | [HGRN](hgrn.md) |
| Gated DeltaNet | 2024 | One decay per head, and the delta rule, which replaces the value stored for a key | [Gated DeltaNet](gated-deltanet.md) |
| Kimi Delta Attention | 2025 | Delta rule with one decay per key channel, in a hybrid decoder | [Kimi Linear](kimi-linear.md) |

## Lineage

- **Predecessors:** [Linear Transformer](linear-transformer.md) (linear attention and its recurrent
  matrix state), [RetNet](retnet.md) (fixed-decay matrix recurrence, head normalization and output
  gate), [Mamba](mamba.md) (a decay that depends on the input) and the
  [Transformer](transformer.md), whose blocks it keeps.
- **Successors:** [HGRN2](hgrn.md) and [Gated DeltaNet](gated-deltanet.md), which use its training
  algorithm, and the hybrid decoders [Qwen3-Next](qwen3-next.md) and [Kimi Linear](kimi-linear.md).

## Strengths and weaknesses

### Strengths

- Training in linear time and decoding with constant memory, with an exact chunkwise form for
  training.
- The decay per key channel depends on the token. At 1.3B GLA beats RetNet in all tests and Mamba in
  recall, and its average accuracy matches the Transformer (51.0 against 50.9).
- Matrix products do most of the work in training, so the 1.3B model trains faster than Mamba
  although its state is larger.

### Weaknesses

- The state is a full matrix per head (524,288 values per layer in the 1.3B model), much larger than
  the states of Mamba or RWKV-4.
- Recall-intensive information extraction still lags softmax Transformers: the paper's 1.3B model is
  below Transformer++ on FDA (19.9 against 27.4) and SWDE (50.6 against 66.6).
- Fast training needs special kernels; a plain loop over the tokens is far slower, and the products
  of gates have to be computed with logarithms in full precision.
- The paper has no larger model than 1.3B, trained on 100B tokens with a context of 2K, and names
  this as a limitation.

## SiNND

```sinnd
import std.nn

layer GatedRecurrence(q: [N, T, H, K], k: [N, T, H, K], v: [N, T, H, V], decay: [N, T, H, K],
                      memory: [N, H, K, V]) -> (y: [N, T, H, V], last: [N, H, K, V]) {
    """
    Gated linear attention as a recurrence (paper Eq. 3): `S_t = diag(α_t) S_t-1 + k_t' v_t` and
    `o_t = q_t S_t`, with one gate `α_t = exp(decay_t)` per key channel. It starts from `memory`,
    and `last` is the final state.
    """
    y = scan (q_t, k_t, v_t, decay_t) in (q, k, v, decay), axis=1 {
        memory = Unsqueeze(exp(decay_t), axis=-1) .* memory
        memory = memory + Unsqueeze(k_t, axis=-1) .* Unsqueeze(v_t, axis=-2)
        yield Sum(memory .* Unsqueeze(q_t, axis=-1), axes=-2)
    }
    last = memory
}

layer GLA(x: [N, T, D], memory: [N, H, K, V]; rank: int, temperature: float, eps: float)
    -> (y: [N, T, D], last: [N, H, K, V]) {
    """
    Multi-head gated linear attention (paper §4.4). The forget gate `sigmoid(..)^(1/temperature)`
    comes from a projection of low `rank`; every head is normalized on its own and multiplied by
    a swish gate.
    """
    q = Rearrange(Linear(x, out=H * K, use_bias=false), [N, T, (H, K)], [N, T, H, K])
    k = Rearrange(Linear(x, out=H * K, use_bias=false), [N, T, (H, K)], [N, T, H, K])
    v = Rearrange(Linear(x, out=H * V, use_bias=false), [N, T, (H, V)], [N, T, H, V])
    forget = Linear(Linear(x, out=rank, use_bias=false), out=H * K)
    # the logarithm of the sigmoid
    decay = -Softplus(-forget) / temperature
    decay = Rearrange(decay, [N, T, (H, K)], [N, T, H, K])
    (heads, last) = GatedRecurrence(q * K^-0.5, k, v, decay, memory)
    heads = Rearrange(RMSNorm(heads; eps), [N, T, H, V], [N, T, (H, V)])
    y = Linear(SiLU(Linear(x, out=H * V, use_bias=false)) .* heads, out=D, use_bias=false)
}

layer Decoder(x: [N, T, D], states: [layers, N, H, K, V]; layers: int, hidden: int, rank: int,
              temperature: float, eps: float)
    -> (y: [N, T, D], next_states: [layers, N, H, K, V]) {
    """
    `layers` blocks of gated linear attention and SwiGLU, each after a normalization, and the
    final norm.
    """
    lasts = for i in 0:layers {
        (a, last) = GLA(RMSNorm(x; eps), states[i]; rank, temperature, eps)
        x = x + a
        x = x + GatedMLP(RMSNorm(x; eps); hidden)
        yield last
    }
    y = RMSNorm(x; eps)
    next_states = Stack(lasts..., axis=0)
}

model GLATransformer(@dtype(:int64) ids: [N, T]; vocab: int = 32000, dim: int = 2048,
                     layers: int = 24, heads: int = 4, keys: int = 1024, hidden: int = 5632,
                     rank: int = 16, temperature: float = 16.0, eps: float = 1e-6)
    -> (logits: [N, T, vocab]) {
    """
    GLA 1.3B. `logits[:, t]` scores the token after `ids[:, t]`.

    Args:
        keys: width of the queries and of the keys of all heads together.
    """
    param words: [vocab, dim]
    states = zeros([layers, N, heads, keys ÷ heads, dim ÷ heads])
    (y, _) = Decoder(Gather(words, ids), states; layers, hidden, rank, temperature, eps)
    logits = Linear(y, out=vocab, use_bias=false)
}

model GLAGenerate(@dtype(:int64) prompt: [N, P]; vocab: int = 32000, dim: int = 2048,
                  layers: int = 24, heads: int = 4, keys: int = 1024, hidden: int = 5632,
                  rank: int = 16, temperature: float = 16.0, eps: float = 1e-6,
                  max_new: int = 128, eos: int = 2) -> (output: [N, P + max_new]) {
    """
    Continues every prompt with the most probable tokens until </s> or by `max_new` tokens. After
    the prompt every step reads only the last token: the states are all that is kept. The prompts
    of a batch have the same length.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, hidden, rank, temperature, eps)
    let head = Linear(; out=vocab, use_bias=false)
    states = zeros([layers, N, heads, keys ÷ heads, dim ÷ heads])
    (y, states) = decoder(Gather(words, prompt), states)
    token = ArgMax(head(y[:, P - 1]), axis=-1)
    tokens = Concat(prompt, Expand(arange(eos + 1, start=eos), [N, max_new]), axis=1)
    tokens = Where(arange(P + max_new) .== P, Unsqueeze(token, axis=1), tokens)
    ended = token .== eos
    step = arange(P + 2, start=P + 1)
    while !All(ended), max=max_new - 1 {
        (y, states) = decoder(Gather(words, Unsqueeze(token, axis=1)), states)
        token = Where(ended, eos, ArgMax(head(y[:, 0]), axis=-1))
        tokens = Where(arange(P + max_new) .== step, Unsqueeze(token, axis=1), tokens)
        ended = ended .| (token .== eos)
        step = step + 1
    }
    output = tokens
}
```

- **Fidelity:** faithful to the released 1.3B model. Left out: the chunkwise algorithm, which
  computes the same function, the optional short convolutions of the FLA layer, which the released
  models do not use, and dropout.
- **Checked:** with the released weights the scores differ by at most 5.2e-5 (range -23 to 23) from
  the parallel form of the paper (Eq. 4) in the reference model, for texts of 1 to 200 tokens, with
  the same most probable token everywhere. `GLAGenerate` gives the same tokens as this form run on
  the whole text again for every token.
- **Recurrence:** std has the layer `GatedLinearAttention` for the same recurrence; the block writes
  it out because generation has to start from a given state and return the last one.
- **Parameters:** 1,365,514,240, as in the released file: token table and output matrix 65,536,000
  each, 24 blocks of 51,435,008 and the last norm.
- **Std ops:** `Unsqueeze`, `exp`, `Sum`, `Rearrange`, `Linear`, `Softplus`, `RMSNorm`, `SiLU`,
  `GatedMLP`, `Stack`, `zeros`, `Gather`, `ArgMax`, `Concat`, `Expand`, `arange`, `Where`, `All`.
- **Local layers:** `GatedRecurrence`, `GLA` and `Decoder`.
- **ONNX:** both models export with `sinnd-onnx`: `GLATransformer` has 907 nodes and 24 `Scan` loops
  (1,195 nodes with the loop bodies), `GLAGenerate` 940 (2,387). The weights exceed the 2 GiB of a
  protobuf file and need `--external-data`.

## References

- **Paper:** Songlin Yang, Bailin Wang, Yikang Shen, Rameswar Panda, Yoon Kim, "Gated Linear
  Attention Transformers with Hardware-Efficient Training", ICML 2024.
  <https://arxiv.org/abs/2312.06635>
- **Code:** Flash Linear Attention <https://github.com/fla-org/flash-linear-attention> (MIT);
  stand-alone module <https://github.com/berlino/gated_linear_attention>
- **Reference implementation:** released weights <https://huggingface.co/fla-hub/gla-1.3B-100B>
- **Further reading:** Yutao Sun et al., "Retentive Network: A Successor to Transformer for Large
  Language Models", 2023. <https://arxiv.org/abs/2307.08621>; Songlin Yang et al., "Gated Delta
  Networks: Improving Mamba2 with Delta Rule", ICLR 2025. <https://arxiv.org/abs/2412.06464>
