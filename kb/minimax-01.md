---
name: MiniMax-01
aliases: [MiniMax-Text-01, MiniMax-VL-01]
authors: [MiniMax, Aonian Li, Bangwei Gong, Bo Yang, Boji Shan, et al.]
organization: [MiniMax]
published: 2025-01-14
field: language
fields: [multimodal, sequence]
tags: [transformer, decoder-only, autoregressive, hybrid, linear-attention, lightning-attention, mixture-of-experts, moe, deepnorm, grouped-query-attention, rmsnorm, swiglu, rotary, long-context, open-weights]
parameters:
  MiniMax-Text-01: 456B / 45.9B
license: MIT (code), MiniMax Model License (weights)
sinnd: faithful
---

# MiniMax-01

A sparse language model with 456 billion parameters in which seven of eight layers have linear
attention, so that computation grows in proportion to the length of the text. It was trained with
texts of up to one million tokens and tested with four million.

## Purpose and applications

The aim was a model with the quality of leading commercial ones and a context ten times longer. The
number of parameters was chosen so that a machine with 8 GPUs and 640 GB of memory can process a
million tokens with 8-bit weights.

Applications are questions about very long documents and collections of code, agents with a long
history, and chats. MiniMax-VL-01 adds images.

## Key innovations

- **Linear attention in a very large model**: the first successful one according to the authors. One
  layer with softmax attention after every seven linear ones keeps the ability to find single facts.
  In a test with a model of 28 billion parameters the mixture was better than softmax attention
  alone in most benchmarks.
- **Training with a million tokens**: linear attention and softmax attention are split over many
  GPUs along the text.

## Architecture

A block has attention and a mixture of experts. The residual path is a form of DeepNorm: it carries
the normalized input, multiplied by `α = (2 · 80)^0.25 ≈ 3.56`, instead of the input itself.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids | `[N, T]` |
| Embedding | token table | `[N, T, 6144]` |
| Block x80: attention | RMSNorm; 70 blocks lightning attention, every eighth softmax attention; plus α times the normalized input | `[N, T, 6144]` |
| Block x80: experts | RMSNorm; 2 of 32 SwiGLU networks 6144 → 9216 → 6144; plus α times the normalized input | `[N, T, 6144]` |
| Output | RMSNorm, linear layer | `[N, T, 200064]` |

**Lightning attention** computes queries, keys and values for 64 heads of width 128 and applies SiLU
to all of them. A head adds up the products of keys and values in a matrix of 128 x 128 numbers and
multiplies it by the query. The matrix fades from token to token by a fixed factor, faster for the
first heads and in the first layers. The output is normalized over all heads and multiplied by a
sigmoid gate. The matrix has the same size for every text length. For speed the official code
computes the sums in blocks of the text.

**Softmax attention** has 64 query heads and 8 key and value heads of width 128, of which half of
the channels are rotated, with base 10,000,000. The paper also states 10,000 as base; this was
raised during the training with longer texts.

## Features

- Context of one million tokens in training and up to four million in a test in which one sentence
  has to be found.
- Only 10 of 80 layers need a cache that grows with the text.
- MiniMax-VL-01 has a Vision Transformer with 303 million parameters for images.

## Compute and data

- **Training data:** web text, books, scientific texts and code: 7.2 trillion tokens with the
  highest learning rate, 3.2 trillion with a lower one and 1 trillion while it falls; then 358
  billion tokens with longer texts. The vision encoder saw 694 million images with captions.
- **Training cost:** between 1,500 and 2,500 H800 GPUs; the time is not reported.
- **Results:** MMLU 88.5%, MMLU-Pro 75.7%, GPQA Diamond 54.4%, MATH 77.4%, HumanEval 86.9%. In
  RULER, tests with long texts, it reaches 0.963 with 4,000 and 0.910 with one million tokens.
  MiniMax-VL-01: MMMU 68.5%.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| MiniMax-VL-01 | 2025 | Images through a Vision Transformer and two linear layers | — |
| MiniMax-M1 | 2025 | The same structure, trained with reinforcement learning to reason | — |
| MiniMax-M2 | 2025 | Softmax attention in all 62 layers, 229 billion parameters, 256 small experts | — |
| Kimi Linear | 2025 | Another mixture of linear and softmax attention | [Kimi Linear](kimi-linear.md) |

## Lineage

- **Predecessors:** [Linear Transformer](linear-transformer.md) (linear attention), TransNormerLLM
  and Lightning Attention-2 (gate, fading, blocks), [Mixtral](mixtral.md) and
  [Switch Transformer](switch-transformer.md) (experts), DeepNet (residual path).
- **Successors:** MiniMax-M1; MiniMax-M2 returned to softmax attention.

## Strengths and weaknesses

### Strengths

- Computation grows only slowly with the length of the text.
- Almost constant results in RULER between 4,000 and one million tokens.
- Quality near the commercial models of its time in general tests.

### Weaknesses

- Behind Claude 3.5 Sonnet and DeepSeek-V3 in code and in scientific questions (HumanEval 86.9%
  against 93.7% and 92.1%, GPQA 54.4% against 65.0% and 59.1%).
- Lightning attention needs special programs to be fast.
- 456 billion parameters must be stored.
- The four million tokens were only shown with the search for one sentence.

## SiNND

```sinnd
import std.nn

layer LightningAttention(x: [N, T, D]; heads: int, head_dim: int, rate: float) -> (y: [N, T, D]) {
    """
    Linear attention: every head sums the products of keys and values in one matrix, which fades
    from token to token, and multiplies it by the query. Head `i` fades by
    `exp(-rate * 2^(-8(i + 1) / heads))`. The result is normalized over all heads and gated.
    """
    qkv = SiLU(Linear(x; out=heads * 3head_dim, use_bias=false))
    qkv = Rearrange(qkv, [N, T, (heads, three, head_dim)], [three, N, T, heads, head_dim])
    let fading = for i in 0:heads {
        yield -rate * 2.0^(-8.0 * (i + 1) / heads)
    }
    decay = Expand(Unsqueeze(const(fading), axis=-1), [N, T, heads, 1])
    a = GatedLinearAttention(qkv[0], qkv[1], qkv[2]; decay)
    a = RMSNorm(Rearrange(a, [N, T, heads, head_dim], [N, T, (heads, head_dim)]); eps=1e-6)
    gate = sigmoid(Linear(x; out=heads * head_dim, use_bias=false))
    y = Linear(a .* gate; out=D, use_bias=false)
}

layer Attention(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; heads: int, kv_heads: int,
                head_dim: int) -> (y: [N, T, D]) {
    """
    Causal self-attention: groups of `heads / kv_heads` query heads share one key and value head
    (grouped-query attention). The first `2R` channels of every head are rotated.
    """
    q = Linear(x; out=heads * head_dim, use_bias=false)
    k = Linear(x; out=kv_heads * head_dim, use_bias=false)
    v = Linear(x; out=kv_heads * head_dim, use_bias=false)
    q = RotaryEmbedding(q, cos_cache, sin_cache; heads, dim=2R)
    k = RotaryEmbedding(k, cos_cache, sin_cache; heads=kv_heads, dim=2R)
    a = ScaledDotProductAttention(q, k, v; heads, kv_heads, causal=true)
    y = Linear(a; out=D, use_bias=false)
}

layer DecoderBlock(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; heads: int,
                   kv_heads: int, head_dim: int, hidden: int, experts: int, active: int,
                   alpha: float, eps: float, rate: float = nothing) -> (y: [N, T, D]) {
    """
    Lightning attention with the fading `rate` or, without one, softmax attention; then the
    mixture of experts. The residual path carries the normalized inputs times `alpha`, a form of
    DeepNorm.
    """
    h = RMSNorm(x; eps)
    if isnothing(rate) {
        a = Attention(h, cos_cache, sin_cache; heads, kv_heads, head_dim)
    } else {
        a = LightningAttention(h; heads, head_dim, rate)
    }
    h = RMSNorm(alpha * h + a; eps)
    y = alpha * h + MixtureOfExperts(h; experts, k=active, expert=GatedMLP(; hidden))
}

layer Decoder(x: [N, T, D]; layers: int, period: int, heads: int, kv_heads: int, head_dim: int,
              rotary: int, hidden: int, experts: int, active: int, eps: float, theta: float)
    -> (y: [N, T, D]) {
    """
    `layers` blocks and the final normalization. Every `period`-th block has softmax attention, the
    others have lightning attention, which fades more slowly the deeper the block is.
    """
    positions = Expand(arange(T, step=1.0), [N, T])
    (cos_cache, sin_cache) = RotaryCache(positions; dim=rotary, theta)
    let alpha = (2.0 * layers)^0.25
    for i in 0:layers {
        let rate = ifelse((i + 1) % period == 0, nothing, 1.0 - i / (layers - 1.0) + 1e-5)
        x = DecoderBlock(x, cos_cache, sin_cache; heads, kv_heads, head_dim, hidden, experts,
                         active, alpha, eps, rate)
    }
    y = RMSNorm(x; eps)
}

model MiniMaxText01(@dtype(:int64) ids: [N, T]; vocab: int = 200064, dim: int = 6144,
                    layers: int = 80, period: int = 8, heads: int = 64, kv_heads: int = 8,
                    head_dim: int = 128, rotary: int = 64, hidden: int = 9216, experts: int = 32,
                    active: int = 2, eps: float = 1e-5, theta: float = 10000000.0)
    -> (logits: [N, T, vocab]) {
    """MiniMax-Text-01. `logits[:, t]` scores the token after `ids[:, t]`."""
    param words: [vocab, dim]
    y = Decoder(Gather(words, ids); layers, period, heads, kv_heads, head_dim, rotary, hidden,
                experts, active, eps, theta)
    logits = Linear(y; out=vocab, use_bias=false)
}

model MiniMaxText01Generate(@dtype(:int64) prompt: [N, P]; vocab: int = 200064, dim: int = 6144,
                            layers: int = 80, period: int = 8, heads: int = 64, kv_heads: int = 8,
                            head_dim: int = 128, rotary: int = 64, hidden: int = 9216,
                            experts: int = 32, active: int = 2, eps: float = 1e-5,
                            theta: float = 10000000.0, max_new: int = 128, eos: int = 200020)
    -> (output: [N, P + max_new]) {
    """
    Continues every prompt with the most probable tokens until <end_of_sentence> or by `max_new`
    tokens. The prompts of a batch have the same length.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, period, heads, kv_heads, head_dim, rotary, hidden, experts,
                          active, eps, theta)
    let head = Linear(; out=vocab, use_bias=false)
    tokens = Concat(prompt, Expand(arange(eos + 1, start=eos), [N, max_new]); axis=1)
    ended = full([N], false)
    step = arange(P + 1, start=P)
    while !All(ended), max=max_new {
        # the causal decoder reads the whole text again instead of keeping its keys and values
        y = Gather(decoder(Gather(words, tokens)), step[0] - 1; axis=1)
        token = Where(ended, eos, ArgMax(head(y); axis=-1))
        tokens = Where(arange(P + max_new) .== step, Unsqueeze(token, axis=1), tokens)
        ended = ended .| (token .== eos)
        step = step + 1
    }
    output = tokens
}
```

- **Fidelity:** faithful: MiniMax-Text-01 with 456,089,655,296 parameters as in the released
  checkpoint. The paper also scales the outputs of attention and experts by `(8 · 80)^-0.25`; this
  factor is 1 in the released model and left out. Lightning attention is written as a recurrence,
  which gives the same numbers as the sums in blocks. The formula for the fading holds for head
  counts that are powers of two. `MiniMaxText01Generate` reads the whole text again in every step
  instead of keeping matrices, keys and values, which gives the same result. Left out: images,
  sampling and the tokenizer.
- **Std ops:** `SiLU`, `Linear`, `Rearrange`, `Expand`, `Unsqueeze`, `const`,
  `GatedLinearAttention`, `RMSNorm`, `sigmoid`, `RotaryEmbedding`, `ScaledDotProductAttention`,
  `MixtureOfExperts`, `GatedMLP`, `arange`, `RotaryCache`, `Gather`, `Concat`, `full`, `All`,
  `Where`, `ArgMax`.
- **Local layers:** `LightningAttention`, `Attention` (std `MultiHeadAttention` has no rotary
  positions), `DecoderBlock`, `Decoder`.
- **ONNX:** both models export with `sinnd-onnx` (26,071 and 24 nodes; the generation and the linear
  attention are loops). All experts compute all tokens and the unused outputs are multiplied by
  zero, so that the export saves no computation. The weights exceed the 2 GiB of a protobuf file:
  use `--external-data` or `--weights inputs`. The model is too large for a test with released
  weights. A small model with four linear and two softmax layers, five experts and random weights
  agrees with `transformers` within 5e-4 on values up to 9 for texts of up to 40 tokens, and 16
  generated texts are equal.

## References

- **Paper:** MiniMax, Aonian Li, Bangwei Gong, Bo Yang, Boji Shan, et al., "MiniMax-01: Scaling
  Foundation Models with Lightning Attention", 2025. <https://arxiv.org/abs/2501.08313>
- **Code:** <https://github.com/MiniMax-AI/MiniMax-01>
- **Reference implementation:** `MiniMaxForCausalLM` in Hugging Face `transformers`; official code
  and weights: <https://huggingface.co/MiniMaxAI/MiniMax-Text-01>
- **Further reading:** Zhen Qin et al., "Lightning Attention-2: A Free Lunch for Handling Unlimited
  Sequence Lengths in Large Language Models", 2024 <https://arxiv.org/abs/2401.04658>; Zhen Qin et
  al., "TransNormerLLM: A Faster and Better Large Language Model with Improved TransNormer", 2023
  <https://arxiv.org/abs/2307.14995>; Hongyu Wang et al., "DeepNet: Scaling Transformers to 1,000
  Layers", 2022 <https://arxiv.org/abs/2203.00555>; "MiniMax-M1: Scaling Test-Time Compute
  Efficiently with Lightning Attention", 2025 <https://arxiv.org/abs/2506.13585>
