---
name: Mixtral 8x7B
aliases: [Mixtral]
authors: [Albert Q. Jiang, Alexandre Sablayrolles, Antoine Roux, Arthur Mensch, Blanche Savary, et al.]
organization: [Mistral AI]
published: 2023-12-11
field: language
tags: [transformer, decoder-only, autoregressive, mixture-of-experts, moe, sparse, top-2-routing, grouped-query-attention, rmsnorm, swiglu, rotary, open-weights]
parameters:
  Mixtral 8x7B: 46.7B / 12.9B
  Mixtral 8x22B: 141B / 39B
license: Apache-2.0
sinnd: faithful
---

# Mixtral 8x7B

[Mistral 7B](mistral.md) with eight feed-forward networks per layer, of which a router chooses two
for every token. It has 47 billion parameters but computes with 13 billion per token, and matches or
beats Llama 2 70B on most benchmarks.

## Purpose and applications

A mixture of experts has many parameters and little computation, but was mostly known from research
models such as the [Switch Transformer](switch-transformer.md). Mixtral was one of the first with
public weights that competed with the best open dense models.

It is used like other language models, for chats, code and texts in English, French, German, Spanish
and Italian. It suits servers with many requests at once, where the experts are well used; it needs
the memory of a 47B model.

## Key innovations

- **Open sparse model of high quality**: with a fifth of the active parameters it reaches the
  quality of Llama 2 70B.
- **Experts in every layer with a simple router**: the softmax of the two largest router logits
  weights the two outputs; GShard replaced every second layer and treated the second expert
  differently (§2.1).
- **Analysis of the routing**: experts do not specialize in subjects such as biology or philosophy.
  The choice follows the syntax more, and neighboring tokens often go to the same expert (§5).

## Architecture

The blocks are those of [Mistral 7B](mistral.md) with attention over the whole context instead of a
window. In place of the SwiGLU network, each block has eight of them and a linear router without
bias. For every token the two experts with the largest logits compute, and their outputs are added
with weights from the softmax over these two logits.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids | `[N, T]` |
| Embedding | token table | `[N, T, 4096]` |
| Block x32 | RMSNorm, causal attention, 32 query heads and 8 key and value heads of width 128, rotary positions, residual sum | `[N, T, 4096]` |
| | RMSNorm, router | `[N, T, 8]` |
| | two of eight SwiGLU networks 4096 → 14336 → 4096, weighted sum, residual sum | `[N, T, 4096]` |
| Output | RMSNorm, linear layer | `[N, T, 32000]` |

Mixtral 8x22B has 56 blocks of width 6144 with 48 query heads and experts of width 16,384.

## Features

- Context of 32,768 tokens; a key hidden anywhere in a text of this length is found in all tests of
  the paper.
- Trained with a larger share of languages other than English than [Mistral 7B](mistral.md).
- Weights under the Apache 2.0 license, with a variant fine-tuned for instructions.
- No limit on the tokens per expert.

## Compute and data

- **Training data:** not published; multilingual text.
- **Training cost:** not published.
- **Results** (Mixtral 8x7B and Llama 2 70B in the evaluation of the authors): MMLU 70.6% and 69.9%,
  HellaSwag 84.4% and 85.4%, GSM8K 74.4% and 69.6%, HumanEval 40.2% and 29.3%. The variant for
  instructions scores 8.30 on MT-Bench, the best open model at its release according to the authors.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Mixtral 8x7B Instruct | 2023 | Fine-tuned with instructions and direct preference optimization | — |
| Mixtral 8x22B | 2024 | 56 blocks of width 6144, 65,536 tokens of context | — |
| Phi-3.5-MoE | 2024 | Two of 16 smaller experts in the block of Phi-3 | [Phi](phi.md) |
| DeepSeek-V3 | 2024 | Many small experts and shared ones that see every token | [DeepSeek-V3](deepseek-v3.md) |

## Lineage

- **Predecessors:** [Mistral 7B](mistral.md) (block),
  [sparsely-gated mixture of experts](sparse-mixture-of-experts.md) (router), GShard and
  [Switch Transformer](switch-transformer.md) (experts in Transformers).
- **Successors:** Mixtral 8x22B; [DeepSeek-V3](deepseek-v3.md), [Qwen3](qwen3.md) and other sparse
  language models.

## Strengths and weaknesses

### Strengths

- Quality of a much larger dense model at the computation of a 13B model.
- Full attention over 32,768 tokens.
- Strong in mathematics, code and several European languages.
- Free license.

### Weaknesses

- All 47 billion parameters must be in memory.
- Little gain for single requests: the routing costs time, and experts are used unevenly.
- Neighboring tokens often choose the same expert, which can overload single devices when the
  experts are distributed.
- Nothing is known about the training data.

## SiNND

```sinnd
import std.nn

layer Attention(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; heads: int,
                kv_heads: int, head_dim: int) -> (y: [N, T, D]) {
    """
    Causal self-attention with rotary positions: groups of `heads / kv_heads` query heads share
    one key and value head (grouped-query attention). No projection has a bias.
    """
    q = Linear(x; out=heads * head_dim, use_bias=false)
    k = Linear(x; out=kv_heads * head_dim, use_bias=false)
    v = Linear(x; out=kv_heads * head_dim, use_bias=false)
    q = RotaryEmbedding(q, cos_cache, sin_cache; heads)
    k = RotaryEmbedding(k, cos_cache, sin_cache; heads=kv_heads)
    a = ScaledDotProductAttention(q, k, v; heads, kv_heads, causal=true)
    y = Linear(a; out=D, use_bias=false)
}

layer DecoderBlock(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; heads: int,
                   kv_heads: int, head_dim: int, hidden: int, experts: int, active: int,
                   eps: float) -> (y: [N, T, D]) {
    """
    Attention over the whole context, then the sparse mixture of experts: the router picks
    `active` of the `experts` SwiGLU networks for every token and mixes their outputs with the
    softmax of the picked router logits.
    """
    h = x + Attention(RMSNorm(x; eps), cos_cache, sin_cache; heads, kv_heads, head_dim)
    y = h + MixtureOfExperts(RMSNorm(h; eps); experts, k=active, expert=GatedMLP(; hidden))
}

layer Decoder(x: [N, T, D]; layers: int, heads: int, kv_heads: int, head_dim: int, hidden: int,
              experts: int, active: int, eps: float, theta: float) -> (y: [N, T, D]) {
    """`layers` blocks with the same rotary angles and the final normalization."""
    positions = Expand(arange(T, step=1.0), [N, T])
    (cos_cache, sin_cache) = RotaryCache(positions; dim=head_dim, theta)
    for i in 0:layers {
        x = DecoderBlock(x, cos_cache, sin_cache; heads, kv_heads, head_dim, hidden, experts,
                         active, eps)
    }
    y = RMSNorm(x; eps)
}

model Mixtral(@dtype(:int64) ids: [N, T]; vocab: int = 32000, dim: int = 4096, layers: int = 32,
              heads: int = 32, kv_heads: int = 8, head_dim: int = 128, hidden: int = 14336,
              eps: float = 1e-5, theta: float = 1000000.0, experts: int = 8, active: int = 2)
    -> (logits: [N, T, vocab]) {
    """Mixtral 8x7B. `logits[:, t]` scores the token after `ids[:, t]`."""
    param words: [vocab, dim]
    y = Decoder(Gather(words, ids); layers, heads, kv_heads, head_dim, hidden, experts, active, eps,
                theta)
    logits = Linear(y; out=vocab, use_bias=false)
}

model MixtralGenerate(@dtype(:int64) prompt: [N, P]; vocab: int = 32000, dim: int = 4096,
                      layers: int = 32, heads: int = 32, kv_heads: int = 8, head_dim: int = 128,
                      hidden: int = 14336, eps: float = 1e-5, theta: float = 1000000.0,
                      experts: int = 8, active: int = 2, max_new: int = 128, eos: int = 2)
    -> (output: [N, P + max_new]) {
    """
    Continues every prompt with the most probable tokens until </s> or by `max_new` tokens. The
    prompts of a batch have the same length.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, heads, kv_heads, head_dim, hidden, experts, active, eps, theta)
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

- **Fidelity:** faithful: Mixtral 8x7B with 46,702,792,704 parameters as in the released checkpoint;
  12,879,925,248 are used per token. std `MixtureOfExperts` takes the softmax over all experts and
  rescales the two largest values to sum 1, which equals the softmax over the two logits. Mixtral
  8x22B sets `dim=6144`, `layers=56`, `heads=48` and `hidden=16384`. `MixtralGenerate` reads the
  whole text again in every step instead of keeping keys and values, which gives the same result.
  Left out: sampling and the tokenizer.
- **Std ops:** `Linear`, `RotaryEmbedding`, `ScaledDotProductAttention`, `RMSNorm`,
  `MixtureOfExperts`, `GatedMLP`, `Expand`, `arange`, `RotaryCache`, `Gather`, `Concat`, `full`,
  `All`, `Where`, `ArgMax`, `Unsqueeze`.
- **Local layers:** `Attention` (std `MultiHeadAttention` has no rotary positions), `DecoderBlock`,
  `Decoder`.
- **ONNX:** both models export with `sinnd-onnx` (3,036 and 24 nodes; the generation is a `Loop`).
  All experts compute all tokens and the unused outputs are multiplied by zero, so that the export
  saves no computation. The weights exceed the 2 GiB of a protobuf file: use `--external-data` or
  `--weights inputs`. A small model with five experts and random weights agrees with `transformers`
  within 3e-5 on values up to 8 for texts of up to 40 tokens, and 16 generated texts are equal.

## References

- **Paper:** Albert Q. Jiang, Alexandre Sablayrolles, Antoine Roux, Arthur Mensch, Blanche Savary,
  et al., "Mixtral of Experts", 2024. <https://arxiv.org/abs/2401.04088>
- **Code:** <https://github.com/mistralai/mistral-inference>
- **Reference implementation:** `MixtralForCausalLM` in Hugging Face `transformers` with the
  released weights <https://huggingface.co/mistralai/Mixtral-8x7B-v0.1> and
  <https://huggingface.co/mistralai/Mixtral-8x22B-v0.1>
- **Further reading:** announcements of the 8x7B model, 2023
  <https://mistral.ai/news/mixtral-of-experts>, and the 8x22B model, 2024
  <https://mistral.ai/news/mixtral-8x22b>; Dmitry Lepikhin et al., "GShard: Scaling Giant Models
  with Conditional Computation and Automatic Sharding", 2020 <https://arxiv.org/abs/2006.16668>
