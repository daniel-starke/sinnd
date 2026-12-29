---
name: Qwen3
aliases: [Qwen3-MoE]
authors: [An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, et al.]
organization: [Alibaba]
published: 2025-04-29
field: language
tags: [transformer, decoder-only, autoregressive, mixture-of-experts, moe, qk-norm, rmsnorm, swiglu, rotary, grouped-query-attention, bias-free, reasoning, distillation, multilingual, open-weights]
parameters:
  Qwen3-0.6B: 596M
  Qwen3-1.7B: 1.72B
  Qwen3-4B: 4.02B
  Qwen3-8B: 8.19B
  Qwen3-14B: 14.8B
  Qwen3-32B: 32.8B
  Qwen3-30B-A3B: 30.5B / 3.4B
  Qwen3-235B-A22B: 235B / 22.2B
license: Apache-2.0
sinnd: faithful
---

# Qwen3

The third generation of [Qwen](qwen.md): six dense models and two sparse ones that can either reason
at length before the answer or answer at once. The block is that of LLaMA with normalized queries
and keys, and the sparse models choose 8 of 128 small experts per token.

## Purpose and applications

Before Qwen3, answers with long reasoning needed a model of their own, such as QwQ next to Qwen2.5.
Qwen3 trains both ways of answering into the same weights: a mark in the prompt switches between
them, and a budget limits the length of the reasoning.

The sizes from 0.6B to 235B suit different hardware. The models are used for chats, code,
mathematics, agents that call tools and texts in 119 languages and dialects, and as a base for
fine-tuning.

## Key innovations

- **Two modes in one model**: reasoning and direct answers are first trained one after the other and
  then mixed in one data set. More tokens for the reasoning improve the result steadily.
- **Small models learn from large ones**: they are trained on the outputs of the large models, which
  gives better results than own reinforcement learning with a tenth of the GPU hours (§4).

QK-norm and small experts come from other work; Qwen3 drops the biases and the shared expert of its
predecessor.

## Architecture

A block adds grouped-query attention with rotary positions and a SwiGLU network, each after an
RMSNorm. Compared with Qwen2.5, the biases of the query, key and value projections are gone, and
each query and key head is normalized before the rotation. The width of a head is 128 in all sizes.
In the sparse models a router replaces the network in every block: its softmax over 128 experts
selects 8, whose values are rescaled to sum 1; there is no shared expert. Reference variants:
Qwen3-8B and Qwen3-30B-A3B.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids | `[N, T]` |
| Embedding | token table | `[N, T, 4096]` |
| Block x36 | RMSNorm, causal attention, 32 query heads and 8 key and value heads of width 128, QK-norm, rotary positions, residual sum | `[N, T, 4096]` |
| | RMSNorm, SwiGLU network 4096 → 12288 → 4096, residual sum | `[N, T, 4096]` |
| Output | RMSNorm, linear layer | `[N, T, 151936]` |

| Model | Blocks | Width | Query / key heads | SwiGLU width | Output layer |
|---|:--:|:--:|:--:|:--:|---|
| Qwen3-0.6B | 28 | 1,024 | 16 / 8 | 3,072 | token table |
| Qwen3-1.7B | 28 | 2,048 | 16 / 8 | 6,144 | token table |
| Qwen3-4B | 36 | 2,560 | 32 / 8 | 9,728 | token table |
| Qwen3-8B | 36 | 4,096 | 32 / 8 | 12,288 | own matrix |
| Qwen3-14B | 40 | 5,120 | 40 / 8 | 17,408 | own matrix |
| Qwen3-32B | 64 | 5,120 | 64 / 8 | 25,600 | own matrix |
| Qwen3-30B-A3B | 48 | 2,048 | 32 / 4 | 128 x 768 | own matrix |
| Qwen3-235B-A22B | 94 | 4,096 | 64 / 4 | 128 x 1,536 | own matrix |

## Features

- Trained on up to 32,768 tokens; YaRN extends the larger models to 128,000 tokens at inference.
- Reasoning can be switched on and off and limited to a number of tokens.
- Vocabulary of 151,669 tokens, the byte-level tokenizer of the family.
- Base and chat models in all sizes under the Apache 2.0 license.

## Compute and data

- **Training data:** 36 trillion tokens in 119 languages and dialects: about 30 trillion of general
  text, 5 trillion with more science, code and reasoning, and hundreds of billions in long texts.
  Parts were read from PDFs or written by Qwen2.5 models.
- **Training cost:** not published.
- **Results:** base models on MMLU: 0.6B 52.8%, 1.7B 62.6%, 4B 73.0%, 8B 76.9%, 14B 81.1%, 32B
  83.6%, 30B-A3B 81.4% and 235B-A22B 87.8% (DeepSeek-V3: 87.2% in the same evaluation). With
  reasoning, 235B-A22B reaches 81.5% on AIME 2025.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Qwen3-2507 | 2025 | Separate models for reasoning and direct answers (4B, 30B-A3B, 235B-A22B), 256,000 tokens of context | — |
| Qwen3-Next | 2025 | Linear attention in three of four layers, very sparse mixture of experts | [Qwen3-Next](qwen3-next.md) |
| Qwen3-VL | 2025 | Reads images and videos | [Qwen-VL](qwen-vl.md) |

## Lineage

- **Predecessors:** [Qwen2.5](qwen.md) (block, tokenizer), [Mixtral](mixtral.md) and DeepSeekMoE
  (experts, see [DeepSeek-V3](deepseek-v3.md)).
- **Successors:** [Qwen3-Next](qwen3-next.md).

## Strengths and weaknesses

### Strengths

- Strong for its size: the authors find the 4B base model about equal to Qwen2.5-7B and the 32B
  model better than Qwen2.5-72B on 10 of 15 benchmarks.
- Qwen3-235B-A22B beats DeepSeek-V3 on 14 of 15 benchmarks of the paper with a third of the
  parameters.
- One set of weights for fast and for careful answers.
- Free license for all sizes.

### Weaknesses

- The two modes in one model were given up three months later in favor of separate models.
- Long reasoning costs many tokens, also for simple questions.
- The sparse models need the memory of all experts.
- Neither the data nor the cost of the training is published.

## SiNND

```sinnd
import std.nn

layer Attention(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; heads: int,
                kv_heads: int, head_dim: int, eps: float) -> (y: [N, T, D]) {
    """
    Causal self-attention with rotary positions: groups of `heads / kv_heads` query heads share
    one key and value head (grouped-query attention). Every query and key is RMS-normalized
    before the rotation (QK-norm). No projection has a bias.
    """
    q = Linear(x; out=heads * head_dim, use_bias=false)
    k = Linear(x; out=kv_heads * head_dim, use_bias=false)
    v = Linear(x; out=kv_heads * head_dim, use_bias=false)
    q = RMSNorm(Rearrange(q, [N, T, (heads, head_dim)], [N, T, heads, head_dim]); eps)
    k = RMSNorm(Rearrange(k, [N, T, (kv_heads, head_dim)], [N, T, kv_heads, head_dim]); eps)
    q = Rearrange(q, [N, T, heads, head_dim], [N, T, (heads, head_dim)])
    k = Rearrange(k, [N, T, kv_heads, head_dim], [N, T, (kv_heads, head_dim)])
    q = RotaryEmbedding(q, cos_cache, sin_cache; heads)
    k = RotaryEmbedding(k, cos_cache, sin_cache; heads=kv_heads)
    a = ScaledDotProductAttention(q, k, v; heads, kv_heads, causal=true)
    y = Linear(a; out=D, use_bias=false)
}

layer DecoderBlock(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; heads: int,
                   kv_heads: int, head_dim: int, network: layer, eps: float) -> (y: [N, T, D]) {
    """Attention, then `network`; each reads the RMS-normalized residual stream."""
    h = x + Attention(RMSNorm(x; eps), cos_cache, sin_cache; heads, kv_heads, head_dim, eps)
    y = h + network(RMSNorm(h; eps))
}

layer Decoder(x: [N, T, D]; layers: int, heads: int, kv_heads: int, head_dim: int, network: layer,
              eps: float, theta: float) -> (y: [N, T, D]) {
    """
    `layers` blocks with the same rotary angles and the final normalization. `network` is the
    SwiGLU network of the dense models or the mixture of experts.
    """
    positions = Expand(arange(T, step=1.0), [N, T])
    (cos_cache, sin_cache) = RotaryCache(positions; dim=head_dim, theta)
    for i in 0:layers {
        x = DecoderBlock(x, cos_cache, sin_cache; heads, kv_heads, head_dim, network, eps)
    }
    y = RMSNorm(x; eps)
}

model Qwen3(@dtype(:int64) ids: [N, T]; vocab: int = 151936, dim: int = 4096, layers: int = 36,
            heads: int = 32, kv_heads: int = 8, head_dim: int = 128, hidden: int = 12288,
            eps: float = 1e-6, theta: float = 1000000.0) -> (logits: [N, T, vocab]) {
    """Qwen3-8B. `logits[:, t]` scores the token after `ids[:, t]`."""
    param words: [vocab, dim]
    y = Decoder(Gather(words, ids); layers, heads, kv_heads, head_dim, network=GatedMLP(; hidden),
                eps, theta)
    logits = Linear(y; out=vocab, use_bias=false)
}

model Qwen3MoE(@dtype(:int64) ids: [N, T]; vocab: int = 151936, dim: int = 2048, layers: int = 48,
               heads: int = 32, kv_heads: int = 4, head_dim: int = 128, experts: int = 128,
               active: int = 8, hidden: int = 768, eps: float = 1e-6, theta: float = 1000000.0)
    -> (logits: [N, T, vocab]) {
    """
    Qwen3-30B-A3B: in every block a router picks `active` of the `experts` SwiGLU networks for
    each token and mixes their outputs with its rescaled softmax values.
    """
    param words: [vocab, dim]
    y = Decoder(Gather(words, ids); layers, heads, kv_heads, head_dim, eps, theta,
                network=MixtureOfExperts(; experts, k=active, expert=GatedMLP(; hidden)))
    logits = Linear(y; out=vocab, use_bias=false)
}

model Qwen3Generate(@dtype(:int64) prompt: [N, P]; vocab: int = 151936, dim: int = 4096,
                    layers: int = 36, heads: int = 32, kv_heads: int = 8, head_dim: int = 128,
                    hidden: int = 12288, eps: float = 1e-6, theta: float = 1000000.0,
                    max_new: int = 128, eos: int = 151645) -> (output: [N, P + max_new]) {
    """
    Continues every prompt with the most probable tokens until <|im_end|> or by `max_new` tokens.
    The prompts of a batch have the same length.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, heads, kv_heads, head_dim, network=GatedMLP(; hidden), eps,
                          theta)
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

- **Fidelity:** faithful: Qwen3-8B and Qwen3-30B-A3B with 8,190,735,360 and 30,532,122,624
  parameters as in the released checkpoints; the latter uses 3,353,032,704 per token. The other
  sizes set the values of the table; 0.6B, 1.7B and 4B use the token table as output layer
  (`y * words'`). std `MixtureOfExperts` takes the softmax over all experts and rescales the 8
  largest values, as the released code does. `Qwen3Generate` reads the whole text again in every
  step instead of keeping keys and values, which gives the same result. Left out: the extended
  context, sampling and the tokenizer.
- **Std ops:** `Linear`, `RMSNorm`, `Rearrange`, `RotaryEmbedding`, `ScaledDotProductAttention`,
  `Expand`, `arange`, `RotaryCache`, `Gather`, `GatedMLP`, `MixtureOfExperts`, `Concat`, `full`,
  `All`, `Where`, `ArgMax`, `Unsqueeze`.
- **Local layers:** `Attention` (std `MultiHeadAttention` has no rotary positions), `DecoderBlock`,
  `Decoder`.
- **ONNX:** all three models export with `sinnd-onnx` (857, 56,796 and 24 nodes; the generation is a
  `Loop`). All experts compute all tokens and the unused outputs are multiplied by zero, so that the
  export saves no computation. The weights exceed the 2 GiB of a protobuf file: use
  `--external-data` or `--weights inputs`. With the released weights of Qwen3-0.6B the logits agree
  with `transformers` within 4e-5 on values up to 20, and 16 generated texts are equal. A small
  sparse model with seven experts and random weights agrees within 2e-5 on values up to 8.

## References

- **Paper:** An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, et al., "Qwen3 Technical
  Report", 2025. <https://arxiv.org/abs/2505.09388>
- **Code:** <https://github.com/QwenLM/Qwen3>
- **Reference implementation:** `Qwen3ForCausalLM` and `Qwen3MoeForCausalLM` in Hugging Face
  `transformers` with the released weights <https://huggingface.co/Qwen/Qwen3-8B>,
  <https://huggingface.co/Qwen/Qwen3-30B-A3B> and <https://huggingface.co/Qwen/Qwen3-0.6B>
- **Further reading:** announcement, 2025 <https://qwenlm.github.io/blog/qwen3/>
