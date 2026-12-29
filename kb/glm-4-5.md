---
name: GLM-4.5
aliases: [GLM-4.5-Air, GLM-4.6, GLM-4.7]
authors: [GLM-4.5 Team, Aohan Zeng, Xin Lv, Qinkai Zheng, Zhenyu Hou, et al.]
organization: [Zhipu AI, Tsinghua University]
published: 2025-07-28
field: language
tags: [transformer, decoder-only, autoregressive, mixture-of-experts, moe, shared-expert, qk-norm, rmsnorm, swiglu, partial-rotary, grouped-query-attention, multi-token-prediction, reasoning, agents, open-weights]
parameters:
  GLM-4.5: 353B / 32B
  GLM-4.5-Air: 107B / 12B
license: MIT
sinnd: faithful
---

# GLM-4.5

A sparse decoder-only language model with 353 billion parameters, 32 billion of them active, built
for agents that use tools, for reasoning and for code. It takes the experts of
[DeepSeek-V3](deepseek-v3.md) but has more and narrower blocks and ordinary attention with many
heads.

## Purpose and applications

The authors want one open model that is good at three things at once: acting with tools, solving
problems in several steps and real programming tasks. As in [Qwen3](qwen3.md), the same weights can
reason before the answer or answer at once.

GLM-4.5 and its successors GLM-4.6 and GLM-4.7 with the same network are used as coding assistants
and agents. GLM-4.5-Air is a version with a third of the size.

## Key innovations

- **Deeper instead of wider**: compared with DeepSeek-V3, it has fewer experts and a smaller width
  but 92 instead of 61 blocks, because deeper models reasoned better in the authors' experiments
  (§2.1).
- **Many attention heads**: 96 heads for a width of 5,120, about 2.5 times the usual number. They do
  not lower the training loss but improve the results in reasoning tests (§2.1).
- **Training for agents**: experts for reasoning, agents and chat are trained separately and then
  distilled into one model.

## Architecture

A block adds grouped-query attention and a network, each after an RMSNorm. The rotary positions act
on half of each head. Queries and keys are normalized per head, and the projections to queries, keys
and values have biases. The first 3 blocks have a SwiGLU network; the other 89 have one shared and
160 routed experts. A router with sigmoid scores and balancing biases chooses 8 of them, and their
scores are rescaled to sum 2.5.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids | `[N, T]` |
| Embedding | token table | `[N, T, 5120]` |
| Block x92 | RMSNorm, causal attention, 96 query heads and 8 key and value heads of width 128, QK-norm, rotary positions in 64 channels per head, residual sum | `[N, T, 5120]` |
| | first 3: RMSNorm, SwiGLU network 5120 → 12288 → 5120, residual sum | `[N, T, 5120]` |
| | other 89: RMSNorm, shared expert plus 8 of 160 experts 5120 → 1536 → 5120, residual sum | `[N, T, 5120]` |
| Output | RMSNorm, linear layer | `[N, T, 151552]` |

GLM-4.5-Air has 46 blocks of width 4,096, the first with a SwiGLU network of width 10,944, and 128
routed experts of width 1,408; its queries and keys are not normalized, and the scores sum to 1.
Both models have one more block that predicts the token after the next one, as in DeepSeek-V3.

## Features

- Context of 128,000 tokens, 200,000 in GLM-4.6.
- Reasoning can be switched on and off.
- One more block for the second token allows faster generation.
- Free MIT license; also available with 8-bit numbers and as base models.

## Compute and data

- **Training data:** 23 trillion tokens: 15 trillion of general text, 7 trillion of code and
  reasoning, then shorter stages with whole code repositories, synthetic reasoning and long texts.
- **Training cost:** not published.
- **Results:** GPQA 79.1%, AIME 2024 91.0%, SWE-bench Verified 64.2%, TAU-bench 70.1%. Over 12
  benchmarks the authors rank GLM-4.5 third and GLM-4.5-Air sixth among the models of July 2025.
  GLM-4.7 reaches 73.8% on SWE-bench.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| GLM-4.5-Air | 2025 | 46 blocks of width 4,096, 128 experts, no QK-norm | — |
| GLM-4.6 | 2025 | 200,000 tokens of context, further training | — |
| GLM-4.7 | 2025 | Further training for code and agents | — |
| GLM-5 | 2026 | 78 blocks of width 6,144 with latent and sparse attention | — |

## Lineage

- **Predecessors:** [DeepSeek-V3](deepseek-v3.md) (experts, balancing biases, second token),
  [LLaMA](llama.md) (block), earlier dense GLM models.
- **Successors:** GLM-4.6, GLM-4.7, GLM-5.

## Strengths and weaknesses

### Strengths

- Results of much larger models: half the parameters of DeepSeek-R1 and a third of those of Kimi K2.
- Strong with tools and in programming.
- Free license without conditions for commercial use.

### Weaknesses

- All 353 billion parameters must be in memory.
- 92 blocks have to run one after the other, which limits the speed for single requests.
- The cache is larger than with the latent attention of DeepSeek-V3: 2,048 instead of 576 numbers
  per token and layer.
- Little is published about the sources of the training data and nothing about the cost.

## SiNND

```sinnd
import std.nn

layer Attention(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; heads: int,
                kv_heads: int, head_dim: int, qk_norm: bool, eps: float) -> (y: [N, T, D]) {
    """
    Causal self-attention with rotary positions in the first `2R` channels of a head. Groups of
    `heads / kv_heads` query heads share one key and value head (grouped-query attention).
    Queries, keys and values have biases, and with `qk_norm` every query and key is
    RMS-normalized before the rotation.
    """
    q = Linear(x; out=heads * head_dim)
    k = Linear(x; out=kv_heads * head_dim)
    v = Linear(x; out=kv_heads * head_dim)
    if qk_norm {
        q = RMSNorm(Rearrange(q, [N, T, (heads, head_dim)], [N, T, heads, head_dim]); eps)
        k = RMSNorm(Rearrange(k, [N, T, (kv_heads, head_dim)], [N, T, kv_heads, head_dim]); eps)
        q = Rearrange(q, [N, T, heads, head_dim], [N, T, (heads, head_dim)])
        k = Rearrange(k, [N, T, kv_heads, head_dim], [N, T, (kv_heads, head_dim)])
    }
    q = RotaryEmbedding(q, cos_cache, sin_cache; heads, dim=2R)
    k = RotaryEmbedding(k, cos_cache, sin_cache; heads=kv_heads, dim=2R)
    a = ScaledDotProductAttention(q, k, v; heads, kv_heads, causal=true)
    y = Linear(a; out=D, use_bias=false)
}

layer DecoderBlock(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; attention: layer,
                   network: layer, eps: float) -> (y: [N, T, D]) {
    """Attention, then `network`; each reads the RMS-normalized residual stream."""
    h = x + attention(RMSNorm(x; eps), cos_cache, sin_cache)
    y = h + network(RMSNorm(h; eps))
}

layer SparseNetwork(x: [N, T, D]; hidden: int, experts: int, active: int, scaling: float)
    -> (y: [N, T, D]) {
    """
    One shared expert sees every token, and `active` of the routed experts are added with sigmoid
    gates that are rescaled to the sum `scaling`. A bias per expert, which training adjusts to
    balance the load, only enters the choice.
    """
    y = MixtureOfExperts(x; experts, k=active, expert=GatedMLP(; hidden), gate=:sigmoid, scaling,
                         selection_bias=true, shared=GatedMLP(; hidden))
}

layer Decoder(x: [N, T, D]; layers: int, dense: int, heads: int, kv_heads: int, head_dim: int,
              rotary: int, qk_norm: bool, hidden: int, moe_hidden: int, experts: int, active: int,
              scaling: float, eps: float, theta: float) -> (y: [N, T, D]) {
    """
    `layers` blocks with the same rotary angles and the final normalization; the first `dense`
    blocks have a SwiGLU network, the others the mixture of experts.
    """
    positions = Expand(arange(T, step=1.0), [N, T])
    (cos_cache, sin_cache) = RotaryCache(positions; dim=rotary, theta)
    for i in 0:layers {
        if i < dense {
            x = DecoderBlock(x, cos_cache, sin_cache; eps, network=GatedMLP(; hidden),
                             attention=Attention(; heads, kv_heads, head_dim, qk_norm, eps))
        } else {
            x = DecoderBlock(x, cos_cache, sin_cache; eps,
                             attention=Attention(; heads, kv_heads, head_dim, qk_norm, eps),
                             network=SparseNetwork(; hidden=moe_hidden, experts, active, scaling))
        }
    }
    y = RMSNorm(x; eps)
}

model GLM45(@dtype(:int64) ids: [N, T]; vocab: int = 151552, dim: int = 5120, layers: int = 92,
            dense: int = 3, heads: int = 96, kv_heads: int = 8, head_dim: int = 128,
            rotary: int = 64, qk_norm: bool = true, hidden: int = 12288, moe_hidden: int = 1536,
            experts: int = 160, active: int = 8, scaling: float = 2.5, eps: float = 1e-5,
            theta: float = 1000000.0) -> (logits: [N, T, vocab]) {
    """
    GLM-4.5, the same graph as GLM-4.6 and GLM-4.7. `logits[:, t]` scores the token after
    `ids[:, t]`.
    """
    param words: [vocab, dim]
    y = Decoder(Gather(words, ids); layers, dense, heads, kv_heads, head_dim, rotary, qk_norm,
                hidden, moe_hidden, experts, active, scaling, eps, theta)
    logits = Linear(y; out=vocab, use_bias=false)
}

model GLM45Generate(@dtype(:int64) prompt: [N, P]; vocab: int = 151552, dim: int = 5120,
                    layers: int = 92, dense: int = 3, heads: int = 96, kv_heads: int = 8,
                    head_dim: int = 128, rotary: int = 64, qk_norm: bool = true,
                    hidden: int = 12288, moe_hidden: int = 1536, experts: int = 160,
                    active: int = 8, scaling: float = 2.5, eps: float = 1e-5,
                    theta: float = 1000000.0, max_new: int = 128, eos: int = 151329)
    -> (output: [N, P + max_new]) {
    """
    Continues every prompt with the most probable tokens until <|endoftext|> or by `max_new`
    tokens. The prompts of a batch have the same length.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, dense, heads, kv_heads, head_dim, rotary, qk_norm, hidden,
                          moe_hidden, experts, active, scaling, eps, theta)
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

- **Fidelity:** faithful: GLM-4.5 with 352,797,814,784 parameters as in the released checkpoint,
  without the balancing biases, which are states, and without the block for the second token
  (3,988,069,632 parameters of its own), which `DeepSeekV3Next` in [DeepSeek-V3](deepseek-v3.md)
  shows. The paper gives 355B; it counts that block but not token table and output layer. GLM-4.6
  and 4.7 are the same graph. GLM-4.5-Air sets `dim=4096`, `layers=46`, `dense=1`, `qk_norm=false`,
  `hidden=10944`, `moe_hidden=1408`, `experts=128` and `scaling=1.0`, 106,852,245,504 parameters.
  `GLM45Generate` reads the whole text again in every step instead of keeping keys and values, which
  gives the same result. Left out: sampling and the tokenizer.
- **Std ops:** `Linear`, `RMSNorm`, `Rearrange`, `RotaryEmbedding`, `ScaledDotProductAttention`,
  `MixtureOfExperts`, `GatedMLP`, `Expand`, `arange`, `RotaryCache`, `Gather`, `Concat`, `full`,
  `All`, `Where`, `ArgMax`, `Unsqueeze`.
- **Local layers:** `Attention` (std `MultiHeadAttention` has no rotary positions), `DecoderBlock`,
  `SparseNetwork`, `Decoder`.
- **ONNX:** both models export with `sinnd-onnx` (131,987 and 24 nodes; the generation is a `Loop`).
  All experts compute all tokens and the unused outputs are multiplied by zero, so that the export
  saves no computation. The weights exceed the 2 GiB of a protobuf file: use `--external-data` or
  `--weights inputs`. The model is too large for a test with released weights. Two small models with
  seven experts and random weights, one in the form of GLM-4.5 and one in that of GLM-4.5-Air, agree
  with `transformers` within 3e-5 on values up to 9 for texts of up to 40 tokens, and 16 generated
  texts of each are equal.

## References

- **Paper:** GLM-4.5 Team, Aohan Zeng, Xin Lv, Qinkai Zheng, Zhenyu Hou, et al., "GLM-4.5: Agentic,
  Reasoning, and Coding (ARC) Foundation Models", 2025. <https://arxiv.org/abs/2508.06471>
- **Code:** <https://github.com/zai-org/GLM-4.5>
- **Reference implementation:** `Glm4MoeForCausalLM` in Hugging Face `transformers` with the
  released weights <https://huggingface.co/zai-org/GLM-4.5> and
  <https://huggingface.co/zai-org/GLM-4.5-Air>
