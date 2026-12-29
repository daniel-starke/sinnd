---
name: DeepSeek-V3
aliases: [DeepSeek-V2, DeepSeek-R1, DeepSeek-V3.1]
authors: [DeepSeek-AI, Aixin Liu, Bei Feng, Bing Xue, Bingxuan Wang, et al.]
organization: [DeepSeek-AI]
published: 2024-12-26
field: language
tags: [transformer, decoder-only, autoregressive, mixture-of-experts, moe, multi-head-latent-attention, shared-expert, multi-token-prediction, load-balancing, rmsnorm, swiglu, rotary, yarn, fp8, open-weights]
parameters:
  DeepSeek-V2-Lite: 15.7B / 2.4B
  DeepSeek-V2: 236B / 21B
  DeepSeek-V3: 671B / 37B
license: MIT (code), DeepSeek Model License (weights; MIT since DeepSeek-R1)
sinnd: faithful
---

# DeepSeek-V3

A sparse decoder-only language model with 671 billion parameters, of which 37 billion compute for
each token. Its attention keeps one short vector per token instead of keys and values for every
head, and its many small experts are kept busy without an additional loss. It is also the base of
the reasoning model DeepSeek-R1.

## Purpose and applications

The authors aim at a strong open model with low cost for training and use. Two parts come from
DeepSeek-V2: latent attention for a small cache and a mixture of many small experts for little
computation. DeepSeek-V3 scales them up and trains with 8-bit numbers on 2,048 GPUs.

It is used for chats, code and mathematics, and DeepSeek-R1 for tasks that need reasoning. Its
structure was adopted by other large models such as Kimi K2 and, for the experts,
[GLM-4.5](glm-4-5.md).

## Key innovations

- **Multi-head latent attention** (DeepSeek-V2): keys and values of all heads are computed from one
  vector of 512 numbers. A cache needs only this vector and one rotated key of 64 numbers per layer,
  576 numbers per token instead of 32,768 for 128 full heads.
- **Balance without an additional loss**: each expert has a bias that is lowered when it is
  overloaded and raised when it is idle. The bias only affects the choice, not the weight of the
  expert (§2.1.2). DeepSeekMoE introduced the small experts and the shared one.
- **Multi-token prediction**: a further block learns to predict the token after the next one. This
  improves the main model in most tests and can speed up generation: 85 to 90% of the second tokens
  are accepted, for 1.8 times the speed (§5.4.3).
- **Training with 8-bit numbers** at this scale.

## Architecture

A block adds latent attention and a network, each after an RMSNorm. Queries are computed from a
vector of 1,536 numbers, keys and values from one of 512, both normalized. 128 channels of a query
and key head carry no position; 64 more are rotated, and their key is shared by all heads. The first
3 blocks have a SwiGLU network. The others have one shared expert for all tokens and 256 routed
ones: the sigmoid scores plus the balancing biases pick 4 of 8 groups and then 8 experts, whose
scores without bias are rescaled to sum 2.5.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids | `[N, T]` |
| Embedding | token table | `[N, T, 7168]` |
| Block x61 | RMSNorm, latent attention with 128 heads, residual sum | `[N, T, 7168]` |
| | first 3: RMSNorm, SwiGLU network 7168 → 18432 → 7168, residual sum | `[N, T, 7168]` |
| | other 58: RMSNorm, shared expert plus 8 of 256 experts 7168 → 2048 → 7168, residual sum | `[N, T, 7168]` |
| Output | RMSNorm, linear layer | `[N, T, 129280]` |
| Second token | output and embedding of the next token, both normalized → linear layer 14336 → 7168, one more block, RMSNorm, the same output layer | `[N, T, 129280]` |

The rotary angles are those of YaRN for a context extended 40 times from 4,096 tokens, and the
attention scores are multiplied by `(0.1 ln 40 + 1)² ≈ 1.87`. Both apply to short texts, too.

## Features

- Context of 128,000 tokens; the released configuration allows 163,840.
- 37 billion active parameters: the computation of a much smaller dense model.
- Weights are published as 8-bit numbers in blocks of 128 x 128 with one scale each.
- Published as base model and chat model; DeepSeek-R1 adds long reasoning.

## Compute and data

- **Training data:** 14.8 trillion tokens; DeepSeek-V2: 8.1 trillion.
- **Training cost:** 2.788 million H800 hours on 2,048 GPUs, 5.576 million dollars at 2 dollars per
  hour. This covers the final training only, not earlier research and experiments.
- **Results:** base model with 5 examples: MMLU 87.1%, MMLU-Pro 64.4%; with 4 examples MATH 61.6%.
  Llama 3.1 405B reaches 84.4%, 52.8% and 49.0% in the same evaluation, DeepSeek-V2 78.4%, 51.4% and
  43.4%. Chat model: MMLU 88.5%, GPQA 59.1%.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| DeepSeek-V2 | 2024 | 236B parameters, softmax gates, balance by an additional loss, no multi-token prediction | — |
| DeepSeek-R1 | 2025 | DeepSeek-V3 trained for reasoning with reinforcement learning | — |
| DeepSeek-V3.1 | 2025 | Reasoning and direct answers in one model | — |
| DeepSeek-V3.2 | 2025 | Sparse attention to 2,048 tokens that a small index network selects | [Native Sparse Attention](native-sparse-attention.md) |
| Kimi K2 | 2025 | 1.04 trillion parameters, 384 experts, 64 attention heads | — |
| GLM-4.5 | 2025 | More blocks and fewer experts, grouped-query instead of latent attention | [GLM-4.5](glm-4-5.md) |
| DeepSeek-V4 | 2026 | New residual connections and attention | [DeepSeek-V4](deepseek-v4.md) |

## Lineage

- **Predecessors:** DeepSeek-V2 and DeepSeekMoE, [Switch Transformer](switch-transformer.md) and
  GShard (experts in Transformers), [Mixtral](mixtral.md), [LLaMA](llama.md) (block with RMSNorm and
  SwiGLU).
- **Successors:** DeepSeek-V3.2, [DeepSeek-V4](deepseek-v4.md), Kimi K2,
  [Kimi Linear](kimi-linear.md), [Arcee Trinity](arcee-trinity.md).

## Strengths and weaknesses

### Strengths

- Strongest open base model of the comparison in its paper, in particular for code and mathematics.
- Very small cache for keys and values.
- Little computation for its size, and a training cost reported in detail.
- Weights may be used commercially.

### Weaknesses

- All 671 billion parameters must be in memory, which needs a server with several GPUs.
- Latent attention and group-limited choice of the experts need special code to be fast.
- Trails GPT-4o and Claude 3.5 Sonnet in English factual knowledge (SimpleQA), according to the
  paper.
- The training data is not described in detail.

## SiNND

```sinnd
import std.nn

layer YarnCache(@dtype(:float32) positions: [N, T]; dim: int, theta: float, factor: float,
                original: int, scale: float = 1.0) -> (cos_cache: [N, T, R], sin_cache: [N, T, R]) {
    """
    Rotary angles of a context extended `factor` times (YaRN). Channels that turn less than once
    in the `original` context are slowed down by `factor`, those that turn more than 32 times
    stay, and those in between are mixed. `scale` multiplies cosines and sines.
    """
    let R = dim / 2
    let turns = original / (2.0 * 3.141592653589793)                    # of the fastest channel
    let low = max(floor(dim * log(turns / 32.0) / (2.0 * log(theta))), 0)
    let high = min(ceil(dim * log(turns) / (2.0 * log(theta))), dim - 1)
    let frequencies = for i in 0:R {
        let slow = min(max((i - low) / (1.0 * (high - low)), 0.0), 1.0)
        yield theta^(-2.0 * i / dim) * (1.0 - slow + slow / factor)
    }
    angles = Unsqueeze(positions, axis=-1) .* const(frequencies)
    cos_cache = scale * cos(angles)
    sin_cache = scale * sin(angles)
}

layer LatentAttention(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; heads: int,
                      q_rank: int, kv_rank: int, head_dim: int, rotary: int, scale: float,
                      eps: float) -> (y: [N, T, D]) {
    """
    Multi-head latent attention (paper eq. 1 to 11): keys and values of all heads are read from
    one short vector per token, `c_kv`, and queries from `c_q`. `head_dim` channels of a query
    and key head have no position. `rotary` further channels are rotated, and their key is the
    same for all heads, so that a cache needs only `c_kv` and this key.
    """
    c_q = RMSNorm(Linear(x; out=q_rank, use_bias=false); eps)
    q = Linear(c_q; out=heads * head_dim, use_bias=false)
    q_rot = Linear(c_q; out=heads * rotary, use_bias=false)
    c_kv = RMSNorm(Linear(x; out=kv_rank, use_bias=false); eps)
    k = Linear(c_kv; out=heads * head_dim, use_bias=false)
    v = Linear(c_kv; out=heads * head_dim, use_bias=false)
    k_rot = Linear(x; out=rotary, use_bias=false)
    q_rot = RotaryEmbedding(q_rot, cos_cache, sin_cache; heads, interleaved=true)
    k_rot = RotaryEmbedding(k_rot, cos_cache, sin_cache; heads=1, interleaved=true)
    q = Concat(Rearrange(q, [N, T, (heads, head_dim)], [N, T, heads, head_dim]),
               Rearrange(q_rot, [N, T, (heads, rotary)], [N, T, heads, rotary]); axis=-1)
    k = Concat(Rearrange(k, [N, T, (heads, head_dim)], [N, T, heads, head_dim]),
               Expand(Unsqueeze(k_rot, axis=2), [N, T, heads, rotary]); axis=-1)
    let width = head_dim + rotary
    a = ScaledDotProductAttention(Rearrange(q, [N, T, heads, width], [N, T, (heads, width)]),
                                  Rearrange(k, [N, T, heads, width], [N, T, (heads, width)]), v;
                                  heads, causal=true, scale)
    y = Linear(a; out=D, use_bias=false)
}

layer DecoderBlock(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; attention: layer,
                   network: layer, eps: float) -> (y: [N, T, D]) {
    """Latent attention, then `network`; each reads the RMS-normalized residual stream."""
    h = x + attention(RMSNorm(x; eps), cos_cache, sin_cache)
    y = h + network(RMSNorm(h; eps))
}

layer SparseNetwork(x: [N, T, D]; hidden: int, experts: int, active: int, groups: int,
                    top_groups: int, scaling: float) -> (y: [N, T, D]) {
    """
    DeepSeekMoE: one shared expert sees every token, and `active` of the small routed experts are
    added with sigmoid gates that are rescaled to the sum `scaling`. A bias per expert, which
    training adjusts to balance the load, only enters the choice. The choice is limited to the
    best `top_groups` of the `groups` groups of experts.
    """
    y = MixtureOfExperts(x; experts, k=active, expert=GatedMLP(; hidden), gate=:sigmoid, scaling,
                         selection_bias=true, groups, top_groups, shared=GatedMLP(; hidden))
}

layer Decoder(x: [N, T, D]; layers: int, dense: int, heads: int, q_rank: int, kv_rank: int,
              head_dim: int, rotary: int, hidden: int, moe_hidden: int, experts: int,
              active: int, groups: int, top_groups: int, scaling: float, eps: float)
    -> (y: [N, T, D]) {
    """
    `layers` blocks with the same rotary angles and a final normalization; the first `dense`
    blocks have a SwiGLU network, the others the mixture of experts. The context is extended 40
    times from 4,096 tokens (YaRN), for which the attention scores are enlarged, too.
    """
    positions = Expand(arange(T, step=1.0), [N, T])
    (cos_cache, sin_cache) = YarnCache(positions; dim=rotary, theta=10000.0, factor=40.0,
                                       original=4096)
    let scale = (0.1 * log(40.0) + 1.0)^2 / sqrt(head_dim + rotary)
    for i in 0:layers {
        if i < dense {
            x = DecoderBlock(x, cos_cache, sin_cache; eps, network=GatedMLP(; hidden),
                             attention=LatentAttention(; heads, q_rank, kv_rank, head_dim, rotary,
                                                       scale, eps))
        } else {
            x = DecoderBlock(x, cos_cache, sin_cache; eps,
                             attention=LatentAttention(; heads, q_rank, kv_rank, head_dim, rotary,
                                                       scale, eps),
                             network=SparseNetwork(; hidden=moe_hidden, experts, active, groups,
                                                   top_groups, scaling))
        }
    }
    y = RMSNorm(x; eps)
}

model DeepSeekV3(@dtype(:int64) ids: [N, T]; vocab: int = 129280, dim: int = 7168,
                 layers: int = 61, dense: int = 3,
                 heads: int = 128, q_rank: int = 1536, kv_rank: int = 512, head_dim: int = 128,
                 rotary: int = 64, hidden: int = 18432, moe_hidden: int = 2048, experts: int = 256,
                 active: int = 8, groups: int = 8, top_groups: int = 4, scaling: float = 2.5,
                 eps: float = 1e-6)
    -> (logits: [N, T, vocab], h: [N, T, dim]) {
    """
    DeepSeek-V3 (671B), the same graph as DeepSeek-R1. `logits[:, t]` scores the token after
    `ids[:, t]`; `h` is the input of the output layer, which `DeepSeekV3Next` continues.
    """
    param words: [vocab, dim]
    h = Decoder(Gather(words, ids); layers, dense, heads, q_rank, kv_rank, head_dim, rotary,
                hidden, moe_hidden, experts, active, groups, top_groups, scaling, eps)
    logits = Linear(h; out=vocab, use_bias=false)
}

model DeepSeekV3Next(h: [N, T, dim], @dtype(:int64) next_ids: [N, T]; vocab: int = 129280,
                     dim: int = 7168, heads: int = 128, q_rank: int = 1536, kv_rank: int = 512,
                     head_dim: int = 128, rotary: int = 64, moe_hidden: int = 2048,
                     experts: int = 256, active: int = 8, groups: int = 8, top_groups: int = 4,
                     scaling: float = 2.5, eps: float = 1e-6) -> (logits: [N, T, vocab]) {
    """
    Multi-token prediction (paper §2.2): one more block reads the outputs `h` of the main model
    together with the tokens after them, `next_ids`, and `logits[:, t]` scores the token after
    `next_ids[:, t]`. The token table and the output layer are those of the main model.
    """
    param words: [vocab, dim]
    x = Concat(RMSNorm(Gather(words, next_ids); eps), RMSNorm(h; eps); axis=-1)
    y = Decoder(Linear(x; out=dim, use_bias=false); layers=1, dense=0, heads, q_rank, kv_rank,
                head_dim, rotary, hidden=0, moe_hidden, experts, active, groups, top_groups,
                scaling, eps)
    logits = Linear(y; out=vocab, use_bias=false)
}

model DeepSeekV3Generate(@dtype(:int64) prompt: [N, P]; vocab: int = 129280, dim: int = 7168,
                         layers: int = 61, dense: int = 3,
                         heads: int = 128, q_rank: int = 1536, kv_rank: int = 512, head_dim: int = 128,
                         rotary: int = 64, hidden: int = 18432, moe_hidden: int = 2048, experts: int = 256,
                         active: int = 8, groups: int = 8, top_groups: int = 4, scaling: float = 2.5,
                         eps: float = 1e-6,
                         max_new: int = 128, eos: int = 1) -> (output: [N, P + max_new]) {
    """
    Continues every prompt with the most probable tokens until the end token or by `max_new`
    tokens. The prompts of a batch have the same length.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, dense, heads, q_rank, kv_rank, head_dim, rotary,
                          hidden, moe_hidden, experts, active, groups, top_groups, scaling, eps)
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

- **Fidelity:** faithful: the main model with 671,026,404,352 parameters as in the released
  checkpoint, without the 14,848 balancing biases, which are states. `DeepSeekV3Next` is the
  released module for the second token: 11,610,067,968 parameters of its own, and the token table
  and output layer of the main model, which it declares again (13,463,426,048 with them). The
  official code computes the plain and the rotated part of the queries with one matrix and likewise
  keys and values; the block has one matrix for each, as the equations of the paper.
  `DeepSeekV3Generate` reads the whole text again in every step instead of keeping the latent
  vectors, which gives the same result. DeepSeek-R1 and V3.1 are the same graph. Left out: 8-bit
  numbers, drafting with the second token, sampling and the tokenizer.
- **Std ops:** `Unsqueeze`, `const`, `cos`, `sin`, `RMSNorm`, `Linear`, `RotaryEmbedding`, `Concat`,
  `Rearrange`, `Expand`, `ScaledDotProductAttention`, `MixtureOfExperts`, `GatedMLP`, `arange`,
  `Gather`, `full`, `All`, `Where`, `ArgMax`.
- **Local layers:** `YarnCache` (std `RotaryCache` has plain angles), `LatentAttention`,
  `DecoderBlock`, `SparseNetwork`, `Decoder`.
- **ONNX:** all three models export with `sinnd-onnx` (137,266, 2,654 and 23 nodes; the generation
  is a `Loop`). All experts compute all tokens and the unused outputs are multiplied by zero, so
  that the export saves no computation. The weights exceed the 2 GiB of a protobuf file: use
  `--external-data` or `--weights inputs`. The model is too large for a test with released weights.
  A small model with eight experts in four groups and random weights agrees with `transformers`
  within 7e-5 on values up to 9 for texts of up to 40 tokens, the module for the second token within
  3e-5, and 16 generated texts are equal.

## References

- **Paper:** DeepSeek-AI, Aixin Liu, Bei Feng, Bing Xue, Bingxuan Wang, et al., "DeepSeek-V3
  Technical Report", 2024. <https://arxiv.org/abs/2412.19437>
- **Paper (DeepSeek-V2):** DeepSeek-AI, "DeepSeek-V2: A Strong, Economical, and Efficient
  Mixture-of-Experts Language Model", 2024. <https://arxiv.org/abs/2405.04434>
- **Code:** <https://github.com/deepseek-ai/DeepSeek-V3>
- **Reference implementation:** `DeepseekV3ForCausalLM` in Hugging Face `transformers` with the
  released weights <https://huggingface.co/deepseek-ai/DeepSeek-V3>
- **Further reading:** Damai Dai et al., "DeepSeekMoE: Towards Ultimate Expert Specialization in
  Mixture-of-Experts Language Models", 2024 <https://arxiv.org/abs/2401.06066>; DeepSeek-AI,
  "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning", 2025
  <https://arxiv.org/abs/2501.12948>; DeepSeek-AI, "DeepSeek-V3.2: Pushing the Frontier of Open
  Large Language Models", 2025 <https://arxiv.org/abs/2512.02556>; Kimi Team, "Kimi K2: Open Agentic
  Intelligence", 2025 <https://arxiv.org/abs/2507.20534>; Bowen Peng et al., "YaRN: Efficient
  Context Window Extension of Large Language Models", 2023 <https://arxiv.org/abs/2309.00071>
