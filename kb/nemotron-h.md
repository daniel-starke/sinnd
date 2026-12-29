---
name: Nemotron-H
aliases: [Nemotron Nano 2, Nemotron 3, Nemotron 3 Nano, Nemotron 3 Super]
authors: [NVIDIA, Aaron Blakeman, Aarti Basant, Abhinav Khattar, Adithya Renduchintala, et al.]
organization: [NVIDIA]
published: 2025-04-04
field: language
fields: [sequence]
tags: [transformer, mamba, mamba-2, ssm, hybrid, grouped-query-attention, no-positional-encoding, squared-relu, moe, long-context, open-weights]
parameters:
  Nemotron-H-4B: 4.5B
  Nemotron-H-8B: 8.1B
  Nemotron-H-47B: 47B
  Nemotron-H-56B: 56B
  Nemotron 3 Nano: 31.6B / 3.6B
  Nemotron 3 Super: 120.6B / 12.7B
license: NVIDIA licenses for open models, which differ between the versions
sinnd: faithful
---

# Nemotron-H

Nemotron-H is a family of language models from NVIDIA in which Mamba-2 replaces most attention
layers: only about 8% of all layers are attention. The models with 8B and 56B parameters match
Transformers of similar size and generate up to three times faster after long prompts. Nemotron 3
has the same structure with mixtures of experts.

## Purpose and applications

Models that reason at length or read long texts spend most of their cost on generating tokens. In a
Transformer every new token attends to the whole text, whose keys and values have to be kept, while
a Mamba layer needs constant time and memory per token, but is weaker at looking things up.
Nemotron-H replaces most attention layers by Mamba-2 and compares the result with a Transformer of
8B parameters trained on exactly the same data: the hybrid is better on 7 of 15 tasks and within one
point on 4 others.

The models are published as open weights and are the base of vision-language models and of the later
Nemotron models for reasoning and agents.

## Key innovations

- **Attention in 8% of the layers at a large scale:** 4 of 52 layers at 8B parameters and 10 of 118
  at 56B, evenly spread. The share follows earlier work of NVIDIA on hybrids; the report shows that
  it is enough up to 56B parameters and 20T training tokens.
- **Training in 8 bits:** Nemotron-H-56B was trained with the products of its linear layers in FP8,
  with one scale per tensor, except in the first and last four layers. In tests with 8B parameters
  the results are as good as with 16 bits or better, although the loss is slightly higher.
- **MiniPuzzle:** pruning and distillation turn the model with 56B parameters into one with 47B,
  with 63B training tokens, about 300 times fewer than a new training would need. It is 1.2 times
  faster and about as accurate.

## Architecture

Reference variant: Nemotron-H-8B, 52 layers of width 4,096. A layer is either Mamba-2, a
feed-forward network or attention: 24 of Mamba-2 and 24 feed-forward networks by turns, and 4 of
attention (layers 7, 18, 29 and 40), each after a Mamba-2 layer and before a feed-forward network.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids, 131,072 tokens | `[N, T]` |
| Embedding | learned 131,072 x 4,096 table | `[N, T, 4096]` |
| 24 Mamba-2 layers | RMS norm; linear to the gate, the input, `B`, `C` and the step size | `[N, T, 8192]` twice, `[N, T, 8, 128]` twice, `[N, T, 128]` |
| | causal depthwise convolution over 4 tokens and SiLU on the input, `B` and `C` | `[N, T, 10240]` |
| | recurrence with 128 values per channel; 128 heads of 64 channels, 16 heads share `B` and `C` | `[N, T, 8192]`, state `[N, 128, 64, 128]` |
| | gate, RMS norm within 8 groups of channels, linear, residual | `[N, T, 4096]` |
| 24 feed-forward networks | RMS norm; linear to 21,504, `ReLU(x)²`, linear, residual | `[N, T, 4096]` |
| 4 attention layers | RMS norm; 32 queries, 8 keys and values of 128 channels, linear, residual | `[N, T, 4096]` |
| Output | RMS norm, linear 4,096 → 131,072 | `[N, T, 131072]` |

There are no positions, and no biases except in the convolutions. Mamba-2 is described in the sheet
of [Mamba](mamba.md); its models have one `B` and `C` for all heads, here there are 8 groups.

**Nemotron 3 Nano** (30B-A3B) has 52 layers of width 2,688, 6 of them attention with 2 keys and
values. The feed-forward networks are mixtures of 128 experts, of which 6 are chosen per token by
the sigmoid of the router plus a bias that balances the load; their weights are scaled to the sum
2.5. A network of twice the size processes all tokens. **Nemotron 3 Super** (120B-A12B) has 88
layers of width 4,096 and 512 experts, 22 per token, that work on a projection to 1,024 channels
(LatentMoE), and predicts further tokens for speculative decoding.

## Features

- **State:** every Mamba-2 layer of the 8B model keeps 1,048,576 numbers however long the text is;
  only the 4 attention layers need a cache that grows.
- **Context:** the base models were trained with 8,192 tokens, tuned versions read 128K, Nemotron 3
  up to 1M.
- **Checkpoints:** base models with 4B, 8B, 47B and 56B parameters and versions for instructions and
  reasoning; the 4B model is not part of the report. The report also describes vision-language
  models.
- **Implementation:** Hugging Face `transformers` has `NemotronHForCausalLM`; fast inference needs
  the Mamba kernels.

## Compute and data

- **Training data:** 15T tokens for 8B parameters and 20T for 56B, in sequences of 8,192: web pages
  (6.3T tokens of an own selection from Common Crawl, partly rewritten by language models), code,
  mathematics, academic texts, and in later phases questions with answers. Nemotron 3 Nano: 25T.
- **Training cost:** not reported; the runs used 8-way tensor and 768-way data parallelism.
- **Results, 56B** (Table 4): MMLU 84.2, MMLU-Pro 60.5, GSM8K 93.7, HumanEval 60.4; better than
  Llama-3.1-70B on 16 of 17 tasks, best of it and Qwen-2.5-72B on 9.
- **Results, 8B** (Table 5): MMLU 72.8, MMLU-Pro 44.0, GSM8K 87.1, HumanEval 58.5. Of the three
  models with Qwen-2.5-7B and Llama-3.1-8B it is best on 7 tasks, Qwen on 8.
- **Speed:** with prompts of 65,536 tokens the 56B model generates 2.4 times as many tokens per
  second and GPU as Qwen-2.5-72B and Llama-3.1-70B, the 8B model 1.8 times as many as Qwen-2.5-7B
  and 3 times as many as Llama-3.1-8B.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Nemotron-H-4B | 2025 | Width 3,072, 112 Mamba-2 heads, feed-forward network of 12,288 | — |
| Nemotron-H-56B | 2025 | 118 layers of width 8,192, 10 of them attention; 256 values per channel in Mamba-2 | — |
| Nemotron-H-47B | 2025 | Pruned from 56B: 98 layers, 5 of them attention | — |
| Nemotron Nano 2 | 2025 | 62 layers of width 5,120 (12B), pruned to 9B, for reasoning | — |
| Nemotron 3 Nano | 2025 | Mixtures of experts (second model of the block) | — |
| Nemotron 3 Super | 2026 | 88 layers, 512 experts in a space of 1,024 channels, 120.6B parameters | — |
| Nemotron 3 Ultra | 2026 | 108 layers of width 8,192, 12 of them attention; 512 experts in a space of 2,048 channels, 550B parameters | — |
| Nemotron 3.5 Lightning | 2026 | Same layers as Nemotron 3 Nano, plus a layer that predicts a further token | — |
| Jamba | 2024 | Mamba layers of the first version, a feed-forward network in every layer | [Jamba](jamba.md) |

## Lineage

- **Predecessors:** Mamba-2 ([Mamba](mamba.md)), [Jamba](jamba.md) (few attention layers, no
  positions) and the [Transformer](transformer.md).
- **Successors:** Nemotron Nano 2 and Nemotron 3, whose experts follow
  [DeepSeek-V3](deepseek-v3.md). [Qwen3-Next](qwen3-next.md) and [Kimi Linear](kimi-linear.md) are
  hybrids of attention and Gated DeltaNet.

## Strengths and weaknesses

### Strengths

- As accurate as a Transformer trained on the same data, and much faster after long prompts.
- Works from 4B to 56B parameters, and with experts up to 550B.
- No positions that would have to be extended for longer texts.

### Weaknesses

- The advantage in speed needs long texts and special kernels for Mamba-2.
- The Mamba-2 state is large: 25M numbers per text at 8B parameters, as many as the cache of the
  four attention layers holds for about 3,000 tokens.
- Slightly behind the Transformer trained on the same data on MMLU, GSM8K and HumanEval at 8B.

## SiNND

```sinnd
import std.nn

layer Mamba2Mixer(x: [N, T, D]; heads: int, width: int, groups: int, states: int, eps: float)
    -> (y: [N, T, D]) {
    """
    Mamba-2 layer with `heads` of `width` channels. Step size, decay and skip weight are one number
    per head, and the heads of a group share the input and output matrices `B` and `C`: the state
    of a channel follows `h_t = exp(Δ_t A) h_t-1 + Δ_t B_t u_t` and gives `C_t h_t`. The gated
    output is RMS-normalized within every group.
    """
    let inner = heads * width
    let size = groups * states
    let members = heads ÷ groups
    param A_log: [heads]
    param skip: [heads, 1]
    param dt_bias: [heads]
    param norm_scale: [inner]
    (gate, u, rate) = Split(Linear(x, out=2inner + 2size + heads, use_bias=false),
                            (inner, inner + 2size, heads), axis=-1)
    u = SiLU(Conv(u', out=inner + 2size, kernel=4, pad=(3, 0), groups=inner + 2size)')
    (u, B, C) = Split(u, (inner, size, size), axis=-1)
    u = Rearrange(u, [N, T, (heads, width)], [N, T, heads, width])
    delta = Softplus(rate .+ dt_bias)
    decay = exp(-delta .* exp(A_log))
    h = zeros([N, groups, members, width, states])
    y = scan (u_t, delta_t, decay_t, B_t, C_t) in (u, delta, decay, B, C), axis=1 {
        # dims: text, group, head of the group, channel, state value
        new = Reshape(Unsqueeze(delta_t, axis=-1) .* u_t, [N, groups, members, width, 1])
        kept = Reshape(decay_t, [N, groups, members, 1, 1]) .* h
        h = kept + new .* Reshape(B_t, [N, groups, 1, 1, states])
        yield Reshape(h * Reshape(C_t, [N, groups, 1, states, 1]), [N, heads, width])
    }
    y = Rearrange(y + skip .* u, [N, T, heads, width], [N, T, (heads, width)]) .* SiLU(gate)
    parts = Reshape(y, [N, T, groups, members * width])
    parts = parts ./ sqrt(Mean(parts .* parts, axes=-1, keepdims=true) + eps)
    y = Linear(Reshape(parts, [N, T, inner]) .* norm_scale, out=D, use_bias=false)
}

layer Attention(x: [N, T, D]; heads: int, kv_heads: int, head_dim: int) -> (y: [N, T, D]) {
    """
    Causal self-attention without positions, in which `heads / kv_heads` query heads share one key
    and value head (grouped-query attention).
    """
    q = Linear(x, out=heads * head_dim, use_bias=false)
    k = Linear(x, out=kv_heads * head_dim, use_bias=false)
    v = Linear(x, out=kv_heads * head_dim, use_bias=false)
    a = ScaledDotProductAttention(q, k, v; heads, kv_heads, causal=true)
    y = Linear(a, out=D, use_bias=false)
}

layer SquaredReLU(x: [S..., D]; hidden: int) -> (y: [S..., D]) {
    """Feed-forward network with the activation `ReLU(x)²`."""
    h = ReLU(Linear(x, out=hidden, use_bias=false))
    y = Linear(h .* h, out=D, use_bias=false)
}

layer Decoder(x: [N, T, D]; layers: int, attention: (int...), heads: int, kv_heads: int,
              head_dim: int, network: layer, ssm_heads: int, ssm_width: int, groups: int,
              states: int, eps: float) -> (y: [N, T, D]) {
    """
    Layers with one block each, which reads the RMS-normalized input and is added to it, and the
    final norm. The layers `attention` are attention; the others are Mamba-2 and the feed-forward
    `network` by turns, beginning with Mamba-2.
    """
    for i in 0:layers {
        let is_attention = for a in attention {
            yield ifelse(a == i, 1, 0)
        }
        let earlier = for a in attention {
            yield ifelse(a < i, 1, 0)
        }
        h = RMSNorm(x; eps)
        if sum(is_attention) > 0 {
            x = x + Attention(h; heads, kv_heads, head_dim)
        } else if (i - sum(earlier)) % 2 == 0 {
            x = x + Mamba2Mixer(h; heads=ssm_heads, width=ssm_width, groups, states, eps)
        } else {
            x = x + network(h)
        }
    }
    y = RMSNorm(x; eps)
}

model NemotronH(@dtype(:int64) ids: [N, T]; vocab: int = 131072, dim: int = 4096,
                layers: int = 52, attention: (int...) = (7, 18, 29, 40), heads: int = 32,
                kv_heads: int = 8, head_dim: int = 128, hidden: int = 21504, ssm_heads: int = 128,
                ssm_width: int = 64, groups: int = 8, states: int = 128, eps: float = 1e-5)
    -> (logits: [N, T, vocab]) {
    """
    Nemotron-H-8B. `logits[:, t]` scores the token after `ids[:, t]`.

    Args:
        attention: the layers with attention.
        groups: groups of Mamba-2 heads that share `B` and `C`.
        states: state values per channel of Mamba-2.
    """
    param words: [vocab, dim]
    y = Decoder(Gather(words, ids); layers, attention, heads, kv_heads, head_dim,
                network=SquaredReLU(; hidden), ssm_heads, ssm_width, groups, states, eps)
    logits = Linear(y, out=vocab, use_bias=false)
}

model Nemotron3Nano(@dtype(:int64) ids: [N, T]; vocab: int = 131072, dim: int = 2688,
                    layers: int = 52, attention: (int...) = (5, 12, 19, 26, 33, 42),
                    heads: int = 32, kv_heads: int = 2, head_dim: int = 128, hidden: int = 1856,
                    shared_hidden: int = 3712, experts: int = 128, chosen: int = 6,
                    ssm_heads: int = 64, ssm_width: int = 64, groups: int = 8, states: int = 128,
                    eps: float = 1e-5) -> (logits: [N, T, vocab]) {
    """
    Nemotron 3 Nano 30B-A3B: a mixture of `experts` networks, of which the router takes `chosen`
    per token, and one network for all tokens replace the dense feed-forward network.
    """
    param words: [vocab, dim]
    y = Decoder(Gather(words, ids); layers, attention, heads, kv_heads, head_dim, ssm_heads,
                ssm_width, groups, states, eps,
                network=MixtureOfExperts(; experts, k=chosen, expert=SquaredReLU(; hidden),
                                         gate=:sigmoid, scaling=2.5, selection_bias=true,
                                         shared=SquaredReLU(; hidden=shared_hidden)))
    logits = Linear(y, out=vocab, use_bias=false)
}

model NemotronHGenerate(@dtype(:int64) prompt: [N, P]; vocab: int = 131072, dim: int = 4096,
                        layers: int = 52, attention: (int...) = (7, 18, 29, 40), heads: int = 32,
                        kv_heads: int = 8, head_dim: int = 128, hidden: int = 21504,
                        ssm_heads: int = 128, ssm_width: int = 64, groups: int = 8,
                        states: int = 128, eps: float = 1e-5, max_new: int = 128, eos: int = 2)
    -> (output: [N, P + max_new]) {
    """
    Continues every prompt with the most probable tokens until </s> or by `max_new` tokens. The
    prompts of a batch have the same length.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, attention, heads, kv_heads, head_dim,
                          network=SquaredReLU(; hidden), ssm_heads, ssm_width, groups, states, eps)
    let head = Linear(; out=vocab, use_bias=false)
    tokens = Concat(prompt, Expand(arange(eos + 1, start=eos), [N, max_new]), axis=1)
    ended = full([N], false)
    step = arange(P + 1, start=P)
    while !All(ended), max=max_new {
        # the causal decoder reads the whole text again instead of keeping its states
        y = Gather(decoder(Gather(words, tokens)), step[0] - 1, axis=1)
        token = Where(ended, eos, ArgMax(head(y), axis=-1))
        tokens = Where(arange(P + max_new) .== step, Unsqueeze(token, axis=1), tokens)
        ended = ended .| (token .== eos)
        step = step + 1
    }
    output = tokens
}
```

- **Fidelity:** faithful to the released Nemotron-H-8B and Nemotron 3 Nano 30B-A3B. Left out: the
  cache and states for generation, and sampling.
- **Checked:** with the released weights of Nemotron-H-4B (`dim=3072`, `hidden=12288`,
  `ssm_heads=112`) the scores differ by at most 1.7e-4 (range -14 to 25) from Hugging Face
  `transformers`, for texts of 1 to 150 tokens, with the same most probable token everywhere.
  `NemotronHGenerate` gives the same tokens as `transformers` run on the whole text again for every
  token. `Nemotron3Nano` agrees with `transformers` to 3.7e-6 at a small size with random weights.
  The larger models were not run.
- **Parameters:** 8,100,852,736 for Nemotron-H-8B, as in the checkpoint: token table and output
  layer 536,870,912 each, 24 feed-forward networks 4.23B, 24 Mamba-2 layers 2.63B, 4 attention
  layers 0.17B. Nemotron 3 Nano has 31,577,937,344, the 31.6B of its report.
- **Std ops:** `Split`, `Linear`, `SiLU`, `Conv`, `Rearrange`, `Softplus`, `exp`, `zeros`,
  `Reshape`, `Unsqueeze`, `sqrt`, `Mean`, `ScaledDotProductAttention`, `ReLU`, `RMSNorm`, `Gather`,
  `MixtureOfExperts`, `Concat`, `Expand`, `arange`, `full`, `All`, `Where`, `ArgMax`.
- **Local layers:** `Mamba2Mixer` (std `SelectiveScan` has one `B` and `C` for all channels),
  `Attention` (heads that are not `dim / heads` wide), `SquaredReLU` and `Decoder`.
- **ONNX:** all three models export with `sinnd-onnx`: `NemotronH` has 1,009 nodes with 24 `Scan`
  loops (1,490 with the loop bodies), `Nemotron3Nano` 22,042 (22,503) and `NemotronHGenerate` 24
  (1,533). The weights exceed the 2 GiB of a protobuf file and need `--external-data`.

## References

- **Paper:** NVIDIA, Aaron Blakeman, Aarti Basant, Abhinav Khattar, Adithya Renduchintala, et al.,
  "Nemotron-H: A Family of Accurate and Efficient Hybrid Mamba-Transformer Models", 2025.
  <https://arxiv.org/abs/2504.03624>
- **Code:** published with the weights, <https://huggingface.co/nvidia/Nemotron-H-8B-Base-8K>
- **Reference implementation:** Hugging Face `transformers` (`NemotronHForCausalLM`)
- **Further reading:** NVIDIA, "NVIDIA Nemotron Nano 2: An Accurate and Efficient Hybrid
  Mamba-Transformer Reasoning Model", 2025. <https://arxiv.org/abs/2508.14444>; NVIDIA, "Nemotron 3
  Nano: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning",
  2025. <https://arxiv.org/abs/2512.20848>; NVIDIA, "Nemotron 3 Super: Open, Efficient
  Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning", 2026.
  <https://arxiv.org/abs/2604.12374>
