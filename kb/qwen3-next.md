---
name: Qwen3-Next
aliases: [Qwen3-Next-80B-A3B, Qwen3-Next-80B-A3B-Instruct, Qwen3-Next-80B-A3B-Thinking]
authors: [Qwen Team]
organization: [Alibaba Group]
published: 2025-09
field: language
fields: [sequence]
tags: [transformer, decoder-only, hybrid, linear-attention, gated-deltanet, delta-rule, gated-attention, mixture-of-experts, moe, shared-expert, long-context, partial-rotary, qk-norm, rmsnorm, swiglu, multi-token-prediction, open-weights]
parameters:
  Qwen3-Next-80B-A3B: 80B / 3B
  Qwen3.5-0.8B (text decoder): 752M
  Qwen3.5-27B: 27B
  Qwen3.5-397B-A17B: 397B / 17B
license: Apache 2.0
sinnd: faithful
---

# Qwen3-Next

Qwen3-Next is a sparse decoder with 80B parameters, of which a token uses 3B. Three of four layers
are Gated DeltaNet, a linear attention with a state of fixed size, and only every fourth is
attention with a cache that grows with the text. The layout is the base of Qwen3.5 and Qwen3.6.

## Purpose and applications

Attention needs time that grows quadratically with the text and a cache that grows linearly, and
many parameters make every token expensive. Qwen3-Next addresses both: most layers replace attention
by a linear recurrence, and a very sparse mixture of experts gives a model the capacity of 80B
parameters at the cost of 3B. One more block that predicts a second token makes speculative decoding
possible without a draft model of its own.

The models are meant for long texts, such as documents, source code and the histories of agents.
Qwen3-Coder-Next uses the same network for coding agents.

## Key innovations

- **Gated DeltaNet in a large model**: 36 of the 48 layers are Gated DeltaNet, in groups of three
  before one attention layer. The layer itself is from an [earlier paper](gated-deltanet.md); here
  two value heads share one query and key head.
- **Gated attention**: a sigmoid gate with one value per channel multiplies the output of the
  attention layers. The Qwen team had found that such a gate lowers the loss, prevents most loss
  spikes and removes the attention sink, the large weight of the first token.
- **Few active experts**: 10 of 512 experts per token and layer, 2%, where Qwen3 takes 8 of 128.
- **Zero-centered norms**: the scale of a normalization is written `1 + w`, so that weight decay
  pulls it to 1 instead of 0.

## Architecture

Reference variant: Qwen3-Next-80B-A3B, 48 blocks of width 2,048. A block is a token mixer and a
mixture of experts, each of which reads the RMS-normalized stream and is added to it.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids, 151,936 rows | `[N, T]` |
| Embedding | learned 151,936 x 2,048 table | `[N, T, 2048]` |
| 36 blocks, Gated DeltaNet | 16 query and key heads, 32 value heads of 128 channels | `[N, T, 2048]`, state `[N, 32, 128, 128]` |
| 12 blocks, gated attention | 16 query heads, 2 key and value heads of 256 channels | `[N, T, 2048]` |
| all blocks, experts | 10 of 512 SwiGLU networks of width 512 and a shared one | `[N, T, 2048]` |
| Output | RMS norm, 2,048 x 151,936 matrix | `[N, T, 151936]` |

- **Gated DeltaNet:** queries, keys and values pass a causal depthwise convolution of 4 tokens and
  SiLU. Queries and keys are scaled to length 1. A state matrix per value head fades by one factor
  per token, `exp(-exp(A) softplus(a + b))`, then the value it holds for the key moves towards the
  new value by the factor `sigmoid(b)`. The output of a head is RMS-normalized and multiplied by the
  SiLU of a gate.
- **Gated attention:** queries and keys are RMS-normalized per head. Rotary positions turn 64 of the
  256 channels of a head, with base 10,000,000. The Gated DeltaNet layers have no positions.
- **Experts:** the softmax scores of the 10 best experts are rescaled to the sum 1. A sigmoid gate
  with one value per token scales the shared expert.
- **Second token:** a further block with attention and experts reads the last hidden state and the
  vector of the next token, both normalized, and predicts the token after it.

## Features

- Text model with a context of 262,144 tokens; the model card describes up to 1,010,000 tokens with
  YaRN.
- Released as an instruct model without a thinking mode and as a thinking model.
- State: 36 layers keep 524,288 numbers each, whatever the length of the text. The 12 attention
  layers keep 1,024 numbers per token each.
- `transformers` has no prediction of the second token; vLLM and SGLang have it.

## Compute and data

- **Training data:** 15T tokens for pre-training; the sources are not published.
- **Training cost:** 10% of that of Qwen3-32B according to the model card, which gives no absolute
  numbers.
- **Speed:** ten times the throughput of Qwen3-32B for contexts above 32K tokens, also according to
  the model card.
- **Results:** Qwen3-Next-80B-A3B-Instruct: MMLU-Pro 80.6, GPQA 72.9, AIME25 69.5, LiveCodeBench v6
  56.6, Arena-Hard v2 82.7. Qwen3-235B-A22B-Instruct-2507 has 83.0, 77.5, 70.3, 51.8 and 79.2, and
  Qwen3-32B without thinking 71.9, 54.6, 20.2, 29.1 and 34.1.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Qwen3-Coder-Next | 2026 | Same network, trained for coding agents | — |
| Qwen3.5-0.8B, 9B, 27B | 2026 | One dense SwiGLU network instead of the experts; vision encoder; 27B: 64 layers of width 5,120, 48 value heads, 24 query and 4 key and value heads | — |
| Qwen3.5-397B-A17B | 2026 | 60 layers of width 4,096, 64 value heads, 32 query heads, experts of width 1,024; vision encoder | — |
| Qwen3.6-27B | 2026 | Layout of Qwen3.5-27B | — |
| Qwen3.8-Flash-Next | 2026 | Attention only to selected blocks of tokens (Qwen Sparse Attention), four gated residual streams, table for groups of two and three tokens; 125B / 6B without the table | — |
| Kimi Linear | 2025 | One decay per key channel, latent attention without positions | [Kimi Linear](kimi-linear.md) |

## Lineage

- **Predecessors:** [Qwen3](qwen3.md) (normalized queries and keys, tokenizer),
  [Gated DeltaNet](gated-deltanet.md), [DeepSeek-V3](deepseek-v3.md) (prediction of a second token,
  small experts with a shared one), [Mamba](mamba.md) (the decay and the convolution).
- **Successors:** Qwen3.5, Qwen3.6 and Qwen3.8-Flash-Next. Other hybrids of the time are
  [Kimi Linear](kimi-linear.md) and [Nemotron-H](nemotron-h.md).

## Strengths and weaknesses

### Strengths

- Three quarters of the layers have no cache that grows with the text.
- Close to Qwen3-235B-A22B on several benchmarks with 3B instead of 22B active parameters.
- The same mixers work in dense models from 0.8B to 27B parameters.

### Weaknesses

- All 80B parameters must be in memory: 163 GB in bfloat16.
- Good speed needs kernels for the recurrence and the convolution, as in vLLM, SGLang or Flash
  Linear Attention.
- The state of a Gated DeltaNet layer has a fixed size, so that exact recall from long texts depends
  on the 12 attention layers.
- No technical report: the training data and ablations of the layout are not published.

## SiNND

```sinnd
import std.nn

layer GatedDeltaNet(x: [N, T, D]; heads: int, key_heads: int, head_dim: int, kernel: int,
                    eps: float) -> (y: [N, T, D]) {
    """
    Linear attention with the gated delta rule. Queries, keys and values pass a causal depthwise
    convolution; queries and keys are scaled to length 1, and each key head serves
    `heads / key_heads` value heads. Every value head has a state, a matrix that fades by one
    factor per token before the value stored for the key is moved towards the new one. The output
    is normalized per head and multiplied by a gate.
    """
    let shared = heads ÷ key_heads
    let W = heads * head_dim
    let K = key_heads * head_dim
    param A_log: [heads]
    param dt_bias: [heads]
    qkv = Linear(x, out=2K + W, use_bias=false)
    qkv = SiLU(Conv(qkv'; out=2K + W, kernel, pad=(kernel - 1, 0), groups=2K + W, use_bias=false)')
    (q, k, v) = Split(qkv, (K, K, W), axis=-1)
    q = L2Normalize(Rearrange(q, [N, T, (key_heads, head_dim)], [N, T, key_heads, head_dim]),
                    eps=1e-6, guard=:inside) * head_dim^-0.5
    k = L2Normalize(Rearrange(k, [N, T, (key_heads, head_dim)], [N, T, key_heads, head_dim]),
                    eps=1e-6, guard=:inside)
    q = Expand(Unsqueeze(q, axis=3), [N, T, key_heads, shared, head_dim])
    k = Expand(Unsqueeze(k, axis=3), [N, T, key_heads, shared, head_dim])
    q = Rearrange(q, [N, T, G, S, C], [N, T, (G, S), C])
    k = Rearrange(k, [N, T, G, S, C], [N, T, (G, S), C])
    v = Rearrange(v, [N, T, (heads, head_dim)], [N, T, heads, head_dim])
    strength = Sigmoid(Linear(x, out=heads, use_bias=false))
    rate = Softplus(Linear(x, out=heads, use_bias=false) .+ dt_bias)
    log_decay = Unsqueeze(-exp(A_log) .* rate, axis=-1)
    h = RMSNorm(DeltaRule(q, k, v, strength, log_decay); eps)
    gate = SiLU(Linear(x, out=W, use_bias=false))
    y = Linear(Rearrange(h, [N, T, heads, head_dim], [N, T, (heads, head_dim)]) .* gate, out=D,
               use_bias=false)
}

layer HeadNorm(x: [N, T, W]; heads: int, eps: float) -> (y: [N, T, W]) {
    """RMS normalization of every head on its own, with the same scales for all heads."""
    let C = W ÷ heads
    y = Rearrange(RMSNorm(Rearrange(x, [N, T, (heads, C)], [N, T, heads, C]); eps),
                  [N, T, heads, C], [N, T, (heads, C)])
}

layer GatedAttention(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; heads: int,
                     kv_heads: int, head_dim: int, eps: float) -> (y: [N, T, D]) {
    """
    Causal attention with grouped keys and values. Queries and keys are normalized per head, and
    only their first `2R` channels are rotated. A sigmoid gate multiplies the output.
    """
    q = HeadNorm(Linear(x, out=heads * head_dim, use_bias=false); heads, eps)
    k = HeadNorm(Linear(x, out=kv_heads * head_dim, use_bias=false); heads=kv_heads, eps)
    v = Linear(x, out=kv_heads * head_dim, use_bias=false)
    q = RotaryEmbedding(q, cos_cache, sin_cache; heads, dim=2R)
    k = RotaryEmbedding(k, cos_cache, sin_cache; heads=kv_heads, dim=2R)
    a = ScaledDotProductAttention(q, k, v; heads, kv_heads, causal=true)
    gate = Sigmoid(Linear(x, out=heads * head_dim, use_bias=false))
    y = Linear(a .* gate, out=D, use_bias=false)
}

layer Decoder(x: [N, T, D]; layers: int, interval: int, heads: int, kv_heads: int, head_dim: int,
              rotary: int, theta: float, linear_heads: int, key_heads: int, linear_dim: int,
              kernel: int, network: layer, eps: float) -> (y: [N, T, D]) {
    """
    `layers` blocks of a token mixer and `network`, each of which reads the normalized stream and
    is added to it, and the final norm. Every `interval`th mixer is gated attention, the others
    are Gated DeltaNet.
    """
    positions = Expand(arange(T, step=1.0), [N, T])
    (cos_cache, sin_cache) = RotaryCache(positions; dim=rotary, theta)
    for i in 0:layers {
        h = RMSNorm(x; eps)
        if (i + 1) % interval == 0 {
            x = x + GatedAttention(h, cos_cache, sin_cache; heads, kv_heads, head_dim, eps)
        } else {
            x = x + GatedDeltaNet(h; heads=linear_heads, key_heads, head_dim=linear_dim, kernel,
                                  eps)
        }
        x = x + network(RMSNorm(x; eps))
    }
    y = RMSNorm(x; eps)
}

model Qwen3Next(@dtype(:int64) ids: [N, T]; vocab: int = 151936, dim: int = 2048,
                layers: int = 48, interval: int = 4, heads: int = 16, kv_heads: int = 2,
                head_dim: int = 256, rotary: int = 64, theta: float = 10000000.0,
                linear_heads: int = 32, key_heads: int = 16, linear_dim: int = 128,
                kernel: int = 4, experts: int = 512, active: int = 10, hidden: int = 512,
                eps: float = 1e-6) -> (logits: [N, T, vocab], h: [N, T, dim]) {
    """
    Qwen3-Next-80B-A3B. `logits[:, t]` scores the token after `ids[:, t]`; `h` is the input of the
    output layer, which `Qwen3NextMTP` continues.

    Args:
        interval: every `interval`th layer is attention.
        linear_heads: value heads of Gated DeltaNet, with `key_heads` query and key heads.
        active: experts per token, besides the shared one.
    """
    param words: [vocab, dim]
    h = Decoder(Gather(words, ids); layers, interval, heads, kv_heads, head_dim, rotary, theta,
                linear_heads, key_heads, linear_dim, kernel, eps,
                network=MixtureOfExperts(; experts, k=active, expert=GatedMLP(; hidden),
                                         shared=GatedMLP(; hidden), shared_gate=true))
    logits = Linear(h, out=vocab, use_bias=false)
}

model Qwen3NextMTP(h: [N, T, dim], @dtype(:int64) next_ids: [N, T]; vocab: int = 151936,
                   dim: int = 2048, heads: int = 16, kv_heads: int = 2, head_dim: int = 256,
                   rotary: int = 64, theta: float = 10000000.0, experts: int = 512,
                   active: int = 10, hidden: int = 512, eps: float = 1e-6)
    -> (logits: [N, T, vocab]) {
    """
    Multi-token prediction: one more attention block reads the outputs `h` of the main model
    together with the tokens after them, `next_ids`, and `logits[:, t]` scores the token after
    `next_ids[:, t]`. The token table and the output layer are those of the main model.
    """
    param words: [vocab, dim]
    x = Concat(RMSNorm(Gather(words, next_ids); eps), RMSNorm(h; eps), axis=-1)
    y = Decoder(Linear(x, out=dim, use_bias=false); layers=1, interval=1, heads, kv_heads,
                head_dim, rotary, theta, linear_heads=0, key_heads=0, linear_dim=0, kernel=0, eps,
                network=MixtureOfExperts(; experts, k=active, expert=GatedMLP(; hidden),
                                         shared=GatedMLP(; hidden), shared_gate=true))
    logits = Linear(y, out=vocab, use_bias=false)
}

model Qwen35(@dtype(:int64) ids: [N, T]; vocab: int = 248320, dim: int = 1024, layers: int = 24,
             interval: int = 4, heads: int = 8, kv_heads: int = 2, head_dim: int = 256,
             rotary: int = 64, theta: float = 10000000.0, linear_heads: int = 16,
             key_heads: int = 16, linear_dim: int = 128, kernel: int = 4, hidden: int = 3584,
             eps: float = 1e-6) -> (logits: [N, T, vocab]) {
    """
    Text decoder of the small Qwen3.5-0.8B: the same mixers with a SwiGLU network instead of the
    experts, and one table for the tokens and the output layer.
    """
    param words: [vocab, dim]
    h = Decoder(Gather(words, ids); layers, interval, heads, kv_heads, head_dim, rotary, theta,
                linear_heads, key_heads, linear_dim, kernel, eps, network=GatedMLP(; hidden))
    logits = h * words'
}

model Qwen3NextGenerate(@dtype(:int64) prompt: [N, P]; vocab: int = 151936, dim: int = 2048,
                        layers: int = 48, interval: int = 4, heads: int = 16, kv_heads: int = 2,
                        head_dim: int = 256, rotary: int = 64, theta: float = 10000000.0,
                        linear_heads: int = 32, key_heads: int = 16, linear_dim: int = 128,
                        kernel: int = 4, experts: int = 512, active: int = 10, hidden: int = 512,
                        eps: float = 1e-6, max_new: int = 128, eos: int = 151645)
    -> (output: [N, P + max_new]) {
    """
    Continues every prompt with the most probable tokens until the end token or by `max_new`
    tokens. The prompts of a batch have the same length.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, interval, heads, kv_heads, head_dim, rotary, theta,
                          linear_heads, key_heads, linear_dim, kernel, eps,
                          network=MixtureOfExperts(; experts, k=active,
                                                   expert=GatedMLP(; hidden),
                                                   shared=GatedMLP(; hidden), shared_gate=true))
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

- **Fidelity:** faithful to the released Qwen3-Next-80B-A3B with the module for the second token
  (`Qwen3NextMTP`) and to the text decoder of Qwen3.5-0.8B (`Qwen35`). The checkpoint stores the
  matrices of queries, keys, values and gates joined and ordered by key head; the block has them
  apart. It stores the scale of a norm without the 1. Left out: caches and states for generation,
  sampling and the vision encoder of Qwen3.5.
- **Checked:** with the released weights of Qwen3.5-0.8B the scores differ by at most 4.4e-5 (range
  -21 to 32) from Hugging Face `transformers`, for texts of up to 208 tokens, with the same most
  probable token everywhere. `Qwen3Next` was not run with released weights: with random weights at
  two small sizes it agrees with `transformers` to 3.2e-4 (range -12 to 13), `Qwen3NextMTP` with the
  steps of vLLM to 5e-5, and 24 generated texts are equal.
- **Parameters:** 79,674,391,296, of which 77.3B are routed experts; the module for the second token
  has 1,650,471,424 of its own and 2,272,801,280 with the token table and the output layer. The sum
  is the size of the checkpoint, 81,324,862,720. `Qwen35` has 752,393,024.
- **Std ops:** `Linear`, `SiLU`, `Conv`, `Split`, `L2Normalize`, `Rearrange`, `Expand`, `Unsqueeze`,
  `Sigmoid`, `Softplus`, `exp`, `RMSNorm`, `DeltaRule`, `RotaryEmbedding`,
  `ScaledDotProductAttention`, `arange`, `RotaryCache`, `Gather`, `MixtureOfExperts`, `GatedMLP`,
  `Concat`, `full`, `All`, `Where`, `ArgMax`.
- **Local layers:** `GatedDeltaNet` (around std `DeltaRule`), `HeadNorm`, `GatedAttention` and
  `Decoder`.
- **ONNX:** all models export with `sinnd-onnx`: `Qwen3Next` has 224,746 nodes, since all 512
  experts compute all tokens, with 36 `Scan` loops; `Qwen3NextMTP` has 5,192, `Qwen35` 1,186 and
  `Qwen3NextGenerate` 24 around one `Loop`. The weights exceed the 2 GiB of a protobuf file and need
  `--external-data`.

## References

- **Model card:** Qwen Team, "Qwen3-Next-80B-A3B-Instruct", 2025.
  <https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct>
- **Announcement:** Qwen Team, "Qwen3-Next", 2025.
  <https://qwen.ai/blog?id=4074cca80393150c248e508aa62983f9cb7d27cd>
- **Paper (Gated DeltaNet):** Songlin Yang, Jan Kautz, Ali Hatamizadeh, "Gated Delta Networks:
  Improving Mamba2 with Delta Rule", ICLR 2025. <https://arxiv.org/abs/2412.06464>
- **Paper (gated attention):** Zihan Qiu, Zekun Wang, Bo Zheng, et al., "Gated Attention for Large
  Language Models: Non-linearity, Sparsity, and Attention-Sink-Free", 2025.
  <https://arxiv.org/abs/2505.06708>
- **Reference implementation:** `Qwen3NextForCausalLM` in Hugging Face `transformers`; second token
  in vLLM <https://github.com/vllm-project/vllm>
- **Further reading:** Ruisheng Cao, Mouxiang Chen, Jiawei Chen, et al., "Qwen3-Coder-Next Technical
  Report", 2026 <https://arxiv.org/abs/2603.00729>; model cards of Qwen3.5
  <https://huggingface.co/Qwen/Qwen3.5-397B-A17B> and Qwen3.8-Flash-Next
  <https://huggingface.co/Qwen/Qwen3.8-Flash-Next>
