---
name: Kimi Linear
aliases: [Kimi-Linear-48B-A3B, Kimi-Linear-48B-A3B-Base, Kimi-Linear-48B-A3B-Instruct, Kimi Delta Attention, KDA]
authors: [Kimi Team, Yu Zhang, Zongyu Lin, Xingcheng Yao, Jiaxi Hu, et al.]
organization: [Moonshot AI]
published: 2025-10-30
field: language
fields: [sequence]
tags: [transformer, decoder-only, hybrid, linear-attention, kimi-delta-attention, delta-rule, multi-head-latent-attention, no-positional-encoding, mixture-of-experts, moe, shared-expert, long-context, rmsnorm, swiglu, open-weights]
parameters:
  Kimi-Linear-48B-A3B: 48B / 3B
license: MIT
sinnd: faithful
---

# Kimi Linear

Kimi Linear is a sparse decoder in which three of four layers are Kimi Delta Attention (KDA), a
linear attention with the delta rule and one forgetting factor per channel, and the fourth is latent
attention without positions. With 48B parameters, 3B of them active, it beats a model with attention
in all layers that was trained in the same way, and it needs up to 75% less cache.

## Purpose and applications

Attention becomes slow for long texts, and its cache grows with every token. Linear attention has
neither problem, but had been less accurate even for short texts. The report asks whether a hybrid
can replace attention without a loss. It compares three models of 48B parameters that differ only in
the token mixers: latent attention everywhere (MLA), a hybrid with Gated DeltaNet (GDN-H) and Kimi
Linear, each trained with 1.4T tokens.

The released models are meant for long inputs and for agents. Kimi K3 uses an improved form of the
layer.

## Key innovations

- **Kimi Delta Attention** (§3, §4): the state of Gated DeltaNet fades by one factor per head and
  token, that of KDA by a factor for every key channel:
  `S_t = (I - β_t k_t k_t') Diag(α_t) S_t-1 + β_t k_t v_t'`. A layer can so forget some channels and
  keep others.
- **Fast training** (§3.1): the tokens of a chunk are computed in parallel. Because the decay stands
  on one side of the update only, this takes about half the time of a general matrix that is
  diagonal plus low rank.
- **Attention without positions** (§4): the latent attention layers have no positional encoding. The
  decay of the KDA layers carries the order of the tokens. With rotary positions the average of the
  long-context benchmarks is lower.
- **Three to one** (Table 1): of the ratios 0:1, 1:1, 3:1, 7:1 and 15:1 of KDA to attention, 3:1 has
  the lowest validation perplexity.

## Architecture

Reference variant: Kimi-Linear-48B-A3B, 27 blocks of width 2,304. A block is a token mixer and a
network, each of which reads the RMS-normalized stream and is added to it.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids, 163,840 rows | `[N, T]` |
| Embedding | learned 163,840 x 2,304 table | `[N, T, 2304]` |
| 20 blocks, KDA | 32 heads of 128 channels | `[N, T, 2304]`, state `[N, 32, 128, 128]` |
| 7 blocks, latent attention | 32 heads, keys and values from 512 numbers per token | `[N, T, 2304]` |
| first block, network | SwiGLU of width 9,216 | `[N, T, 2304]` |
| 26 blocks, experts | 8 of 256 SwiGLU networks of width 1,024 and a shared one | `[N, T, 2304]` |
| Output | RMS norm, 2,304 x 163,840 matrix | `[N, T, 163840]` |

- **KDA:** queries, keys and values pass a causal depthwise convolution of 4 tokens and SiLU, then
  queries and keys are scaled to length 1. The decay is `exp(-exp(A) softplus(f + b))` with `A` per
  head and `f`, `b` per channel; `f` comes from 128 numbers per token. The update has the strength
  `sigmoid(β)` per head. The output of a head is RMS-normalized and multiplied by a sigmoid gate,
  which also comes from 128 numbers per token.
- **Latent attention:** as in [DeepSeek-V3](deepseek-v3.md), but queries come directly from the
  stream, and nothing is rotated. The 64 key channels that DeepSeek-V3 rotates are still the same
  for all heads. The scores are divided by `√192`.
- **Layer order:** layers 4, 8, 12, 16, 20, 24 and 27 are latent attention.
- **Experts:** a sigmoid router, whose 8 best gates are rescaled to the sum 2.446. A bias per expert
  enters only the choice.

## Features

- Text model for up to 1,048,576 tokens, without positional encoding.
- State: a KDA layer keeps 524,288 numbers for a text of any length, a latent attention layer 576
  numbers per token.
- Base and instruct model under the MIT license.
- The released code needs the kernels of Flash Linear Attention; `transformers` and vLLM have
  implementations of their own.

## Compute and data

- **Training data:** 5.7T tokens for the released models and 1.4T for the comparison, from the
  corpus of Kimi K2. The window is 4,096 tokens, with a later phase for long texts.
- **Results of the comparison** (Tables 3 and 5, base models with 1.4T tokens):

| Benchmark | MLA | GDN-H | Kimi Linear |
|---|:--:|:--:|:--:|
| MMLU-Pro | 47.2 | 47.9 | 51.0 |
| MMLU | 71.6 | 72.2 | 73.8 |
| BBH | 71.6 | 70.6 | 72.9 |
| GSM8K | 83.7 | 81.7 | 83.9 |
| EvalPlus | 59.5 | 63.1 | 60.2 |
| RULER, 128K tokens | 81.3 | 80.5 | 84.3 |

- **Speed:** at a context of 1M tokens 1.84 ms per generated token against 11.48 ms of MLA, and 2.9
  times faster reading of the prompt. Up to 16K tokens the reading takes about the same time.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Kimi Linear (RoPE) | 2025 | Rotary positions in the attention layers; ablation of the report | — |
| Qwen3-Next | 2025 | One decay per head, gated attention with rotary positions | [Qwen3-Next](qwen3-next.md) |
| Kimi K3 | 2026 | 2.8T parameters; bounded decay, full output gates, attention residuals, experts on fewer channels | [Kimi K3](kimi-k3.md) |
| Solar Open 2 | 2026 | 250B / 15B, 48 layers; update strength up to 2 instead of 1, grouped-query attention with a gate instead of latent attention, 320 experts | — |

## Lineage

- **Predecessors:** [Gated DeltaNet](gated-deltanet.md) (the delta rule with a decay),
  [Gated Linear Attention](gated-linear-attention.md) (one decay per channel),
  [DeepSeek-V3](deepseek-v3.md) (latent attention, experts), and Moonlight, which has the same
  layout with latent attention in all layers.
- **Successors:** [Kimi K3](kimi-k3.md), Solar Open 2.

## Strengths and weaknesses

### Strengths

- Better than latent attention in all layers on most benchmarks of a comparison with equal size,
  data and training, for short and for long texts.
- Only 7 of 27 layers have a cache that grows with the text.
- No positional encoding that has to be adapted for longer texts.

### Weaknesses

- Not better everywhere: the hybrid with Gated DeltaNet leads on EvalPlus, and latent attention on
  LongBench V2 and the Frames benchmark.
- With a small state alone the layer is not enough: hybrids with fewer attention layers (7:1, 15:1)
  have a higher validation perplexity.
- Good speed needs special kernels for the recurrence.
- All 48B parameters must be in memory.

## SiNND

```sinnd
import std.nn

layer KimiDeltaAttention(x: [N, T, D]; heads: int, head_dim: int, kernel: int, eps: float)
    -> (y: [N, T, D]) {
    """
    Kimi Delta Attention (paper §4.1): linear attention with the delta rule, whose state fades by
    a factor of its own for every key channel. Queries, keys and values pass a causal depthwise
    convolution; queries and keys are scaled to length 1. The decay and the output gate come from
    `head_dim` numbers per token. The output is normalized per head.
    """
    let W = heads * head_dim
    param A_log: [heads, 1]
    param dt_bias: [heads, head_dim]
    qkv = Linear(x, out=3W, use_bias=false)
    qkv = SiLU(Conv(qkv'; out=3W, kernel, pad=(kernel - 1, 0), groups=3W, use_bias=false)')
    (q, k, v) = Split(qkv, (W, W, W), axis=-1)
    q = L2Normalize(Rearrange(q, [N, T, (heads, C)], [N, T, heads, C]), eps=1e-6, guard=:inside)
    k = L2Normalize(Rearrange(k, [N, T, (heads, C)], [N, T, heads, C]), eps=1e-6, guard=:inside)
    v = Rearrange(v, [N, T, (heads, C)], [N, T, heads, C])
    strength = Sigmoid(Linear(x, out=heads, use_bias=false))
    rate = Linear(Linear(x, out=head_dim, use_bias=false), out=W, use_bias=false)
    rate = Softplus(Rearrange(rate, [N, T, (heads, C)], [N, T, heads, C]) .+ dt_bias)
    h = DeltaRule(q * head_dim^-0.5, k, v, strength, -exp(A_log) .* rate)
    h = Rearrange(RMSNorm(h; eps), [N, T, heads, C], [N, T, (heads, C)])
    gate = Sigmoid(Linear(Linear(x, out=head_dim, use_bias=false), out=W, use_bias=false))
    y = Linear(h .* gate, out=D, use_bias=false)
}

layer LatentAttention(x: [N, T, D]; heads: int, rank: int, head_dim: int, common: int)
    -> (y: [N, T, D]) {
    """
    Multi-head latent attention without positions: keys and values of all heads are read from
    `rank` numbers per token. The last `common` channels of a key are the same for all heads.
    """
    let width = head_dim + common
    q = Linear(x, out=heads * width, use_bias=false)
    latent = RMSNorm(Linear(x, out=rank, use_bias=false), eps=1e-6)
    k = Linear(latent, out=heads * head_dim, use_bias=false)
    v = Linear(latent, out=heads * head_dim, use_bias=false)
    k_common = Unsqueeze(Linear(x, out=common, use_bias=false), axis=2)
    k = Concat(Rearrange(k, [N, T, (heads, head_dim)], [N, T, heads, head_dim]),
               Expand(k_common, [N, T, heads, common]), axis=-1)
    a = ScaledDotProductAttention(q, Rearrange(k, [N, T, heads, width], [N, T, (heads, width)]),
                                  v; heads, causal=true)
    y = Linear(a, out=D, use_bias=false)
}

layer Decoder(x: [N, T, D]; layers: int, interval: int, dense: int, heads: int, head_dim: int,
              kernel: int, rank: int, common: int, hidden: int, moe_hidden: int, experts: int,
              active: int, scaling: float, eps: float) -> (y: [N, T, D]) {
    """
    `layers` blocks of a token mixer and a network, each of which reads the normalized stream and
    is added to it, and the final norm. Every `interval`th mixer and the last one are latent
    attention, the others Kimi Delta Attention. The first `dense` networks are SwiGLU, the others
    a mixture of experts: a sigmoid router takes `active` of the `experts`, whose gates are
    rescaled to the sum `scaling`, and one more expert sees every token. A bias per expert, which
    training adjusts to balance the load, only enters the choice.
    """
    for i in 0:layers {
        h = RMSNorm(x; eps)
        if (i + 1) % interval == 0 || i == layers - 1 {
            x = x + LatentAttention(h; heads, rank, head_dim, common)
        } else {
            x = x + KimiDeltaAttention(h; heads, head_dim, kernel, eps)
        }
        h = RMSNorm(x; eps)
        if i < dense {
            x = x + GatedMLP(h; hidden)
        } else {
            x = x + MixtureOfExperts(h; experts, k=active, expert=GatedMLP(; hidden=moe_hidden),
                                     gate=:sigmoid, scaling, selection_bias=true,
                                     shared=GatedMLP(; hidden=moe_hidden))
        }
    }
    y = RMSNorm(x; eps)
}

model KimiLinear(@dtype(:int64) ids: [N, T]; vocab: int = 163840, dim: int = 2304,
                 layers: int = 27, interval: int = 4, dense: int = 1, heads: int = 32,
                 head_dim: int = 128, kernel: int = 4, rank: int = 512, common: int = 64,
                 hidden: int = 9216, moe_hidden: int = 1024, experts: int = 256, active: int = 8,
                 scaling: float = 2.446, eps: float = 1e-5) -> (logits: [N, T, vocab]) {
    """
    Kimi-Linear-48B-A3B. `logits[:, t]` scores the token after `ids[:, t]`.

    Args:
        interval: every `interval`th layer is latent attention, and the last one.
        rank: numbers per token from which latent attention reads keys and values.
        active: experts per token, besides the shared one.
    """
    param words: [vocab, dim]
    y = Decoder(Gather(words, ids); layers, interval, dense, heads, head_dim, kernel, rank, common,
                hidden, moe_hidden, experts, active, scaling, eps)
    logits = Linear(y, out=vocab, use_bias=false)
}

model KimiLinearGenerate(@dtype(:int64) prompt: [N, P]; vocab: int = 163840, dim: int = 2304,
                         layers: int = 27, interval: int = 4, dense: int = 1, heads: int = 32,
                         head_dim: int = 128, kernel: int = 4, rank: int = 512, common: int = 64,
                         hidden: int = 9216, moe_hidden: int = 1024, experts: int = 256,
                         active: int = 8, scaling: float = 2.446, eps: float = 1e-5,
                         max_new: int = 128, eos: int = 163586)
    -> (output: [N, P + max_new]) {
    """
    Continues every prompt with the most probable tokens until the end token or by `max_new`
    tokens. The prompts of a batch have the same length.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, interval, dense, heads, head_dim, kernel, rank, common, hidden,
                          moe_hidden, experts, active, scaling, eps)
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

- **Fidelity:** faithful to the released Kimi-Linear-48B-A3B. Queries, keys and values are one
  matrix and one convolution in the block and three in the checkpoint. Left out: caches and states
  for generation, sampling and the tokenizer.
- **Router bias:** the released code adds the bias in place, so that the gates of the chosen experts
  contain it, too. The block leaves it out of the gates, as [DeepSeek-V3](deepseek-v3.md),
  `transformers` and the later code of Kimi K3 do.
- **Checked:** with random weights at two small sizes the scores differ by at most 8.4e-5 (range -7
  to 6) from `transformers`, for texts of 1 to 40 tokens, with the same most probable token
  everywhere, and 24 generated texts are equal. The released weights were not run.
- **Parameters:** 49,122,675,072, of which 47.1B are routed experts. The checkpoint has 6,656 more:
  the biases of the routers, which are states.
- **Std ops:** `Linear`, `SiLU`, `Conv`, `Split`, `L2Normalize`, `Rearrange`, `Sigmoid`, `Softplus`,
  `DeltaRule`, `exp`, `RMSNorm`, `Unsqueeze`, `Concat`, `Expand`, `ScaledDotProductAttention`,
  `GatedMLP`, `MixtureOfExperts`, `Gather`, `arange`, `full`, `All`, `Where`, `ArgMax`.
- **Local layers:** `KimiDeltaAttention` (around std `DeltaRule`), `LatentAttention` and `Decoder`.
- **ONNX:** both models export with `sinnd-onnx`: `KimiLinear` has 61,708 nodes, since all experts
  compute all tokens, with 20 `Scan` loops, and `KimiLinearGenerate` 24 around one `Loop`. The
  weights exceed the 2 GiB of a protobuf file and need `--external-data`.

## References

- **Paper:** Kimi Team, Yu Zhang, Zongyu Lin, Xingcheng Yao, Jiaxi Hu, et al., "Kimi Linear: An
  Expressive, Efficient Attention Architecture", 2025. <https://arxiv.org/abs/2510.26692>
- **Code:** <https://github.com/MoonshotAI/Kimi-Linear>, kernels in Flash Linear Attention
  <https://github.com/fla-org/flash-linear-attention/tree/main/fla/ops/kda>
- **Reference implementation:** `KimiLinearForCausalLM` in Hugging Face `transformers`; released
  model with its own code <https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct>
- **Further reading:** Songlin Yang, Jan Kautz, Ali Hatamizadeh, "Gated Delta Networks: Improving
  Mamba2 with Delta Rule", ICLR 2025 <https://arxiv.org/abs/2412.06464>; Upstage, "Solar Open 2
  Technical Report", 2026 <https://arxiv.org/abs/2607.20062>
