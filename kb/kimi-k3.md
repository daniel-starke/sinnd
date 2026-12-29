---
name: Kimi K3
aliases: [Kimi-K3, K3, Kimi K3.1 Pro, Stable LatentMoE]
authors: [Kimi Team, Tongtong Bai, Yifan Bai, Yiping Bao, M. C., et al.]
organization: [Moonshot AI]
published: 2026-07-27
field: language
fields: [multimodal, sequence]
tags: [transformer, decoder-only, hybrid, linear-attention, kimi-delta-attention, delta-rule, multi-head-latent-attention, no-positional-encoding, attention-residuals, mixture-of-experts, moe, latent-moe, shared-expert, long-context, native-multimodal, quantized, open-weights]
parameters:
  Kimi K3: 2.8T / 104B
  Kimi K3.1 Pro: 2.8T / 104B
license: Kimi K3 License
sinnd: faithful
---

# Kimi K3

Kimi K3 is a sparse decoder with 2.8 trillion parameters, 104 billion of them active, for texts,
images and videos of up to a million tokens. It scales the hybrid of Kimi Linear, replaces the
residual stream by attention over the outputs of earlier layers, and lets its 896 experts work on
half of the channels.

## Purpose and applications

The report starts from the observation that open models had stayed at about one trillion parameters
while the strongest closed models moved ahead. Kimi K3 scales the pre-trained model and the
reinforcement learning together. It is meant for long programming tasks, work with tools over
hundreds of steps and knowledge work with large collections of documents. Images and videos are part
of the training from the beginning, so that the model can, for example, look at the page that its
program draws.

## Key innovations

- **Bounded decay** (§2.1.1): the logarithm of the decay in Kimi Delta Attention is
  `-5 sigmoid(exp(A) z)` instead of `-exp(A) softplus(z)`. A state so keeps at least 0.7% per token,
  and the products of 16 decays fit into 16-bit numbers, which removes the slowest step of training.
- **Full output gates** (§2.1): the gate of Kimi Delta Attention has a full matrix instead of one of
  rank 128, and latent attention gets such a gate, too.
- **Stable LatentMoE** (§2.3): the routed experts read and write 3,584 of the 7,168 channels,
  through one projection for all of them. An RMS norm before the projection back keeps this path
  stable.
- **SiTU-GLU** (§2.3.2): a SwiGLU whose gate is limited to 4 and whose other factor to 25, both by a
  scaled `tanh`, so that the product stays below 100.
- **Quantile balancing** (§2.3.3): the bias that balances the load of an expert is set from a
  quantile of its scores, instead of small steps up or down.

Attention residuals and Kimi Delta Attention are from earlier papers of the team.

## Architecture

Reference variant: the text decoder of Kimi K3, 93 layers of width 7,168.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids, 163,840 rows | `[N, T]` |
| Embedding | learned 163,840 x 7,168 table | `[N, T, 7168]` |
| before each part of a layer | attention residual over up to 9 sources, RMS norm | `[N, T, 7168]` |
| 69 layers, Kimi Delta Attention | 96 heads of 128 channels | `[N, T, 7168]`, state `[N, 96, 128, 128]` |
| 24 layers, latent attention | 96 heads, keys and values from 512 numbers per token | `[N, T, 7168]` |
| first layer, network | SiTU-GLU of width 33,792 | `[N, T, 7168]` |
| 92 layers, experts | 16 of 896 SiTU-GLU networks, 3,584 channels and width 3,072; shared network of width 6,144 | `[N, T, 7168]` |
| Output | attention residual, RMS norm, 7,168 x 163,840 matrix | `[N, T, 163840]` |

- **Layer order:** every fourth layer and the last one are latent attention.
- **Attention residuals:** the layers form blocks of 12, the last one of 9. The sources are the
  token vectors, the sum of the outputs of each finished block and the sum of the current block so
  far. A learned vector per use scores the RMS-normalized sources, and a softmax mixes them,
  separately for every token. There is no other residual connection.
- **Kimi Delta Attention:** as in [Kimi Linear](kimi-linear.md) with the changes above.
- **Latent attention:** without positions, as in Kimi Linear, but queries are read from 1,536
  numbers per token, and a sigmoid gate multiplies the output.
- **Experts:** the sigmoid router reads all 7,168 channels. The gates of the 16 best experts are
  rescaled to the sum 1. The two shared experts are one network at full width.
- **Images and videos:** the vision transformer MoonViT-V2 has 27 layers and 401M parameters. Groups
  of 2 x 2 patches become one token of the decoder.

## Features

- Text, image and video input, up to 1,048,576 tokens.
- State: a Kimi Delta Attention layer keeps 1,572,864 numbers for a text of any length, a latent
  attention layer 576 numbers per token. At 16 bits the 24 latent attention layers need 27 KB per
  token.
- Weights in the 4-bit format MXFP4 for the experts; the model was trained for it from the
  fine-tuning on.
- Levels of reasoning effort in one model.
- The license permits commercial use. Large providers of the model as a service need an agreement,
  and very large products have to show its name.

## Compute and data

- **Training data:** text (web, code, mathematics, knowledge), images and videos. The report gives
  no number of tokens.
- **Training:** the context grows from 8K to 64K tokens in pre-training and from 256K to 1M tokens
  at its end. The architecture, data and training together give a 2.5 times better scaling
  efficiency than Kimi K2: the same loss with that much less computation.
- **Results** (highest effort): GPQA Diamond 93.5, HLE-Full 43.5 and 56.0 with tools, DeepSWE 67.5,
  Terminal-Bench 2.1 88.3, FrontierSWE 81.2, BrowseComp 91.2. According to the report the model is
  behind Claude Fable 5 and GPT-5.6 Sol overall and ahead of the other models it compares.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Kimi K3.1 Pro | 2026 | Further trained; the latent attention layers read 2,048 tokens that an index network with 32 heads selects | — |
| Kimi Linear | 2025 | 48B / 3B; decay without a bound, gates of rank 128, plain residual connections, experts at full width | [Kimi Linear](kimi-linear.md) |
| Kimi K2 | 2025 | 1.04T / 32.6B; latent attention with rotary positions in all layers, 8 of 384 experts | — |

## Lineage

- **Predecessors:** [Kimi Linear](kimi-linear.md), Attention Residuals (the paper adds them to a
  model of the same size), LatentMoE, [DeepSeek-V3](deepseek-v3.md) (latent attention, experts with
  a bias for the balance).
- **Successors:** Kimi K3.1 Pro. The selection of tokens there is DeepSeek Sparse Attention, see
  [Native Sparse Attention](native-sparse-attention.md).

## Strengths and weaknesses

### Strengths

- Only 24 of 93 layers have a cache that grows with the text.
- Best open model of its report on nearly all benchmarks.
- 896 experts of which 16 are active: a token uses 4% of the parameters.
- No positional encoding that has to be adapted for a million tokens.

### Weaknesses

- The checkpoint has 1.56 TB, so that the model needs many accelerators.
- The nine sources of the attention residuals have to be kept for every token during the
  computation.
- Good speed needs special kernels for the recurrence.
- The amount of training data and computation is not published.

## SiNND

```sinnd
import std.nn

layer SiTUGLU(x: [B..., D]; hidden: int) -> (y: [B..., D]) {
    """
    SwiGLU with bounded factors (paper Eq. 12): `4 tanh(g / 4) sigmoid(g)` instead of
    `g sigmoid(g)` for the gate and `25 tanh(u / 25)` instead of `u`.
    """
    g = Linear(x, out=hidden, use_bias=false)
    u = Linear(x, out=hidden, use_bias=false)
    h = 4.0 * tanh(g / 4.0) .* Sigmoid(g) .* (25.0 * tanh(u / 25.0))
    y = Linear(h, out=D, use_bias=false)
}

layer RoutedExperts(x: [N, T, L], gates: [N, T, E]; hidden: int) -> (y: [N, T, L]) {
    """
    `E` SiTU-GLU networks and the sum of their outputs with the weights `gates`. The matrices of
    all experts are stacked, and every expert computes all tokens.
    """
    param gate: [E, L, hidden]
    param up: [E, L, hidden]
    param down: [E, hidden, L]
    tokens = Rearrange(x, [N, T, L], [(N, T), L])
    g = tokens * gate
    u = tokens * up
    h = 4.0 * tanh(g / 4.0) .* Sigmoid(g) .* (25.0 * tanh(u / 25.0))
    weights = Unsqueeze(Rearrange(gates, [N, T, E], [E, (N, T)]), axis=-1)
    y = Reshape(Sum(weights .* (h * down), axes=0), [N, T, L])
}

layer LatentExperts(x: [N, T, D]; experts: int, active: int, latent: int, hidden: int,
                    shared_hidden: int, eps: float) -> (y: [N, T, D]) {
    """
    Stable LatentMoE (paper §2.3): the router reads all channels and takes `active` of the
    `experts`, which work on `latent` channels. Their weighted sum is normalized before it is
    widened again. A bias per expert, which training sets to balance the load, only enters the
    choice. The shared experts, one network, see every token at full width.
    """
    state balance: [experts]
    scores = Sigmoid(Linear(x, out=experts, use_bias=false))
    (best, _) = TopK(scores .+ balance, k=active)
    gates = Where(scores .+ balance .>= best[..., active - 1:active], scores, 0.0)
    gates = gates ./ Sum(gates, axes=-1, keepdims=true)
    h = RoutedExperts(Linear(x, out=latent, use_bias=false), gates; hidden)
    y = Linear(RMSNorm(h; eps), out=D, use_bias=false) + SiTUGLU(x; hidden=shared_hidden)
}

layer KimiDeltaAttention(x: [N, T, D]; heads: int, head_dim: int, kernel: int, eps: float)
    -> (y: [N, T, D]) {
    """
    Kimi Delta Attention (paper §2.1.1): linear attention with the delta rule, whose state fades
    by a factor of its own for every key channel. Unlike in Kimi Linear the logarithm of the
    factor is bounded, between -5 and 0, and the output gate has a full matrix.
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
    rate = Rearrange(rate, [N, T, (heads, C)], [N, T, heads, C]) .+ dt_bias
    h = DeltaRule(q * head_dim^-0.5, k, v, strength, -5.0 * Sigmoid(exp(A_log) .* rate))
    h = Rearrange(RMSNorm(h; eps), [N, T, heads, C], [N, T, (heads, C)])
    y = Linear(h .* Sigmoid(Linear(x, out=W, use_bias=false)), out=D, use_bias=false)
}

layer LatentAttention(x: [N, T, D]; heads: int, q_rank: int, rank: int, head_dim: int,
                      common: int) -> (y: [N, T, D]) {
    """
    Gated multi-head latent attention without positions (paper §2.1.2): queries are read from
    `q_rank`, keys and values of all heads from `rank` numbers per token. The last `common`
    channels of a key are the same for all heads. A gate multiplies the output.
    """
    let width = head_dim + common
    q_latent = RMSNorm(Linear(x, out=q_rank, use_bias=false), eps=1e-6)
    q = Linear(q_latent, out=heads * width, use_bias=false)
    latent = RMSNorm(Linear(x, out=rank, use_bias=false), eps=1e-6)
    k = Linear(latent, out=heads * head_dim, use_bias=false)
    v = Linear(latent, out=heads * head_dim, use_bias=false)
    k_common = Unsqueeze(Linear(x, out=common, use_bias=false), axis=2)
    k = Concat(Rearrange(k, [N, T, (heads, head_dim)], [N, T, heads, head_dim]),
               Expand(k_common, [N, T, heads, common]), axis=-1)
    a = ScaledDotProductAttention(q, Rearrange(k, [N, T, heads, width], [N, T, (heads, width)]),
                                  v; heads, causal=true)
    y = Linear(a .* Sigmoid(Linear(x, out=heads * head_dim, use_bias=false)), out=D,
               use_bias=false)
}

layer AttentionResidual(sources: [S, N, T, D]; eps: float) -> (y: [N, T, D]) {
    """
    Attention over depth (paper §2.2): mixes the token vectors and the sums of the blocks of
    layers so far. A learned query scores the normalized sources.
    """
    param query: [D]
    scores = Sum(RMSNorm(sources; eps) .* query, axes=-1, keepdims=true)
    y = Sum(Softmax(scores, axis=0) .* sources, axes=0)
}

layer Decoder(x: [N, T, D]; layers: int, block: int, interval: int, heads: int, head_dim: int,
              kernel: int, q_rank: int, rank: int, common: int, hidden: int, experts: int,
              active: int, latent: int, moe_hidden: int, shared_hidden: int, eps: float)
    -> (y: [N, T, D]) {
    """
    `layers` layers of a token mixer and a network. Every `interval`th mixer and the last one are
    latent attention, the others Kimi Delta Attention. The first network is dense, the others are
    mixtures of experts. There is no residual stream: each part reads an attention residual over
    the token vectors, the sums of the outputs of the finished blocks of `block` layers and the
    sum `total` of the current block.
    """
    past = Unsqueeze(x, axis=0)
    total = x
    for i in 0:layers {
        let begins = i % block == 0
        if i > 0 {
            x = AttentionResidual(Concat(past, Unsqueeze(total, axis=0), axis=0); eps)
        }
        if begins && i > 0 {
            past = Concat(past, Unsqueeze(total, axis=0), axis=0)
        }
        h = RMSNorm(x; eps)
        if (i + 1) % interval == 0 || i == layers - 1 {
            h = LatentAttention(h; heads, q_rank, rank, head_dim, common)
        } else {
            h = KimiDeltaAttention(h; heads, head_dim, kernel, eps)
        }
        if begins {
            total = h
        } else {
            total = total + h
        }
        x = AttentionResidual(Concat(past, Unsqueeze(total, axis=0), axis=0); eps)
        h = RMSNorm(x; eps)
        if i == 0 {
            total = total + SiTUGLU(h; hidden)
        } else {
            total = total + LatentExperts(h; experts, active, latent, hidden=moe_hidden,
                                          shared_hidden, eps)
        }
    }
    y = RMSNorm(AttentionResidual(Concat(past, Unsqueeze(total, axis=0), axis=0); eps); eps)
}

model KimiK3(@dtype(:int64) ids: [N, T]; vocab: int = 163840, dim: int = 7168, layers: int = 93,
             block: int = 12, interval: int = 4, heads: int = 96, head_dim: int = 128,
             kernel: int = 4, q_rank: int = 1536, rank: int = 512, common: int = 64,
             hidden: int = 33792, experts: int = 896, active: int = 16, latent: int = 3584,
             moe_hidden: int = 3072, shared_hidden: int = 6144, eps: float = 1e-5)
    -> (logits: [N, T, vocab]) {
    """
    Text decoder of Kimi K3 (2.8T). `logits[:, t]` scores the token after `ids[:, t]`.

    Args:
        block: layers whose outputs are summed to one source of the attention residuals.
        interval: every `interval`th layer is latent attention, and the last one.
        active: experts per token, besides the shared ones.
        latent: channels of the routed experts.
    """
    param words: [vocab, dim]
    y = Decoder(Gather(words, ids); layers, block, interval, heads, head_dim, kernel, q_rank, rank,
                common, hidden, experts, active, latent, moe_hidden, shared_hidden, eps)
    logits = Linear(y, out=vocab, use_bias=false)
}

model KimiK3Generate(@dtype(:int64) prompt: [N, P]; vocab: int = 163840, dim: int = 7168,
                     layers: int = 93, block: int = 12, interval: int = 4, heads: int = 96,
                     head_dim: int = 128, kernel: int = 4, q_rank: int = 1536, rank: int = 512,
                     common: int = 64, hidden: int = 33792, experts: int = 896, active: int = 16,
                     latent: int = 3584, moe_hidden: int = 3072, shared_hidden: int = 6144,
                     eps: float = 1e-5, max_new: int = 128, eos: int = 163586)
    -> (output: [N, P + max_new]) {
    """
    Continues every prompt with the most probable tokens until the end token or by `max_new`
    tokens. The prompts of a batch have the same length.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, block, interval, heads, head_dim, kernel, q_rank, rank, common,
                          hidden, experts, active, latent, moe_hidden, shared_hidden, eps)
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

- **Fidelity:** faithful to the text decoder of the released Kimi K3. Queries, keys and values are
  one matrix and one convolution in the block and three in the checkpoint. Left out: the vision
  transformer, the draft model for speculative decoding, caches, sampling, the tokenizer and the
  4-bit numbers.
- **Decay scale:** the checkpoint stores 128 numbers `A_log` per layer although there are 96 heads.
  The report defines one per head, the kernel reads the first 96, and the other 32 are 0 in the
  released file. The block declares 96.
- **Checked:** against a transcription of the released code at two small sizes with random weights,
  for texts of 1 to 40 tokens: the same most probable token everywhere and equal generated texts.
  The scores (range -6 to 7) differ by at most 4.5e-3, less than the transcription itself changes
  between 32-bit and 64-bit numbers (8e-3). The released weights were not run.
- **Parameters:** 2,779,484,379,232, of which 2.72T are routed experts. The checkpoint has 16,544
  more in the text decoder that it does not use: the 32 zeros per layer and the attention residual
  before the first layer, which has only one source. The biases of the routers are states. The
  104.2B active parameters of the report are without the token table.
- **Std ops:** `Linear`, `tanh`, `Sigmoid`, `Rearrange`, `Unsqueeze`, `Reshape`, `Sum`, `TopK`,
  `Where`, `RMSNorm`, `SiLU`, `Conv`, `Split`, `L2Normalize`, `DeltaRule`, `exp`, `Concat`,
  `Expand`, `ScaledDotProductAttention`, `Softmax`, `Gather`, `arange`, `full`, `All`, `ArgMax`.
- **Local layers:** `SiTUGLU`, `RoutedExperts` and `LatentExperts` (the router of std
  `MixtureOfExperts` reads the same channels as the experts), `KimiDeltaAttention` (around std
  `DeltaRule`), `LatentAttention`, `AttentionResidual` and `Decoder`.
- **ONNX:** both models export with `sinnd-onnx`: `KimiK3` has 9,177 nodes with 69 `Scan` loops,
  because the matrices of all experts are stacked, and `KimiK3Generate` 24 around one `Loop`. All
  experts compute all tokens. The weights exceed the 2 GiB of a protobuf file and need
  `--external-data`.

## References

- **Paper:** Kimi Team, Tongtong Bai, Yifan Bai, Yiping Bao, M. C., et al., "Kimi K3: Open Frontier
  Intelligence", 2026. <https://arxiv.org/abs/2607.24653>
- **Code:** <https://github.com/MoonshotAI/Kimi-K3>
- **Reference implementation:** released model with its code
  <https://huggingface.co/moonshotai/Kimi-K3>, kernels in Flash Linear Attention
  <https://github.com/fla-org/flash-linear-attention/tree/main/fla/ops/kda>
- **Further reading:** Kimi Team, Guangyu Chen, Yu Zhang, Jianlin Su, et al., "Attention Residuals",
  2026 <https://arxiv.org/abs/2603.15031>; Kimi Team, "Kimi Linear: An Expressive, Efficient
  Attention Architecture", 2025 <https://arxiv.org/abs/2510.26692>; model card of Kimi K3.1 Pro
  <https://huggingface.co/moonshotai/Kimi-K3.1-Pro>
