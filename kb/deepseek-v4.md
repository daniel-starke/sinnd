---
name: DeepSeek-V4
aliases: [DeepSeek-V4-Flash, DeepSeek-V4-Pro, Compressed Sparse Attention, CSA, HCA]
authors: [DeepSeek-AI, Anyi Xu, Bangcai Lin, Bing Xue, Bingxuan Wang, et al.]
organization: [DeepSeek-AI]
published: 2026-04-26
field: language
tags: [transformer, decoder-only, mixture-of-experts, moe, shared-expert, hash-routing, hyper-connections, sparse-attention, compressed-attention, sliding-window-attention, attention-sink, rotary, yarn, rmsnorm, swiglu, multi-token-prediction, long-context, quantized, open-weights]
parameters:
  DeepSeek-V4-Flash: 284B / 13B
  DeepSeek-V4-Pro: 1.6T / 49B
license: MIT
sinnd: faithful
---

# DeepSeek-V4

DeepSeek-V4 is a family of sparse decoders for contexts of a million tokens. Its attention joins
groups of 4 or 128 tokens to one entry of the cache, and four residual streams, mixed by constrained
matrices, replace the residual connection. DeepSeek-V4-Pro has 1.6 trillion parameters with 49
billion active, DeepSeek-V4-Flash 284 billion with 13 billion active.

## Purpose and applications

Models that reason at length and work with tools produce histories of hundreds of thousands of
tokens. The cost of such contexts is dominated by attention and its cache. At a context of a million
tokens DeepSeek-V4-Pro needs 27% of the computation per token and 10% of the cache of DeepSeek-V3.2
although it has more active parameters; DeepSeek-V4-Flash needs 10% and 7%.

## Key innovations

- **Compressed sparse attention, CSA** (§2.3.1): a learned softmax for every channel joins 4 tokens
  to one entry, and also takes a second set of values from the 4 tokens before. A small index
  network then selects 512 entries per token.
- **Heavily compressed attention, HCA** (§2.3.2): 128 tokens become one entry without overlap, and a
  token reads all entries. The layers alternate between CSA and HCA, and both also read the last 128
  tokens uncompressed.
- **Keys that are values** (§2.3): all heads share one vector per token or entry, which serves as
  key and as value. Since it is rotated for its position, the output is rotated back.
- **Hash routing in the first layers** (§2.1): a fixed table gives the experts of a token in the
  first three layers, which replace the dense layers of DeepSeek-V3.

The hyper-connections with constrained matrices (mHC, §2.2) are from an earlier paper of the
authors.

## Architecture

Reference variant: DeepSeek-V4-Flash, 43 layers of width 4,096.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids, 129,280 rows | `[N, T]` |
| Embedding | learned table, copied to four streams | `[N, T, 4, 4096]` |
| before each part of a layer | weighted sum of the streams, RMS norm | `[N, T, 4096]` |
| layers 1 and 2 | attention to the last 128 tokens, 64 heads of 512 channels | `[N, T, 4096]` |
| layers 3, 5, ..., 43 | the same and CSA: 512 of `T / 4` entries | `[N, T, 4096]` |
| layers 4, 6, ..., 42 | the same and HCA: all of `T / 128` entries | `[N, T, 4096]` |
| all layers, experts | 6 of 256 SwiGLU networks of width 2,048 and a shared one | `[N, T, 4096]` |
| after each part of a layer | the output is added to the mixed streams | `[N, T, 4, 4096]` |
| Output | weighted sum of the streams, RMS norm, 4,096 x 129,280 matrix | `[N, T, 129280]` |

- **Hyper-connection:** a linear layer reads all four streams together and gives the weights of the
  sum, four factors with which the output is added to the streams, and a 4 x 4 matrix that mixes the
  streams. 20 rounds of row and column normalization (Sinkhorn-Knopp) make the rows and columns of
  the matrix sum to 1, so that the mixing does not enlarge the streams.
- **Attention:** queries come from 1,024 numbers per token and are RMS-normalized per head. Rotary
  positions turn the last 64 channels of a head, with base 10,000 in the first two layers and
  160,000 with YaRN (factor 16 from 65,536 tokens) in the others. An entry has the position of its
  first token, and a token reads only entries of complete groups. Every head has a learned attention
  sink. The output is projected in two steps, the first separately for 8 groups of heads.
- **Index network:** keys of 128 channels, compressed like the entries, and 64 query heads. The
  score of an entry is the weighted sum of `ReLU(q k)` over the heads.
- **Experts:** the scores are `√softplus(x)` instead of a sigmoid, and the 6 gates are rescaled to
  the sum 1.5. The factors of SwiGLU are limited to 10.
- **Second token:** as in [DeepSeek-V3](deepseek-v3.md) one more layer, here with the window
  attention, predicts the token after the next one.

## Features

- Text models for up to 1,048,576 tokens, with a mode without reasoning and two levels of effort.
- Cache of Flash per token of the text: 160 numbers in a CSA layer, 32 of them for the index
  network, and 4 in an HCA layer, besides the last 128 tokens.
- The experts are stored as 4-bit and most other weights as 8-bit numbers. The instruct models were
  trained for that.
- Base and instruct models under the MIT license.

## Compute and data

- **Training data:** 32T tokens for Flash and 33T for Pro: web pages, mathematics, code and long
  documents such as papers and reports.
- **Training:** mostly with the optimizer Muon. The context grows from 4K over 16K and 64K to 1M
  tokens; the sparse attention starts at 64K, after a first phase with dense attention.
- **Results of the base models:**

| Benchmark | V3.2 | V4-Flash | V4-Pro |
|---|:--:|:--:|:--:|
| MMLU-Pro | 65.5 | 68.3 | 73.5 |
| SuperGPQA | 45.0 | 46.5 | 53.9 |
| HumanEval | 62.8 | 69.5 | 76.8 |
| MATH | 60.5 | 57.4 | 64.5 |
| LongBench-V2 | 40.2 | 44.7 | 51.5 |

- **Results with the highest effort:** V4-Pro: GPQA Diamond 90.1, HLE 37.7, LiveCodeBench 93.5, SWE
  Verified 80.6; V4-Flash: 88.1, 34.8, 91.6 and 79.0.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| DeepSeek-V4-Pro | 2026 | 61 layers of width 7,168, HCA in the first two, 128 heads, 1,024 selected entries, 384 experts of width 3,072 | — |
| DeepSeek-V4.1-Flash | 2026 | 552B and a table of 196B parameters for short token sequences; 20 encoder and 20 decoder layers, of which reading the prompt needs only the first; entries shared between layers and stored as 4-bit numbers; image input | — |
| DeepSeek-V3.2 | 2025 | Latent attention to 2,048 single tokens that the index network selects, plain residual connections | [Native Sparse Attention](native-sparse-attention.md) |

## Lineage

- **Predecessors:** [DeepSeek-V3](deepseek-v3.md) (experts, balance by a bias, second token),
  DeepSeek-V3.2 (the index network), [Native Sparse Attention](native-sparse-attention.md) (joined
  tokens, selection and a window), Hyper-Connections, Hash Layers, [gpt-oss](gpt-oss.md) (the
  attention sink as a parameter).
- **Successors:** DeepSeek-V4.1-Flash. Other ways to a small cache are the linear attention of
  [Kimi Linear](kimi-linear.md) and [Qwen3-Next](qwen3-next.md).

## Strengths and weaknesses

### Strengths

- Smallest cache of the DeepSeek models up to then, at the full context of a million tokens.
- V4-Flash beats DeepSeek-V3.2 on most base benchmarks with a third of the active parameters.
- Joining and selecting are learned during training instead of being added afterwards.

### Weaknesses

- Many parts that depend on each other: compression, index network, window, sinks, four streams.
- The tokens of the current group are only visible through the window of 128 tokens.
- The selection of entries needs special kernels to be fast.
- The authors say themselves that it is behind the best closed models by about three to six months
  in reasoning.

## SiNND

```sinnd
import std.nn

layer YarnCache(@dtype(:float32) positions: [N, T]; dim: int, theta: float, factor: float,
                original: int) -> (cos_cache: [N, T, R], sin_cache: [N, T, R]) {
    """
    Rotary angles of a context extended `factor` times (YaRN). Channels that turn less than once
    in the `original` context are slowed down by `factor`, those that turn more than 32 times
    stay, and those in between are mixed.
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
    cos_cache = cos(angles)
    sin_cache = sin(angles)
}

layer RotateLast(x: [N, T, W], cos_cache: [N, T, R], sin_cache: [N, T, R]; heads: int)
    -> (y: [N, T, W]) {
    """Rotary positions on the last `2R` channels of every head."""
    let C = W ÷ heads
    (plain, turned) = Split(Rearrange(x, [N, T, (heads, C)], [N, T, heads, C]), (C - 2R, 2R),
                            axis=-1)
    turned = RotaryEmbedding(Rearrange(turned, [N, T, heads, P], [N, T, (heads, P)]), cos_cache,
                             sin_cache; heads, interleaved=true)
    turned = Rearrange(turned, [N, T, (heads, P)], [N, T, heads, P])
    y = Rearrange(Concat(plain, turned, axis=-1), [N, T, heads, C], [N, T, (heads, C)])
}

layer Compressor(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; rate: int, width: int,
                 overlap: bool, eps: float) -> (entries: [N, G, width]) {
    """
    Joins every `rate` tokens to one entry (paper eq. 9 to 12, 20 to 23): for each channel, a
    softmax over the tokens of the group weights their values. With `overlap` an entry also takes
    a second set of values and weights of the group before it. The entry has the position of the
    first token of its group. The last group may be incomplete; no token reads it.
    """
    let G = (T + rate - 1) ÷ rate
    let sets = ifelse(overlap, 2, 1)
    param bias: [rate, sets * width]
    text = Concat(x, zeros([N, rate, D]), axis=1)[:, 0:G * rate]
    values = Linear(text, out=sets * width, use_bias=false)
    scores = Linear(text, out=sets * width, use_bias=false)
    values = Reshape(values, [N, G, rate, sets * width])
    scores = Reshape(scores, [N, G, rate, sets * width]) .+ bias
    if overlap {
        (earlier, values) = Split(values, (width, width), axis=-1)
        (earlier_scores, scores) = Split(scores, (width, width), axis=-1)
        earlier = Concat(zeros([N, 1, rate, width]), earlier, axis=1)[:, 0:G]
        earlier_scores = Concat(full([N, 1, rate, width], -inf), earlier_scores, axis=1)[:, 0:G]
        values = Concat(earlier, values, axis=2)
        scores = Concat(earlier_scores, scores, axis=2)
    }
    joined = RMSNorm(Sum(Softmax(scores, axis=2) .* values, axes=2); eps)
    entries = RotateLast(joined, cos_cache[:, 0:rate:T], sin_cache[:, 0:rate:T]; heads=1)
}

layer Indexer(x: [N, T, D], q_latent: [N, T, Q], cos_cache: [N, T, R], sin_cache: [N, T, R],
              mask: [T, G]; rate: int, heads: int, width: int, chosen: int, eps: float)
    -> (chosen_mask: [N, T, G]) {
    """
    Lightning indexer (paper eq. 13 to 17): keys of its own, compressed like the entries, are
    scored by the queries of `heads` heads, whose scores are weighted per token and added. Every
    token reads the `chosen` best of the entries that `mask` allows.
    """
    keys = Compressor(x, cos_cache, sin_cache; rate, width, overlap=true, eps)
    q = RotateLast(Linear(q_latent, out=heads * width, use_bias=false), cos_cache, sin_cache; heads)
    q = Rearrange(q, [N, T, (heads, width)], [N, heads, T, width])
    weights = Rearrange(Linear(x, out=heads, use_bias=false), [N, T, heads], [N, heads, T])
    scores = Sum(Unsqueeze(weights, axis=-1) .* ReLU(q * Unsqueeze(keys', axis=1)), axes=1)
    scores = scores * (width * heads)^-0.5 .+ mask
    # texts with fewer than `chosen` entries keep all of them
    (best, _) = TopK(Concat(scores, full([N, T, chosen], -inf), axis=-1), k=chosen)
    chosen_mask = Where(scores .>= best[:, :, chosen - 1:chosen], mask, -inf)
}

layer HybridAttention(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; rate: int,
                      heads: int, width: int, q_rank: int, groups: int, o_rank: int, window: int,
                      index_heads: int, index_width: int, chosen: int, eps: float)
    -> (y: [N, T, D]) {
    """
    Attention in which one vector per token is key and value of all heads (paper §2.3). A token
    reads the last `window` tokens and, unless `rate` is 0, the entries of all complete groups
    of `rate` tokens before it. If `chosen` is not 0, the groups overlap and an indexer takes
    the best entries (CSA), else all are read (HCA). Every head has an attention sink, a learned
    score in the softmax that belongs to no token. The rotation is taken back from the output,
    which two matrices project, the first of them per group of heads.
    """
    let W = heads * width
    param sinks: [heads, 1, 1]
    param group_out: [groups, W ÷ groups, o_rank]
    q_latent = RMSNorm(Linear(x, out=q_rank, use_bias=false); eps)
    q = Rearrange(Linear(q_latent, out=W, use_bias=false), [N, T, (heads, width)],
                  [N, T, heads, width])
    q = q ./ sqrt(Mean(q .* q, axes=-1, keepdims=true) + eps)
    q = RotateLast(Rearrange(q, [N, T, heads, width], [N, T, (heads, width)]), cos_cache,
                   sin_cache; heads)
    kv = RMSNorm(Linear(x, out=width, use_bias=false); eps)
    kv = RotateLast(kv, cos_cache, sin_cache; heads=1)
    age = Unsqueeze(arange(T), axis=1) .- arange(T)
    mask = Where((age .>= 0) .& (age .< window), 0.0, -inf)
    mask = Expand(mask, [N, T, T])
    if rate > 0 {
        let G = (T + rate - 1) ÷ rate
        complete = Unsqueeze(arange(T) + 1, axis=1) .>= (arange(G) + 1) * rate
        old_mask = Where(complete, 0.0, -inf)
        if chosen > 0 {
            old = Indexer(x, q_latent, cos_cache, sin_cache, old_mask; rate, heads=index_heads,
                          width=index_width, chosen, eps)
        } else {
            old = Expand(old_mask, [N, T, G])
        }
        entries = Compressor(x, cos_cache, sin_cache; rate, width, overlap=chosen > 0, eps)
        kv = Concat(kv, entries, axis=1)
        mask = Concat(mask, old, axis=-1)
    }
    q = Rearrange(q, [N, T, (heads, width)], [N, heads, T, width])
    scores = q * Unsqueeze(kv', axis=1) * width^-0.5 .+ Unsqueeze(mask, axis=1)
    weights = Softmax(Concat(Expand(sinks, [N, heads, T, 1]), scores, axis=-1), axis=-1)
    a = Rearrange(weights[..., 1:end] * Unsqueeze(kv, axis=1), [N, heads, T, width],
                  [N, T, (heads, width)])
    a = RotateLast(a, cos_cache, -sin_cache; heads)
    a = Rearrange(a, [N, T, (groups, C)], [groups, (N, T), C]) * group_out
    a = Rearrange(a, [groups, M, o_rank], [M, (groups, o_rank)])
    y = Linear(Reshape(a, [N, T, groups * o_rank]), out=D, use_bias=false)
}

layer Experts(x: [N, T, D], gates: [N, T, E]; hidden: int) -> (y: [N, T, D]) {
    """
    `E` SwiGLU networks, whose factors are limited to 10, and the sum of their outputs with the
    weights `gates`. The matrices of all experts are stacked, and every expert computes all
    tokens.
    """
    param gate: [E, D, hidden]
    param up: [E, D, hidden]
    param down: [E, hidden, D]
    tokens = Rearrange(x, [N, T, D], [(N, T), D])
    h = SiLU(min(tokens * gate, 10.0)) .* max(min(tokens * up, 10.0), -10.0)
    weights = Unsqueeze(Rearrange(gates, [N, T, E], [E, (N, T)]), axis=-1)
    y = Reshape(Sum(weights .* (h * down), axes=0), [N, T, D])
}

layer SparseNetwork(x: [N, T, D], @dtype(:int64) ids: [N, T]; vocab: int, hashed: bool,
                    experts: int, active: int, hidden: int, scaling: float) -> (y: [N, T, D]) {
    """
    Mixture of experts: `active` of the `experts`, with the scores of the router rescaled to the
    sum `scaling`, and one more expert for all tokens. The router takes the experts with the best
    scores, to which a bias per expert is added that balances the load. With `hashed` a fixed
    table gives the experts of each token of the vocabulary, and the router only weights them.
    """
    scores = sqrt(Softplus(Linear(x, out=experts, use_bias=false)))
    if hashed {
        state table: [vocab, active]                              # numbers of the experts
        taken = Unsqueeze(Gather(table, ids), axis=-1) .== arange(experts, step=1.0)
        gates = Where(Any(taken, axes=-2), scores, 0.0)
    } else {
        state balance: [experts]
        (best, _) = TopK(scores .+ balance, k=active)
        gates = Where(scores .+ balance .>= best[..., active - 1:active], scores, 0.0)
    }
    gates = scaling * gates ./ Sum(gates, axes=-1, keepdims=true)
    y = Experts(x, gates; hidden) + Experts(x, ones([N, T, 1]); hidden)
}

layer StreamWeights(streams: [N, T, S, D]; out: int, eps: float) -> (y: [N, T, out]) {
    """Numbers that mix the residual streams, read from all streams together."""
    h = Rearrange(streams, [N, T, S, D], [N, T, (S, D)])
    y = Linear(h ./ sqrt(Mean(h .* h, axes=-1, keepdims=true) + eps); out, use_bias=false)
}

layer Collapse(streams: [N, T, S, D]; eps: float) -> (y: [N, T, D]) {
    """Sum of the residual streams with weights between 0 and 1."""
    param scale: [1]
    param bias: [S]
    weights = Sigmoid(StreamWeights(streams; out=S, eps) .* scale .+ bias) + eps
    y = Sum(Unsqueeze(weights, axis=-1) .* streams, axes=2)
}

layer HyperConnection(streams: [N, T, S, D]; rounds: int, eps: float)
    -> (x: [N, T, D], kept: [N, T, S, D], write: [N, T, S, 1]) {
    """
    Manifold-constrained hyper-connection (paper §2.2) around a layer `F`: the next streams are
    `kept + write F(x)`. `x` is a weighted sum of the `S` streams. `kept` are the streams mixed by
    a matrix whose rows and columns have the sum 1, which `rounds` rounds of the Sinkhorn-Knopp
    algorithm approximate, so that the mixing cannot enlarge them.
    """
    param scale: [3]
    param bias: [(2 + S) * S]
    (read, out, mix) = Split(StreamWeights(streams; out=(2 + S) * S, eps), (S, S, S * S), axis=-1)
    (read_bias, out_bias, mix_bias) = Split(bias, (S, S, S * S))
    read = Sigmoid(read .* scale[0] .+ read_bias) + eps
    x = Sum(Unsqueeze(read, axis=-1) .* streams, axes=2)
    write = Unsqueeze(2.0 * Sigmoid(out .* scale[1] .+ out_bias), axis=-1)
    mix = Softmax(Reshape(mix .* scale[2] .+ mix_bias, [N, T, S, S]), axis=-1) + eps
    mix = mix ./ (Sum(mix, axes=-2, keepdims=true) + eps)
    for i in 1:rounds {
        mix = mix ./ (Sum(mix, axes=-1, keepdims=true) + eps)
        mix = mix ./ (Sum(mix, axes=-2, keepdims=true) + eps)
    }
    kept = mix' * streams
}

layer Decoder(streams: [N, T, S, D], @dtype(:int64) ids: [N, T]; vocab: int, rates: (int...),
              hash_layers: int, heads: int, width: int, q_rank: int, groups: int, o_rank: int,
              window: int, rotary: int, index_heads: int, index_width: int, chosen: int,
              experts: int, active: int, hidden: int, scaling: float, rounds: int, eps: float)
    -> (y: [N, T, S, D]) {
    """
    One layer of attention and experts per entry of `rates`, the compression of its attention:
    0 for the window alone, 4 with the indexer, else without it. Layers with compression have
    slower rotary angles, extended 16 times from 65,536 tokens (YaRN).
    """
    positions = Expand(arange(T, step=1.0), [N, T])
    (near_cos, near_sin) = RotaryCache(positions; dim=rotary)
    (far_cos, far_sin) = YarnCache(positions; dim=rotary, theta=160000.0, factor=16.0,
                                   original=65536)
    for (i, rate) in enumerate(rates) {
        (x, kept, write) = HyperConnection(streams; rounds, eps)
        x = RMSNorm(x; eps)
        if rate == 0 {
            x = HybridAttention(x, near_cos, near_sin; rate, heads, width, q_rank, groups, o_rank,
                                window, index_heads, index_width, chosen=0, eps)
        } else {
            x = HybridAttention(x, far_cos, far_sin; rate, heads, width, q_rank, groups, o_rank,
                                window, index_heads, index_width,
                                chosen=ifelse(rate == 4, chosen, 0), eps)
        }
        streams = kept + write .* Unsqueeze(x, axis=2)
        (x, kept, write) = HyperConnection(streams; rounds, eps)
        x = SparseNetwork(RMSNorm(x; eps), ids; vocab, hashed=i < hash_layers, experts, active,
                          hidden, scaling)
        streams = kept + write .* Unsqueeze(x, axis=2)
    }
    y = streams
}

model DeepSeekV4(@dtype(:int64) ids: [N, T]; vocab: int = 129280, dim: int = 4096, rates: (int...) = (0, 0, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4), hash_layers: int = 3, heads: int = 64, width: int = 512, q_rank: int = 1024, groups: int = 8, o_rank: int = 1024, window: int = 128, rotary: int = 64, index_heads: int = 64, index_width: int = 128, chosen: int = 512, experts: int = 256, active: int = 6, hidden: int = 2048, scaling: float = 1.5, streams: int = 4, rounds: int = 20, eps: float = 1e-6) -> (logits: [N, T, vocab], h: [N, T, streams, dim]) {
    """
    DeepSeek-V4-Flash. `logits[:, t]` scores the token after `ids[:, t]`; `h` are the residual
    streams after the last layer, which `DeepSeekV4Next` continues.

    Args:
        rates: tokens per compressed entry in each layer, 0 for none; 4 with the indexer.
        hash_layers: layers whose experts are given by a table instead of the router.
        width: channels of a head, and of the one vector per token that all heads read.
        chosen: compressed entries that the indexer takes per token.
    """
    param words: [vocab, dim]
    x = Expand(Unsqueeze(Gather(words, ids), axis=2), [N, T, streams, dim])
    h = Decoder(x, ids; vocab, rates, hash_layers, heads, width, q_rank, groups, o_rank, window, rotary, index_heads, index_width, chosen, experts, active, hidden, scaling, rounds, eps)
    logits = Linear(RMSNorm(Collapse(h; eps); eps), out=vocab, use_bias=false)
}

model DeepSeekV4Next(h: [N, T, streams, dim], @dtype(:int64) next_ids: [N, T]; vocab: int = 129280, dim: int = 4096, heads: int = 64, width: int = 512, q_rank: int = 1024, groups: int = 8, o_rank: int = 1024, window: int = 128, rotary: int = 64, experts: int = 256, active: int = 6, hidden: int = 2048, scaling: float = 1.5, streams: int = 4, rounds: int = 20, eps: float = 1e-6) -> (logits: [N, T, vocab]) {
    """
    Multi-token prediction: one more layer reads the streams `h` of the main model together with
    the tokens after them, `next_ids`, and `logits[:, t]` scores the token after `next_ids[:, t]`.
    The token table and the output layer are those of the main model.
    """
    param words: [vocab, dim]
    word = Linear(RMSNorm(Gather(words, next_ids); eps), out=dim, use_bias=false)
    x = Unsqueeze(word, axis=2) .+ Linear(RMSNorm(h; eps), out=dim, use_bias=false)
    y = Decoder(x, next_ids; vocab, rates=(0,), hash_layers=0, heads, width, q_rank, groups, o_rank, window, rotary, index_heads=0, index_width=0, chosen=0, experts, active, hidden, scaling, rounds, eps)
    logits = Linear(RMSNorm(Collapse(y; eps); eps), out=vocab, use_bias=false)
}

model DeepSeekV4Generate(@dtype(:int64) prompt: [N, P]; vocab: int = 129280, dim: int = 4096, rates: (int...) = (0, 0, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4), hash_layers: int = 3, heads: int = 64, width: int = 512, q_rank: int = 1024, groups: int = 8, o_rank: int = 1024, window: int = 128, rotary: int = 64, index_heads: int = 64, index_width: int = 128, chosen: int = 512, experts: int = 256, active: int = 6, hidden: int = 2048, scaling: float = 1.5, streams: int = 4, rounds: int = 20, eps: float = 1e-6, max_new: int = 128, eos: int = 1) -> (output: [N, P + max_new]) {
    """
    Continues every prompt with the most probable tokens until the end token or by `max_new`
    tokens. The prompts of a batch have the same length.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; vocab, rates, hash_layers, heads, width, q_rank, groups, o_rank, window, rotary, index_heads, index_width, chosen, experts, active, hidden, scaling, rounds, eps)
    let collapse = Collapse(; eps)
    let norm = RMSNorm(; eps)
    let head = Linear(; out=vocab, use_bias=false)
    tokens = Concat(prompt, Expand(arange(eos + 1, start=eos), [N, max_new]), axis=1)
    ended = full([N], false)
    step = arange(P + 1, start=P)
    while !All(ended), max=max_new {
        # the causal decoder reads the whole text again instead of keeping its entries
        x = Expand(Unsqueeze(Gather(words, tokens), axis=2), [N, P + max_new, streams, dim])
        y = Gather(collapse(decoder(x, tokens)), step[0] - 1, axis=1)
        token = Where(ended, eos, ArgMax(head(norm(y)), axis=-1))
        tokens = Where(arange(P + max_new) .== step, Unsqueeze(token, axis=1), tokens)
        ended = ended .| (token .== eos)
        step = step + 1
    }
    output = tokens
}
```

- **Fidelity:** faithful to the released DeepSeek-V4-Flash with the module for the second token
  (`DeepSeekV4Next`), which declares the token table and the output layer again. DeepSeek-V4-Pro has
  the same layers with other numbers. The table of the hash routing is a state with the numbers of
  the experts. Left out: 4-bit and 8-bit numbers and the rotation before them, caches, sampling and
  the tokenizer.
- **Checked:** with random weights at two small sizes (compression by 4 and 8 tokens) the scores
  differ by at most 1.7e-5 (range -7 to 6) from Hugging Face `transformers`, for texts of 1 to 43
  tokens, with the same most probable token everywhere, `DeepSeekV4Next` by 5e-6, and 24 generated
  texts are equal. If two entries have exactly the same score at the limit of the selection, the
  block reads both. The released weights were not run.
- **Parameters:** 284,332,230,231, the number of the checkpoint after unpacking the 4-bit experts,
  without the tables and biases of the routers, which are states. `DeepSeekV4Next` has 6,610,048,635
  of its own and 7,669,110,395 with the token table and the output layer.
- **Std ops:** `Unsqueeze`, `const`, `cos`, `sin`, `Split`, `Rearrange`, `RotaryEmbedding`,
  `Concat`, `zeros`, `Linear`, `Reshape`, `full`, `RMSNorm`, `Sum`, `Softmax`, `ReLU`, `TopK`,
  `Where`, `sqrt`, `Mean`, `arange`, `Expand`, `SiLU`, `min`, `max`, `Softplus`, `Gather`, `Any`,
  `ones`, `Sigmoid`, `RotaryCache`, `All`, `ArgMax`.
- **Local layers:** `YarnCache` (std `RotaryCache` has plain angles), `RotateLast`, `Compressor`,
  `Indexer`, `HybridAttention`, `Experts` and `SparseNetwork` (std `MixtureOfExperts` has neither
  the scores nor the table), `StreamWeights`, `Collapse`, `HyperConnection` and `Decoder`.
- **ONNX:** all three models export with `sinnd-onnx`: `DeepSeekV4` has 21,188 nodes, 10,062 of them
  for the normalization of the mixing matrices, `DeepSeekV4Next` 522 and `DeepSeekV4Generate` 23
  around one `Loop`. All experts compute all tokens and the attention is computed for all entries,
  so that the export saves no computation. The weights exceed the 2 GiB of a protobuf file and need
  `--external-data`.

## References

- **Paper:** DeepSeek-AI, Anyi Xu, Bangcai Lin, Bing Xue, Bingxuan Wang, et al., "DeepSeek-V4:
  Towards Highly Efficient Million-Token Context Intelligence", 2026.
  <https://arxiv.org/abs/2606.19348>
- **Code:** inference code in the released model
  <https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/tree/main/inference>
- **Reference implementation:** `DeepseekV4ForCausalLM` in Hugging Face `transformers`
- **Further reading:** Zhenda Xie, Yixuan Wei, Huanqi Cao, et al., "mHC: Manifold-Constrained
  Hyper-Connections", 2025 <https://arxiv.org/abs/2512.24880>; DeepSeek-AI, "DeepSeek-V4.1-Flash:
  Pushing the Limits of KV Cache Compression", 2026 <https://arxiv.org/abs/2609.19969>; DeepSeek-AI,
  "DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models", 2025
  <https://arxiv.org/abs/2512.02556>
