---
name: Gemma 4
aliases: [Gemma 4 31B, Gemma 4 26B-A4B, Gemma 4 12B, Gemma 4 E4B, Gemma 4 E2B]
authors: [Gemma Team, Sherif El Abd, Vaibhav Aggarwal, Robin Algayres, Alek Andreev, et al.]
organization: [Google DeepMind]
published: 2026-04-02
field: language
fields: [multimodal, speech]
tags: [transformer, decoder-only, autoregressive, sliding-window-attention, grouped-query-attention, keys-as-values, shared-key-values, partial-rotary, qk-norm, rmsnorm, geglu, soft-capping, per-layer-embeddings, mixture-of-experts, moe, tied-embeddings, multimodal, reasoning, open-weights]
parameters:
  Gemma 4 E2B: 5.12B
  Gemma 4 E4B: 8.00B
  Gemma 4 12B: 11.96B
  Gemma 4 26B-A4B: 25.8B / 3.8B
  Gemma 4 31B: 31.3B
  Gemma 4 31B language model: 30.7B
license: Apache 2.0
sinnd: faithful
---

# Gemma 4

Google's family of open multimodal language models from 2 to 31 billion parameters, for phones up to
servers. Compared with Gemma 3 it adds a mode in which the model reasons before it answers, a
mixture of experts, and attention with a smaller cache.

## Purpose and applications

The family covers small devices (E2B and E4B, with 2.3 and 4.5 billion *effective* parameters),
single graphics cards (12B and the mixture of experts 26B-A4B) and the best quality (31B). All
models read text and images; E2B, E4B and 12B also sound.

They are used as assistants, for programs that call tools, for code and mathematics, for reading
documents and, on devices, for speech. In contrast to earlier generations the license is Apache 2.0.

## Key innovations

The report names these as new in the family; the ideas come from earlier papers.

- **Keys as values**: in the global layers of the three larger models one projection serves as key
  and value. A cache holds the rotated keys and the values, which differ only by normalization and
  rotation.
- **Rotation of a part of the channels** (p-RoPE): in global layers only the fastest quarter of the
  channels of a head depends on the position. Both together reduce the cache of the global layers by
  up to 37.5%.
- **Input without encoders**: Gemma 4 12B reads patches of 48 x 48 pixels and pieces of 40 ms of raw
  sound through one projection each.
- **Drafts from the main model's cache**: a small Transformer with four layers proposes tokens. It
  reads the keys and values of the main model, so that it need not process the prompt itself.

## Architecture

The block is that of [Gemma 3](gemma.md): attention and a GeGLU network, each normalized before and
after, and a learned factor for the whole output of the block that keeps it in the range of 16-bit
numbers. Queries and keys are normalized with learned scales, values without one, and the scores are
not divided by the root of the width. Reference variant: the language model of Gemma 4 31B.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids | `[N, T]` |
| Embedding | token table times √5376 | `[N, T, 5376]` |
| Local block x50 | causal attention to 1,024 tokens, 32 query heads and 16 key and value heads of width 256; GeGLU network 5376 → 21504 → 5376 | `[N, T, 5376]` |
| Global block x10 | causal attention to all tokens, 32 query heads and 4 key and value heads of width 512, keys as values; the same network | `[N, T, 5376]` |
| Output | RMSNorm, product with the transposed token table, `30 · tanh(z / 30)` | `[N, T, 262144]` |
| Generation | draw from the 64 most probable tokens within a total probability of 0.95, append, repeat | `[N, P + max_new]` |

Every sixth layer is global, in E2B every fifth. The rotary base is 10,000 in local and 1,000,000 in
global layers.

| Language model | Blocks | Width | Query heads | Key and value heads, local / global | GeGLU width | Window |
|---|:--:|:--:|:--:|:--:|:--:|:--:|
| E2B | 35 | 1,536 | 8 | 1 / 1 | 6,144 (upper 20: 12,288) | 512 |
| E4B | 42 | 2,560 | 8 | 2 / 2 | 10,240 | 512 |
| 12B | 48 | 3,840 | 16 | 8 / 1 | 15,360 | 1,024 |
| 26B-A4B | 30 | 2,816 | 16 | 8 / 2 | 2,112 and experts of 704 | 1,024 |
| 31B | 60 | 5,376 | 32 | 16 / 4 | 21,504 | 1,024 |

**26B-A4B** has a mixture of 128 experts beside the network of every block. A router reads the token
without the usual normalization, and the 8 most probable experts are mixed. Both branches are
normalized and added.

**E2B and E4B** give every layer a vector of 256 numbers per token as [Gemma 3n](gemma-3n.md): the
output of the block passes a gate that is multiplied by it. The upper 20 of 35 and 18 of 42 layers
have no keys and values of their own and use those of the last lower layer of the same kind. Keys
and values are separate projections in these models.

Images pass a Vision Transformer with about 150 million (E2B, E4B) or 550 million parameters and
give 70 to 1,120 vectors. Sound passes a [Conformer](conformer.md) with 305 million parameters.

## Features

- Context of 128,000 tokens (E2B, E4B) and 256,000 tokens (others).
- The reasoning before the answer can be switched on and off.
- Published as base and chat models, and as versions trained for weights of few bits.
- Drafting models with 76 to 500 million parameters for faster generation.
- Vocabulary of 262,000 tokens, the same as that of Gemini.

## Compute and data

- **Training data:** web text, code, images and, for E2B, E4B and 12B, sound, up to January 2025.
  The amount is not published.
- **Training cost:** the time is not reported. E2B was trained on 4,096 TPUv6e, E4B and 26B-A4B on
  6,144, 31B on 10,240, 12B on 12,288 TPUv4.
- **Results** (chat models with reasoning; 31B, 26B-A4B, 12B, E4B, E2B): MMLU-Pro 85.2%, 82.6%,
  77.2%, 69.4%, 60.0%; GPQA Diamond 84.3%, 82.3%, 78.8%, 58.6%, 43.4%; LiveCodeBench v6 80.0%,
  77.1%, 72.0%, 52.0%, 44.0%. Gemma 3 27B without reasoning reaches 67.6%, 42.4% and 29.1%.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Gemma 4 E2B, E4B | 2026 | Vectors per layer, shared keys and values, sound | — |
| Gemma 4 12B | 2026 | No encoders for images and sound | — |
| Gemma 4 26B-A4B | 2026 | Mixture of 128 experts beside every network | — |
| Gemma 3 | 2025 | Separate values, all channels rotated, one head width, no experts | [Gemma](gemma.md) |
| Gemma 3n | 2025 | Four residual streams and sparse gates | [Gemma 3n](gemma-3n.md) |
| DiffusionGemma | 2026 | 26B-A4B trained further to fill blocks of 256 tokens at once | [LLaDA](llada.md) |

## Lineage

- **Predecessors:** [Gemma 3](gemma.md) (block, layer pattern), [Gemma 3n](gemma-3n.md) (vectors per
  layer, shared keys and values), [Switch Transformer](switch-transformer.md) and
  [Mixtral](mixtral.md) (experts), [ViT](vision-transformer.md) (images).
- **Successors:** DiffusionGemma.

## Strengths and weaknesses

### Strengths

- High quality for the size: 31B was the best open model without experts in the text ranking of
  Arena in June 2026, and E2B roughly matches Gemma 3 27B in the authors' tests.
- Small cache for long texts.
- A free license, and sizes for phones to servers.

### Weaknesses

- Each size has its own mix of parts: experts, vectors per layer, shared keys and values, encoders.
- The vectors per layer are a third to half of all parameters of E4B and E2B and only save memory if
  the software can keep them outside.
- The amount of training data and the training time are not published.

## SiNND

```sinnd
import std.nn

layer UnitRMS(x: [S..., D]; eps: float) -> (y: [S..., D]) {
    """RMS normalization without a learned scale."""
    y = x ./ sqrt(Mean(x .* x; axes=-1, keepdims=true) + eps)
}

layer PartialRotary(@dtype(:float32) positions: [N, T]; dim: int, rotated: int, theta: float)
    -> (cos_cache: [N, T, R], sin_cache: [N, T, R]) {
    """
    Rotary angles of a head with `dim` channels, of which only the fastest `rotated` ones turn. The
    others carry no position (p-RoPE).
    """
    let R = dim / 2
    (c, s) = RotaryCache(positions; dim, theta)
    turns = arange(R) .< rotated / 2
    cos_cache = Where(turns, c, 1.0)
    sin_cache = Where(turns, s, 0.0)
}

layer KeysValues(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; kv_heads: int,
                 head_dim: int, tied: bool, eps: float)
    -> (k: [N, T, kv_heads * head_dim], v: [N, T, kv_heads * head_dim]) {
    """
    Keys and values of every token, normalized per head: the keys with a learned scale and rotary
    positions, the values without either. If `tied`, the values are the projected keys.
    """
    k = Linear(x; out=kv_heads * head_dim, use_bias=false)
    k = Rearrange(k, [N, T, (kv_heads, head_dim)], [N, T, kv_heads, head_dim])
    if tied {
        v = k
    } else {
        v = Linear(x; out=kv_heads * head_dim, use_bias=false)
        v = Rearrange(v, [N, T, (kv_heads, head_dim)], [N, T, kv_heads, head_dim])
    }
    v = Rearrange(UnitRMS(v; eps), [N, T, kv_heads, head_dim], [N, T, (kv_heads, head_dim)])
    k = Rearrange(RMSNorm(k; eps), [N, T, kv_heads, head_dim], [N, T, (kv_heads, head_dim)])
    k = RotaryEmbedding(k, cos_cache, sin_cache; heads=kv_heads)
}

layer Attention(x: [N, T, D], k: [N, T, K], v: [N, T, K], cos_cache: [N, T, R],
                sin_cache: [N, T, R]; heads: int, kv_heads: int, head_dim: int, eps: float,
                window: int = nothing) -> (y: [N, T, D]) {
    """
    Causal attention to given keys and values, which can be those of an earlier layer. The scores
    are not divided by `√head_dim`, since queries and keys are normalized. Local layers see the
    last `window` tokens only.
    """
    q = Linear(x; out=heads * head_dim, use_bias=false)
    q = Rearrange(q, [N, T, (heads, head_dim)], [N, T, heads, head_dim])
    q = Rearrange(RMSNorm(q; eps), [N, T, heads, head_dim], [N, T, (heads, head_dim)])
    q = RotaryEmbedding(q, cos_cache, sin_cache; heads)
    a = ScaledDotProductAttention(q, k, v; heads, kv_heads, causal=true, scale=1.0, window)
    y = Linear(a; out=D, use_bias=false)
}

layer DenseNetwork(x: [N, T, D]; hidden: int, eps: float) -> (y: [N, T, D]) {
    """GeGLU network with the tanh form of GELU behind an RMS normalization."""
    y = GatedMLP(RMSNorm(x; eps); hidden, act=GELU(; approximate=:tanh))
}

layer SparseNetwork(x: [N, T, D]; hidden: int, experts: int, active: int, expert_hidden: int,
                    eps: float) -> (y: [N, T, D]) {
    """
    A dense GeGLU network plus the `active` most probable of the `experts` small ones, each branch
    with its own normalizations. The probabilities of the chosen experts are rescaled to the sum 1
    and multiplied by a learned scale per expert.
    """
    param router_scale: [D]
    param expert_scale: [experts]
    dense = RMSNorm(DenseNetwork(x; hidden, eps); eps)
    route = UnitRMS(x; eps) .* router_scale / sqrt(D)
    p = Softmax(Linear(route; out=experts, use_bias=false); axis=-1)
    (best, _) = TopK(p; k=active)
    p = Where(p .>= best[..., active - 1:active], p, 0.0)
    gates = p ./ Sum(p; axes=-1, keepdims=true) .* expert_scale
    h = RMSNorm(x; eps)
    mixed = zeros_like(x)
    # every expert runs; a zero gate drops its output
    for i in 0:experts {
        mixed = mixed + gates[..., i:i + 1] .* GatedMLP(h; hidden=expert_hidden,
                                                        act=GELU(; approximate=:tanh))
    }
    y = dense + RMSNorm(mixed; eps)
}

layer DecoderBlock(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R],
                   extra: [N, T, L, P] = nothing, k: [N, T, K] = nothing, v: [N, T, K] = nothing;
                   index: int, heads: int, kv_heads: int, head_dim: int, tied: bool, network: layer,
                   eps: float, window: int = nothing)
    -> (y: [N, T, D], keys: [N, T, kv_heads * head_dim], values: [N, T, kv_heads * head_dim]) {
    """
    Attention, then `network`; inputs and outputs of both are RMS-normalized. The small models add
    a gated projection of the token's vector for this layer, `extra[:, :, index]`. `scale` keeps the
    outputs in the range of 16-bit numbers. `keys` and `values` are those that the attention used:
    its own ones, unless `k` and `v` are given.
    """
    param scale: [1]
    a = RMSNorm(x; eps)
    if isnothing(k) {
        (keys, values) = KeysValues(a, cos_cache, sin_cache; kv_heads, head_dim, tied, eps)
    } else {
        keys = k
        values = v
    }
    a = Attention(a, keys, values, cos_cache, sin_cache; heads, kv_heads, head_dim, eps, window)
    h = x + RMSNorm(a; eps)
    h = h + RMSNorm(network(h); eps)
    if !isnothing(extra) {
        gate = GELU(Linear(h; out=P, use_bias=false); approximate=:tanh)
        h = h + RMSNorm(Linear(gate .* extra[:, :, index, :]; out=D, use_bias=false); eps)
    }
    y = h .* scale
}

layer PerLayerInputs(x: [N, T, D], @dtype(:int64) ids: [N, T]; vocab: int, layers: int, width: int,
                     eps: float) -> (y: [N, T, layers, width]) {
    """
    A small vector per token for every layer: the mean of a second token table and of a projection
    of the scaled token embedding `x`, times √2.
    """
    param table: [vocab, layers * width]
    own = Gather(table, ids) * sqrt(width)
    context = Linear(x; out=layers * width, use_bias=false) / sqrt(D)
    context = Rearrange(context, [N, T, (layers, width)], [N, T, layers, width])

    y = (RMSNorm(context; eps) + Rearrange(own, [N, T, (layers, width)], [N, T, layers, width])) / sqrt(2.0)
}

layer Decoder(x: [N, T, D], extra: [N, T, L, P] = nothing; layers: int, heads: int, kv_heads: int,
              head_dim: int, global_kv_heads: int, global_head_dim: int, window: int, period: int,
              eps: float, tied: bool, network: layer, own: int = layers,
              shared_network: layer = nothing) -> (y: [N, T, D]) {
    """
    Blocks over the scaled token embeddings `x` and the final normalization. Every `period`-th
    layer is global, the others are local. The layers from `own` on use the keys and values of the
    last earlier layer of their kind.
    """
    positions = Expand(arange(T, step=1.0), [N, T])
    (cos_local, sin_local) = RotaryCache(positions; dim=head_dim)
    (cos_global, sin_global) = PartialRotary(positions; dim=global_head_dim,
                                             rotated=global_head_dim ÷ 4, theta=1000000.0)
    h = x
    (keys, values) = for i in 0:own {
        if (i + 1) % period == 0 {
            (h, k, v) = DecoderBlock(h, cos_global, sin_global, extra; index=i, heads,
                                     kv_heads=global_kv_heads, head_dim=global_head_dim, tied, network, eps)
        } else {
            (h, k, v) = DecoderBlock(h, cos_local, sin_local, extra; index=i, heads, kv_heads,
                                     head_dim, tied=false, network, eps, window)
        }
        yield (k, v)
    }
    for i in own:layers {
        if (i + 1) % period == 0 {
            (h, _, _) = DecoderBlock(h, cos_global, sin_global, extra, keys[own - 1],
                                     values[own - 1]; index=i, heads, kv_heads=global_kv_heads, head_dim=global_head_dim,
                                     tied, network=shared_network, eps)
        } else {
            (h, _, _) = DecoderBlock(h, cos_local, sin_local, extra, keys[own - 2], values[own - 2];
                                     index=i, heads, kv_heads, head_dim, tied=false, network=shared_network, eps, window)
        }
    }
    y = RMSNorm(h; eps)
}

layer Sample(logits: [N, V]; temperature: float, top_p: float, top_k: int) -> (token: [N]) {
    """
    Draws one of the `top_k` most probable tokens, but only while the more probable ones have a
    total probability of at most `top_p` (`Sampler` of the official code).
    """
    (probs, order) = TopK(Softmax(logits / temperature; axis=-1); k=top_k)
    before = CumSum(probs; axis=-1) - probs
    noise = -log(-log(random_uniform_like(probs, low=1.2e-38)))         # Gumbel noise
    choice = ArgMax(Where(before .> top_p, -inf, log(probs)) + noise; axis=-1, keepdims=true)
    token = Squeeze(GatherElements(order, choice; axis=-1), axis=-1)
}

model Gemma4(@dtype(:int64) ids: [N, T]; vocab: int = 262144, dim: int = 5376, layers: int = 60,
             heads: int = 32, kv_heads: int = 16, head_dim: int = 256, global_kv_heads: int = 4,
             global_head_dim: int = 512, hidden: int = 21504, window: int = 1024, period: int = 6,
             eps: float = 1e-6, softcap: float = 30.0) -> (logits: [N, T, vocab]) {
    """
    The language model of Gemma 4 31B. `logits[:, t]` scores the token after `ids[:, t]`. The output
    layer is the token table.
    """
    param words: [vocab, dim]
    y = Decoder(Gather(words, ids) * sqrt(dim); layers, heads, kv_heads, head_dim, global_kv_heads,
                global_head_dim, window, period, eps, tied=true,
                network=DenseNetwork(; hidden, eps))
    logits = softcap * tanh(y * words' / softcap)
}

model Gemma4MoE(@dtype(:int64) ids: [N, T]; vocab: int = 262144, dim: int = 2816, layers: int = 30,
                heads: int = 16, kv_heads: int = 8, head_dim: int = 256, global_kv_heads: int = 2,
                global_head_dim: int = 512, hidden: int = 2112, expert_hidden: int = 704,
                experts: int = 128, active: int = 8, window: int = 1024, period: int = 6,
                eps: float = 1e-6, softcap: float = 30.0) -> (logits: [N, T, vocab]) {
    """The language model of Gemma 4 26B-A4B with a mixture of experts beside every network."""
    param words: [vocab, dim]
    y = Decoder(Gather(words, ids) * sqrt(dim); layers, heads, kv_heads, head_dim, global_kv_heads,
                global_head_dim, window, period, eps, tied=true,
                network=SparseNetwork(; hidden, experts, active, expert_hidden, eps))
    logits = softcap * tanh(y * words' / softcap)
}

model Gemma4Edge(@dtype(:int64) ids: [N, T]; vocab: int = 262144, dim: int = 2560, layers: int = 42,
                 heads: int = 8, kv_heads: int = 2, head_dim: int = 256, global_kv_heads: int = 2,
                 global_head_dim: int = 512, hidden: int = 10240, shared_hidden: int = 10240,
                 own: int = 24, extra: int = 256, window: int = 512, period: int = 6,
                 eps: float = 1e-6, softcap: float = 30.0) -> (logits: [N, T, vocab]) {
    """
    The language model of Gemma 4 E4B: vectors per layer, and only the first `own` layers compute
    keys and values.
    """
    param words: [vocab, dim]
    x = Gather(words, ids) * sqrt(dim)
    small = PerLayerInputs(x, ids; vocab, layers, width=extra, eps)
    y = Decoder(x, small; layers, heads, kv_heads, head_dim, global_kv_heads, global_head_dim,
                window, period, eps, own, tied=false, network=DenseNetwork(; hidden, eps),
                shared_network=DenseNetwork(; hidden=shared_hidden, eps))
    logits = softcap * tanh(y * words' / softcap)
}

model Gemma4EdgeGenerate(@dtype(:int64) prompt: [N, P]; vocab: int = 262144, dim: int = 2560,
                         layers: int = 42, heads: int = 8, kv_heads: int = 2, head_dim: int = 256,
                         global_kv_heads: int = 2, global_head_dim: int = 512, hidden: int = 10240,
                         shared_hidden: int = 10240, own: int = 24, extra: int = 256,
                         window: int = 512, period: int = 6, eps: float = 1e-6,
                         softcap: float = 30.0, max_new: int = 128, temperature: float = 1.0,
                         top_p: float = 0.95, top_k: int = 64, eos: int = 1)
    -> (output: [N, P + max_new]) {
    """
    Gemma 4 E4B continues every prompt until <eos> or by `max_new` tokens with the released sampling
    settings. The prompts of a batch have the same length.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, heads, kv_heads, head_dim, global_kv_heads, global_head_dim,
                          window, period, eps, own, tied=false, network=DenseNetwork(; hidden, eps),
                          shared_network=DenseNetwork(; hidden=shared_hidden, eps))
    let small_vectors = PerLayerInputs(; vocab, layers, width=extra, eps)
    tokens = Concat(prompt, Expand(arange(eos + 1, start=eos), [N, max_new]); axis=1)
    ended = full([N], false)
    step = arange(P + 1, start=P)
    while !All(ended), max=max_new {
        # the causal decoder reads the whole text again instead of keeping its keys and values
        x = Gather(words, tokens) * sqrt(dim)
        y = Gather(decoder(x, small_vectors(x, tokens)), step[0] - 1; axis=1)
        logits = softcap * tanh(y * words' / softcap)
        token = Where(ended, eos, Sample(logits; temperature, top_p, top_k))
        tokens = Where(arange(P + max_new) .== step, Unsqueeze(token, axis=1), tokens)
        ended = ended .| (token .== eos)
        step = step + 1
    }
    output = tokens
}
```

- **Fidelity:** faithful: the language models of 31B, 26B-A4B and E4B with 30,697,345,340,
  25,233,141,790 and 7,463,013,418 parameters. 12B is the graph of `Gemma4` with the values of the
  table. E2B is `Gemma4Edge` with the values of the table, `shared_hidden=12288`, `own=15` and
  `period=5`, 4,628,569,379 parameters. The checkpoints of E2B and E4B also store keys and values of
  the upper layers that no program uses. The generation reads the whole text again in every step
  instead of keeping keys and values, which gives the same result. Left out: images, sound, the
  drafting model and the tokenizer.
- **Std ops:** `sqrt`, `Mean`, `RotaryCache`, `arange`, `Where`, `Linear`, `Rearrange`, `RMSNorm`,
  `RotaryEmbedding`, `ScaledDotProductAttention`, `GatedMLP`, `GELU`, `Softmax`, `TopK`, `Sum`,
  `zeros_like`, `Gather`, `Expand`, `CumSum`, `log`, `random_uniform_like`, `ArgMax`, `Squeeze`,
  `GatherElements`, `tanh`, `Concat`, `full`, `All`, `Unsqueeze`.
- **Local layers:** `UnitRMS` (std `RMSNorm` always has a scale), `PartialRotary` (the turning
  channels have the frequencies of the whole head), `KeysValues` and `Attention` (keys and values of
  an earlier layer), `DenseNetwork`, `SparseNetwork` (std `MixtureOfExperts` has no scale per expert
  and gives router and experts the same input), `DecoderBlock`, `PerLayerInputs`, `Decoder`,
  `Sample`.
- **ONNX:** all four models export with `sinnd-onnx` (3,522, 33,302, 2,655 and 23 nodes; the
  generation is a `Loop`). All experts compute all tokens and the unused outputs are multiplied by
  zero, so that the export saves no computation. The weights exceed the 2 GiB of a protobuf file:
  use `--external-data` or `--weights inputs`. onnxruntime 1.32 has no opset 22 kernel for the
  random numbers, so export the generation with `--opset 21` to run it there. With the released weights of E2B the logits agree with
  `transformers` within 2e-3 on values up to 30 for a text of 640 tokens, longer than the window,
  and within 3e-5 for one of 22, and a generated text is equal. Small models of all three kinds with
  random weights agree within 4e-5 on values up to 29 for texts of up to 40 tokens, longer than
  their windows, and with equal random numbers 8 generated texts are equal to those of a
  transcription of the official sampler of Gemma.

## References

- **Paper:** Gemma Team, Sherif El Abd, Vaibhav Aggarwal, Robin Algayres, Alek Andreev, et al.,
  "Gemma 4 Technical Report", 2026. <https://arxiv.org/abs/2607.02770>
- **Announcement:** "Gemma 4: Our most capable open models to date", 2026.
  <https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/>
- **Code:** <https://github.com/google-deepmind/gemma>
- **Reference implementation:** `Gemma4ForCausalLM` in Hugging Face `transformers`; weights:
  <https://huggingface.co/google/gemma-4-31B>, <https://huggingface.co/google/gemma-4-26B-A4B> and
  <https://huggingface.co/google/gemma-4-E4B>
- **Further reading:** Ali Kayyam, Anusha Madan Gopal, M Anthony Lewis, "Do Transformers Need Three
  Projections? Systematic Study of QKV Variants", 2026 <https://arxiv.org/abs/2606.04032>;
  "DiffusionGemma Technical Report", 2026 <https://arxiv.org/abs/2608.00146>
