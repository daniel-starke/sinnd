---
name: Gemma 3n
aliases: [Gemma 3n E2B, Gemma 3n E4B]
authors: [Gemma Team]
organization: [Google DeepMind]
published: 2025-05-20
field: language
fields: [multimodal, speech]
tags: [transformer, decoder-only, autoregressive, on-device, nested-models, per-layer-embeddings, altup, laurel, activation-sparsity, shared-key-values, sliding-window-attention, grouped-query-attention, qk-norm, rmsnorm, geglu, rotary, soft-capping, tied-embeddings, multimodal, open-weights]
parameters:
  Gemma 3n E2B: 5.44B
  Gemma 3n E4B: 7.85B
  Gemma 3n E4B language model: 6.84B
license: Gemma Terms of Use
sinnd: faithful
---

# Gemma 3n

Google's open model for phones, tablets and laptops. It has two sizes, one nested in the other, and
a third of the larger language model is a table that can stay outside the fast memory, so that
models with 5 and 8 billion parameters need the memory of ones with 2 and 4 billion.

## Purpose and applications

The models are meant for devices with little memory: the authors state 2 GB for E2B and 3 GB for
E4B, where the E stands for *effective* parameters. They read text, images, sound and video and
write text.

Applications are assistants without a network connection, speech recognition and translation of
speech, and questions about images. The weights are published as base and as chat models and can be
fine-tuned.

## Key innovations

Most parts were published before by Google researchers; Gemma 3n is the first open language model
that combines them.

- **Embeddings per layer**: beside the usual token table, a second one holds 256 numbers per token
  for every layer. It has 2.35 billion parameters in E4B, but each token needs only one row, which
  can be read from slower memory.
- **Nested models** (MatFormer): the feed-forward networks of E4B contain narrower ones, with which
  E2B was trained at the same time. Sizes in between are made by choosing the width for each layer
  and by leaving out layers.
- **Shared keys and values**: the upper layers have no keys and values of their own and use those of
  the last lower layers. According to the announcement the prompt is processed twice as fast as by
  Gemma 3 4B.
- **AltUp**: four versions of the residual stream, of which attention and network compute only one;
  small matrices update the others.

## Architecture

The reference variant is the language model of E4B. The table shows the shapes for one text.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids | `[N, T]` |
| Embedding | token table times √2048 | `[N, T, 2048]` |
| Vectors per layer | second token table plus a projection of the embedding | `[N, T, 35, 256]` |
| Four states | the embedding and three projections of it with the same magnitude | `[4, N, T, 2048]` |
| Block x35 | prediction of the four states, attention and network on the first, correction of all, vector of the layer added to the last three | `[4, N, T, 2048]` |
| Output | three projections, mean of the four states, RMSNorm, product with the transposed token table, `30 · tanh(z / 30)` | `[N, T, 262400]` |
| Generation | draw from the 64 most probable tokens within a total probability of 0.95, append, repeat | `[N, P + max_new]` |

In a block, a 4 x 4 matrix that depends on the token first predicts the change of all states. The
first state then passes attention and a GeGLU network as in [Gemma 3](gemma.md), with normalizations
before and after each. A second residual path of rank 64 (LAuReL) runs beside the attention, and the
two are added and divided by √2. The difference between the result and the prediction corrects all
four states with one weight for each. Finally the first state, reduced to 256 numbers and passed
through GELU, is multiplied by the vector of the layer, and the projected product is added to the
other three states.

Attention has 8 query heads and 2 key and value heads of width 256. Queries and keys are normalized
with learned scales, values without one, and the scores are not divided by the root of the width.
Four of five layers see 512 tokens and have rotary base 10,000; every fifth sees the whole text with
base 1,000,000. In the first ten layers the inputs of the GELU are lowered by a threshold and cut at
0: only inputs 1.645 standard deviations above the mean stay active, about 5% for normally
distributed ones.

| Language model | Blocks | With own keys and values | GeGLU width | Parameters in use | of these: table per layer |
|---|:--:|:--:|:--:|:--:|:--:|
| E2B | 30 | 20 | 8,192 | 4.44B | 2.01B |
| E4B | 35 | 20 | 16,384 | 6.84B | 2.35B |

Images pass a MobileNet-V5 with 299 million parameters, which gives 256 vectors per image. Sound
passes an encoder based on the Universal Speech Model with 685 million parameters, which gives a
vector for every 160 ms.

## Features

- Context of 32,000 tokens for input and output together.
- Images of 256, 512 or 768 pixels per side, sound from one channel.
- Text in 140 languages, multimodal input in 35.
- The parts for images and sound need not be loaded for text.
- MatFormer Lab, a published tool, cuts models between the two sizes.

## Compute and data

- **Training data:** about 11 trillion tokens of web text in more than 140 languages, code,
  mathematics, images and sound, up to June 2024.
- **Training cost:** not reported; the hardware was TPUv4p, TPUv5p and TPUv5e.
- **Results** (chat models E2B and E4B): MMLU 60.1% and 64.9%, MMLU-Pro 40.5% and 50.6%, HumanEval
  66.5% and 75.0%, MGSM 53.1% and 60.7%. E4B is the first model with fewer than 10 billion
  parameters above 1300 points in LMArena according to its authors.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Gemma 3n E2B | 2025 | 30 blocks and half the width of the feed-forward network | — |
| Gemma 3 | 2025 | One residual stream, no vectors per layer, five local layers for each global one | [Gemma](gemma.md) |
| Gemma 4 E2B and E4B | 2026 | Keep the vectors per layer and the shared keys and values, but not AltUp, LAuReL and the sparse gates | [Gemma 4](gemma-4.md) |

## Lineage

- **Predecessors:** [Gemma 3](gemma.md) (block, tokenizer), MatFormer (nested networks), AltUp
  (alternating updates), LAuReL (residual path of low rank), [Longformer](longformer.md) and
  [Mistral 7B](mistral.md) (attention window).
- **Successors:** [Gemma 4](gemma-4.md).

## Strengths and weaknesses

### Strengths

- High quality for the memory it needs.
- One training run gives two models and many sizes in between.
- Text, images and sound in one small model.

### Weaknesses

- The savings need special software; run in the plain way, all 5 or 8 billion parameters are loaded.
- The structure is complicated: four states, two token tables and three kinds of residual paths.
- There is no technical report. The structure is known from the documentation and the published code
  only.
- The license restricts the use.

## SiNND

```sinnd
import std.nn

layer UnitRMS(x: [S..., D]; eps: float) -> (y: [S..., D]) {
    """RMS normalization without a learned scale."""
    y = x ./ sqrt(Mean(x .* x; axes=-1, keepdims=true) + eps)
}

layer KeysValues(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; kv_heads: int,
                 head_dim: int, eps: float)
    -> (k: [N, T, kv_heads * head_dim], v: [N, T, kv_heads * head_dim]) {
    """
    Keys and values of every token, normalized per head: the keys with a learned scale and rotary
    positions, the values without either.
    """
    k = Linear(x; out=kv_heads * head_dim, use_bias=false)
    k = Rearrange(k, [N, T, (kv_heads, head_dim)], [N, T, kv_heads, head_dim])
    v = Linear(x; out=kv_heads * head_dim, use_bias=false)
    v = Rearrange(v, [N, T, (kv_heads, head_dim)], [N, T, kv_heads, head_dim])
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

layer SparseGate(x: [S..., H]) -> (y: [S..., H]) {
    """
    Subtracts a threshold from the inputs of the gate and sets the rest to 0. The threshold is
    1.645 standard deviations above their mean, which 5% of normally distributed values exceed.
    """
    mean = Mean(x; axes=-1, keepdims=true)
    deviation = sqrt(Mean((x .- mean) .* (x .- mean); axes=-1, keepdims=true))
    y = ReLU(x .- (mean + 1.6448536269514722 * deviation))
}

layer FeedForward(x: [N, T, D]; hidden: int, sparse: bool) -> (y: [N, T, D]) {
    """GeGLU network with the tanh form of GELU; `sparse` layers silence about 95% of the gates."""
    gate = Linear(x; out=hidden, use_bias=false)
    if sparse {
        gate = SparseGate(gate)
    }
    value = Linear(x; out=hidden, use_bias=false)
    y = Linear(GELU(gate; approximate=:tanh) .* value; out=D, use_bias=false)
}

layer Router(x: [N, T, D]; states: int, eps: float) -> (y: [N, T, states]) {
    """Weights between -1 and 1 for the mixing of the AltUp states."""
    y = tanh(Linear(RMSNorm(x; eps) / D; out=states, use_bias=false))
}

layer DecoderBlock(states: [M, N, T, D], extra: [N, T, P], cos_cache: [N, T, R],
                   sin_cache: [N, T, R], k: [N, T, K] = nothing, v: [N, T, K] = nothing; heads: int,
                   kv_heads: int, head_dim: int, hidden: int, sparse: bool, eps: float,
                   rank: int = 64, window: int = nothing)
    -> (y: [M, N, T, D], keys: [N, T, kv_heads * head_dim], values: [N, T, kv_heads * head_dim]) {
    """
    Alternating updates (AltUp): a small matrix predicts the next value of all `M` states, but
    attention and network compute only the first one. How far it differs from its prediction
    corrects the other states, too. Beside the attention runs a residual path of low rank
    (LAuReL). At the end the vector `extra` of this layer enters the other states. `keys` and
    `values` are those that the attention used: its own ones, unless `k` and `v` are given.
    """
    param output_scale: [D]
    let router = Router(; states=M, eps)
    mix = Reshape(Linear(router(states[0]); out=M * M, use_bias=false), [N, T, M, M])'
    change = Rearrange(states, [M, N, T, D], [N, T, D, M]) * mix
    predicted = states + Rearrange(change, [N, T, D, M], [M, N, T, D])

    x = RMSNorm(predicted[0]; eps)
    low_rank = Linear(Linear(x; out=rank, use_bias=false); out=D, use_bias=false)
    laurel = x + RMSNorm(low_rank; eps)
    if isnothing(k) {
        (keys, values) = KeysValues(x, cos_cache, sin_cache; kv_heads, head_dim, eps)
    } else {
        keys = k
        values = v
    }
    a = Attention(x, keys, values, cos_cache, sin_cache; heads, kv_heads, head_dim, eps, window)
    h = (predicted[0] + RMSNorm(a; eps) + laurel) / sqrt(2.0)
    h = h + RMSNorm(FeedForward(RMSNorm(h; eps); hidden, sparse); eps)

    weights = Rearrange(Linear(router(h); out=M, use_bias=false) + 1.0, [N, T, M], [M, N, T])
    corrected = predicted + Unsqueeze(weights, axis=-1) .* (h - predicted[0])
    gate = GELU(Linear(corrected[0] .* output_scale; out=P, use_bias=false); approximate=:tanh)
    e = RMSNorm(Linear(gate .* extra; out=D, use_bias=false); eps)
    y = Concat(corrected[0:1], corrected[1:M] .+ e; axis=0)
}

layer PerLayerInputs(x: [N, T, D], @dtype(:int64) ids: [N, T]; vocab: int, layers: int, width: int,
                     eps: float) -> (y: [N, T, layers, width]) {
    """
    A small vector per token for every layer: the mean of a second token table and of a projection
    of the scaled token embedding `x`, times √2. Ids behind this
    table, which stand for images and sound, use its entry 0.
    """
    param table: [vocab, layers * width]
    own = Gather(table, Where(ids .< vocab, ids, 0)) * sqrt(width)
    context = Linear(x; out=layers * width, use_bias=false) / sqrt(D)
    context = Rearrange(context, [N, T, (layers, width)], [N, T, layers, width])

    y = (RMSNorm(context; eps) + Rearrange(own, [N, T, (layers, width)], [N, T, layers, width])) / sqrt(2.0)
}

layer MatchMagnitude(x: [N, T, D], target: [N, T, D]) -> (y: [N, T, D]) {
    """Scales every vector of `x` to the root mean square of the one in `target`."""

    y = x .* sqrt(Mean(target .* target; axes=-1, keepdims=true)) ./ sqrt(max(Mean(x .* x; axes=-1, keepdims=true), 1e-5))
}

layer Decoder(x: [N, T, D], extra: [N, T, L, P]; layers: int, own: int, heads: int, kv_heads: int,
              head_dim: int, hidden: int, sparse: int, window: int, period: int, eps: float)
    -> (y: [N, T, D]) {
    """
    Four AltUp states are made from the scaled token embeddings `x`, pass the blocks and are
    averaged. Every `period`-th layer is global, the others are local. The layers from `own` on
    use the keys and values of the last earlier layer of their kind.
    """
    positions = Expand(arange(T, step=1.0), [N, T])
    (cos_global, sin_global) = RotaryCache(positions; dim=head_dim, theta=1000000.0)
    (cos_local, sin_local) = RotaryCache(positions; dim=head_dim)
    others = for i in 1:4 {
        yield MatchMagnitude(Linear(x; out=D, use_bias=false), x)
    }
    h = Stack(x, others...; axis=0)
    (keys, values) = for i in 0:own {
        if (i + 1) % period == 0 {
            (h, k, v) = DecoderBlock(h, extra[:, :, i, :], cos_global, sin_global; heads, kv_heads,
                                     head_dim, hidden, sparse=i < sparse, eps)
        } else {
            (h, k, v) = DecoderBlock(h, extra[:, :, i, :], cos_local, sin_local; heads, kv_heads,
                                     head_dim, hidden, sparse=i < sparse, eps, window)
        }
        yield (k, v)
    }
    for i in own:layers {
        if (i + 1) % period == 0 {
            (h, _, _) = DecoderBlock(h, extra[:, :, i, :], cos_global, sin_global, keys[own - 1],
                                     values[own - 1]; heads, kv_heads, head_dim, hidden, sparse=i < sparse, eps)
        } else {
            (h, _, _) = DecoderBlock(h, extra[:, :, i, :], cos_local, sin_local, keys[own - 2],
                                     values[own - 2]; heads, kv_heads, head_dim, hidden, sparse=i < sparse, eps, window)
        }
    }
    ends = for i in 1:4 {
        yield MatchMagnitude(Linear(h[i]; out=D, use_bias=false), h[0])
    }
    y = RMSNorm(Mean(Stack(h[0], ends...; axis=0); axes=0); eps)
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

model Gemma3n(@dtype(:int64) ids: [N, T]; vocab: int = 262400, layer_vocab: int = 262144,
              dim: int = 2048, layers: int = 35, own: int = 20, heads: int = 8, kv_heads: int = 2,
              head_dim: int = 256, hidden: int = 16384, sparse: int = 10, extra: int = 256,
              window: int = 512, period: int = 5, eps: float = 1e-6, softcap: float = 30.0)
    -> (logits: [N, T, vocab]) {
    """
    The language model of Gemma 3n E4B. `logits[:, t]` scores the token after `ids[:, t]`. The
    output layer is the token table.
    """
    param words: [vocab, dim]
    x = Gather(words, ids) * sqrt(dim)
    small = PerLayerInputs(x, ids; vocab=layer_vocab, layers, width=extra, eps)
    y = Decoder(x, small; layers, own, heads, kv_heads, head_dim, hidden, sparse, window, period,
                eps)
    logits = softcap * tanh(y * words' / softcap)
}

model Gemma3nGenerate(@dtype(:int64) prompt: [N, P]; vocab: int = 262400, layer_vocab: int = 262144,
                      dim: int = 2048, layers: int = 35, own: int = 20, heads: int = 8,
                      kv_heads: int = 2, head_dim: int = 256, hidden: int = 16384, sparse: int = 10,
                      extra: int = 256, window: int = 512, period: int = 5, eps: float = 1e-6,
                      softcap: float = 30.0, max_new: int = 128, temperature: float = 1.0,
                      top_p: float = 0.95, top_k: int = 64, eos: int = 1)
    -> (output: [N, P + max_new]) {
    """
    Continues every prompt until <eos> or by `max_new` tokens with the released sampling settings.
    The prompts of a batch have the same length.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, own, heads, kv_heads, head_dim, hidden, sparse, window, period,
                          eps)
    let small_vectors = PerLayerInputs(; vocab=layer_vocab, layers, width=extra, eps)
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

- **Fidelity:** faithful: the language model of E4B with 6,835,235,568 parameters. The released
  checkpoint has 31,461,120 more, keys and values of the upper 15 layers that no program uses. E2B
  sets `layers=30` and `hidden=8192` and has 4,435,182,688 parameters. The output layer is the token
  table. `Gemma3nGenerate` reads the whole text again in every step instead of keeping keys and
  values, which gives the same result. Left out: the encoders for images and sound and the
  tokenizer.
- **Std ops:** `sqrt`, `Mean`, `Linear`, `Rearrange`, `RMSNorm`, `RotaryEmbedding`,
  `ScaledDotProductAttention`, `ReLU`, `GELU`, `tanh`, `Reshape`, `Unsqueeze`, `Concat`, `Gather`,
  `Where`, `max`, `Expand`, `arange`, `RotaryCache`, `Stack`, `TopK`, `Softmax`, `CumSum`, `log`,
  `random_uniform_like`, `ArgMax`, `Squeeze`, `GatherElements`, `full`, `All`.
- **Local layers:** `UnitRMS` (std `RMSNorm` always has a scale), `KeysValues` and `Attention` (keys
  and values of an earlier layer), `SparseGate`, `FeedForward`, `Router`, `DecoderBlock`,
  `PerLayerInputs`, `MatchMagnitude`, `Decoder`, `Sample`.
- **ONNX:** both models export with `sinnd-onnx` (3,804 and 23 nodes; the generation is a `Loop`).
  The weights exceed the 2 GiB of a protobuf file: use `--external-data` or `--weights inputs`.
  onnxruntime 1.32 has no opset 22 kernel for the random numbers, so export the generation with
  `--opset 21` to run it there. A small model with
  ten layers, five of them with shared keys and values, and random weights agrees with
  `transformers` within 2e-4 on values up to 24 for texts of up to 40 tokens, longer than its
  window. With equal random numbers 8 generated texts are equal to those of a transcription of the
  official sampler of Gemma. The released weights were not run.

## References

- **Announcement (original publication):** Google, "Announcing Gemma 3n preview: powerful,
  efficient, mobile-first AI", 2025. <https://developers.googleblog.com/en/introducing-gemma-3n/>
- **Documentation:** <https://ai.google.dev/gemma/docs/gemma-3n> and model card
  <https://ai.google.dev/gemma/docs/gemma-3n/model_card>
- **Code:** <https://github.com/google-deepmind/gemma>
- **Reference implementation:** `Gemma3nForCausalLM` in Hugging Face `transformers`; weights:
  <https://huggingface.co/google/gemma-3n-E4B>
- **Further reading:** "Introducing Gemma 3n: The developer guide", 2025
  <https://developers.googleblog.com/en/introducing-gemma-3n-developer-guide/>; Devvrit et al.,
  "MatFormer: Nested Transformer for Elastic Inference", 2023 <https://arxiv.org/abs/2310.07707>;
  "Alternating Updates for Efficient Transformers", 2023 <https://arxiv.org/abs/2301.13310>;
  "LAuReL: Learned Augmented Residual Layer", 2024 <https://arxiv.org/abs/2411.07501>
