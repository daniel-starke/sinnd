---
name: Llama 4
aliases: [Llama 4 Scout, Llama 4 Maverick]
authors: [Meta AI]
organization: [Meta]
published: 2025-04-05
field: language
fields: [multimodal]
tags: [transformer, decoder-only, autoregressive, mixture-of-experts, moe, shared-expert, early-fusion, vision-language, grouped-query-attention, rotary, nope, chunked-attention, qk-norm, rmsnorm, swiglu, long-context, open-weights]
parameters:
  Llama 4 Scout: 109B / 17B
  Llama 4 Maverick: 402B / 17B
license: Llama 4 Community License
sinnd: faithful
---

# Llama 4

The first [LLaMA](llama.md) models with a mixture of experts and with images as input. Image patches
and text run through the same decoder, and every fourth layer has no positions at all, which is
meant to help with very long texts.

## Purpose and applications

Earlier models of the family were dense, and versions that read images were added later. Llama 4 is
trained on text and images from the start. The mixture of experts keeps the computation at 17
billion active parameters while the size grows to 109 and 402 billion.

The models are used for chats, for questions about images and for long documents. Scout is meant to
run on a single H100 GPU with 4-bit weights, Maverick on one server with several of them.

## Key innovations

- **Layers without positions between rotary ones** (iRoPE): three layers with rotary positions look
  at chunks of 8,192 tokens, the fourth at the whole text without any position. Far behind the start
  of a text its scores are enlarged step by step to keep the softmax sharp.
- **Early fusion**: the vectors of an image take the place of tokens in the text, and the whole
  decoder is trained with both.

The sigmoid of the router scales the input of the chosen expert instead of its output, unlike in
other mixtures of experts.

## Architecture

A block adds grouped-query attention and a network, each after an RMSNorm, without biases. In Scout
every block has a shared expert and 16 routed ones, of which each token uses the best; in Maverick,
with 128 routed experts, this holds for every other block, and the rest have a SwiGLU network of
width 16,384. In the layers with positions, Scout divides every query and key by its root mean
square.

Images are cut into tiles of 336 x 336 pixels. A vision Transformer reads patches of 14 x 14 pixels;
groups of 2 x 2 patches are joined, and a small network and a linear layer map them to the width of
the decoder. Reference variant: Llama 4 Scout.

| Stage | Operation | Output shape |
|---|---|---|
| Image tiles | `M` tiles | `[M, 3, 336, 336]` |
| Vision patches | convolution, class token, learned positions, LayerNorm | `[M, 577, 1408]` |
| Vision block x34 | LayerNorm, attention with 16 heads and rotary positions by row and column, residual sum; LayerNorm, network 1408 → 5632 → 1408 with GELU, residual sum | `[M, 577, 1408]` |
| Joined patches | LayerNorm, 2 x 2 patches → one vector, two linear layers with GELU | `[M, 144, 4096]` |
| Embedding | token table, or linear layer of the image vectors at the places of `<|patch|>` | `[N, T, 5120]` |
| Block x48 | RMSNorm, causal attention, 40 query heads and 8 key and value heads of width 128, residual sum | `[N, T, 5120]` |
| | RMSNorm, shared expert plus 1 of 16 experts 5120 → 8192 → 5120, residual sum | `[N, T, 5120]` |
| Output | RMSNorm, linear layer | `[N, T, 202048]` |
| Generation | draw from the most probable tokens with a total probability of 0.9, append, repeat | `[N, P + max_new]` |

In Scout, rotary channels with a period of more than 8,192 tokens turn 16 times slower.

## Features

- Announced context of 10 million tokens for Scout and 1 million for Maverick; both were trained
  with up to 256,000.
- Text and several images as input, text as output; tested with up to five images.
- 12 supported languages, trained on 200.
- Maverick is also published with 8-bit numbers.
- The license allows commercial use with conditions and is not an open-source license.

## Compute and data

- **Training data:** about 40 (Scout) and 22 trillion tokens (Maverick) of text and images, public,
  licensed and from Meta's services.
- **Training cost:** 5.0 and 2.38 million H100 hours.
- **Results:** base models Scout and Maverick on MMLU 79.6% and 85.5%, MMLU-Pro 58.2% and 62.9%;
  Llama 3.1 405B has 85.2% and 61.6%. Chat models on GPQA Diamond 57.2% and 69.8%, MMMU 69.4% and
  73.4%.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Llama 4 Maverick | 2025 | 128 experts in every other block, no QK-norm, plain rotary angles | — |
| Llama 4 Behemoth | 2025 | Announced with nearly two trillion parameters, 288 billion active, as teacher of Maverick; not released | — |

## Lineage

- **Predecessors:** [LLaMA](llama.md) (block), [Switch Transformer](switch-transformer.md) (one
  expert per token), [DeepSeek-V3](deepseek-v3.md) (shared expert), [Chameleon](chameleon.md) (early
  fusion), [ViT](vision-transformer.md) (image encoder).

## Strengths and weaknesses

### Strengths

- Low computation for the size, with 17 billion active parameters.
- One model for text and images.
- Scout runs on a single GPU with 80 GB when its weights are reduced to 4 bits.

### Weaknesses

- Qwen3-235B-A22B beats the larger Maverick on most benchmarks of the [Qwen3](qwen3.md) report.
- The score of 1417 in the LMArena that Meta announced belongs to an experimental chat version of
  Maverick.
- The texts in training had at most 256,000 tokens, far fewer than the announced context.
- There is no detailed paper; code and announcement are the main sources.

## SiNND

```sinnd
import std.nn

layer VisionEncoder(pixels: [M, 3, 336, 336]; dim: int = 1408, layers: int = 34, heads: int = 16,
                    hidden: int = 5632, out: int = 4096) -> (y: [M, 144, out]) {
    """
    Turns every tile of 336 x 336 pixels into 144 vectors: a Transformer over patches of 14 x 14
    pixels and a class token, whose output is dropped, then an MLP over groups of 2 x 2 patches
    (pixel shuffle). Half of the channels of a head are rotated by the column and half by the row.
    """
    param class_token: [dim]
    param places: [577, dim]
    let grid = 24                                                       # patches per side
    let h2 = 2
    let w2 = 2
    x = Conv(pixels; out=dim, kernel=14, stride=14, use_bias=false)
    x = Rearrange(x, [M, dim, GH, GW], [M, (GH, GW), dim])
    x = Concat(x, Expand(class_token, [M, 1, dim]); axis=1) .+ places
    x = LayerNorm(x)
    line = arange(grid, step=1.0) + 1.0
    outside = zeros([M, 1])                                             # the class token
    cols = Concat(Expand(Rearrange(Expand(line, [grid, grid]), [R, C], [(R, C)]), [M, 576]), outside;
                  axis=1)
    rows = Concat(Expand(Rearrange(Expand(line, [grid, grid]), [C, R], [(R, C)]), [M, 576]), outside;
                  axis=1)
    let half = dim / heads / 2
    (cos_cols, sin_cols) = RotaryCache(cols; dim=half)
    (cos_rows, sin_rows) = RotaryCache(rows; dim=half)
    cos_cache = Concat(cos_cols, cos_rows; axis=-1)
    sin_cache = Concat(sin_cols, sin_rows; axis=-1)
    for i in 0:layers {
        h = LayerNorm(x)
        q = RotaryEmbedding(Linear(h; out=dim), cos_cache, sin_cache; heads, interleaved=true)
        k = RotaryEmbedding(Linear(h; out=dim), cos_cache, sin_cache; heads, interleaved=true)
        x = x + Linear(ScaledDotProductAttention(q, k, Linear(h; out=dim); heads); out=dim)
        x = x + MLP(LayerNorm(x); hidden, act=GELU)
    }
    x = Rearrange(LayerNorm(x)[:, 0:576], [M, (GH, GW), dim], [M, GH, GW, dim])
    x = Rearrange(x, [M, (G2, h2), (F2, w2), dim], [M, (G2, F2), (h2, w2, dim)])
    y = GELU(Linear(GELU(Linear(x; out, use_bias=false)); out, use_bias=false))
}

layer ScaledRotaryCache(@dtype(:float32) positions: [N, T]; dim: int, theta: float, stretch: float)
    -> (cos_cache: [N, T, R], sin_cache: [N, T, R]) {
    """Rotary angles; channels with a period of more than 8,192 tokens turn `stretch` times slower."""
    let R = dim / 2
    let frequencies = for i in 0:R {
        let frequency = theta^(-2.0 * i / dim)
        yield ifelse(2.0 * 3.141592653589793 / frequency > 8192.0, frequency / stretch, frequency)
    }
    angles = Unsqueeze(positions, axis=-1) .* const(frequencies)
    cos_cache = cos(angles)
    sin_cache = sin(angles)
}

layer HeadNorm(x: [N, T, D]; heads: int) -> (y: [N, T, D]) {
    """Divides every head by its root mean square, without a learned scale."""
    h = Rearrange(x, [N, T, (heads, W)], [N, T, heads, W])
    h = h ./ sqrt(Mean(h .* h; axes=-1, keepdims=true) + 1e-5)
    y = Rearrange(h, [N, T, heads, W], [N, T, (heads, W)])
}

layer Attention(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; heads: int,
                kv_heads: int, head_dim: int, qk_norm: bool, global: bool) -> (y: [N, T, D]) {
    """
    Causal self-attention, grouped-query, without biases. Local layers have rotary positions and
    see only the tokens of the same chunk of 8,192. Global layers have no positions at all
    (NoPE); there, queries far back in the text are scaled up, which sharpens the softmax.
    """
    q = Linear(x; out=heads * head_dim, use_bias=false)
    k = Linear(x; out=kv_heads * head_dim, use_bias=false)
    v = Linear(x; out=kv_heads * head_dim, use_bias=false)
    if global {
        chunks = floor((arange(T, step=1.0) + 1.0) / 8192.0)
        q = q .* Unsqueeze(1.0 + 0.1 * log(chunks + 1.0), axis=1)
        a = ScaledDotProductAttention(q, k, v; heads, kv_heads, causal=true)
    } else {
        q = RotaryEmbedding(q, cos_cache, sin_cache; heads, interleaved=true)
        k = RotaryEmbedding(k, cos_cache, sin_cache; heads=kv_heads, interleaved=true)
        if qk_norm {
            q = HeadNorm(q; heads)
            k = HeadNorm(k; heads=kv_heads)
        }
        chunk = FloorDiv(arange(T), 8192)
        mask = Where(Unsqueeze(chunk, axis=1) .== chunk, 0.0, -inf)     # [T, T]
        a = ScaledDotProductAttention(q, k, v, mask; heads, kv_heads, causal=true)
    }
    y = Linear(a; out=D, use_bias=false)
}

layer SparseNetwork(x: [N, T, D]; hidden: int, experts: int) -> (y: [N, T, D]) {
    """
    A shared expert sees every token, and the best of the routed experts is added. The sigmoid of
    its router logit scales the input of the expert, not its output.
    """
    scores = Linear(x; out=experts, use_bias=false)
    gates = Where(scores .>= Max(scores; axes=-1, keepdims=true), sigmoid(scores), 0.0)
    y = GatedMLP(x; hidden)
    for i in 0:experts {
        y = y + GatedMLP(gates[..., i:i + 1] .* x; hidden)              # 0 for other tokens
    }
}

layer Decoder(x: [N, T, D]; layers: int, heads: int, kv_heads: int, head_dim: int, hidden: int,
              experts: int, sparse_every: int, dense_hidden: int, stretch: float, qk_norm: bool,
              theta: float) -> (y: [N, T, D]) {
    """
    `layers` blocks and the final normalization. Every fourth layer has global attention, every
    `sparse_every`-th a mixture of experts and the others a SwiGLU network.
    """
    positions = Expand(arange(T, step=1.0), [N, T])
    (cos_cache, sin_cache) = ScaledRotaryCache(positions; dim=head_dim, theta, stretch)
    for i in 0:layers {
        x = x + Attention(RMSNorm(x), cos_cache, sin_cache; heads, kv_heads, head_dim, qk_norm,
                          global=(i + 1) % 4 == 0)
        if (i + 1) % sparse_every == 0 {
            x = x + SparseNetwork(RMSNorm(x); hidden, experts)
        } else {
            x = x + GatedMLP(RMSNorm(x); hidden=dense_hidden)
        }
    }
    y = RMSNorm(x)
}

layer Embed(@dtype(:int64) ids: [N, T], pixels: [M, 3, 336, 336]; vocab: int, dim: int,
            patch: int = 200092) -> (y: [N, T, dim]) {
    """
    Token embeddings, in which the vectors of the tiles take the places of the tokens <|patch|>
    in the order of the text (early fusion). Each tile needs 144 of these tokens.
    """
    param words: [vocab, dim]
    tiles = Linear(VisionEncoder(pixels); out=dim, use_bias=false)
    tiles = Rearrange(tiles, [M, L, dim], [(M, L), dim])
    is_patch = ids .== patch
    place = CumSum(Rearrange(Where(is_patch, 1, 0), [N, T], [(N, T)]); axis=0) - 1
    place = Rearrange(max(place, 0), [(N, T)], [N, T])
    y = Where(Unsqueeze(is_patch, axis=-1), Gather(tiles, place), Gather(words, ids))
}

layer SampleTopP(logits: [N, V]; temperature: float, top_p: float) -> (token: [N]) {
    """
    Nucleus sampling (`sample_top_p` of the official code): draws from the most probable tokens
    whose predecessors have a total probability of at most `top_p`.
    """
    (probs, order) = TopK(Softmax(logits / temperature; axis=-1); k=V)
    before = CumSum(probs; axis=-1) - probs
    noise = -log(-log(random_uniform_like(probs, low=1.2e-38)))         # Gumbel noise
    choice = ArgMax(Where(before .> top_p, -inf, log(probs)) + noise; axis=-1, keepdims=true)
    token = Squeeze(GatherElements(order, choice; axis=-1), axis=-1)
}

model Llama4Text(@dtype(:int64) ids: [N, T]; vocab: int = 202048, dim: int = 5120,
                 layers: int = 48, heads: int = 40,
                 kv_heads: int = 8, head_dim: int = 128, hidden: int = 8192, experts: int = 16,
                 sparse_every: int = 1, dense_hidden: int = 16384, stretch: float = 16.0,
                 qk_norm: bool = true, theta: float = 500000.0)
    -> (logits: [N, T, vocab]) {
    """
    The language model of Llama 4 Scout. `logits[:, t]` scores the token after `ids[:, t]`.
    """
    param words: [vocab, dim]
    y = Decoder(Gather(words, ids); layers, heads, kv_heads, head_dim, hidden, experts,
                sparse_every, dense_hidden, stretch, qk_norm, theta)
    logits = Linear(y; out=vocab, use_bias=false)
}

model Llama4(@dtype(:int64) ids: [N, T], pixels: [M, 3, 336, 336]; vocab: int = 202048,
             dim: int = 5120, layers: int = 48, heads: int = 40,
             kv_heads: int = 8, head_dim: int = 128, hidden: int = 8192, experts: int = 16,
             sparse_every: int = 1, dense_hidden: int = 16384, stretch: float = 16.0,
             qk_norm: bool = true, theta: float = 500000.0)
    -> (logits: [N, T, vocab]) {
    """Llama 4 Scout with text and `M` image tiles, which belong to the tokens <|patch|>."""
    y = Decoder(Embed(ids, pixels; vocab, dim); layers, heads, kv_heads, head_dim, hidden, experts,
                sparse_every, dense_hidden, stretch, qk_norm, theta)
    logits = Linear(y; out=vocab, use_bias=false)
}

model Llama4Generate(@dtype(:int64) prompt: [N, P], pixels: [M, 3, 336, 336]; vocab: int = 202048,
                     dim: int = 5120, layers: int = 48, heads: int = 40,
                     kv_heads: int = 8, head_dim: int = 128, hidden: int = 8192, experts: int = 16,
                     sparse_every: int = 1, dense_hidden: int = 16384, stretch: float = 16.0,
                     qk_norm: bool = true, theta: float = 500000.0,
                     max_new: int = 128, temperature: float = 0.6, top_p: float = 0.9,
                     eos: int = 200008) -> (output: [N, P + max_new]) {
    """
    Continues every prompt until <|eot|> or by `max_new` tokens with the sampling settings of the
    official code. The prompts of a batch have the same length.
    """
    let embed = Embed(; vocab, dim)
    let decoder = Decoder(; layers, heads, kv_heads, head_dim, hidden, experts,
                          sparse_every, dense_hidden, stretch, qk_norm, theta)
    let head = Linear(; out=vocab, use_bias=false)
    tokens = Concat(prompt, Expand(arange(eos + 1, start=eos), [N, max_new]); axis=1)
    ended = full([N], false)
    step = arange(P + 1, start=P)
    while !All(ended), max=max_new {
        # the causal decoder reads text and images again instead of keeping its keys and values
        y = Gather(decoder(embed(tokens, pixels)), step[0] - 1; axis=1)
        token = Where(ended, eos, SampleTopP(head(y); temperature, top_p))
        tokens = Where(arange(P + max_new) .== step, Unsqueeze(token, axis=1), tokens)
        ended = ended .| (token .== eos)
        step = step + 1
    }
    output = tokens
}
```

- **Fidelity:** faithful: Llama 4 Scout with 108,641,793,536 parameters as in the released
  checkpoint, 107,769,861,120 of them in the language model (`Llama4Text`), and the sampling of the
  official code. Maverick sets `experts=128`, `sparse_every=2`, `stretch=1.0` and `qk_norm=false`,
  401,583,781,376 parameters. The files of Scout first named other rotary settings (factor 8); the
  block has the factor 16 of the official code and of the later files. `Llama4Generate` reads text
  and images again in every step instead of keeping keys and values, which gives the same result.
  Left out: cutting images into tiles, prompts of different lengths and the tokenizer.
- **Std ops:** `Conv`, `Rearrange`, `Concat`, `Expand`, `LayerNorm`, `arange`, `zeros`,
  `RotaryCache`, `RotaryEmbedding`, `Linear`, `ScaledDotProductAttention`, `MLP`, `GELU`,
  `Unsqueeze`, `const`, `cos`, `sin`, `sqrt`, `Mean`, `floor`, `log`, `FloorDiv`, `Where`, `Max`,
  `sigmoid`, `GatedMLP`, `RMSNorm`, `CumSum`, `max`, `Gather`, `TopK`, `Softmax`,
  `random_uniform_like`, `ArgMax`, `Squeeze`, `GatherElements`, `full`, `All`.
- **Local layers:** `VisionEncoder`, `ScaledRotaryCache` (std `RotaryCache` has plain angles),
  `HeadNorm`, `Attention`, `SparseNetwork` (std `MixtureOfExperts` scales the outputs), `Decoder`,
  `Embed`, `SampleTopP`.
- **ONNX:** all three models export with `sinnd-onnx` (8,931, 9,686 and 24 nodes; the generation is
  a `Loop`). All experts compute all tokens and the unused inputs are zero, so that the export saves
  no computation. The weights exceed the 2 GiB of a protobuf file: use `--external-data` or
  `--weights inputs`. The model is too large for a test with released weights. Two small models with
  random weights, in the form of Scout and of Maverick and with chunks of 16 tokens, agree with
  `transformers` within 4e-5 on values up to 9 for texts of up to 70 tokens, and within 2e-4 for
  texts with three images. With equal random numbers the generated texts are equal to those of a
  transcription of the official sampler. onnxruntime 1.32 has no opset 22 kernel for the random
  numbers, so export the sampler with `--opset 21` to run it there.

## References

- **Announcement:** Meta AI, "The Llama 4 herd: The beginning of a new era of natively multimodal AI
  innovation", 2025. <https://ai.meta.com/blog/llama-4-multimodal-intelligence/>
- **Model card and code:** <https://github.com/meta-llama/llama-models/tree/main/models/llama4>
- **Reference implementation:** `Llama4ForConditionalGeneration` in Hugging Face `transformers`;
  weights: <https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E> and
  <https://huggingface.co/meta-llama/Llama-4-Maverick-17B-128E>
- **Further reading:** Hugging Face, "Welcome Llama 4 Maverick & Scout on Hugging Face", 2025
  <https://huggingface.co/blog/llama4-release>; Ken M. Nakanishi, "Scalable-Softmax Is Superior for
  Attention", 2025 <https://arxiv.org/abs/2501.19399>
