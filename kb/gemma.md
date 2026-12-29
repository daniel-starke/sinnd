---
name: Gemma
aliases: [Gemma 2, Gemma 3]
authors: [Gemma Team, Thomas Mesnard, Cassidy Hardin, Robert Dadashi, Surya Bhupatiraju, et al.]
organization: [Google DeepMind]
published: 2024-02-21
field: language
fields: [multimodal]
tags: [transformer, decoder-only, autoregressive, geglu, rmsnorm, rotary, sliding-window-attention, grouped-query-attention, soft-capping, qk-norm, tied-embeddings, distillation, open-weights]
parameters:
  Gemma 2B: 2.51B
  Gemma 7B: 8.54B
  Gemma 2 2B: 2.61B
  Gemma 2 9B: 9.24B
  Gemma 2 27B: 27.2B
  Gemma 3 270M: 268M
  Gemma 3 1B: 1.0B
  Gemma 3 4B: 4.30B
  Gemma 3 12B: 12.2B
  Gemma 3 27B: 27.4B
license: Gemma Terms of Use
sinnd: faithful
---

# Gemma

Google's family of small and medium decoder-only language models with published weights, built with
the research behind Gemini. From the second generation on, many layers attend only to a window of
recent tokens, and the smaller models learn from the output probabilities of a larger one.

## Purpose and applications

The first report describes a 7B model for GPUs and TPUs and a 2B model for CPUs and small devices.
Later generations add larger sizes up to 27B, but the aim remains the best quality at a size that
runs on one accelerator.

The models are released as base models and as chat models. They are used for assistants, for
fine-tuning to a single task (the model with 270 million parameters was made for this) and for
research. Since Gemma 3 the sizes from 4B on also read images.

## Key innovations

- **Long training with a teacher**: Gemma 2 2B and 9B learn the probabilities a larger model gives
  to the next token instead of the next token alone. In a test with a 2B model and 500 billion
  tokens this raised the average of three benchmarks from 60.3 to 67.7 (Gemma 2, §5). All Gemma 3
  models are trained this way.
- **Mostly local attention**: Gemma 2 alternates layers with a window of 4,096 tokens and global
  ones. Gemma 3 has five local layers with a window of 1,024 for each global one. With 32,000 tokens
  of context, the cache adds about 60% to the memory with global layers only and less than 15% with
  one global layer in four and a window of 1,024 (Gemma 3, §5.2).
- **Normalization around each part**: Gemma 2 normalizes the input and also the output of attention
  and feed-forward network.

## Architecture

A block adds attention and a GeGLU network with the tanh form of GELU, each after an RMSNorm, to the
residual stream. Queries and keys are rotated by their position; there are no biases. The token
table is also the output layer, and its vectors are multiplied by `√D` at the input. The width of a
head is chosen freely, so heads times width differs from the model width. Reference variant: the
language model of Gemma 3 4B.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids | `[N, T]` |
| Embedding | token table times √2560 | `[N, T, 2560]` |
| Block x34 | RMSNorm, causal attention, 8 query heads and 4 key and value heads of width 256, QK-norm, rotary positions, RMSNorm, residual sum | `[N, T, 2560]` |
| | RMSNorm, GeGLU network 2560 → 10240 → 2560, RMSNorm, residual sum | `[N, T, 2560]` |
| Output | RMSNorm, product with the transposed token table | `[N, T, 262208]` |
| Generation | draw from the 64 most probable tokens within a total probability of 0.95, append, repeat | `[N, P + max_new]` |

| | Gemma | Gemma 2 | Gemma 3 |
|---|---|---|---|
| Output of attention and network | added | normalized, then added | normalized, then added |
| Local layers | none | every other one, window 4,096 | five of six, window 1,024 (512 in 270M and 1B) |
| Limit of the attention scores | none | `50 · tanh(s / 50)` | queries and keys normalized per head |
| Limit of the logits | none | `30 · tanh(z / 30)` | none |
| Rotary base | 10,000 | 10,000 | 10,000 (local), 1,000,000 (global) |

| Model | Blocks | Width | Query / key heads | Head width | GeGLU width |
|---|:--:|:--:|:--:|:--:|:--:|
| Gemma 2B | 18 | 2,048 | 8 / 1 | 256 | 16,384 |
| Gemma 7B | 28 | 3,072 | 16 / 16 | 256 | 24,576 |
| Gemma 2 2B | 26 | 2,304 | 8 / 4 | 256 | 9,216 |
| Gemma 2 9B | 42 | 3,584 | 16 / 8 | 256 | 14,336 |
| Gemma 2 27B | 46 | 4,608 | 32 / 16 | 128 | 36,864 |
| Gemma 3 1B | 26 | 1,152 | 4 / 1 | 256 | 6,912 |
| Gemma 3 4B | 34 | 2,560 | 8 / 4 | 256 | 10,240 |
| Gemma 3 12B | 48 | 3,840 | 16 / 8 | 256 | 15,360 |
| Gemma 3 27B | 62 | 5,376 | 32 / 16 | 128 | 21,504 |

The papers count both halves of the GeGLU network and give twice these widths. In Gemma 3 4B, 12B
and 27B the positions of the global layers are divided by 8, which extends the context from 32,000
to 128,000 tokens.

## Features

- Context of 8,192 tokens in the first two generations, 32,000 in Gemma 3 270M and 1B, and 128,000
  in the larger Gemma 3 models.
- Large SentencePiece vocabulary with 256,000 tokens, 262,000 in Gemma 3, which suits many
  languages.
- Gemma 3 4B, 12B and 27B read images of 896 x 896 pixels: a frozen SigLIP encoder with 417 million
  parameters turns each into 256 vectors.
- Versions of Gemma 3 trained for weights of 4 or 8 bits.
- The terms of use allow commercial use but forbid certain purposes; this is not an open-source
  license.

## Compute and data

- **Training data:** web text, mathematics and code, mainly in English. Gemma: 3 (2B) and 6 trillion
  tokens (7B). Gemma 2: 2, 8 and 13 trillion tokens for 2B, 9B and 27B. Gemma 3: 2, 4, 12 and 14
  trillion tokens for 1B, 4B, 12B and 27B, with images and more languages.
- **Training cost:** Gemma 7B on 4,096 TPUv5e, Gemma 2 27B and Gemma 3 27B on 6,144 TPUv5p chips;
  the time is not reported.
- **Results:** base models on MMLU with 5 examples: Gemma 2B 42.3%, 7B 64.3%; Gemma 2 2B 52.2%, 9B
  71.3%, 27B 75.2%. Chat models on MMLU-Pro: Gemma 2 27B 56.9%; Gemma 3 1B 14.7%, 4B 43.6%, 12B
  60.6%, 27B 67.5%.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Gemma 1.1 | 2024 | New fine-tuning of the chat models | — |
| Gemma 2 | 2024 | Local and global layers, normalized outputs, soft-capping, training with a teacher | — |
| Gemma 3 | 2025 | Five local layers for each global one, QK-norm, images, 128,000 tokens of context | — |
| Gemma 3 270M | 2025 | 18 blocks of width 640; 168 of 268 million parameters are the token table | — |
| Gemma 3n | 2025 | Nested models and embeddings per layer for mobile devices | [Gemma 3n](gemma-3n.md) |
| Gemma 4 | 2026 | Shared keys and values, embeddings per layer | [Gemma 4](gemma-4.md) |

## Lineage

- **Predecessors:** [PaLM](palm.md) (gated network without biases, multi-query attention),
  [LLaMA](llama.md) (block with RMSNorm), [Longformer](longformer.md) and [Mistral 7B](mistral.md)
  (attention window), Gemini (tokenizer and training).
- **Successors:** [Gemma 3n](gemma-3n.md), [Gemma 4](gemma-4.md); [π0](pi0.md) controls robots with
  Gemma 2B.

## Strengths and weaknesses

### Strengths

- High quality for the size: the authors place the chat model of Gemma 3 27B above the much larger
  DeepSeek-V3 and Llama 3 405B in the Chatbot Arena (scores of 1338, 1318 and 1257 in March 2025).
- Local layers keep the cache small for long texts.
- Sizes from 270 million to 27 billion parameters with the same structure.

### Weaknesses

- The token table takes a large part of the small models: 30% of Gemma 3 1B and 63% of the 270M
  model.
- The attention function of PyTorch cannot limit the scores as Gemma 2 needs it, so that a slower
  form is used.
- The training data and the teacher are not published, and the license restricts the use.

## SiNND

```sinnd
import std.nn

layer Attention(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; heads: int,
                kv_heads: int, head_dim: int, scale: float, softcap: float, qk_norm: bool,
                eps: float, window: int = nothing) -> (y: [N, T, D]) {
    """
    Causal self-attention with rotary positions: groups of `heads / kv_heads` query heads share
    one key and value head (grouped-query attention). Local layers see the last `window` tokens
    only. Gemma 2 caps the scores at `softcap`, Gemma 3 normalizes every query and key instead.
    """
    q = Linear(x; out=heads * head_dim, use_bias=false)
    k = Linear(x; out=kv_heads * head_dim, use_bias=false)
    v = Linear(x; out=kv_heads * head_dim, use_bias=false)
    if qk_norm {
        q = Rearrange(q, [N, T, (heads, head_dim)], [N, T, heads, head_dim])
        k = Rearrange(k, [N, T, (kv_heads, head_dim)], [N, T, kv_heads, head_dim])
        q = Rearrange(RMSNorm(q; eps), [N, T, heads, head_dim], [N, T, (heads, head_dim)])
        k = Rearrange(RMSNorm(k; eps), [N, T, kv_heads, head_dim], [N, T, (kv_heads, head_dim)])
    }
    q = RotaryEmbedding(q, cos_cache, sin_cache; heads)
    k = RotaryEmbedding(k, cos_cache, sin_cache; heads=kv_heads)
    a = ScaledDotProductAttention(q, k, v; heads, kv_heads, causal=true, scale, softcap, window)
    y = Linear(a; out=D, use_bias=false)
}

layer DecoderBlock(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; hidden: int,
                   attention: layer, post_norm: bool, eps: float) -> (y: [N, T, D]) {
    """
    Attention, then the GeGLU network; each reads the RMS-normalized residual stream. From
    Gemma 2 on, their outputs are normalized too (`post_norm`). The checkpoints store the scales
    of all RMS normalizations minus 1.
    """
    let mlp = GatedMLP(; hidden, act=GELU(; approximate=:tanh))
    a = attention(RMSNorm(x; eps), cos_cache, sin_cache)
    if post_norm {
        h = x + RMSNorm(a; eps)
        y = h + RMSNorm(mlp(RMSNorm(h; eps)); eps)
    } else {
        h = x + a
        y = h + mlp(RMSNorm(h; eps))
    }
}

layer Decoder(x: [N, T, D]; layers: int, heads: int, kv_heads: int, head_dim: int, hidden: int,
              query_scale: int, softcap: float = 0.0, period: int = 1, window: int = nothing,
              qk_norm: bool = false, post_norm: bool = true, eps: float, theta: float = 10000.0,
              stretch: float = 1.0) -> (y: [N, T, D]) {
    """
    Blocks over the token embeddings, which are scaled by `√D`, and the final normalization. Every
    `period`-th layer is global, the others are local. The rotary angles of the local layers have
    the base 10,000, those of the global ones the base `theta` and positions divided by `stretch`.
    """
    h = x * sqrt(D)
    positions = Expand(arange(T, step=1.0), [N, T])
    (cos_global, sin_global) = RotaryCache(positions / stretch; dim=head_dim, theta)
    if theta != 10000.0 {
        (cos_local, sin_local) = RotaryCache(positions; dim=head_dim)
    } else {
        cos_local = cos_global
        sin_local = sin_global
    }
    let scale = 1.0 / sqrt(query_scale)
    for i in 0:layers {
        if (i + 1) % period == 0 {
            h = DecoderBlock(h, cos_global, sin_global; hidden, post_norm, eps,
                             attention=Attention(; heads, kv_heads, head_dim, scale, softcap,
                                                 qk_norm, eps))
        } else {
            h = DecoderBlock(h, cos_local, sin_local; hidden, post_norm, eps,
                             attention=Attention(; heads, kv_heads, head_dim, scale, softcap,
                                                 qk_norm, eps, window))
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

model Gemma(@dtype(:int64) ids: [N, T]; vocab: int = 256000, dim: int = 3072, layers: int = 28,
            heads: int = 16, kv_heads: int = 16, head_dim: int = 256, hidden: int = 24576,
            eps: float = 1e-6) -> (logits: [N, T, vocab]) {
    """
    Gemma 7B, the first generation. `logits[:, t]` scores the token after `ids[:, t]`. The output
    layer is the token table.
    """
    param words: [vocab, dim]
    y = Decoder(Gather(words, ids); layers, heads, kv_heads, head_dim, hidden,
                query_scale=head_dim, post_norm=false, eps)
    logits = y * words'
}

model Gemma2(@dtype(:int64) ids: [N, T]; vocab: int = 256000, dim: int = 3584, layers: int = 42,
             heads: int = 16, kv_heads: int = 8, head_dim: int = 256, hidden: int = 14336,
             query_scale: int = 256, window: int = 4096, softcap: float = 50.0,
             final_softcap: float = 30.0, eps: float = 1e-6) -> (logits: [N, T, vocab]) {
    """Gemma 2 9B: every other layer is local, attention scores and logits are soft-capped."""
    param words: [vocab, dim]
    y = Decoder(Gather(words, ids); layers, heads, kv_heads, head_dim, hidden, query_scale, softcap,
                period=2, window, eps)
    logits = final_softcap * tanh(y * words' / final_softcap)
}

model Gemma3(@dtype(:int64) ids: [N, T]; vocab: int = 262208, dim: int = 2560, layers: int = 34,
             heads: int = 8, kv_heads: int = 4, head_dim: int = 256, hidden: int = 10240,
             query_scale: int = 256, window: int = 1024, period: int = 6, eps: float = 1e-6,
             theta: float = 1000000.0, stretch: float = 8.0) -> (logits: [N, T, vocab]) {
    """The language model of Gemma 3 4B: five local layers, then a global one, and QK-norm."""
    param words: [vocab, dim]
    y = Decoder(Gather(words, ids); layers, heads, kv_heads, head_dim, hidden, query_scale, period,
                window, qk_norm=true, eps, theta, stretch)
    logits = y * words'
}

model Gemma3Generate(@dtype(:int64) prompt: [N, P]; vocab: int = 262208, dim: int = 2560,
                     layers: int = 34, heads: int = 8, kv_heads: int = 4, head_dim: int = 256,
                     hidden: int = 10240, query_scale: int = 256, window: int = 1024,
                     period: int = 6, eps: float = 1e-6, theta: float = 1000000.0,
                     stretch: float = 8.0, max_new: int = 128, temperature: float = 1.0,
                     top_p: float = 0.95, top_k: int = 64, eos: int = 1)
    -> (output: [N, P + max_new]) {
    """
    Continues every prompt until <eos> or by `max_new` tokens with the sampling settings of the
    official code. The prompts of a batch have the same length.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, heads, kv_heads, head_dim, hidden, query_scale, period, window,
                          qk_norm=true, eps, theta, stretch)
    tokens = Concat(prompt, Expand(arange(eos + 1, start=eos), [N, max_new]); axis=1)
    ended = full([N], false)
    step = arange(P + 1, start=P)
    while !All(ended), max=max_new {
        # the causal decoder reads the whole text again instead of keeping its keys and values
        y = Gather(decoder(Gather(words, tokens)), step[0] - 1; axis=1)
        token = Where(ended, eos, Sample(y * words'; temperature, top_p, top_k))
        tokens = Where(arange(P + max_new) .== step, Unsqueeze(token, axis=1), tokens)
        ended = ended .| (token .== eos)
        step = step + 1
    }
    output = tokens
}
```

- **Fidelity:** faithful: Gemma 7B, Gemma 2 9B and the language model of Gemma 3 4B with
  8,537,680,896, 9,241,705,984 and 3,880,263,168 parameters as in the released checkpoints. The
  other sizes set the values of the table; Gemma 2 27B and Gemma 3 27B also set `query_scale` to 144
  and 168, and Gemma 3 270M and 1B set `vocab=262144`, `window=512` and `stretch=1.0`. The
  checkpoints store the scales of all normalizations minus 1. The official PyTorch code defines the
  factor 8 of the global layers but does not use it; the block follows the paper and the released
  configuration. `Gemma3Generate` reads the whole text again in every step instead of keeping keys
  and values, which gives the same result. Left out: the image encoder and the tokenizer.
- **Std ops:** `Linear`, `Rearrange`, `RMSNorm`, `RotaryEmbedding`, `ScaledDotProductAttention`,
  `GatedMLP`, `GELU`, `sqrt`, `Expand`, `arange`, `RotaryCache`, `TopK`, `Softmax`, `CumSum`, `log`,
  `random_uniform_like`, `ArgMax`, `Where`, `Squeeze`, `GatherElements`, `Gather`, `tanh`, `Concat`,
  `full`, `All`, `Unsqueeze`.
- **Local layers:** `Attention` (std `MultiHeadAttention` has no rotary positions), `DecoderBlock`,
  `Decoder`, `Sample`.
- **ONNX:** all four models export with `sinnd-onnx` (473, 2,024, 1,771 and 23 nodes; the generation
  is a `Loop`). Attention with a window or a limit of the scores becomes single operations, since
  the ONNX op has no window and applies the limit after the mask. The weights exceed the 2 GiB of a
  protobuf file: use `--external-data` or `--weights inputs`. With the released weights of Gemma 3
  270M the logits agree with `transformers` within 7e-4 on values up to 134 for texts of up to 900
  tokens, longer than the window. Small models of all three generations with random weights agree
  within 3e-4 on values up to 93, and with equal random numbers 8 generated texts are equal to those
  of a transcription of the official sampler. onnxruntime 1.32 has no opset 22 kernel for the random
  numbers, so export the sampler with `--opset 21` to run it there.

## References

- **Paper:** Gemma Team, Thomas Mesnard, Cassidy Hardin, Robert Dadashi, Surya Bhupatiraju, et al.,
  "Gemma: Open Models Based on Gemini Research and Technology", 2024.
  <https://arxiv.org/abs/2403.08295>
- **Paper (Gemma 2):** Gemma Team, "Gemma 2: Improving Open Language Models at a Practical Size",
  2024. <https://arxiv.org/abs/2408.00118>
- **Paper (Gemma 3):** Gemma Team, "Gemma 3 Technical Report", 2025.
  <https://arxiv.org/abs/2503.19786>
- **Code:** <https://github.com/google/gemma_pytorch> and <https://github.com/google-deepmind/gemma>
- **Reference implementation:** `GemmaForCausalLM`, `Gemma2ForCausalLM` and `Gemma3ForCausalLM` in
  Hugging Face `transformers`; weights: <https://huggingface.co/google/gemma-3-4b-pt> and
  <https://huggingface.co/google/gemma-3-270m>
- **Further reading:** announcements of Gemma, 2024
  <https://blog.google/technology/developers/gemma-open-models/>, and of Gemma 3 270M, 2025
  <https://developers.googleblog.com/en/introducing-gemma-3-270m/>
