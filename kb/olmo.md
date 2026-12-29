---
name: OLMo
aliases: [OLMo 2, Olmo 3]
authors: [Dirk Groeneveld, Iz Beltagy, Pete Walsh, Akshita Bhagia, Rodney Kinney, et al.]
organization: [Allen Institute for AI]
published: 2024-02-01
field: language
tags: [transformer, decoder-only, autoregressive, reordered-norm, qk-norm, swiglu, rotary, sliding-window-attention, bias-free, open-data, pre-training, open-weights]
parameters:
  OLMo 1B: 1.18B
  OLMo 7B: 6.89B
  OLMo 2 1B: 1.48B
  OLMo 2 7B: 7.30B
  OLMo 2 13B: 13.7B
  OLMo 2 32B: 32.2B
  Olmo 3 7B: 7.30B
  Olmo 3 32B: 32.2B
license: Apache-2.0
sinnd: faithful
---

# OLMo

Decoder-only language models of the Allen Institute for AI that are published with everything needed
to study them: training data, code, logs and intermediate checkpoints. OLMo 2 moves the
normalization from the inputs to the outputs of attention and feed-forward network, which made the
training more stable.

## Purpose and applications

Most models with published weights say little about their data and training. The first paper wants
to make the science of language models possible and therefore releases the whole framework, from the
data set Dolma to the evaluation tools.

The models serve as a base for research on training, data and behavior, and as freely usable base
and chat models. Olmo 3 adds models that reason before they answer and the checkpoints of every
stage of their development.

## Key innovations

- **Complete openness**: weights, data, code, logs and hundreds of intermediate checkpoints of one
  model family.
- **Reordered normalization with QK-norm** (OLMo 2): the outputs of attention and network are
  normalized instead of their inputs, together with the queries and keys. Neither change helps
  alone; together they reduce the share of spikes in the gradients from 0.108 to 0.069 (OLMo 2,
  §3.3.2). The parts are older; the combination is new.
- **Second training stage with checked data** (OLMo 2): candidates for the last 5 to 10% of the
  training are tested one by one in short runs.

## Architecture

A block adds causal attention with rotary positions and a SwiGLU network to the residual stream.
Nothing has a bias, and the output layer is separate from the token table. In OLMo 2 and 3 both
parts read the residual stream directly and their outputs pass an RMSNorm. Queries and keys are
normalized over all heads together, before the rotation. Reference variant: Olmo 3 7B.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids | `[N, T]` |
| Embedding | token table | `[N, T, 4096]` |
| Block x32 | causal attention with 32 heads of width 128, QK-norm, rotary positions; window of 4,096 tokens in three of four blocks; RMSNorm, residual sum | `[N, T, 4096]` |
| | SwiGLU network 4096 → 11008 → 4096, RMSNorm, residual sum | `[N, T, 4096]` |
| Output | RMSNorm, linear layer | `[N, T, 100278]` |

| | OLMo (February 2024) | OLMo (April 2024) | OLMo 2 | Olmo 3 |
|---|---|---|---|---|
| Normalization | inputs, without parameters | inputs, without parameters | outputs, RMSNorm | outputs, RMSNorm |
| Queries, keys, values | as projected | limited to ±8 | queries, keys normalized | queries, keys normalized |
| Rotary base | 10,000 | 10,000 | 500,000 | 500,000 |
| Attention window | none | none | none | 4,096 in three of four layers |
| Context | 2,048 | 4,096 | 4,096 | 65,536 |

The 13B and 32B models of OLMo 2 have 40 and 64 blocks of width 5,120 with 40 query heads; the 32B
models share 8 key and value heads. Olmo 3 is trained with 8,192 tokens and then extended to 65,536:
the rotary angles of its global layers follow YaRN, those of the local layers stay.

## Features

- Base models, chat models and, in Olmo 3, models that write out their reasoning.
- Vocabulary of 50,280 tokens (derived from [GPT-NeoX-20B](gpt-neox.md)) in OLMo and about 100,000
  tokens (from `cl100k` of GPT-4) in the later models.
- Checkpoints from the whole course of the training.
- Data, code and weights may be used commercially.

## Compute and data

- **Training data:** OLMo 7B: 2.46 trillion tokens of Dolma. OLMo 2: 4.05 (7B), 5.6 (13B) and 6.6
  trillion tokens (32B). Olmo 3: a mix of 5.9 trillion tokens of web pages, scientific PDFs and
  code, then 100 billion selected tokens and 50 (7B) or 100 billion (32B) with long texts.
- **Training cost:** Olmo 3 32B: about 47 days for the base model, on 512 and then 1,024 H100 GPUs;
  56 days with fine-tuning and evaluation, about 2.75 million dollars at 2 dollars per GPU hour.
- **Results:** MMLU of the base models as measured by the authors: OLMo 7B 28.3%, OLMo 7B of April
  2024 54.3%, OLMo 2 7B 63.7%, 13B 67.5% and 32B 74.9%; Llama 3.1 8B has 66.9%. Olmo 3.1 32B Think
  reaches 86.4%.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| OLMo 1.7 (April 2024) | 2024 | Queries, keys and values limited to ±8, new data, 4,096 tokens of context | — |
| OLMoE | 2024 | Mixture of 64 experts, 8 active; 7B parameters, 1B active | — |
| OLMo 2 | 2024 | Normalized outputs, QK-norm, 100,000 tokens in the vocabulary | — |
| Olmo 3 | 2025 | Sliding window in three of four layers, 65,536 tokens of context, reasoning models | — |
| Olmo Hybrid | 2026 | Gated DeltaNet in three of four layers | [Gated DeltaNet](gated-deltanet.md) |

## Lineage

- **Predecessors:** [LLaMA](llama.md) (block), [PaLM](palm.md) (no biases), [GPT-NeoX](gpt-neox.md)
  with Pythia and [BLOOM](bloom.md) (open training), [Mistral 7B](mistral.md) (sliding window).
- **Successors:** OLMoE, Olmo Hybrid.

## Strengths and weaknesses

### Strengths

- Results can be traced to the training data, and experiments can start from any stage.
- Strongest fully open models of their size according to their papers.
- Simple blocks; the normalized outputs keep the training stable.
- Free license for weights and code.

### Weaknesses

- Behind models with undisclosed data: Qwen 2.5 7B reaches 74.4% on MMLU, OLMo 2 7B 63.7%.
- Mostly English.
- 4,096 tokens of context before Olmo 3.
- The order of the normalization differs from most decoders, so that software for the block of LLaMA
  does not run it unchanged.

## SiNND

```sinnd
import std.nn

layer Attention(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; heads: int,
                kv_heads: int, head_dim: int, qk_norm: bool = true, clip: float = nothing,
                window: int = nothing) -> (y: [N, T, D]) {
    """
    Causal self-attention with rotary positions. OLMo 2 and 3 normalize the queries and the keys
    of all heads together before the rotation (QK-norm); the OLMo models from April 2024 limit
    the projections to `±clip` instead. Local layers see the last `window` tokens only.
    """
    q = Linear(x; out=heads * head_dim, use_bias=false)
    k = Linear(x; out=kv_heads * head_dim, use_bias=false)
    v = Linear(x; out=kv_heads * head_dim, use_bias=false)
    if qk_norm {
        q = RMSNorm(q; eps=1e-6)
        k = RMSNorm(k; eps=1e-6)
    }
    if !isnothing(clip) {
        q = min(max(q, -clip), clip)
        k = min(max(k, -clip), clip)
        v = min(max(v, -clip), clip)
    }
    q = RotaryEmbedding(q, cos_cache, sin_cache; heads)
    k = RotaryEmbedding(k, cos_cache, sin_cache; heads=kv_heads)
    a = ScaledDotProductAttention(q, k, v; heads, kv_heads, causal=true, window)
    y = Linear(a; out=D, use_bias=false)
}

layer DecoderBlock(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; hidden: int,
                   attention: layer) -> (y: [N, T, D]) {
    """
    Block of OLMo 2 and 3: attention and SwiGLU network read the residual stream as it is, and
    their outputs are normalized before they are added (reordered norm).
    """
    h = x + RMSNorm(attention(x, cos_cache, sin_cache); eps=1e-6)
    y = h + RMSNorm(GatedMLP(h; hidden); eps=1e-6)
}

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

layer Decoder(x: [N, T, D]; layers: int, heads: int, kv_heads: int, head_dim: int, hidden: int,
              theta: float, window: int = nothing) -> (y: [N, T, D]) {
    """
    `layers` blocks and the final normalization. With a `window`, as in Olmo 3, every fourth layer
    sees the whole text and has the rotary angles of the context extended from 8,192 to 65,536
    tokens; the others see the last `window` tokens and keep the plain angles.
    """
    positions = Expand(arange(T, step=1.0), [N, T])
    (cos_cache, sin_cache) = RotaryCache(positions; dim=head_dim, theta)
    if !isnothing(window) {
        (cos_full, sin_full) = YarnCache(positions; dim=head_dim, theta, factor=8.0, original=8192,
                                         scale=0.1 * log(8.0) + 1.0)
    } else {
        cos_full = cos_cache
        sin_full = sin_cache
    }
    for i in 0:layers {
        if (i + 1) % 4 == 0 {
            x = DecoderBlock(x, cos_full, sin_full; hidden,
                             attention=Attention(; heads, kv_heads, head_dim))
        } else {
            x = DecoderBlock(x, cos_cache, sin_cache; hidden,
                             attention=Attention(; heads, kv_heads, head_dim, window))
        }
    }
    y = RMSNorm(x; eps=1e-6)
}

model OLMo(@dtype(:int64) ids: [N, T]; vocab: int = 50304, dim: int = 4096, layers: int = 32,
           heads: int = 32, hidden: int = 11008, clip: float = nothing)
    -> (logits: [N, T, vocab]) {
    """
    OLMo 7B, the first version. Layer normalizations without parameters precede attention and
    SwiGLU network. `logits[:, t]` scores the token after `ids[:, t]`.
    """
    param words: [vocab, dim]
    h = Gather(words, ids)
    let head_dim = dim / heads
    (cos_cache, sin_cache) = RotaryCache(Expand(arange(T, step=1.0), [N, T]); dim=head_dim)
    for i in 0:layers {
        a = Attention(LayerNorm(h; affine=false), cos_cache, sin_cache; heads, kv_heads=heads,
                      head_dim, qk_norm=false, clip)
        h = h + a
        h = h + GatedMLP(LayerNorm(h; affine=false); hidden)
    }
    logits = Linear(LayerNorm(h; affine=false); out=vocab, use_bias=false)
}

model OLMo2(@dtype(:int64) ids: [N, T]; vocab: int = 100352, dim: int = 4096, layers: int = 32,
            heads: int = 32, kv_heads: int = 32, head_dim: int = 128, hidden: int = 11008,
            theta: float = 500000.0) -> (logits: [N, T, vocab]) {
    """OLMo 2 7B: normalized outputs and QK-norm."""
    param words: [vocab, dim]
    y = Decoder(Gather(words, ids); layers, heads, kv_heads, head_dim, hidden, theta)
    logits = Linear(y; out=vocab, use_bias=false)
}

model OLMo3(@dtype(:int64) ids: [N, T]; vocab: int = 100278, dim: int = 4096, layers: int = 32,
            heads: int = 32, kv_heads: int = 32, head_dim: int = 128, hidden: int = 11008,
            theta: float = 500000.0, window: int = 4096) -> (logits: [N, T, vocab]) {
    """Olmo 3 7B: the blocks of OLMo 2, three of four with a sliding window."""
    param words: [vocab, dim]
    y = Decoder(Gather(words, ids); layers, heads, kv_heads, head_dim, hidden, theta, window)
    logits = Linear(y; out=vocab, use_bias=false)
}

model OLMo3Generate(@dtype(:int64) prompt: [N, P]; vocab: int = 100278, dim: int = 4096,
                    layers: int = 32, heads: int = 32, kv_heads: int = 32, head_dim: int = 128,
                    hidden: int = 11008, theta: float = 500000.0, window: int = 4096,
                    max_new: int = 128, eos: int = 100257) -> (output: [N, P + max_new]) {
    """
    Continues every prompt with the most probable tokens until <|endoftext|> or by `max_new`
    tokens. The prompts of a batch have the same length.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, heads, kv_heads, head_dim, hidden, theta, window)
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

- **Fidelity:** faithful: OLMo 7B, OLMo 2 7B and Olmo 3 7B with 6,888,095,744, 7,298,617,344 and
  7,298,011,136 parameters as in the released checkpoints. `clip=8.0` gives the OLMo models from
  April and July 2024. The larger OLMo 2 and Olmo 3 models set the sizes: 13B `dim=5120`,
  `layers=40`, `heads=40`, `kv_heads=40`, `hidden=13824`; 32B `dim=5120`, `layers=64`, `heads=40`,
  `kv_heads=8`, `hidden=27648`. Equation 2 of the OLMo 2 paper feeds the block input to the network,
  but the table in §3.3.2 and the code feed the sum after the attention, as the block does.
  `OLMo3Generate` reads the whole text again in every step instead of keeping keys and values, which
  gives the same result. Left out: the 1B model of the first version, which shares token table and
  output layer, sampling and the tokenizer.
- **Std ops:** `Linear`, `RMSNorm`, `min`, `max`, `RotaryEmbedding`, `ScaledDotProductAttention`,
  `GatedMLP`, `Unsqueeze`, `const`, `cos`, `sin`, `Expand`, `arange`, `RotaryCache`, `log`,
  `Gather`, `LayerNorm`, `Concat`, `full`, `All`, `Where`, `ArgMax`.
- **Local layers:** `Attention` (std `MultiHeadAttention` has no rotary positions), `YarnCache` (std
  `RotaryCache` has plain angles), `DecoderBlock`, `Decoder`.
- **ONNX:** all four models export with `sinnd-onnx` (956, 629, 1,249 and 24 nodes; the generation
  is a `Loop`). The attention with a window becomes single operations, since the ONNX op has none.
  The weights exceed the 2 GiB of a protobuf file: use `--external-data` or `--weights inputs`. With
  the released weights of OLMo 2 1B the logits agree with `transformers` within 6e-5 on values up to
  30. Small models of all versions with random weights, with and without the limit of the
  projections and with a window of 6, agree with `transformers` within 3e-5 on values up to 9 for
  texts of up to 40 tokens, and 16 generated texts of Olmo 3 are equal.

## References

- **Paper:** Dirk Groeneveld, Iz Beltagy, Pete Walsh, Akshita Bhagia, Rodney Kinney, et al., "OLMo:
  Accelerating the Science of Language Models", 2024. <https://arxiv.org/abs/2402.00838>
- **Paper (OLMo 2):** Team OLMo, Pete Walsh, Luca Soldaini, Dirk Groeneveld, Kyle Lo, et al., "2
  OLMo 2 Furious", 2024. <https://arxiv.org/abs/2501.00656>
- **Paper (Olmo 3):** Team Olmo, Allyson Ettinger, Amanda Bertsch, Bailey Kuehl, David Graham, et
  al., "Olmo 3", 2025. <https://arxiv.org/abs/2512.13961>
- **Code:** <https://github.com/allenai/OLMo> and <https://github.com/allenai/OLMo-core>
- **Reference implementation:** `OlmoForCausalLM`, `Olmo2ForCausalLM` and `Olmo3ForCausalLM` in
  Hugging Face `transformers`; weights: <https://huggingface.co/allenai/OLMo-7B-hf>,
  <https://huggingface.co/allenai/OLMo-2-1124-7B> and
  <https://huggingface.co/allenai/Olmo-3-1025-7B>
- **Further reading:** Bowen Peng et al., "YaRN: Efficient Context Window Extension of Large
  Language Models", 2023 <https://arxiv.org/abs/2309.00071>; Niklas Muennighoff et al., "OLMoE: Open
  Mixture-of-Experts Language Models", 2024 <https://arxiv.org/abs/2409.02060>; William Merrill et
  al., "Olmo Hybrid: From Theory to Practice and Back", 2026 <https://arxiv.org/abs/2604.03444>
