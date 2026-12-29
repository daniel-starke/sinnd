---
name: gpt-oss
aliases: [gpt-oss-120b, gpt-oss-20b]
authors: [OpenAI, Sandhini Agarwal, Lama Ahmad, Jason Ai, Sam Altman, et al.]
organization: [OpenAI]
published: 2025-08-05
field: language
tags: [transformer, decoder-only, autoregressive, mixture-of-experts, moe, attention-sink, sliding-window-attention, grouped-query-attention, rmsnorm, swiglu, rotary, yarn, quantized, reasoning, open-weights]
parameters:
  gpt-oss-20b: 20.9B / 3.6B
  gpt-oss-120b: 117B / 5.1B
license: Apache-2.0
sinnd: faithful
---

# gpt-oss

Two sparse decoder-only language models with published weights from OpenAI, made for reasoning and
the use of tools. Their experts are stored with about 4 bits per weight, so that the larger model
fits on one GPU with 80 GB and the smaller one in 16 GB.

## Purpose and applications

The models are meant for programs that act in several steps: they follow instructions, call
functions, search the web and run Python code. How long they reason can be set to low, medium or
high in the system prompt.

With the weights available, developers can run them on their own hardware and fine-tune them. The
model card therefore also examines what happens if someone trains the model for harmful purposes.
The models only work properly with their own chat format, called harmony.

## Key innovations

- **Training for 4-bit experts**: the models are fine-tuned with the weights of the experts, over
  90% of all parameters, in the format MXFP4 with 4.25 bits per value.
- **Attention sinks as parameters**: every head has a learned score in the softmax that belongs to
  no token, so that it can attend to nothing. The idea comes from earlier work on attention sinks.

The other parts are known; the architecture is described only briefly in the model card.

## Architecture

A block adds grouped-query attention with rotary positions and a mixture of experts, each after an
RMSNorm. The attention alternates between a window of 128 tokens and the whole text. The router
takes the softmax over the four largest of its scores. An expert is a SwiGLU network with two
changes: the gate is limited to at most 7 and the linear factor to ±7, and 1 is added to the linear
factor. Attention, router and experts have biases. Reference variant: gpt-oss-20b.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids | `[N, T]` |
| Embedding | token table | `[N, T, 2880]` |
| Block x24 | RMSNorm, causal attention with a sink, 64 query heads and 8 key and value heads of width 64, rotary positions, window of 128 tokens in every other block, residual sum | `[N, T, 2880]` |
| | RMSNorm, 4 of 32 experts 2880 → 2880 → 2880, weighted sum, residual sum | `[N, T, 2880]` |
| Output | RMSNorm, linear layer | `[N, T, 201088]` |

gpt-oss-120b has 36 blocks and 128 experts and is otherwise the same. The rotary angles have the
base 150,000 and are those of YaRN for a context extended 32 times from 4,096 tokens, with cosines
and sines multiplied by `0.1 ln 32 + 1 ≈ 1.35`.

## Features

- Context of 131,072 tokens.
- Three levels of reasoning; the whole chain of thought is visible.
- Vocabulary of 201,088 tokens (`o200k_harmony`), text only.
- Apache 2.0 license; checkpoints of 60.8 GiB and 12.8 GiB.

## Compute and data

- **Training data:** trillions of tokens of text with a focus on science, mathematics, code and
  general knowledge up to June 2024; the exact number is not published.
- **Training cost:** 2.1 million H100 hours for gpt-oss-120b, almost ten times less for gpt-oss-20b.
- **Results** (120b and 20b with high reasoning): MMLU 90.0% and 85.3%, GPQA Diamond without tools
  80.1% and 71.5%, AIME 2025 without tools 92.5% and 91.7%, SWE-bench Verified 62.4% and 60.7%.

## Lineage

- **Predecessors:** [GPT-2 and GPT-3](gpt.md) (decoder; layers that alternate between a window and
  the whole text), [Sparse Transformer](sparse-transformer.md) (attention patterns),
  [Mixtral](mixtral.md) and [Switch Transformer](switch-transformer.md) (experts), YaRN (long
  context).
- **Successors:** none so far.

## Strengths and weaknesses

### Strengths

- Little computation and memory: 3.6 and 5.1 billion active parameters and experts with 4 bits.
- The larger model comes close to OpenAI o4-mini in many tests of its card.
- Good with tools and in mathematics.
- Free license.

### Weaknesses

- Weak in questions about facts without a search: the model card reports more invented answers than
  for o4-mini.
- Needs its own chat format.
- Sinks, limited SwiGLU and MXFP4 need special code in each software.
- The data set is described only in outline.

## SiNND

```sinnd
import std.nn

layer YarnCache(@dtype(:float32) positions: [N, T]; dim: int, theta: float, factor: float,
                original: int, scale: float = 1.0) -> (cos_cache: [N, T, R], sin_cache: [N, T, R]) {
    """
    Rotary angles of a context extended `factor` times (YaRN). Channels that turn less than once
    in the `original` context are slowed down by `factor`, those that turn more than 32 times
    stay, and those in between are mixed. `scale` multiplies cosines and sines.
    """
    let R = dim / 2
    let turns = original / (2.0 * 3.141592653589793)                    # of the fastest channel
    let low = dim * log(turns / 32.0) / (2.0 * log(theta))
    let high = dim * log(turns) / (2.0 * log(theta))
    let frequencies = for i in 0:R {
        let slow = min(max((i - low) / (high - low), 0.0), 1.0)
        yield theta^(-2.0 * i / dim) * (1.0 - slow + slow / factor)
    }
    angles = Unsqueeze(positions, axis=-1) .* const(frequencies)
    cos_cache = scale * cos(angles)
    sin_cache = scale * sin(angles)
}

layer Attention(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R], mask: [T, T];
                heads: int, kv_heads: int, head_dim: int) -> (y: [N, T, D]) {
    """
    Self-attention with rotary positions and grouped keys and values. Each head has an attention
    sink, a learned score in the softmax that belongs to no token: a head that finds nothing
    relevant puts its weight there. It is written as a token before the text with key and value
    zero. All projections have biases.
    """
    param sinks: [heads]
    q = RotaryEmbedding(Linear(x; out=heads * head_dim), cos_cache, sin_cache; heads)
    k = RotaryEmbedding(Linear(x; out=kv_heads * head_dim), cos_cache, sin_cache; heads=kv_heads)
    v = Linear(x; out=kv_heads * head_dim)
    nothing_there = zeros([N, 1, kv_heads * head_dim])
    bias = Concat(Expand(Rearrange(sinks, [heads], [heads, 1, 1]), [heads, T, 1]),
                  Expand(mask, [heads, T, T]); axis=-1)
    a = ScaledDotProductAttention(q, Concat(nothing_there, k; axis=1),
                                  Concat(nothing_there, v; axis=1), bias; heads, kv_heads)
    y = Linear(a; out=D)
}

layer Expert(x: [B..., D]; hidden: int, limit: float = 7.0) -> (y: [B..., D]) {
    """
    SwiGLU network with biases. Both factors are limited, and 1 is added to the linear one, so
    that the gate passes where the linear factor is zero.
    """
    gate = min(Linear(x; out=hidden), limit)
    up = min(max(Linear(x; out=hidden), -limit), limit)
    y = Linear(QuickGELU(gate) .* (up + 1.0); out=D)
}

layer Decoder(x: [N, T, D]; layers: int, heads: int, kv_heads: int, head_dim: int, hidden: int,
              experts: int, active: int, window: int, theta: float) -> (y: [N, T, D]) {
    """
    Blocks of attention and mixture of experts, each after an RMSNorm, and a final normalization.
    The attention alternates between the last `window` tokens and the whole text. The context is
    extended 32 times from 4,096 tokens (YaRN).
    """
    positions = Expand(arange(T, step=1.0), [N, T])
    (cos_cache, sin_cache) = YarnCache(positions; dim=head_dim, theta, factor=32.0, original=4096,
                                       scale=0.1 * log(32.0) + 1.0)
    age = Unsqueeze(arange(T), axis=1) .- arange(T)                     # [T, T]
    full_mask = Where(age .< 0, -inf, 0.0)
    local_mask = Where((age .< 0) .| (age .>= window), -inf, 0.0)
    for i in 0:layers {
        if i % 2 == 0 {
            mask = local_mask
        } else {
            mask = full_mask
        }
        x = x + Attention(RMSNorm(x), cos_cache, sin_cache, mask; heads, kv_heads, head_dim)
        x = x + MixtureOfExperts(RMSNorm(x); experts, k=active, expert=Expert(; hidden),
                                 router_bias=true)
    }
    y = RMSNorm(x)
}

model GptOss(@dtype(:int64) ids: [N, T]; vocab: int = 201088, dim: int = 2880, layers: int = 24,
             heads: int = 64, kv_heads: int = 8, head_dim: int = 64, hidden: int = 2880,
             experts: int = 32, active: int = 4, window: int = 128, theta: float = 150000.0)
    -> (logits: [N, T, vocab]) {
    """gpt-oss-20b. `logits[:, t]` scores the token after `ids[:, t]`."""
    param words: [vocab, dim]
    y = Decoder(Gather(words, ids); layers, heads, kv_heads, head_dim, hidden, experts, active,
                window, theta)
    logits = Linear(y; out=vocab, use_bias=false)
}

model GptOssGenerate(@dtype(:int64) prompt: [N, P]; vocab: int = 201088, dim: int = 2880,
                     layers: int = 24, heads: int = 64, kv_heads: int = 8, head_dim: int = 64,
                     hidden: int = 2880, experts: int = 32, active: int = 4, window: int = 128,
                     theta: float = 150000.0, max_new: int = 128, eos: int = 200002)
    -> (output: [N, P + max_new]) {
    """
    Continues every prompt with the most probable tokens until <|return|> or by `max_new` tokens.
    The prompts of a batch have the same length.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, heads, kv_heads, head_dim, hidden, experts, active, window,
                          theta)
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

- **Fidelity:** faithful: gpt-oss-20b with 20,914,757,184 parameters; gpt-oss-120b sets `layers=36`
  and `experts=128`, 116,829,156,672 parameters. Both agree with the numbers of the model card. The
  sink of a head is written as a token before the text with key and value zero and the learned score
  as mask, which gives the same softmax. `GptOssGenerate` reads the whole text again in every step
  instead of keeping keys and values, which gives the same result. Left out: the 4-bit numbers,
  sampling, the chat format and the tokenizer.
- **Std ops:** `Unsqueeze`, `const`, `cos`, `sin`, `RotaryEmbedding`, `Linear`, `zeros`, `Concat`,
  `Expand`, `Rearrange`, `ScaledDotProductAttention`, `min`, `max`, `QuickGELU`, `arange`, `log`,
  `Where`, `RMSNorm`, `MixtureOfExperts`, `Gather`, `full`, `All`, `ArgMax`.
- **Local layers:** `YarnCache` (std `RotaryCache` has plain angles), `Attention` (sinks), `Expert`
  (limits and the added 1), `Decoder`.
- **ONNX:** both models export with `sinnd-onnx` (13,952 and 24 nodes; the generation is a `Loop`).
  All experts compute all tokens and the unused outputs are multiplied by zero, so that the export
  saves no computation. The weights exceed the 2 GiB of a protobuf file: use `--external-data` or
  `--weights inputs`. A small model with six experts, a window of 6 and random weights, some of
  which exceed the limits of the experts, agrees with `transformers` within 9e-5 on values up to 8
  for texts of up to 40 tokens, and 16 generated texts are equal.

## References

- **Paper:** OpenAI, Sandhini Agarwal, Lama Ahmad, Jason Ai, Sam Altman, et al., "gpt-oss-120b &
  gpt-oss-20b Model Card", 2025. <https://arxiv.org/abs/2508.10925>
- **Code:** <https://github.com/openai/gpt-oss>
- **Reference implementation:** `GptOssForCausalLM` in Hugging Face `transformers` with the released
  weights <https://huggingface.co/openai/gpt-oss-20b> and
  <https://huggingface.co/openai/gpt-oss-120b>
- **Further reading:** Bowen Peng et al., "YaRN: Efficient Context Window Extension of Large
  Language Models", 2023 <https://arxiv.org/abs/2309.00071>
