---
name: Qwen
aliases: [Tongyi Qianwen, Qwen1.5, Qwen2, Qwen2.5]
authors: [Jinze Bai, Shuai Bai, Yunfei Chu, Zeyu Cui, Kai Dang, et al.]
organization: [Alibaba]
published: 2023-08-03
field: language
tags: [transformer, decoder-only, autoregressive, multilingual, grouped-query-attention, rmsnorm, swiglu, rotary, qkv-bias, long-context, open-weights]
parameters:
  Qwen-7B: 7.7B
  Qwen2-7B: 7.6B
  Qwen2.5-0.5B: 0.49B
  Qwen2.5-7B: 7.6B
  Qwen2.5-14B: 14.8B
  Qwen2.5-72B: 72.7B
license: Apache-2.0 (most sizes since Qwen2), Tongyi Qianwen and Qwen licenses
sinnd: faithful
---

# Qwen

Alibaba's family of decoder-only language models with published weights, strong in Chinese and
English. The architecture is that of [LLaMA](llama.md) with one difference, biases in the
projections to queries, keys and values; progress from Qwen to Qwen2.5 comes mostly from more and
better training text.

## Purpose and applications

Most open language models of 2023 were trained mainly on English. Qwen was trained on trillions of
tokens in Chinese, English and other languages with a vocabulary made for them, and released with
chat models and variants for code and mathematics.

The later generations cover sizes from 0.5 to 72 billion parameters, so that the same family serves
phones and servers. They are often used as a base for fine-tuning and as the language part of other
models such as [Qwen-VL](qwen-vl.md).

## Key innovations

The architecture introduces no new idea. Characteristic choices are:

- **Biases for queries, keys and values**: all other linear layers have none. The authors keep these
  to improve the extrapolation to longer texts (Qwen, §2.3).
- **Vocabulary for many languages**: the byte-level BPE of GPT-4 (cl100k) with additional tokens,
  mostly Chinese, and single digits, together about 152,000.
- **Longer texts without training**: the first Qwen adapts the rotary base to the length of the text
  and scales the attention scores with it (§2.5).

## Architecture

A block adds attention over the RMS-normalized input and then a SwiGLU network over the again
normalized sum. Queries and keys are rotated by angles proportional to their position. The first
Qwen has as many key and value heads as query heads; since Qwen2 all sizes share them among groups
of query heads. The small models use the token table also as output layer. Reference variant:
Qwen2.5-7B, whose architecture equals that of Qwen2-7B.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids | `[N, T]` |
| Embedding | token table | `[N, T, 3584]` |
| Block x28 | RMSNorm, causal attention, 28 query heads and 4 key and value heads of width 128, rotary positions, residual sum | `[N, T, 3584]` |
| | RMSNorm, SwiGLU network 3584 → 18944 → 3584, residual sum | `[N, T, 3584]` |
| Output | RMSNorm, linear layer | `[N, T, 152064]` |

| Qwen2.5 | Blocks | Query / key heads | Output layer | Context |
|---|:--:|:--:|:--:|:--:|
| 0.5B, 1.5B, 3B | 24, 28, 36 | 14 / 2, 12 / 2, 16 / 2 | token table | 32,768 |
| 7B | 28 | 28 / 4 | own | 131,072 |
| 14B, 32B | 48, 64 | 40 / 8 | own | 131,072 |
| 72B | 80 | 64 / 8 | own | 131,072 |

## Features

- Qwen2.5 has 151,643 normal and 22 control tokens; the token table of the large models is padded to
  152,064 rows.
- About 30 languages since Qwen2.
- Context up to 131,072 tokens: trained with 32,768 and extended with YaRN and Dual Chunk Attention.
- Base and chat models, variants for code (Coder), mathematics (Math) and images (VL).
- Licenses differ by size: Apache 2.0 for most, separate ones for the first generations and for
  Qwen2.5-3B and -72B.

## Compute and data

- **Training data:** 2.4 trillion tokens for Qwen-7B and 3.0 for Qwen-14B, 7 trillion for Qwen2 (12
  for the 0.5B model) and 18 trillion for Qwen2.5. The sources are only described in general terms.
- **Training cost:** not published.
- **Results**, base models with examples: MMLU 58.2 for Qwen-7B, 70.3 for Qwen2-7B and 74.2 for
  Qwen2.5-7B. GSM8K 51.7, 80.2 and 85.4. Qwen2.5-72B: 86.1 on MMLU, 91.5 on GSM8K and 59.1 on
  HumanEval.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Qwen-7B, -14B | 2023 | As many key as query heads, 2,048 tokens in training, 8,192 for the chat models | — |
| Qwen2 | 2024 | Shared key and value heads in all sizes, 7 trillion tokens | — |
| Qwen2-57B-A14B | 2024 | Mixture of 64 small experts with 8 active and additional shared ones | — |
| Qwen2.5 | 2024 | Same architecture as Qwen2, 18 trillion tokens | — |
| Qwen2-VL, Qwen2.5-VL | 2024 | Images and videos as input | [Qwen-VL](qwen-vl.md) |
| Qwen3 | 2025 | Normalized queries and keys instead of biases, switchable reasoning | [Qwen3](qwen3.md) |

## Lineage

- **Predecessors:** [LLaMA](llama.md) (architecture), [PaLM](palm.md) (no biases elsewhere),
  grouped-query attention (Ainslie et al. 2023).
- **Successors:** [Qwen3](qwen3.md), [Qwen-VL](qwen-vl.md).

## Strengths and weaknesses

### Strengths

- Strong in Chinese, mathematics and code for its size; Qwen2.5-72B reaches results comparable to
  Llama 3 405B in the tests of its authors.
- Many sizes with the same architecture and tokenizer.
- Free license for most sizes.

### Weaknesses

- Training data and cost are not published.
- The large vocabulary takes 14% of the parameters of the 7B model in two tables.
- The full context relies on an extension of the positions beyond the length used in pre-training.

## SiNND

```sinnd
import std.nn

layer Attention(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; heads: int,
                kv_heads: int, head_dim: int) -> (y: [N, T, D]) {
    """
    Causal self-attention with rotary positions: groups of `heads / kv_heads` query heads share
    one key and value head (grouped-query attention). Only the
    projections to queries, keys and values have biases.
    """
    q = Linear(x; out=heads * head_dim)
    k = Linear(x; out=kv_heads * head_dim)
    v = Linear(x; out=kv_heads * head_dim)
    q = RotaryEmbedding(q, cos_cache, sin_cache; heads)
    k = RotaryEmbedding(k, cos_cache, sin_cache; heads=kv_heads)
    a = ScaledDotProductAttention(q, k, v; heads, kv_heads, causal=true)
    y = Linear(a; out=D, use_bias=false)
}

layer DecoderBlock(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; heads: int,
                   kv_heads: int, head_dim: int, hidden: int, eps: float) -> (y: [N, T, D]) {
    """Attention, then the SwiGLU network; each reads the RMS-normalized residual stream."""
    h = x + Attention(RMSNorm(x; eps), cos_cache, sin_cache; heads, kv_heads, head_dim)
    y = h + GatedMLP(RMSNorm(h; eps); hidden)
}

layer Decoder(x: [N, T, D]; layers: int, heads: int, kv_heads: int, head_dim: int, hidden: int,
              eps: float, theta: float) -> (y: [N, T, D]) {
    """`layers` blocks with the same rotary angles and the final normalization."""
    positions = Expand(arange(T, step=1.0), [N, T])
    (cos_cache, sin_cache) = RotaryCache(positions; dim=head_dim, theta)
    for i in 0:layers {
        x = DecoderBlock(x, cos_cache, sin_cache; heads, kv_heads, head_dim, hidden, eps)
    }
    y = RMSNorm(x; eps)
}

model Qwen(@dtype(:int64) ids: [N, T]; vocab: int = 152064, dim: int = 3584, layers: int = 28,
           heads: int = 28, kv_heads: int = 4, head_dim: int = 128, hidden: int = 18944,
           eps: float = 1e-6, theta: float = 1000000.0) -> (logits: [N, T, vocab]) {
    """Qwen2.5-7B, the same graph as Qwen2-7B. `logits[:, t]` scores the token after `ids[:, t]`."""
    param words: [vocab, dim]
    y = Decoder(Gather(words, ids); layers, heads, kv_heads, head_dim, hidden, eps, theta)
    logits = Linear(y; out=vocab, use_bias=false)
}

model QwenGenerate(@dtype(:int64) prompt: [N, P]; vocab: int = 152064, dim: int = 3584,
                   layers: int = 28, heads: int = 28, kv_heads: int = 4, head_dim: int = 128,
                   hidden: int = 18944, eps: float = 1e-6, theta: float = 1000000.0,
                   max_new: int = 128, eos: int = 151643) -> (output: [N, P + max_new]) {
    """
    Continues every prompt with the most probable tokens until <|endoftext|> or by `max_new` tokens.
    The prompts of a batch have the same length.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, heads, kv_heads, head_dim, hidden, eps, theta)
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

- **Fidelity:** faithful: Qwen2.5-7B with 7,615,616,512 parameters as in the released checkpoint.
  The larger models set their sizes. The small ones share the output layer with the token table,
  which the block keeps separate. Qwen-7B has `kv_heads=32`, `heads=32`, `dim=4096`, `layers=32`,
  `hidden=11008`, `vocab=151936` and `theta=10000.0`, without its adaptation to long texts.
  `QwenGenerate` reads the whole text again in every step instead of keeping keys and values, which
  gives the same result. Left out: sampling, the extension of the context and the tokenizer.
- **Std ops:** `Linear`, `RotaryEmbedding`, `ScaledDotProductAttention`, `RMSNorm`, `GatedMLP`,
  `Expand`, `arange`, `RotaryCache`, `Gather`, `Concat`, `full`, `All`, `Where`, `ArgMax`,
  `Unsqueeze`.
- **Local layers:** `Attention` (std `MultiHeadAttention` has no rotary positions), `DecoderBlock`,
  `Decoder`.
- **ONNX:** both models export with `sinnd-onnx` (581 and 24 nodes; the generation is a `Loop`). The
  weights exceed the 2 GiB of a protobuf file: use `--external-data` or `--weights inputs`. With the
  released weights of Qwen2.5-0.5B the logits agree with `transformers` within 2e-4 on values down
  to -25 for texts of up to 40 tokens, and 16 continuations of 12 tokens are equal.

## References

- **Paper:** Jinze Bai, Shuai Bai, Yunfei Chu, Zeyu Cui, Kai Dang, et al., "Qwen Technical Report",
  2023. <https://arxiv.org/abs/2309.16609>
- **Paper (Qwen2):** An Yang, Baosong Yang, Binyuan Hui, et al., "Qwen2 Technical Report", 2024.
  <https://arxiv.org/abs/2407.10671>
- **Paper (Qwen2.5):** Qwen Team, "Qwen2.5 Technical Report", 2024.
  <https://arxiv.org/abs/2412.15115>
- **Code:** <https://github.com/QwenLM/Qwen> and <https://github.com/QwenLM/Qwen2.5>
- **Reference implementation:** `Qwen2ForCausalLM` in Hugging Face `transformers` with the released
  weights <https://huggingface.co/Qwen/Qwen2.5-7B> and <https://huggingface.co/Qwen/Qwen2.5-0.5B>
