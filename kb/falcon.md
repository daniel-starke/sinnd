---
name: Falcon
aliases: [Falcon-7B, Falcon-40B, Falcon-180B]
authors: [Ebtesam Almazrouei, Hamza Alobeidli, Abdulaziz Alshamsi, Alessandro Cappelli, Ruxandra Cojocaru, et al.]
organization: [Technology Innovation Institute]
published: 2023-05-25
field: language
tags: [transformer, decoder-only, autoregressive, parallel-attention, multi-query-attention, grouped-query-attention, rotary, web-data, pre-training, open-weights]
parameters:
  Falcon-7B: 6.9B
  Falcon-40B: 41.3B
  Falcon-180B: 179B
license: Apache-2.0 (7B, 40B), Falcon-180B TII License
sinnd: faithful
---

# Falcon

Decoder-only language models of the Technology Innovation Institute in Abu Dhabi with 7, 40 and 180
billion parameters. They are trained mostly on filtered web text and use the parallel block of
[PaLM](palm.md) with a plain GELU network and one key and value head per group of query heads.

## Purpose and applications

Large models need more text than curated collections contain. The authors argue that web pages alone
suffice if they are filtered and deduplicated strictly, and built RefinedWeb with 5 trillion English
tokens, of which 600 billion are public. Small models trained on it match or beat ones trained on
curated mixtures.

Falcon-7B and -40B were released with a license for free commercial use, which was rare for models
of this quality in May 2023. Falcon-180B followed in September as the largest model with public
weights at that time. The paper documents the choices behind the models with experiments on models
of 1 and 3 billion parameters.

## Key innovations

- **Web data at scale**: strict filters and deduplication in place of curated sources; about 84% of
  the training text comes from the web, and no source is repeated (§5.1).
- **Multigroup attention**: a single key and value head is hard to split over several devices.
  Falcon uses one per device over which a layer is split, 1, 8 and 8 for the three models. The cache
  of Falcon-40B for 2,048 tokens shrinks from 4 GB to 250 MB (§4.3.1, Table 8). Grouped-query
  attention is the same idea, developed at the same time.
- **Choices by experiments**: SwiGLU, rotary positions, biases and other options were tested one by
  one on small models. SwiGLU showed no clear gain there and was left out because it needs more
  memory (§4.3).

## Architecture

A block adds attention and feed-forward network, both computed from the normalized block input, to
the input in one sum. Falcon-40B and -180B normalize separately for the two parts, Falcon-7B once
for both. Queries and keys, in heads of width 64, are rotated by angles proportional to their
position. Linear layers have no biases, the layer normalizations do. The token table is also the
output layer. Reference variant: Falcon-7B.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids | `[N, T]` |
| Embedding | token table | `[N, T, 4544]` |
| Block x32 | layer normalization | `[N, T, 4544]` |
| | causal attention, 71 query heads and one key and value head of width 64, rotary positions | `[N, T, 4544]` |
| | 4544 → 18176 → 4544 with GELU | `[N, T, 4544]` |
| | sum of block input, attention and feed-forward network | `[N, T, 4544]` |
| Output | normalization, product with the transposed token table | `[N, T, 65024]` |

| Model | Blocks | Width | Query / key heads | Normalizations per block |
|---|:--:|:--:|:--:|:--:|
| Falcon-7B | 32 | 4,544 | 71 / 1 | 1 |
| Falcon-40B | 60 | 8,192 | 128 / 8 | 2 |
| Falcon-180B | 80 | 14,848 | 232 / 8 | 2 |

## Features

- Trained on sequences of 2,048 tokens; rotary positions allow an extension by further training.
- Vocabulary of 65,024 tokens, which fits into 16-bit integers.
- Small cache for generation: 20 MB for 2,048 tokens in Falcon-7B.
- Mostly English; 8% of the training text is in other European languages, 3% is code.
- Base models and variants fine-tuned for instructions.

## Compute and data

- **Training data:** 1.5 (7B), 1.0 (40B) and 3.5 trillion tokens (180B): 76% English and 8% European
  web text, 6% books, 5% conversations, 3% code and 2% technical texts.
- **Training cost:** 730, 2,800 and 43,500 petaflop/s-days on 384, 384 and 4,096 A100 GPUs with 40
  GB in the AWS cloud.
- **Results:** average of several tasks without examples 60.8 (7B), 67.1 (40B) and 70.3 (180B); the
  authors place the models near [GPT-3](gpt.md), Chinchilla and PaLM 2 Large (Table 1).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Falcon-RW | 2023 | 1B and 7B parameters, ALiBi, trained only on RefinedWeb to test the data | — |
| Falcon 2 11B | 2024 | Wider heads, 8 key and value heads, 8,192 tokens of context, over 5 trillion tokens | — |
| Falcon Mamba 7B | 2024 | State space layers instead of attention | [Mamba](mamba.md) |
| Falcon 3 | 2024 | 1B to 10B parameters, all derived from one 7B model by pruning or additional layers | — |

## Lineage

- **Predecessors:** [PaLM](palm.md) (block), [GPT-3](gpt.md), multi-query attention (Shazeer 2019),
  RoFormer (rotary positions).
- **Successors:** Falcon 2, Falcon Mamba and Falcon 3.

## Strengths and weaknesses

### Strengths

- Falcon-7B and -40B may be used freely, also commercially.
- Very small cache for keys and values, good for long outputs and many parallel requests.
- Shows that filtered web text can replace curated collections.

### Weaknesses

- [Llama 2](llama.md) 7B and 34B beat Falcon-7B and -40B in all groups of tasks of the Llama 2
  paper.
- 2,048 tokens of context are short for chats and code, as the authors note.
- Little code and little text in non-European languages in the training data.
- The license of the 180B model restricts its use, for example for hosting.

## SiNND

```sinnd
import std.nn

layer Attention(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; heads: int,
                kv_heads: int, head_dim: int) -> (y: [N, T, D]) {
    """
    Causal self-attention with rotary positions: one key and value head serves all query heads
    (multiquery, Falcon-7B) or a group of them (multigroup). No projection has a bias.
    """
    q = Linear(x; out=heads * head_dim, use_bias=false)
    k = Linear(x; out=kv_heads * head_dim, use_bias=false)
    v = Linear(x; out=kv_heads * head_dim, use_bias=false)
    q = RotaryEmbedding(q, cos_cache, sin_cache; heads)
    k = RotaryEmbedding(k, cos_cache, sin_cache; heads=kv_heads)
    a = ScaledDotProductAttention(q, k, v; heads, kv_heads, causal=true)
    y = Linear(a; out=D, use_bias=false)
}

layer DecoderBlock(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; heads: int,
                   kv_heads: int, head_dim: int, hidden: int, shared_norm: bool) -> (y: [N, T, D]) {
    """
    Attention and feed-forward network side by side, added to the input in one sum. Falcon-7B
    normalizes the input once for both, the larger models once for each.
    """
    h = LayerNorm(x; eps=1e-5)
    if shared_norm {
        g = h
    } else {
        g = LayerNorm(x; eps=1e-5)
    }
    a = Attention(h, cos_cache, sin_cache; heads, kv_heads, head_dim)
    y = x + a + Linear(GELU(Linear(g; out=hidden, use_bias=false)); out=D, use_bias=false)
}

layer Decoder(x: [N, T, D]; layers: int, heads: int, kv_heads: int, head_dim: int, hidden: int,
              shared_norm: bool) -> (y: [N, T, D]) {
    """`layers` blocks with the same rotary angles and the final normalization."""
    positions = Expand(arange(T, step=1.0), [N, T])
    (cos_cache, sin_cache) = RotaryCache(positions; dim=head_dim)
    for i in 0:layers {
        x = DecoderBlock(x, cos_cache, sin_cache; heads, kv_heads, head_dim, hidden, shared_norm)
    }
    y = LayerNorm(x; eps=1e-5)
}

model Falcon(@dtype(:int64) ids: [N, T]; vocab: int = 65024, dim: int = 4544, layers: int = 32,
             heads: int = 71, kv_heads: int = 1, head_dim: int = 64, hidden: int = 18176,
             shared_norm: bool = true) -> (logits: [N, T, vocab]) {
    """
    Falcon-7B. `logits[:, t]` scores the token after `ids[:, t]`. The output layer is the token
    table.
    """
    param words: [vocab, dim]
    logits = Decoder(Gather(words, ids); layers, heads, kv_heads, head_dim, hidden,
                     shared_norm) * words'
}

model FalconGenerate(@dtype(:int64) prompt: [N, P]; vocab: int = 65024, dim: int = 4544,
                     layers: int = 32, heads: int = 71, kv_heads: int = 1, head_dim: int = 64,
                     hidden: int = 18176, shared_norm: bool = true, max_new: int = 128,
                     eos: int = 11) -> (output: [N, P + max_new]) {
    """
    Continues every prompt with the most probable tokens until <|endoftext|> or by `max_new` tokens.
    The prompts of a batch have the same length.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, heads, kv_heads, head_dim, hidden, shared_norm)
    tokens = Concat(prompt, Expand(arange(eos + 1, start=eos), [N, max_new]); axis=1)
    ended = full([N], false)
    step = arange(P + 1, start=P)
    while !All(ended), max=max_new {
        # the causal decoder reads the whole text again instead of keeping its keys and values
        y = Gather(decoder(Gather(words, tokens)), step[0] - 1; axis=1)
        token = Where(ended, eos, ArgMax(y * words'; axis=-1))
        tokens = Where(arange(P + max_new) .== step, Unsqueeze(token, axis=1), tokens)
        ended = ended .| (token .== eos)
        step = step + 1
    }
    output = tokens
}
```

- **Fidelity:** faithful: Falcon-7B with 6,921,720,704 parameters. The released files hold
  295,469,056 more values, a copy of the token table as output layer. The larger models set the
  sizes and `shared_norm=false`, which gives 41,303,293,952 parameters for Falcon-40B and
  178,557,088,768 for Falcon-180B, again the released numbers without the copy. `FalconGenerate`
  reads the whole text again in every step instead of keeping keys and values, which gives the same
  result. Left out: sampling and the tokenizer.
- **Std ops:** `Linear`, `RotaryEmbedding`, `ScaledDotProductAttention`, `LayerNorm`, `GELU`,
  `Expand`, `arange`, `RotaryCache`, `Gather`, `Concat`, `full`, `All`, `Where`, `ArgMax`,
  `Unsqueeze`.
- **Local layers:** `Attention` (std `MultiHeadAttention` has no rotary positions), `DecoderBlock`,
  `Decoder`.
- **ONNX:** both models export with `sinnd-onnx` (438 and 24 nodes; the generation is a `Loop`). The
  weights exceed the 2 GiB of a protobuf file: use `--external-data` or `--weights inputs`. Two
  small models with random weights, one in the form of Falcon-7B and one in that of Falcon-40B,
  agree with `transformers` within 4e-5 on values up to 30 for texts of up to 40 tokens, and 16
  generated texts of each are equal.

## References

- **Paper:** Ebtesam Almazrouei, Hamza Alobeidli, Abdulaziz Alshamsi, Alessandro Cappelli, Ruxandra
  Cojocaru, et al., "The Falcon Series of Open Language Models", 2023.
  <https://arxiv.org/abs/2311.16867>
- **Code:** the training code is not published; model code with the weights at
  <https://huggingface.co/tiiuae/falcon-7b>
- **Reference implementation:** `FalconForCausalLM` in Hugging Face `transformers` with the released
  weights <https://huggingface.co/tiiuae/falcon-7b> and <https://huggingface.co/tiiuae/falcon-40b>
- **Further reading:** Guilherme Penedo et al., "The RefinedWeb Dataset for Falcon LLM:
  Outperforming Curated Corpora with Web Data, and Web Data Only", 2023
  <https://arxiv.org/abs/2306.01116>; Quentin Malartic et al., "Falcon2-11B Technical Report", 2024
  <https://arxiv.org/abs/2407.14885>; "Welcome to the Falcon 3 Family of Open Models!", 2024
  <https://huggingface.co/blog/falcon3>
