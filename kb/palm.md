---
name: PaLM
aliases: [Pathways Language Model]
authors: [Aakanksha Chowdhery, Sharan Narang, Jacob Devlin, Maarten Bosma, Gaurav Mishra, et al.]
organization: [Google]
published: 2022-04-05
venue: JMLR 2023
field: language
tags: [transformer, decoder-only, autoregressive, parallel-attention, multi-query-attention, swiglu, rotary, bias-free, pre-training]
parameters:
  PaLM 8B: 8.63B
  PaLM 62B: 62.5B
  PaLM 540B: 540B
sinnd: faithful
---

# PaLM

A dense decoder-only language model of Google with up to 540 billion parameters, trained on 6,144
TPU chips in two pods with the Pathways system. Its block combines attention and feed-forward
network side by side, SwiGLU, a single key and value head, rotary positions and no biases, a
combination from which many later models took parts.

## Purpose and applications

After [GPT-3](gpt.md) several groups trained models with hundreds of billions of parameters, but
either on one machine or by splitting the layers over several, which leaves devices idle. PaLM asks
whether a dense model still improves at 540 billion parameters, and how to train it efficiently on
more than one TPU pod.

The three sizes show how abilities develop with scale: about a quarter of the BIG-bench tasks
improve much more from 62B to 540B than from 8B to 62B would suggest. Prompts that show intermediate
steps (chain of thought) let the largest model solve grade-school math problems. The weights were
not published; the design lives on in open models.

## Key innovations

- **Training over two pods**: each pod computes the gradients of half of the batch on a full copy of
  the weights and exchanges them with the other over the data center network. No splitting of layers
  into a pipeline is needed, and 46.2% of the peak performance goes into the model itself (§4).
- **A block without biases**: neither linear layers nor normalizations have one, which made the
  training of large models more stable (§2).
- **Known parts tested at scale**: parallel layers are about 15% faster to train and cost a little
  quality at 8B, none at 62B. One shared key and value head does not change the quality and makes
  generation much cheaper (§2).
- **Large lossless vocabulary**: 256,000 SentencePiece tokens; white space is kept, unknown
  characters are split into bytes and numbers into digits.

## Architecture

A block normalizes its input once and adds both the attention and the feed-forward network of this
value to the input. All query heads have width 256 and share one key head and one value head. The
heads are not tied to the width of the model: in PaLM 540B 48 heads give 12,288 query channels for a
width of 18,432. The feed-forward network is SwiGLU with four times the model width. The table of
token embeddings is also the output layer; since its values start with variance 1, the logits are
scaled by `1 / √d`. Reference variant: PaLM 8B with 32 blocks of width 4096 and 16 heads.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids | `[N, T]` |
| Embedding | token table | `[N, T, 4096]` |
| Block x32 | normalization without shift | `[N, T, 4096]` |
| | causal attention, 16 query heads and one key and value head of width 256, rotary positions | `[N, T, 4096]` |
| | SwiGLU network 4096 → 16384 → 4096 | `[N, T, 4096]` |
| | sum of block input, attention and feed-forward network | `[N, T, 4096]` |
| Output | normalization, product with the transposed table, times `1 / √4096` | `[N, T, 256000]` |

PaLM 62B has 64 blocks of width 8192 with 32 heads, PaLM 540B 118 blocks of width 18,432 with 48
heads.

## Features

- Trained on sequences of 2,048 tokens without padding.
- Text in more than 100 languages (22% of the data is not English) and 24 programming languages.
- The cache for generation holds one key and one value of 256 channels per token and layer.
- No weights or code were released.

## Compute and data

- **Training data:** 780 billion tokens: 50% conversations from social media, 27% web pages, 13%
  books, 5% code from GitHub, 4% Wikipedia and 1% news.
- **Training cost** (540B): 2.56e24 FLOPs on 6,144 TPU v4 chips for 1,200 hours and 3,072 chips for
  336 hours. The batch grows from 512 to 2,048 sequences over 255,000 steps.
- **Results** (8B, 62B and 540B): MMLU with 5 examples 25.3%, 53.7% and 69.3% (Chinchilla: 67.5%).
  Average of 21 understanding tasks with one example 59.2, 67.3 and 74.7 ([GPT-3](gpt.md): 65.4).
  PaLM 540B with chain of thought: 54% on GSM8K, 58% with a calculator.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| PaLM-Coder | 2022 | PaLM fine-tuned further on code | — |
| PaLM-E | 2023 | Embeddings of images and robot states between the text; 562B with the vision model | — |
| PaLM 2 | 2023 | Successor with a mixture of training objectives and more languages; sizes not published | — |
| GPT-J, GPT-NeoX | 2021 | The parallel block with GELU, biases and separate key and value heads | [GPT-NeoX](gpt-neox.md) |
| Falcon | 2023 | GELU instead of SwiGLU, up to 8 key and value heads | [Falcon](falcon.md) |
| LLaMA | 2023 | Attention before the feed-forward network, RMSNorm | [LLaMA](llama.md) |

## Lineage

- **Predecessors:** [GPT-3](gpt.md) (large dense decoder), [GPT-J](gpt-neox.md) (parallel block),
  multi-query attention and SwiGLU (Shazeer 2019 and 2020), RoFormer (rotary positions).
- **Successors:** PaLM 2; [LLaMA](llama.md) (SwiGLU, no biases), [Falcon](falcon.md) (whole block),
  [Gemma](gemma.md) (heads independent of the width).

## Strengths and weaknesses

### Strengths

- Simple block with little communication between devices and a very small cache for generation.
- Set the state of the art on many tasks at its time without fine-tuning.
- The training is documented in detail, including roughly 20 jumps of the loss and how they were
  avoided.

### Weaknesses

- Weights and code are not public, so that the results cannot be repeated.
- By later findings on scaling, a model of this size should see far more than 780 billion tokens.
- Dense: all 540 billion parameters are used for every token, unlike in a mixture of experts.

## SiNND

```sinnd
import std.nn

layer DecoderBlock(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; heads: int,
                   head_dim: int, hidden: int, eps: float) -> (y: [N, T, D]) {
    """
    `y = x + MLP(LayerNorm(x)) + Attention(LayerNorm(x))` with one normalization (paper §2). All
    query heads share one key and value head (multi-query attention); nothing has a bias.
    """
    h = LayerNorm(x; eps, use_bias=false)
    q = Linear(h; out=heads * head_dim, use_bias=false)
    k = Linear(h; out=head_dim, use_bias=false)
    v = Linear(h; out=head_dim, use_bias=false)
    q = RotaryEmbedding(q, cos_cache, sin_cache; heads)
    k = RotaryEmbedding(k, cos_cache, sin_cache; heads=1)
    a = ScaledDotProductAttention(q, k, v; heads, kv_heads=1, causal=true)
    y = x + Linear(a; out=D, use_bias=false) + GatedMLP(h; hidden)
}

layer Decoder(x: [N, T, D]; layers: int, heads: int, head_dim: int, hidden: int, eps: float)
    -> (y: [N, T, D]) {
    """`layers` blocks with the same rotary angles and a final normalization."""
    positions = Expand(arange(T, step=1.0), [N, T])
    (cos_cache, sin_cache) = RotaryCache(positions; dim=head_dim)
    for i in 0:layers {
        x = DecoderBlock(x, cos_cache, sin_cache; heads, head_dim, hidden, eps)
    }
    y = LayerNorm(x; eps, use_bias=false)
}

model PaLM(@dtype(:int64) ids: [N, T]; vocab: int = 256000, dim: int = 4096, layers: int = 32,
           heads: int = 16, head_dim: int = 256, hidden: int = 16384, eps: float = 1e-6)
    -> (logits: [N, T, vocab]) {
    """
    PaLM 8B. `logits[:, t]` scores the token after `ids[:, t]`. The output layer is the token
    table, and the logits are scaled by `1 / √dim` (paper §5).
    """
    param words: [vocab, dim]
    y = Decoder(Gather(words, ids); layers, heads, head_dim, hidden, eps)
    logits = y / sqrt(dim) * words'
}

model PaLMGenerate(@dtype(:int64) prompt: [N, P]; vocab: int = 256000, dim: int = 4096,
                   layers: int = 32, heads: int = 16, head_dim: int = 256, hidden: int = 16384,
                   eps: float = 1e-6, max_new: int = 128, eos: int = 1)
    -> (output: [N, P + max_new]) {
    """
    Continues every prompt with the most probable tokens until the end token or by `max_new`
    tokens. The prompts of a batch have the same length.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, heads, head_dim, hidden, eps)
    tokens = Concat(prompt, Expand(arange(eos + 1, start=eos), [N, max_new]); axis=1)
    ended = full([N], false)
    step = arange(P + 1, start=P)
    while !All(ended), max=max_new {
        # the causal decoder reads the whole text again instead of keeping its keys and values
        y = Gather(decoder(Gather(words, tokens)), step[0] - 1; axis=1)
        token = Where(ended, eos, ArgMax(y / sqrt(dim) * words'; axis=-1))
        tokens = Where(arange(P + max_new) .== step, Unsqueeze(token, axis=1), tokens)
        ended = ended .| (token .== eos)
        step = step + 1
    }
    output = tokens
}
```

- **Fidelity:** faithful to the paper: PaLM 8B with 8,632,012,800 parameters (paper: 8.63B). `dim`,
  `layers`, `heads` and `hidden` give 62,495,662,080 and 540,356,474,880 parameters for the larger
  models (62.50B and 540.35B). The paper leaves some details open: the `eps` of the normalizations,
  the last normalization before the output, the pairs and the base of the rotary positions and the
  number of the end token. The block uses 1e-6, a last normalization, the two halves of a head with
  base 10,000, and 1. Left out: dropout of 0.1 in fine-tuning and the tokenizer.
- **Std ops:** `LayerNorm`, `Linear`, `RotaryEmbedding`, `ScaledDotProductAttention`, `GatedMLP`,
  `Expand`, `arange`, `RotaryCache`, `Gather`, `sqrt`, `Concat`, `full`, `All`, `Where`, `ArgMax`,
  `Unsqueeze`.
- **Local layers:** `DecoderBlock`, `Decoder`.
- **ONNX:** both models export with `sinnd-onnx` (536 and 23 nodes; the generation is a `Loop`). The
  weights exceed the 2 GiB of a protobuf file: use `--external-data` or `--weights inputs`. As there
  are no weights and no code, a small model with random weights was compared with an implementation
  of §2 and §5 of the paper: the logits agree within 4e-6, and 16 generated texts are equal.

## References

- **Paper:** Aakanksha Chowdhery, Sharan Narang, Jacob Devlin, Maarten Bosma, Gaurav Mishra, et al.,
  "PaLM: Scaling Language Modeling with Pathways", JMLR 2023. <https://arxiv.org/abs/2204.02311>
- **Code:** not published
- **Reference implementation:** none
- **Further reading:** Noam Shazeer, "Fast Transformer Decoding: One Write-Head is All You Need",
  2019 <https://arxiv.org/abs/1911.02150>; Noam Shazeer, "GLU Variants Improve Transformer", 2020
  <https://arxiv.org/abs/2002.05202>; Danny Driess et al., "PaLM-E: An Embodied Multimodal Language
  Model", 2023 <https://arxiv.org/abs/2303.03378>; Rohan Anil et al., "PaLM 2 Technical Report",
  2023 <https://arxiv.org/abs/2305.10403>
