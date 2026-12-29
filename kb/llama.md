---
name: LLaMA
aliases: [Llama 2, Llama 3]
authors: [Hugo Touvron, Thibaut Lavril, Gautier Izacard, Xavier Martinet, Marie-Anne Lachaux, et al.]
organization: [Meta]
published: 2023-02-27
field: language
tags: [transformer, decoder-only, autoregressive, rmsnorm, swiglu, rotary, grouped-query-attention, bias-free, pre-training, open-weights]
parameters:
  LLaMA-7B: 6.7B
  LLaMA-13B: 13.0B
  LLaMA-65B: 65.3B
  Llama 2 70B: 69.0B
  Llama 3 8B: 8.0B
  Llama 3 70B: 70.6B
  Llama 3.1 405B: 406B
  Llama 3.2 1B: 1.24B
license: Llama 2 and Llama 3 Community License
sinnd: faithful
---

# LLaMA

Meta's family of decoder-only language models with published weights. The first models showed that
smaller networks trained on more, publicly available text can match much larger ones: LLaMA-13B
beats the 175B model of [GPT-3](gpt.md) on most benchmarks. Their block became the usual one of open
language models.

## Purpose and applications

The scaling rules of the time minimized the cost of training for a given quality. The LLaMA paper
looks at the cost of use instead: a small model that was trained longer than these rules advise is
cheaper to run at the same quality. It also uses only public data, so that the models could be
shared with researchers.

Llama 2 adds chat models and a license for most commercial uses, Llama 3 a larger vocabulary, more
languages, up to 405 billion parameters and 128,000 tokens of context. The models run on hardware
from single computers to clusters and are the base of many fine-tuned ones. Other families such as
[Mistral](mistral.md) and [Qwen](qwen.md) use nearly the same architecture.

## Key innovations

- **Training small models longer**: the 7B model still improves after 1 trillion tokens, where the
  rules recommend about 200 billion for a 10B model (LLaMA, §1).
- **A fixed combination of known parts**: normalization of the inputs with RMSNorm, SwiGLU, rotary
  positions and no biases. None of them is new, but the published weights made this block a
  standard.
- **Open recipe for alignment**: Llama 2 describes in detail how the chat models are fine-tuned with
  human feedback.

## Architecture

A block adds attention over the RMS-normalized input, then a SwiGLU network over the again
normalized sum. Queries and keys are rotated by angles proportional to their position; nothing has a
bias, and the output layer is a matrix of its own. The first models have as many key and value heads
as query heads, and a SwiGLU width of `2/3 · 4d`, rounded up to a multiple of 256. Llama 2 34B and
70B and all Llama 3 models share 8 key and value heads among the query heads (grouped-query
attention). Reference variant: Llama 3 8B.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids | `[N, T]` |
| Embedding | token table | `[N, T, 4096]` |
| Block x32 | RMSNorm, causal attention, 32 query heads and 8 key and value heads of width 128, rotary positions, residual sum | `[N, T, 4096]` |
| | RMSNorm, SwiGLU network 4096 → 14336 → 4096, residual sum | `[N, T, 4096]` |
| Output | RMSNorm, linear layer | `[N, T, 128256]` |
| Generation | draw from the most probable tokens with a total probability of 0.9, append, repeat | `[N, P + max_new]` |

| Model | Blocks | Width | Query / key heads | SwiGLU width | Rotary base | Context |
|---|:--:|:--:|:--:|:--:|:--:|:--:|
| LLaMA-7B, Llama 2 7B | 32 | 4,096 | 32 / 32 | 11,008 | 10,000 | 2,048, 4,096 |
| LLaMA-65B | 80 | 8,192 | 64 / 64 | 22,016 | 10,000 | 2,048 |
| Llama 2 70B | 80 | 8,192 | 64 / 8 | 28,672 | 10,000 | 4,096 |
| Llama 3 8B | 32 | 4,096 | 32 / 8 | 14,336 | 500,000 | 8,192 |
| Llama 3 70B | 80 | 8,192 | 64 / 8 | 28,672 | 500,000 | 8,192 |
| Llama 3.1 405B | 126 | 16,384 | 128 / 8 | 53,248 | 500,000 | 128,000 |

From Llama 3.1 on, the low rotary frequencies are divided by 8 (by 32 in Llama 3.2 1B and 3B), so
that positions beyond the 8,192 tokens of the first training phase give angles the model has seen.

## Features

- Context of 2,048 (LLaMA), 4,096 (Llama 2), 8,192 (Llama 3) and 128,000 tokens (Llama 3.1 and
  later).
- LLaMA and Llama 2 use a SentencePiece vocabulary of 32,000 tokens; Llama 3 has 128,000 tokens and
  256 special ones, and needs fewer tokens for the same English text (3.94 instead of 3.17
  characters per token).
- Base models and models fine-tuned for chat, since Llama 3.1 also for the use of tools.
- The licenses allow commercial use with conditions and are not open-source licenses.

## Compute and data

- **Training data:** LLaMA: 1.0 (7B, 13B) and 1.4 trillion tokens (33B, 65B) of public data, mostly
  Common Crawl. Llama 2: 2 trillion tokens. Llama 3: about 15 trillion tokens.
- **Training cost:** LLaMA-65B: about 21 days on 2,048 A100 GPUs. Llama 2: 3.3 million A100 hours
  for all sizes. Llama 3 8B and 70B: 1.3 and 6.4 million H100 hours. Llama 3.1 405B: 3.8e25 FLOPs on
  up to 16,000 H100 GPUs.
- **Results**, base models on MMLU with 5 examples: LLaMA-7B 35.1%, 13B 46.9% and 65B 63.4%; Llama 2
  7B 45.3% and 70B 68.9%; Llama 3 8B 66.7% and 70B 79.5%; Llama 3.1 405B 85.2%.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Llama 2 | 2023 | 4,096 tokens of context, shared key and value heads in the large sizes, chat models | — |
| Code Llama | 2023 | Llama 2 trained further on code, up to 100,000 tokens of context, filling of gaps | — |
| Llama 3 | 2024 | 128,256 rows in the token table, 8 key and value heads, rotary base 500,000 | — |
| Llama 3.1 | 2024 | 405B model, 128,000 tokens of context with scaled rotary frequencies | — |
| Llama 3.2 1B, 3B | 2024 | Pruned and trained with outputs of larger models, output layer shared with the token table | — |
| TinyLlama | 2024 | 1.1B parameters with the architecture and tokenizer of Llama 2 | — |
| SmolLM2 | 2025 | 135M, 360M and 1.7B parameters, output layer shared with the token table, open data | — |
| Mistral 7B | 2023 | Sliding window attention | [Mistral 7B](mistral.md) |
| Qwen | 2023 | Biases in the query, key and value projections | [Qwen](qwen.md) |
| Llama 4 | 2025 | Mixture of experts, images as input | [Llama 4](llama-4.md) |

## Lineage

- **Predecessors:** [GPT-3](gpt.md), [PaLM](palm.md) (SwiGLU, no biases), [GPT-NeoX](gpt-neox.md)
  (rotary positions), Chinchilla (more tokens for smaller models).
- **Successors:** [Llama 4](llama-4.md); [Mistral 7B](mistral.md), [Qwen](qwen.md), [Phi-3](phi.md)
  and many other models with this block; [LLaVA](llava.md) uses its chat models for images,
  [Time-LLM](time-llm.md) the frozen 7B model for forecasts, and [Lag-Llama](lag-llama.md) is a
  small model of this kind for time series.

## Strengths and weaknesses

### Strengths

- Strong for its size; the weights can be downloaded in sizes from 1B to 405B.
- A simple block with wide support in software, so that new models of this form run without new
  code.
- Shared key and value heads reduce the cache for generation, to a quarter in the 8B, an eighth in
  the 70B and a sixteenth in the 405B model.

### Weaknesses

- Dense attention over all tokens and all parameters used for each token; the largest model needs
  several machines or strong quantization.
- The licenses have conditions, and the training data since Llama 2 is not described in detail.
- LLaMA 1 and 2 are weak in languages other than English and read at most 4,096 tokens.

## SiNND

```sinnd
import std.nn

layer Attention(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; heads: int,
                kv_heads: int, head_dim: int) -> (y: [N, T, D]) {
    """
    Causal self-attention with rotary positions: groups of `heads / kv_heads` query heads share
    one key and value head (grouped-query attention). No projection has a bias.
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

model LLaMA(@dtype(:int64) ids: [N, T]; vocab: int = 128256, dim: int = 4096, layers: int = 32,
            heads: int = 32, kv_heads: int = 8, head_dim: int = 128, hidden: int = 14336,
            eps: float = 1e-5, theta: float = 500000.0) -> (logits: [N, T, vocab]) {
    """Llama 3 8B. `logits[:, t]` scores the token after `ids[:, t]`."""
    param words: [vocab, dim]
    y = Decoder(Gather(words, ids); layers, heads, kv_heads, head_dim, hidden, eps, theta)
    logits = Linear(y; out=vocab, use_bias=false)
}

model LLaMAGenerate(@dtype(:int64) prompt: [N, P], @dtype(:int64) mask: [N, P];
                    vocab: int = 128256, dim: int = 4096, layers: int = 32, heads: int = 32,
                    kv_heads: int = 8, head_dim: int = 128, hidden: int = 14336,
                    eps: float = 1e-5, theta: float = 500000.0, max_new: int = 128,
                    temperature: float = 0.6, top_p: float = 0.9, eos: int = 128001)
    -> (output: [N, P + max_new]) {
    """
    Continues every prompt until <|end_of_text|> or by `max_new` tokens. Prompts of different
    lengths are padded on the right (`mask` 0): the loop starts behind the shortest one and
    keeps the given tokens of the longer ones, as `generation.py` does.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, heads, kv_heads, head_dim, hidden, eps, theta)
    let head = Linear(; out=vocab, use_bias=false)
    blank = Expand(arange(1), [N, max_new])
    given = Concat(mask, blank; axis=1) .== 1
    tokens = Where(given, Concat(prompt, blank; axis=1), eos)
    ended = full([N], false)
    step = Min(Sum(mask, axes=1); axes=0, keepdims=true)
    while !All(ended) .& (step[0] .< P + max_new), max=P + max_new {
        # the causal decoder reads the whole text again instead of keeping its keys and values
        y = Gather(decoder(Gather(words, tokens)), step[0] - 1; axis=1)
        token = SampleTopP(head(y); temperature, top_p)
        kept = Gather(given, step[0]; axis=1)
        token = Where(kept, Gather(tokens, step[0]; axis=1), Where(ended, eos, token))
        tokens = Where(arange(P + max_new) .== step, Unsqueeze(token, axis=1), tokens)
        ended = ended .| (!kept .& (token .== eos))
        step = step + 1
    }
    output = tokens
}
```

- **Fidelity:** faithful: Llama 3 8B with 8,030,261,248 parameters as in the released checkpoint,
  and the sampling of the official code. LLaMA 1 and 2 set the sizes of the table, `vocab=32000`,
  `theta=10000.0` and for LLaMA 1 `eps=1e-6`. The official code pairs neighboring channels for the
  rotation; the block pairs the halves of a head as the Hugging Face weights do, which differs only
  in the order of the rows of two matrices. Left out: the scaled frequencies of Llama 3.1 and later,
  the shared output layer of the small models, and the tokenizer. The sampler reads the whole text
  again in every step instead of keeping keys and values, which gives the same result.
- **Std ops:** `Linear`, `RotaryEmbedding`, `ScaledDotProductAttention`, `RMSNorm`, `GatedMLP`,
  `Expand`, `arange`, `RotaryCache`, `TopK`, `Softmax`, `CumSum`, `log`, `random_uniform_like`,
  `ArgMax`, `Where`, `Squeeze`, `GatherElements`, `Gather`, `Concat`, `full`, `Min`, `Sum`, `All`,
  `Unsqueeze`.
- **Local layers:** `Attention` (std `MultiHeadAttention` has no rotary positions), `DecoderBlock`,
  `Decoder`, `SampleTopP`.
- **ONNX:** both models export with `sinnd-onnx` (565 and 31 nodes; the generation is a `Loop`). The
  weights exceed the 2 GiB of a protobuf file: use `--external-data` or `--weights inputs`. The
  weights of Meta need a registration, so the released SmolLM2-135M, a model of the same
  architecture, was used: its logits agree with `transformers` within 2e-4 on values up to 39 for
  texts of up to 40 tokens. With equal random numbers, texts for six prompts of different lengths
  are equal to those of a transcription of `generation.py`. onnxruntime 1.32 has no opset 22 kernel
  for the random numbers, so export the sampler with `--opset 21` to run it there.

## References

- **Paper:** Hugo Touvron, Thibaut Lavril, Gautier Izacard, Xavier Martinet, Marie-Anne Lachaux, et
  al., "LLaMA: Open and Efficient Foundation Language Models", 2023.
  <https://arxiv.org/abs/2302.13971>
- **Paper (Llama 2):** Hugo Touvron, Louis Martin, Kevin Stone, et al., "Llama 2: Open Foundation
  and Fine-Tuned Chat Models", 2023. <https://arxiv.org/abs/2307.09288>
- **Paper (Llama 3):** Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri, et al., "The Llama 3 Herd
  of Models", 2024. <https://arxiv.org/abs/2407.21783>
- **Code:** <https://github.com/meta-llama/llama>, <https://github.com/meta-llama/llama3> and
  <https://github.com/meta-llama/llama-models>
- **Reference implementation:** `LlamaForCausalLM` in Hugging Face `transformers`; weights:
  <https://huggingface.co/meta-llama/Meta-Llama-3-8B>, SmolLM2:
  <https://huggingface.co/HuggingFaceTB/SmolLM2-135M>
- **Further reading:** Joshua Ainslie et al., "GQA: Training Generalized Multi-Query Transformer
  Models from Multi-Head Checkpoints", 2023 <https://arxiv.org/abs/2305.13245>; Baptiste Rozière et
  al., "Code Llama: Open Foundation Models for Code", 2023 <https://arxiv.org/abs/2308.12950>;
  Peiyuan Zhang et al., "TinyLlama: An Open-Source Small Language Model", 2024
  <https://arxiv.org/abs/2401.02385>; Loubna Ben Allal et al., "SmolLM2: When Smol Goes Big --
  Data-Centric Training of a Small Language Model", 2025 <https://arxiv.org/abs/2502.02737>
