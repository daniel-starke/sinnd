---
name: Mistral 7B
aliases: [Mistral-7B-v0.1]
authors: [Albert Q. Jiang, Alexandre Sablayrolles, Arthur Mensch, Chris Bamford, Devendra Singh Chaplot, et al.]
organization: [Mistral AI]
published: 2023-09-27
field: language
tags: [transformer, decoder-only, autoregressive, sliding-window-attention, grouped-query-attention, rolling-cache, rmsnorm, swiglu, rotary, open-weights]
parameters:
  Mistral 7B: 7.24B
license: Apache-2.0
sinnd: faithful
---

# Mistral 7B

A decoder-only language model with the block of [LLaMA](llama.md), shared key and value heads and
attention that is limited to the last 4,096 tokens. It beats the almost twice as large Llama 2 13B
on all benchmarks of its paper and needs a cache of constant size for texts of any length.

## Purpose and applications

The paper is about models that are cheap to run: besides the quality for a given training cost, the
cost of generation decides what can be used in practice. Mistral 7B combines two measures for this,
grouped-query attention for a small and fast cache and sliding window attention for long texts, with
a training whose details are not published.

With its free license and moderate size it became a common base for fine-tuned chat models and
assistants. The paper also shows its use for checking texts for unwanted content.

## Key innovations

- **Sliding window attention in a language model**: each token attends to the last 4,096 tokens
  only. Information from further back arrives through the layers: after 32 of them the last token
  can depend on about 131,000 tokens. The pattern itself comes from the
  [Sparse Transformer](sparse-transformer.md) and [Longformer](longformer.md).
- **Rolling buffer**: the keys and values of token `i` are stored at place `i mod 4096`, where they
  replace those that no later token can see. For 32,000 tokens this takes an eighth of the memory
  (§2).
- **Reading the prompt in pieces**: long prompts are processed in chunks of the size of the window,
  which limits the memory (§2).

## Architecture

The network is that of [LLaMA](llama.md): blocks with attention and a SwiGLU network, each after an
RMSNorm, rotary positions, no biases and a separate output layer. 32 query heads share 8 key and
value heads, and the causal mask also hides all tokens that are 4,096 or more places back.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids | `[N, T]` |
| Embedding | token table | `[N, T, 4096]` |
| Block x32 | RMSNorm, causal attention over the last 4,096 tokens, 32 query heads and 8 key and value heads of width 128, rotary positions, residual sum | `[N, T, 4096]` |
| | RMSNorm, SwiGLU network 4096 → 14336 → 4096, residual sum | `[N, T, 4096]` |
| Output | RMSNorm, linear layer | `[N, T, 32000]` |
| Generation | one token per step with the rolling buffer of keys and values | buffers `[32, N, 4096, 1024]` |

## Features

- Constant memory and constant computation per generated token once the window is full: 512 MB for
  the buffers of one text with 16-bit numbers.
- The paper gives a context length of 8,192 tokens. Later versions have no window and 32,768 tokens.
- SentencePiece vocabulary of 32,000 tokens.
- Weights and code under the Apache 2.0 license; a variant is fine-tuned for instructions.

## Compute and data

- **Training data:** not published.
- **Training cost:** not published.
- **Results** (Mistral 7B and Llama 2 13B in the evaluation of the authors): MMLU 60.1% and 55.6%,
  HellaSwag 81.3% and 80.7%, GSM8K 52.2% and 34.3%, HumanEval 30.5% and 18.9%. The variant for
  instructions scores 6.84 on MT-Bench, Llama 2 13B Chat 6.65.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Mistral 7B Instruct | 2023 | Fine-tuned on public instruction data sets | — |
| Mistral 7B v0.3 | 2024 | No sliding window, 32,768 tokens in the vocabulary, rotary base 1,000,000 | — |
| Mixtral 8x7B | 2023 | Eight experts instead of the feed-forward network, no sliding window | [Mixtral](mixtral.md) |

## Lineage

- **Predecessors:** [LLaMA](llama.md) (block), [Sparse Transformer](sparse-transformer.md) and
  [Longformer](longformer.md) (attention window), grouped-query attention (Ainslie et al. 2023).
- **Successors:** [Mixtral](mixtral.md); models that alternate between a window and full attention,
  such as [Gemma 2](gemma.md).

## Strengths and weaknesses

### Strengths

- Strong for 7 billion parameters, in particular for reasoning, mathematics and code.
- Fast generation with bounded memory for long texts.
- Free license.

### Weaknesses

- Details further back than the window reach a token only through intermediate tokens and can get
  lost. Later versions dropped the window.
- Knowledge stays limited by the size: on knowledge questions it is only on par with Llama 2 13B.
- Nothing is known about the training data.

## SiNND

```sinnd
import std.nn

layer Attention(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; heads: int,
                kv_heads: int, head_dim: int, window: int) -> (y: [N, T, D]) {
    """
    Causal self-attention with rotary positions: groups of `heads / kv_heads` query heads share
    one key and value head (grouped-query attention), and a token sees only the last `window`
    tokens, itself included (sliding window attention). No projection has a bias.
    """
    q = Linear(x; out=heads * head_dim, use_bias=false)
    k = Linear(x; out=kv_heads * head_dim, use_bias=false)
    v = Linear(x; out=kv_heads * head_dim, use_bias=false)
    q = RotaryEmbedding(q, cos_cache, sin_cache; heads)
    k = RotaryEmbedding(k, cos_cache, sin_cache; heads=kv_heads)
    a = ScaledDotProductAttention(q, k, v; heads, kv_heads, causal=true, window)
    y = Linear(a; out=D, use_bias=false)
}

layer CachedAttention(x: [N, 1, D], cos_cache: [N, 1, R], sin_cache: [N, 1, R],
                      old_keys: [N, W, K], old_values: [N, W, K], slot: [W, 1], mask: [1, W];
                      heads: int, kv_heads: int, head_dim: int)
    -> (y: [N, 1, D], keys: [N, W, K], values: [N, W, K]) {
    """
    `Attention` for one new token: its key and value replace the oldest entry of the rolling
    buffer, the one where `slot` is true, and it attends to the filled entries.
    """
    q = Linear(x; out=heads * head_dim, use_bias=false)
    k = Linear(x; out=kv_heads * head_dim, use_bias=false)
    v = Linear(x; out=kv_heads * head_dim, use_bias=false)
    q = RotaryEmbedding(q, cos_cache, sin_cache; heads)
    k = RotaryEmbedding(k, cos_cache, sin_cache; heads=kv_heads)
    keys = Where(slot, k, old_keys)
    values = Where(slot, v, old_values)
    a = ScaledDotProductAttention(q, keys, values, mask; heads, kv_heads)
    y = Linear(a; out=D, use_bias=false)
}

model Mistral(@dtype(:int64) ids: [N, T]; vocab: int = 32000, dim: int = 4096, layers: int = 32,
              heads: int = 32, kv_heads: int = 8, head_dim: int = 128, hidden: int = 14336,
              window: int = 4096, eps: float = 1e-5, theta: float = 10000.0)
    -> (logits: [N, T, vocab]) {
    """Mistral 7B. `logits[:, t]` scores the token after `ids[:, t]`."""
    param words: [vocab, dim]
    x = Gather(words, ids)
    positions = Expand(arange(T, step=1.0), [N, T])
    (cos_cache, sin_cache) = RotaryCache(positions; dim=head_dim, theta)
    for i in 0:layers {
        h = RMSNorm(x; eps)
        x = x + Attention(h, cos_cache, sin_cache; heads, kv_heads, head_dim, window)
        x = x + GatedMLP(RMSNorm(x; eps); hidden)
    }
    logits = Linear(RMSNorm(x; eps); out=vocab, use_bias=false)
}

model MistralGenerate(@dtype(:int64) prompt: [N, P]; vocab: int = 32000, dim: int = 4096,
                      layers: int = 32, heads: int = 32, kv_heads: int = 8, head_dim: int = 128,
                      hidden: int = 14336, window: int = 4096, eps: float = 1e-5,
                      theta: float = 10000.0, max_new: int = 128, eos: int = 2)
    -> (output: [N, P + max_new]) {
    """
    Continues every prompt with the most probable tokens until </s> or by `max_new` tokens. Every
    step reads one token and keeps the keys and values of the last `window` tokens per layer; the
    prompt is read the same way, which gives the result of the paper's pre-filling in chunks.
    The prompts of a batch have the same length.
    """
    param words: [vocab, dim]
    tokens = Concat(prompt, Expand(arange(eos + 1, start=eos), [N, max_new]); axis=1)
    keys = zeros([layers, N, window, kv_heads * head_dim])
    values = zeros([layers, N, window, kv_heads * head_dim])
    ended = full([N], false)
    step = arange(1)                                                    # tokens in the buffer
    while !All(ended) .& (step[0] .< P + max_new - 1) {
        x = Gather(words, Gather(tokens, step; axis=1))                 # [N, 1, dim]
        (cos_cache, sin_cache) = RotaryCache(Expand(Unsqueeze(step, axis=0) + 0.0, [N, 1]);
                                             dim=head_dim, theta)
        entry = arange(window)
        slot = Unsqueeze(entry .== Mod(step, window), axis=-1)
        mask = Unsqueeze(Where(entry .<= step, 0.0, -inf), axis=0)
        (new_keys, new_values) = for i in 0:layers {
            h = RMSNorm(x; eps)
            (a, k, v) = CachedAttention(h, cos_cache, sin_cache, keys[i], values[i], slot, mask;
                                        heads, kv_heads, head_dim)
            x = x + a
            x = x + GatedMLP(RMSNorm(x; eps); hidden)
            yield (k, v)
        }
        keys = Stack(new_keys...)
        values = Stack(new_values...)
        best = ArgMax(Linear(RMSNorm(x; eps); out=vocab, use_bias=false)[:, 0]; axis=-1)
        step = step + 1
        given = step[0] .< P
        next = Where(given, Gather(tokens, step[0]; axis=1), Where(ended, eos, best))
        tokens = Where(arange(P + max_new) .== step, Unsqueeze(next, axis=1), tokens)
        ended = ended .| (!given .& (next .== eos))
    }
    output = tokens
}
```

- **Fidelity:** faithful: Mistral 7B v0.1 with 7,241,732,096 parameters as in the released
  checkpoint. A window of 4,096 includes the token itself, as in the official code and in the
  rolling buffer. `MistralGenerate` keeps the buffer of the paper but reads the prompt token by
  token instead of in chunks, which gives the same result. Left out: sampling, prompts of different
  lengths and the tokenizer.
- **Std ops:** `Linear`, `RotaryEmbedding`, `ScaledDotProductAttention`, `Where`, `Gather`,
  `Expand`, `arange`, `RotaryCache`, `RMSNorm`, `GatedMLP`, `Concat`, `zeros`, `full`, `All`,
  `Unsqueeze`, `Mod`, `Stack`, `ArgMax`.
- **Local layers:** `Attention` (std `MultiHeadAttention` has neither rotary positions nor a
  window), `CachedAttention`.
- **ONNX:** both models export with `sinnd-onnx` (1,577 and 33 nodes; the generation is a `Loop`).
  The attention with a window becomes single operations, since the ONNX op has none. The weights
  exceed the 2 GiB of a protobuf file: use `--external-data` or `--weights inputs`. A small model
  with random weights and a window of 6 agrees with `transformers` within 2e-5 on values up to 8 for
  texts of up to 40 tokens. The texts generated with the rolling buffer, 25 tokens each, equal those
  of `transformers`, which reads the whole text in every step.

## References

- **Paper:** Albert Q. Jiang, Alexandre Sablayrolles, Arthur Mensch, Chris Bamford, Devendra Singh
  Chaplot, et al., "Mistral 7B", 2023. <https://arxiv.org/abs/2310.06825>
- **Code:** <https://github.com/mistralai/mistral-inference>
- **Reference implementation:** `MistralForCausalLM` in Hugging Face `transformers` with the
  released weights <https://huggingface.co/mistralai/Mistral-7B-v0.1>
- **Further reading:** announcement, 2023 <https://mistral.ai/news/announcing-mistral-7b>; Joshua
  Ainslie et al., "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head
  Checkpoints", 2023 <https://arxiv.org/abs/2305.13245>
