---
name: Byte Latent Transformer
aliases: [BLT]
authors: [Artidoro Pagnoni, Ram Pasunuru, Pedro Rodriguez, John Nguyen, Benjamin Muller, et al.]
organization: [Meta, University of Washington, University of Chicago]
published: 2024-12-13
field: language
tags: [transformer, decoder-only, autoregressive, byte-level, tokenizer-free, dynamic-patching, cross-attention, sliding-window-attention, hash-embeddings, rmsnorm, swiglu, rotary, open-weights]
parameters:
  BLT-1B: 4.53B
license: CC BY-NC 4.0 (code), FAIR Noncommercial Research License (weights)
sinnd: faithful
---

# Byte Latent Transformer

A language model that reads and writes bytes instead of tokens. Small models at the input and output
group bytes into patches of variable length, and a large Transformer only works on the patches. With
the same computation in training it reaches the quality of Llama 3 with tokens.

## Purpose and applications

A fixed vocabulary of tokens has drawbacks: the model does not see the letters, errors and rare
languages are split into many tokens, and the vocabulary cannot be changed later. Models that
process every byte with full computation are too expensive. BLT spends the computation where the
next byte is hard to predict: a new patch starts there, and easy bytes join the current one.

It is a research model. It suits texts with errors, tasks with letters and sounds, and languages
with few training data.

## Key innovations

- **Patches by entropy**: a small language model for bytes predicts the next byte. Where its
  prediction is uncertain, a new patch begins.
- **Patch length as a new way to scale**: longer patches make the large Transformer run less often,
  so that it can have more parameters for the same computation. In the authors' tests this scales
  better than models with tokens.
- **Cross-attention between bytes and patches** and **hashed vectors for groups of 3 to 8 bytes**,
  which make small models at input and output sufficient.

## Architecture

The reference variant is the released BLT-1B. `M` is the number of patches.

| Stage | Operation | Output shape |
|---|---|---|
| Input | bytes | `[N, T]` |
| Patches | language model with 14 blocks of width 768; a patch starts where the entropy exceeds 1.335 | `[N, M]` |
| Embedding | vector of the byte plus those of the 3 to 8 last bytes from six hash tables | `[N, T, 1024]` |
| Local encoder | one block with 16 heads and a window of 512 bytes | `[N, T, 1024]` |
| Patch vectors | maximum over the bytes, projection, cross-attention to the bytes of the patch | `[N, M, 2048]` |
| Latent Transformer | 25 blocks with 16 heads and SwiGLU width 5,632 | `[N, M, 2048]` |
| Local decoder x9 | cross-attention of every byte to one patch, then a block with a window of 512 bytes | `[N, T, 1024]` |
| Output | RMSNorm, linear layer | `[N, T, 260]` |

A patch vector is split into two vectors of width 1,024 for the cross-attention. In the decoder, a
byte reads the output for the last patch that was complete before the next byte, so nothing depends
on later bytes. The 260 ids are the 256 bytes and four special ones.

The paper (Table 10) uses these sizes. Its parameter counts leave out the hash tables, which hold
3.07 of the 4.53 billion parameters of the released BLT-1B.

| Model | Encoder: blocks, width | Latent Transformer: blocks, width, parameters | Decoder: blocks, width | Vectors per patch |
|---|:--:|:--:|:--:|:--:|
| 400M | 1, 768 | 24, 1280, 470M | 7, 768 | 2 |
| 1B | 1, 1024 | 25, 2048, 1B | 9, 1024 | 2 |
| 2B | 1, 1024 | 26, 2560, 2B | 9, 1024 | 3 |
| 4B | 1, 1024 | 36, 3072, 4.1B | 9, 1024 | 3 |
| 8B | 1, 1280 | 32, 4096, 6.4B | 6, 1280 | 4 |

## Features

- Reads any text without a vocabulary; ids are bytes.
- The threshold sets the mean length of a patch, 4.5 bytes in the large run, and with it the
  computation.
- The latent Transformer can start from the weights of a trained model with tokens (tested with
  Llama 3.1).
- Weights of a model with 1 and one with 7 billion parameters are published.

## Compute and data

- **Training data:** 2 trillion tokens of the data of Llama 2 for the scaling tests, and 1 trillion
  tokens of public text for the 8B model.
- **Training cost:** not reported.
- **Results:** 8B model with entropy patches, in brackets Llama 3 8B trained on the same data: MMLU
  57.4% (58.1%), HellaSwag 80.6% (79.1%), HumanEval 35.4% (31.1%), mean of seven tests 61.1%
  (60.0%). Tasks with letters (CUTE): 54.1% (27.5%).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| BLT-Space | 2024 | New patch after every space; mean 58.0% in the same tests | — |
| MegaByte | 2023 | Patches of fixed length, no cross-attention | [MegaByte](megabyte.md) |
| SpaceByte | 2024 | Large blocks only run after spaces | — |

## Lineage

- **Predecessors:** [MegaByte](megabyte.md) (patches of bytes with a large and a small model),
  SpaceByte (patches of variable length), [LLaMA](llama.md) (blocks), [Perceiver](perceiver.md)
  (cross-attention to a few vectors).
- **Successors:** none among the sheets.

## Strengths and weaknesses

### Strengths

- Less sensitive to errors and changed capital letters than the same model with tokens.
- Up to 50% less computation in use if a small loss of quality is accepted.
- No tokenizer to train and maintain.

### Weaknesses

- Needs a second language model to find the patches.
- Patches of different length are difficult to process in batches.
- Large hash tables.
- Compared with tokens only up to 8 billion parameters and 1 trillion tokens; the weights may not be
  used commercially.

## SiNND

```sinnd
import std.nn

layer Attention(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; heads: int,
                window: int = nothing) -> (y: [N, T, D]) {
    """Causal self-attention with rotary positions, limited to the last `window` positions."""
    q = Linear(x; out=D, use_bias=false)
    k = Linear(x; out=D, use_bias=false)
    v = Linear(x; out=D, use_bias=false)
    q = RotaryEmbedding(q, cos_cache, sin_cache; heads, interleaved=true)
    k = RotaryEmbedding(k, cos_cache, sin_cache; heads, interleaved=true)
    y = Linear(ScaledDotProductAttention(q, k, v; heads, causal=true, window); out=D,
               use_bias=false)
}

layer Block(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; heads: int, hidden: int,
            eps: float, window: int = nothing) -> (y: [N, T, D]) {
    """Attention, then the SwiGLU network; each reads the RMS-normalized residual stream."""
    h = x + Attention(RMSNorm(x; eps), cos_cache, sin_cache; heads, window)
    y = h + GatedMLP(RMSNorm(h; eps); hidden)
}

layer CrossAttention(x: [N, Q, D], context: [N, S, D], allowed: [N, Q, S]; heads: int, eps: float)
    -> (y: [N, Q, D]) {
    """
    Attention between bytes and patches, without positions; `allowed` tells which pairs belong
    together. As in the official code the input is added twice; the paper has it once (eq. 6, 10).
    """
    q = Linear(RMSNorm(x; eps); out=D, use_bias=false)
    c = RMSNorm(context; eps)
    k = Linear(c; out=D, use_bias=false)
    v = Linear(c; out=D, use_bias=false)
    mask = Unsqueeze(Where(allowed, 0.0, -1e30), axis=1)
    y = 2.0 * x + Linear(ScaledDotProductAttention(q, k, v, mask; heads); out=D, use_bias=false)
}

layer ByteEmbedding(@dtype(:int64) bytes: [N, T]; vocab: int, buckets: int, dim: int)
    -> (y: [N, T, dim]) {
    """
    Adds to the vector of every byte those of the 3 to 8 bytes that end there (paper §3.2.1). A hash
    picks them from one table per length: the bytes are the digits of a number to a prime base,
    in 64-bit integers that overflow. In front of the text stand zeros.
    """
    y = Embedding(bytes; num=vocab, dim)
    padded = Concat(Expand(arange(1), [N, 7]), bytes; axis=1)              # 7 zeros in front
    hash = zeros_like(bytes)
    for back in 0:8 {
        hash = hash * 1000000007 + padded[:, 7 - back:T + 7 - back]
        if back >= 2 {
            y = y + Embedding(Mod(hash, buckets); num=buckets, dim)
        }
    }
}

layer LatentModel(@dtype(:int64) bytes: [N, T], @dtype(:int64) patch: [N, U]; patches: int,
                  vocab: int, buckets: int, dim: int, heads: int, hidden: int, encoder_layers: int,
                  decoder_layers: int, window: int, global_dim: int, global_layers: int,
                  global_heads: int, global_hidden: int, eps: float) -> (logits: [N, T, vocab]) {
    """
    The local encoder turns bytes into patches, the latent transformer predicts the next patch, and
    the local decoder turns the prediction into bytes. `patch[:, t]` is the patch of byte `t`; there
    is one entry more than bytes, since the next byte decides whether a patch is complete.
    """
    let k = global_dim ÷ dim                                 # vectors of a patch in the local models
    owner = FloorDiv(arange(patches * k), k)                 # their patches
    (cos_byte, sin_byte) = RotaryCache(Expand(arange(T, step=1.0), [N, T]); dim=dim / heads,
                                       theta=500000.0)
    (cos_patch, sin_patch) = RotaryCache(Expand(arange(patches, step=1.0), [N, patches]);
                                         dim=global_dim / global_heads, theta=500000.0)

    # local encoder: a patch starts as the maximum over its bytes and then attends to them
    h = ByteEmbedding(bytes; vocab, buckets, dim)
    for i in 0:encoder_layers {
        h = Block(h, cos_byte, sin_byte; heads, hidden, eps, window)
    }
    place = patch[:, 0:T] + Unsqueeze(arange(N), axis=1) * patches
    pooled = SegmentReduce(Rearrange(h, [N, T, D], [(N, T), D]), Rearrange(place, [N, T], [(N, T)]);
                           size=N * patches, reduction=:max)
    q = Linear(Rearrange(pooled, [(N, patches), D], [N, patches, D]); out=global_dim,
               use_bias=false)
    inside = Unsqueeze(owner, axis=1) .== Unsqueeze(patch[:, 0:T], axis=1)
    p = CrossAttention(Rearrange(q, [N, patches, (k, dim)], [N, (patches, k), dim]), h, inside;
                       heads, eps)

    # latent transformer
    z = Rearrange(p, [N, (patches, k), dim], [N, patches, (k, dim)])
    for i in 0:global_layers {
        z = Block(z, cos_patch, sin_patch; heads=global_heads, hidden=global_hidden, eps)
    }

    # local decoder: a byte reads the prediction for the patch of the next byte
    z = Rearrange(Linear(z; out=global_dim, use_bias=false), [N, patches, (k, dim)],
                  [N, (patches, k), dim])
    source = patch[:, 1:T + 1] - 1
    from_patch = Unsqueeze(source, axis=2) .== owner
    for i in 0:decoder_layers {
        h = CrossAttention(h, z, from_patch; heads, eps)
        h = Block(h, cos_byte, sin_byte; heads, hidden, eps, window)
    }
    logits = Linear(RMSNorm(h; eps); out=vocab, use_bias=false)
}

layer Patcher(@dtype(:int64) bytes: [N, T]; vocab: int, dim: int, layers: int, heads: int,
              hidden: int, window: int, eps: float, threshold: float) -> (patch: [N, T + 1]) {
    """
    A small language model for bytes: a new patch starts where the entropy of its prediction for
    the next byte exceeds `threshold`, and at the first two bytes. Returns the patch of every byte
    and of the byte after the text.
    """
    x = Embedding(bytes; num=vocab, dim)
    (cos_cache, sin_cache) = RotaryCache(Expand(arange(T, step=1.0), [N, T]); dim=dim / heads)
    for i in 0:layers {
        x = Block(x, cos_cache, sin_cache; heads, hidden, eps, window)
    }
    log_p = LogSoftmax(Linear(RMSNorm(x; eps); out=vocab, use_bias=false); axis=-1)
    entropy = -Sum(exp(log_p) .* log_p; axes=-1)
    starts = Where((entropy .> threshold) .| (arange(T) .== 0), 1, 0)
    patch = Concat(Expand(arange(1), [N, 1]), CumSum(starts; axis=1); axis=1)
}

model BLT(@dtype(:int64) bytes: [N, T], @dtype(:int64) patch_lengths: [N, M]; vocab: int = 260,
          buckets: int = 500002, dim: int = 1024, heads: int = 16, hidden: int = 2816,
          encoder_layers: int = 1, decoder_layers: int = 9, window: int = 512,
          global_dim: int = 2048, global_layers: int = 25, global_heads: int = 16,
          global_hidden: int = 5632, eps: float = 1e-5) -> (logits: [N, T, vocab]) {
    """
    BLT-1B. `logits[:, t]` scores the byte after `bytes[:, t]`; the ids are the byte values plus 4.
    `patch_lengths` counts the bytes of every patch, the byte after the text included.
    """
    ends = CumSum(patch_lengths; axis=1)
    before = Unsqueeze(ends, axis=1) .<= Unsqueeze(arange(T + 1), axis=1)
    logits = LatentModel(bytes, Sum(Where(before, 1, 0); axes=-1); patches=M, vocab, buckets, dim,
                         heads, hidden, encoder_layers, decoder_layers, window, global_dim,
                         global_layers, global_heads, global_hidden, eps)
}

model BLTPatcher(@dtype(:int64) bytes: [N, T]; vocab: int = 260, patcher_dim: int = 768,
                 patcher_layers: int = 14, patcher_heads: int = 12, patcher_hidden: int = 2048,
                 threshold: float = 1.335442066192627, window: int = 512, eps: float = 1e-5)
    -> (patch: [N, T + 1]) {
    """The entropy model of BLT with 100 million parameters: the patch of every byte."""
    patch = Patcher(bytes; vocab, dim=patcher_dim, layers=patcher_layers, heads=patcher_heads,
                    hidden=patcher_hidden, window, eps, threshold)
}

model BLTGenerate(@dtype(:int64) prompt: [N, P]; vocab: int = 260, buckets: int = 500002,
                  dim: int = 1024, heads: int = 16, hidden: int = 2816, encoder_layers: int = 1,
                  decoder_layers: int = 9, window: int = 512, global_dim: int = 2048,
                  global_layers: int = 25, global_heads: int = 16, global_hidden: int = 5632,
                  eps: float = 1e-5, patcher_dim: int = 768, patcher_layers: int = 14,
                  patcher_heads: int = 12, patcher_hidden: int = 2048,
                  threshold: float = 1.335442066192627, max_new: int = 128, eos: int = 2)
    -> (output: [N, P + max_new]) {
    """
    Continues every prompt with the most probable bytes until the end token or by `max_new` bytes.
    The prompts of a batch have the same length and start with <bos>. The number of patches is
    only known at run time, so there are as many slots as bytes; empty ones have no effect.
    """
    let patcher = Patcher(; vocab, dim=patcher_dim, layers=patcher_layers, heads=patcher_heads,
                          hidden=patcher_hidden, window, eps, threshold)
    let predictor = LatentModel(; patches=P + max_new + 1, vocab, buckets, dim, heads, hidden,
                                encoder_layers, decoder_layers, window, global_dim, global_layers,
                                global_heads, global_hidden, eps)
    tokens = Concat(prompt, Expand(arange(eos + 1, start=eos), [N, max_new]); axis=1)
    ended = full([N], false)
    step = arange(P + 1, start=P)
    while !All(ended), max=max_new {
        # no part looks ahead, so the bytes behind `step` do not matter
        logits = Gather(predictor(tokens, patcher(tokens)), step[0] - 1; axis=1)
        token = Where(ended, eos, ArgMax(logits; axis=-1))
        tokens = Where(arange(P + max_new) .== step, Unsqueeze(token, axis=1), tokens)
        ended = ended .| (token .== eos)
        step = step + 1
    }
    output = tokens
}
```

- **Fidelity:** faithful: the released BLT-1B with 4,533,879,808 parameters and its entropy model
  with 99,512,064, together 4,633,391,872. The official code adds the input of a cross-attention
  twice; the paper has it once. The hash of the official code overflows in 64-bit integers, and the
  block does so, too. The paper divides the sum of the byte vectors by their number; the code does
  not. The official code also separates documents at end tokens; the block expects one document per
  text. `BLTGenerate` finds the patches again for every byte and processes the whole text, which
  gives the same result as the official program. Left out: sampling and patches by other rules.
- **Std ops:** `Linear`, `RotaryEmbedding`, `ScaledDotProductAttention`, `RMSNorm`, `GatedMLP`,
  `Unsqueeze`, `Where`, `Embedding`, `Concat`, `Expand`, `arange`, `zeros_like`, `Mod`, `FloorDiv`,
  `RotaryCache`, `SegmentReduce`, `Rearrange`, `LogSoftmax`, `Sum`, `exp`, `CumSum`, `full`, `All`,
  `Gather`, `ArgMax`.
- **Local layers:** `Attention`, `Block`, `CrossAttention`, `ByteEmbedding`, `LatentModel`,
  `Patcher`.
- **ONNX:** all three models export with `sinnd-onnx` (1,115, 638 and 24 nodes; the generation is a
  `Loop`). The hash needs integers that overflow, as those of onnxruntime do. The weights of `BLT`
  and `BLTGenerate` exceed the 2 GiB of a protobuf file: use `--external-data` or
  `--weights inputs`. With the released weights the logits agree with `transformers` within 7e-5 on
  values up to 16 for texts of 49 and 141 bytes, the patches are equal, and so is a generated text
  of 24 bytes. A small model with random weights agrees with `transformers` within 1e-5 on values up
  to 9 for texts of up to 90 bytes, longer than its window, the patches are equal, and so are 8
  generated texts.

## References

- **Paper:** Artidoro Pagnoni, Ram Pasunuru, Pedro Rodriguez, John Nguyen, Benjamin Muller, et al.,
  "Byte Latent Transformer: Patches Scale Better Than Tokens", 2024.
  <https://arxiv.org/abs/2412.09871>
- **Code:** <https://github.com/facebookresearch/blt>
- **Reference implementation:** `BltForCausalLM` in Hugging Face `transformers`; weights:
  <https://huggingface.co/facebook/blt-1b> and, converted, <https://huggingface.co/itazap/blt-1b-hf>
- **Further reading:** Lili Yu et al., "MEGABYTE: Predicting Million-byte Sequences with Multiscale
  Transformers", 2023 <https://arxiv.org/abs/2305.07185>; Kevin Slagle, "SpaceByte: Towards Deleting
  Tokenization from Large Language Modeling", 2024 <https://arxiv.org/abs/2404.14408>
