---
name: MEGABYTE
aliases: [MegaByte, Multiscale Transformer]
authors: [Lili Yu, Dániel Simig, Colin Flaherty, Armen Aghajanyan, Luke Zettlemoyer, et al.]
organization: [Meta AI, Augment Computing]
published: 2023-05-12
venue: NeurIPS 2023
field: language
fields: [sequence, generative/image, audio]
tags: [byte-level, multiscale, patch-hierarchy, long-context, decoder-only, language-model, autoregressive, tokenization-free]
parameters:
  MEGABYTE (text): 1.02B (758M global, 262M local)
  MEGABYTE (ImageNet 64): 3.05B (2.7B global, 350M local)
  MEGABYTE (ImageNet 640): 208M (125M global, 83M local)
  MEGABYTE (audio): 475M (350M global, 125M local)
sinnd: simplified
---

# MEGABYTE

MEGABYTE models a long byte sequence on two scales: a patch embedder cuts it into fixed-size
patches, a large *global* transformer contextualizes the patch representations, and a small *local*
transformer predicts the bytes inside a patch from the global output and the bytes before them.
Instead of attending over all T bytes it attends over the T/P patches and over the P bytes inside
one patch, and it matches a subword Transformer-XL on PG-19, matches the state of the art in density
estimation on ImageNet 64 and models raw audio files.

## Purpose and applications

Tokenization teaches a language model the statistics of a preprocessor instead of the statistics of
text: rare words split unpredictably, character-level tasks get harder, and the vocabulary is fixed
per language. Training on bytes removes all of it, but the cost is severe — every byte needs the
whole feed-forward network, and attention over a million bytes is out of reach. MEGABYTE exploits
the fact that most bytes are easy once the bytes before them are known: completing "unbel" with
"ievable" needs little more than the patch so far, which a small model can learn, while the large
model only has to choose what the patch is about once per P bytes.

That makes the architecture a single decoder for any byte stream and the paper applies it to three:
long text (books, stories, arXiv, source code), images read as byte files (a pixel block forms a
patch) and 16 kHz, 16-bit audio files (32k bytes per second), each with a byte softmax of 256
values. SpaceByte and the [Byte Latent Transformer](byte-latent-transformer.md) take up the split
into a global and local models with patches of varying length.

## Key innovations

- **Two-scale decoder** (Section 2.2, Eq. 1-6). Bytes are embedded with `E_global-embed` and byte
  positions `E_pos`, cut into patches of `P` bytes whose embeddings are concatenated to `P · D_G`
  channels, and the global transformer runs over the `K = T / P` patches. Its output at patch `k` is
  split into `P` slices of `D_G` channels, each projected by `w_GL` to the local width `D_L` and
  added to the local embedding of the previous byte; the local transformer then predicts the patch's
  bytes. The joint patch distribution is factored through a model of the bytes instead of a
  `256^P`-way softmax, which is tractable for very small patches only, and unlike independent
  predictions it keeps the dependence between the bytes of a patch.
- **Causal shifts instead of masks** (Eq. 2-4 and Appendix B). Both inputs are the sequence shifted
  and padded with a learned embedding: the global input starts with a whole patch of padding and
  drops the last patch, the local input starts every patch with one padding byte. One forward pass
  therefore trains every patch at once, with ordinary causal attention inside each model; no
  patch-level mask or special kernel is needed.
- **Sub-quadratic attention** (Section 3.1). The global model costs `O(T²/P²)`, the local models
  `O(T · P)`, so the patch size balances the two, and `P ∝ T^(1/3)` gives `O(T^(4/3))`. At `P = 8`
  the paper estimates fewer FLOPs than for a Transformer and a Linear Transformer, for texts of up
  to 1M tokens and models of up to 173B parameters.
- **Per-patch feed-forward layers** (Section 3.2). The global parameters are applied once per patch,
  so the global model can be much larger than a per-byte model at the same compute (`P` times fewer
  positions), and decoding needs `O(L_global + P · L_local)` serial layer evaluations per patch
  instead of `O(P · (L_global + L_local))`.
- **One architecture for text, images and audio** (Sections 5-7, Appendix D.1): images with a patch
  scan in which a small pixel square's bytes form a patch (2x2 pixels at `P = 12`, 8x8 at
  `P = 192`), audio as the raw 16-bit PCM bytes, without a codec.
- **Extensions** (Section 2.3): attention of the local model to the last places of the previous
  patch, which the models of the experiments use, a causal-convolutional patch encoder for
  translation invariance, and strided inference, which runs the model twice with the input offset by
  `P / 2` and keeps the first half of every patch.

## Architecture

MEGABYTE is a decoder over patches whose local heads emit bytes. Reference variant: the
compute-controlled text model of Table 12 — 8,192 bytes of context, patch size 8, a 14-block global
model of width 2,048 (`= 8 · 256`) and an 18-block local model of width 1,024 with attention to the
previous patch, both pre-norm with ReLU and trained for 80B bytes against a byte Transformer and
PerceiverAR of the same compute.

| Stage | Operation | Output shape |
|---|---|---|
| Input | raw bytes, up to 8,192, in `K` patches of 8 | `[N, T]` |
| Byte embedder | 256x256 table plus one learned position per byte | `[N, 8K, 256]` |
| Patch embedder | learned pad patch in front, whole patches of 8 bytes, embeddings concatenated | `[N, K, 2048]` |
| Global model | 14 pre-norm blocks, 32 heads of 64, feed-forward 8,192, causal over the patches | `[N, K, 2048]` |
| Global readout | each patch split into 8 slices of 256 channels, all projected to 1,024 | `[N, K, 8, 1024]` |
| Local input | plus the local embedding of the previous byte, pad at the start of a patch | `[N, K, 8, 1024]` |
| Local model | 18 pre-norm blocks over the 8 positions of every patch, 16 heads, causal, with keys and values of the previous patch | `[N, K, 8, 1024]` |
| Output | tied 1,024x256 local embedding and a softmax over 256 bytes | `[N, T, 256]` |

The shift makes every position a next-byte prediction: position `t = k · P + p` reads patches
`0..k-1` in the global model (its output at patch `k` is the input patch `k-1`), byte `t - 1`
through the local embedding (or the pad byte when `p = 0`), and predicts byte `t`. Training runs the
`K` copies of the local model as one batch, and generation runs them one patch at a time while the
global model advances once per patch.

## Features

- **Tokenizer-free at 256 symbols**: any file is a valid input, with no vocabulary, no
  out-of-vocabulary tokens and no language-specific preprocessing; the output head shares the local
  embedding table.
- **Context**: 8,192 bytes for text, 12,288 / 196,608 / 1,228,800 bytes for images of 64, 256 and
  640 pixels, 524,288 bytes (16 seconds) for audio. On text the likelihood keeps rising over the
  whole window of 8K bytes; a window of 16K did not improve it further.
- **A parameter/compute knob**: at the same compute, quality improves when parameters move from the
  local to the global model (Table 10: 350M/290M, 760M/262M and 1.3B/218M give 1.014, 1.002 and
  0.991 bpb on PG-19), which is what makes the model wider than a per-byte transformer.
- **Faster decoding** (Table 6): a 1.3B/218M MEGABYTE generates 8,192 bytes in 93 s against 132 s
  for a 350M Transformer, 40% faster with four times the parameters, because the global model runs
  once per 8 bytes.
- **Patch size is not critical**: on ImageNet 256 patch sizes of 48, 192 and 768 give 3.178, 3.158
  and 3.186 bpb at matched compute (Table 9), but the best value differs by modality.
- **Inference-time quality knobs**: a sliding window (2x cost) and strided inference (2x cost) lower
  PG-19 bpb from 0.9079 to 0.8918 and 0.8926, and to 0.8751 together (Table 8).
- **No released code or weights**: the paper only has pseudocode; `lucidrains/MEGABYTE-pytorch` is
  an independent implementation.

## Compute and data

- **Training data:** PG-19 (10.1 GB), Stories (21.3 GB), Books (79.7 GB), arXiv (91.5 GB) and a code
  corpus (353.7 GB) for text; ImageNet for density estimation; 2 TB (about 18,000 hours) of 16 kHz,
  16-bit audio for the audio model. The controlled comparison trains every model for 80B bytes, the
  PG-19 scaling study for 400B bytes, and the 2.7B/350M ImageNet 64 model for 1.4T tokens.
- **Training recipe** (Appendix A.1): pre-norm with ReLU, dropout 0.1 (none on embeddings), weight
  decay 0.1, gradient clipping at norm 1.0, Adam with `β = (0.9, 0.98)`, polynomial decay after 500
  warmup updates, and weights initialized `N(0, 0.006)` truncated at two standard deviations; mixed
  precision and fairscale sharding. The paper reports no GPU hours except that the ImageNet 64 model
  took less than half of the best PerceiverAR run.
- **Results:** controlled bytes-per-byte on PG-19, Stories, Books, arXiv and Code (Table 2):
  MEGABYTE 1.000, 0.978, 1.007, 0.678, 0.411 against 1.057, 1.064, 1.097, 0.816, 0.575 for a 320M
  byte Transformer and 1.104, 1.070, 1.104, 0.791, 0.546 for a 248M PerceiverAR. PG-19 at 400B
  bytes: 36.4 test and 42.8 validation word-level perplexity (Table 3), against 36.3 / 45.5 for
  Transformer-XL-32k, 33.6 / 43.4 for Compressive Transformer and 28.9 / 45.9 for PerceiverAR
  (subword, not compute-matched). ImageNet 64: 3.40 bpb, equal to PerceiverAR and better than
  Combiner (3.42) and Routing Transformer (3.43) at half the GPU hours (Table 4). ImageNet
  resolutions (Table 5): 3.52, 3.158 and 2.282 bpb at 64, 256 and 640 against 3.55, 3.373 and 2.345
  for compute-matched PerceiverAR. Audio: 3.477 bpb against 3.543 and 3.567 (Section 7).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| w/o local model | 2023 | the global model predicts bytes directly, at patch 4 and 2.3B parameters; 1.263 bpb on arXiv against 0.687 | — |
| w/o global model | 2023 | a 350M local model alone over 8-byte patches; 1.373 bpb on arXiv | — |
| w/o cross-patch attention | 2023 | the local model sees its own patch only (921M global, 350M local for text); 0.6781 against 0.6871 bpb on arXiv, but worse on audio (3.481 against 3.477) and ImageNet 256 (3.259 against 3.158) | — |
| w/ CNN encoder | 2023 | §2.3.1: causal convolutions of width 3, 5 and 7 make the byte features translation invariant before patching; 3.475 audio and 3.155 ImageNet 256 against 3.477 and 3.158 | — |
| Strided inference | 2023 | §2.3.3: two passes offset by `P / 2`, the first half of each patch kept; 0.8926 against 0.9079 bpb at 2x the cost | — |
| SpaceByte | 2024 | patches are cut at word boundaries (spacelike bytes) rather than every `P` bytes, one more local model before the global model and longer local windows | — |
| Byte Latent Transformer | 2024 | entropy patching with 6 to 8-byte patches, local encoder and decoder around an 8B global transformer | [Byte Latent Transformer](byte-latent-transformer.md) |

## Lineage

- **Predecessors:** the [Transformer](transformer.md) decoder, the patchification of the
  [Vision Transformer](vision-transformer.md), and [PerceiverAR](perceiver.md) (Hawthorne et al.,
  2022), which cross-attends from a few latents into a long context and was the compute-matched
  baseline.
- **Successors:** SpaceByte, which replaces the fixed patch grid with word boundaries and adds a
  local model before the global one, and the [Byte Latent Transformer](byte-latent-transformer.md),
  whose entropy patcher and local encoder/decoder run the same two-scale idea dynamically at 8B
  parameters.

## Strengths and weaknesses

### Strengths

- Byte-level modeling without the usual quality loss: clearly better than byte-level Transformers
  and PerceiverAR at matched compute, competitive with subword models on PG-19, density estimation
  on ImageNet 64 at the state of the art and half the compute of PerceiverAR, and one architecture
  for text, images and audio bytes.
- Sub-quadratic cost outside the patches, `O(T^(4/3))` at the optimal patch size, which reaches
  sequences of 1.2M bytes in a single forward pass.
- Parameters concentrate in the global model, which is evaluated once per patch: better perplexity
  for the same compute and 40% faster generation than a smaller Transformer over bytes.
- Simple to implement and train: ordinary pre-norm transformers at two scales, causal shifts instead
  of custom masks, no tokenizer to keep in sync with the model.

### Weaknesses

- Fixed patch boundaries are an inductive bias: the same word is modeled differently at different
  offsets, and later bytes of a patch are predicted worse than earlier ones (Figure 5), which
  strided inference only partly recovers at twice the cost. SpaceByte reports that under its own
  compute-controlled setup MEGABYTE still lagged a subword Transformer.
- The best patch size depends on the modality and has to be tuned.
- No official implementation and no checkpoints were released, and the paper leaves details open.
- On natural text the gain over a byte Transformer is clear, but over subword models it is modest
  and the comparison is partly confounded by different data and tuning (Table 3).
- Training on bytes needs many more positions for the same text: 80B to 400B bytes per model, and
  1.4T tokens for the ImageNet model.

## SiNND

```sinnd
import std.nn

layer GlobalBlock(x: [N, K, D]; heads: int) -> (y: [N, K, D]) {
    """Block of the global model: causal attention over the patches and a ReLU network."""
    x = x + MultiHeadAttention(LayerNorm(x); heads, causal=true)
    y = x + MLP(LayerNorm(x); act=ReLU)
}

layer LocalAttention(x: [N, K, P, D]; heads: int, previous: int) -> (y: [N, K, P, D]) {
    """
    Causal attention inside every patch that also reads the last `previous` places of the patch
    before (paper §2.3.2). Rotary angles give the distances.
    """
    let S = previous + P
    q = Rearrange(Linear(x, out=D), [N, K, P, D], [(N, K), P, D])
    k = Linear(x, out=D)
    v = Linear(x, out=D)
    # the patch before the first one is empty and hidden
    k = Concat(Pad(k, pads=(0, 1, 0, 0, 0, 0, 0, 0))[:, 0:K, P - previous:P], k, axis=2)
    v = Concat(Pad(v, pads=(0, 1, 0, 0, 0, 0, 0, 0))[:, 0:K, P - previous:P], v, axis=2)
    (c, s) = RotaryCache(Unsqueeze(arange(S, step=1.0), axis=0), dim=D / heads)
    c = Expand(c, [N * K, S, D / heads / 2])
    s = Expand(s, [N * K, S, D / heads / 2])
    q = RotaryEmbedding(q, c[:, previous:S], s[:, previous:S]; heads, interleaved=true)
    k = RotaryEmbedding(Rearrange(k, [N, K, S, D], [(N, K), S, D]), c, s; heads, interleaved=true)
    place = arange(S)
    first = Unsqueeze(Expand(Unsqueeze(arange(K) .== 0, axis=0), [N, K]), axis=2)
    empty = Rearrange(first .& (place .< previous), [N, K, S], [(N, K), S])
    later = place .> Unsqueeze(arange(P) + previous, axis=1)
    mask = Where(Unsqueeze(empty, axis=1) .| later, -inf, 0.0)
    a = ScaledDotProductAttention(q, k, Rearrange(v, [N, K, S, D], [(N, K), S, D]),
                                  Unsqueeze(mask, axis=1); heads)
    y = Rearrange(Linear(a, out=D), [(N, K), P, D], [N, K, P, D])
}

layer Predictor(@dtype(:int64) bytes: [N, T]; vocab: int, patch: int, previous: int, length: int,
                byte_dim: int, global_layers: int, global_heads: int, dim: int, layers: int,
                heads: int) -> (logits: [N, T, vocab]) {
    """
    The two models (paper Figure 2). `logits[:, t]` scores `bytes[:, t]` itself, given the bytes
    before it: the global model reads the patches moved by one patch, the local model the bytes
    of a patch moved by one byte, each behind a learned start.
    """
    let K = (T + patch - 1) ÷ patch
    param global_bytes: [vocab, byte_dim]
    param positions: [length, byte_dim]
    param global_start: [patch, byte_dim]
    param local_bytes: [vocab, dim]
    """Vectors of the bytes in the local model, also the matrix of its output."""
    param local_start: [dim]
    full_bytes = Pad(bytes, pads=(0, 0, 0, K * patch - T))
    group "Global model" {
        h = Gather(global_bytes, full_bytes) .+ positions[0:K * patch]
        h = Concat(Expand(global_start, [N, patch, byte_dim]), h, axis=1)[:, 0:K * patch]
        h = Rearrange(h, [N, (K, patch), byte_dim], [N, K, (patch, byte_dim)])
        for i in 0:global_layers {
            h = GlobalBlock(h; heads=global_heads)
        }
        h = Rearrange(LayerNorm(h), [N, K, (patch, byte_dim)], [N, K, patch, byte_dim])
    }
    group "Local model" {
        e = Rearrange(Gather(local_bytes, full_bytes), [N, (K, patch), dim], [N, K, patch, dim])
        e = Concat(Expand(local_start, [N, K, 1, dim]), e[:, :, 0:patch - 1], axis=2)
        x = Linear(h, out=dim, use_bias=false) + e
        for i in 0:layers {
            x = x + LocalAttention(LayerNorm(x); heads, previous)
            x = x + MLP(LayerNorm(x); act=ReLU)
        }
        x = Rearrange(LayerNorm(x), [N, K, patch, dim], [N, (K, patch), dim])
    }
    logits = x[:, 0:T] * local_bytes'
}

model Megabyte(@dtype(:int64) bytes: [N, T]; vocab: int = 256, patch: int = 8, previous: int = 8,
               length: int = 8192, byte_dim: int = 256, global_layers: int = 14,
               global_heads: int = 32, dim: int = 1024, layers: int = 18, heads: int = 16)
    -> (logits: [N, T, vocab]) {
    """
    MEGABYTE of the experiments on text (paper Table 12): 758M parameters in the global and 262M
    in the local model. `logits[:, t]` scores `bytes[:, t]`, given the bytes before it.

    Args:
        previous: places of the patch before that the local model reads.
        length: the longest text in bytes.
        byte_dim: channels of a byte in the global model, whose width is `patch * byte_dim`.
    """
    logits = Predictor(bytes; vocab, patch, previous, length, byte_dim, global_layers,
                       global_heads, dim, layers, heads)
}

model MegabyteGenerate(@dtype(:int64) prompt: [N, S]; vocab: int = 256, patch: int = 8,
                       previous: int = 8, length: int = 8192, byte_dim: int = 256,
                       global_layers: int = 14, global_heads: int = 32, dim: int = 1024,
                       layers: int = 18, heads: int = 16, max_new: int = 256)
    -> (output: [N, S + max_new]) {
    """Continues every prompt by `max_new` bytes, always with the most probable one."""
    let predictor = Predictor(; vocab, patch, previous, length, byte_dim, global_layers,
                              global_heads, dim, layers, heads)
    text = Concat(prompt, Expand(arange(1), [N, max_new]), axis=1)
    step = arange(S + 1, start=S)
    more = full([1], true)
    while Any(more), max=max_new {
        # the whole text is read again instead of keeping keys and values
        next = ArgMax(Gather(predictor(text), step, axis=1), axis=-1)
        text = Where(arange(S + max_new) .== step, next, text)
        step = step + 1
        more = step .< S + max_new
    }
    output = text
}
```

- **Fidelity:** simplified, since the paper leaves details open: how many places of the previous
  patch the local model reads (here all 8), the heads (here those that Table 11 gives for these
  widths) and the width of the feed-forward networks (here four times the model). The final norms
  and the biases follow the Transformer decoder of `metaseq`, the code base of the experiments. Left
  out: dropout, the patch scan of images, the convolutional patch encoder and strided inference.
- **Generation:** the paper runs the global model once per patch and keeps keys and values.
  `MegabyteGenerate` reads the whole text again for every byte, which gives the same bytes.
- **Checked:** there are no released weights. With random weights at two small sizes the scores
  differ by at most 6.9e-6 (range -16 to 24) from Equations 1 to 6 computed patch by patch, for
  texts that do and do not fill the last patch, with one and four places of the previous patch.
  `MegabyteGenerate` gives the same bytes as these equations.
- **Parameters:** 934,444,032: 707M in the global and 227M in the local model. The paper gives 758M
  and 262M, which are 14/24 of its 1.3B and 18/24 of its 350M model and so rounded figures.
- **Std ops:** `MultiHeadAttention`, `LayerNorm`, `MLP`, `ReLU`, `Rearrange`, `Linear`, `Concat`,
  `Pad`, `RotaryCache`, `Unsqueeze`, `arange`, `Expand`, `RotaryEmbedding`, `Where`,
  `ScaledDotProductAttention`, `Gather`, `full`, `Any`, `ArgMax`.
- **Local layers:** `GlobalBlock`, `LocalAttention` and `Predictor` (both models).
- **ONNX:** both models export with `sinnd-onnx`: `Megabyte` has 1,396 nodes and `MegabyteGenerate`
  22 around one `Loop`. The weights exceed the 2 GiB of a protobuf file and need `--external-data`.

## References

- **Paper:** Lili Yu, Dániel Simig, Colin Flaherty, Armen Aghajanyan, Luke Zettlemoyer, Mike Lewis,
  "MEGABYTE: Predicting Million-byte Sequences with Multiscale Transformers", NeurIPS 2023.
  <https://arxiv.org/abs/2305.07185>
- **Code:** none; pseudocode in Appendix B of the paper, experiments with
  <https://github.com/facebookresearch/metaseq>
- **Reference implementation:** <https://github.com/lucidrains/MEGABYTE-pytorch> (unofficial)
- **Further reading:** Kevin Slagle, "SpaceByte: Towards Deleting Tokenization from Large Language
  Modeling", NeurIPS 2024 <https://arxiv.org/abs/2404.14408>; Curtis Hawthorne et al.,
  "General-purpose, long-context autoregressive modeling with Perceiver AR", ICML 2022
  <https://arxiv.org/abs/2202.07765>
