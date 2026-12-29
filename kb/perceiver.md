---
name: Perceiver
aliases: [Perceiver IO]
authors: [Andrew Jaegle, Felix Gimeno, Andrew Brock, Andrew Zisserman, Oriol Vinyals, et al.]
organization: [DeepMind]
published: 2021-03-04
venue: ICML 2021
field: multimodal
fields: [vision/classification, language, audio, vision/3d]
tags: [transformer, attention, cross-attention, latent-bottleneck, fourier-features, weight-sharing, multimodal, masked-language-model]
parameters:
  Perceiver (ImageNet): 44.9M
  Perceiver IO, configuration A (ImageNet): 48.4M
  Perceiver IO, configuration B (ImageNet): 212M
  Perceiver IO (language, bytes): 201M
  Perceiver IO++ (language, bytes): 425M
compute:
  Perceiver (ImageNet): 707.2B FLOPs @ 224²
  Perceiver IO, configuration A (ImageNet): 407B FLOPs @ 224²
  Perceiver IO (language, bytes): 113B FLOPs @ 2048 bytes
license: Apache 2.0
sinnd: faithful
---

# Perceiver

The Perceiver reads inputs of any kind and of up to some 50,000 elements, such as all pixels of an
image, with one architecture. A small learned array of latents reads the input by cross-attention,
and a deep Transformer works on the latents alone. Perceiver IO adds the reverse: queries read
outputs of any shape and size from the latents.

## Purpose and applications

Networks for images, sound or point clouds build in what is known about the structure of their
input, for example by convolutions, and have to be designed anew for every kind of data. A
Transformer needs no such structure, but its cost grows with the square of the input length. The
Perceiver keeps the generality and makes the cost linear.

The same network classifies images, point clouds and videos with sound. Perceiver IO also
understands text from raw bytes, estimates optical flow, compresses videos with sound and replaces
the entity encoder in [AlphaStar](alphastar.md). Reading many inputs into a few latents has become a
common part of models that combine images and language, such as [Flamingo](flamingo.md).

## Key innovations

- **Latent bottleneck** (Perceiver, §3.1): `N` latents attend to `M` inputs, which costs `O(MN)`,
  and a Transformer with `L` layers works on the latents for `O(LN²)`. Depth and input size are
  independent.
- **Repeated reading with shared weights** (§3.1): the latents can read the input again after every
  few layers, guided by what they know. With shared weights the network is a recurrent one with a
  step per reading.
- **Positions as features** (§3.2): sines and cosines of the coordinates are appended to every input
  element instead of being part of the architecture. If the pixels are shuffled, the result stays
  the same.
- **Output queries** (Perceiver IO, §3.2): every output has a query that says what is wanted, such
  as a class, a position in a text or a pixel. It attends to the latents, so the cost is linear in
  the output size as well, and any part of the outputs can be computed alone.

## Architecture

Reference variant: Perceiver IO, configuration A, for images of 224x224 pixels.

| Stage | Operation | Output shape |
|---|---|---|
| Input | color and position features of every pixel | `[N, 50176, 261]` |
| Reading | 512 learned latents attend to the pixels with one head, then a feed-forward network | `[N, 512, 1024]` |
| Processing | 6 Transformer layers with 8 heads, applied 8 times with the same weights | `[N, 512, 1024]` |
| Output | a learned query attends to the latents with one head, then a feed-forward network | `[N, 1, 1024]` |
| Classes | linear layer | `[N, 1000]` |

The **position features** are the row and the column between -1 and 1, and their sines and cosines
at 64 frequencies that lie evenly between 1 and 112, the Nyquist frequency. All blocks normalize
before the attention and the feed-forward network, which does not widen. The keys, queries and
values of the reading have the width of the input (261).

The **first Perceiver** reads the pixels 8 times, each time followed by the 6 layers. The first
reading has weights of its own, since sharing them made the training unstable; the other seven share
theirs. The mean of the latents goes to a linear layer.

For **language**, 256 latents of width 1,280 read up to 2,048 bytes of text, 26 layers without
shared weights process them, and one learned query per position gives the byte at that position. The
scores are products with the input table.

## Features

- **Input:** any array of vectors with position features: pixels, bytes, raw sound, points, or
  several of them together, marked by learned vectors for each kind.
- **Output:** a class, or with Perceiver IO one vector per query.
- **Size:** with computed positions, a larger image needs no further weights and only makes the
  reading longer.
- **Weights:** models of Perceiver IO for images (three kinds of input), text, optical flow and
  video are released, none of the first Perceiver.

## Compute and data

- **Images:** ImageNet; the first Perceiver was trained for 120 epochs with LAMB, configuration A
  for 110 epochs with 1,024 images per batch on 64 TPUs, RandAugment, CutMix and MixUp.
  Configuration B was pre-trained on the 300 million images of JFT on 256 TPUs.
- **ImageNet top-1:** Perceiver 78.0% (707 billion FLOPs, Table 6), with one reading 76.7% (404
  billion); Perceiver IO 79.0% in configuration A and 84.5% in B, with a convolution at the input
  82.1% and 86.4% (Table 7). With learned instead of computed positions, Perceiver IO reaches 72.7%
  without any knowledge of the plane.
- **Shuffled pixels (Perceiver, Table 2):** 78.0% as before, ResNet-50 falls from 73.5% to 39.4%.
- **Point clouds:** 85.7% on ModelNet40, the specialized PointNet++ 91.9%.
- **Sound and video (AudioSet):** the first Perceiver 44.2 mAP, Perceiver IO 44.9.
- **Language (GLUE):** 81.0 from bytes with 113 billion FLOPs, as much as BERT Base with a tokenizer
  (81.1, 109 billion); a BERT on bytes with similar cost reaches 71.5. Trained on C4 and Wikipedia
  in 500,000 steps.
- **Optical flow (end-point error):** 1.81 on Sintel clean, 2.42 on final and 4.98 on KITTI; RAFT
  1.95, 2.57 and 4.23.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Perceiver IO | 2021 | output queries; reads the input only once | — |
| Perceiver IO, configuration B | 2021 | 16 layers without shared weights, feed-forward networks 4 times as wide, pre-trained on JFT; 212M parameters | — |
| Convolution or learned positions at the input | 2021 | 56x56 places with 64 channels from one convolution and pooling, or a table of 50,176 vectors of width 256 | — |
| Perceiver AR | 2022 | generates sequences: the latents are the last positions, each sees only what came before | — |
| Resampler of Flamingo | 2022 | a fixed number of latents reads the features of any number of images for a language model | [Flamingo](flamingo.md) |

## Lineage

- **Predecessors:** [Transformer](transformer.md), Set Transformer (a few learned vectors read a
  set) and [Deep Sets](deep-sets.md), [Vision Transformer](vision-transformer.md), Fourier features
  as in [NeRF](nerf.md), [DETR](detr.md) (learned queries for the outputs).
- **Successors:** Perceiver AR, [Flamingo](flamingo.md) and the queries of [BLIP-2](blip-2.md), the
  entity encoder for [AlphaStar](alphastar.md).

## Strengths and weaknesses

### Strengths

- One architecture for very different data, close to specialized ones in many tasks.
- The cost grows linearly with input and output, so raw pixels and bytes are possible.
- The depth is free: 48 layers over 50,176 pixels.
- Independent of the order of the input.

### Weaknesses

- Expensive for images: 407 billion FLOPs for 79.0%, a ResNet-50 reaches 78.6% with 4.1 billion
  (Table 7).
- Overfits on ImageNet without shared weights and strong augmentation.
- Everything has to pass through a few hundred latents.
- Positions still have to be encoded suitably for every kind of data.

## SiNND

```sinnd
import std.nn

layer FourierPositions(; rows: int, cols: int, bands: int, resolution: int)
    -> (y: [rows * cols, 2 + 4 * bands]) {
    """
    Row and column of every pixel in [-1, 1], then sines and cosines of both at `bands`
    frequencies that lie evenly between 1 and the Nyquist frequency `resolution / 2`.
    """
    row = arange(rows, step=1.0) * (2.0 / (rows - 1)) - 1.0
    col = arange(cols, step=1.0) * (2.0 / (cols - 1)) - 1.0
    frequency = 1.0 + arange(bands, step=1.0) * ((resolution / 2 - 1.0) / (bands - 1))
    r = Reshape(Expand(Unsqueeze(row, axis=1), [rows, cols]), [rows * cols, 1])
    c = Reshape(Expand(Unsqueeze(col, axis=0), [rows, cols]), [rows * cols, 1])
    angle = Concat(r .* frequency, c .* frequency, axis=1) * 3.141592653589793
    y = Concat(r, c, sin(angle), cos(angle), axis=1)
}

layer Pixels(img: [N, 3, H, W]; bands: int, resolution: int) -> (x: [N, H * W, 5 + 4 * bands]) {
    """The byte array of an image: color and position features of every pixel."""
    position = FourierPositions(rows=H, cols=W, bands=bands, resolution=resolution)
    x = Concat(Rearrange(img, [N, C, H, W], [N, (H, W), C]),
               Expand(position, [N, H * W, 2 + 4 * bands]), axis=2)
}

layer Attend(q: [N, T, D], x: [N, M, C], mask = nothing; heads: int, qk: int, values: int,
             residual: bool = true) -> (y: [N, T, D]) {
    """
    Attention of `q` to `x` and a feed-forward network without widening, both with layer
    normalization before. Without `residual`, the queries are not added to what they read.
    """
    a = LayerNorm(q)
    b = LayerNorm(x)
    h = ScaledDotProductAttention(Linear(a, out=qk), Linear(b, out=qk), Linear(b, out=values), mask;
                                  heads)
    h = Linear(h, out=D)
    if residual {
        h = q + h
    }
    y = h + FeedForward(h)
}

layer FeedForward(x: [N, T, D]) -> (y: [N, T, D]) {
    """Layer normalization and two linear layers of the same width."""
    y = Linear(GELU(Linear(LayerNorm(x), out=D), approximate=:tanh), out=D)
}

layer SelfAttend(x: [N, T, D]; heads: int, qk: int) -> (y: [N, T, D]) {
    """A layer of the latent Transformer."""
    a = LayerNorm(x)
    h = ScaledDotProductAttention(Linear(a, out=qk), Linear(a, out=qk), Linear(a, out=D); heads)
    h = x + Linear(h, out=D)
    y = h + FeedForward(h)
}

layer LatentTransformer(z: [N, L, D]; layers: int, heads: int, qk: int = D) -> (y: [N, L, D]) {
    """Self-attention among the latents; its cost does not depend on the size of the input."""
    for i in 0:layers {
        z = SelfAttend(z; heads, qk)
    }
    y = z
}

model Perceiver(img: [N, 3, H, W]; classes: int = 1000, bands: int = 64, resolution: int = 224,
                latents: int = 512, dim: int = 1024, reads: int = 8, layers: int = 6,
                heads: int = 8) -> (logits: [N, classes]) {
    """
    The Perceiver for ImageNet: the latent array reads all pixels `reads` times, each time
    followed by the same latent Transformer. All reads after the first share their weights. The
    mean of the latents gives the classes.
    """
    param latent: [latents, dim]
    x = Pixels(img; bands, resolution)
    let width = 5 + 4 * bands
    let again = Attend(; heads=1, qk=width, values=width)
    let think = LatentTransformer(; layers, heads)
    z = think(Attend(Expand(latent, [N, latents, dim]), x; heads=1, qk=width, values=width))
    for i in 1:reads {
        z = think(again(z, x))
    }
    logits = Linear(Mean(z, axes=(1,)), out=classes)
}

model PerceiverIO(img: [N, 3, H, W]; classes: int = 1000, bands: int = 64, resolution: int = 224,
                  latents: int = 512, dim: int = 1024, repeats: int = 8, layers: int = 6,
                  heads: int = 8) -> (logits: [N, classes]) {
    """
    Perceiver IO for ImageNet, configuration A: the latents read the pixels once, the latent
    Transformer runs `repeats` times, and a learned query reads the class from the latents.
    """
    param latent: [latents, dim]
    param query: [1, dim]
    x = Pixels(img; bands, resolution)
    let width = 5 + 4 * bands
    z = Attend(Expand(latent, [N, latents, dim]), x; heads=1, qk=width, values=width)
    let think = LatentTransformer(; layers, heads)
    for i in 0:repeats {
        z = think(z)
    }
    y = Attend(Expand(query, [N, 1, dim]), z; heads=1, qk=dim, values=dim)
    logits = Linear(y[:, 0], out=classes)
}

model PerceiverIOLanguage(@dtype(:int64) bytes: [N, T], mask: [N, T]; vocab: int = 262,
                          positions: int = 2048, width: int = 768, latents: int = 256,
                          dim: int = 1280, layers: int = 26, heads: int = 8, qk: int = 256)
    -> (logits: [N, T, vocab]) {
    """
    Perceiver IO as a masked language model on UTF-8 bytes: 26 latent layers, then one query
    per position. `bytes` holds the byte values plus 6, after 6 special tokens (0 padding, 3
    mask, 4 start, 5 end); `mask` is 1 for text and 0 for padding.
    """
    param table: [vocab, width]
    param position: [positions, width]
    param latent: [latents, dim]
    param query: [positions, width]
    param bias: [vocab]
    x = Gather(table, bytes) .+ position[0:T]
    hidden = Where(mask .> 0.0, 0.0, -inf)
    hidden = Expand(Reshape(hidden, [N, 1, 1, T]), [N, 1, latents, T])
    z = Attend(Expand(latent, [N, latents, dim]), x, hidden; heads, qk, values=dim)
    z = LatentTransformer(z; layers, heads, qk)
    y = Attend(Expand(query[0:T], [N, T, width]), z; heads, qk, values=width, residual=false)
    logits = y * table' .+ bias
}
```

- **Fidelity:** faithful: `Perceiver` is the first model for ImageNet with 8 readings, `PerceiverIO`
  configuration A and `PerceiverIOLanguage` the masked language model on bytes. Left out: scaling
  and normalization of the images, and the models for flow, video, sound and point clouds, which
  differ in their inputs and queries.
- **Checked:** `PerceiverIO` and `PerceiverIOLanguage` with the released weights against
  `transformers`, whose GELU was replaced by the tanh form that the official code uses
  (`jax.nn.gelu`). The class scores of a photo agree within 3.7e-4 (values up to 8.6; the first
  class is a tabby cat), those of 2,048 bytes in two texts within 3.4e-5; the model fills the gap in
  "This is an incomplete sentence where some words are missing." with " missing.". No weights of the
  first Perceiver exist: it was compared with the same layers of `transformers`, arranged as in
  §4.1, with the weights of Perceiver IO and a changed copy for the first reading (within 1.1e-4,
  values up to 148).
- **Parameters:** 44,912,254 (44.9M in Table 6 of the first paper), 48,440,627 and 201,108,230 (the
  released files). Table 7 of the second paper gives 42.1M and 78.6% for a Perceiver that reads the
  image once.
- **Std ops:** `arange`, `Reshape`, `Expand`, `Unsqueeze`, `Concat`, `sin`, `cos`, `Rearrange`,
  `LayerNorm`, `ScaledDotProductAttention`, `Linear`, `GELU`, `Mean`, `Gather`, `Where`.
- **Local layers:** `FourierPositions`, `Pixels`, `Attend`, `FeedForward`, `SelfAttend` and
  `LatentTransformer`.
- **ONNX:** exports with `sinnd-onnx`, 1,081, 971 and 533 nodes. The shared layers appear once per
  use, their weights once.

## References

- **Paper:** Andrew Jaegle, Felix Gimeno, Andrew Brock, Andrew Zisserman, Oriol Vinyals, João
  Carreira, "Perceiver: General Perception with Iterative Attention", ICML 2021.
  <https://arxiv.org/abs/2103.03206>
- **Paper (Perceiver IO):** Andrew Jaegle, Sebastian Borgeaud, Jean-Baptiste Alayrac, Carl Doersch,
  Catalin Ionescu, et al., "Perceiver IO: A General Architecture for Structured Inputs & Outputs",
  ICLR 2022. <https://arxiv.org/abs/2107.14795>
- **Code:** <https://github.com/google-deepmind/deepmind-research/tree/master/perceiver>
- **Reference implementation:** `transformers` with the weights at
  <https://huggingface.co/deepmind/vision-perceiver-fourier> and
  <https://huggingface.co/deepmind/language-perceiver>
- **Further reading:** Curtis Hawthorne et al., "General-purpose, long-context autoregressive
  modeling with Perceiver AR", ICML 2022, <https://arxiv.org/abs/2202.07765>; Juho Lee et al., "Set
  Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks", 2018,
  <https://arxiv.org/abs/1810.00825>; Matthew Tancik et al., "Fourier Features Let Networks Learn
  High Frequency Functions in Low Dimensional Domains", 2020, <https://arxiv.org/abs/2006.10739>
