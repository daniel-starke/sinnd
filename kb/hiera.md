---
name: Hiera
aliases: [Hiera-T, Hiera-B, Hiera-L, Hierarchical Vision Transformer]
authors: [Chaitanya Ryali, Yuan-Ting Hu, Daniel Bolya, Chen Wei, Haoqi Fan, et al.]
organization: [Meta AI (FAIR), Georgia Tech, Johns Hopkins University]
published: 2023-06-01
venue: ICML 2023
field: vision/classification
fields: [vision/video, vision/self-supervised, vision/segmentation]
tags: [transformer, hierarchical, mask-unit-attention, query-pooling, mae, self-supervised, backbone]
parameters:
  Hiera-T: 28M
  Hiera-S: 35M
  Hiera-B: 52M
  Hiera-B+: 70M
  Hiera-L: 214M
  Hiera-H: 673M
compute:
  Hiera-T: 5 GFLOPs @ 224²
  Hiera-B: 9 GFLOPs @ 224²
  Hiera-L: 40 GFLOPs @ 224²
license: Apache-2.0 (code), CC BY-NC 4.0 (weights)
sinnd: faithful
---

# Hiera

A hierarchical vision transformer stripped of vision-specific extras: no convolutions besides the
patch embedding, no relative position bias, no shifted windows, no pooled keys and values. Plain
transformer blocks with local attention in "mask units" in the first two stages, global attention
after, and max-pooled queries at stage transitions. The spatial bias that the removed parts
provided is learned instead by MAE pre-training. Hiera is faster than MViTv2 and ViT at equal
accuracy on images and video, and is the image encoder of SAM 2.

## Purpose and applications

Hierarchical transformers (Swin, MViTv2) add components that raise ImageNet accuracy per FLOP but
make them slower in practice and incompatible with sparse MAE pre-training. Hiera asks which
components are needed once the model is pre-trained with MAE, and removes the rest from MViTv2.
It is a general backbone for image classification, video action recognition (Kinetics, SSv2,
AVA), detection and segmentation, and the hierarchical image encoder of Segment Anything 2.

## Key innovations

- **Simplification by MAE**: starting from MViTv2-L, absolute instead of relative position
  embeddings, max pools instead of the pooling convolutions, no stride-1 pooling, kernel equal to
  stride, no residual connection of the pooled queries, and mask unit attention instead of
  pooled keys and values (Table 1); MAE pre-training teaches the spatial biases instead, and the
  model gets 2.4x faster at equal accuracy.
- **Mask unit attention**: in the first two stages, attention runs locally inside each mask unit
  (8x8 tokens, then 4x4 after pooling), which matches the units MAE masks and lets the encoder
  process only the visible units (sparse pre-training).
- **Unroll**: the tokens are reordered once so that the 2x2 neighbors used by each query pooling
  are contiguous blocks; pooling becomes a max over a leading axis and mask units become
  contiguous, so the whole network is plain transformer blocks on a flat token sequence.

## Architecture

A 7x7 convolution with stride 4 embeds 4x4 patches into 96 channels, and a learned absolute
position embedding is added. The tokens are unrolled. Four stages of pre-norm transformer blocks
follow; the first block of stages 2 to 4 doubles the channels and the heads and pools the queries
and the projected shortcut with a 2x2 max pool, so the token count drops by 4. Stages 1 and 2 use
mask unit attention, stages 3 and 4 global attention. The MLP ratio is 4, LayerNorm epsilon 1e-6.
The head averages the tokens, applies LayerNorm and a linear classifier. Reference variant:
Hiera-T, channels `(96, 192, 384, 768)`, heads `(1, 2, 4, 8)`, blocks `(1, 2, 7, 2)`.

| Stage | Operation | Output shape |
|---|---|---|
| Input | RGB image | `[N, 3, 224, 224]` |
| Patch embedding | conv 7x7/4, position embedding, unroll | `[N, 3136, 96]` |
| Stage 1 | 1 block, mask unit attention (49 units of 64 tokens) | `[N, 3136, 96]` |
| Stage 2 | 2 blocks, query pooling, mask unit attention (49 units of 16 tokens) | `[N, 784, 192]` |
| Stage 3 | 7 blocks, query pooling, global attention | `[N, 196, 384]` |
| Stage 4 | 2 blocks, query pooling, global attention | `[N, 49, 768]` |
| Head | mean over tokens, LayerNorm | `[N, 768]` |
| Output | linear | `[N, classes]` |

## Features

- Images at 224x224 (the unroll fixes the input size); video as 16-frame clips with 2-frame
  tokens and separable spatio-temporal position embeddings, otherwise the same model.
- Mask units of 32x32 pixels (8x8 tokens); MAE masks whole units, 60% for images and 90% for
  video, and the encoder skips masked units entirely.
- Checkpoints for MAE pre-trained and fine-tuned models on ImageNet-1K and Kinetics-400 in the
  official repository (also on Torch Hub and Hugging Face); timm (`hiera_tiny_224`, ...).

## Compute and data

- **Training data:** ImageNet-1K (images), Kinetics-400/600/700 and SSv2 (video); transfer to
  iNaturalist, Places365, COCO (Mask R-CNN) and AVA.
- **Training cost:** ImageNet-1K MAE pre-training for 400 or 1600 epochs at batch 4096, mask
  ratio 0.6, decoder of 8 blocks; supervised fine-tuning for 300 epochs (Hiera-T) down to 50
  (Hiera-L, H). Query pooling before the last stage is removed for MAE pre-training only.
- **Results:** ImageNet-1K top-1 after MAE pre-training (Table 8): Hiera-T 82.8%, S 83.8%,
  B 84.5%, B+ 85.2%, L 86.1%, H 86.9%. Kinetics-400 (Table 4): Hiera-B 84.0%, L 87.3%,
  H 87.8%.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Hiera-S, B | 2023 | Blocks `(1, 2, 11, 2)` and `(2, 3, 16, 3)` at the same widths | — |
| Hiera-B+, L, H | 2023 | Widths 112, 144 and 256 in stage 1, heads from 2, 2 and 4; L and H blocks `(2, 6, 36, 4)` | — |
| Hiera video | 2023 | 3-D patch embedding of 2-frame tokens, mask units of 2x32x32 pixels, separable position embeddings | — |
| SAM 2 encoder | 2024 | MAE pre-trained Hiera as the image encoder of SAM 2, with multi-scale features for the mask decoder | [SAM](segment-anything.md) |
| MViTv2 | 2021 | Predecessor: pooling attention with pooled keys and values, relative position, residual pooling | — |

## Lineage

- **Predecessors:** MViT and MViTv2 (multiscale vision transformers),
  [Vision Transformer](vision-transformer.md), [Swin Transformer](swin-transformer.md),
  [MAE](mae.md) (pre-training), MaskFeat.
- **Successors:** the image encoder of SAM 2 ([Segment Anything](segment-anything.md)).

## Strengths and weaknesses

### Strengths

- Only standard transformer operations: fast on GPUs and simple to implement, faster than MViTv2
  and ViT at equal accuracy (Fig. 1, 7).
- Sparse MAE pre-training: masked units are dropped from the encoder, which makes pre-training
  cheap.
- One architecture for images and video, with state-of-the-art video results at the time.

### Weaknesses

- Relies on MAE pre-training: the removed components were added to MViTv2 for supervised
  training, and Hiera's results are all reported after MAE.
- The unrolled token order fixes the input size and makes intermediate features non-spatial
  until rerolled; dense prediction needs the reroll.
- Model weights are licensed for non-commercial use only.

## SiNND

```sinnd
import std.nn

layer HieraBlock(x: [N, T, D]; out: int, heads: int, q_stride: int = 1, windows: int = 1)
    -> (y: [N, To, out]) {
    """
    Pre-norm block with mask unit attention in `windows` mask units (global attention for 1);
    `q_stride` > 1 max-pools the queries and the projected shortcut over the leading token
    blocks, which `Unroll` arranged as the 2x2 neighbors.
    """
    let To = T / q_stride
    let size = out / heads
    h = LayerNorm(x, eps=1e-6)
    shortcut = x
    if out != D {
        shortcut = Max(Reshape(Linear(h; out), [N, q_stride, To, out]), axes=(1,))
    }
    qkv = Rearrange(Linear(h, out=3out), [N, (Tw, windows), (S, heads, size)],
                    [S, N, heads, windows, Tw, size])                  # S: q, k, v
    q = qkv[0]
    if q_stride > 1 {
        q = Max(Reshape(q, [N, heads, windows, q_stride, To / windows, size]), axes=(3,))
    }
    a = Softmax(q * (1 / sqrt(size)) * qkv[1]') * qkv[2]               # [N, heads, windows, To/w, size]
    a = Rearrange(a, [N, heads, windows, Ow, size], [N, (Ow, windows), (heads, size)])
    x = shortcut + Linear(a; out)
    y = x + MLP(LayerNorm(x, eps=1e-6), hidden=4out)
}

model Hiera(img: [N, 3, 224, 224]; classes: int = 1000) -> (logits: [N, classes]) {
    """Hiera-T: widths (96, 192, 384, 768), blocks (1, 2, 7, 2), mask units of 8x8 tokens."""
    let stages = ((1, 96, 1, 49), (2, 192, 2, 49), (7, 384, 4, 1), (2, 768, 8, 1))
    param position: [3136, 96]
    "Absolute position embedding of the 56x56 tokens."
    x = Conv(img, out=96, kernel=7, stride=4, pad=:same)                 # [N, 96, 56, 56]
    x = Rearrange(x, [N, C, H, W], [N, (H, W), C]) .+ position
    # Unroll: H = 8 h3 + 4 s3 + 2 s2 + s1 (W alike), tokens ordered (s1, s2, s3, h3, w3)
    x = Reshape(x, [N, 7, 2, 2, 2, 7, 2, 2, 2, 96])
    x = Rearrange(x, [N, H3, Y3, Y2, Y1, W3, X3, X2, X1, C],
                  [N, (Y1, X1, Y2, X2, Y3, X3, H3, W3), C])
    for (depth, width, heads, windows) in stages {
        group "Stage" {
            for i in 0:depth {
                let pool = ifelse(i == 0 && width != 96, 4, 1)
                x = HieraBlock(x; out=width, heads, q_stride=pool, windows)
            }
        }
    }
    logits = Linear(LayerNorm(Mean(x, axes=(1,)), eps=1e-6), out=classes)   # x: [N, 49, 768]
}
```

- **Fidelity:** faithful: Hiera-T for ImageNet classification as the official code (27,910,216
  parameters, equal to timm `hiera_tiny_224`); with the same weights the ONNX export matches
  timm (max difference 2e-8). The official head applies a softmax in evaluation mode, which is
  left out (logits as in timm). MAE pre-training (masked units, decoder) and stochastic depth are
  left out; the unroll is one reshape and transpose for the three 2x2 strides.
- **Std ops:** `Conv`, `LayerNorm`, `Linear`, `MLP`, `Softmax`, `Max`, `Mean`, `Reshape`,
  `Rearrange`.
- **Local layers:** `HieraBlock` (mask unit attention with query pooling).
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Chaitanya Ryali, Yuan-Ting Hu, Daniel Bolya, Chen Wei, Haoqi Fan, Po-Yao Huang,
  Vaibhav Aggarwal, Arkabandhu Chowdhury, Omid Poursaeed, Judy Hoffman, Jitendra Malik,
  Yanghao Li, Christoph Feichtenhofer, "Hiera: a hierarchical vision transformer without the
  bells-and-whistles", ICML 2023. <https://arxiv.org/abs/2306.00989>
- **Code:** <https://github.com/facebookresearch/hiera>
- **Reference implementation:** timm `hiera_tiny_224`
  <https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/hiera.py>
- **Further reading:** Nikhila Ravi et al., "SAM 2: segment anything in images and videos",
  <https://arxiv.org/abs/2408.00714>
