---
name: Pyramid Vision Transformer
aliases: [PVT, PVT v2, PVTv2-B0, PVTv2-B2]
authors: [Wenhai Wang, Enze Xie, Xiang Li, Deng-Ping Fan, Kaitao Song, et al.]
organization: [Nanjing University, The University of Hong Kong, Nanjing University of Science and Technology, IIAI, SenseTime Research]
published: 2021-02-24
venue: ICCV 2021
field: vision/classification
fields: [vision/detection, vision/segmentation]
tags: [transformer, attention, spatial-reduction-attention, hierarchical, overlapping-patch-embedding, convolutional-feed-forward, backbone]
parameters:
  PVTv1-Tiny: 13.2M
  PVTv1-Large: 61.4M
  PVTv2-B0: 3.4M
  PVTv2-B2: 25.4M
  PVTv2-B5: 82.0M
compute:
  PVTv1-Tiny: 1.9 GFLOPs @ 224²
  PVTv2-B0: 0.6 GFLOPs @ 224²
  PVTv2-B2: 4.0 GFLOPs @ 224²
  PVTv2-B5: 11.8 GFLOPs @ 224²
license: Apache-2.0
sinnd: faithful
---

# Pyramid Vision Transformer

A vision transformer with a CNN-like pyramid of four stages at strides 4, 8, 16 and 32 for dense
prediction. Its spatial-reduction attention shrinks the keys and values by a factor `R²` before
attention, so high-resolution stages stay affordable. PVT v2 adds overlapping patch embedding and
a depthwise convolution in the feed-forward network, which replace the fixed-size position
embeddings. These changes give 83.8% ImageNet top-1 for PVTv2-B5 and stronger detection and
segmentation backbones than ResNe(X)t at similar size.

## Purpose and applications

ViT produces a single low-resolution feature map, and its global attention is too costly for the
high-resolution inputs of detection and segmentation. PVT was designed as a convolution-free
backbone that plugs into dense prediction heads (RetinaNet, Mask R-CNN, Semantic FPN, DETR) like a
ResNet: four stages of shrinking resolution and growing width. PVT v2 improved the baselines and
made the model accept arbitrary input sizes; it is used for classification, detection, instance
and semantic segmentation and as the encoder of later segmentation models.

## Key innovations

- **Progressive shrinking pyramid**: a patch embedding at the start of every stage (stride 4,
  then 2) gives feature maps at 1/4, 1/8, 1/16 and 1/32 of the input from a pure transformer.
- **Spatial-reduction attention (SRA)**: keys and values come from the token map reduced by an
  `R x R` stride-`R` convolution and LayerNorm (`R` = 8, 4, 2, 1 per stage), cutting the attention
  cost by `R²` (PVT v1).
- **Overlapping patch embedding** (v2): a convolution with kernel `2S - 1`, stride `S` and zero
  padding `S - 1` (7x7/4, then 3x3/2), keeping the local continuity of the image.
- **Convolutional feed-forward network** (v2): a 3x3 depthwise convolution between the first
  linear layer and the GELU, whose zero padding encodes position; fixed-size position embeddings
  are removed, so any input size works.
- **Linear SRA** (v2, `-Li` models): average pooling to a fixed `7 x 7` size instead of the
  strided convolution, so attention cost is linear in the image size.

## Architecture

Each of the four stages starts with an overlapping patch embedding (convolution, flatten,
LayerNorm), stacks `L` transformer encoder layers and ends with a LayerNorm. Each encoder layer is
pre-norm: `x + SRA(LN(x))`, then `x + ConvFFN(LN(x))`. In SRA the queries come from all tokens and
the keys and values from the reduced map. ConvFFN is linear `C → E·C`, depthwise 3x3 convolution,
GELU and linear `E·C → C`. The output of a stage is reshaped back to a map for the next patch
embedding; classification averages the last stage's tokens and applies a linear classifier.
Reference variant: PVTv2-B0 at 224x224, channels `(32, 64, 160, 256)`, layers `(2, 2, 2, 2)`,
reduction ratios `(8, 4, 2, 1)`, heads `(1, 2, 5, 8)`, MLP ratios `(8, 8, 4, 4)`.

| Stage | Operation | Output shape |
|---|---|---|
| Input | RGB image | `[N, 3, 224, 224]` |
| Stage 1 | patch embedding 7x7/4, 2 layers, SRA `R = 8` | `[N, 32, 56, 56]` |
| Stage 2 | patch embedding 3x3/2, 2 layers, SRA `R = 4` | `[N, 64, 28, 28]` |
| Stage 3 | patch embedding 3x3/2, 2 layers, SRA `R = 2` | `[N, 160, 14, 14]` |
| Stage 4 | patch embedding 3x3/2, 2 layers, full attention | `[N, 256, 7, 7]` |
| Head | average over tokens | `[N, 256]` |
| Output | linear | `[N, classes]` |

## Features

- RGB input of any size (v2); feature maps at strides 4, 8, 16 and 32 for FPN-style heads.
- Global attention in every stage, with keys and values at reduced resolution; linear SRA gives
  linear cost in the image size.
- Six sizes from B0 (3.4M parameters) to B5 (82M); code and ImageNet-1K checkpoints plus
  detection and segmentation configurations in the official repository; timm (`pvt_v2_b0` to
  `pvt_v2_b5`).

## Compute and data

- **Training data:** ImageNet-1K (1.28M images) for classification; COCO for detection, ADE20K
  for segmentation (ImageNet-1K pre-trained backbones).
- **Training cost:** 300 epochs from scratch on 8 V100 GPUs, AdamW, batch 128, learning rate 1e-3
  with cosine decay, weight decay 0.05; the DeiT augmentations (random cropping and flipping,
  label smoothing, mixup, random erasing).
- **Results:** ImageNet-1K top-1 at 224: PVTv2-B0 70.5%, PVTv2-B1 78.7% (PVTv1-Tiny 75.1%),
  PVTv2-B2 82.0%, PVTv2-B5 83.8%. COCO val2017 with PVTv2-B0: RetinaNet 37.2 AP, Mask R-CNN 38.2
  box AP and 36.2 mask AP; GFL with PVTv2-B2 50.2 AP. ADE20K Semantic FPN with PVTv2-B0: 37.2 mIoU.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| PVT v1 (Tiny to Large) | 2021 | Non-overlapping patch embedding (4x4, then 2x2), learned position embeddings per stage, class token in the last stage, plain MLP | — |
| PVTv2-B0 to B5 | 2021 | Channels 32 to 64 in stage 1, layers `(2, 2, 2, 2)` to `(3, 6, 40, 3)` | — |
| PVTv2-B2-Li | 2021 | Linear SRA: adaptive average pooling to 7x7, 1x1 convolution, LayerNorm and GELU for keys and values | — |
| SegFormer (MiT encoder) | 2021 | Hierarchical encoder with overlapping patch merging, PVT's sequence reduction attention and Mix-FFN, plus an all-MLP decoder | [SegFormer](segformer.md) |

## Lineage

- **Predecessors:** [Vision Transformer](vision-transformer.md), [DeiT](deit.md) (training
  recipe), CNN pyramids of [ResNet](resnet.md) and [FPN](fpn.md).
- **Successors:** [SegFormer](segformer.md), hybrid backbones with convolutional position
  encoding.

## Strengths and weaknesses

### Strengths

- Pyramid features from a transformer; plugs into the dense prediction heads made for ResNet.
- Global receptive field in every stage at a fraction of the cost of full attention.
- v2 accepts any input size and is more accurate than v1 at similar size and FLOPs.

### Weaknesses

- With convolutional SRA, the attention cost still grows quadratically with the image size,
  only divided by `R²`; linear SRA fixes this at slightly more complexity.
- Keys and values at reduced resolution lose fine detail in the early stages.
- v2 depends on convolutions (patch embedding, depthwise FFN), so it is no longer
  convolution-free like v1.

## SiNND

```sinnd
import std.nn

layer OverlapPatchEmbed(x: [N, C, H, W]; dim: int, patch: int, stride: int) -> (y: [N, L, dim]) {
    """Convolution with kernel `2S - 1`, stride `S` and zero padding, then LayerNorm (Sec. 3.3)."""
    let L = cdiv(H, stride) * cdiv(W, stride)
    p = Conv(x; out=dim, kernel=patch, stride, pad=patch ÷ 2)
    y = LayerNorm(Rearrange(p, [N, dim, Ho, Wo], [N, (Ho, Wo), dim]))
}

layer SpatialReductionAttention(x: [N, L, C]; size: int, heads: int, ratio: int)
    -> (y: [N, L, C]) {
    """SRA: keys and values from the map reduced by an R x R stride-R convolution and LN."""
    if ratio > 1 {
        let (Hs, Ws) = (size, size)
        m = Conv(Rearrange(x, [N, (Hs, Ws), C], [N, C, Hs, Ws]), out=C, kernel=ratio, stride=ratio)
        source = LayerNorm(Rearrange(m, [N, C, Hr, Wr], [N, (Hr, Wr), C]))
    } else {
        source = x
    }
    kv = Linear(source, out=2C)
    a = ScaledDotProductAttention(Linear(x, out=C), kv[:, :, 0:C], kv[:, :, C:end]; heads)
    y = Linear(a, out=C)
}

layer ConvFeedForward(x: [N, L, C]; size: int, hidden: int) -> (y: [N, L, C]) {
    """Linear, 3x3 depthwise convolution with zero padding, GELU, linear (Sec. 3.4)."""
    let (Hs, Ws) = (size, size)
    h = Rearrange(Linear(x, out=hidden), [N, (Hs, Ws), hidden], [N, hidden, Hs, Ws])
    h = Conv(h, out=hidden, kernel=3, pad=:same, groups=hidden)
    y = Linear(GELU(Rearrange(h, [N, hidden, Hs, Ws], [N, (Hs, Ws), hidden])), out=C)
}

model PyramidVisionTransformer(img: [N, 3, 224, 224]; classes: int = 1000)
    -> (logits: [N, classes]) {
    """PVTv2-B0: channels C, heads, reduction ratio R, MLP ratio E and map size per stage."""
    let stages = ((32, 1, 8, 8, 56), (64, 2, 4, 8, 28), (160, 5, 2, 4, 14), (256, 8, 1, 4, 7))
    x = img
    for (dim, heads, ratio, expansion, size) in stages {
        group "Stage" {
            t = OverlapPatchEmbed(x; dim, patch=ifelse(size == 56, 7, 3),
                                  stride=ifelse(size == 56, 4, 2))
            for i in 0:2 {
                t = t + SpatialReductionAttention(LayerNorm(t, eps=1e-6); size, heads, ratio)
                t = t + ConvFeedForward(LayerNorm(t, eps=1e-6); size, hidden=expansion * dim)
            }
            let (Hs, Ws) = (size, size)
            x = Rearrange(LayerNorm(t, eps=1e-6), [N, (Hs, Ws), dim], [N, dim, Hs, Ws])
        }
    }
    logits = Linear(GlobalAvgPool(x), out=classes)                   # x: [N, 256, 7, 7]
}
```

- **Fidelity:** faithful: PVTv2-B0 as `pvt_v2_b0` of the official code (3,666,760 parameters with
  the 1000-class head, 3.4M without). Keys and values share one linear layer, split into halves as
  in the reference; averaging the last map equals the reference's mean over tokens. Stochastic
  depth is left out.
- **Std ops:** `Conv` (depthwise with `groups`), `LayerNorm`, `Linear`, `GELU`,
  `ScaledDotProductAttention`, `GlobalAvgPool`, `Rearrange`.
- **Local layers:** `OverlapPatchEmbed`, `SpatialReductionAttention`, `ConvFeedForward`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Wenhai Wang, Enze Xie, Xiang Li, Deng-Ping Fan, Kaitao Song, Ding Liang, Tong Lu,
  Ping Luo, Ling Shao, "Pyramid Vision Transformer: a versatile backbone for dense prediction
  without convolutions", ICCV 2021. <https://arxiv.org/abs/2102.12122>
- **Code:** <https://github.com/whai362/PVT>
- **Reference implementation:** official `pvt_v2.py`
  <https://github.com/whai362/PVT/blob/v2/classification/pvt_v2.py>; timm `pvt_v2_b0`
- **Further reading:** Wenhai Wang, Enze Xie, Xiang Li, Deng-Ping Fan, Kaitao Song et al., "PVT
  v2: improved baselines with Pyramid Vision Transformer", Computational Visual Media 8(3), 2022,
  <https://arxiv.org/abs/2106.13797>
