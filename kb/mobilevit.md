---
name: MobileViT
aliases: [MobileViT-S, MobileViT-XS, MobileViT-XXS, MobileViTv2]
authors: [Sachin Mehta, Mohammad Rastegari]
organization: [Apple]
published: 2021-10-05
venue: ICLR 2022
field: vision/classification
fields: [vision/detection, vision/segmentation]
tags: [cnn, transformer, hybrid, mobile, inverted-residual, unfold-fold, multi-scale-training]
parameters:
  MobileViT-XXS: 1.3M
  MobileViT-XS: 2.3M
  MobileViT-S: 5.6M
compute:
  MobileViT-XS: 0.7 GFLOPs @ 224²
license: Apple Sample Code License
sinnd: faithful
---

# MobileViT

A light-weight hybrid of MobileNetV2 blocks and "transformers as convolutions": the MobileViT
block unfolds a feature map into patches, lets the pixels at the same position of every patch
attend to each other, and folds the result back, so each pixel sees the whole map while the
spatial order is kept. With about 6M parameters MobileViT-S reaches 78.4% ImageNet top-1, 3.2%
more than MobileNetV3 and 6.2% more than DeiT at a similar size. It was among the first vision
transformers aimed at mobile devices.

## Purpose and applications

Light-weight CNNs are fast but only see a local neighborhood per layer; light-weight ViTs are
global but hard to optimize, need heavy augmentation and lack the spatial inductive bias of
convolutions. MobileViT combines both for mobile vision: classification, object detection as the
backbone of SSDLite and semantic segmentation in DeepLabv3, trained with a simple recipe and
without position embeddings.

## Key innovations

- **MobileViT block**: an `n x n` convolution and a pointwise projection to `d` channels (local
  representation), unfolding into `P = h·w` sequences of `N` patches, `L` transformer layers per
  sequence (global representation, Eq. 1), folding back, a pointwise projection to `C`, then
  concatenation with the input and an `n x n` fusion convolution.
- **Transformers as convolutions**: like a convolution (unfold, local processing, fold) but with
  the matrix multiplication replaced by transformer layers, so the block keeps a spatial bias and
  has an effective receptive field of `H x W`; no position embeddings are needed.
- **Multi-scale sampler**: each GPU trains on a randomly chosen resolution from
  `{160, 192, 256, 288, 320}` with a batch size scaled to it, which trains faster and generalizes
  better than one fixed resolution.

## Architecture

A strided 3x3 convolution is followed by MobileNetV2 (MV2) inverted residual blocks, which do the
down-sampling, and three MobileViT blocks at output strides 8, 16 and 32. A 1x1 convolution
expands to `4x` the channels, global average pooling and a linear classifier end the network.
All convolutions use BatchNorm and Swish; MV2 blocks expand by 4. The MobileViT block uses
`n = 3`, patches `h = w = 2`, 4 attention heads, pre-norm transformer layers with a feed-forward
width of `2d` and Swish, and a LayerNorm after the last layer. Reference variant: MobileViT-S at
256x256 (`d = 144, 192, 240`, `L = 2, 4, 3`).

| Stage | Operation | Output shape |
|---|---|---|
| Input | RGB image | `[N, 3, 256, 256]` |
| Stem | conv 3x3/2, 16, BN, Swish | `[N, 16, 128, 128]` |
| Layer 1 | MV2, 32 | `[N, 32, 128, 128]` |
| Layer 2 | MV2/2, 64, 2 x MV2 | `[N, 64, 64, 64]` |
| Layer 3 | MV2/2, 96, MobileViT block (`d = 144`, `L = 2`) | `[N, 96, 32, 32]` |
| Layer 4 | MV2/2, 128, MobileViT block (`d = 192`, `L = 4`) | `[N, 128, 16, 16]` |
| Layer 5 | MV2/2, 160, MobileViT block (`d = 240`, `L = 3`) | `[N, 160, 8, 8]` |
| Head | conv 1x1, 640, global average pooling | `[N, 640]` |
| Output | linear | `[N, classes]` |

## Features

- RGB input at 256x256 for classification, 320x320 for SSDLite detection and 512x512 for
  DeepLabv3 segmentation; any size divisible by 32 (other sizes are resized inside the block).
- No position embeddings; the multi-scale sampler trains one model for several resolutions.
- Code and ImageNet checkpoints (S, XS, XXS) in Apple's CVNets library; timm (`mobilevit_s`,
  `mobilevit_xs`, `mobilevit_xxs`).

## Compute and data

- **Training data:** ImageNet-1k (1.28M images); MS-COCO for detection, PASCAL VOC 2012 with
  extra annotations for segmentation.
- **Training cost:** 300 epochs on 8 NVIDIA GPUs, effective batch 1,024, AdamW, learning rate
  warmed up from 0.0002 to 0.002 over 3k iterations, then cosine annealed; weight decay 0.01,
  label smoothing 0.1, multi-scale sampler, only random resized cropping and flipping; EMA for
  inference.
- **Results:** ImageNet-1k top-1: MobileViT-XXS 69.0%, MobileViT-XS 74.8%, MobileViT-S 78.4%.
  MS-COCO with SSDLite: MobileViT-S 27.7 mAP (5.7M parameters). PASCAL VOC with DeepLabv3:
  MobileViT-S 79.1 mIoU (6.4M). MobileViT-XS runs in 7.28 ms on the iPhone 12 neural engine.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| MobileViT-XS, XXS | 2021 | Narrower (`d` = 96, 120, 144 and 64, 80, 96), MV2 expansion 2 for XXS | — |
| MobileViTv2 | 2022 | Separable self-attention with linear cost `O(k)` and element-wise operations instead of multi-head attention; 75.6% top-1 with about 3M parameters, 3.2x faster than MobileViT on a mobile device | — |

## Lineage

- **Predecessors:** [MobileNet](mobilenet.md) (MV2 inverted residuals),
  [Vision Transformer](vision-transformer.md), [DeiT](deit.md).
- **Successors:** MobileViTv2.

## Strengths and weaknesses

### Strengths

- Higher accuracy than light-weight CNNs and ViTs of the same size, with a simple training
  recipe (300 epochs, basic augmentation).
- Global receptive field from stride 8 on, while convolutions keep the spatial inductive bias.
- General-purpose backbone for classification, detection and segmentation.

### Weaknesses

- Slower than MobileNetV2 in practice despite fewer parameters: MobileNetV2 runs in 0.92 ms vs.
  7.28 ms on the iPhone 12 neural engine, partly because unfold and fold were not hardware
  accelerated.
- Self-attention cost is still quadratic in the number of patches (addressed by MobileViTv2).
- More FLOPs than MobileNetV2 at the same input size (0.7G vs. 0.3G).

## SiNND

```sinnd
import std.nn

layer MV2Block(x: [N, C, H, W]; out: int, stride: int = 1, expansion: int = 4)
    -> (y: [N, out, Ho, Wo]) {
    """MobileNetV2 inverted residual with Swish: 1x1 expansion, 3x3 depthwise, 1x1 projection."""
    let Ho = cdiv(H, stride)
    let Wo = cdiv(W, stride)
    let hidden = expansion * C
    h = SiLU(BatchNorm(Conv(x, out=hidden, kernel=1, use_bias=false)))
    h = SiLU(BatchNorm(Conv(h; out=hidden, kernel=3, stride, pad=:same, groups=hidden,
                            use_bias=false)))
    y = BatchNorm(Conv(h; out, kernel=1, use_bias=false))
    if stride == 1 && out == C {
        y = y + x
    }
}

layer MobileViTBlock(x: [N, C, H, W]; dim: int, depth: int, patch: int = 2, heads: int = 4)
    -> (y: [N, C, H, W]) {
    """Local conv representation, unfold, transformers per patch position, fold, fusion (Fig. 1b)."""
    let (nh, nw) = (H / patch, W / patch)
    h = SiLU(BatchNorm(Conv(x, out=C, kernel=3, pad=:same, use_bias=false)))
    h = Conv(h, out=dim, kernel=1, use_bias=false)
    # unfold: X_U[p] holds the pixel p of every patch, [N·P, patches, d]
    u = Rearrange(h, [N, dim, (nh, Py), (nw, Px)], [(N, Py, Px), (nh, nw), dim])
    for i in 0:depth {
        u = u + MultiHeadAttention(LayerNorm(u); heads)
        u = u + MLP(LayerNorm(u), hidden=2dim, act=SiLU)
    }
    u = LayerNorm(u)
    f = Rearrange(u, [(N, Py, Px), (nh, nw), dim], [N, dim, (nh, Py), (nw, Px)])   # fold
    f = SiLU(BatchNorm(Conv(f, out=C, kernel=1, use_bias=false)))
    y = SiLU(BatchNorm(Conv(Concat(x, f, axis=1), out=C, kernel=3, pad=:same, use_bias=false)))
}

model MobileViT(img: [N, 3, 256, 256]; classes: int = 1000) -> (logits: [N, classes]) {
    """MobileViT-S: MV2 blocks and MobileViT blocks with d = 144, 192, 240 and L = 2, 4, 3."""
    let stages = ((96, 144, 2), (128, 192, 4), (160, 240, 3))
    x = SiLU(BatchNorm(Conv(img, out=16, kernel=3, stride=2, pad=:same, use_bias=false)))
    x = MV2Block(x, out=32)
    x = MV2Block(x, out=64, stride=2)
    for i in 0:2 {
        x = MV2Block(x, out=64)
    }
    for (width, dim, depth) in stages {
        group "Stage" {
            x = MV2Block(x, out=width, stride=2)
            x = MobileViTBlock(x; dim, depth)
        }
    }
    x = SiLU(BatchNorm(Conv(x, out=640, kernel=1, use_bias=false)))  # [N, 640, 8, 8]
    logits = Linear(GlobalAvgPool(x), out=classes)
}
```

- **Fidelity:** faithful: MobileViT-S as `mobilevit` mode `small` of CVNets at 256x256
  (5,578,632 parameters without BatchNorm statistics). Unfold and fold follow the reference
  reshapes exactly; the resize for maps not divisible by the patch size is left out (never needed
  at 256x256), as are dropout and the classifier dropout.
- **Std ops:** `Conv` (depthwise with `groups`), `BatchNorm`, `SiLU` (Swish), `MultiHeadAttention`,
  `MLP`, `LayerNorm`, `Concat`, `GlobalAvgPool`, `Rearrange`, `Linear`.
- **Local layers:** `MV2Block`, `MobileViTBlock`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Sachin Mehta, Mohammad Rastegari, "MobileViT: light-weight, general-purpose, and
  mobile-friendly vision transformer", ICLR 2022. <https://arxiv.org/abs/2110.02178>
- **Code:** <https://github.com/apple/ml-cvnets>
- **Reference implementation:** CVNets `mobilevit_block.py`
  <https://github.com/apple/ml-cvnets/blob/main/cvnets/modules/mobilevit_block.py>; timm
  `mobilevit_s`
- **Further reading:** Sachin Mehta, Mohammad Rastegari, "Separable self-attention for mobile
  vision transformers" (MobileViTv2), 2022, <https://arxiv.org/abs/2206.02680>
