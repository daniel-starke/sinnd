---
name: MaxViT
aliases: [Multi-Axis Vision Transformer, MaxViT-T, MaxViT-B, MaxViT-XL]
authors: [Zhengzhong Tu, Hossein Talebi, Han Zhang, Feng Yang, Peyman Milanfar, et al.]
organization: [Google Research, University of Texas at Austin]
published: 2022-04-04
venue: ECCV 2022
field: vision/classification
fields: [vision/detection, vision/segmentation, generative/image]
tags: [transformer, cnn, hybrid, multi-axis-attention, block-attention, grid-attention, relative-position-bias, mbconv, squeeze-excitation, backbone]
parameters:
  MaxViT-T: 31M
  MaxViT-S: 69M
  MaxViT-B: 120M
  MaxViT-L: 212M
  MaxViT-XL: 475M
compute:
  MaxViT-T: 5.6 GFLOPs @ 224²
  MaxViT-B: 23.4 GFLOPs @ 224²
  MaxViT-XL: 535.2 GFLOPs @ 512²
license: Apache-2.0
sinnd: faithful
---

# MaxViT

A hierarchical hybrid backbone whose blocks stack an MBConv convolution with two sparse forms of
self-attention: block attention within non-overlapping 7x7 windows (local) and grid attention
over a dilated 7x7 grid that spans the whole map (global). Both have linear cost in the image
size, so every block mixes local and global information at any resolution. MaxViT reached
86.5% ImageNet-1K top-1 without extra data and 89.5% with JFT-300M pre-training, and also serves
as a detection backbone and a GAN generator block.

## Purpose and applications

Full self-attention is quadratic in the number of pixels, and window attention as in Swin is
local and underfits on very large datasets. MaxViT decomposes attention along two spatial axes
to obtain global interaction at linear cost, without masks, padding or cyclic shifts. It is a
general vision backbone: classification, COCO detection and instance segmentation (Cascade Mask
R-CNN), image aesthetics assessment and, with the multi-axis attention alone, unconditional image
generation.

## Key innovations

- **Multi-axis attention (Max-SA)**: block attention partitions the map into `(H/P x W/P, P x P)`
  windows and attends within each window; grid attention partitions it into `(G x G, H/G x W/G)`
  and attends among the `G x G` positions spaced `H/G` apart, a dilated global mixing. With
  `P = G = 7`, both cost the same and are linear in the image size.
- **MaxViT block**: MBConv with squeeze-and-excitation, then block attention with FFN, then grid
  attention with FFN, all with pre-normalization and residual connections; one block type for
  the whole network.
- **Depthwise convolution as position encoding**: the MBConv before attention acts as a
  conditional position encoding, so no explicit position embeddings are used; attention adds a
  learned relative position bias.

## Architecture

A stem of two 3x3 convolutions (the first with stride 2, BatchNorm and GELU) halves the
resolution. Four stages of MaxViT blocks follow at strides 4, 8, 16 and 32; the first block of a
stage downsamples in the depthwise convolution of its MBConv, and the shortcut uses 2x2 average
pooling and a 1x1 convolution when the channel count changes. MBConv: pre-BatchNorm, 1x1
expansion by 4, 3x3 depthwise convolution, squeeze-and-excitation (reduction to 0.25 of the
output channels, Swish, sigmoid gate), 1x1 projection. Attention uses heads of size 32, a relative
position bias table of `(2·7 - 1)²` entries per head and an FFN of width `4C` with GELU. The head
averages over space, applies LayerNorm, a dense layer with tanh and the classifier. Reference
variant: MaxViT-T, channels `(64, 128, 256, 512)`, blocks `(2, 2, 5, 2)`.

| Stage | Operation | Output shape |
|---|---|---|
| Input | RGB image | `[N, 3, 224, 224]` |
| Stem | conv 3x3/2, BN, GELU, conv 3x3, 64 | `[N, 64, 112, 112]` |
| Stage 1 | 2 MaxViT blocks, 2 heads | `[N, 64, 56, 56]` |
| Stage 2 | 2 MaxViT blocks, 4 heads | `[N, 128, 28, 28]` |
| Stage 3 | 5 MaxViT blocks, 8 heads | `[N, 256, 14, 14]` |
| Stage 4 | 2 MaxViT blocks, 16 heads | `[N, 512, 7, 7]` |
| Head | average pooling, LayerNorm, dense 512, tanh | `[N, 512]` |
| Output | linear | `[N, classes]` |

## Features

- RGB input at 224, 384 or 512; the window and grid size follow the input (7 at 224, 12 at 384,
  16 at 512 in the official configurations), and the relative position bias is resized when
  fine-tuning at a higher resolution.
- Global receptive field in every block at linear cost; no masks or shifts, so implementation is
  plain reshapes and transposes.
- Code and checkpoints (ImageNet-1K, ImageNet-21K) in the official TensorFlow repository;
  torchvision (`maxvit_t`) and timm.

## Compute and data

- **Training data:** ImageNet-1K; ImageNet-21K and JFT-300M for pre-training; COCO2017 for
  detection and segmentation (ImageNet-1K pre-trained backbones at 896x896).
- **Training cost:** ImageNet-1K: AdamW for 300 epochs, batch 4096, peak learning rate 3e-3 with
  10K warm-up steps and cosine decay, weight decay 0.05, RandAugment, Mixup, label smoothing 0.1,
  stochastic depth 0.2 for MaxViT-T, gradient clipping 1.0.
- **Results:** ImageNet-1K top-1: MaxViT-T 83.62% at 224 (31M parameters, 5.6G FLOPs), 85.24%
  at 384 and 85.72% at 512; MaxViT-L 86.70% at 512. With ImageNet-21K pre-training MaxViT-XL
  88.70% and with JFT-300M 89.53% (both at 512). COCO with Cascade Mask R-CNN: MaxViT-T 52.1
  box AP and 44.6 mask AP.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| MaxViT-T, S, B, L, XL | 2022 | Channels 64 to 192 in stage 1, blocks `(2, 2, 5, 2)` for T and S, `(2, 6, 14, 2)` for B, L, XL | — |
| CoAtNet | 2021 | Earlier Google hybrid: MBConv stages followed by stages of full relative self-attention (C-C-T-T layout) | — |
| MaxViT generator | 2022 | MaxViT blocks in a GAN generator for unconditional 128x128 ImageNet generation (paper Sec. 4.4) | — |

## Lineage

- **Predecessors:** CoAtNet (MBConv plus relative attention), [Swin Transformer](swin-transformer.md)
  (window attention), [EfficientNet](efficientnet.md) and [MobileNet](mobilenet.md) (MBConv),
  [SENet](senet.md) (squeeze-and-excitation), [Vision Transformer](vision-transformer.md).
- **Successors:** multi-axis attention as a drop-in replacement for Swin's window attention.

## Strengths and weaknesses

### Strengths

- Local and global interaction in every block at linear cost; scales to high resolutions.
- Strong accuracy across data scales (ImageNet-1K, ImageNet-21K, JFT-300M) and good transfer to
  detection.
- Simpler than shifted windows: no masks, padding or cyclic shifts.

### Weaknesses

- Each stage's map must be divisible by the window and grid size (7), constraining input sizes.
- Many reshapes and transposes per block; lower throughput than ConvNeXt at similar size in the
  paper's own table (MaxViT-S 242.5 vs. ConvNeXt-S 447.1 images/s on a V100 at 224).
- Three sub-blocks per block make the network deep and the graph large.

## SiNND

```sinnd
import std.nn

layer MBConv(x: [N, C, H, W]; out: int, stride: int = 1) -> (y: [N, out, Ho, Wo]) {
    """Pre-norm MBConv: BN, 1x1 expansion 4x, 3x3 depthwise, SE (ratio 0.25), 1x1 projection."""
    let (Ho, Wo) = (cdiv(H, stride), cdiv(W, stride))
    let mid = 4out
    h = GELU(BatchNorm(Conv(BatchNorm(x, eps=1e-3), out=mid, kernel=1, use_bias=false),
                       eps=1e-3))
    h = GELU(BatchNorm(Conv(h; out=mid, kernel=3, stride, pad=:same, groups=mid,
                            use_bias=false), eps=1e-3))
    gate = Sigmoid(Linear(SiLU(Linear(GlobalAvgPool(h), out=out ÷ 4)), out=mid))
    h = Conv(h .* Reshape(gate, [N, mid, 1, 1]); out, kernel=1)
    shortcut = x
    if stride > 1 {
        shortcut = AvgPool(shortcut, kernel=stride)
    }
    if C != out {
        shortcut = Conv(shortcut; out, kernel=1)
    }
    y = shortcut + h
}

layer RelativeAttention(x: [N, G, T, D], index: [T, T]; window: int, head_size: int = 32)
    -> (y: [N, G, T, D]) {
    """Multi-head self-attention within each of `G` groups with a relative position bias."""
    let heads = D / head_size
    param table: [(2window - 1)^2, heads]
    qkv = Rearrange(Linear(x, out=3D), [N, G, T, (K, heads, head_size)],
                    [K, N, G, heads, T, head_size])
    bias = Rearrange(Gather(table, index), [T, Tk, heads], [heads, T, Tk])
    scores = qkv[0] * (1 / sqrt(head_size)) * qkv[1]' .+ bias
    a = Softmax(scores) * qkv[2]                                       # [N, G, heads, T, d]
    y = Linear(Rearrange(a, [N, G, heads, T, head_size], [N, G, T, (heads, head_size)]), out=D)
}

layer PartitionAttention(x: [N, C, H, W], index: [T, T]; window: int = 7, grid: bool = false)
    -> (y: [N, C, H, W]) {
    """Block attention in P x P windows, or grid attention over a dilated G x G grid (Fig. 3)."""
    let (Mh, Mw) = (window, window)
    if grid {
        t = Rearrange(x, [N, C, (Mh, Gh), (Mw, Gw)], [N, (Gh, Gw), (Mh, Mw), C])
    } else {
        t = Rearrange(x, [N, C, (Gh, Mh), (Gw, Mw)], [N, (Gh, Gw), (Mh, Mw), C])
    }
    t = t + RelativeAttention(LayerNorm(t), index; window)
    t = t + MLP(LayerNorm(t), hidden=4C)
    if grid {
        y = Rearrange(t, [N, (Gh, Gw), (Mh, Mw), C], [N, C, (Mh, Gh), (Mw, Gw)])
    } else {
        y = Rearrange(t, [N, (Gh, Gw), (Mh, Mw), C], [N, C, (Gh, Mh), (Gw, Mw)])
    }
}

model MaxViT(img: [N, 3, 224, 224]; classes: int = 1000, window: int = 7)
    -> (logits: [N, classes]) {
    """MaxViT-T: channels (64, 128, 256, 512), blocks (2, 2, 5, 2), head size 32, P = G = 7."""
    let stages = ((2, 64), (2, 128), (5, 256), (2, 512))
    let index = for i in 0:window^2 {
        let row = for j in 0:window^2 {
            let dy = i ÷ window - j ÷ window + window - 1
            yield dy * (2window - 1) + i % window - j % window + window - 1
        }
        yield row
    }
    relative = const(index)                                            # [49, 49]
    x = GELU(BatchNorm(Conv(img, out=64, kernel=3, stride=2, pad=:same), eps=1e-3))
    x = Conv(x, out=64, kernel=3, pad=:same)                             # [N, 64, 112, 112]
    for (depth, width) in stages {
        group "Stage" {
            for i in 0:depth {
                x = MBConv(x, out=width, stride=ifelse(i == 0, 2, 1))
                x = PartitionAttention(x, relative; window)
                x = PartitionAttention(x, relative; window, grid=true)
            }
        }
    }
    h = Tanh(Linear(LayerNorm(GlobalAvgPool(x)), out=512))           # x: [N, 512, 7, 7]
    logits = Linear(h, out=classes)
}
```

- **Fidelity:** faithful: MaxViT-T as the official TensorFlow code (30,916,528 parameters).
  Stride-2 convolutions pad symmetrically (PyTorch convention); the TensorFlow reference pads
  `same`, i.e. one pixel at the bottom and right only. torchvision `maxvit_t` (30,919,624
  parameters) differs in parameter-free details and biases: it scales attention by `1/√C` instead
  of `1/√32`, pools the shortcut 3x3 with padding instead of 2x2, always adds the 1x1 shortcut
  convolution in the first block of a stage, and has no bias in the first stem convolution and
  the classifier. With the same weights, the ONNX export matches torchvision patched to the
  official details (max difference 2e-6). Stochastic depth is left out.
- **Std ops:** `Conv` (depthwise with `groups`), `BatchNorm`, `GELU`, `SiLU`, `Sigmoid`, `Linear`,
  `GlobalAvgPool`, `AvgPool`, `LayerNorm`, `MLP`, `Softmax`, `Gather`, `Tanh`, `Reshape`,
  `Rearrange`, `const`.
- **Local layers:** `MBConv`, `RelativeAttention`, `PartitionAttention`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Zhengzhong Tu, Hossein Talebi, Han Zhang, Feng Yang, Peyman Milanfar, Alan Bovik,
  Yinxiao Li, "MaxViT: multi-axis vision transformer", ECCV 2022.
  <https://arxiv.org/abs/2204.01697>
- **Code:** <https://github.com/google-research/maxvit>
- **Reference implementation:** torchvision `maxvit_t`
  <https://github.com/pytorch/vision/blob/main/torchvision/models/maxvit.py>
- **Further reading:** Zihang Dai, Hanxiao Liu, Quoc V. Le, Mingxing Tan, "CoAtNet: marrying
  convolution and attention for all data sizes", NeurIPS 2021, <https://arxiv.org/abs/2106.04803>
