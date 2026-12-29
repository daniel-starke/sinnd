---
name: Xception
aliases: [Extreme Inception]
authors: [François Chollet]
organization: [Google]
published: 2016-10-07
venue: CVPR 2017
field: vision/classification
fields: [vision/segmentation, vision/detection]
tags: [cnn, convolution, depthwise-separable-convolution, depthwise-convolution, residual, batch-normalization]
parameters:
  Xception: 22.9M
compute:
  Xception: 8.4 GMACs @ 299²
license: Apache-2.0
sinnd: faithful
---

# Xception

A convolutional network built entirely from depthwise separable convolutions with residual
connections, interpreted as the extreme form of the [Inception](inception.md) module in which
spatial and cross-channel correlations are mapped fully separately. With the parameter count of
Inception v3 it is slightly more accurate on ImageNet and clearly better on the larger JFT
dataset.

## Purpose and applications

Built to test the hypothesis behind Inception, that cross-channel and spatial correlations can be
decoupled, in its strongest form, and to give a simpler architecture with the same capacity.
Xception is a backbone of semantic segmentation (the aligned Xception of
[DeepLab](deeplab.md) v3+) and detection, ships with Keras, and made depthwise separable
convolutions a standard building block next to [MobileNet](mobilenet.md).

## Key innovations

- **Extreme Inception hypothesis**: an Inception module splits the channels into a few groups
  with their own spatial convolutions; in the extreme, every channel has its own spatial
  convolution after a 1x1 convolution, which is a depthwise separable convolution.
- **Depthwise separable convolutions throughout**: all 3x3 convolutions after the stem are a
  depthwise 3x3 convolution followed by a pointwise 1x1 convolution (the reverse order of the
  extreme Inception module, which the paper calls immaterial in a stack).
- **No nonlinearity inside the separable convolution**: an ablation shows that leaving out ReLU
  or ELU between the depthwise and pointwise steps converges faster and to better accuracy, unlike
  in Inception modules.
- **Linear residual stacks**: 36 convolution layers in 14 modules, all but the first and last
  with linear residual connections, which speed up convergence and improve the result.

## Architecture

The entry flow downsamples with two plain 3x3 convolutions and three residual blocks of two
separable convolutions and 3x3 max pooling with stride 2, whose shortcuts are 1x1 convolutions
with stride 2. The middle flow repeats eight identity residual blocks of three separable
convolutions with 728 channels at 19x19. The exit flow has one more downsampling block (728 and
1024 channels), two separable convolutions with 1536 and 2048 channels, global average pooling and
a linear classifier. Every convolution is followed by batch normalization; ReLU sits before each
separable convolution inside the blocks. Reference variant: Xception of the paper.

| Stage | Operation | Output shape |
|---|---|---|
| Input | RGB image | `[N, 3, 299, 299]` |
| Entry stem | conv 3x3/2 32, conv 3x3 64 (no padding) | `[N, 64, 147, 147]` |
| Entry blocks | three residual blocks of 128, 256, 728 channels, each halving the size | `[N, 728, 19, 19]` |
| Middle flow | 8 blocks of three separable conv 728 | `[N, 728, 19, 19]` |
| Exit block | separable conv 728 and 1024, max pool | `[N, 1024, 10, 10]` |
| Exit | separable conv 1536, 2048 | `[N, 2048, 10, 10]` |
| Head | global average pooling | `[N, 2048]` |
| Output | linear (logistic regression) | `[N, classes]` |

## Features

- 299x299 RGB input, scaled to `[-1, 1]` like Inception v3.
- Regular modular structure, simpler to modify than Inception v3.
- Pre-trained ImageNet weights in Keras applications and timm (`legacy_xception`, ported from
  Keras); aligned Xception-65/71 checkpoints in the DeepLab model zoo.

## Compute and data

- **Training data:** ImageNet-1K (1.28 million images); JFT, an internal Google dataset of 350
  million images in 17,000 classes, evaluated on FastEval14k.
- **Training cost:** 60 NVIDIA K80 GPUs with synchronous data parallelism; about 3 days per
  ImageNet run and over a month per (not fully converged) JFT run. ImageNet: SGD with momentum
  0.9, learning rate 0.045 decayed by 0.94 every 2 epochs, weight decay 1e-5, dropout 0.5 before
  the classifier.
- **Results:** ImageNet: 79.0% top-1 and 94.5% top-5 accuracy (single crop), against 78.2% and
  94.1% of Inception v3. JFT FastEval14k MAP@100: 6.78 against 6.50 of Inception v3 with fully
  connected layers, 6.70 against 6.36 without (4.3% relative gain).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Xception without residual connections | 2016 | Ablation of the paper: converges more slowly and to lower accuracy | — |
| Intermediate activation | 2016 | ReLU or ELU between depthwise and pointwise step; worse in the ablation | — |
| Aligned Xception (Xception-65, -71) | 2018 | Deeper middle flow, strided separable convolutions instead of max pooling, BN and ReLU after each depthwise convolution; backbone of DeepLab v3+ | [DeepLab](deeplab.md) |
| MobileNet v1 | 2017 | Depthwise separable convolutions with BN and ReLU between the two steps, no shortcuts, width multiplier | [MobileNet](mobilenet.md) |

## Lineage

- **Predecessors:** [Inception](inception.md) v3, [ResNet](resnet.md), depthwise separable
  convolutions of Laurent Sifre (Google Brain internship 2013, ICLR 2014 talk), factorized networks.
- **Successors:** aligned Xception in [DeepLab](deeplab.md) v3+, [MobileNet](mobilenet.md)
  (concurrent, same building block), [EfficientNet](efficientnet.md),
  [ConvNeXt](convnext.md) (depthwise convolutions in a modern block).

## Strengths and weaknesses

### Strengths

- Simple, regular design: one module type repeated, about 30 lines in Keras.
- More accurate than Inception v3 with the same parameter count; the gain grows with larger
  datasets.
- Separable convolutions decouple spatial and channel mixing efficiently.

### Weaknesses

- Depthwise convolutions have low arithmetic intensity; on GPUs Xception trains and runs slower
  than its multiply-add count suggests.
- Large for mobile use (22.9M parameters, 8.4 GMACs); [MobileNet](mobilenet.md) targets that
  regime.
- 299x299 input with unpadded stem and odd sizes complicate dense prediction; the aligned variant
  changes the downsampling for that reason.

## SiNND

```sinnd
import std.nn

layer SeparableConv(x: [N, C, H, W]; out: int) -> (y: [N, out, H, W]) {
    """Depthwise 3x3 convolution followed by a pointwise 1x1 convolution, no nonlinearity between."""
    y = Conv(Conv(x, out=C, kernel=3, pad=:same, groups=C, use_bias=false); out, kernel=1,
             use_bias=false)
}

layer XceptionBlock(x: [N, C, H, W]; widths: (int...), stride: int = 1, relu_first: bool = true)
    -> (y: [N, widths[-1], Ho, Wo]) {
    """Separable convolutions with batch normalization around a linear residual connection."""
    let Ho = cdiv(H, stride)
    let Wo = cdiv(W, stride)
    h = x
    for (i, width) in enumerate(widths) {
        if relu_first || i > 0 {
            h = ReLU(h)
        }
        h = BatchNorm(SeparableConv(h, out=width))
    }
    skip = x
    if stride != 1 {
        h = MaxPool(h; kernel=3, stride, pad=:same)
        @label("projection")
        skip = BatchNorm(Conv(x; out=widths[-1], kernel=1, stride, use_bias=false))
    }
    y = h + skip
}

model Xception(img: [N, 3, 299, 299]; middle: int = 8, classes: int = 1000)
    -> (logits: [N, classes]) {
    """Xception: entry flow, eight middle-flow blocks, exit flow."""
    group "Entry flow" {
        x = ReLU(BatchNorm(Conv(img, out=32, kernel=3, stride=2, use_bias=false)))  # 149²
        x = ReLU(BatchNorm(Conv(x, out=64, kernel=3, use_bias=false)))              # 147²
        x = XceptionBlock(x, widths=(128, 128), stride=2, relu_first=false)           # 74²
        x = XceptionBlock(x, widths=(256, 256), stride=2)                             # 37²
        x = XceptionBlock(x, widths=(728, 728), stride=2)                             # 19²
    }
    group "Middle flow" {
        for i in 0:middle {
            x = XceptionBlock(x, widths=(728, 728, 728))
        }
    }
    group "Exit flow" {
        x = XceptionBlock(x, widths=(728, 1024), stride=2)                            # 10²
        x = ReLU(BatchNorm(SeparableConv(x, out=1536)))
        x = ReLU(BatchNorm(SeparableConv(x, out=2048)))
    }
    x = GlobalAvgPool(x)                                                            # [N, 2048]
    logits = Linear(x, out=classes)
}
```

- **Fidelity:** faithful: Xception of the paper (Figure 5) with 22,855,952 parameters, as in Keras
  and timm. The max pooling layers pad one pixel on each side, as in timm's port; Keras pads
  `same`, which is asymmetric for the even 74x74 map (same output sizes, windows shifted by one
  pixel). The dropout before the classifier of the paper's ImageNet training is left out, as in
  Keras.
- **Std ops:** `Conv` (depthwise with `groups=C`), `BatchNorm`, `ReLU`, `MaxPool`,
  `GlobalAvgPool`, `Linear`.
- **Local layers:** `SeparableConv`, `XceptionBlock`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** François Chollet, "Xception: deep learning with depthwise separable convolutions",
  CVPR 2017. <https://arxiv.org/abs/1610.02357>
- **Code:** Keras applications
  <https://github.com/keras-team/keras/blob/master/keras/src/applications/xception.py>
- **Reference implementation:** timm `legacy_xception`
  <https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/xception.py>
- **Further reading:** Chen et al., "Encoder-decoder with atrous separable convolution for
  semantic image segmentation" (DeepLab v3+, aligned Xception), ECCV 2018,
  <https://arxiv.org/abs/1802.02611>
