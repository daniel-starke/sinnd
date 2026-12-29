---
name: EfficientNet
aliases: [EfficientNetV1, EfficientNetV2, EfficientNet-B0]
authors: [Mingxing Tan, Quoc V. Le]
organization: [Google]
published: 2019-05-28
venue: ICML 2019
field: vision/classification
fields: [vision/detection, vision/segmentation]
tags: [cnn, convolution, compound-scaling, neural-architecture-search, inverted-residual, depthwise-convolution, squeeze-and-excitation, silu, batch-normalization]
parameters:
  EfficientNet-B0: 5.3M
  EfficientNet-B7: 66M
  EfficientNetV2-S: 21.5M
compute:
  EfficientNet-B0: 0.39 GFLOPs @ 224²
  EfficientNet-B7: 37 GFLOPs @ 600²
license: Apache-2.0
sinnd: faithful
---

# EfficientNet

A family of convolutional networks obtained by scaling one searched base network, EfficientNet-B0,
with a compound coefficient that grows depth, width and input resolution together. With 66M
parameters, EfficientNet-B7 matched the best ImageNet accuracy of its time while being 8.4x
smaller and 6.1x faster than GPipe.

## Purpose and applications

Built to answer how a CNN should be scaled up for a larger compute budget. Earlier work scaled
one dimension (depth for [ResNet](resnet.md), width for Wide ResNet, or resolution) by hand.
EfficientNets are common ImageNet classifiers and transfer backbones, the base of
[EfficientDet](efficientdet.md), and a standard baseline for accuracy against FLOPs and
parameters.

## Key innovations

- **Compound scaling**: depth `d = α^φ`, width `w = β^φ` and resolution `r = γ^φ` grow with one
  coefficient `φ` under the constraint `α · β² · γ² ≈ 2`, so each step of `φ` about doubles the
  FLOPs. A small grid search on B0 gives `α = 1.2`, `β = 1.1`, `γ = 1.15`.
- **Searched base network**: B0 comes from a multi-objective neural architecture search for
  accuracy and FLOPs (target 400M FLOPs), in the search space of MnasNet. Its block is the mobile
  inverted bottleneck (MBConv) of [MobileNet](mobilenet.md) V2 with
  [squeeze-and-excitation](senet.md).
- **Scaling instead of searching large models**: B1 to B7 reuse B0's structure and only scale
  it, which avoids the cost of searching large models.

## Architecture

EfficientNet-B0 has a 3x3 convolution with stride 2 and 32 channels, then 16 MBConv blocks in seven
stages (Table 1 of the paper), then a 1x1 convolution to 1280 channels, global average pooling,
dropout 0.2 and the classifier. An MBConv block expands the channels by its factor (1 or 6) with
a 1x1 convolution and applies a depthwise 3x3 or 5x5 convolution. A squeeze-and-excitation step
follows with `C / 4` hidden units, where `C` is the block input width, and a linear 1x1
projection ends the block. It adds its input when the stride is 1 and the width is unchanged.
Batch normalization follows every convolution, SiLU (swish) every convolution except the
projections. Reference variant: EfficientNet-B0 at 224x224.

| Stage | Operation | Output shape |
|---|---|---|
| Input | RGB image | `[N, 3, 224, 224]` |
| Stem | conv 3x3/2, 32 | `[N, 32, 112, 112]` |
| Stage 2 | MBConv1 k3x3, 1 layer | `[N, 16, 112, 112]` |
| Stage 3 | MBConv6 k3x3, 2 layers, stride 2 | `[N, 24, 56, 56]` |
| Stage 4 | MBConv6 k5x5, 2 layers, stride 2 | `[N, 40, 28, 28]` |
| Stage 5 | MBConv6 k3x3, 3 layers, stride 2 | `[N, 80, 14, 14]` |
| Stage 6 | MBConv6 k5x5, 3 layers | `[N, 112, 14, 14]` |
| Stage 7 | MBConv6 k5x5, 4 layers, stride 2 | `[N, 192, 7, 7]` |
| Stage 8 | MBConv6 k3x3, 1 layer | `[N, 320, 7, 7]` |
| Head | conv 1x1, 1280, global average pooling | `[N, 1280]` |
| Output | dropout, linear | `[N, classes]` |

## Features

- RGB input from 224x224 (B0) to 600x600 (B7), set by the scaling coefficient.
- Width, depth, resolution and dropout of B0 to B7: (1.0, 1.0, 224, 0.2), (1.0, 1.1, 240, 0.2),
  (1.1, 1.2, 260, 0.3), (1.2, 1.4, 300, 0.3), (1.4, 1.8, 380, 0.4), (1.6, 2.2, 456, 0.4),
  (1.8, 2.6, 528, 0.5), (2.0, 3.1, 600, 0.5).
- Pre-trained checkpoints in the official TensorFlow repository (also AutoAugment, AdvProp and
  Noisy Student weights), torchvision (`efficientnet_b0` to `_b7`, `efficientnet_v2_s/m/l`), Keras
  applications and timm.

## Compute and data

- **Training data:** ImageNet-1K (1.28 million images); transfer learning on CIFAR-10,
  CIFAR-100, Birdsnap, Stanford Cars, Flowers and other datasets.
- **Training cost:** RMSProp with decay 0.9 and momentum 0.9, batch norm momentum 0.99, weight
  decay 1e-5, learning rate 0.256 decayed by 0.97 every 2.4 epochs, SiLU, AutoAugment,
  stochastic depth with survival probability 0.8, dropout from 0.2 (B0) to 0.5 (B7).
- **Results:** ImageNet top-1 / top-5: B0 77.1% / 93.3% with 5.3M parameters and 0.39B FLOPs;
  B7 84.3% / 97.0% with 66M parameters and 37B FLOPs. torchvision's ported B0 reaches 77.692%.
  EfficientNetV2-S reaches 83.9% with 22M parameters and 8.8B FLOPs; pre-trained on
  ImageNet-21k, EfficientNetV2 reaches 87.3% and trains 5x to 11x faster than ViT with the same
  resources.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| EfficientNet-B1 to B7 | 2019 | Compound scaling of B0 (coefficients above); B8 and L2 in later checkpoints | — |
| Noisy Student, AdvProp | 2019 | Same networks with self-training on unlabeled images or adversarial examples | — |
| EfficientNet-Lite0 to Lite4 | — | ReLU6 instead of SiLU and no squeeze-and-excitation for mobile accelerators and post-training quantization; stem and head fixed while scaling | — |
| EfficientNetV2 (S, M, L) | 2021 | Fused-MBConv (one regular 3x3 convolution instead of the 1x1 expansion and depthwise 3x3) in early stages, found by training-aware NAS; progressive learning raises image size and regularization together | — |
| EfficientDet | 2019 | EfficientNet backbone with BiFPN and compound scaling for detection | [EfficientDet](efficientdet.md) |

## Lineage

- **Predecessors:** [MobileNet](mobilenet.md) V2 (inverted residuals), MnasNet (search space),
  [SENet](senet.md) (squeeze-and-excitation), [ResNet](resnet.md) and Wide ResNet (single
  dimension scaling).
- **Successors:** [EfficientDet](efficientdet.md), [MobileNet](mobilenet.md) V3 (concurrent),
  [RegNet](regnet.md) (compares against it), [NFNet](nfnet.md), [ConvNeXt](convnext.md).

## Strengths and weaknesses

### Strengths

- High accuracy for its parameters and FLOPs across a wide range of budgets.
- One rule scales the whole family; B0 to B7 cover from mobile to large models.
- Transfers well to other classification datasets and detection.

### Weaknesses

- Depthwise convolutions and SE make it slower on GPUs than its FLOPs suggest; RegNet reports up
  to 5x faster models at equal FLOPs and accuracy.
- Large resolutions (600x600 for B7) need much activation memory in training.
- The result depends on a long training recipe (AutoAugment, stochastic depth, long schedules).

## SiNND

```sinnd
import std.nn

layer SqueezeExcitation(x: [N, C, H, W]; hidden: int) -> (y: [N, C, H, W]) {
    """Squeeze-and-excitation with a SiLU bottleneck of `hidden` units and a sigmoid gate."""
    gate = Sigmoid(Linear(SiLU(Linear(GlobalAvgPool(x), out=hidden)), out=C))
    y = x .* Reshape(gate, [N, C, 1, 1])
}

layer MBConv(x: [N, C, H, W]; out: int, kernel: int, expansion: int = 6, stride: int = 1)
    -> (y: [N, out, Ho, Wo]) {
    """Mobile inverted bottleneck with squeeze-and-excitation (ratio 0.25 of the input channels)."""
    let Ho = cdiv(H, stride)
    let Wo = cdiv(W, stride)
    let E = expansion * C
    h = x
    if expansion != 1 {
        h = SiLU(BatchNorm(Conv(h, out=E, kernel=1, use_bias=false)))
    }
    h = SiLU(BatchNorm(Conv(h; out=E, kernel, stride, pad=kernel ÷ 2, groups=E, use_bias=false)))
    h = SqueezeExcitation(h, hidden=C / 4)
    y = BatchNorm(Conv(h; out, kernel=1, use_bias=false))
    if stride == 1 && out == C {
        y = y + x
    }
}

model EfficientNet(img: [N, 3, 224, 224]; classes: int = 1000) -> (logits: [N, classes]) {
    """EfficientNet-B0 (Table 1: expansion, kernel, stride, channels, layers per stage)."""
    let stages = ((1, 3, 1, 16, 1), (6, 3, 2, 24, 2), (6, 5, 2, 40, 2), (6, 3, 2, 80, 3),
                  (6, 5, 1, 112, 3), (6, 5, 2, 192, 4), (6, 3, 1, 320, 1))
    x = SiLU(BatchNorm(Conv(img, out=32, kernel=3, stride=2, pad=:same, use_bias=false)))
    for (expansion, kernel, stride, channels, layers) in stages {
        group "Stage" {
            for i in 0:layers {
                x = MBConv(x; out=channels, kernel, expansion, stride=ifelse(i == 0, stride, 1))
            }
        }
    }
    x = SiLU(BatchNorm(Conv(x, out=1280, kernel=1, use_bias=false)))     # [N, 1280, 7, 7]
    x = Dropout(GlobalAvgPool(x), p=0.2)
    logits = Linear(x, out=classes)
}
```

- **Fidelity:** faithful: EfficientNet-B0 (Table 1 and the block strings of the official builder)
  with 5,288,548 parameters, as in torchvision. Stochastic depth, a training-only regularizer, is
  left out. The fully connected layers of the SE step are `Linear` layers; the reference writes
  them as 1x1 convolutions with bias, which is equivalent.
- **Std ops:** `Conv` (depthwise with `groups`), `BatchNorm`, `SiLU`, `Sigmoid`,
  `GlobalAvgPool`, `Linear`, `Reshape`, `Dropout`.
- **Local layers:** `SqueezeExcitation`, `MBConv`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Mingxing Tan, Quoc V. Le, "EfficientNet: rethinking model scaling for convolutional
  neural networks", ICML 2019. <https://arxiv.org/abs/1905.11946>
- **Code:** <https://github.com/tensorflow/tpu/tree/master/models/official/efficientnet>
- **Reference implementation:** torchvision `efficientnet_b0`
  <https://github.com/pytorch/vision/blob/main/torchvision/models/efficientnet.py>
- **Further reading:** Mingxing Tan, Quoc V. Le, "EfficientNetV2: smaller models and faster
  training", ICML 2021, <https://arxiv.org/abs/2104.00298>
