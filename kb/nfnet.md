---
name: NFNet
aliases: [Normalizer-Free Networks, NFNet-F0, NF-ResNet]
authors: [Andrew Brock, Soham De, Samuel L. Smith, Karen Simonyan]
organization: [DeepMind]
published: 2021-02-11
venue: ICML 2021
field: vision/classification
tags: [cnn, convolution, normalizer-free, weight-standardization, adaptive-gradient-clipping, squeeze-and-excitation, grouped-convolution, gelu]
parameters:
  NFNet-F0: 71.5M
  NFNet-F1: 132.6M
  NFNet-F6: 438.4M
compute:
  NFNet-F0: 12.38 GFLOPs @ 256²
license: Apache-2.0
sinnd: faithful
---

# NFNet

Normalizer-Free ResNets: deep residual networks without batch normalization or any other
activation normalization, made trainable by Scaled Weight Standardization, residual branches
scaled at initialization and adaptive gradient clipping. NFNet-F1 matched EfficientNet-B7 on
ImageNet while training 8.7x faster, and NFNet-F6 with SAM set a new state of the art of 86.5%
top-1.

## Purpose and applications

Batch normalization is expensive, behaves differently in training and inference, couples the
examples of a batch, and causes implementation errors in distributed training. NFNets remove it
while keeping its benefits: efficient large-batch training, stability with strong augmentation
and high accuracy. They were designed for training latency on TPUs and GPUs and are used as image
classifiers and as backbones for large-scale pre-training, where they fine-tune better than
batch-normalized networks.

## Key innovations

- **Adaptive gradient clipping (AGC)**: clips the gradient of each unit when the ratio of its
  gradient norm to its weight norm exceeds a threshold `λ` (0.01 at batch size 1024 to 4096),
  which keeps training stable at batch size 4096 and with strong augmentations. It is applied to
  every layer except the final linear classifier.
- **Normalizer-free residual blocks** (from NF-ResNets, Brock et al. 2021): `h + α f(h / β)`,
  where `β` is the predicted standard deviation of the block input (variance grows by `α²` per
  block and resets at each stage transition) and `α = 0.2`; a zero-initialized SkipInit gain on
  each residual branch.
- **Scaled Weight Standardization**: every convolution standardizes its weight per output
  channel, `Ŵ = γ · (W - mean) / (std · √fan_in)` with a learnable gain, which removes the mean
  shift of the activations; nonlinearities are scaled by fixed gains (1.7015 for GELU) to keep
  the variance.
- **Architecture for training speed**: an SE-ResNeXt-D with group width 128, a second grouped
  3x3 convolution in each bottleneck, stage depths `[1, 2, 6, 3] · N` and widths
  `[256, 512, 1536, 1536]`, and a simple scaling rule from F0 to F6.

## Architecture

The stem has four 3x3 convolutions (16 with stride 2, 32, 64, 128 with stride 2), a scaled GELU
between them. Four stages of normalizer-free bottlenecks follow. A block computes
`act(x) · β`, then a 1x1 convolution to half the output width, two grouped 3x3 convolutions (the
first strided in transition blocks), a 1x1 convolution to the output width and
squeeze-and-excitation whose sigmoid gate is doubled; the branch is multiplied by the SkipInit
gain and `α` and added to the shortcut. Transition blocks use 2x2 average pooling and a 1x1
convolution on `act(x) · β` as the shortcut. A 1x1 convolution to 3072 channels, scaled GELU,
global average pooling, dropout and a linear classifier end the network. All convolutions use
Scaled Weight Standardization and a bias. Reference variant: NFNet-F0 at its test size 256x256
(train size 192x192).

| Stage | Operation | Output shape |
|---|---|---|
| Input | RGB image | `[N, 3, 256, 256]` |
| Stem | 4 conv 3x3 (16/2, 32, 64, 128/2) | `[N, 128, 64, 64]` |
| Stage 1 | 1 block, 256 | `[N, 256, 64, 64]` |
| Stage 2 | 2 blocks, 512, stride 2 | `[N, 512, 32, 32]` |
| Stage 3 | 6 blocks, 1536, stride 2 | `[N, 1536, 16, 16]` |
| Stage 4 | 3 blocks, 1536, stride 2 | `[N, 1536, 8, 8]` |
| Head | conv 1x1, 3072, global average pooling | `[N, 3072]` |
| Output | dropout 0.2, linear | `[N, classes]` |

## Features

- RGB input; train and test sizes grow with the variant, from 192/256 (F0) to 448/576 (F6).
- Batch-independent: no running statistics, the same computation in training and inference.
- Official JAX/Haiku implementation in the deepmind-research repository.

## Compute and data

- **Training data:** ImageNet-1K (ILSVRC2012); large-scale pre-training on a private dataset of
  300 million labeled images, then fine-tuning on ImageNet.
- **Training cost:** 360 epochs at batch size 4096 on TPUv3, Nesterov momentum 0.9, learning
  rate warmed up to 1.6 over 5 epochs then cosine decay, AGC with `λ = 0.01`, MixUp, CutMix,
  RandAugment, dropout and stochastic depth; bfloat16 activations.
- **Results:** ImageNet top-1: F0 83.6% with 71.5M parameters and 12.38B FLOPs (73.3 ms per
  training step on TPUv3); F1 84.7%, matching EfficientNet-B7 while 8.7x faster to train; F5
  86.0%; F6 with SAM 86.5%. After pre-training on 300 million images, the best model reaches
  89.2%.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| NF-ResNets | 2021 | Earlier normalizer-free ResNets with Scaled Weight Standardization, no AGC; match batch-normalized ResNets | — |
| NFNet-F1 to F6 | 2021 | Depths `[1, 2, 6, 3] · N` for `N` = 2 to 7, larger train and test sizes, dropout 0.3 to 0.5 | — |
| NFNet with SAM | 2021 | Sharpness-aware minimization on top of the standard pipeline (F5, F6) | — |
| NF-ResNet-50 to 200 | 2021 | ResNet backbones made normalizer-free for the large-scale pre-training comparison | — |

## Lineage

- **Predecessors:** [ResNet](resnet.md) and ResNet-D, [ResNeXt](resnext.md) (group
  convolutions), [SENet](senet.md) (squeeze-and-excitation), NF-ResNets (Brock et al. 2021),
  SkipInit, Weight Standardization, [EfficientNet](efficientnet.md) (the baseline it is compared
  against).
- **Successors:** —

## Strengths and weaknesses

### Strengths

- No batch statistics: batch-size independent, identical in training and inference, simpler
  distributed training.
- Fast to train for its accuracy on TPUs and GPUs; scales to large batches with AGC.
- Fine-tunes better than batch-normalized networks after large-scale pre-training.

### Weaknesses

- Many parameters and FLOPs for its accuracy compared to EfficientNets (71.5M for F0).
- Depends on AGC, strong augmentation and regularization; without them the models overfit or
  become unstable.
- Weight standardization adds work to every convolution in training; the variance bookkeeping
  (`α`, `β`, gains) must be reproduced exactly when porting.

## SiNND

```sinnd
import std.nn

layer WSConv2d(x: [N, C, H, W]; out: int, kernel: int = 1, stride: int = 1, groups: int = 1)
    -> (y: [N, out, Ho, Wo]) {
    """
    Convolution with Scaled Weight Standardization: `gain * (W - mean) / sqrt(fan_in * var)` per
    output channel (variance floored at 1e-4), then a bias.
    """
    let G = C / groups
    let Ho = (H - 1) ÷ stride + 1
    let Wo = (W - 1) ÷ stride + 1
    param weight: [out, G, kernel, kernel]
    param gain: [out]
    param bias: [out]
    centered = weight .- Reshape(Mean(weight, axes=(1, 2, 3)), [out, 1, 1, 1])
    variance = Mean(centered .* centered, axes=(1, 2, 3))
    scale = gain ./ sqrt(max(variance * (G * kernel * kernel), 1e-4))
    y = Convolve(x, centered .* Reshape(scale, [out, 1, 1, 1]), bias; stride=(stride, stride),
                 pad=(kernel ÷ 2, kernel ÷ 2), groups)
}

layer ScaledGELU(x: [S...]) -> (y: [S...]) {
    """GELU times the gain 1.7015 that keeps the variance of a unit Gaussian input."""
    y = GELU(x) * 1.7015043497085571
}

layer NFBlock(x: [N, C, H, W]; out: int, stride: int = 1, beta: float = 1.0, alpha: float = 0.2)
    -> (y: [N, out, Ho, Wo]) {
    """
    Normalizer-free bottleneck: `x + alpha * skip_gain * f(act(x) * beta)` with two grouped 3x3
    convolutions (group width 128) and squeeze-and-excitation scaled by 2.
    """
    let Ho = (H - 1) ÷ stride + 1
    let Wo = (W - 1) ÷ stride + 1
    let width = out / 2
    let groups = width / 128
    param skip_gain: []
    "SkipInit gain, initialized to zero."
    h = ScaledGELU(x) * beta
    if stride > 1 {
        shortcut = WSConv2d(AvgPool(h, kernel=(2, 2)); out)
    } else if C != out {
        shortcut = WSConv2d(h; out)
    } else {
        shortcut = x
    }
    h = WSConv2d(h, out=width)
    h = WSConv2d(ScaledGELU(h); out=width, kernel=3, stride, groups)
    h = WSConv2d(ScaledGELU(h); out=width, kernel=3, groups)
    h = WSConv2d(ScaledGELU(h); out)
    gate = Sigmoid(Linear(ReLU(Linear(GlobalAvgPool(h), out=out / 2)); out))
    h = h .* Reshape(gate, [N, out, 1, 1]) * 2.0
    y = h .* skip_gain * alpha + shortcut
}

model NFNet(img: [N, 3, 256, 256]; classes: int = 1000, alpha: float = 0.2)
    -> (logits: [N, classes]) {
    """NFNet-F0 (Table 1: depths 1, 2, 6, 3; widths 256, 512, 1536, 1536; test size 256)."""
    let stages = ((256, 1, 1, 0), (512, 2, 2, 1), (1536, 6, 2, 2), (1536, 3, 2, 6))
    x = ScaledGELU(WSConv2d(img, out=16, kernel=3, stride=2))
    x = ScaledGELU(WSConv2d(x, out=32, kernel=3))
    x = ScaledGELU(WSConv2d(x, out=64, kernel=3))
    x = WSConv2d(x, out=128, kernel=3, stride=2)                     # [N, 128, 64, 64]
    for (channels, blocks, stride, previous) in stages {
        group "Stage" {
            for i in 0:blocks {
                # beta = 1 / expected std of the block input; the variance resets at a stage start
                let beta = ifelse(i == 0, 1 / sqrt(1 + previous * alpha^2),
                                  1 / sqrt(1 + i * alpha^2))
                x = NFBlock(x; out=channels, stride=ifelse(i == 0, stride, 1), beta, alpha)
            }
        }
    }
    x = ScaledGELU(WSConv2d(x, out=3072))                              # [N, 3072, 8, 8]
    logits = Linear(Dropout(GlobalAvgPool(x), p=0.2), out=classes)
}
```

- **Fidelity:** faithful: NFNet-F0 as in the official `nfnet.py` and `base.py` (stem, `β` per
  block, SE width `out / 2` with ReLU, doubled gate, final 3072-channel convolution), 71,489,284
  parameters (the paper's 71.5M). Padding is symmetric (`kernel ÷ 2`); the JAX reference pads
  `SAME`, which puts the extra row and column of a strided 3x3 convolution at the bottom and
  right. Stochastic depth and AGC are training-only and not shown.
- **Std ops:** `Convolve` (convolution with the standardized weight as an input), `Mean`,
  `Reshape`, `sqrt`, `max`, `GELU`, `ReLU`, `Sigmoid`, `AvgPool`, `GlobalAvgPool`, `Linear`,
  `Dropout`.
- **Local layers:** `WSConv2d`, `ScaledGELU`, `NFBlock`.
- **ONNX:** exports with `sinnd-onnx`; the weight standardization is part of the graph
  (`--weights random` runs in onnxruntime).

## References

- **Paper:** Andrew Brock, Soham De, Samuel L. Smith, Karen Simonyan, "High-performance
  large-scale image recognition without normalization", ICML 2021.
  <https://arxiv.org/abs/2102.06171>
- **Code:** <https://github.com/google-deepmind/deepmind-research/tree/master/nfnets>
- **Reference implementation:** official `nfnet.py` and `base.py` (JAX/Haiku)
  <https://github.com/google-deepmind/deepmind-research/blob/master/nfnets/nfnet.py>
- **Further reading:** Andrew Brock, Soham De, Samuel L. Smith, "Characterizing signal
  propagation to close the performance gap in unnormalized ResNets", 2021,
  <https://arxiv.org/abs/2101.08692>
