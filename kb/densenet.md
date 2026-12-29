---
name: DenseNet
aliases: [Densely connected convolutional networks, DenseNet-BC, DenseNet-121]
authors: [Gao Huang, Zhuang Liu, Laurens van der Maaten, Kilian Q. Weinberger]
organization: [Cornell University, Tsinghua University, Facebook AI Research]
published: 2016-08-25
venue: CVPR 2017
field: vision/classification
fields: [vision/segmentation, vision/detection]
tags: [cnn, convolution, dense-connectivity, concatenation, feature-reuse, bottleneck, batch-normalization, pre-activation]
parameters:
  DenseNet-121: 8.0M
  DenseNet-169: 14.1M
  DenseNet-201: 20.0M
  DenseNet-161: 28.7M
  DenseNet-BC (CIFAR, L=190, k=40): 25.6M
compute:
  DenseNet-121: 2.8 GMACs @ 224²
  DenseNet-169: 3.4 GMACs @ 224²
  DenseNet-201: 4.3 GMACs @ 224²
  DenseNet-161: 7.7 GMACs @ 224²
license: BSD-3-Clause
sinnd: faithful
---

# DenseNet

A convolutional network in which every layer of a dense block receives the concatenated feature
maps of all preceding layers and adds only a few new maps of its own. Dense connectivity reuses
features, strengthens gradient flow and reaches [ResNet](resnet.md) accuracy with far fewer
parameters; the paper won the CVPR 2017 best paper award.

## Purpose and applications

Built to get the benefits of short paths between layers, which [ResNet](resnet.md) obtains by
summation, more directly and with fewer parameters, by concatenating all earlier features.
DenseNet-121 is still a common backbone in medical imaging (CheXNet for chest X-rays) and other
small-data transfer tasks, and dense blocks appear in segmentation networks (FC-DenseNet) and
super-resolution networks (RDN, [ESRGAN](esrgan.md)'s residual-in-residual dense blocks).

## Key innovations

- **Dense connectivity**: layer `ℓ` computes `xℓ = Hℓ([x0, x1, ..., xℓ₋₁])` on the channel
  concatenation of the block input and all earlier outputs, so a block of `L` layers has
  `L(L+1)/2` direct connections.
- **Growth rate**: each layer adds only `k` maps (32 on ImageNet, 12 to 40 on CIFAR); the collective
  state grows linearly and the layers stay narrow.
- **Bottleneck and compression (DenseNet-BC)**: a 1x1 convolution to `4k` channels precedes each
  3x3 convolution, and the transition layers between blocks halve the channels (`θ = 0.5`) with a
  1x1 convolution before 2x2 average pooling.
- **Pre-activation composite function**: batch normalization, ReLU, convolution, in the order of
  the pre-activation ResNet.

## Architecture

A 7x7 stem with max pooling, four dense blocks of 6, 12, 24 and 16 layers with growth rate 32,
transition layers between them, and a final batch normalization, ReLU, global average pooling and
linear classifier. Channels inside a block grow from the block input by 32 per layer: 64 to 256 in
the first block, 128 to 512, 256 to 1024 and 512 to 1024. Reference variant: DenseNet-121.

| Stage | Operation | Output shape |
|---|---|---|
| Input | RGB image | `[N, 3, 224, 224]` |
| Stem | conv 7x7/2 64, BN, ReLU, max pool 3x3/2 | `[N, 64, 56, 56]` |
| Dense block 1 | 6 layers, k = 32 | `[N, 256, 56, 56]` |
| Transition 1 | BN, ReLU, conv 1x1, avg pool 2x2 | `[N, 128, 28, 28]` |
| Dense block 2 | 12 layers | `[N, 512, 28, 28]` |
| Transition 2 | compression 0.5, avg pool | `[N, 256, 14, 14]` |
| Dense block 3 | 24 layers | `[N, 1024, 14, 14]` |
| Transition 3 | compression 0.5, avg pool | `[N, 512, 7, 7]` |
| Dense block 4 | 16 layers | `[N, 1024, 7, 7]` |
| Head | BN, ReLU, global average pooling | `[N, 1024]` |
| Output | linear (softmax) | `[N, classes]` |

## Features

- 224x224 RGB input on ImageNet; three-block variants for 32x32 CIFAR and SVHN.
- Few parameters for its accuracy; deep supervision effect, since every layer is close to the
  loss.
- Pre-trained weights: official Torch models, torchvision (`densenet121`, `161`, `169`, `201`),
  timm, Keras applications.

## Compute and data

- **Training data:** ImageNet-1K (1.28 million images); CIFAR-10, CIFAR-100 and SVHN in the
  paper.
- **Training cost:** ImageNet: 90 epochs, batch size 256, SGD with Nesterov momentum 0.9, weight
  decay 1e-4, learning rate 0.1 divided by 10 at epochs 30 and 60.
- **Results:** DenseNet-121: 25.0% top-1 and 7.7% top-5 error (single crop), DenseNet-201:
  22.6% and 6.3%, on par with ResNet-101 at less than half its parameters. torchvision
  `densenet121`: 74.4% top-1 accuracy. CIFAR: DenseNet-BC (`L = 190`, `k = 40`): 3.46% error on
  C10+ and 17.18% on C100+.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| DenseNet-169, -201, -264 | 2016 | Blocks (6, 12, 32, 32), (6, 12, 48, 32), (6, 12, 64, 48) | — |
| DenseNet-161 | 2016 | Growth rate 48, stem of 96 channels, blocks (6, 12, 36, 24) | — |
| DenseNet (CIFAR), DenseNet-BC (CIFAR) | 2016 | Three blocks on 32x32 input, growth rate 12 to 40; plain DenseNet without bottleneck and compression | — |
| Memory-efficient DenseNet | 2017 | Shared buffers for the concatenations and recomputed batch normalization (Pleiss et al.) | — |
| FC-DenseNet (Tiramisu) | 2016 | Dense blocks in a [U-Net](u-net.md)-like encoder-decoder for segmentation | — |
| Dual Path Networks | 2017 | Combines a residual path with a densely connected path | — |
| CondenseNet, PeleeNet | 2017 | Learned group convolutions and pruning; mobile-friendly DenseNets | — |
| VoVNet | 2019 | One-shot aggregation: each block concatenates its layers only once at its end | — |

## Lineage

- **Predecessors:** [ResNet](resnet.md) and pre-activation ResNet, stochastic depth, highway
  networks, FractalNet, [Inception](inception.md) (concatenation of features).
- **Successors:** Dual Path Networks, CondenseNet, VoVNet, dense blocks in
  [ESRGAN](esrgan.md), FC-DenseNet ([U-Net](u-net.md) family).

## Strengths and weaknesses

### Strengths

- High parameter efficiency: DenseNet-121 (8M) is close to ResNet-50 (25.6M) in accuracy.
- Strong gradient flow and implicit deep supervision; less overfitting on small datasets.
- Feature reuse gives compact, diverse features, popular for transfer learning.

### Weaknesses

- Concatenations need much activation memory in naive implementations (quadratic in the block
  length); training needs memory-efficient implementations.
- Many narrow layers run slowly on GPUs; DenseNet-121 is slower than ResNet-50 despite fewer
  multiply-adds.
- Later families ([EfficientNet](efficientnet.md), [RegNet](regnet.md)) reach better
  accuracy per operation.

## SiNND

```sinnd
import std.nn

layer DenseLayer(x: [N, C, H, W]; growth: int, bottleneck: int = 4)
    -> (y: [N, C + growth, H, W]) {
    """Composite function BN-ReLU-Conv1x1-BN-ReLU-Conv3x3; its `growth` maps join the input."""
    h = Conv(ReLU(BatchNorm(x)), out=bottleneck * growth, kernel=1, use_bias=false)
    h = Conv(ReLU(BatchNorm(h)), out=growth, kernel=3, pad=:same, use_bias=false)
    y = Concat(x, h, axis=1)
}

layer Transition(x: [N, C, H, W]) -> (y: [N, C / 2, H / 2, W / 2]) {
    """Transition layer with compression 0.5: BN, 1x1 convolution, 2x2 average pooling."""
    h = Conv(ReLU(BatchNorm(x)), out=C / 2, kernel=1, use_bias=false)
    y = AvgPool(h, kernel=2)
}

model DenseNet(img: [N, 3, 224, 224]; blocks: (int...) = (6, 12, 24, 16), growth: int = 32,
               classes: int = 1000)
    -> (logits: [N, classes]) {
    """DenseNet-121 (DenseNet-BC, growth rate 32)."""
    @collapsed group "Stem" {
        x = ReLU(BatchNorm(Conv(img, out=2 * growth, kernel=7, stride=2, pad=:same,
                                use_bias=false)))
        x = MaxPool(x, kernel=3, stride=2, pad=:same)                     # [N, 64, 56, 56]
    }
    for (index, layers) in enumerate(blocks) {
        group "Dense block" {
            for i in 0:layers {
                x = DenseLayer(x; growth)
            }
        }
        if index < len(blocks) - 1 {
            x = Transition(x)
        }
    }
    x = GlobalAvgPool(ReLU(BatchNorm(x)))                             # [N, 1024]
    logits = Linear(x, out=classes)
}
```

- **Fidelity:** faithful: DenseNet-121 with 7,978,856 parameters, as in torchvision. `blocks`
  selects DenseNet-169, -201 and -264; DenseNet-161 also needs `growth=48` and a stem of 96
  channels instead of `2 * growth`. The CIFAR variants are not covered.
- **Std ops:** `Conv`, `BatchNorm`, `ReLU`, `MaxPool`, `AvgPool`, `Concat`,
  `GlobalAvgPool`, `Linear`.
- **Local layers:** `DenseLayer`, `Transition`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Gao Huang, Zhuang Liu, Laurens van der Maaten, Kilian Q. Weinberger, "Densely
  connected convolutional networks", CVPR 2017. <https://arxiv.org/abs/1608.06993>
- **Code:** <https://github.com/liuzhuang13/DenseNet>
- **Reference implementation:** torchvision `densenet121`
  <https://pytorch.org/vision/stable/models/densenet.html>
- **Further reading:** Pleiss et al., "Memory-efficient implementation of DenseNets", 2017,
  <https://arxiv.org/abs/1707.06990>; Jégou et al., "The one hundred layers tiramisu: fully
  convolutional DenseNets for semantic segmentation", CVPR Workshops 2017,
  <https://arxiv.org/abs/1611.09326>
