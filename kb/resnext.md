---
name: ResNeXt
aliases: [ResNeXt-50, ResNeXt-101, aggregated residual transformations]
authors: [Saining Xie, Ross Girshick, Piotr Dollár, Zhuowen Tu, Kaiming He]
organization: [UC San Diego, Facebook AI Research]
published: 2016-11-16
venue: CVPR 2017
field: vision/classification
fields: [vision/detection, vision/segmentation]
tags: [cnn, convolution, residual, grouped-convolution, cardinality, bottleneck, batch-normalization]
parameters:
  ResNeXt-50 (32x4d): 25.0M
  ResNeXt-101 (32x4d): 44.2M
  ResNeXt-101 (32x8d): 88.8M
  ResNeXt-101 (64x4d): 83.5M
compute:
  ResNeXt-50 (32x4d): 4.2 GMACs @ 224²
  ResNeXt-101 (32x4d): 8.0 GMACs @ 224²
  ResNeXt-101 (32x8d): 16.4 GMACs @ 224²
  ResNeXt-101 (64x4d): 15.5 GMACs @ 224²
license: BSD-3-Clause (code), CC BY-NC 4.0 (pre-trained models)
sinnd: faithful
---

# ResNeXt

A [ResNet](resnet.md) whose bottleneck blocks aggregate many identical low-width paths, implemented
as one grouped 3x3 convolution. The number of paths, the cardinality, is a new dimension next to
depth and width; raising it improves accuracy more than either at the same cost. ResNeXt took
second place in ILSVRC-2016 classification.

## Purpose and applications

Built to improve ResNet accuracy without more parameters or compute and without the hand-tuned
branches of [Inception](inception.md). ResNeXt-101 was a common backbone of detectors and
segmenters ([Mask R-CNN](mask-r-cnn.md), [FPN](fpn.md), [RetinaNet](retinanet.md) in Detectron),
and its weakly supervised versions pre-trained on billions of Instagram images were strong
transfer-learning backbones.

## Key innovations

- **Aggregated transformations**: a block computes `x + Σᵢ Tᵢ(x)` over `C` paths with the same
  topology (1x1 reduction to `d` channels, 3x3, 1x1 expansion), a split-transform-merge like
  [Inception](inception.md) but with identical paths, so the design needs one more
  hyper-parameter only.
- **Cardinality**: the number of paths `C` is the new dimension; at equal complexity
  ResNeXt-50 32x4d beats ResNet-50 by 1.7 points top-1, and doubling cardinality helps more than
  doubling depth or width.
- **Grouped convolution form**: the three equivalent forms of the block (separate paths, early
  concatenation, grouped convolution) show that the paths are a grouped 3x3 convolution with `C`
  groups between dense 1x1 layers, which makes the block simple to implement.
- **Template rule**: blocks of a stage share their hyper-parameters, and each downsampling halves
  the resolution and doubles the width, as in [VGG](vgg.md) and [ResNet](resnet.md).

## Architecture

The ResNet-50 layout: a 7x7 stem with max pooling, four stages of 3, 4, 6 and 3 bottleneck blocks
and a global average pooling classifier. In each block the 1x1 reduction outputs `C · d · 2^stage`
channels (128 in the first stage for 32x4d, twice the width of ResNet-50's bottleneck), the 3x3
convolution has 32 groups and carries the stride of the first block of a stage, and the 1x1
expansion outputs 256 to 2048 channels. Projection shortcuts are used where the shape changes.
Reference variant: ResNeXt-50 (32x4d).

| Stage | Operation | Output shape |
|---|---|---|
| Input | RGB image | `[N, 3, 224, 224]` |
| Stem | conv 7x7/2 64, max pool 3x3/2 | `[N, 64, 56, 56]` |
| conv2 | 3 blocks, width 128, 32 groups | `[N, 256, 56, 56]` |
| conv3 | 4 blocks, width 256 | `[N, 512, 28, 28]` |
| conv4 | 6 blocks, width 512 | `[N, 1024, 14, 14]` |
| conv5 | 3 blocks, width 1024 | `[N, 2048, 7, 7]` |
| Head | global average pooling | `[N, 2048]` |
| Output | linear (softmax) | `[N, classes]` |

## Features

- 224x224 RGB input; the paper also evaluates 320x320 and 299x299 crops.
- Drop-in replacement for ResNet backbones: same stages, strides and output widths.
- Pre-trained weights: the official Torch models, torchvision (`resnext50_32x4d`,
  `resnext101_32x8d`, `resnext101_64x4d`), timm, and the Instagram weakly supervised
  `resnext101_32x{8,16,32,48}d_wsl`.

## Compute and data

- **Training data:** ImageNet-1K (1.28 million images); also ImageNet-5K and CIFAR-10/100 in the
  paper; WSL variants pre-train on up to 3.5 billion Instagram images.
- **Training cost:** 8 NVIDIA M40 GPUs, batch size 256, SGD with momentum 0.9, weight decay
  1e-4, learning rate 0.1 divided by 10 three times (fb.resnet.torch recipe); ResNeXt-101 64x4d
  took 10 days.
- **Results:** ResNeXt-50 32x4d: 22.2% top-1 error against 23.9% of ResNet-50; ResNeXt-101
  32x4d: 21.2%; ResNeXt-101 64x4d: 20.4% (224x224 single crop), 19.1% top-1 and 4.4% top-5 error at
  320x320. torchvision `resnext50_32x4d`: 77.6% top-1 accuracy. ResNeXt-101 32x48d WSL: 85.4%
  top-1.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| ResNeXt-101 (32x4d, 64x4d) | 2016 | Stage depths (3, 4, 23, 3); 64 groups of width 4 double the width | — |
| ResNeXt-29 (CIFAR) | 2016 | Three stages of 3 blocks on 32x32 input, cardinality 8 or 16, width 64 | — |
| ResNeXt-101 32x8d, WSL | 2018 | Group width 8; weakly supervised pre-training on Instagram hashtags (32x8d to 32x48d) | — |
| SE-ResNeXt | 2017 | Squeeze-and-excitation on each block | [SENet](senet.md) |
| RegNetX | 2020 | Searched design space of ResNeXt-like blocks with fixed group width | [RegNet](regnet.md) |
| ResNeSt | 2020 | Split attention across the cardinal groups | — |
| ConvNeXt | 2022 | Depthwise convolution (one channel per group) with a modernized block | [ConvNeXt](convnext.md) |

## Lineage

- **Predecessors:** [ResNet](resnet.md), [Inception](inception.md) (split-transform-merge),
  [VGG](vgg.md) (repeated uniform blocks), [AlexNet](alexnet.md) (grouped convolutions).
- **Successors:** [SENet](senet.md) (SE-ResNeXt), [RegNet](regnet.md), [ConvNeXt](convnext.md),
  [ShuffleNet](shufflenet.md) (grouped 1x1 convolutions with channel shuffle),
  [MobileNet](mobilenet.md) (depthwise, cardinality equal to the width).

## Strengths and weaknesses

### Strengths

- Better accuracy than ResNet at the same parameters and multiply-adds, with one extra
  hyper-parameter.
- Same structure and stage outputs as ResNet; existing detection and segmentation heads fit.
- Simple, modular design; easy to scale by cardinality, width or depth.

### Weaknesses

- Grouped convolutions have low arithmetic intensity; on GPUs ResNeXt-50 runs noticeably slower
  than ResNet-50 despite equal operation counts.
- Higher activation memory than ResNet-50 from the wider 3x3 layers.
- Later designs ([RegNet](regnet.md), [EfficientNet](efficientnet.md),
  [ConvNeXt](convnext.md)) reach better accuracy per operation.

## SiNND

```sinnd
import std.nn

layer ResNeXtBlock(x: [N, C, H, W]; width: int, cardinality: int = 32, stride: int = 1,
                   out: int = 2 * width)
    -> (y: [N, out, H / stride, W / stride]) {
    """Aggregated transformations: `cardinality` paths of 1x1, 3x3, 1x1 as one grouped convolution."""
    h = ReLU(BatchNorm(Conv(x, out=width, kernel=1, use_bias=false)))
    h = ReLU(BatchNorm(Conv(h; out=width, kernel=3, stride, pad=:same, groups=cardinality,
                            use_bias=false)))
    h = BatchNorm(Conv(h; out, kernel=1, use_bias=false))
    skip = x
    if stride != 1 || out != C {
        @label("projection")
        skip = BatchNorm(Conv(x; out, kernel=1, stride, use_bias=false))
    }
    y = ReLU(h + skip)
}

model ResNeXt(img: [N, 3, 224, 224]; depths: (int...) = (3, 4, 6, 3), cardinality: int = 32,
              group_width: int = 4, classes: int = 1000)
    -> (logits: [N, classes]) {
    """ResNeXt-50 (32x4d): the ResNet-50 layout with grouped 3x3 convolutions."""
    @collapsed group "Stem" {
        x = ReLU(BatchNorm(Conv(img, out=64, kernel=7, stride=2, pad=:same, use_bias=false)))
        x = MaxPool(x, kernel=3, stride=2, pad=:same)
    }
    for (stage, depth) in enumerate(depths) {
        for block in 0:depth {
            x = ResNeXtBlock(x; width=cardinality * group_width * 2^stage, cardinality,
                             stride=ifelse(stage > 0 && block == 0, 2, 1))
        }
    }
    x = GlobalAvgPool(x)          # [N, 2048]
    logits = Linear(x, out=classes)
}
```

- **Fidelity:** faithful: ResNeXt-50 (32x4d) of the paper in the grouped convolution form (c),
  stride in the 3x3 convolution as in the official code and torchvision; 25,028,904 parameters.
  `depths=(3, 4, 23, 3)` gives ResNeXt-101 32x4d, `group_width=8` 32x8d and `cardinality=64`
  64x4d. The CIFAR variant (three stages) is not covered.
- **Std ops:** `Conv` (with `groups`), `BatchNorm`, `ReLU`, `MaxPool`, `GlobalAvgPool`,
  `Linear`.
- **Local layers:** `ResNeXtBlock`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Saining Xie, Ross Girshick, Piotr Dollár, Zhuowen Tu, Kaiming He, "Aggregated
  residual transformations for deep neural networks", CVPR 2017.
  <https://arxiv.org/abs/1611.05431>
- **Code:** <https://github.com/facebookresearch/ResNeXt>
- **Reference implementation:** torchvision `resnext50_32x4d`
  <https://pytorch.org/vision/stable/models/resnext.html>
- **Further reading:** Mahajan et al., "Exploring the limits of weakly supervised pretraining",
  ECCV 2018, <https://arxiv.org/abs/1805.00932>
