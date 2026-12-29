---
name: ShuffleNet
aliases: [ShuffleNet V1, ShuffleNet V2]
authors: [Xiangyu Zhang, Xinyu Zhou, Mengxiao Lin, Jian Sun]
organization: [Megvii (Face++)]
published: 2017-07-04
venue: CVPR 2018
field: vision/classification
fields: [vision/detection]
tags: [cnn, convolution, channel-shuffle, group-convolution, depthwise-convolution, channel-split, mobile, batch-normalization]
parameters:
  ShuffleNet 1x (g=3): 1.9M
  ShuffleNet V2 0.5x: 1.4M
  ShuffleNet V2 1x: 2.3M
  ShuffleNet V2 1.5x: 3.5M
  ShuffleNet V2 2x: 7.4M
compute:
  ShuffleNet 1x (g=3): 137M FLOPs @ 224²
  ShuffleNet V2 0.5x: 41M FLOPs @ 224²
  ShuffleNet V2 1x: 146M FLOPs @ 224²
  ShuffleNet V2 1.5x: 299M FLOPs @ 224²
  ShuffleNet V2 2x: 591M FLOPs @ 224²
license: MIT
sinnd: faithful
---

# ShuffleNet

Mobile convolutional networks that make cheap group convolutions work by shuffling channels
between groups. ShuffleNet V2 then derived four practical design guidelines from measured speed
rather than FLOPs, and built a faster unit around a channel split.

## Purpose and applications

Built for very small computation budgets (10-150 MFLOPs) on mobile and embedded devices, where 1x1
convolutions dominate the cost of networks such as [MobileNet](mobilenet.md). ShuffleNets serve as
mobile classifiers and as lightweight backbones for detection. They ship with torchvision and the
official ShuffleNet-Series repository.

## Key innovations

- **Pointwise group convolution (V1)**: the 1x1 convolutions of the bottleneck are grouped, which
  divides their cost by the number of groups `g`.
- **Channel shuffle (V1)**: reshaping the channels to `(g, C / g)`, transposing and flattening
  them lets the next group convolution see channels of every group. The operation is cheap and
  differentiable.
- **Practical guidelines (V2)**: measured on GPU and ARM: G1 equal channel width minimizes memory
  access cost; G2 excessive group convolution increases it; G3 network fragmentation reduces
  parallelism; G4 element-wise operations are not negligible.
- **Channel split (V2)**: a unit splits its input into two halves. One half passes unchanged, the
  other goes through a 1x1, depthwise 3x3 and 1x1 convolution with equal widths and no groups.
  The halves are concatenated, not added, and then shuffled. The downsampling unit drops the
  split and doubles the channels.

## Architecture

ShuffleNet V2 1x starts with a 3x3 convolution with stride 2 and 24 channels and a 3x3 max
pooling with stride 2. Three stages of 4, 8 and 4 units follow, with 116, 232 and 464 channels;
the first unit of each stage downsamples. A 1x1 convolution to 1024 channels, global average
pooling and the classifier end the network. Every convolution is followed by batch normalization;
ReLU follows the 1x1 convolutions and the stem, not the depthwise convolutions. Reference variant:
ShuffleNet V2 1x (Table 5 of the V2 paper).

| Stage | Operation | Output shape |
|---|---|---|
| Input | RGB image | `[N, 3, 224, 224]` |
| Stem | conv 3x3/2, 24, max pool 3x3/2 | `[N, 24, 56, 56]` |
| Stage 2 | 1 downsampling and 3 basic units | `[N, 116, 28, 28]` |
| Stage 3 | 1 downsampling and 7 basic units | `[N, 232, 14, 14]` |
| Stage 4 | 1 downsampling and 3 basic units | `[N, 464, 7, 7]` |
| Head | conv 1x1, 1024, global average pooling | `[N, 1024]` |
| Output | linear | `[N, classes]` |

## Features

- 224x224 RGB input; width scales 0.5x, 1x, 1.5x and 2x (2x widens the last convolution to
  2048 channels).
- Pre-trained ImageNet weights in torchvision (`shufflenet_v2_x0_5` to `shufflenet_v2_x2_0`) and
  in the official repository (V1, V2, V2+, V2.Large, V2.ExLarge and the searched OneShot and
  DetNAS models).
- No squeeze, no addition and only one concatenation per unit, which keeps memory traffic low.

## Compute and data

- **Training data:** ImageNet-1K (1.28 million images).
- **Training cost:** V1: 3×10^5 iterations with batch size 1024 on 4 GPUs (1 to 2 days), weight
  decay 4e-5, learning rate decayed linearly from 0.5 to 0. V2 uses the same settings.
- **Results:** ImageNet top-1 error: ShuffleNet 1x (g=3) 32.6% and (g=8) 32.4% at about 140
  MFLOPs. At about 40 MFLOPs, ShuffleNet 0.5x (g=4) has 41.6% against 49.4% of 0.25 MobileNet
  (7.8% absolute). V1 runs about 13x faster than AlexNet on an ARM device at comparable
  accuracy. ShuffleNet V2 1x: 30.6% at 146 MFLOPs; V2 2x: 25.1% at 591 MFLOPs. torchvision's
  V2 1x reaches 69.362% top-1.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| ShuffleNet V1 (g = 1, 2, 3, 4, 8) | 2017 | Bottleneck of pointwise group convolution, shuffle, depthwise 3x3 and pointwise group convolution with residual addition; average pooling and concatenation when downsampling | — |
| ShuffleNet V2 0.5x / 1.5x / 2x | 2018 | Stage widths 48-192, 176-704 or 244-976; 2x has 2048 channels in the last convolution | — |
| ShuffleNet V2 with SE / residual | 2018 | Squeeze-and-excitation or shortcuts inside the units for large models (the V2 paper's 2x with SE reaches 24.6% error) | [SENet](senet.md) |

## Lineage

- **Predecessors:** [ResNeXt](resnext.md) (group convolutions), [Xception](xception.md) and
  [MobileNet](mobilenet.md) (depthwise convolutions), [ResNet](resnet.md).
- **Successors:** [MobileNet](mobilenet.md) V3 and [EfficientNet](efficientnet.md) (same
  budget), [RegNet](regnet.md) (design guided by measured speed and simple rules).

## Strengths and weaknesses

### Strengths

- Among the most accurate CNNs at budgets below 150 MFLOPs.
- V2 is designed for measured speed on GPU and ARM, not only FLOPs.
- Simple ops only (convolution, split, concat, reshape, transpose); easy to export.

### Weaknesses

- Channel shuffle is a memory permutation without arithmetic; some runtimes and accelerators run it
  slowly.
- Each V2 unit touches only half of the channels, so large models need many units.
- Superseded in accuracy at equal cost by searched models ([MobileNet](mobilenet.md) V3,
  [EfficientNet](efficientnet.md)).

## SiNND

```sinnd
import std.nn

layer ChannelShuffle(x: [N, C, H, W]; groups: int = 2) -> (y: [N, C, H, W]) {
    """Channel shuffle: reshape the channels to (groups, C / groups), transpose, flatten back."""
    y = Rearrange(x, [N, (groups, Cg), H, W], [N, (Cg, groups), H, W])
}

layer ShuffleUnit(x: [N, C, H, W]; out: int, stride: int = 1)
    -> (y: [N, out, Ho, Wo]) {
    """ShuffleNet V2 unit: channel split (stride 1) or two branches (stride 2), concat, shuffle."""
    let Ho = cdiv(H, stride)
    let Wo = cdiv(W, stride)
    let half = out / 2
    if stride == 1 {
        (left, right) = Split(x, (C / 2, C / 2), axis=1)
    } else {
        left = BatchNorm(Conv(x, out=C, kernel=3, stride=2, pad=:same, groups=C, use_bias=false))
        left = ReLU(BatchNorm(Conv(left, out=half, kernel=1, use_bias=false)))
        right = x
    }
    h = ReLU(BatchNorm(Conv(right, out=half, kernel=1, use_bias=false)))
    h = BatchNorm(Conv(h; out=half, kernel=3, stride, pad=:same, groups=half,
                       use_bias=false))
    h = ReLU(BatchNorm(Conv(h, out=half, kernel=1, use_bias=false)))
    y = ChannelShuffle(Concat(left, h, axis=1))
}

model ShuffleNet(img: [N, 3, 224, 224]; widths: (int...) = (116, 232, 464),
                 repeats: (int...) = (4, 8, 4), classes: int = 1000)
    -> (logits: [N, classes]) {
    """ShuffleNet V2 1x (Table 5)."""
    x = ReLU(BatchNorm(Conv(img, out=24, kernel=3, stride=2, pad=:same, use_bias=false)))
    x = MaxPool(x, kernel=3, stride=2, pad=:same)                     # [N, 24, 56, 56]
    for (width, repeat) in zip(widths, repeats) {
        group "Stage" {
            for i in 0:repeat {
                x = ShuffleUnit(x, out=width, stride=ifelse(i == 0, 2, 1))
            }
        }
    }
    x = ReLU(BatchNorm(Conv(x, out=1024, kernel=1, use_bias=false)))  # [N, 1024, 7, 7]
    x = GlobalAvgPool(x)
    logits = Linear(x, out=classes)
}
```

- **Fidelity:** faithful: ShuffleNet V2 1x (Table 5) with 2,278,604 parameters, as in
  torchvision. The basic unit splits with `Split`, the downsampling unit uses both branches as in
  torchvision.
- **Std ops:** `Conv` (depthwise with `groups`), `BatchNorm`, `ReLU`, `MaxPool`, `Split`, `Concat`,
  `GlobalAvgPool`, `Rearrange`, `Linear`.
- **Local layers:** `ChannelShuffle`, `ShuffleUnit`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Xiangyu Zhang, Xinyu Zhou, Mengxiao Lin, Jian Sun, "ShuffleNet: an extremely
  efficient convolutional neural network for mobile devices", CVPR 2018.
  <https://arxiv.org/abs/1707.01083>
- **Code:** <https://github.com/megvii-model/ShuffleNet-Series>
- **Reference implementation:** torchvision `shufflenet_v2_x1_0`
  <https://github.com/pytorch/vision/blob/main/torchvision/models/shufflenetv2.py>
- **Further reading:** Ningning Ma, Xiangyu Zhang, Hai-Tao Zheng, Jian Sun, "ShuffleNet V2:
  practical guidelines for efficient CNN architecture design", ECCV 2018,
  <https://arxiv.org/abs/1807.11164>
