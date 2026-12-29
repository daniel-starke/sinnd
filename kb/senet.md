---
name: Squeeze-and-Excitation Networks
aliases: [SENet, SE-Net, SE-ResNet, SE block]
authors: [Jie Hu, Li Shen, Samuel Albanie, Gang Sun, Enhua Wu]
organization: [Momenta, University of Oxford, Chinese Academy of Sciences]
published: 2017-09-05
venue: CVPR 2018
field: vision/classification
fields: [vision/detection, vision/segmentation]
tags: [cnn, convolution, squeeze-and-excitation, channel-attention, attention, residual, batch-normalization]
parameters:
  SE-ResNet-50: 28.1M
compute:
  SE-ResNet-50: 3.87 GFLOPs @ 224²
license: Apache-2.0
sinnd: faithful
---

# Squeeze-and-Excitation Networks

The squeeze-and-excitation (SE) block recalibrates the channels of a feature map with weights
computed from its global context, a light form of channel attention. Added to existing CNNs it
gives consistent gains at almost no extra cost. SENets won the ILSVRC 2017 classification task,
and the SE block became a standard part of efficient networks.

## Purpose and applications

Built to let a network model dependencies between channels explicitly, which convolutions with
their local receptive fields can only do implicitly. SE blocks are drop-in modules for
[ResNet](resnet.md), [ResNeXt](resnext.md), [Inception](inception.md) and others. They are part of
[MobileNet](mobilenet.md) V3, [EfficientNet](efficientnet.md) and [RegNet](regnet.md) (RegNetY),
and of backbones for detection and segmentation.

## Key innovations

- **Squeeze**: global average pooling turns each channel into one descriptor of the global
  spatial context.
- **Excitation**: two fully connected layers with a bottleneck (reduction ratio `r`, 16 by
  default), ReLU and a sigmoid give one gate per channel. The sigmoid lets several channels be
  emphasized at once rather than one winner, unlike softmax.
- **Scale**: the feature map is multiplied by the gates channel-wise.
- **Drop-in integration**: in residual networks the SE block acts on the residual branch before
  the addition with the identity; in Inception networks it follows the whole module.

## Architecture

SE-ResNet-50 is [ResNet](resnet.md)-50 with an SE block on every bottleneck. The stem has a 7x7
convolution with stride 2 and 3x3 max pooling with stride 2. Four stages of 3, 4, 6 and 3
bottleneck blocks follow, with 256, 512, 1024 and 2048 output channels and bottleneck widths
64-512. In each block, the last batch normalization of the residual branch feeds an SE block with
`C / 16` hidden units, and its output is added to the shortcut before the final ReLU. Global
average pooling and a linear classifier end the network. The block adds about 2.5 million
parameters (10%) and 0.26% more GFLOPs to ResNet-50, mostly in the last stage. Reference variant:
SE-ResNet-50 of the official Caffe models.

| Stage | Operation | Output shape |
|---|---|---|
| Input | RGB image | `[N, 3, 224, 224]` |
| Stem | conv 7x7/2, 64, max pool 3x3/2 | `[N, 64, 56, 56]` |
| Stage 1 | 3 SE bottlenecks, width 64 | `[N, 256, 56, 56]` |
| Stage 2 | 4 SE bottlenecks, width 128 | `[N, 512, 28, 28]` |
| Stage 3 | 6 SE bottlenecks, width 256 | `[N, 1024, 14, 14]` |
| Stage 4 | 3 SE bottlenecks, width 512 | `[N, 2048, 7, 7]` |
| Head | global average pooling | `[N, 2048]` |
| Output | linear | `[N, classes]` |

## Features

- 224x224 RGB input (320x320 for the larger evaluation of the paper).
- Official Caffe models of SE-BN-Inception, SE-ResNet-50/101/152, SE-ResNeXt-50/101 and
  SENet-154; PyTorch ports in timm (`legacy_seresnet50`, ...) and Cadene's pretrained-models.
- Independent of the backbone: the block only needs a `[N, C, H, W]` feature map.

## Compute and data

- **Training data:** ImageNet-1K (1.28 million images).
- **Training cost:** synchronous SGD with momentum 0.9 and batch size 1024 on the authors'
  distributed system ROCS; learning rate 0.6, divided by 10 every 30 epochs, 100 epochs from
  scratch; reduction ratio 16.
- **Results:** single-crop ImageNet error:

  | Model | Top-1 error | Top-5 error | Baseline top-1 error (re-implemented) |
  |---|---|---|---|
  | SE-ResNet-50 | 23.29% | 6.62% | 24.80% (ResNet-50) |
  | SE-ResNet-101 | 22.38% | | 23.17% (ResNet-101) |
  | SE-ResNet-152 | 21.57% | | 22.42% (ResNet-152) |
  | SE-ResNeXt-50 | 21.10% | | 22.11% (ResNeXt-50) |
  | SENet-154 | 18.68% | 4.47% | |

  SE-ResNet-50 approaches ResNet-101 at half of its 7.58 GFLOPs. The ILSVRC 2017 winning entry,
  an ensemble, reached 2.251% top-5 error on the test set, a relative improvement of about 25%
  over the 2016 winner.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Reduction ratio 2-32 | 2017 | Ablation on SE-ResNet-50: r = 4 to 16 give the same error; 16 balances accuracy and parameters (28.1M against 45.7M for r = 2) | — |
| SE-PRE, SE-Identity, SE 3x3 | 2017 | SE before the residual unit, on the identity, or after the 3x3 convolution (25.8M parameters); all comparable; SE after the addition (SE-POST) is worse | — |
| SENet-154 | 2017 | SE blocks on a ResNeXt-101 stacked like ResNet-152, with halved first 1x1 widths, three 3x3 stem convolutions, 3x3 stride-2 projections and dropout 0.2; the ILSVRC 2017 model | — |
| torchvision-style SE-ResNet | 2018 | Stride on the 3x3 instead of the first 1x1 convolution (timm `seresnet50`) | [ResNet](resnet.md) |
| SE in mobile blocks | 2019 | SE inside inverted residuals, width relative to the input or the expansion channels, SiLU or hard sigmoid | [MobileNet](mobilenet.md), [EfficientNet](efficientnet.md) |
| RegNetY | 2020 | SE with 1/4 of the block input width after the group convolution | [RegNet](regnet.md) |

## Lineage

- **Predecessors:** [ResNet](resnet.md), [ResNeXt](resnext.md), [Inception](inception.md),
  gating in [LSTM](lstm.md) and highway networks.
- **Successors:** [MobileNet](mobilenet.md) V3, [EfficientNet](efficientnet.md),
  [RegNet](regnet.md), CBAM and other channel and spatial attention modules,
  [NFNet](nfnet.md).

## Strengths and weaknesses

### Strengths

- Consistent accuracy gains across depths, architectures and tasks for under 1% more compute.
- Trivial to add to an existing network; no change to its shapes.
- The gates are interpretable as per-channel importance of each example.

### Weaknesses

- The global pooling and the two small fully connected layers are memory-bound; measured latency
  grows more than FLOPs suggest: a training step of SE-ResNet-50 takes 209 ms against 190 ms
  for ResNet-50 (minibatch 256, 8 Titan X GPUs).
- Parameters grow with `C²/r`, so the last stage holds most of the extra weights.
- Channel attention only; spatial attention needs other modules.

## SiNND

```sinnd
import std.nn

layer SqueezeExcitation(x: [N, C, H, W]; reduction: int = 16) -> (y: [N, C, H, W]) {
    """SE block: squeeze (global average pooling), excitation (FC, ReLU, FC, sigmoid), scale."""
    s = GlobalAvgPool(x)                                                      # squeeze
    gate = Sigmoid(Linear(ReLU(Linear(s, out=C / reduction)), out=C))           # excitation
    y = x .* Reshape(gate, [N, C, 1, 1])                                        # scale
}

layer SEBottleneck(x: [N, C, H, W]; width: int, stride: int = 1, out: int = 4 * width)
    -> (y: [N, out, Ho, Wo]) {
    """
    ResNet bottleneck whose residual branch is recalibrated by SE before the addition; the stride
    sits on the first 1x1 convolution as in the Caffe models.
    """
    let Ho = cdiv(H, stride)
    let Wo = cdiv(W, stride)
    h = ReLU(BatchNorm(Conv(x; out=width, kernel=1, stride, use_bias=false)))
    h = ReLU(BatchNorm(Conv(h, out=width, kernel=3, pad=:same, use_bias=false)))
    h = SqueezeExcitation(BatchNorm(Conv(h; out, kernel=1, use_bias=false)))
    skip = x
    if stride != 1 || out != C {
        @label("projection")
        skip = BatchNorm(Conv(x; out, kernel=1, stride, use_bias=false))
    }
    y = ReLU(h + skip)
}

model SENet(img: [N, 3, 224, 224]; depths: (int...) = (3, 4, 6, 3), classes: int = 1000)
    -> (logits: [N, classes]) {
    """SE-ResNet-50: ResNet-50 with an SE block in every bottleneck (reduction ratio 16)."""
    @collapsed group "Stem" {
        x = ReLU(BatchNorm(Conv(img, out=64, kernel=7, stride=2, pad=:same, use_bias=false)))
        x = MaxPool(x, kernel=3, stride=2, ceil=true)                           # [N, 64, 56, 56]
    }
    for (stage, depth) in enumerate(depths) {
        for block in 0:depth {
            x = SEBottleneck(x, width=64 * 2^stage, stride=ifelse(stage > 0 && block == 0, 2, 1))
        }
    }
    x = GlobalAvgPool(x)                                                      # [N, 2048]
    logits = Linear(x, out=classes)
}
```

- **Fidelity:** faithful: SE-ResNet-50 of the official Caffe models with 28,088,024 parameters,
  as in the paper (28.1M) and timm's `legacy_seresnet50`. As in Caffe, the stride sits on the
  first 1x1 convolution and the stem pooling uses ceil mode without padding. The fully connected
  layers of the SE block are `Linear` layers; Caffe and timm write them as 1x1 convolutions with
  bias, which is equivalent.
- **Std ops:** `Conv`, `BatchNorm`, `ReLU`, `Sigmoid`, `MaxPool`, `GlobalAvgPool`,
  `Linear`, `Reshape`.
- **Local layers:** `SqueezeExcitation`, `SEBottleneck`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Jie Hu, Li Shen, Samuel Albanie, Gang Sun, Enhua Wu, "Squeeze-and-excitation
  networks", CVPR 2018 (journal version in TPAMI). <https://arxiv.org/abs/1709.01507>
- **Code:** <https://github.com/hujie-frank/SENet>
- **Reference implementation:** timm `legacy_seresnet50`
  <https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/senet.py>
