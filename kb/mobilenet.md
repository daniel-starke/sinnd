---
name: MobileNet
aliases: [MobileNets, MobileNetV1, MobileNetV2, MobileNetV3, MobileNetV4, MNv2]
authors: [Andrew G. Howard, Menglong Zhu, Bo Chen, Dmitry Kalenichenko, Weijun Wang, et al.]
organization: [Google]
published: 2017-04-17
field: vision/classification
fields: [vision/detection, vision/segmentation]
tags: [cnn, convolution, depthwise-separable-convolution, depthwise-convolution, inverted-residual, linear-bottleneck, relu6, mobile, batch-normalization]
parameters:
  MobileNetV1 1.0: 4.2M
  MobileNetV2 1.0: 3.5M
  MobileNetV2 1.4: 6.9M
  MobileNetV3-Large: 5.4M
  MobileNetV3-Small: 2.5M
compute:
  MobileNetV1 1.0: 569M MACs @ 224²
  MobileNetV2 1.0: 300M MACs @ 224²
  MobileNetV2 1.4: 585M MACs @ 224²
  MobileNetV3-Large: 219M MACs @ 224²
  MobileNetV3-Small: 56M MACs @ 224²
license: Apache-2.0
sinnd: faithful
---

# MobileNet

A family of convolutional networks for phones and embedded devices, built from depthwise
separable convolutions. Version 2 introduced the inverted residual block with a linear
bottleneck, the building block of most later efficient CNNs, from MobileNetV3 and
[EfficientNet](efficientnet.md) to MobileNetV4.

## Purpose and applications

Built for on-device vision under tight latency, memory and power budgets. MobileNets are standard
backbones for mobile classification, detection (SSDLite) and segmentation (Mobile DeepLabv3,
LR-ASPP). They ship with TF-Slim, Keras, torchvision and timm, and serve as feature extractors in
embedded and real-time pipelines.

## Key innovations

- **Depthwise separable convolutions throughout (V1)**: every 3x3 convolution after the stem is a
  depthwise 3x3 convolution followed by a pointwise 1x1 convolution, each with BN and ReLU.
- **Width and resolution multipliers (V1)**: two global hyper-parameters trade accuracy for
  latency and size.
- **Inverted residuals (V2)**: shortcuts connect the thin bottleneck layers. Inside the block, a
  1x1 convolution expands the channels by a factor `t` (6), a depthwise 3x3 convolution filters
  them, and a 1x1 convolution projects them back.
- **Linear bottlenecks (V2)**: the projection has no nonlinearity. The paper argues that ReLU in
  the narrow layers destroys information, and shows that removing it improves accuracy.
- **Memory-efficient inference (V2)**: the expanded tensor is only used per channel, so it never
  has to be materialized as a whole. Peak memory is set by the bottleneck tensors.

## Architecture

MobileNetV2 1.0 starts with a 3x3 convolution with stride 2 and 32 channels. Then follow 17
bottleneck blocks in seven sequences, each given by its expansion `t`, output channels `c`,
repeats `n` and the stride `s` of its first block (Table 2 of the paper). A 1x1 convolution to
1280 channels, global average pooling and the classifier end the network. Every convolution is
followed by batch normalization, and every convolution except the projections is followed by
ReLU6. A block adds its input to its output when the stride is 1 and the channel count is
unchanged. The first sequence uses `t = 1` and has no expansion convolution. Reference variant:
MobileNetV2 1.0 at 224x224.

| Stage | Operation | Output shape |
|---|---|---|
| Input | RGB image | `[N, 3, 224, 224]` |
| Stem | conv 3x3/2, 32 | `[N, 32, 112, 112]` |
| Sequence 1 | bottleneck t=1, n=1 | `[N, 16, 112, 112]` |
| Sequence 2 | bottleneck t=6, n=2, s=2 | `[N, 24, 56, 56]` |
| Sequence 3 | bottleneck t=6, n=3, s=2 | `[N, 32, 28, 28]` |
| Sequences 4-5 | bottleneck t=6: n=4, s=2 (64), then n=3 (96) | `[N, 96, 14, 14]` |
| Sequences 6-7 | bottleneck t=6: n=3, s=2 (160), then n=1 (320) | `[N, 320, 7, 7]` |
| Head | conv 1x1, 1280, global average pooling | `[N, 1280]` |
| Output | linear | `[N, classes]` |

## Features

- RGB input; the paper sweeps resolutions from 96x96 to 224x224 and width multipliers from 0.35
  to 1.4. For multipliers below one, the last convolution keeps 1280 channels.
- Pre-trained ImageNet checkpoints in TF-Slim, torchvision (`mobilenet_v2`, `mobilenet_v3_large`,
  `mobilenet_v3_small`), Keras applications and timm.
- ReLU6 bounds the activations, which helps low-precision inference. The V3 activations
  (`HardSigmoid`, `HardSwish`) are piecewise linear for the same reason.

## Compute and data

- **Training data:** ImageNet-1K (1.28 million images).
- **Training cost:** V2 was trained in TensorFlow with RMSProp (decay and momentum 0.9), weight
  decay 4e-5, an initial learning rate of 0.045 decayed by 0.98 per epoch, 16 asynchronous GPU
  workers and batch size 96.
- **Results:** ImageNet top-1 from the paper tables:

  | Variant | Top-1 |
  |---|---|
  | MobileNetV1 1.0 | 70.6% |
  | MobileNetV2 1.0 | 72.0% |
  | MobileNetV2 1.4 | 74.7% |
  | MobileNetV3-Large | 75.2% |
  | MobileNetV3-Small | 67.4% |

  On one Pixel 1 CPU core, MobileNetV2 1.0 takes 75 ms against 113 ms for V1. torchvision's
  MobileNetV2 reaches 71.878%, and 72.154% with its newer training recipe. For COCO detection
  with SSDLite, MobileNetV2 reaches 22.1 mAP with 4.3M parameters and 0.8B multiply-adds;
  MobileNetV1 reaches 22.2 mAP with 5.1M and 1.3B.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| MobileNetV1 | 2017 | Plain stack of depthwise separable convolutions with BN and ReLU after both steps, no shortcuts | — |
| Width multiplier 0.35-1.4 | 2018 | Scales all channel counts (rounded to multiples of 8) | — |
| MobileNetV3-Large / -Small | 2019 | Hardware-aware NAS plus NetAdapt; squeeze-and-excitation with 1/4 of the expansion channels; h-swish in the deeper layers; LR-ASPP segmentation decoder | [SENet](senet.md) |
| MobileNetV4 | 2024 | Universal Inverted Bottleneck (UIB) merges inverted bottleneck, ConvNext, FFN and Extra Depthwise variants into one searchable block; Mobile MQA attention | — |
| EfficientNet-B0 | 2019 | Inverted residuals with squeeze-and-excitation found by NAS, plus compound scaling | [EfficientNet](efficientnet.md) |

## Lineage

- **Predecessors:** [Xception](xception.md) (depthwise separable convolutions),
  [ResNet](resnet.md) (shortcuts), [Inception](inception.md) (factorized convolutions).
- **Successors:** [ShuffleNet](shufflenet.md) (concurrent with V1),
  [EfficientNet](efficientnet.md), [MobileViT](mobilevit.md), [ConvNeXt](convnext.md) (inverted
  bottleneck in a modern block), [FastViT](fastvit.md).

## Strengths and weaknesses

### Strengths

- Very small and cheap: 3.5M parameters and 300M multiply-adds for 72% ImageNet top-1.
- Simple, regular block that maps well to mobile CPUs; ReLU6 suits quantization.
- Strong, widely available backbone for on-device detection and segmentation.

### Weaknesses

- Depthwise convolutions have low arithmetic intensity, so on GPUs the multiply-add count
  overstates the speed-up.
- The 6x expansion makes the inner tensors the largest of each block, so activation memory
  dominates training despite the small parameter count.
- Accuracy lags larger networks; V3 and V4 rely on neural architecture search to improve on V2.

## SiNND

```sinnd
import std.nn

layer ReLU6(x: [S...]) -> (y: [S...]) {
    """`min(max(x, 0), 6)`, the activation of MobileNetV2 that stays robust in low precision."""
    y = min(ReLU(x), 6.0)
}

layer InvertedResidual(x: [N, C, H, W]; out: int, expansion: int = 6, stride: int = 1)
    -> (y: [N, out, Ho, Wo]) {
    """Bottleneck residual block: 1x1 expansion, 3x3 depthwise, linear 1x1 projection."""
    let Ho = cdiv(H, stride)
    let Wo = cdiv(W, stride)
    h = x
    if expansion != 1 {
        h = ReLU6(BatchNorm(Conv(h, out=expansion * C, kernel=1, use_bias=false)))
    }
    h = ReLU6(BatchNorm(Conv(h; out=expansion * C, kernel=3, stride, pad=:same,
                             groups=expansion * C, use_bias=false)))
    @label("linear bottleneck")
    y = BatchNorm(Conv(h; out, kernel=1, use_bias=false))
    if stride == 1 && out == C {
        y = y + x
    }
}

model MobileNet(img: [N, 3, 224, 224]; classes: int = 1000) -> (logits: [N, classes]) {
    """MobileNetV2 1.0 at 224x224 (Table 2: expansion t, channels c, repeats n, stride s)."""
    let stages = ((1, 16, 1, 1), (6, 24, 2, 2), (6, 32, 3, 2), (6, 64, 4, 2), (6, 96, 3, 1),
                  (6, 160, 3, 2), (6, 320, 1, 1))
    x = ReLU6(BatchNorm(Conv(img, out=32, kernel=3, stride=2, pad=:same, use_bias=false)))
    for (t, c, n, s) in stages {
        group "Bottleneck sequence" {
            for i in 0:n {
                x = InvertedResidual(x, out=c, expansion=t, stride=ifelse(i == 0, s, 1))
            }
        }
    }
    x = ReLU6(BatchNorm(Conv(x, out=1280, kernel=1, use_bias=false)))    # [N, 1280, 7, 7]
    x = GlobalAvgPool(x)
    logits = Linear(x, out=classes)
}
```

- **Fidelity:** faithful: MobileNetV2 1.0 of the paper (Table 2), with 3,504,872 parameters as in
  torchvision (the paper rounds to 3.4M). torchvision's dropout before the classifier is left out.
- **Std ops:** `Conv` (depthwise with `groups`), `BatchNorm`, `ReLU`, `min`,
  `GlobalAvgPool`, `Linear`.
- **Local layers:** `ReLU6`, `InvertedResidual`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Andrew G. Howard, Menglong Zhu, Bo Chen, et al., "MobileNets: efficient convolutional
  neural networks for mobile vision applications", 2017. <https://arxiv.org/abs/1704.04861>
- **Paper of the block (MobileNetV2):** Mark Sandler, Andrew Howard, Menglong Zhu, Andrey Zhmoginov,
  Liang-Chieh Chen, "MobileNetV2: inverted residuals and linear bottlenecks", CVPR 2018.
  <https://arxiv.org/abs/1801.04381>
- **Code:** TF-Slim MobileNet
  <https://github.com/tensorflow/models/tree/master/research/slim/nets/mobilenet>
- **Reference implementation:** torchvision `mobilenet_v2`
  <https://github.com/pytorch/vision/blob/main/torchvision/models/mobilenetv2.py>
- **Further reading:** Howard et al., "Searching for MobileNetV3", ICCV 2019,
  <https://arxiv.org/abs/1905.02244>; Qin et al., "MobileNetV4: universal models for the mobile
  ecosystem", 2024, <https://arxiv.org/abs/2404.10518>
