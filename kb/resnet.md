---
name: ResNet
aliases: [Residual Network, Deep Residual Network]
authors: [Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun]
organization: [Microsoft Research]
published: 2015-12-10
venue: CVPR 2016
field: vision/classification
fields: [vision/detection, vision/segmentation, vision/self-supervised]
tags: [cnn, residual, batch-norm, bottleneck, backbone]
parameters:
  ResNet-18: 11.7M
  ResNet-34: 21.8M
  ResNet-50: 25.6M
  ResNet-101: 44.5M
  ResNet-152: 60.2M
compute:
  ResNet-18: 1.8 GMACs @ 224²
  ResNet-34: 3.7 GMACs @ 224²
  ResNet-50: 4.1 GMACs @ 224²
  ResNet-101: 7.8 GMACs @ 224²
  ResNet-152: 11.5 GMACs @ 224²
license: MIT
sinnd: faithful
---

# ResNet

A deep convolutional network built from residual blocks whose layers learn a residual `F(x)` that
is added to an identity shortcut, `y = F(x) + x`. It made networks of 100 and more layers
trainable, won ILSVRC 2015 and is still the default CNN backbone and baseline.

## Purpose and applications

Built to overcome the *degradation problem*: deeper plain networks reached a higher training error
than shallower ones, although they could represent them. ResNet won ImageNet classification,
detection and localization and COCO detection and segmentation in 2015. Today it is the standard
baseline for image classification, a backbone for detection (Faster R-CNN, RetinaNet, FPN),
segmentation (DeepLab, Mask R-CNN) and self-supervised learning (SimCLR, MoCo, BYOL), the image
encoder of early CLIP models, and a common benchmark for hardware and compilers (MLPerf).

## Key innovations

- **Residual learning with identity shortcuts**: each block adds its input to its output, so
  layers only have to learn a residual and an identity mapping is trivial (all weights zero).
  Gradients flow through the shortcuts unchanged, which makes very deep networks optimize well.
- **Projection shortcuts**: where the resolution or width changes, a strided 1x1 convolution
  (option B of the paper) matches the shortcut to the block output.
- **Bottleneck block**: 1x1 reduction, 3x3 and 1x1 expansion (factor 4) keep the cost of a block
  low, so depth grows to 50, 101 and 152 layers at moderate compute.

## Architecture

A stem (7x7 convolution with stride 2, max pooling) is followed by four stages of residual blocks
with 64, 128, 256 and 512 base channels; the first block of stages 2 to 4 halves the resolution.
Global average pooling and one fully connected layer give the class logits. Every convolution is
followed by batch normalization and, except before the addition, by a ReLU. Reference variant:
ResNet-50, bottleneck blocks with `depths = (3, 4, 6, 3)`.

| Stage | Operation | Output shape |
|---|---|---|
| Input | image | `[N, 3, 224, 224]` |
| Stem | conv 7x7/2, 64; max pool 3x3/2 | `[N, 64, 56, 56]` |
| Stage 1 | 3 × bottleneck, width 64 | `[N, 256, 56, 56]` |
| Stage 2 | 4 × bottleneck, width 128, first stride 2 | `[N, 512, 28, 28]` |
| Stage 3 | 6 × bottleneck, width 256, first stride 2 | `[N, 1024, 14, 14]` |
| Stage 4 | 3 × bottleneck, width 512, first stride 2 | `[N, 2048, 7, 7]` |
| Head | global average pool, fully connected | `[N, classes]` |

## Features

- RGB images, trained at 224x224; fully convolutional up to the pooling, so any input size of at
  least 32 pixels works and detection backbones feed larger images.
- Feature maps at strides 4, 8, 16 and 32 (outputs of the four stages) serve as a feature pyramid.
- Pre-trained ImageNet weights in every framework (official Caffe models, torchvision, timm, Keras,
  ONNX Model Zoo); plain convolutions, batch norm folds into the convolutions, quantizes well to
  INT8.

## Compute and data

- **Training data:** ImageNet-1k (1.28M images, 1000 classes); CIFAR-10 for the 20 to 1202 layer
  CIFAR variants.
- **Training cost:** SGD with momentum 0.9, batch 256, learning rate 0.1 divided by 10 on plateaus,
  weight decay 1e-4, 600k iterations (about 120 epochs); hardware not reported.
- **Results:** ResNet-50: 22.85% top-1 error (10-crop, ImageNet val); ResNet-152: 21.43% top-1,
  5.71% top-5 error (10-crop); an ensemble won ILSVRC 2015 with 3.57% top-5 error on the test set.
  torchvision single-crop top-1: ResNet-50 76.13% (V1 weights), 80.86% (V2 recipe).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| ResNet-18 / 34 | 2015 | Basic block (two 3x3 convolutions), depths (2, 2, 2, 2) / (3, 4, 6, 3); spec §16.1 | — |
| ResNet-101 / 152 | 2015 | Bottleneck depths (3, 4, 23, 3) / (3, 8, 36, 3) | — |
| CIFAR ResNet | 2015 | Three stages of 16, 32, 64 channels, 3x3 stem, 20 to 1202 layers | — |
| Pre-activation ResNet (v2) | 2016 | BN and ReLU before each convolution, clean identity path; 1001 layers | — |
| Wide ResNet | 2016 | Fewer, wider basic blocks with dropout (WRN-28-10) | — |
| ResNet v1.5 | 2017 | Stride in the 3x3 instead of the first 1x1 convolution (torchvision, NVIDIA) | — |
| ResNet-D | 2018 | Deep 3x3 stem, average pooling before the projection shortcut (Bag of Tricks) | — |
| BiT | 2019 | Pre-activation ResNet with GroupNorm and weight standardization, large-scale pre-training | — |
| ResNet-RS | 2021 | Scaling strategy and modern training recipe with SE blocks | — |
| ResNeXt | 2016 | Grouped 3x3 convolution (cardinality) in the bottleneck | [ResNeXt](resnext.md) |
| SE-ResNet | 2017 | Squeeze-and-excitation channel attention in each block | [SENet](senet.md) |

## Lineage

- **Predecessors:** [VGG](vgg.md) (stacked 3x3 convolutions, stage layout),
  [Inception](inception.md) (batch normalization, 1x1 bottlenecks), Highway networks (gated
  shortcuts).
- **Successors:** [ResNeXt](resnext.md), [DenseNet](densenet.md), [SENet](senet.md),
  [MobileNet](mobilenet.md) (inverted residuals), [RegNet](regnet.md), [NFNet](nfnet.md),
  [ConvNeXt](convnext.md); the residual connection of the [Transformer](transformer.md).

## Strengths and weaknesses

### Strengths

- Simple, regular design that trains reliably at large depth with standard SGD.
- Strong, well-understood baseline with pre-trained weights everywhere and good transfer to
  detection and segmentation.
- Hardware friendly: dense convolutions, no attention, batch norm folds away at inference.

### Weaknesses

- Lower accuracy per FLOP and per parameter than EfficientNet, RegNet or ConvNeXt.
- Batch norm couples examples of a batch and degrades with small batches (detection, segmentation
  fine-tuning); GroupNorm or frozen BN is needed there.
- Local receptive fields; global context only through depth, unlike vision transformers.

## SiNND

```sinnd
import std.nn

layer Bottleneck(x: [N, C, H, W]; width: int, stride: int = 1, expansion: int = 4)
    -> (y: [N, expansion * width, H / stride, W / stride]) {
    """Bottleneck residual block: 1x1 reduction, 3x3, 1x1 expansion, plus the shortcut."""
    let out = expansion * width
    h = ReLU(BatchNorm(Conv(x; out=width, kernel=1, stride, use_bias=false)))
    h = ReLU(BatchNorm(Conv(h, out=width, kernel=3, pad=:same, use_bias=false)))
    h = BatchNorm(Conv(h; out, kernel=1, use_bias=false))
    skip = x
    if stride != 1 || out != C {
        @label("projection")
        skip = BatchNorm(Conv(x; out, kernel=1, stride, use_bias=false))
    }
    y = ReLU(h + skip)
}

model ResNet(img: [N, 3, 224, 224]; depths: (int...) = (3, 4, 6, 3), classes: int = 1000)
    -> (logits: [N, classes]) {
    """ResNet-50 image classifier, original variant (stride in the first 1x1 convolution)."""
    @collapsed group "Stem" {
        x = ReLU(BatchNorm(Conv(img, out=64, kernel=7, stride=2, pad=:same, use_bias=false)))
        x = MaxPool(x, kernel=3, stride=2, pad=:same)
    }
    for (stage, depth) in enumerate(depths) {
        for block in 0:depth {
            x = Bottleneck(x, width=64 * 2^stage, stride=ifelse(stage > 0 && block == 0, 2, 1))
        }
    }
    x = GlobalAvgPool(x)          # [N, 2048]
    logits = Linear(x, out=classes)
}
```

- **Fidelity:** faithful: ResNet-50 of the paper (option B shortcuts, stride in the first 1x1
  convolution); 25,557,032 trainable parameters as in torchvision. `depths=(3, 4, 23, 3)` and
  `(3, 8, 36, 3)` give ResNet-101 and ResNet-152. The basic block of ResNet-18/34 is the example
  of spec §16.1.
- **Std ops:** `Conv`, `BatchNorm`, `ReLU`, `MaxPool`, `GlobalAvgPool`, `Linear`.
- **Local layers:** `Bottleneck`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun, "Deep Residual Learning for Image
  Recognition", CVPR 2016. <https://arxiv.org/abs/1512.03385>
- **Code:** <https://github.com/KaimingHe/deep-residual-networks>
- **Reference implementation:** torchvision
  <https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py>
- **Further reading:** He et al., "Identity Mappings in Deep Residual Networks", ECCV 2016,
  <https://arxiv.org/abs/1603.05027>; Zagoruyko and Komodakis, "Wide Residual Networks", BMVC 2016,
  <https://arxiv.org/abs/1605.07146>; He et al., "Bag of Tricks for Image Classification with
  Convolutional Neural Networks", CVPR 2019, <https://arxiv.org/abs/1812.01187>; Kolesnikov et al.,
  "Big Transfer (BiT): General Visual Representation Learning", ECCV 2020,
  <https://arxiv.org/abs/1912.11370>; Bello et al., "Revisiting ResNets: Improved Training and
  Scaling Strategies", NeurIPS 2021, <https://arxiv.org/abs/2103.07579>
