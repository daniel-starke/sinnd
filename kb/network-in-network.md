---
name: Network in Network
aliases: [NIN, mlpconv]
authors: [Min Lin, Qiang Chen, Shuicheng Yan]
organization: [National University of Singapore]
published: 2013-12-16
venue: ICLR 2014
field: vision/classification
tags: [cnn, mlpconv, 1x1-convolution, global-average-pooling, dropout]
parameters:
  NIN CIFAR-10: 0.97M
compute:
  NIN CIFAR-10: 0.22 GMACs @ 32²
sinnd: faithful
---

# Network in Network

A CNN whose convolutions are replaced by mlpconv layers, small multilayer perceptrons slid over the
input, and whose fully connected classifier is replaced by global average pooling over one feature
map per class. It introduced the 1x1 convolution and global average pooling that nearly every
later CNN uses.

## Purpose and applications

Built to make the local feature extractor of a CNN more expressive than a linear filter followed
by a nonlinearity, and to remove the overfitting-prone fully connected layers. It reached the best
results of its time on CIFAR-10, CIFAR-100 and SVHN. Its two ideas live on as building blocks:
1x1 convolutions for channel mixing and bottlenecks ([GoogLeNet](inception.md),
[ResNet](resnet.md), [MobileNet](mobilenet.md)) and global average pooling heads.

## Key innovations

- **mlpconv layer**: a convolution followed by further 1x1 convolutions with ReLU, i.e. an MLP
  with shared weights applied at every position (the paper's cascaded cross channel parametric
  pooling, `cccp`). It approximates more general nonlinear functions of a local patch than a
  linear filter.
- **Global average pooling**: the last mlpconv layer outputs one feature map per class; their
  spatial means are the class confidences, fed directly into the softmax. It has no parameters,
  acts as a structural regularizer, is robust to spatial translations, and makes the maps
  interpretable as class confidence maps.

## Architecture

Three mlpconv layers, each a 5x5 or 3x3 convolution followed by two 1x1 convolutions, all with
ReLU. Max pooling and average pooling (3x3, stride 2) with dropout follow the first two; the third
ends in as many maps as classes, which global average pooling reduces to the logits. Reference
variant: the CIFAR-10 network of the official Caffe model.

| Stage | Operation | Output shape |
|---|---|---|
| Input | RGB image, global contrast normalized and ZCA whitened | `[N, 3, 32, 32]` |
| mlpconv 1 | conv 5x5 192, 1x1 160, 1x1 96, ReLU | `[N, 96, 32, 32]` |
| Pool 1 | max pool 3/2, dropout | `[N, 96, 16, 16]` |
| mlpconv 2 | conv 5x5 192, 1x1 192, 1x1 192, ReLU | `[N, 192, 16, 16]` |
| Pool 2 | average pool 3/2, dropout | `[N, 192, 8, 8]` |
| mlpconv 3 | conv 3x3 192, 1x1 192, 1x1 10, ReLU | `[N, 10, 8, 8]` |
| Output | global average pooling (softmax) | `[N, classes]` |

## Features

- Small images (CIFAR, SVHN, MNIST) and an ImageNet model with four mlpconv layers (Caffe model
  zoo, about 29 MB, slightly more accurate than AlexNet).
- Under 1M parameters for CIFAR-10, against tens of millions in the fully connected layers of
  AlexNet-style networks.
- The class maps before pooling localize the objects (later formalized as class activation maps).

## Compute and data

- **Training data:** CIFAR-10 (50,000 training images), CIFAR-100, SVHN, MNIST.
- **Training cost:** mini-batch SGD with momentum, learning rate divided by 10 when the
  validation error stops improving; dropout on the outputs of the first two mlpconv layers.
- **Results:** CIFAR-10 test error 10.41% without and 8.81% with translation and flipping
  augmentation; CIFAR-100 35.68%; SVHN 2.35%; MNIST 0.47%. Global average pooling beats a fully
  connected head with dropout (10.41% against 10.88%) and without (11.59%) on CIFAR-10.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| NIN ImageNet | 2014 | Four mlpconv layers with an 11x11 stride-4 first convolution, global average pooling over 1000 maps | — |
| GoogLeNet | 2014 | 1x1 convolutions as bottlenecks inside Inception modules, global average pooling head | [GoogLeNet](inception.md) |
| All Convolutional Net | 2014 | Pooling replaced by strided convolutions, NIN-style 1x1 head | — |
| Class activation mapping | 2016 | Global average pooling head used to localize the evidence of a class | — |

## Lineage

- **Predecessors:** [AlexNet](alexnet.md), maxout networks (Goodfellow et al. 2013),
  [multilayer perceptron](multilayer-perceptron.md).
- **Successors:** [GoogLeNet](inception.md), [ResNet](resnet.md) (bottleneck blocks),
  [SqueezeNet](squeezenet.md), [MobileNet](mobilenet.md) (pointwise convolutions),
  [DenseNet](densenet.md).

## Strengths and weaknesses

### Strengths

- Far fewer parameters than fully connected classifiers; less overfitting.
- 1x1 convolutions mix channels cheaply and change the channel count, a basic tool of every later
  CNN.
- Class confidence maps are interpretable and localize objects.

### Weaknesses

- Wide mlpconv layers at full resolution are compute-heavy for their accuracy; later bottleneck
  designs ([ResNet](resnet.md)) place the 1x1 convolutions more efficiently.
- No normalization or shortcuts, so depth is limited; trains slowly without batch normalization.
- Superseded as a whole architecture; survives as building blocks.

## SiNND

```sinnd
import std.nn

layer MlpConv(x: [N, C, H, W]; widths: (int, int, int), kernel: int, pad: int)
    -> (y: [N, widths[2], H + 2 * pad - kernel + 1, W + 2 * pad - kernel + 1]) {
    """mlpconv layer: a convolution followed by two 1x1 convolutions (a micro MLP per position)."""
    x = ReLU(Conv(x; out=widths[0], kernel, pad))
    x = ReLU(Conv(x, out=widths[1], kernel=1))                             # cccp
    y = ReLU(Conv(x, out=widths[2], kernel=1))                             # cccp
}

model NetworkInNetwork(img: [N, 3, 32, 32]; classes: int = 10) -> (logits: [N, classes]) {
    """CIFAR-10 network: three mlpconv layers and global average pooling, no FC layer."""
    x = MlpConv(img, widths=(192, 160, 96), kernel=5, pad=2)                 # [N, 96, 32, 32]
    x = Dropout(MaxPool(x, kernel=3, stride=2, ceil=true))                 # [N, 96, 16, 16]
    x = MlpConv(x, widths=(192, 192, 192), kernel=5, pad=2)                  # [N, 192, 16, 16]
    x = Dropout(AvgPool(x, kernel=3, stride=2, ceil=true))                 # [N, 192, 8, 8]
    x = MlpConv(x, widths=(192, 192, classes), kernel=3, pad=1)              # [N, classes, 8, 8]
    logits = GlobalAvgPool(x)                                              # one map per class
}
```

- **Fidelity:** faithful: the CIFAR-10 network of the official Caffe model (Caffe rounds pooled
  sizes up, hence `ceil=true`); 966,986 parameters.
- **Std ops:** `Conv`, `ReLU`, `MaxPool`, `AvgPool`, `GlobalAvgPool`, `Dropout`.
- **Local layers:** `MlpConv`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Min Lin, Qiang Chen, Shuicheng Yan, "Network in network", ICLR 2014.
  <https://arxiv.org/abs/1312.4400>
- **Code:** official Caffe models, CIFAR-10 <https://gist.github.com/mavenlin/e56253735ef32c3c296d>
  and ImageNet <https://gist.github.com/mavenlin/d802a5849de39225bcc6>
- **Reference implementation:** Dive into Deep Learning, "Network in Network (NiN)"
  <https://d2l.ai/chapter_convolutional-modern/nin.html>
- **Further reading:** Zhou et al., "Learning deep features for discriminative localization",
  CVPR 2016, <https://arxiv.org/abs/1512.04150>; Springenberg et al., "Striving for simplicity:
  the all convolutional net", ICLR 2015 workshop, <https://arxiv.org/abs/1412.6806>
