---
name: SqueezeNet
aliases: [SqueezeNet v1.0, SqueezeNet v1.1]
authors: [Forrest N. Iandola, Song Han, Matthew W. Moskewicz, Khalid Ashraf, William J. Dally, et al.]
organization: [DeepScale, UC Berkeley, Stanford University]
published: 2016-02-24
field: vision/classification
fields: [vision/detection]
tags: [cnn, convolution, fire-module, 1x1-convolution, small-model, model-compression, global-average-pooling]
parameters:
  SqueezeNet v1.0: 1.25M
  SqueezeNet v1.1: 1.24M
compute:
  SqueezeNet v1.0: 0.82 GMACs @ 224²
  SqueezeNet v1.1: 0.35 GMACs @ 224²
license: BSD-2-Clause
sinnd: faithful
---

# SqueezeNet

A small convolutional network of Fire modules that reaches AlexNet accuracy on ImageNet with 50
times fewer parameters (1.25M); with Deep Compression the model fits in 0.5 MB. It was the first
CNN designed for a minimal parameter count and opened the line of compact networks for embedded
and mobile use.

## Purpose and applications

Built for settings where model size matters: less communication in distributed training, smaller
over-the-air updates (the authors targeted autonomous cars), and deployment on FPGAs and other
hardware with little on-chip memory. SqueezeNet was used in embedded vision and as a small
detection backbone (SqueezeDet), and is today a baseline for compact models and a test model for
compilers and accelerators.

## Key innovations

- **Fire module**: a squeeze layer of 1x1 filters feeds an expand layer of 1x1 and 3x3 filters
  whose outputs are concatenated; with fewer squeeze filters than expand filters, the 3x3 filters
  see few input channels.
- **Three design strategies**: replace 3x3 filters by 1x1 filters where possible (9 times fewer
  parameters), reduce the input channels of the remaining 3x3 filters (squeeze layers), and
  downsample late so that the convolutions work on large activation maps.
- **Microarchitecture design space**: the paper studies the squeeze ratio and the share of 3x3
  filters systematically; accuracy saturates at a squeeze ratio of 0.75 and 50% of 3x3 filters.
- **Compression-friendly design**: Deep Compression (pruning, 8- or 6-bit quantization, Huffman
  coding) shrinks the 4.8 MB model to 0.47 MB (510 times smaller than AlexNet's 240 MB) without
  accuracy loss.

## Architecture

A 7x7 convolution with stride 2 and 96 filters, eight Fire modules with max pooling after conv1,
fire4 and fire8, dropout, a 1x1 convolution to the classes and global average pooling, so the
network has no fully connected layer. The number of filters per module grows from 128 to 512
outputs; every convolution uses ReLU and pooling rounds up (Caffe). Reference variant: SqueezeNet
v1.0.

| Stage | Operation | Output shape |
|---|---|---|
| Input | RGB image | `[N, 3, 224, 224]` |
| conv1 | conv 7x7/2 96, max pool 3x3/2 | `[N, 96, 54, 54]` |
| fire2-4 | squeeze 16, 16, 32; expand 64, 64, 128 (each 1x1 and 3x3), max pool | `[N, 256, 27, 27]` |
| fire5-8 | squeeze 32, 48, 48, 64; expand 128, 192, 192, 256, max pool | `[N, 512, 13, 13]` |
| fire9 | squeeze 64, expand 256, dropout 0.5 | `[N, 512, 13, 13]` |
| conv10 | conv 1x1 to classes, ReLU | `[N, classes, 13, 13]` |
| Output | global average pooling (softmax) | `[N, classes]` |

## Features

- 224x224 RGB input (227x227 crops in the Caffe training setup); fully convolutional.
- 4.8 MB of 32-bit weights, 0.47 MB compressed; suited to FPGAs and microcontrollers with
  external memory.
- Pre-trained weights: official Caffe models (v1.0, v1.1), torchvision (`squeezenet1_0`,
  `squeezenet1_1`), ONNX model zoo.

## Compute and data

- **Training data:** ILSVRC-2012, 1.2 million training images in 1000 classes.
- **Training cost:** not reported in detail; trained with Caffe, the solver files are in the
  official repository.
- **Results:** SqueezeNet v1.0: 57.5% top-1 and 80.3% top-5 accuracy, against 57.2% and 80.3% of
  AlexNet; with simple bypass connections 60.4% top-1. torchvision: 58.1% (v1.0) and 58.2%
  (v1.1) top-1.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| SqueezeNet v1.1 | 2016 | conv1 3x3 with 64 filters, pooling after conv1, fire3 and fire5; 2.4 times less compute at equal accuracy | — |
| SqueezeNet with simple bypass | 2016 | Identity shortcuts around fire3, 5, 7 and 9; 60.4% top-1 | — |
| SqueezeNet with complex bypass | 2016 | Additional 1x1 convolution shortcuts where the widths differ; 58.8% top-1 | — |
| SqueezeDet | 2016 | SqueezeNet backbone with a single-stage detection head for driving scenes | — |
| SqueezeNext | 2018 | Two-stage squeeze, separable 3x1 and 1x3 convolutions, residual connections; designed with a hardware simulator | — |

## Lineage

- **Predecessors:** [AlexNet](alexnet.md) (accuracy target),
  [Network in Network](network-in-network.md) (1x1 convolutions, global average pooling head),
  [Inception](inception.md) (1x1 reductions, multi-branch modules), [VGG](vgg.md).
- **Successors:** [MobileNet](mobilenet.md), [ShuffleNet](shufflenet.md), SqueezeNext,
  [EfficientNet](efficientnet.md).

## Strengths and weaknesses

### Strengths

- Very few parameters; easy to fit into on-chip memory and to send over the network.
- Simple, fully convolutional design with a single module type.
- Compresses well with pruning and quantization.

### Weaknesses

- Low accuracy by today's standards (about 58% top-1).
- Few parameters but not few operations: v1.0 needs 0.82 GMACs, more than
  [MobileNet](mobilenet.md) v1 (0.57 GMACs at 70.6% top-1); late downsampling keeps the
  activation maps large.
- No batch normalization; sensitive to the learning rate during training.

## SiNND

```sinnd
import std.nn

layer Fire(x: [N, C, H, W]; squeeze: int, expand: int) -> (y: [N, 2 * expand, H, W]) {
    """Fire module: 1x1 squeeze layer feeding an expand layer of 1x1 and 3x3 filters."""
    s = ReLU(Conv(x, out=squeeze, kernel=1))
    e1 = ReLU(Conv(s, out=expand, kernel=1))
    e3 = ReLU(Conv(s, out=expand, kernel=3, pad=:same))
    y = Concat(e1, e3, axis=1)
}

model SqueezeNet(img: [N, 3, 224, 224]; classes: int = 1000) -> (logits: [N, classes]) {
    """SqueezeNet v1.0 without bypass connections."""
    x = ReLU(Conv(img, out=96, kernel=7, stride=2))           # conv1: [N, 96, 109, 109]
    x = MaxPool(x, kernel=3, stride=2, ceil=true)             # [N, 96, 54, 54]
    x = Fire(x, squeeze=16, expand=64)                          # fire2: [N, 128, 54, 54]
    x = Fire(x, squeeze=16, expand=64)                          # fire3
    x = Fire(x, squeeze=32, expand=128)                         # fire4: [N, 256, 54, 54]
    x = MaxPool(x, kernel=3, stride=2, ceil=true)             # [N, 256, 27, 27]
    x = Fire(x, squeeze=32, expand=128)                         # fire5
    x = Fire(x, squeeze=48, expand=192)                         # fire6: [N, 384, 27, 27]
    x = Fire(x, squeeze=48, expand=192)                         # fire7
    x = Fire(x, squeeze=64, expand=256)                         # fire8: [N, 512, 27, 27]
    x = MaxPool(x, kernel=3, stride=2, ceil=true)             # [N, 512, 13, 13]
    x = Fire(x, squeeze=64, expand=256)                         # fire9
    x = ReLU(Conv(Dropout(x), out=classes, kernel=1))         # conv10: [N, classes, 13, 13]
    logits = GlobalAvgPool(x)
}
```

- **Fidelity:** faithful: SqueezeNet v1.0 of the paper (Table 1) with ceil-mode pooling as in Caffe
  and torchvision; 1,248,424 parameters. The 224x224 input follows torchvision (the Caffe model
  crops 227x227, which gives 111x111 after conv1 and the same 13x13 at the end). v1.1 and the
  bypass variants are not covered.
- **Std ops:** `Conv`, `ReLU`, `MaxPool`, `Concat`, `Dropout`, `GlobalAvgPool`.
- **Local layers:** `Fire`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Forrest N. Iandola, Song Han, Matthew W. Moskewicz, Khalid Ashraf, William J. Dally,
  Kurt Keutzer, "SqueezeNet: AlexNet-level accuracy with 50x fewer parameters and <0.5MB model
  size", arXiv, 2016. <https://arxiv.org/abs/1602.07360>
- **Code:** <https://github.com/forresti/SqueezeNet>
- **Reference implementation:** torchvision `squeezenet1_0`
  <https://pytorch.org/vision/stable/models/squeezenet.html>
- **Further reading:** Han et al., "Deep compression: compressing deep neural networks with pruning,
  trained quantization and Huffman coding", ICLR 2016, <https://arxiv.org/abs/1510.00149>; Gholami
  et al., "SqueezeNext: hardware-aware neural network design", CVPR Workshops 2018,
  <https://arxiv.org/abs/1803.10615>
