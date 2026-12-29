---
name: VGG
aliases: [VGGNet, VGG-16, VGG-19, OxfordNet]
authors: [Karen Simonyan, Andrew Zisserman]
organization: [Visual Geometry Group, University of Oxford]
published: 2014-09-04
venue: ICLR 2015
field: vision/classification
fields: [vision/detection, vision/segmentation, generative/image]
tags: [cnn, convolution, 3x3-convolution, deep, dropout, perceptual-loss]
parameters:
  VGG-11: 132.9M
  VGG-13: 133.0M
  VGG-16: 138.4M
  VGG-19: 143.7M
compute:
  VGG-16: 15.5 GMACs @ 224²
  VGG-19: 19.6 GMACs @ 224²
sinnd: faithful
---

# VGG

Plain convolutional networks of 11 to 19 weight layers built only from 3x3 convolutions and 2x2
max pooling. VGG showed that depth with small filters improves accuracy steadily, took second place
in ILSVRC-2014 classification and first in localization, and became the standard feature extractor
of the following years.

## Purpose and applications

Built to study the effect of depth on ImageNet accuracy with every other design choice fixed. Its
uniform, easy to transfer features made VGG-16 the backbone of early detectors (Fast and
[Faster R-CNN](faster-r-cnn.md), [SSD](ssd.md)) and segmentation networks ([FCN](fcn.md),
[SegNet](segnet.md), [U-Net](u-net.md) encoders), of neural style transfer, and of the perceptual
losses still used to train image generators and super-resolution networks.

## Key innovations

- **Stacks of 3x3 convolutions**: two 3x3 layers see a 5x5 field and three see 7x7, with more
  nonlinearities and fewer parameters (27C² instead of 49C² for 7x7); stride 1 and padding 1 keep
  the resolution inside a stage.
- **Depth as the main design axis**: configurations A to E (11, 13, 16, 16 and 19 layers) share
  everything but depth; the error falls with depth up to 19 layers.
- **Multi-scale training and dense evaluation**: training crops come from images rescaled to a
  random smallest side `S ∈ [256, 512]` (scale jittering); at test time the fully connected layers
  are converted to convolutions and applied densely to the whole image.

## Architecture

Five stages of 3x3 convolutions with ReLU, each followed by 2x2 max pooling with stride 2; the
widths double from 64 to 512 and stop there. Three fully connected layers of 4096, 4096 and 1000
units (with dropout after the first two) classify the final 7x7x512 map. Configuration C used
1x1 convolutions in the last three stages, A-LRN added local response normalization, which did not
help. Reference variant: VGG-16 (configuration D).

| Stage | Operation | Output shape |
|---|---|---|
| Input | RGB image, mean subtracted | `[N, 3, 224, 224]` |
| Stage 1 | 2x conv3-64, max pool | `[N, 64, 112, 112]` |
| Stage 2 | 2x conv3-128, max pool | `[N, 128, 56, 56]` |
| Stage 3 | 3x conv3-256, max pool | `[N, 256, 28, 28]` |
| Stage 4 | 3x conv3-512, max pool | `[N, 512, 14, 14]` |
| Stage 5 | 3x conv3-512, max pool | `[N, 512, 7, 7]` |
| FC | FC-4096, FC-4096 with ReLU and dropout | `[N, 4096]` |
| Output | FC-1000 (softmax) | `[N, classes]` |

## Features

- 224x224 RGB input for training; any size at test time with the fully convolutional
  formulation.
- Simple and regular structure; easy to cut at any stage for features (`conv4_3`, `conv5_3`,
  `relu2_2` in perceptual losses).
- Official Caffe weights of VGG-16 and VGG-19; torchvision has all four depths, with and without
  batch normalization.

## Compute and data

- **Training data:** ILSVRC-2012, 1.3 million training images in 1000 classes.
- **Training cost:** two to three weeks per network on four NVIDIA Titan Black GPUs; SGD with batch
  size 256, momentum 0.9, weight decay 5e-4, learning rate 0.01 lowered three times, 370K
  iterations (74 epochs); deeper networks start from the layers of the trained configuration A.
- **Results:** VGG-16: 24.4% top-1, 7.2% top-5 validation error (multi-crop and dense); VGG-19:
  24.4% and 7.1%; ensemble of VGG-16 and VGG-19: 6.8% top-5 test error (ILSVRC-2014 submission of
  seven networks: 7.3%). torchvision VGG-16: 71.6% top-1 accuracy (single crop).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| VGG-11 (A), A-LRN | 2014 | 8 convolutions; A-LRN adds local response normalization after the first | — |
| VGG-13 (B) | 2014 | 10 convolutions | — |
| VGG-16 with 1x1 (C) | 2014 | The third convolution of stages 3 to 5 is 1x1 | — |
| VGG-19 (E) | 2014 | Four convolutions in stages 3 to 5, 16 in total | — |
| VGG with batch normalization | 2015 | Batch normalization after every convolution (torchvision `vgg16_bn`) | — |
| DeepLab-LargeFOV, FCN-VGG16 | 2014 | Fully convolutional VGG-16 with dilated or upsampled heads for segmentation | [DeepLab](deeplab.md) |
| RepVGG | 2021 | VGG-style 3x3 plain network at inference, trained with re-parameterized branches | [RepVGG](repvgg.md) |

## Lineage

- **Predecessors:** [AlexNet](alexnet.md), ZFNet, OverFeat, Cireşan et al. (2011, small filters
  in deep nets).
- **Successors:** [GoogLeNet](inception.md) (same year), [ResNet](resnet.md) (adds shortcuts to
  go much deeper), [RepVGG](repvgg.md); backbones of [Faster R-CNN](faster-r-cnn.md),
  [SSD](ssd.md), [FCN](fcn.md), [SegNet](segnet.md), [U-Net](u-net.md).

## Strengths and weaknesses

### Strengths

- Very simple, uniform design; easy to implement, modify and cut into feature extractors.
- Strong, general features that transfer well; still a standard perceptual-loss network.
- 3x3 stacks became the default convolution pattern of later CNNs.

### Weaknesses

- Heavy: 138M parameters (124M of them in the fully connected layers) and 15.5 GMACs, against 7.0M
  and 1.6 GMACs of [GoogLeNet](inception.md) at similar accuracy.
- Hard to train beyond 19 layers without shortcuts or batch normalization;
  [ResNet](resnet.md) fixed this.
- High memory use from wide early stages at full resolution.

## SiNND

```sinnd
import std.nn

layer VGGStage(x: [N, C, H, W]; out: int, convs: int) -> (y: [N, out, H / 2, W / 2]) {
    """Stack of 3x3 convolutions (stride 1, padding 1) followed by 2x2 max pooling."""
    for i in 0:convs {
        x = ReLU(Conv(x; out, kernel=3, pad=:same))
    }
    y = MaxPool(x, kernel=2)
}

model VGG(img: [N, 3, 224, 224]; classes: int = 1000,
          convs: (int, int, int, int, int) = (2, 2, 3, 3, 3))
    -> (logits: [N, classes]) {
    """VGG-16 (configuration D); `convs=(2, 2, 4, 4, 4)` gives VGG-19, `(1, 1, 2, 2, 2)` VGG-11."""
    x = img
    for (width, count) in zip((64, 128, 256, 512, 512), convs) {
        x = VGGStage(x, out=width, convs=count)
    }
    x = Flatten(x)                                                           # [N, 25088]
    x = Dropout(ReLU(Linear(x, out=4096)))                                   # FC-4096
    x = Dropout(ReLU(Linear(x, out=4096)))                                   # FC-4096
    logits = Linear(x, out=classes)                                          # FC-1000
}
```

- **Fidelity:** faithful: VGG-16 (configuration D) with 138,357,544 parameters; the
  hyper-parameter `convs` selects configurations A, B and E. Configurations C (1x1 convolutions)
  and A-LRN are not covered by `convs`.
- **Std ops:** `Conv`, `ReLU`, `MaxPool`, `Flatten`, `Linear`, `Dropout`.
- **Local layers:** `VGGStage`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Karen Simonyan, Andrew Zisserman, "Very deep convolutional networks for large-scale
  image recognition", ICLR 2015. <https://arxiv.org/abs/1409.1556>
- **Code:** official Caffe models <https://www.robots.ox.ac.uk/~vgg/research/very_deep/>
- **Reference implementation:** torchvision `vgg16`
  <https://pytorch.org/vision/stable/models/vgg.html>
- **Further reading:** Johnson et al., "Perceptual losses for real-time style transfer and
  super-resolution", ECCV 2016, <https://arxiv.org/abs/1603.08155>; Ding et al., "RepVGG: making
  VGG-style ConvNets great again", CVPR 2021, <https://arxiv.org/abs/2101.03697>
