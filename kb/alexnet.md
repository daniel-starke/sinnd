---
name: AlexNet
aliases: [SuperVision]
authors: [Alex Krizhevsky, Ilya Sutskever, Geoffrey E. Hinton]
organization: [University of Toronto]
published: 2012-12-03
venue: NIPS 2012
field: vision/classification
tags: [cnn, convolution, relu, dropout, local-response-normalization, overlapping-pooling, gpu]
parameters:
  AlexNet (two GPUs, grouped): 61.0M
  AlexNet (torchvision, one column): 61.1M
compute:
  AlexNet (two GPUs, grouped): 0.72 GMACs @ 227²
  AlexNet (torchvision, one column): 0.71 GMACs @ 224²
sinnd: faithful
---

# AlexNet

An eight-layer convolutional network, five convolutional and three fully connected layers, trained
on two GPUs. It won ILSVRC-2012 with 15.3% top-5 error against 26.2% for the runner-up and started
the deep learning era in computer vision.

## Purpose and applications

Built to classify the 1.2 million images of ImageNet into 1000 classes, a scale at which
hand-engineered features with shallow classifiers had stalled. Its result made CNNs the default
for image recognition. Today it is a historical baseline, a teaching example, and a small backbone
for transfer learning and for benchmarking frameworks and accelerators.

## Key innovations

- **ReLU nonlinearity**: `max(0, x)` instead of tanh or sigmoid units; a four-layer CNN reached 25%
  training error on CIFAR-10 six times faster than with tanh.
- **Training on multiple GPUs**: the kernels are split between two GTX 580 GPUs with 3 GB each,
  which communicate only in certain layers (conv3 and the fully connected layers); the other
  layers see only the maps of their own GPU, which became the grouped convolution.
- **Local response normalization**: each activation is divided by
  `(k + α Σ a²)^β` over `n` adjacent channels (`k = 2`, `n = 5`, `α = 1e-4`, `β = 0.75`), a form
  of lateral inhibition; it reduced top-1 and top-5 errors by 1.4% and 1.2%.
- **Overlapping pooling**: 3x3 max pooling with stride 2 instead of non-overlapping 2x2; 0.4% and
  0.3% lower errors and slightly less overfitting.
- **Dropout in the fully connected layers**: units are zeroed with probability 0.5 during training,
  which prevents co-adaptation; without it the network overfits substantially.
- **Data augmentation at scale**: random 224x224 crops and horizontal flips of 256x256 images, and
  PCA color augmentation that alters the RGB intensities (another 1% lower top-1 error).

## Architecture

Five convolutional layers (ReLU after each, response normalization and overlapping max pooling
after the first two, max pooling after the fifth), then three fully connected layers of 4096, 4096
and 1000 units. conv2, conv4 and conv5 only connect to the maps on the same GPU (two groups);
conv3 and the fully connected layers connect across both. The paper states a 224x224 input, but
the layer sizes only work out for 227x227, which the Caffe reference model uses. Reference
variant: the two-GPU network of the paper.

| Stage | Operation | Output shape |
|---|---|---|
| Input | RGB image, mean subtracted | `[N, 3, 227, 227]` |
| conv1 | conv 11x11 stride 4, 96 maps, ReLU, LRN, max pool 3/2 | `[N, 96, 27, 27]` |
| conv2 | conv 5x5, 256 maps in 2 groups, ReLU, LRN, max pool 3/2 | `[N, 256, 13, 13]` |
| conv3 | conv 3x3, 384 maps, ReLU | `[N, 384, 13, 13]` |
| conv4 | conv 3x3, 384 maps in 2 groups, ReLU | `[N, 384, 13, 13]` |
| conv5 | conv 3x3, 256 maps in 2 groups, ReLU, max pool 3/2 | `[N, 256, 6, 6]` |
| fc6, fc7 | fully connected 4096, ReLU, dropout | `[N, 4096]` |
| Output | fully connected 1000 (softmax) | `[N, classes]` |

## Features

- 224x224 (227x227) RGB input, 1000 ImageNet classes; at test time the average of ten crops (the
  corners and center and their flips).
- 60 million parameters and 650,000 neurons; 96% of the parameters sit in the fully connected
  layers.
- Pre-trained weights in torchvision (single-column variant without LRN) and Caffe
  (`bvlc_alexnet`, with groups and LRN).

## Compute and data

- **Training data:** ILSVRC-2012, 1.2 million training images in 1000 classes; for the best
  ensemble, pre-training on the Fall 2011 release of ImageNet (15 million images, 22,000
  categories).
- **Training cost:** five to six days on two GTX 580 3 GB GPUs for about 90 epochs; SGD with batch
  size 128, momentum 0.9, weight decay 5e-4, learning rate 0.01 divided by 10 three times.
- **Results:** ILSVRC-2010 test: 37.5% top-1, 17.0% top-5 error. ILSVRC-2012: one CNN 40.7% top-1,
  18.2% top-5 on validation; ensemble of seven CNNs 15.3% top-5 on test. torchvision single
  column: 56.5% top-1 accuracy.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| CaffeNet | 2013 | Pooling before normalization; Caffe reproduction | — |
| ZFNet | 2013 | 7x7 stride-2 first layer and wider middle layers, found by visualizing features | — |
| One weird trick (single column) | 2014 | 64, 192, 384, 256, 256 maps without groups or LRN; the torchvision `alexnet` | — |
| OverFeat | 2013 | AlexNet-like network applied as a sliding window for detection and localization | — |
| Network in Network | 2013 | 1x1 convolutions (mlpconv) and global average pooling instead of fully connected layers | [Network in Network](network-in-network.md) |
| VGG | 2014 | Deeper stacks of uniform 3x3 convolutions | [VGG](vgg.md) |

## Lineage

- **Predecessors:** [LeNet-5](lenet.md), GPU CNNs of Cireşan et al. (2011), dropout (Hinton et
  al. 2012).
- **Successors:** [Network in Network](network-in-network.md), [VGG](vgg.md),
  [GoogLeNet](inception.md), [ResNet](resnet.md), [ResNeXt](resnext.md) (grouped convolutions).

## Strengths and weaknesses

### Strengths

- Simple, sequential architecture; easy to implement and to reason about.
- Showed that depth, ReLU, dropout, augmentation and GPUs together beat hand-crafted features by a
  wide margin.
- Fast at inference compared with later deep networks (0.72 GMACs).

### Weaknesses

- Large 11x11 and 5x5 kernels and huge fully connected layers waste parameters; [VGG](vgg.md)
  and [GoogLeNet](inception.md) are more accurate with fewer or better used parameters.
- LRN was later found to add little; batch normalization replaced it.
- Model parallelism tied to two GPUs is an artifact of 2012 hardware.

## SiNND

```sinnd
import std.nn

model AlexNet(img: [N, 3, 227, 227]; classes: int = 1000) -> (logits: [N, classes]) {
    """Two-GPU network of the paper: grouped convolutions keep the two GPU columns apart."""
    x = ReLU(Conv(img, out=96, kernel=11, stride=4))           # conv1: [N, 96, 55, 55]
    x = LocalResponseNorm(x, size=5, alpha=5e-4, bias=2.0)       # k = 2, n = 5, α = 1e-4
    x = MaxPool(x, kernel=3, stride=2)                         # overlapping: [N, 96, 27, 27]
    x = ReLU(Conv(x, out=256, kernel=5, pad=:same, groups=2))      # conv2: [N, 256, 27, 27]
    x = LocalResponseNorm(x, size=5, alpha=5e-4, bias=2.0)
    x = MaxPool(x, kernel=3, stride=2)                         # [N, 256, 13, 13]
    x = ReLU(Conv(x, out=384, kernel=3, pad=:same))                # conv3: crosses the GPUs
    x = ReLU(Conv(x, out=384, kernel=3, pad=:same, groups=2))      # conv4
    x = ReLU(Conv(x, out=256, kernel=3, pad=:same, groups=2))      # conv5: [N, 256, 13, 13]
    x = Flatten(MaxPool(x, kernel=3, stride=2))                # [N, 9216]
    x = Dropout(ReLU(Linear(x, out=4096)))                       # fc6
    x = Dropout(ReLU(Linear(x, out=4096)))                       # fc7
    logits = Linear(x, out=classes)                              # fc8
}
```

- **Fidelity:** faithful: the two-GPU network of the paper on a 227x227 input, with grouped
  convolutions for the GPU split and the paper's response normalization; 60,965,224 parameters, as
  in Caffe's `bvlc_alexnet`. `LocalResponseNorm` follows the ONNX convention that divides `alpha`
  by `size`, so the paper's `α = 1e-4` is written as `alpha=5e-4`.
- **Std ops:** `Conv`, `LocalResponseNorm`, `MaxPool`, `ReLU`, `Flatten`, `Linear`, `Dropout`.
- **Local layers:** none.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Alex Krizhevsky, Ilya Sutskever, Geoffrey E. Hinton, "ImageNet classification with
  deep convolutional neural networks", NIPS 2012.
  <https://papers.nips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks>
- **Code:** cuda-convnet <https://code.google.com/archive/p/cuda-convnet/>
- **Reference implementation:** torchvision `alexnet`
  <https://pytorch.org/vision/stable/models/alexnet.html>; Caffe `bvlc_alexnet`
  <https://github.com/BVLC/caffe/tree/master/models/bvlc_alexnet>
- **Further reading:** Krizhevsky, "One weird trick for parallelizing convolutional neural
  networks", arXiv 2014, <https://arxiv.org/abs/1404.5997>; Zeiler and Fergus, "Visualizing and
  understanding convolutional networks", ECCV 2014, <https://arxiv.org/abs/1311.2901>
