---
name: GoogLeNet
aliases: [Inception, Inception v1, BN-Inception, Inception v2, Inception v3, Inception v4, Inception-ResNet]
authors: [Christian Szegedy, Wei Liu, Yangqing Jia, Pierre Sermanet, Scott Reed, et al.]
organization: [Google, University of North Carolina at Chapel Hill, University of Michigan]
published: 2014-09-17
venue: CVPR 2015
field: vision/classification
fields: [vision/detection]
tags: [cnn, convolution, inception-module, multi-branch, 1x1-convolution, auxiliary-classifier, local-response-normalization, global-average-pooling]
parameters:
  GoogLeNet (Inception v1): 7.0M
  Inception v3: 23.8M
  Inception v4: 42.7M
  Inception-ResNet-v2: 55.8M
compute:
  GoogLeNet (Inception v1): 1.6 GMACs @ 224²
  Inception v3: 5.7 GMACs @ 299²
  Inception v4: 12.3 GMACs @ 299²
  Inception-ResNet-v2: 13.2 GMACs @ 299²
sinnd: faithful
---

# GoogLeNet

A 22-layer convolutional network built from Inception modules, which run 1x1, 3x3 and 5x5
convolutions and pooling side by side and concatenate the results, with 1x1 reductions keeping
the cost low. It won ILSVRC-2014 classification with 12 times fewer parameters than AlexNet and
started the Inception family (v1 to v4, Inception-ResNet).

## Purpose and applications

Built to increase depth and width of a CNN at a fixed compute budget of about 1.5 billion
multiply-adds, so that it could also run on mobile and embedded hardware. GoogLeNet and its
successors were Google's image classifiers and detection backbones (the GoogLeNet entry also won
ILSVRC-2014 detection, and Inception v2 and Inception-ResNet-v2 were common backbones of
[SSD](ssd.md) and [Faster R-CNN](faster-r-cnn.md) in the TensorFlow Object Detection API).
Inception v3 remains a reference network: the FID and Inception Score of generative image models
are computed from its features.

## Key innovations

- **Inception module**: four parallel branches (1x1 convolution; 1x1 then 3x3; 1x1 then 5x5;
  3x3 max pooling then 1x1 projection) concatenated along the channels, an approximation of a
  sparse local structure by dense building blocks with several receptive field sizes.
- **1x1 reductions**: 1x1 convolutions (from [Network in Network](network-in-network.md)) with
  ReLU in front of the expensive 3x3 and 5x5 convolutions reduce the channels and the cost, so
  the network can grow wide and deep.
- **Auxiliary classifiers**: two small classifiers on the outputs of modules 4a and 4d add their
  loss with weight 0.3 during training to strengthen the gradient of the lower layers; they are
  removed at inference.
- **Global average pooling head**: average pooling over the final 7x7 map replaces the large
  fully connected layers of [AlexNet](alexnet.md) and [VGG](vgg.md); only one linear classifier
  remains.

## Architecture

A stem of conventional layers (7x7 convolution, pooling, LRN, 1x1 and 3x3 convolutions) reduces
the image to 28x28 with 192 channels. Nine Inception modules follow in three groups (3a-3b,
4a-4e, 5a-5b), separated by 3x3 max pooling with stride 2. All convolutions use ReLU, and every
pooling layer rounds its output size up (Caffe). Global average pooling, dropout (40%) and a
linear layer classify. Reference variant: GoogLeNet of the paper.

| Stage | Operation | Output shape |
|---|---|---|
| Input | RGB image, mean subtracted | `[N, 3, 224, 224]` |
| Stem | conv 7x7/2, max pool, LRN, conv 1x1, conv 3x3, LRN, max pool | `[N, 192, 28, 28]` |
| Inception 3 | modules 3a, 3b, max pool | `[N, 480, 14, 14]` |
| Inception 4 | modules 4a to 4e, max pool | `[N, 832, 7, 7]` |
| Inception 5 | modules 5a, 5b | `[N, 1024, 7, 7]` |
| Head | global average pooling, dropout 0.4 | `[N, 1024]` |
| Output | linear (softmax) | `[N, classes]` |

## Features

- 224x224 RGB input (GoogLeNet, BN-Inception), 299x299 from Inception v3 on.
- Low cost per accuracy for its time: 1.6 GMACs against 15.5 GMACs for [VGG-16](vgg.md) at a
  similar error.
- Pre-trained weights: Caffe `bvlc_googlenet`, torchvision `googlenet` (with batch normalization)
  and `inception_v3`, TensorFlow-Slim and Keras (Inception v3, Inception-ResNet-v2), timm
  (Inception v3, v4, Inception-ResNet-v2).

## Compute and data

- **Training data:** ILSVRC-2012, 1.2 million training images in 1000 classes; GoogLeNet used no
  external data.
- **Training cost:** GoogLeNet: asynchronous SGD with momentum 0.9 on Google's DistBelief cluster
  (CPU based), learning rate lowered by 4% every 8 epochs, Polyak averaging; the authors estimate a
  week on a few high-end GPUs.
- **Results:** GoogLeNet: ensemble of 7 networks with 144 crops 6.67% top-5 test error
  (ILSVRC-2014 winner); one network with one crop 10.07% top-5 validation error; Caffe
  `bvlc_googlenet` 68.7% top-1. Inception v3: 21.2% top-1 and 5.6% top-5 error (single crop).
  Inception v4: 20.0% and 5.0%; Inception-ResNet-v2: 19.9% and 4.9%; ensemble of three
  Inception-ResNet-v2 and one Inception v4: 3.08% top-5 test error.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| GoogLeNet with auxiliary classifiers | 2014 | Training graph: average pool 5x5/3, conv 1x1-128, FC-1024, dropout 0.7 and FC-1000 on modules 4a and 4d | — |
| BN-Inception (Inception v2) | 2015 | Batch normalization after every convolution, the 5x5 branch as two 3x3, no LRN | — |
| Inception v3 | 2015 | Factorized convolutions (3x3 stacks, 1x7 and 7x1), grid reduction by parallel stride-2 branches, label smoothing, 299x299 input | — |
| Inception v4 | 2016 | Deeper, uniform modules (Inception-A/B/C) with a reworked stem | — |
| Inception-ResNet-v1/v2 | 2016 | Inception modules with a 1x1 linear expansion as residual branches of [ResNet](resnet.md)-style blocks | — |
| Xception | 2016 | Inception modules taken to the limit: depthwise separable convolutions with residual connections | [Xception](xception.md) |
| torchvision `googlenet` | 2017 | Batch normalization; the "5x5" branch uses a 3x3 kernel, carried over from the TensorFlow model it was ported from (torchvision issue 906) | — |
| InceptionTime | 2019 | One-dimensional modules with filters of 10, 20 and 40 steps, for classes of time series | [InceptionTime](inceptiontime.md) |

## Lineage

- **Predecessors:** [Network in Network](network-in-network.md) (1x1 convolutions, global
  average pooling), [AlexNet](alexnet.md), Arora et al. (2013, sparse network construction),
  [LeNet-5](lenet.md).
- **Successors:** [Xception](xception.md), [ResNeXt](resnext.md) (split-transform-merge with
  identical paths), [SqueezeNet](squeezenet.md), [MobileNet](mobilenet.md),
  [ResNet](resnet.md) (same period, combined in Inception-ResNet).

## Strengths and weaknesses

### Strengths

- High accuracy per parameter and per multiply-add for its time; 7M parameters against 61M of
  [AlexNet](alexnet.md) and 138M of [VGG-16](vgg.md).
- Multi-scale features within each module.
- The ideas of factorized and asymmetric convolutions, batch normalization and label smoothing
  from the Inception line became standard.

### Weaknesses

- Hand-tuned, irregular widths per module; hard to scale or adapt (compare the uniform templates
  of [VGG](vgg.md), [ResNet](resnet.md) and [ResNeXt](resnext.md)).
- Many small branches and concatenations run slower on GPUs than their operation count suggests.
- Training without batch normalization needed auxiliary classifiers; later versions grew complex.

## SiNND

```sinnd
import std.nn

layer Inception(x: [N, C, H, W]; c1: int, r3: int, c3: int, r5: int, c5: int, proj: int)
    -> (y: [N, c1 + c3 + c5 + proj, H, W]) {
    """Inception module: 1x1, 3x3 and 5x5 convolutions and pooling in parallel, concatenated."""
    b1 = ReLU(Conv(x, out=c1, kernel=1))
    b3 = ReLU(Conv(ReLU(Conv(x, out=r3, kernel=1)), out=c3, kernel=3, pad=:same))
    b5 = ReLU(Conv(ReLU(Conv(x, out=r5, kernel=1)), out=c5, kernel=5, pad=:same))
    bp = ReLU(Conv(MaxPool(x, kernel=3, stride=1, pad=:same), out=proj, kernel=1))
    y = Concat(b1, b3, b5, bp, axis=1)
}

model GoogLeNet(img: [N, 3, 224, 224]; classes: int = 1000) -> (logits: [N, classes]) {
    """GoogLeNet (Inception v1) of the paper, without the auxiliary classifiers."""
    @collapsed group "Stem" {
        x = ReLU(Conv(img, out=64, kernel=7, stride=2, pad=:same))      # [N, 64, 112, 112]
        x = MaxPool(x, kernel=3, stride=2, ceil=true)                 # [N, 64, 56, 56]
        x = LocalResponseNorm(x, size=5)
        x = ReLU(Conv(x, out=64, kernel=1))
        x = ReLU(Conv(x, out=192, kernel=3, pad=:same))                   # [N, 192, 56, 56]
        x = LocalResponseNorm(x, size=5)
        x = MaxPool(x, kernel=3, stride=2, ceil=true)                 # [N, 192, 28, 28]
    }
    x = Inception(x, c1=64, r3=96, c3=128, r5=16, c5=32, proj=32)       # 3a: [N, 256, 28, 28]
    x = Inception(x, c1=128, r3=128, c3=192, r5=32, c5=96, proj=64)     # 3b: [N, 480, 28, 28]
    x = MaxPool(x, kernel=3, stride=2, ceil=true)                     # [N, 480, 14, 14]
    x = Inception(x, c1=192, r3=96, c3=208, r5=16, c5=48, proj=64)      # 4a: [N, 512, 14, 14]
    x = Inception(x, c1=160, r3=112, c3=224, r5=24, c5=64, proj=64)     # 4b
    x = Inception(x, c1=128, r3=128, c3=256, r5=24, c5=64, proj=64)     # 4c
    x = Inception(x, c1=112, r3=144, c3=288, r5=32, c5=64, proj=64)     # 4d: [N, 528, 14, 14]
    x = Inception(x, c1=256, r3=160, c3=320, r5=32, c5=128, proj=128)   # 4e: [N, 832, 14, 14]
    x = MaxPool(x, kernel=3, stride=2, ceil=true)                     # [N, 832, 7, 7]
    x = Inception(x, c1=256, r3=160, c3=320, r5=32, c5=128, proj=128)   # 5a: [N, 832, 7, 7]
    x = Inception(x, c1=384, r3=192, c3=384, r5=48, c5=128, proj=128)   # 5b: [N, 1024, 7, 7]
    x = Dropout(GlobalAvgPool(x), p=0.4)                              # [N, 1024]
    logits = Linear(x, out=classes)
}
```

- **Fidelity:** faithful: the inference network of the paper (Table 1) as in Caffe's
  `bvlc_googlenet`, with ceil-mode pooling and Caffe's LRN (`k = 1`, `α = 1e-4` divided by the
  size, which is the ONNX convention); 6,998,552 parameters. The two auxiliary classifiers
  (training only) are left out. Inception v2 to v4 and Inception-ResNet are not covered.
- **Std ops:** `Conv`, `ReLU`, `MaxPool`, `LocalResponseNorm`, `Concat`, `GlobalAvgPool`,
  `Dropout`, `Linear`.
- **Local layers:** `Inception`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Christian Szegedy, Wei Liu, Yangqing Jia, Pierre Sermanet, Scott Reed, Dragomir
  Anguelov, Dumitru Erhan, Vincent Vanhoucke, Andrew Rabinovich, "Going deeper with
  convolutions", CVPR 2015. <https://arxiv.org/abs/1409.4842>
- **Code:** no official code; Caffe reference model `bvlc_googlenet`
  <https://github.com/BVLC/caffe/tree/master/models/bvlc_googlenet>
- **Reference implementation:** torchvision `googlenet` and `inception_v3`
  <https://pytorch.org/vision/stable/models/googlenet.html>
- **Further reading:** Ioffe and Szegedy, "Batch normalization: accelerating deep network training
  by reducing internal covariate shift", ICML 2015, <https://arxiv.org/abs/1502.03167>; Szegedy et
  al., "Rethinking the Inception architecture for computer vision", CVPR 2016,
  <https://arxiv.org/abs/1512.00567>; Szegedy et al., "Inception-v4, Inception-ResNet and the impact
  of residual connections on learning", AAAI 2017, <https://arxiv.org/abs/1602.07261>
