---
name: PSPNet
aliases: [Pyramid Scene Parsing Network]
authors: [Hengshuang Zhao, Jianping Shi, Xiaojuan Qi, Xiaogang Wang, Jiaya Jia]
organization: [The Chinese University of Hong Kong, SenseTime]
published: 2016-12-04
venue: CVPR 2017
field: vision/segmentation
tags: [cnn, dilated-convolution, pyramid-pooling, scene-parsing, semantic-segmentation, resnet]
parameters:
  PSPNet-50 (ADE20K, 150 classes): 46.8M
sinnd: faithful
---

# PSPNet

PSPNet adds a pyramid pooling module to a dilated ResNet: the last feature map is average-pooled
to 1x1, 2x2, 3x3 and 6x6 bins, projected, upsampled and concatenated, so that every pixel's
prediction sees global and sub-region context. It won the ImageNet scene parsing challenge 2016
and set records on PASCAL VOC 2012 and Cityscapes.

## Purpose and applications

Scene parsing labels every pixel of complex scenes with many classes (150 in ADE20K). Local
features confuse look-alike classes (boat and car), miss inconspicuous small objects and break
large objects into several classes; global context fixes many of these errors. PSPNet is used for
scene parsing, street-scene segmentation and as a strong baseline; its pyramid pooling module
appears in later decoders such as UPerNet.

## Key innovations

- **Pyramid pooling module**: average pooling of the stride-8 map to bins of 1, 2, 3 and 6, a 1x1
  convolution to a quarter of the channels per level, bilinear upsampling and concatenation with
  the map; a hierarchical global prior over sub-regions of the image.
- **Deeply supervised ResNet**: an auxiliary loss after the fourth stage (weight 0.4) eases the
  optimization of deep dilated networks; it is dropped at test time.
- **Dilated ResNet with a deep stem**: the last two stages keep stride 8 with dilations 2 and 4;
  three 3x3 convolutions replace the 7x7 stem.

## Architecture

A ResNet-50 with three 3x3 stem convolutions (64, 64, 128 channels), max pooling, and bottleneck
stages of 3, 4, 6 and 3 blocks gives a 2048-channel map at stride 8 (60x60 for a 473x473 crop);
stage 3 downsamples in its first 1x1 convolution, stages 4 and 5 use dilations 2 and 4. The
pyramid pooling module pools it to 6x6, 3x3, 2x2 and 1x1 (kernels 10, 20, 30, 60), projects each
to 512 channels with BN and ReLU, upsamples bilinearly with aligned corners (Caffe `Interp`) and
concatenates them with the map (4096 channels). A 3x3 convolution to 512 channels with BN, ReLU
and dropout, a 1x1 classifier and an 8x bilinear interpolation give the scores. Reference variant:
`pspnet50_ADE20K_473`.

| Stage | Operation | Output shape |
|---|---|---|
| Input | mean-subtracted BGR crop | `[N, 3, 473, 473]` |
| Deep stem | three 3x3 convolutions, 3x3 max pooling | `[N, 128, 119, 119]` |
| Dilated ResNet-50 | 16 bottlenecks; stride 8, dilations 2 and 4 | `[N, 2048, 60, 60]` |
| Pyramid pooling | bins 6, 3, 2, 1; 1x1 convolutions; upsampling; concatenation | `[N, 4096, 60, 60]` |
| Head | 3x3 convolution, dropout, 1x1 classifier | `[N, 150, 60, 60]` |
| Output | bilinear interpolation, softmax | `[N, 150, 473, 473]` |

## Features

- Fixed 473x473 crops (713x713 for Cityscapes); larger images are evaluated with sliding windows,
  flipping and optional multi-scale averaging.
- Released Caffe models: PSPNet-50 on ADE20K, PSPNet-101 on PASCAL VOC 2012 and Cityscapes; the
  PyTorch `semseg` repository retrains them.
- Dilated stride-8 features make it memory- and compute-heavy at high resolution.

## Compute and data

- **Training data:** ADE20K (20K training, 2K validation, 3K test images, 150 classes),
  PASCAL VOC 2012 with augmented data, Cityscapes; ImageNet-pre-trained ResNets.
- **Training cost:** poly learning rate from 0.01 (power 0.9), 150K iterations for ImageNet scene
  parsing, batch 16 across GPUs with synchronized BN.
- **Results:** PSPNet-50 on ADE20K val: 41.68 mIoU and 80.04 pixel accuracy single-scale (released
  model); ResNet-269 with multi-scale testing 44.94 mIoU; ImageNet scene parsing 2016 first place
  with 57.21; PASCAL VOC 2012 test 85.4 mIoU (with MS COCO pre-training); Cityscapes test 80.2.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| PSPNet-101, PSPNet-269 | 2016 | deeper dilated ResNets (23 or more blocks in stage 4) | — |
| DeepLabv3 | 2017 | atrous spatial pyramid pooling with image-level pooling | [DeepLab](deeplab.md) |
| UPerNet | 2018 | pyramid pooling on the top of an FPN for unified perceptual parsing | — |
| PSANet | 2018 | point-wise spatial attention instead of pooled bins | — |

## Lineage

- **Predecessors:** [FCN](fcn.md), [ResNet](resnet.md), [DeepLab](deeplab.md) (dilated
  convolutions), ParseNet (global pooling), SPPNet (spatial pyramid pooling).
- **Successors:** [DeepLab](deeplab.md) v3 (image-level pooling in ASPP), UPerNet, PSANet.

## Strengths and weaknesses

### Strengths

- Global and sub-region context at little cost: pyramid pooling adds 4.4 mIoU over the dilated
  ResNet-50 baseline on ADE20K (37.23 to 41.68 with auxiliary loss).
- Simple, modular head on any dilated backbone.
- State of the art in 2016 on ADE20K, VOC 2012 and Cityscapes.

### Weaknesses

- Stride-8 dilated features are expensive in memory and compute.
- Fixed bin sizes tie the module to the crop size (kernels of 10 to 60 at 473x473).
- Coarse boundaries: the scores are upsampled 8x without a decoder for fine detail.

## SiNND

```sinnd
import std.nn

layer ConvBN(x: [N, C, H, W]; out: int, kernel: int, stride: int = 1, pad: int = 0,
             dilation: int = 1)
    -> (y) {
    """Convolution without bias and batch normalization."""
    y = Conv(x; out, kernel, stride, pad, dilation, use_bias=false)
    y = BatchNorm(y)
}

layer Stage(x: [N, C, H, W]; out: int, blocks: int, stride: int = 1, dilation: int = 1) -> (y) {
    """
    ResNet stage of bottlenecks; the stride sits in the first 1x1 convolution, and dilated 3x3
    convolutions keep stages 4 and 5 at stride 8. The first block has a projection shortcut.
    """
    y = x
    for i in 0:blocks {
        let s = ifelse(i == 0, stride, 1)
        b = ReLU(ConvBN(y, out=out / 4, kernel=1, stride=s))
        b = ReLU(ConvBN(b; out=out / 4, kernel=3, pad=dilation, dilation))
        b = ConvBN(b; out, kernel=1)
        if i == 0 {
            y = ReLU(ConvBN(y; out, kernel=1, stride=s) + b)
        } else {
            y = ReLU(y + b)
        }
    }
}

layer PyramidPooling(x: [N, C, H, W]; bins: (int...)) -> (y) {
    """
    Pyramid pooling module: average pooling to `b`x`b` bins, a 1x1 convolution to C/4 channels
    with BN and ReLU, bilinear upsampling back to HxW, concatenated with `x`.
    """
    branches = for b in bins {
        p = AvgPool(x, kernel=(H / b, W / b))
        p = ReLU(ConvBN(p, out=C / len(bins), kernel=1))
        yield Resize(p, size=(H, W), mode=:linear, coordinates=:align_corners)
    }
    y = Concat(x, branches..., axis=1)
}

model PSPNet(img: [N, 3, 473, 473]; classes: int = 150)
    -> (prob: [N, classes, 473, 473], labels: [N, 473, 473]) {
    """
    PSPNet-50 on ADE20K (`pspnet50_ADE20K_473.prototxt`): a dilated ResNet-50 with a deep stem
    gives stride-8 features, the pyramid pooling module adds global context of bins 6, 3, 2 and 1,
    and a 3x3 convolution and a classifier score every pixel; the scores are upsampled 8x.
    `img` is a mean-subtracted BGR crop.
    """
    x = ReLU(ConvBN(img, out=64, kernel=3, stride=2, pad=1))                 # [N, 64, 237, 237]
    x = ReLU(ConvBN(x, out=64, kernel=3, pad=1))
    x = ReLU(ConvBN(x, out=128, kernel=3, pad=1))
    x = MaxPool(x, kernel=3, stride=2, pad=:same, ceil=true)                   # [N, 128, 119, 119]
    x = Stage(x, out=256, blocks=3)
    x = Stage(x, out=512, blocks=4, stride=2)                                # [N, 512, 60, 60]
    x = Stage(x, out=1024, blocks=6, dilation=2)
    x = Stage(x, out=2048, blocks=3, dilation=4)                             # [N, 2048, 60, 60]
    x = PyramidPooling(x, bins=(6, 3, 2, 1))                                 # [N, 4096, 60, 60]
    x = Dropout(ReLU(ConvBN(x, out=512, kernel=3, pad=1)), p=0.1)
    score = Conv(x, out=classes, kernel=1)
    # Caffe Interp with zoom factor 8: (60 - 1) * 8 + 1 = 473
    score = Resize(score, size=(473, 473), mode=:linear, coordinates=:align_corners)
    prob = Softmax(score, axis=1)
    labels = ArgMax(score, axis=1)
}
```

- **Fidelity:** faithful: `pspnet50_ADE20K_473.prototxt` of the official release: 46,782,550
  parameters (plus 58,624 BN statistics). The convolutions have no biases except the classifier;
  the Caffe pooling of the stem rounds up; `Interp` upsamples with aligned corners, to 60x60 in
  the pyramid and with zoom factor 8 at the end ((60 - 1) * 8 + 1 = 473). With scaled random
  weights, the ONNX export gives the probabilities of a PyTorch interpreter of the prototxt within
  1.5e-8 and the same labels for every pixel (the released weights are on Google Drive only).
  Dropout is identity at test time. Left out: the auxiliary branch, the evaluation code
  (`scale_process`: padding with the mean, sliding windows, flip averaging, multi-scale testing)
  and training.
- **Std ops:** `Conv`, `BatchNorm`, `ReLU`, `MaxPool` (`ceil`), `AvgPool`, `Resize`
  (`:linear`, `coordinates=:align_corners`), `Concat`, `Dropout`, `Softmax`, `ArgMax`.
- **Local layers:** `ConvBN`, `Stage` (dilated bottleneck stage), `PyramidPooling`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Hengshuang Zhao, Jianping Shi, Xiaojuan Qi, Xiaogang Wang, Jiaya Jia, "Pyramid scene
  parsing network", CVPR 2017. <https://arxiv.org/abs/1612.01105>
- **Code:** <https://github.com/hszhao/PSPNet> (`evaluation/prototxt/pspnet50_ADE20K_473.prototxt`)
- **Reference implementation:** <https://github.com/hszhao/semseg> (PyTorch)
- **Further reading:** Liang-Chieh Chen et al., "Rethinking atrous convolution for semantic image
  segmentation", 2017, <https://arxiv.org/abs/1706.05587>; Tete Xiao et al., "Unified perceptual
  parsing for scene understanding", ECCV 2018, <https://arxiv.org/abs/1807.10221>; Wei Liu, Andrew
  Rabinovich, Alexander C. Berg, "ParseNet: looking wider to see better", 2015,
  <https://arxiv.org/abs/1506.04579>
