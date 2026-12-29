---
name: DeepLab
aliases: [DeepLabv1, DeepLabv2, DeepLabv3, DeepLabv3+, DeepLab-LargeFOV]
authors: [Liang-Chieh Chen, George Papandreou, Iasonas Kokkinos, Kevin Murphy, Alan L. Yuille]
organization: [University of California Los Angeles, Google, CentraleSupélec, INRIA]
published: 2014-12-22
venue: ICLR 2015
field: vision/segmentation
tags: [cnn, atrous-convolution, aspp, depthwise-separable-convolution, encoder-decoder, semantic-segmentation, xception]
parameters:
  DeepLabv3+ Xception-65 (VOC, 21 classes): 41.1M
compute:
  DeepLabv3+ Xception-65, output stride 16: 54.17 GMACs @ 513²
license: Apache-2.0
sinnd: faithful
---

# DeepLab

DeepLab is Google's family of semantic segmentation networks built on atrous (dilated)
convolution: v1 and v2 add a fully connected CRF to a dilated classification network, v2 adds atrous
spatial pyramid pooling (ASPP), v3 drops the CRF and adds image-level pooling to ASPP, and v3+
adds a light decoder and an aligned Xception backbone with atrous separable convolutions. v3+ set
the state of the art on PASCAL VOC 2012 (89.0% mIoU) and Cityscapes (82.1%) in 2018.

## Purpose and applications

Semantic segmentation labels every pixel; classification networks lose the spatial resolution
needed for it by striding and pooling. DeepLab keeps a dense feature map by replacing the last
strides with atrous convolutions and captures objects at several scales with parallel atrous
rates. It is a standard baseline for scene parsing (PASCAL VOC, Cityscapes, ADE20K), a common
segmentation head on new backbones, and the TF and torchvision reference for semantic
segmentation; MobileNet variants run on phones.

## Key innovations

- **Atrous convolution** (v1): filters with holes compute dense features at a chosen output stride
  (ratio of input to feature resolution) without extra parameters, from an ImageNet classifier.
- **Fully connected CRF** (v1, v2): a dense CRF post-processing step sharpens object boundaries.
- **Atrous spatial pyramid pooling** (v2): parallel atrous convolutions with several rates probe the
  feature map at multiple fields of view.
- **Image-level features in ASPP** (v3): global average pooling as an extra ASPP branch, since a
  3x3 filter with a large rate degenerates to a 1x1 filter near the image border.
- **Encoder-decoder with atrous separable convolution** (v3+): a decoder refines the ASPP output
  with stride-4 backbone features; depthwise-separable convolutions in ASPP and decoder and a
  modified aligned Xception (strided separable convolutions instead of max pooling, BN and ReLU
  after every depthwise convolution) cut the cost by 33 to 41%.

## Architecture

Reference variant: DeepLabv3+ with Xception-65 at output stride 16
(`xception65_coco_voc_trainaug`). The input is scaled to [-1, 1]. The entry flow (two 3x3
convolutions and three Xception modules with strided separable convolutions) reaches stride 16;
16 middle-flow modules of three 728-channel separable convolutions add residuals; the exit flow
keeps stride 16 by turning its last stride into atrous rate 2 for the final module (1536, 1536 and
2048 channels). ASPP concatenates image pooling, a 1x1 convolution and three atrous separable
convolutions with rates 6, 12 and 18 (5 x 256 channels) and projects them to 256 channels. The
decoder upsamples the ASPP output 4x (bilinear, aligned corners), concatenates it with a 48-channel
projection of the stride-4 entry-flow feature, refines with two 3x3 separable convolutions and
predicts 21 classes, upsampled 4x to the input.

| Stage | Operation | Output shape |
|---|---|---|
| Input | RGB image padded to 513x513, scaled to [-1, 1] | `[N, 3, 513, 513]` |
| Entry flow | two convolutions, three Xception modules (strided) | `[N, 728, 33, 33]` |
| Middle flow | 16 residual Xception modules | `[N, 728, 33, 33]` |
| Exit flow | Xception module, atrous module (rate 2) | `[N, 2048, 33, 33]` |
| ASPP | image pooling, 1x1, rates 6/12/18; projection | `[N, 256, 33, 33]` |
| Decoder | 4x upsampling, concat with low-level 48 channels, two separable convolutions | `[N, 256, 129, 129]` |
| Output | 1x1 classifier, 4x bilinear upsampling, softmax | `[N, 21, 513, 513]` |

## Features

- Output stride is a test-time choice: 16 for speed, 8 (atrous rates 12, 24, 36) for accuracy;
  multi-scale and flipped inputs improve the result further.
- Released TF checkpoints for PASCAL VOC, Cityscapes and ADE20K with Xception-65, MobileNetV2/V3
  and ResNet backbones; torchvision has DeepLabv3 with ResNet-50/101 and MobileNetV3.
- Fully convolutional: any input size, evaluation pads images to the crop size (513x513 on VOC).

## Compute and data

- **Training data:** PASCAL VOC 2012 with the extra annotations (10,582 trainaug images, 21
  classes), Cityscapes (2,975 fine training images), ADE20K; ImageNet-1k pre-training, optionally
  MS-COCO and JFT-300M.
- **Training cost:** poly learning rate from 0.007, crop size 513x513, BN fine-tuned at output
  stride 16; Xception ImageNet pre-training on 50 GPUs with batch 32 each.
- **Results:** DeepLabv3+ Xception-65 (COCO pre-trained) on VOC val: 82.20% mIoU at output stride
  16 single scale (54.17B multiply-adds), 83.58% at output stride 8 with multi-scale and flip; VOC
  test 87.8% (89.0% with JFT); Cityscapes test 82.1%. Earlier versions on VOC test: v1 71.6%, v2 79.7%, v3 85.7%.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| DeepLabv1 (LargeFOV) | 2014 | VGG-16 with atrous convolutions at stride 8, dense CRF | — |
| DeepLabv2 | 2016 | ResNet-101, ASPP with rates 6/12/18/24 summed, dense CRF | — |
| DeepLabv3 | 2017 | ASPP with image-level features and BN, multi-grid rates, no CRF | — |
| DeepLabv3+ ResNet-101 | 2018 | ResNet-101 backbone, plain 3x3 convolutions in ASPP and decoder | — |
| DeepLabv3+ MobileNetV2/V3 | 2018 | mobile backbones; the VOC models without ASPP rates and decoder | [MobileNet](mobilenet.md) |
| Auto-DeepLab | 2019 | architecture search over the backbone cell and network levels | — |
| Panoptic-DeepLab | 2019 | bottom-up panoptic segmentation: dual ASPP and decoders, instance centers | — |

## Lineage

- **Predecessors:** [FCN](fcn.md), [VGG](vgg.md), [ResNet](resnet.md), [Xception](xception.md),
  [PSPNet](pspnet.md) (image-level context), dense CRF (Krähenbühl and Koltun).
- **Successors:** Auto-DeepLab, Panoptic-DeepLab, MaX-DeepLab, [HRNet](hrnet.md) and
  [SegFormer](segformer.md) as competing segmentation designs.

## Strengths and weaknesses

### Strengths

- Dense features from any classification backbone without new parameters; output stride trades
  accuracy for speed at test time.
- Multi-scale context from ASPP and image pooling; the decoder recovers boundaries (about 5% more
  mIoU in a narrow band around object boundaries than plain bilinear upsampling).
- Well documented, widely reimplemented, strong pre-trained checkpoints.

### Weaknesses

- Atrous convolutions at stride 8 or 16 are memory- and compute-heavy at high resolution.
- Fixed crop and image-pooling size at evaluation; large images need padding or sliding windows.
- Convolutional context is local compared with transformer decoders
  ([Mask2Former](mask2former.md), [SegFormer](segformer.md)).

## SiNND

```sinnd
import std.nn

layer SeparableConv(x: [N, C, H, W]; out: int, stride: int = 1, rate: int = 1,
                    act: bool = false, pre: bool = false, eps: float = 1e-3)
    -> (y) {
    """
    Atrous separable convolution: a 3x3 depthwise convolution with rate `rate` and a 1x1
    pointwise convolution, each without bias and with batch normalization; `act` adds a ReLU
    after both (exit flow, ASPP, decoder), `pre` a ReLU before (entry and middle flow).
    """
    y = x
    if pre {
        y = ReLU(y)
    }
    y = BatchNorm(Conv(y; out=C, kernel=3, stride, pad=rate, dilation=rate, groups=C,
                       use_bias=false);
                  eps)
    if act {
        y = ReLU(y)
    }
    y = BatchNorm(Conv(y; out, kernel=1, use_bias=false); eps)
    if act {
        y = ReLU(y)
    }
}

layer XceptionModule(x: [N, C, H, W]; depths: (int, int, int), shortcut: bool = true,
                     stride: int = 1, rate: int = 1, act: bool = false)
    -> (y, mid) {
    """
    Xception module of the modified aligned Xception: three separable convolutions, the last
    one strided (instead of max pooling), each preceded by a ReLU unless `act` puts the ReLUs
    inside; the shortcut is a strided 1x1 convolution with BN when the depth or stride changes,
    else the identity. `mid` is the second pointwise output (decoder low-level feature).
    """
    r = SeparableConv(x; out=depths[0], rate, act, pre=!act)
    mid = SeparableConv(r; out=depths[1], rate, act, pre=!act)
    r = SeparableConv(mid; out=depths[2], stride, rate, act, pre=!act)
    if !shortcut {
        y = r
    } else if depths[2] != C || stride != 1 {
        y = r + BatchNorm(Conv(x; out=depths[2], kernel=1, stride, use_bias=false),
                          eps=1e-3)
    } else {
        y = r + x
    }
}

layer ConvBNReLU(x: [N, C, H, W]; out: int, kernel: int = 1, stride: int = 1, pad: int = 0,
                 eps: float = 1e-5)
    -> (y) {
    """Convolution without bias, batch normalization and ReLU."""
    y = ReLU(BatchNorm(Conv(x; out, kernel, stride, pad, use_bias=false); eps))
}

layer ASPP(x: [N, C, H, W]; rates: (int...), depth: int = 256) -> (y: [N, depth, H, W]) {
    """
    Atrous spatial pyramid pooling with image-level features: global average pooling, 1x1
    convolution and bilinear upsampling; a 1x1 convolution; atrous separable convolutions at
    `rates`; concatenated and projected by a 1x1 convolution.
    """
    pool = AvgPool(x, kernel=(H, W))
    pool = ConvBNReLU(pool, out=depth)
    pool = Resize(pool, size=(H, W), mode=:linear, coordinates=:align_corners)
    branches = for rate in rates {
        yield SeparableConv(x; out=depth, rate, act=true, eps=1e-5)
    }
    y = Concat(pool, ConvBNReLU(x, out=depth), branches..., axis=1)
    y = Dropout(ConvBNReLU(y, out=depth), p=0.1)
}

model DeepLab(img: [N, 3, 513, 513]; classes: int = 21)
    -> (prob: [N, classes, 513, 513], labels: [N, 513, 513]) {
    """
    DeepLabv3+ with the modified aligned Xception-65 (`xception65_coco_voc_trainaug`): output
    stride 16 with atrous rates 6, 12 and 18, image-level pooling and a decoder at stride 4.
    `img` is an RGB image in [0, 255], padded to 513x513.
    """
    x = img * (2.0 / 255.0) - 1.0
    group "Entry flow" {
        x = ConvBNReLU(x, out=32, kernel=3, stride=2, pad=1, eps=1e-3)    # [N, 32, 257, 257]
        x = ConvBNReLU(x, out=64, kernel=3, pad=1, eps=1e-3)
        (x, _) = XceptionModule(x, depths=(128, 128, 128), stride=2)      # [N, 128, 129, 129]
        (x, low) = XceptionModule(x, depths=(256, 256, 256), stride=2)    # [N, 256, 65, 65]
        (x, _) = XceptionModule(x, depths=(728, 728, 728), stride=2)      # [N, 728, 33, 33]
    }
    group "Middle flow" {
        for i in 0:16 {
            (x, _) = XceptionModule(x, depths=(728, 728, 728))
        }
    }
    group "Exit flow" {
        # output stride 16: the last stride becomes rate 2 for the following convolutions
        (x, _) = XceptionModule(x, depths=(728, 1024, 1024))
        (x, _) = XceptionModule(x, depths=(1536, 1536, 2048), shortcut=false, rate=2, act=true)
    }
    x = ASPP(x, rates=(6, 12, 18))                                        # [N, 256, 33, 33]
    group "Decoder" {
        low = ConvBNReLU(low, out=48)                                     # [N, 48, 129, 129]
        x = Resize(x, size=(129, 129), mode=:linear, coordinates=:align_corners)
        x = Concat(x, low, axis=1)
        x = SeparableConv(x, out=256, act=true, eps=1e-5)
        x = SeparableConv(x, out=256, act=true, eps=1e-5)
    }
    score = Conv(x, out=classes, kernel=1)                              # [N, classes, 129, 129]
    score = Resize(score, size=(513, 513), mode=:linear, coordinates=:align_corners)
    prob = Softmax(score, axis=1)
    labels = ArgMax(score, axis=1)
}
```

- **Fidelity:** faithful: DeepLabv3+ Xception-65 as built by `research/deeplab` for evaluation
  (`model_variant=xception_65`, atrous rates 6/12/18, output stride 16, decoder output stride 4,
  crop 513x513): 41,055,413 parameters (plus 202,800 BN statistics), exactly the 732 tensors of
  the released `xception65_coco_voc_trainaug` checkpoint. Backbone BN epsilon is 1e-3, ASPP and
  decoder 1e-5; TF's explicit symmetric padding of strided convolutions is plain `pad`; all resizes
  use aligned corners. With the released weights, the ONNX export gives the probabilities of an
  own TF transcription of the official code within 9.2e-6 and the same label for every pixel on
  COCO val2017 39769 (cat, sofa, background). Dropout is identity at test time. Left out: resizing
  and padding of the image to 513x513, multi-scale and flipped inference, training.
- **Std ops:** `Conv` (depthwise with `groups`, atrous with `dilation`), `BatchNorm`, `ReLU`,
  `AvgPool`, `Resize` (`:linear`, `coordinates=:align_corners`), `Concat`, `Dropout`, `Softmax`,
  `ArgMax`.
- **Local layers:** `SeparableConv` (atrous separable convolution with BN), `XceptionModule`,
  `ConvBNReLU`, `ASPP`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Liang-Chieh Chen, George Papandreou, Iasonas Kokkinos, Kevin Murphy, Alan L. Yuille,
  "Semantic image segmentation with deep convolutional nets and fully connected CRFs", ICLR 2015.
  <https://arxiv.org/abs/1412.7062>
- **Paper of the block (DeepLabv3+):** Liang-Chieh Chen, Yukun Zhu, George Papandreou, Florian
  Schroff, Hartwig Adam, "Encoder-decoder with atrous separable convolution for semantic image
  segmentation", ECCV 2018. <https://arxiv.org/abs/1802.02611>
- **Code:** <https://github.com/tensorflow/models/tree/master/research/deeplab>
  (`core/xception.py`, `model.py`, `g3doc/model_zoo.md`)
- **Reference implementation:** torchvision `deeplabv3_resnet101`
  (<https://pytorch.org/vision/stable/models/deeplabv3.html>)
- **Further reading:** Liang-Chieh Chen et al., "DeepLab: semantic image segmentation with deep
  convolutional nets, atrous convolution, and fully connected CRFs", TPAMI 2017,
  <https://arxiv.org/abs/1606.00915>; "Rethinking atrous convolution for semantic image
  segmentation", 2017, <https://arxiv.org/abs/1706.05587>
