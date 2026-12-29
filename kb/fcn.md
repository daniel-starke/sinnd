---
name: Fully Convolutional Network
aliases: [FCN, FCN-8s, FCN-16s, FCN-32s]
authors: [Jonathan Long, Evan Shelhamer, Trevor Darrell]
organization: [UC Berkeley]
published: 2014-11-14
venue: CVPR 2015
field: vision/segmentation
tags: [cnn, fully-convolutional, semantic-segmentation, skip-connections, transposed-convolution]
parameters:
  FCN-8s VGG-16 (at-once, Caffe): 134.5M
sinnd: faithful
---

# Fully Convolutional Network

A fully convolutional network turns an image classifier into a dense predictor: its fully
connected layers become convolutions, in-network transposed convolutions upsample the coarse
class scores to the input size, and skip connections add finer layers. FCN-8s was the first
network trained end to end, pixels to pixels, that beat earlier semantic segmentation systems and
set the template of almost every later segmentation network.

## Purpose and applications

Semantic segmentation assigns a class to every pixel. Before FCN, segmentation pipelines combined
region proposals, superpixels, patchwise classification and random fields. FCN predicts all
pixels of an image of any size in one forward pass and fine-tunes ImageNet classifiers for the
task. It is used for scene parsing, road and medical segmentation and as the baseline of most
segmentation work; its "FCN head" (convolutions on backbone features, then upsampling) is part of
many later models.

## Key innovations

- **Convolutionalized classifiers**: the fully connected layers of VGG-16 become a 7x7 and two
  1x1 convolutions, so the network takes inputs of any size and outputs a coarse map of class
  scores (stride 32) in one pass instead of one classification per patch.
- **In-network upsampling**: transposed convolutions ("deconvolution"), initialized to bilinear
  interpolation, upsample the scores inside the network, so the loss is per pixel and training is
  end to end.
- **Skip architecture**: scores from pool4 (stride 16) and pool3 (stride 8) are fused with the
  upsampled coarse scores (FCN-16s, FCN-8s), combining deep semantics with fine localization.
- **Whole-image training**: every image is one large minibatch of overlapping patches; the paper
  shows that patch sampling brings no gain.

## Architecture

FCN-8s builds on VGG-16. The first convolution pads by 100 pixels so that the score map covers
the whole input for any size; pooling layers of Caffe round up. fc6 (7x7, 4096) and fc7 (1x1,
4096) end in `score_fr`, 21 class scores at stride 32. A 2x transposed convolution upsamples them
and adds the scores of pool4 (a 1x1 convolution), cropped to align; the sum is upsampled 2x again
and added to the scores of pool3; a final 8x transposed convolution and a crop give scores of the
input size. The at-once variant trains all streams together and scales the pool4 and pool3
features by fixed factors 0.01 and 0.0001 before scoring; all its transposed convolutions keep
their bilinear weights. Reference variant: `voc-fcn8s-atonce` on a 500x500 image.

| Stage | Operation | Output shape |
|---|---|---|
| Input | mean-subtracted BGR image | `[N, 3, 500, 500]` |
| VGG-16 | 13 convolutions (first padded by 100), 5 poolings | pool3 `[N, 256, 88, 88]`, pool4 `[N, 512, 44, 44]`, pool5 `[N, 512, 22, 22]` |
| fc6, fc7 | 7x7 and 1x1 convolutions, ReLU, dropout | `[N, 4096, 16, 16]` |
| score_fr | 1x1 convolution | `[N, 21, 16, 16]` |
| Fuse pool4 | 2x transposed convolution + cropped pool4 scores | `[N, 21, 34, 34]` |
| Fuse pool3 | 2x transposed convolution + cropped pool3 scores | `[N, 21, 70, 70]` |
| Output | 8x transposed convolution, crop at offset 31 | `[N, 21, 500, 500]` |

## Features

- Inputs of any size (the reference block fixes 500x500, the largest PASCAL VOC image side); one
  forward pass per image, about 100 ms for a 500x500 image on a Titan X (PAMI version).
- Variants by output stride: FCN-32s (no skips), FCN-16s (pool4), FCN-8s (pool3 and pool4),
  trained in stages or at once.
- Released Caffe models for PASCAL VOC, PASCAL-Context, NYUDv2 and SIFT Flow; torchvision has
  `fcn_resnet50` and `fcn_resnet101` (dilated ResNet with a simple head, not the skip design).

## Compute and data

- **Training data:** PASCAL VOC 2011 train with the extra labels of Hariharan et al. (SBD, 8,498
  training images), ImageNet-pre-trained VGG-16.
- **Training cost:** staged training takes 36 hours on a single GPU; at-once training reaches
  comparable accuracy in half the time (PAMI version).
- **Results:** FCN-8s: 62.2 mean IU on PASCAL VOC 2012 test at 175 ms per image (CVPR); 67.2 mean
  IU in the PAMI version. On a subset of VOC 2011 segval: FCN-32s 63.6, FCN-16s 65.0, FCN-8s
  at-once 65.4, FCN-8s staged 65.5 mean IU.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| FCN-32s, FCN-16s | 2014 | no skips, or only the pool4 skip | — |
| FCN-AlexNet, FCN-GoogLeNet | 2014 | other convolutionalized classifiers | — |
| DeepLab | 2014 | dilated convolutions keep stride 8, fully connected CRF | [DeepLab](deeplab.md) |
| DeconvNet | 2015 | mirrored deconvolution network with unpooling | — |
| ParseNet | 2015 | global average pooled context added to every position | — |
| torchvision `fcn_resnet50` | 2019 | dilated ResNet-50 backbone, 3x3 head, bilinear upsampling | — |

## Lineage

- **Predecessors:** [VGG](vgg.md), [AlexNet](alexnet.md), OverFeat (convolutional sliding
  windows), hypercolumns.
- **Successors:** [U-Net](u-net.md), [SegNet](segnet.md), [DeepLab](deeplab.md),
  [PSPNet](pspnet.md), [Mask R-CNN](mask-r-cnn.md) (FCN mask head), [FPN](fpn.md).

## Strengths and weaknesses

### Strengths

- Simple and general: any classifier becomes a segmenter, trained end to end with a per-pixel
  loss.
- Fast: one pass for the whole image instead of one per region: 175 ms per image against 50 s for
  SDS, with 62.2 against 51.6 mean IU on VOC 2012 test.
- Skips recover detail at little cost: FCN-8s gains about 2 mean IU over FCN-32s.

### Weaknesses

- Coarse: even at stride 8 thin structures and boundaries are blurred; later work adds dilated
  convolutions ([DeepLab](deeplab.md)), decoders ([U-Net](u-net.md)) or CRFs.
- Little global context: the receptive field of fc6 misses scene-level cues that
  [PSPNet](pspnet.md) adds with pyramid pooling.
- Heavy: the convolutionalized fc6 alone holds 103M of the 134.5M parameters.

## SiNND

```sinnd
import std.nn

layer VGGStage(x: [N, C, H, W]; out: int, convs: int, first_pad: int = 1) -> (y) {
    """
    3x3 convolutions with ReLU and 2x2 max pooling of VGG-16; Caffe pools round up (`ceil`).
    """
    for i in 0:convs {
        x = ReLU(Conv(x; out, kernel=3, pad=ifelse(i == 0, first_pad, 1)))
    }
    y = MaxPool(x, kernel=2, ceil=true)
}

layer ScoreSkip(x: [N, C, H, W]; classes: int) -> (y: [N, classes, H, W]) {
    """
    Score of a pooling layer for a skip: a Caffe `Scale` per channel, fixed at 0.01 for pool4 and
    0.0001 for pool3 so that the at-once training starts like the staged one, and a 1x1
    convolution.
    """
    param scale: [C]
    y = Conv(x .* Reshape(scale, [C, 1, 1]), out=classes, kernel=1)
}

model FCN(img: [N, 3, 500, 500]; classes: int = 21)
    -> (score: [N, classes, 500, 500], labels: [N, 500, 500]) {
    """
    FCN-8s at-once on VGG-16 (`voc-fcn8s-atonce`): the classifier as convolutions (fc6 7x7, fc7
    1x1), score maps fused with pool4 and pool3 and upsampled 32x to 8x by deconvolutions.
    `img` is a mean-subtracted BGR image.
    """
    pool1 = VGGStage(img, out=64, convs=2, first_pad=100)                    # [N, 64, 349, 349]
    pool2 = VGGStage(pool1, out=128, convs=2)                                # [N, 128, 175, 175]
    pool3 = VGGStage(pool2, out=256, convs=3)                                # [N, 256, 88, 88]
    pool4 = VGGStage(pool3, out=512, convs=3)                                # [N, 512, 44, 44]
    pool5 = VGGStage(pool4, out=512, convs=3)                                # [N, 512, 22, 22]
    fc6 = Dropout(ReLU(Conv(pool5, out=4096, kernel=7)), p=0.5)            # [N, 4096, 16, 16]
    fc7 = Dropout(ReLU(Conv(fc6, out=4096, kernel=1)), p=0.5)
    score_fr = Conv(fc7, out=classes, kernel=1)
    # deconvolutions start bilinear and stay fixed (learning rate 0); Crop offsets of Caffe
    up2 = ConvTranspose(score_fr, out=classes, kernel=4, stride=2, use_bias=false)
    fuse4 = up2 + ScoreSkip(pool4; classes)[:, :, 5:39, 5:39]       # [N, 21, 34, 34]
    up4 = ConvTranspose(fuse4, out=classes, kernel=4, stride=2, use_bias=false)
    fuse3 = up4 + ScoreSkip(pool3; classes)[:, :, 9:79, 9:79]       # [N, 21, 70, 70]
    up8 = ConvTranspose(fuse3, out=classes, kernel=16, stride=8, use_bias=false)
    score = up8[:, :, 31:531, 31:531]                                        # of [N, 21, 568, 568]
    labels = ArgMax(score, axis=1)
}
```

- **Fidelity:** faithful: `voc-fcn8s-atonce` (`val.prototxt`) for a 500x500 image: 134,490,527
  parameters, including the bilinear transposed-convolution weights and the fixed `Scale` factors,
  which the released model stores but never trains. Caffe pooling rounds up (`ceil`), and the
  `Crop` offsets 5, 9 and 31 are those Caffe derives for this geometry; other input sizes need
  other offsets. With the released weights, the ONNX export gives the scores of a transcription of
  the Caffe network on a COCO val image within 2e-5 and the same labels for every pixel (cat
  pixels as class 8). Dropout is identity at test time. Left out: mean subtraction and training
  (unnormalized softmax loss).
- **Std ops:** `Conv`, `ReLU`, `MaxPool` (`ceil`), `Dropout`, `ConvTranspose`, `Reshape`,
  `ArgMax`.
- **Local layers:** `VGGStage`, `ScoreSkip` (fixed `Scale` and 1x1 score convolution).
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Jonathan Long, Evan Shelhamer, Trevor Darrell, "Fully convolutional networks for
  semantic segmentation", CVPR 2015. <https://arxiv.org/abs/1411.4038>; extended: Evan Shelhamer,
  Jonathan Long, Trevor Darrell, TPAMI 2017, <https://arxiv.org/abs/1605.06211>
- **Code:** <https://github.com/shelhamer/fcn.berkeleyvision.org> (`voc-fcn8s-atonce`)
- **Reference implementation:** torchvision `fcn_resnet50`
  <https://pytorch.org/vision/stable/models/fcn.html>
- **Further reading:** Liang-Chieh Chen et al., "Semantic image segmentation with deep
  convolutional nets and fully connected CRFs", ICLR 2015, <https://arxiv.org/abs/1412.7062>;
  Hyeonwoo Noh, Seunghoon Hong, Bohyung Han, "Learning deconvolution network for semantic
  segmentation", ICCV 2015, <https://arxiv.org/abs/1505.04366>
