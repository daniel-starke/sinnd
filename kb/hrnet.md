---
name: HRNet
aliases: [High-Resolution Network, HRNetV1, HRNetV2, HRNetV2p]
authors: [Ke Sun, Bin Xiao, Dong Liu, Jingdong Wang]
organization: [University of Science and Technology of China, Microsoft Research Asia]
published: 2019-02-25
venue: CVPR 2019
field: vision/segmentation
fields: [vision/dense, vision/detection, vision/classification]
tags: [cnn, multi-resolution, high-resolution, semantic-segmentation, pose-estimation, resnet]
parameters:
  HRNetV2-W48 (Cityscapes, 19 classes): 65.9M
  HRNetV1-W32 (COCO pose): 28.5M
  HRNetV1-W48 (COCO pose): 63.6M
compute:
  HRNetV2-W48: 696.2 GFLOPs @ 1024x2048
  HRNetV1-W32: 7.10 GFLOPs @ 256x192
license: MIT
sinnd: faithful
---

# HRNet

The High-Resolution Network keeps a high-resolution stream through the whole network and adds
lower-resolution streams in parallel, exchanging information between all of them over and over,
instead of encoding to a low resolution and decoding back. It set the state of the art in human
pose estimation (2019) and, as HRNetV2, became a standard backbone for semantic segmentation,
detection and facial landmarks.

## Purpose and applications

Position-sensitive tasks (keypoints, per-pixel labels, small objects) need representations that
are both semantically strong and spatially precise. Classification-style backbones (ResNet, VGG)
reduce the resolution in series and recover it with an upsampling path, which loses detail.
HRNet was built for human pose estimation (HRNetV1, keypoint heatmaps from the high-resolution
stream) and extended to semantic segmentation (HRNetV2, all streams concatenated) and object
detection (HRNetV2p, a feature pyramid from HRNetV2). It is used in pose estimation, street-scene
and medical segmentation, face alignment and as the base of HRNet + OCR.

## Key innovations

- **Parallel multi-resolution streams**: a stride-4 stream kept from start to end; each stage adds a
  stream of half the resolution and twice the width (C, 2C, 4C, 8C channels).
- **Repeated multi-resolution fusion**: every high-resolution module ends with an exchange unit in
  which each output stream sums all input streams, upsampled (1x1 convolution and bilinear
  upsampling) or downsampled (strided 3x3 convolutions) to its resolution.
- **HRNetV2 head**: the low-resolution streams are upsampled and concatenated with the
  high-resolution one (15C channels) and mixed by a 1x1 convolution, so the output uses all
  resolutions; HRNetV2p downsamples this map into a feature pyramid for detection.

## Architecture

Reference variant: HRNetV2-W48 for Cityscapes (`seg_hrnet_w48`). Two strided 3x3 convolutions
bring the image to stride 4 (64 channels). Stage 1 is four ResNet bottlenecks (256 channels).
Transitions create streams of 48 and 96 channels for stage 2 (one module), add a 192-channel
stream for stage 3 (four modules) and a 384-channel stream for stage 4 (three modules). Each
module applies four basic residual blocks per stream and fuses all streams. The head upsamples the
three lower streams to stride 4, concatenates the 720 channels, applies a 1x1 convolution with BN
and ReLU and a 1x1 classifier; the scores are upsampled bilinearly to the input.

| Stage | Operation | Output shape |
|---|---|---|
| Input | normalized RGB image | `[N, 3, 1024, 2048]` |
| Stem | two strided 3x3 convolutions | `[N, 64, 256, 512]` |
| Stage 1 | four bottlenecks | `[N, 256, 256, 512]` |
| Stage 2 | 1 module, streams 48/96 | strides 4, 8 |
| Stage 3 | 4 modules, streams 48/96/192 | strides 4, 8, 16 |
| Stage 4 | 3 modules, streams 48/96/192/384 | `[N, 48, 256, 512]` ... `[N, 384, 32, 64]` |
| Head | upsample, concatenate, 1x1 convolutions | `[N, 19, 256, 512]` |
| Output | 4x bilinear upsampling, softmax | `[N, 19, 1024, 2048]` |

## Features

- Width `W` (18, 32, 40, 48, 64) names the variant; stage depths stay fixed. Small variants
  (HRNetV2-W18-Small-v1 and v2) target real-time segmentation.
- Released checkpoints: ImageNet classifiers, COCO and MPII pose models (V1), Cityscapes,
  PASCAL-Context and LIP segmentation models (V2), detection backbones (V2p) in mmdetection.
- Cityscapes evaluation runs the full 1024x2048 image; multi-scale and flipped testing are optional.

## Compute and data

- **Training data:** ImageNet-1k pre-training; Cityscapes (2,975 fine training images, 19
  classes) with random 512x1024 crops, scaling [0.5, 2] and flipping; COCO train2017 (57K
  images, 150K persons) for pose.
- **Training cost:** Cityscapes: SGD with learning rate 0.01, poly decay, weight decay 0.0005,
  120K iterations with batch 12 on 4 GPUs with synchronized BN.
- **Results:** HRNetV2-W48 Cityscapes val 81.1 mIoU single scale (released model 80.9, 81.2 with
  OHEM); test 80.5 (train set) and 81.5 (train+val) with multi-scale and flip. HRNetV1-W32 COCO val
  74.4 AP at 256x192; HRNetV1-W48 COCO test-dev 75.5 AP at 384x288 (77.0 with extra data).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| HRNetV1 | 2019 | pose estimation: heatmaps from the high-resolution stream only | — |
| HRNetV2p | 2019 | feature pyramid from the HRNetV2 map for Faster/Mask R-CNN | — |
| HRNet classification | 2019 | streams merged by strided bottlenecks into a 2048-d ImageNet head | — |
| HRNet + OCR | 2019 | object-contextual representations on HRNetV2-W48 | — |
| HigherHRNet | 2019 | bottom-up pose with a deconvolution to stride 2 | — |
| Lite-HRNet | 2021 | shuffle blocks and conditional channel weighting | — |

## Lineage

- **Predecessors:** [ResNet](resnet.md), convolutional neural fabrics and interlinked CNNs
  (parallel multi-resolution streams), stacked hourglass and SimpleBaseline (pose),
  [U-Net](u-net.md) (encoder-decoder alternative).
- **Successors:** HigherHRNet, Lite-HRNet, HRFormer, HRNet + OCR; competing segmentation designs
  [DeepLab](deeplab.md), [SegFormer](segformer.md).

## Strengths and weaknesses

### Strengths

- Spatially precise outputs without a separate decoder; strong at small objects and keypoints.
- One backbone for pose, segmentation and detection, at lower cost than dilated ResNets (696.2
  GFLOPs against 1778.7 for PSPNet at 1024x2048, with higher mIoU).
- Plain convolutions and residual blocks: easy to deploy and quantize.

### Weaknesses

- Many parallel branches and fusions: memory traffic and latency are high relative to the FLOPs.
- The stride-4 stream at 48 or more channels dominates memory at high resolution.
- Local convolutional context; contextual heads (OCR) or transformers add accuracy.

## SiNND

```sinnd
import std.nn

layer ConvBN(x: [N, C, H, W]; out: int, kernel: int = 1, stride: int = 1, pad: int = 0)
    -> (y) {
    """Convolution without bias and batch normalization."""
    y = BatchNorm(Conv(x; out, kernel, stride, pad, use_bias=false))
}

layer Bottleneck(x: [N, C, H, W]; width: int) -> (y: [N, 4 * width, H, W]) {
    """Bottleneck residual block (1x1, 3x3, 1x1); a 1x1 projection when the depth changes."""
    b = ReLU(ConvBN(x, out=width))
    b = ReLU(ConvBN(b, out=width, kernel=3, pad=1))
    b = ConvBN(b, out=4 * width)
    skip = x
    if C != 4 * width {
        skip = ConvBN(x, out=4 * width)
    }
    y = ReLU(b + skip)
}

layer BasicBlock(x: [N, C, H, W]) -> (y: [N, C, H, W]) {
    """Basic residual block of two 3x3 convolutions."""
    b = ReLU(ConvBN(x, out=C, kernel=3, pad=1))
    y = ReLU(ConvBN(b, out=C, kernel=3, pad=1) + x)
}

layer Exchange(x: [N, C, H, W]; out: int, steps: int, size: (int, int)) -> (y) {
    """
    Carries a branch to the resolution of another one: `steps` > 0 strided 3x3 convolutions (ReLU
    between them, the last one changes the depth to `out`) downsample, `steps` < 0 a 1x1
    convolution and bilinear upsampling to `size`, `steps` = 0 the identity.
    """
    y = x
    if steps < 0 {
        y = Resize(ConvBN(x; out); size, mode=:linear)
    } else if steps > 0 {
        for k in 0:steps - 1 {
            y = ReLU(ConvBN(y, out=C, kernel=3, stride=2, pad=1))
        }
        y = ConvBN(y; out, kernel=3, stride=2, pad=1)
    }
}

layer Fuse(xs...; target: int) -> (y) {
    """
    Multi-resolution fusion: the sum of all branches carried to the resolution and depth of
    branch `target`, then a ReLU.
    """
    let C = size(xs[target], 1)
    let size_of_target = (size(xs[target], 2), size(xs[target], 3))
    terms = for j in 0:len(xs) {
        yield Exchange(xs[j], out=C, steps=target - j, size=size_of_target)
    }
    y = terms[0]
    for j in 1:len(terms) {
        y = y + terms[j]
    }
    y = ReLU(y)
}

layer Branch(x: [N, C, H, W]; blocks: int = 4) -> (y: [N, C, H, W]) {
    """Branch of a high-resolution module: four basic blocks at one resolution."""
    y = x
    for b in 0:blocks {
        y = BasicBlock(y)
    }
}

model HRNet(img: [N, 3, 1024, 2048]; classes: int = 19)
    -> (prob: [N, classes, 1024, 2048], labels: [N, 1024, 2048]) {
    """
    HRNetV2-W48 for Cityscapes (`seg_hrnet_w48`): a stride-4 stem and four stages that keep the
    high-resolution branch and add a branch of half the resolution and twice the width (48, 96,
    192, 384 channels) per stage; 1, 4 and 3 high-resolution modules exchange information across
    all branches. The HRNetV2 head upsamples and concatenates all four branches. `img` is a
    normalized RGB image (ImageNet mean and standard deviation).
    """
    x = ReLU(ConvBN(img, out=64, kernel=3, stride=2, pad=1))
    x = ReLU(ConvBN(x, out=64, kernel=3, stride=2, pad=1))                      # [N, 64, 256, 512]
    group "Stage 1" {
        for b in 0:4 {
            x = Bottleneck(x, width=64)                                         # [N, 256, 256, 512]
        }
    }
    group "Stage 2" {
        x0 = ReLU(ConvBN(x, out=48, kernel=3, pad=1))
        x1 = ReLU(ConvBN(x, out=96, kernel=3, stride=2, pad=1))                 # [N, 96, 128, 256]
        bs = for branch in (x0, x1) {
            yield Branch(branch)
        }
        (x0, x1) = for i in 0:2 {
            yield Fuse(bs..., target=i)
        }
    }
    group "Stage 3" {
        x2 = ReLU(ConvBN(x1, out=192, kernel=3, stride=2, pad=1))               # [N, 192, 64, 128]
        for m in 0:4 {
            bs = for branch in (x0, x1, x2) {
                yield Branch(branch)
            }
            (x0, x1, x2) = for i in 0:3 {
                yield Fuse(bs..., target=i)
            }
        }
    }
    group "Stage 4" {
        x3 = ReLU(ConvBN(x2, out=384, kernel=3, stride=2, pad=1))               # [N, 384, 32, 64]
        for m in 0:3 {
            bs = for branch in (x0, x1, x2, x3) {
                yield Branch(branch)
            }
            (x0, x1, x2, x3) = for i in 0:4 {
                yield Fuse(bs..., target=i)
            }
        }
    }
    group "Head" {
        x = Concat(x0, Resize(x1, size=(256, 512), mode=:linear),
                   Resize(x2, size=(256, 512), mode=:linear),
                   Resize(x3, size=(256, 512), mode=:linear), axis=1)          # [N, 720, 256, 512]
        x = ReLU(BatchNorm(Conv(x, out=720, kernel=1)))
        score = Conv(x, out=classes, kernel=1)                                # [N, 19, 256, 512]
    }
    score = Resize(score, size=(1024, 2048), mode=:linear)
    prob = Softmax(score, axis=1)
    labels = ArgMax(score, axis=1)
}
```

- **Fidelity:** faithful: `seg_hrnet.py` of HRNet-Semantic-Segmentation with
  `seg_hrnet_w48_train_512x1024` and the Cityscapes test path (full 1024x2048 image, scores
  upsampled to the input): 65,859,379 parameters (plus 85,536 BN statistics), the 65.8M of the
  model table. All bilinear resizes use half-pixel coordinates (`align_corners=False`, the
  PyTorch 0.4.1 default of `F.upsample`). The released weights are on OneDrive only; with scaled
  random weights, the ONNX export gives the probabilities of an own PyTorch transcription of the
  official code within 2e-5 and the same label for every pixel. Left out: input normalization,
  multi-scale and flipped testing, the label mapping to Cityscapes ids, training.
- **Std ops:** `Conv`, `BatchNorm`, `ReLU`, `Resize` (`:linear`), `Concat`, `Softmax`,
  `ArgMax`.
- **Local layers:** `ConvBN`, `Bottleneck`, `BasicBlock`, `Branch` (four basic blocks),
  `Exchange` (resampling of one stream to another), `Fuse` (exchange unit, variadic input).
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Ke Sun, Bin Xiao, Dong Liu, Jingdong Wang, "Deep high-resolution representation
  learning for human pose estimation", CVPR 2019. <https://arxiv.org/abs/1902.09212>
- **Code:** <https://github.com/HRNet/HRNet-Semantic-Segmentation> (`lib/models/seg_hrnet.py`);
  <https://github.com/leoxiaobin/deep-high-resolution-net.pytorch> (pose)
- **Reference implementation:** HRNet in timm (`hrnet_w48`, classification) and mmsegmentation
  (`fcn_hr48`)
- **Further reading:** Ke Sun et al., "High-resolution representations for labeling pixels and
  regions", 2019, <https://arxiv.org/abs/1904.04514>; Jingdong Wang et al., "Deep high-resolution
  representation learning for visual recognition", TPAMI 2020, <https://arxiv.org/abs/1908.07919>
