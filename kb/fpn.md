---
name: Feature Pyramid Network
aliases: [FPN]
authors: [Tsung-Yi Lin, Piotr Dollár, Ross Girshick, Kaiming He, Bharath Hariharan, et al.]
organization: [Facebook AI Research, Cornell University]
published: 2016-12-09
venue: CVPR 2017
field: vision/detection
fields: [vision/segmentation]
tags: [cnn, feature-pyramid, multi-scale, two-stage-detector, region-proposal, anchors, nms]
parameters:
  RPN ResNet-50-FPN (Detectron, with frozen BN affine): 27.4M
  torchvision Faster R-CNN ResNet-50-FPN (COCO): 41.8M
license: Apache-2.0 (Detectron)
sinnd: faithful
---

# Feature Pyramid Network

A Feature Pyramid Network adds a top-down pathway with lateral connections to a convolutional
backbone, so that every level of its feature hierarchy, from stride 4 to stride 64, carries
strong semantics. It made one network's single-scale pass work like an image pyramid at little
extra cost and became the standard neck of detectors and segmenters (Mask R-CNN, RetinaNet, FCOS,
most two-stage and many one-stage models).

## Purpose and applications

Objects appear at very different scales. Image pyramids handle that but multiply the compute;
detectors on the last backbone map (Faster R-CNN) miss small objects, and predicting from earlier
backbone maps (SSD) uses semantically weak features. FPN builds a pyramid of equally strong maps
from one pass. It is used as the neck of region proposal networks, two-stage detectors, one-stage
detectors, instance and panoptic segmentation and keypoint detection.

## Key innovations

- **Top-down pathway with lateral connections**: starting from the coarsest map, each level is
  upsampled by 2 (nearest) and added to a 1x1 projection of the backbone map of the same
  resolution; a 3x3 convolution then reduces aliasing. All levels have 256 channels.
- **Predictions on every level with shared heads**: the same RPN head (and box head) runs on all
  pyramid levels, as on a featurized image pyramid.
- **Anchors of one scale per level**: areas of 32² to 512² on P2 to P6 with ratios 1:2, 1:1, 2:1,
  instead of many scales on one map.
- **RoI-to-level assignment**: a region of width w and height h uses level
  `floor(4 + log2(sqrt(wh) / 224))`, the level a 224x224 ImageNet crop maps to C4.

## Architecture

The backbone (ResNet-50 in the reference variant) gives C2 to C5 at strides 4 to 32 (the last
maps of conv2_x to conv5_x). A 1x1 convolution reduces C5 to 256 channels; each finer level adds
a 1x1 projection of C_k to the upsampled coarser level; a 3x3 convolution on each sum gives P2 to
P5, and P6 subsamples P5 by 2. For proposals, a shared RPN head (3x3 convolution, ReLU, 1x1
convolutions for 3 objectness logits and 12 box deltas) runs on P2 to P6. Detectron's test
pipeline takes the best 1000 anchors per level, decodes and clips them, applies NMS at IoU 0.7,
and keeps the best 2000 proposals of all levels (Faster and Mask R-CNN keep 1000). Reference
variant: Detectron `rpn_R-50-FPN_1x`.

| Stage | Operation | Output shape |
|---|---|---|
| Input | mean-subtracted BGR image, shorter side 800 | `[1, 3, 800, 1216]` |
| C2 to C5 | ResNet-50 stages, strides 4 to 32 | `[1, 256, 200, 304]` ... `[1, 2048, 25, 38]` |
| P2 to P5 | lateral 1x1, top-down 2x upsampling, 3x3 | `[1, 256, 200, 304]` ... `[1, 256, 25, 38]` |
| P6 | stride-2 subsampling of P5 | `[1, 256, 13, 19]` |
| RPN head | shared 3x3, objectness and deltas of 3 anchors per level | `[1, 3, H, W]`, `[1, 12, H, W]` |
| Output | per-level top 1000, NMS 0.7; best 2000 of all levels | proposals `[_, 4]`, scores `[_]` |

## Features

- Any input size divisible by the coarsest stride (32); the top-down sums need matching sizes, so
  Detectron pads the image (`COARSEST_STRIDE`).
- A generic neck: the same pyramid serves RPN, Fast R-CNN, Mask R-CNN, RetinaNet, keypoint and
  panoptic heads; variants change only the fusion.
- Pre-trained models in Detectron, Detectron2, torchvision (`fasterrcnn_resnet50_fpn`) and
  MMDetection.

## Compute and data

- **Training data:** COCO trainval35k (2014 train plus val minus minival), ResNet pre-trained on
  ImageNet; images resized to a shorter side of 800.
- **Training cost:** Detectron `rpn_R-50-FPN_1x`: 90k iterations of 16 images on 8 P100 GPUs,
  10.4 hours; 0.080 s per image at test time.
- **Results:** RPN ResNet-50 on COCO minival: AR1k 56.3 with FPN against 48.3 on C4 (paper Table
  1); Detectron `rpn_R-50-FPN_1x` 57.2 AR. Faster R-CNN with FPN, ResNet-101: 36.2 AP and 59.1
  AP50 on COCO test-dev; 0.148 s per image with ResNet-50 on an M40 GPU.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Faster R-CNN with FPN | 2016 | RoI pooling from the assigned level, 2-fc head of 1024 | [Faster R-CNN](faster-r-cnn.md) |
| Mask R-CNN | 2017 | RoIAlign on FPN levels and a mask head | [Mask R-CNN](mask-r-cnn.md) |
| RetinaNet pyramid | 2017 | P3 to P7, P6 and P7 from strided 3x3 convolutions of C5 | [RetinaNet](retinanet.md) |
| PANet | 2018 | extra bottom-up path aggregation after the top-down path | — |
| NAS-FPN | 2019 | cross-scale connections found by architecture search | — |
| BiFPN | 2019 | weighted bidirectional fusion, repeated | [EfficientDet](efficientdet.md) |
| Panoptic FPN | 2019 | semantic segmentation branch on the pyramid | — |

## Lineage

- **Predecessors:** [Faster R-CNN](faster-r-cnn.md) (RPN, anchors), [SSD](ssd.md) (predictions on
  several maps), [ResNet](resnet.md), U-Net and SharpMask (top-down skip connections).
- **Successors:** [Mask R-CNN](mask-r-cnn.md), [RetinaNet](retinanet.md), [FCOS](fcos.md),
  [EfficientDet](efficientdet.md), [YOLO](yolo.md) v3 scales, PANet.

## Strengths and weaknesses

### Strengths

- Better proposals at little cost: RPN AR1k from 48.3 to 56.3 with ResNet-50 (paper Table 1),
  and 12.9 points more on small objects.
- One pass at one scale; FPN Faster R-CNN ResNet-50 runs at 0.148 s per image, faster than the
  single-scale C4 baseline (0.32 s).
- Generic: the same neck improves proposals, detection, segmentation and keypoints.

### Weaknesses

- Only top-down information flow; later necks (PANet, BiFPN) add bottom-up paths for further AP.
- Hand-set level assignment and anchor scales; the heuristic can send objects to a suboptimal
  level.
- High-resolution P2 dominates memory and the RPN cost (three quarters of the anchors at 800x1216).

## SiNND

```sinnd
import std.nn

layer ConvAffine(x: [N, C, H, W]; out: int, kernel: int, stride: int = 1, pad: int = 0) -> (y) {
    """
    Convolution without bias and AffineChannel: the frozen batch normalization of the pre-trained
    MSRA weights as a scale and shift per channel.
    """
    param scale: [out]
    param bias: [out]
    y = Conv(x; out, kernel, stride, pad, use_bias=false)
    y = y .* Reshape(scale, [out, 1, 1]) .+ Reshape(bias, [out, 1, 1])
}

layer Stage(x: [N, C, H, W]; out: int, blocks: int, stride: int) -> (y) {
    """
    ResNet stage of MSRA bottlenecks: the stride sits in the first 1x1 convolution, the first block
    has a projection shortcut.
    """
    y = x
    for i in 0:blocks {
        let s = ifelse(i == 0, stride, 1)
        b = ReLU(ConvAffine(y, out=out / 4, kernel=1, stride=s))
        b = ReLU(ConvAffine(b, out=out / 4, kernel=3, pad=1))
        b = ConvAffine(b; out, kernel=1)
        if i == 0 {
            y = ReLU(b + ConvAffine(y; out, kernel=1, stride=s))
        } else {
            y = ReLU(b + y)
        }
    }
}

layer ResNetFPN(img: [N, 3, H, W]) -> (p2, p3, p4, p5) {
    """
    ResNet-50 with the feature pyramid: lateral 1x1 convolutions of C2 to C5, the top-down pathway
    of nearest 2x upsampling and sums, and a 3x3 convolution per level; 256 channels throughout.
    """
    x = ReLU(ConvAffine(img, out=64, kernel=7, stride=2, pad=3))
    x = MaxPool(x, kernel=3, stride=2, pad=:same)
    c2 = Stage(x, out=256, blocks=3, stride=1)                         # stride 4
    c3 = Stage(c2, out=512, blocks=4, stride=2)                        # stride 8
    c4 = Stage(c3, out=1024, blocks=6, stride=2)                       # stride 16
    c5 = Stage(c4, out=2048, blocks=3, stride=2)                       # stride 32
    t5 = Conv(c5, out=256, kernel=1)
    t4 = Conv(c4, out=256, kernel=1) + Resize(t5, scale=(2, 2))
    t3 = Conv(c3, out=256, kernel=1) + Resize(t4, scale=(2, 2))
    t2 = Conv(c2, out=256, kernel=1) + Resize(t3, scale=(2, 2))
    p5 = Conv(t5, out=256, kernel=3, pad=:same)
    p4 = Conv(t4, out=256, kernel=3, pad=:same)
    p3 = Conv(t3, out=256, kernel=3, pad=:same)
    p2 = Conv(t2, out=256, kernel=3, pad=:same)
}

layer RPNHead(x: [N, 256, H, W]) -> (probs: [N, 3, H, W], deltas: [N, 12, H, W]) {
    """
    RPN head shared by all levels: 3x3 convolution, sigmoid objectness and box deltas of 3
    anchors.
    """
    h = ReLU(Conv(x, out=256, kernel=3, pad=:same))
    probs = sigmoid(Conv(h, out=3, kernel=1))
    deltas = Conv(h, out=12, kernel=1)
}

layer Proposals(probs: [1, A, H, W], deltas: [1, D, H, W];
                level: int, height: float, width: float, pre_nms: int = 1000, post_nms: int = 2000)
    -> (boxes, scores) {
    """
    GenerateProposals of pyramid level `level` (stride 2^level): the best `pre_nms` anchors by
    objectness, box decoding (deltas clipped at log(1000/16)), clipping to the image, NMS at IoU
    0.7 and at most `post_nms` boxes. Boxes (x1, y1, x2, y2) are in inclusive pixels.
    """
    # Detectron's generate_anchors: one size per level (32 to 512), ratios 0.5, 1, 2
    let table = (((-22.0, -10.0, 25.0, 13.0), (-14.0, -14.0, 17.0, 17.0),
                  (-10.0, -22.0, 13.0, 25.0)),
                 ((-40.0, -20.0, 47.0, 27.0), (-28.0, -28.0, 35.0, 35.0),
                  (-20.0, -44.0, 27.0, 51.0)),
                 ((-84.0, -40.0, 99.0, 55.0), (-56.0, -56.0, 71.0, 71.0),
                  (-36.0, -80.0, 51.0, 95.0)),
                 ((-164.0, -72.0, 195.0, 103.0), (-112.0, -112.0, 143.0, 143.0),
                  (-76.0, -168.0, 107.0, 199.0)),
                 ((-332.0, -152.0, 395.0, 215.0), (-224.0, -224.0, 287.0, 287.0),
                  (-148.0, -328.0, 211.0, 391.0)))
    let anchors = table[level - 2]
    let stride = 2^level
    let K = H * W * A
    let xs = for i in 0:W {
        yield 1.0 * stride * i
    }
    let ys = for i in 0:H {
        yield 1.0 * stride * i
    }
    sx = Expand(Reshape(const(xs), [1, W]), [H, W])
    sy = Expand(Reshape(const(ys), [H, 1]), [H, W])
    shifts = Reshape(Stack(sx, sy, sx, sy, axis=-1), [H * W, 1, 4])
    grid = Reshape(shifts .+ const(anchors), [K, 4])                  # per position, then anchor
    (top, order) = TopK(Rearrange(probs, [1, A, H, W], [(H, W, A)]), k=min(pre_nms, K))
    a = Gather(grid, order)
    d = Gather(Rearrange(deltas, [1, (A, F), H, W], [(H, W, A), F]), order)
    w = a[:, 2:3] - a[:, 0:1] + 1.0
    h = a[:, 3:4] - a[:, 1:2] + 1.0
    cx = d[:, 0:1] .* w .+ (a[:, 0:1] + 0.5 * w)
    cy = d[:, 1:2] .* h .+ (a[:, 1:2] + 0.5 * h)
    pw = exp(min(d[:, 2:3], log(1000.0 / 16))) .* w
    ph = exp(min(d[:, 3:4], log(1000.0 / 16))) .* h
    found = Concat(cx - 0.5 * pw, cy - 0.5 * ph, cx + 0.5 * pw - 1.0, cy + 0.5 * ph - 1.0,
                   axis=-1)
    found = max(min(found, const((width - 1, height - 1, width - 1, height - 1))), 0.0)
    # inclusive pixel coordinates as in Detectron's NMS: x2 + 1, y2 + 1
    corners = Unsqueeze(found .+ const((0.0, 0.0, 1.0, 1.0)), axis=0)
    keep = NonMaxSuppression(corners, Reshape(top, [1, 1, min(pre_nms, K)]), max_boxes=post_nms,
                             iou_threshold=0.7)
    boxes = Gather(found, keep[:, 2])
    scores = Gather(top, keep[:, 2])
}

model FPN(img: [1, 3, 800, 1216]; post_nms: int = 2000)
    -> (proposals, scores) {
    """
    RPN with FPN, ResNet-50 (Detectron `rpn_R-50-FPN_1x`) for one mean-subtracted BGR image whose
    shorter side is resized to 800: anchors of one size per level P2 to P6 (32 to 512) and three
    ratios, proposals per level, then the `post_nms` best of all levels.
    """
    let (height, width) = (800.0, 1216.0)
    (p2, p3, p4, p5) = ResNetFPN(img)
    p6 = MaxPool(p5, kernel=1, stride=2)                             # P5 subsampled
    let head = RPNHead(;)
    (o2, d2) = head(p2)
    (o3, d3) = head(p3)
    (o4, d4) = head(p4)
    (o5, d5) = head(p5)
    (o6, d6) = head(p6)
    (b2, s2) = Proposals(o2, d2; level=2, height, width, post_nms)
    (b3, s3) = Proposals(o3, d3; level=3, height, width, post_nms)
    (b4, s4) = Proposals(o4, d4; level=4, height, width, post_nms)
    (b5, s5) = Proposals(o5, d5; level=5, height, width, post_nms)
    (b6, s6) = Proposals(o6, d6; level=6, height, width, post_nms)
    boxes = Concat(b2, b3, b4, b5, b6, axis=0)
    all_scores = Concat(s2, s3, s4, s5, s6, axis=0)
    # CollectAndDistributeFpnRpnProposals: the best `post_nms` of all levels (NMS at IoU 1 only
    # sorts)
    picked = NonMaxSuppression(Unsqueeze(boxes, axis=0), Reshape(all_scores, [1, 1, _]),
                               max_boxes=post_nms, iou_threshold=1.0)
    proposals = Gather(boxes, picked[:, 2])
    scores = Gather(all_scores, picked[:, 2])
}
```

- **Fidelity:** faithful: the test-time network of Detectron `rpn_R-50-FPN_1x` (MSRA ResNet-50
  with the stride in the first 1x1 convolution and AffineChannel for the frozen batch
  normalization, `add_fpn_ResNet50_conv5_body`, `add_fpn_rpn_outputs`) with `GenerateProposalsOp`
  (TEST: 1000 per level, NMS 0.7, minimum size 0) and `CollectAndDistributeFpnRpnProposals`
  (2000 of all levels): 27,446,351 parameters. The anchors are those of `generate_anchors`,
  decoding follows `bbox_transform` (widths with +1, `x2 = cx + w/2 - 1`, deltas clipped at
  log(1000/16)), and the NMS boxes get `x2 + 1` and `y2 + 1` so that `NonMaxSuppression`
  computes the inclusive-pixel IoU of Detectron's NMS (which suppresses at IoU >= 0.7, ONNX above
  0.7). Collecting the best proposals of all levels is a sort, written as `NonMaxSuppression` at
  IoU 1. With scaled random weights, the ONNX export gives the same 2000 proposals as a
  transcription of the Detectron pipeline (largest difference 1.6e-4). The input is an 800x1216
  image, a multiple of 32, so it needs no padding. Left out: resizing and mean subtraction, the
  distribution of the proposals to levels (Fast R-CNN heads, see [Mask R-CNN](mask-r-cnn.md)),
  and training (anchor targets, losses).
- **Std ops:** `Conv`, `ReLU`, `MaxPool`, `Resize` (nearest), `Reshape`, `Rearrange`, `Expand`,
  `Stack`, `Concat`, `Unsqueeze`, `const`, `sigmoid`, `exp`, `log`, `min`, `max`, `TopK`, `Gather`,
  `NonMaxSuppression`.
- **Local layers:** `ConvAffine`, `Stage` (MSRA ResNet stage), `ResNetFPN`, `RPNHead` (one shared
  instance for all levels), `Proposals` (`GenerateProposalsOp` of one level).
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Tsung-Yi Lin, Piotr Dollár, Ross Girshick, Kaiming He, Bharath Hariharan, Serge
  Belongie, "Feature pyramid networks for object detection", CVPR 2017.
  <https://arxiv.org/abs/1612.03144>
- **Code:** <https://github.com/facebookresearch/Detectron> (`detectron/modeling/FPN.py`,
  `configs/12_2017_baselines/rpn_R-50-FPN_1x.yaml`)
- **Reference implementation:** torchvision `fasterrcnn_resnet50_fpn`
  <https://github.com/pytorch/vision/blob/main/torchvision/ops/feature_pyramid_network.py>;
  Detectron2 <https://github.com/facebookresearch/detectron2>
- **Further reading:** Shu Liu, Lu Qi, Haifang Qin, Jianping Shi, Jiaya Jia, "Path aggregation
  network for instance segmentation", CVPR 2018, <https://arxiv.org/abs/1803.01534>; Golnaz
  Ghiasi, Tsung-Yi Lin, Quoc V. Le, "NAS-FPN: learning scalable feature pyramid architecture for
  object detection", CVPR 2019, <https://arxiv.org/abs/1904.07392>
