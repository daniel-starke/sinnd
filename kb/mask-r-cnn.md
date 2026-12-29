---
name: Mask R-CNN
authors: [Kaiming He, Georgia Gkioxari, Piotr Dollár, Ross Girshick]
organization: [Facebook AI Research]
published: 2017-03-20
venue: ICCV 2017
field: vision/segmentation
fields: [vision/detection, vision/dense]
tags: [cnn, two-stage-detector, instance-segmentation, roi-align, feature-pyramid, region-proposal, nms]
parameters:
  Mask R-CNN ResNet-50-FPN (Detectron, with frozen BN affine): 44.4M
  torchvision Mask R-CNN ResNet-50-FPN (COCO, 91 classes): 44.5M
license: Apache-2.0 (Detectron)
sinnd: faithful
---

# Mask R-CNN

Mask R-CNN extends Faster R-CNN with a small fully convolutional branch that predicts a binary
mask for every detected object, in parallel with the box and class heads. With RoIAlign, a
quantization-free RoI feature extraction, it became the standard instance segmentation framework
and a strong detector; the same design also covers human keypoints.

## Purpose and applications

Instance segmentation needs both detection and per-pixel masks of each object. Earlier systems
segmented first and then classified, or predicted position-sensitive masks with a costly
pipeline. Mask R-CNN adds segmentation to a two-stage detector at about 20% extra time. It is used
for instance and panoptic segmentation, keypoint and pose estimation, medical and satellite image
analysis, robotics grasping and as the base of many later two-stage models (Cascade Mask R-CNN,
PointRend).

## Key innovations

- **Parallel mask branch**: a small FCN on each RoI predicts one m x m mask per class; the class
  branch picks which mask is used. Masks of different classes do not compete (per-pixel sigmoid
  and binary loss instead of a softmax over classes).
- **RoIAlign**: bilinear sampling at regular points in each bin, without rounding the RoI or its
  bins to the feature grid; it improves mask accuracy by a relative 10% to 50%.
- **Multi-task training**: the mask loss is added to the Faster R-CNN losses and also raises box
  AP over the box-only model.

## Architecture

The reference variant (Detectron `e2e_mask_rcnn_R-50-FPN_1x`) is a ResNet-50 with
[FPN](fpn.md) and an RPN on P2 to P6 (1000 anchors per level, NMS 0.7, the best 1000 of all
levels). Every proposal is pooled by RoIAlign (7x7, 2x2 samples per bin) from the pyramid level
`floor(4 + log2(sqrt(wh) / 224))` and passes two fully connected layers of 1024 to the class
softmax and class-specific box deltas. Per class, boxes above score 0.05 go through NMS at IoU
0.5, and the best 100 detections of the image remain. For each detection RoIAlign (14x14) feeds
the mask head: four 3x3 convolutions with 256 channels, a 2x2 transposed convolution to 28x28 and
a 1x1 convolution with one sigmoid mask per class; the mask of the detected class is resized to
its box and thresholded at 0.5.

| Stage | Operation | Output shape |
|---|---|---|
| Input | mean-subtracted BGR image, shorter side 800 | `[1, 3, 800, 1216]` |
| Backbone and FPN | ResNet-50, P2 to P6 | `[1, 256, 200, 304]` ... `[1, 256, 13, 19]` |
| RPN | shared head, per-level top 1000 and NMS 0.7, best 1000 | proposals `[1000, 4]` |
| Box head | RoIAlign 7x7 from the assigned level, 2 fc of 1024 | `[1000, 81]`, `[1000, 81, 4]` |
| Detections | per-class NMS 0.5 above 0.05, best 100 | boxes `[_, 4]`, scores, labels `[_]` |
| Mask head | RoIAlign 14x14, 4 conv, transposed conv, 1x1 | `[_, 81, 28, 28]` |
| Output | mask of the detected class | masks `[_, 28, 28]` |

## Features

- Instance masks, boxes and classes in one model; the keypoint variant predicts a one-hot 56x56
  heatmap per keypoint.
- Runs at about 5 fps (195 ms per image on an M40 GPU with ResNet-101-FPN).
- Released in Detectron with ResNet-50/101, ResNeXt-101 and FPN or C4 backbones; Detectron2,
  torchvision (`maskrcnn_resnet50_fpn`, v2), MMDetection and TensorFlow Model Garden
  reimplementations.

## Compute and data

- **Training data:** COCO trainval35k (80 classes), ImageNet-pre-trained backbone; shorter side
  800.
- **Training cost:** Detectron `e2e_mask_rcnn_R-50-FPN_1x`: 90k iterations of 16 images on 8 P100
  GPUs, 22.2 hours; 0.099 s per image on the GPU plus 0.019 s on the CPU.
- **Results:** COCO test-dev mask AP 35.7 with ResNet-101-FPN and 37.1 with ResNeXt-101-FPN, box
  AP 38.2 and 39.8; Detectron `e2e_mask_rcnn_R-50-FPN_1x`: 37.7 box AP and 33.9 mask AP on COCO
  minival.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Mask R-CNN C4 | 2017 | RoIs on C4 with the res5 stage as head; no FPN | — |
| Keypoint R-CNN | 2017 | keypoint head of eight 3x3 convolutions with 512 channels and a 56x56 heatmap per keypoint | — |
| Faster R-CNN | 2015 | the same detector without a mask branch, RoI pooling | [Faster R-CNN](faster-r-cnn.md) |
| Cascade Mask R-CNN | 2018 | three box heads with rising IoU thresholds | — |
| PointRend | 2019 | iterative point-wise refinement of the masks | — |
| Mask2Former | 2021 | query-based masks with masked attention, no RoIs | [Mask2Former](mask2former.md) |

## Lineage

- **Predecessors:** [Faster R-CNN](faster-r-cnn.md), [FPN](fpn.md), [FCN](fcn.md) (per-pixel
  prediction), [ResNet](resnet.md), FCIS and MNC (instance segmentation).
- **Successors:** Cascade Mask R-CNN, PointRend, [Mask2Former](mask2former.md),
  [Segment Anything](segment-anything.md) (promptable masks).

## Strengths and weaknesses

### Strengths

- Simple and general: one added branch gives instance masks, and the same frame gives keypoints.
- Accurate masks and boxes: 37.1 mask AP with ResNeXt-101-FPN, ahead of the COCO 2016 winner
  FCIS+++ with fewer tricks.
- RoIAlign helps every RoI-based task and became the standard RoI operation.

### Weaknesses

- Fixed 28x28 masks give coarse boundaries on large objects.
- Two stages with many hand-set thresholds (proposals, NMS, score) and per-RoI computation; slower
  than one-stage detectors.
- Masks depend on the box: a poorly localized box crops the mask.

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
                level: int, height: float, width: float, pre_nms: int = 1000, post_nms: int = 1000)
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

layer RoiFeatures(p2: [1, C, H, W], p3, p4, p5, rois: [R, 4], image: [R]; size: int)
    -> (y: [R, C, size, size]) {
    """
    RoIAlign (Caffe2, no half-pixel shift, 2x2 samples per bin) from the level of each RoI:
    floor(4 + log2(sqrt(area) / 224 + 1e-6)), clipped to 2 to 5 (FPN Eqn. 1).
    """
    s = sqrt((rois[:, 2] - rois[:, 0] + 1.0) .* (rois[:, 3] - rois[:, 1] + 1.0)) / 224 + 1e-6
    f2 = RoiAlign(p2, rois, image, size=(size, size), scale=0.25, samples=2,
                  coordinates=:output_half_pixel)
    f3 = RoiAlign(p3, rois, image, size=(size, size), scale=0.125, samples=2,
                  coordinates=:output_half_pixel)
    f4 = RoiAlign(p4, rois, image, size=(size, size), scale=0.0625, samples=2,
                  coordinates=:output_half_pixel)
    f5 = RoiAlign(p5, rois, image, size=(size, size), scale=0.03125, samples=2,
                  coordinates=:output_half_pixel)
    y = Where(Reshape(s .>= 0.5, [R, 1, 1, 1]), f3, f2)
    y = Where(Reshape(s .>= 1.0, [R, 1, 1, 1]), f4, y)
    y = Where(Reshape(s .>= 2.0, [R, 1, 1, 1]), f5, y)
}

model MaskRCNN(img: [1, 3, 800, 1216]; classes: int = 81, scale: float = 2.0)
    -> (boxes, scores, labels, masks) {
    """
    Mask R-CNN ResNet-50-FPN (Detectron `e2e_mask_rcnn_R-50-FPN_1x`) for one mean-subtracted BGR
    image resized by `scale` so that its shorter side is 800 (80 classes and background).
    Detections are in original image coordinates; masks are 28x28 probabilities of the detected
    class inside each box.
    """
    let (height, width) = (800.0, 1216.0)
    (p2, p3, p4, p5) = ResNetFPN(img)
    p6 = MaxPool(p5, kernel=1, stride=2)
    let head = RPNHead(;)
    (o2, d2) = head(p2)
    (o3, d3) = head(p3)
    (o4, d4) = head(p4)
    (o5, d5) = head(p5)
    (o6, d6) = head(p6)
    (b2, s2) = Proposals(o2, d2; level=2, height, width)
    (b3, s3) = Proposals(o3, d3; level=3, height, width)
    (b4, s4) = Proposals(o4, d4; level=4, height, width)
    (b5, s5) = Proposals(o5, d5; level=5, height, width)
    (b6, s6) = Proposals(o6, d6; level=6, height, width)
    candidates = Concat(b2, b3, b4, b5, b6, axis=0)
    objectness = Concat(s2, s3, s4, s5, s6, axis=0)
    # the 1000 best proposals of all levels; NMS at IoU 1 only sorts
    best = NonMaxSuppression(Unsqueeze(candidates, axis=0), Reshape(objectness, [1, 1, _]),
                             max_boxes=1000, iou_threshold=1.0)
    rois = Gather(candidates, best[:, 2])                              # [R, 4]
    # box head: 2 fc layers of 1024, softmax and class-specific deltas with weights (10, 10, 5, 5)
    x = Flatten(RoiFeatures(p2, p3, p4, p5, rois, best[:, 0], size=7))
    x = ReLU(Linear(ReLU(Linear(x, out=1024)), out=1024))
    probs = Softmax(Linear(x, out=classes))[:, 1:end]
    d = Reshape(Linear(x, out=4 * classes), [_, classes, 4])[:, 1:end]
    d = d ./ const((10.0, 10.0, 5.0, 5.0))
    r = Unsqueeze(rois * (1 / scale), axis=1)                           # original image coordinates
    w = r[..., 2:3] - r[..., 0:1] + 1.0
    h = r[..., 3:4] - r[..., 1:2] + 1.0
    cx = d[..., 0:1] .* w .+ (r[..., 0:1] + 0.5 * w)
    cy = d[..., 1:2] .* h .+ (r[..., 1:2] + 0.5 * h)
    pw = exp(min(d[..., 2:3], log(1000.0 / 16))) .* w
    ph = exp(min(d[..., 3:4], log(1000.0 / 16))) .* h
    found = Concat(cx - 0.5 * pw, cy - 0.5 * ph, cx + 0.5 * pw - 1.0, cy + 0.5 * ph - 1.0,
                   axis=-1)
    let limit = (width / scale - 1, height / scale - 1, width / scale - 1, height / scale - 1)
    found = max(min(found, const(limit)), 0.0)                         # [R, classes - 1, 4]
    # per-class NMS at IoU 0.5 over scores above 0.05, the classes as the NMS batch
    corners = Rearrange(found .+ const((0.0, 0.0, 1.0, 1.0)), [R, M, F], [M, R, F])
    picked = NonMaxSuppression(corners, Unsqueeze(probs', axis=1), max_boxes=1000,
                               iou_threshold=0.5, score_threshold=0.05)
    index = picked[:, 2] * (classes - 1) + picked[:, 0]
    kept = Gather(Reshape(found, [_, 4]), index)
    kept_scores = Gather(Reshape(probs, [_]), index)
    # the 100 best detections of the image
    top = NonMaxSuppression(Unsqueeze(kept, axis=0), Reshape(kept_scores, [1, 1, _]),
                            max_boxes=100, iou_threshold=1.0)
    boxes = Gather(kept, top[:, 2])
    scores = Gather(kept_scores, top[:, 2])
    labels = Gather(picked[:, 0], top[:, 2]) + 1
    # mask head: 4 3x3 convolutions, 2x2 transposed convolution, per-class 1x1 logits
    m = RoiFeatures(p2, p3, p4, p5, boxes * scale, top[:, 0], size=14)
    for i in 0:4 {
        m = ReLU(Conv(m, out=256, kernel=3, pad=:same))
    }
    m = ReLU(ConvTranspose(m, out=256, kernel=2, stride=2))
    m = sigmoid(Conv(m, out=classes, kernel=1))                      # [D, classes, 28, 28]
    pick = Unsqueeze(labels, axis=1) .== Reshape(arange(classes), [1, classes])
    masks = Sum(m .* Reshape(Where(pick, 1.0, 0.0), [_, classes, 1, 1]), axes=(1,))
}
```

- **Fidelity:** faithful: the test-time network of Detectron `e2e_mask_rcnn_R-50-FPN_1x` (MSRA
  ResNet-50 with AffineChannel, FPN, `add_fpn_rpn_outputs`, `add_roi_2mlp_head`,
  `mask_rcnn_fcn_head_v1up4convs`) with `GenerateProposalsOp`, `CollectAndDistributeFpnRpnProposals`,
  `im_detect_bbox`, `box_results_with_nms_and_limit` and `im_detect_mask` (TEST: 1000 proposals,
  score 0.05, NMS 0.5, 100 detections): 44,400,693 parameters for 81 classes. RoIAlign is
  Caffe2's (no half-pixel shift: `coordinates=:output_half_pixel`), the level of a RoI is
  `floor(4 + log2(s / 224 + 1e-6))` written as comparisons of `s / 224 + 1e-6` with 0.5, 1 and 2,
  and the NMS boxes get `x2 + 1` and `y2 + 1` for Detectron's inclusive-pixel IoU. The batch
  indices of RoIAlign are the image column of the `NonMaxSuppression` results. With scaled random
  weights, the ONNX export gives the same 100 detections as a transcription of the Detectron
  pipeline (boxes within 1.2e-4, masks within 2.5e-4), in order of score instead of Detectron's
  order by class. Left out: resizing and mean subtraction, pasting the masks into the image and
  binarizing them at 0.5 (`segm_results`, data-dependent sizes), and training.
- **Std ops:** `Conv`, `ConvTranspose`, `ReLU`, `MaxPool`, `Resize` (nearest), `RoiAlign`, `Linear`,
  `Flatten`, `Softmax`, `sigmoid`, `sqrt`, `exp`, `log`, `min`, `max`, `Where`, `arange`, `Sum`,
  `Reshape`, `Rearrange`, `Expand`, `Stack`, `Concat`, `Unsqueeze`, `const`, `TopK`, `Gather`,
  `NonMaxSuppression`.
- **Local layers:** `ConvAffine`, `Stage`, `ResNetFPN`, `RPNHead` (one shared instance for all
  levels), `Proposals`, `RoiFeatures` (multi-level RoIAlign).
- **ONNX:** exports with `sinnd-onnx`; onnxruntime runs it with `--opset 21` or lower (it has no
  kernel for `RoiAlign` 22).

## References

- **Paper:** Kaiming He, Georgia Gkioxari, Piotr Dollár, Ross Girshick, "Mask R-CNN", ICCV 2017.
  <https://arxiv.org/abs/1703.06870>
- **Code:** <https://github.com/facebookresearch/Detectron> (`detectron/modeling/mask_rcnn_heads.py`,
  `detectron/core/test.py`)
- **Reference implementation:** torchvision `maskrcnn_resnet50_fpn`
  <https://github.com/pytorch/vision/blob/main/torchvision/models/detection/mask_rcnn.py>;
  Detectron2 <https://github.com/facebookresearch/detectron2>
- **Further reading:** Zhaowei Cai, Nuno Vasconcelos, "Cascade R-CNN: delving into high quality
  object detection", CVPR 2018, <https://arxiv.org/abs/1712.00726>; Alexander Kirillov, Yuxin Wu,
  Kaiming He, Ross Girshick, "PointRend: image segmentation as rendering", CVPR 2020,
  <https://arxiv.org/abs/1912.08193>
