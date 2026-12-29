---
name: FCOS
aliases: [Fully Convolutional One-Stage detector]
authors: [Zhi Tian, Chunhua Shen, Hao Chen, Tong He]
organization: [The University of Adelaide]
published: 2019-04-02
venue: ICCV 2019
field: vision/detection
tags: [cnn, one-stage-detector, anchor-free, feature-pyramid, group-norm, centerness, nms]
parameters:
  FCOS ResNet-50-FPN (official, with frozen BN affine): 32.3M
  torchvision FCOS ResNet-50-FPN (COCO, 91 classes, frozen BN not counted): 32.3M
license: BSD-2-Clause for academic use, commercial use on request (official code)
sinnd: faithful
---

# FCOS

FCOS (Fully Convolutional One-Stage) detects objects per pixel like semantic segmentation: every
location of a feature pyramid predicts a class and its distances to the four sides of the box
that contains it, without anchor boxes or proposals. With a center-ness branch that ranks
off-center predictions down, the anchor-free design beat its anchor-based counterpart RetinaNet
and became the template of anchor-free dense detectors.

## Purpose and applications

Anchor-based detectors (Faster R-CNN, SSD, RetinaNet) need anchor sizes, aspect ratios and IoU
thresholds tuned per dataset, compute IoUs of all anchors with all ground-truth boxes in training
and place over 180k anchors on an 800-pixel image, most of them negatives. FCOS removes anchors
entirely: the only hyper-parameters left are the size ranges that assign objects to pyramid levels
and the NMS of the test path. It is used as a general detector, as a region proposal network,
and its head (with the later improvements) underlies instance segmentation (CondInst, BlendMask)
and 3D detection (FCOS3D).

## Key innovations

- **Per-pixel box regression**: each location `(x, y)` inside a ground-truth box regresses
  `(l, t, r, b)`, its distances to the box sides, as `exp(s * d)` with a learned scale `s` per
  pyramid level; all such locations are positives, not only those near a matching anchor.
- **Multi-level assignment by regression size**: level `i` only regresses objects whose largest
  distance lies in `(m_{i-1}, m_i]` with `m = 0, 64, 128, 256, 512, ∞` for P3 to P7, so overlapping
  objects of different size land on different levels and few locations stay ambiguous.
- **Center-ness**: a one-channel branch predicts `sqrt(min(l, r) / max(l, r) * min(t, b) /
  max(t, b))`, trained with binary cross entropy; at test time it multiplies the class score, so
  boxes from locations far from the object center are ranked down before NMS (33.5 to 37.1 AP).

## Architecture

ResNet-50 (reference variant) feeds an FPN with levels P3 to P5 from C3 to C5; P6 and P7 are 3x3
stride-2 convolutions of P5 and ReLU(P6), all with 256 channels. One head is shared by all
levels: a classification tower and a regression tower of four 3x3 convolutions with group
normalization (32 groups) and ReLU each; the classification tower ends in 80 sigmoid class
scores and the center-ness, the regression tower in the four distances. At test time every level
keeps the (location, class) pairs whose class probability is above 0.05, at most the best 1000 by
probability times center-ness; their boxes are decoded around the location `(stride * i +
stride ÷ 2)` and clipped to the image. Class-wise NMS at IoU 0.6 over all levels and the best 100
detections follow; the reported score is the square root of probability times center-ness.
Reference variant: official `fcos_R_50_FPN_1x` (the paper's 37.1 AP model).

| Stage | Operation | Output shape |
|---|---|---|
| Input | mean-subtracted BGR image, 800x1216 padded to a multiple of 32 | `[1, 3, 800, 1216]` |
| C3 to C5 | ResNet-50 stages | `[1, 512, 100, 152]` ... `[1, 2048, 25, 38]` |
| P3 to P7 | FPN P3 to P5, strided convolutions of P5 and P6 | `[1, 256, 100, 152]` ... `[1, 256, 7, 10]` |
| Head | shared towers with GN per level | `[1, 80, H, W]`, `[1, 4, H, W]`, `[1, 1, H, W]` |
| Candidates | per level 1000 best pairs above 0.05, decoding, clipping | `[_, 4]` per level |
| Output | class-wise NMS 0.6, best 100 | boxes `[_, 4]`, scores, labels `[_]` |

## Features

- Anchor-free and proposal-free; one pass, any input size (padded to a multiple of 32).
- One prediction per location instead of RetinaNet's nine anchors, so the head has nine times
  fewer outputs to post-process.
- Released with ResNet-50/101, ResNeXt-101, MobileNetV2 and DCNv2 backbones in the official
  repository (maskrcnn-benchmark based), continued in AdelaiDet; reimplemented in torchvision
  (`fcos_resnet50_fpn`), MMDetection and Detectron2-based projects.

## Compute and data

- **Training data:** COCO trainval35k (train2014 + val2014 minus minival), ImageNet-pre-trained
  backbone; shorter side 800, longer side at most 1333.
- **Training cost:** SGD with 16 images per batch for 90k iterations (learning rate 0.01, divided
  by 10 at 60k and 80k) on 8 V100 GPUs; the README reports 6.5 hours against 8.8 hours of Faster
  R-CNN on the same hardware and 45 ms per image at test time.
- **Results:** ResNet-50-FPN `fcos_R_50_FPN_1x`: 37.1 AP on COCO minival, 37.4 on test-dev;
  ResNet-101-FPN (2x, multi-scale training): 41.5 AP on test-dev; ResNeXt-64x4d-101-FPN with the
  improvements: 44.7 AP on test-dev.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| FCOS with improvements (`imprv`) | 2019 | center-ness on the regression tower, center sampling, GIoU loss, distances normalized by the stride with ReLU: 38.6 AP (R-50) | — |
| FCOS (TPAMI version) | 2020 | the improvements as default, real-time variants, FCOS as RPN | — |
| torchvision FCOS | 2022 | the improved head without per-level scales, 91 class outputs | — |
| ATSS | 2019 | adaptive positive selection by IoU statistics for anchor-based and anchor-free heads | — |
| GFL | 2020 | joint quality and class score, boxes as distributions over distances | — |
| CondInst | 2020 | FCOS with per-instance dynamic mask heads for instance segmentation | — |

## Lineage

- **Predecessors:** [RetinaNet](retinanet.md) (head, focal loss, post-processing), [FPN](fpn.md),
  [YOLO](yolo.md) (box regression without anchors from object centers), DenseBox, UnitBox (IoU
  loss), [ResNet](resnet.md).
- **Successors:** ATSS, GFL, [Ultralytics YOLO](ultralytics-yolo.md) (anchor-free decoupled heads
  with distance regression), [CenterNet](centernet.md) (concurrent anchor-free design), CondInst.

## Strengths and weaknesses

### Strengths

- No anchor hyper-parameters, and no IoU computation between anchors and ground truth in
  training.
- Better than RetinaNet with the same backbone and settings: 36.3 against 35.9 AP (R-50, C5,
  NMS 0.5), 37.1 with GN in the head and NMS 0.6.
- Every foreground location is a positive, which gives many positives per object and good recall
  (AR100 54.9 for R-50).

### Weaknesses

- Needs the center-ness branch to suppress poor boxes from object borders; without it AP drops
  by 3.6 points.
- Level assignment by hand-set distance ranges; locations inside two objects of the same level
  stay ambiguous (assigned to the smaller box).
- Still needs NMS and a score threshold at test time.

## SiNND

```sinnd
import std.nn

layer ConvAffine(x: [N, C, H, W]; out: int, kernel: int, stride: int = 1, pad: int = 0) -> (y) {
    """
    Convolution without bias and frozen batch normalization (`FrozenBatchNorm2d` of the MSRA
    weights) as a scale and shift per channel.
    """
    param scale: [out]
    param bias: [out]
    y = Conv(x; out, kernel, stride, pad, use_bias=false)
    y = y .* Reshape(scale, [out, 1, 1]) .+ Reshape(bias, [out, 1, 1])
}

layer Stage(x: [N, C, H, W]; out: int, blocks: int, stride: int) -> (y) {
    """
    ResNet stage of MSRA bottlenecks (`STRIDE_IN_1X1`): the stride sits in the first 1x1
    convolution, the first block has a projection shortcut.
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

layer ResNetFPN(img: [N, 3, H, W]) -> (p3, p4, p5, p6, p7) {
    """
    ResNet-50 with the feature pyramid P3 to P5 (lateral 1x1 convolutions, nearest 2x upsampling,
    3x3 output convolutions) and the extra levels P6 = 3x3/2 convolution of P5 (not C5), P7 =
    3x3/2 convolution of ReLU(P6); 256 channels.
    """
    x = ReLU(ConvAffine(img, out=64, kernel=7, stride=2, pad=3))
    x = MaxPool(x, kernel=3, stride=2, pad=:same)
    c2 = Stage(x, out=256, blocks=3, stride=1)
    c3 = Stage(c2, out=512, blocks=4, stride=2)
    c4 = Stage(c3, out=1024, blocks=6, stride=2)
    c5 = Stage(c4, out=2048, blocks=3, stride=2)
    t5 = Conv(c5, out=256, kernel=1)
    t4 = Conv(c4, out=256, kernel=1) + Resize(t5, scale=(2, 2))
    t3 = Conv(c3, out=256, kernel=1) + Resize(t4, scale=(2, 2))
    p5 = Conv(t5, out=256, kernel=3, pad=:same)
    p4 = Conv(t4, out=256, kernel=3, pad=:same)
    p3 = Conv(t3, out=256, kernel=3, pad=:same)
    p6 = Conv(p5, out=256, kernel=3, stride=2, pad=:same)
    p7 = Conv(ReLU(p6), out=256, kernel=3, stride=2, pad=:same)
}

layer FCOSHead(x: [N, 256, H, W]; classes: int) -> (probs, distances, centerness) {
    """
    Head shared by all levels: a classification and a regression tower of four 3x3
    convolutions with group normalization (32 groups) and ReLU, then sigmoid class
    probabilities and center-ness from the classification tower and the raw distances
    (l, t, r, b) from the regression tower.
    """
    c = x
    b = x
    for i in 0:4 {
        c = ReLU(GroupNorm(Conv(c, out=256, kernel=3, pad=:same), groups=32))
    }
    for i in 0:4 {
        b = ReLU(GroupNorm(Conv(b, out=256, kernel=3, pad=:same), groups=32))
    }
    probs = sigmoid(Conv(c, out=classes, kernel=3, pad=:same))
    centerness = sigmoid(Conv(c, out=1, kernel=3, pad=:same))
    distances = Conv(b, out=4, kernel=3, pad=:same)
}

layer Candidates(probs: [1, K, H, W], distances: [1, 4, H, W], centerness: [1, 1, H, W];
                 stride: int, classes: int, thresh: float, height: float, width: float)
    -> (boxes, scores, labels) {
    """
    The 1000 best (location, class) pairs of one level whose class probability is above
    `thresh`, ranked by probability times center-ness, with their boxes `(x - l, y - t, x + r,
    y + b)` clipped to the image. The distances are `exp(s * d)` with a learned scale `s` per
    level.
    """
    param scale: [1]
    let P = H * W
    let xs = for i in 0:W {
        yield 1.0 * (stride * i + stride ÷ 2)
    }
    let ys = for i in 0:H {
        yield 1.0 * (stride * i + stride ÷ 2)
    }
    lx = Reshape(Expand(Reshape(const(xs), [1, W]), [H, W]), [P, 1])
    ly = Reshape(Expand(Reshape(const(ys), [H, 1]), [H, W]), [P, 1])
    d = Rearrange(exp(distances .* scale), [1, F, H, W], [(H, W), F])  # location, (l, t, r, b)
    found = Concat(lx - d[:, 0:1], ly - d[:, 1:2], lx + d[:, 2:3], ly + d[:, 3:4], axis=-1)
    limits = const((width - 1, height - 1, width - 1, height - 1))
    found = max(min(found, limits), 0.0)
    p = Reshape(probs, [classes, P])
    ranked = Where(p .> thresh, p .* Reshape(centerness, [1, P]), 0.0)
    # NMS at IoU 1 suppresses nothing: it lists the (class, location) pairs above `thresh`
    above = NonMaxSuppression(Unsqueeze(found, axis=0), Unsqueeze(ranked, axis=0), max_boxes=1000,
                              iou_threshold=1.0, score_threshold=0.0)
    s = Gather(Reshape(ranked, [classes * P]), above[:, 1] * P + above[:, 2])
    best = NonMaxSuppression(Unsqueeze(Gather(found, above[:, 2]), axis=0),
                             Reshape(s, [1, 1, _]), max_boxes=1000, iou_threshold=1.0)
    boxes = Gather(found, Gather(above[:, 2], best[:, 2]))
    scores = Gather(s, best[:, 2])
    labels = Gather(above[:, 1], best[:, 2])
}

model FCOS(img: [1, 3, 800, 1216]; classes: int = 80, scale: float = 2.0)
    -> (boxes, scores, labels) {
    """
    FCOS ResNet-50-FPN (official `fcos_R_50_FPN_1x`) for one mean-subtracted BGR image resized by
    `scale` so that its shorter side is 800 (800x1216) and zero-padded to a multiple of 32.
    Detections are in original image coordinates, labels from 1, scores the square root of
    probability times center-ness.
    """
    let (height, width) = (800.0, 1216.0)
    (p3, p4, p5, p6, p7) = ResNetFPN(img)
    let head = FCOSHead(; classes)
    (c3, d3, n3) = head(p3)
    (c4, d4, n4) = head(p4)
    (c5, d5, n5) = head(p5)
    (c6, d6, n6) = head(p6)
    (c7, d7, n7) = head(p7)
    (b3, s3, l3) = Candidates(c3, d3, n3; stride=8, thresh=0.05, classes, height, width)
    (b4, s4, l4) = Candidates(c4, d4, n4; stride=16, thresh=0.05, classes, height, width)
    (b5, s5, l5) = Candidates(c5, d5, n5; stride=32, thresh=0.05, classes, height, width)
    (b6, s6, l6) = Candidates(c6, d6, n6; stride=64, thresh=0.05, classes, height, width)
    (b7, s7, l7) = Candidates(c7, d7, n7; stride=128, thresh=0.05, classes, height, width)
    found = Concat(b3, b4, b5, b6, b7, axis=0)
    ranked = sqrt(Concat(s3, s4, s5, s6, s7, axis=0))
    owner = Concat(l3, l4, l5, l6, l7, axis=0)
    # per-class NMS at IoU 0.6 over all levels, on inclusive pixels (x2 + 1, y2 + 1)
    per_class = Where(Unsqueeze(owner, axis=0) .== Reshape(arange(classes), [classes, 1]),
                      Unsqueeze(ranked, axis=0), 0.0)
    kept = NonMaxSuppression(Unsqueeze(found .+ const((0.0, 0.0, 1.0, 1.0)), axis=0),
                             Unsqueeze(per_class, axis=0), max_boxes=5000, iou_threshold=0.6,
                             score_threshold=0.0)
    s = Gather(ranked, kept[:, 2])
    # the 100 best detections of the image, by score
    top = NonMaxSuppression(Unsqueeze(Gather(found, kept[:, 2]), axis=0), Reshape(s, [1, 1, _]),
                            max_boxes=100, iou_threshold=1.0)
    boxes = Gather(Gather(found, kept[:, 2]), top[:, 2]) / scale
    scores = Gather(s, top[:, 2])
    labels = Gather(kept[:, 1], top[:, 2]) + 1
}
```

- **Fidelity:** faithful: the test path of the official `fcos_R_50_FPN_1x` (maskrcnn-benchmark
  `R-50-FPN-RETINANET` with `USE_C5 False`, `FCOSHead` with GN and center-ness on the
  classification tower, `FCOSPostProcessor` with `INFERENCE_TH` 0.05, `PRE_NMS_TOP_N` 1000,
  `NMS_TH` 0.6 and 100 detections per image): 32,297,370 parameters, 32,244,250 without the frozen
  batch normalization (which the official code keeps as buffers). The class-wise NMS uses the
  `+1` box areas of the `ml_nms` kernel (boxes get `x2 + 1` and `y2 + 1`), and the detections are
  scaled back to the original image as `BoxList.resize` does for evaluation. The official code
  selects candidates from flat indices; here `NonMaxSuppression` at IoU 1, which suppresses
  nothing, lists the pairs above the threshold (at most 1000 per class, enough for the best 1000
  overall) and a second one sorts them. The final cut keeps the best 100 by score (the official
  `kthvalue` cut keeps ties with the 100th as well). With scaled random weights the ONNX export
  gives the same 100 detections as a transcription of the official test path, with and without
  saturated levels (largest difference 1.4e-6 in the scores and 6e-5 in boxes of hundreds of
  pixels). Left out: resizing, padding and mean subtraction, and training (level assignment,
  focal, IoU and center-ness losses).
- **Std ops:** `Conv`, `GroupNorm`, `ReLU`, `MaxPool`, `Resize` (nearest), `sigmoid`, `exp`, `sqrt`,
  `Reshape`, `Rearrange`, `Expand`, `Concat`, `Unsqueeze`, `const`, `arange`, `Where`, `min`, `max`,
  `Gather`, `NonMaxSuppression`.
- **Local layers:** `ConvAffine`, `Stage`, `ResNetFPN`, `FCOSHead` (one shared instance for all
  levels), `Candidates` (per-level scale, locations, selection and decoding of one level).
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Zhi Tian, Chunhua Shen, Hao Chen, Tong He, "FCOS: fully convolutional one-stage
  object detection", ICCV 2019. <https://arxiv.org/abs/1904.01355>
- **Code:** <https://github.com/tianzhi0549/FCOS> (`fcos_core/modeling/rpn/fcos/fcos.py`,
  `fcos_core/modeling/rpn/fcos/inference.py`, `configs/fcos/fcos_R_50_FPN_1x.yaml`)
- **Reference implementation:** torchvision `fcos_resnet50_fpn`
  <https://github.com/pytorch/vision/blob/main/torchvision/models/detection/fcos.py>
- **Further reading:** Zhi Tian, Chunhua Shen, Hao Chen, Tong He, "FCOS: a simple and strong
  anchor-free object detector", TPAMI 2020, <https://arxiv.org/abs/2006.09214>; Shifeng Zhang et
  al., "Bridging the gap between anchor-based and anchor-free detection via adaptive training
  sample selection", CVPR 2020, <https://arxiv.org/abs/1912.02424>
