---
name: RetinaNet
aliases: [Focal Loss detector]
authors: [Tsung-Yi Lin, Priya Goyal, Ross Girshick, Kaiming He, Piotr Dollár]
organization: [Facebook AI Research]
published: 2017-08-07
venue: ICCV 2017
field: vision/detection
tags: [cnn, one-stage-detector, focal-loss, feature-pyramid, anchors, nms]
parameters:
  RetinaNet ResNet-50-FPN (Detectron, with frozen BN affine): 38.0M
  torchvision RetinaNet ResNet-50-FPN (COCO): 34.1M
license: Apache-2.0 (Detectron)
sinnd: faithful
---

# RetinaNet

RetinaNet is a one-stage detector of dense anchors on a feature pyramid, trained with the focal
loss, a cross entropy that down-weights easy examples. It was the first one-stage detector to
match two-stage detectors in accuracy (39.1 AP on COCO with ResNet-101-FPN), and focal loss and
its head design became standard in dense detection.

## Purpose and applications

One-stage detectors evaluate about 100k anchors per image, almost all easy background. Their
summed loss swamps the few objects, so earlier one-stage detectors trailed two-stage ones, which
filter candidates with a proposal stage and sample balanced mini-batches. RetinaNet asks whether
the imbalance, not the single stage, is the problem, and fixes the loss instead. It is used as a
strong general-purpose detector, for aerial and medical images with many small objects, and its
focal loss is used far beyond detection (segmentation, classification with imbalanced labels).

## Key innovations

- **Focal loss**: `FL(p_t) = -α_t (1 - p_t)^γ log(p_t)` with γ = 2 and α = 0.25; the factor
  `(1 - p_t)^γ` makes well-classified examples contribute almost nothing, so training uses all
  anchors without sampling or hard negative mining.
- **Prior initialization**: the classification bias starts at `-log((1 - π) / π)` with π = 0.01,
  so the many background anchors do not destabilize early training.
- **Dense head on a pyramid**: two shared subnets of four 3x3 convolutions (256 channels) on P3 to
  P7, one for per-class sigmoid scores, one for class-agnostic box deltas, with 9 anchors per
  position (3 scales per octave, 3 aspect ratios).

## Architecture

ResNet-50 (reference variant) feeds an FPN with levels P3 to P5 from C3 to C5; P6 is a 3x3
stride-2 convolution of C5 and P7 one of ReLU(P6), all with 256 channels. Anchors have areas of
32² to 512² on P3 to P7, scaled by 2^0, 2^(1/3), 2^(2/3), with ratios 1:2, 1:1, 2:1. The
classification subnet ends in a 3x3 convolution with 9 x 80 sigmoid outputs, the box subnet in
one with 9 x 4 deltas. At test time Detectron keeps per level the best 1000 (anchor, class) pairs
with a score above 0.05 (no threshold on P7), decodes them, applies per-class NMS at IoU 0.5 over
all levels and keeps the best 100 detections. Reference variant: Detectron
`retinanet_R-50-FPN_1x`.

| Stage | Operation | Output shape |
|---|---|---|
| Input | mean-subtracted BGR image, 800x1216 padded to a multiple of 128 | `[1, 3, 896, 1280]` |
| C3 to C5 | ResNet-50 stages | `[1, 512, 112, 160]` ... `[1, 2048, 28, 40]` |
| P3 to P7 | FPN P3 to P5, strided convolutions for P6 and P7 | `[1, 256, 112, 160]` ... `[1, 256, 7, 10]` |
| Subnets | shared towers per level | `[1, 720, H, W]`, `[1, 36, H, W]` |
| Candidates | per level 1000 best pairs above 0.05, decoding | `[_, 4]` per level |
| Output | per-class NMS 0.5, best 100 | boxes `[_, 4]`, scores, labels `[_]` |

## Features

- Single network, one pass; any input size (Detectron pads to a multiple of 128 for P7).
- Class scores are independent sigmoids, so one anchor can score several classes.
- Released in Detectron with ResNet-50/101 and ResNeXt backbones; reimplemented in Detectron2,
  torchvision (`retinanet_resnet50_fpn`, v2), MMDetection and TensorFlow Object Detection API.

## Compute and data

- **Training data:** COCO trainval35k, ImageNet-pre-trained backbone; images resized to a shorter
  side of 800 (multi-scale for the best models).
- **Training cost:** SGD on 8 GPUs with 16 images per batch, 90k iterations; Detectron
  `retinanet_R-50-FPN_1x` trains in 12.1 hours on 8 P100 GPUs and takes 0.125 s per image.
- **Results:** ResNet-101-FPN: 39.1 AP and 59.1 AP50 on COCO test-dev at 5 fps; Detectron
  `retinanet_R-50-FPN_1x`: 35.7 box AP on COCO minival.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| RetinaNet ResNet-101 / ResNeXt-101 | 2017 | deeper backbones, larger input and multi-scale training | — |
| torchvision RetinaNet | 2020 | PyTorch-style ResNet-50 with frozen BN, P6 from P5 instead of C5 | — |
| torchvision RetinaNet v2 | 2022 | GIoU box loss, group normalization in the heads, P6 from C5 | — |
| FCOS | 2019 | anchor-free per-pixel boxes with centerness instead of anchors | [FCOS](fcos.md) |
| EfficientDet | 2019 | BiFPN neck and compound scaling around the RetinaNet head and focal loss | [EfficientDet](efficientdet.md) |
| ATSS / GFL | 2019 | adaptive positive selection; quality focal loss and distribution regression | — |

## Lineage

- **Predecessors:** [FPN](fpn.md), [SSD](ssd.md), [Faster R-CNN](faster-r-cnn.md) (anchors, RPN),
  [YOLO](yolo.md), [ResNet](resnet.md).
- **Successors:** [FCOS](fcos.md), [EfficientDet](efficientdet.md), [DETR](detr.md) (focal loss
  for classification in later variants), [Ultralytics YOLO](ultralytics-yolo.md) (dense heads with
  quality losses).

## Strengths and weaknesses

### Strengths

- One-stage simplicity with two-stage accuracy: 39.1 AP against 36.2 for Faster R-CNN with FPN
  and ResNet-101 on COCO test-dev.
- All anchors take part in training without sampling heuristics; the loss is easy to reuse.
- Shared heads over the pyramid handle a wide range of scales.

### Weaknesses

- Heavy dense heads: four 256-channel convolutions per subnet on every level dominate the compute
  at high resolution, so it runs at about 5 fps.
- Anchor design and IoU-based assignment (0.5 and 0.4) are hand-set; anchor-free and adaptive
  assignment later removed them.
- Still needs NMS and per-class thresholds at test time.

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

layer ResNetFPN(img: [N, 3, H, W]) -> (p3, p4, p5, p6, p7) {
    """
    ResNet-50 with the feature pyramid P3 to P5 (lateral 1x1 convolutions, nearest 2x upsampling,
    3x3 output convolutions) and the extra levels P6 = 3x3/2 convolution of C5, P7 = 3x3/2
    convolution of ReLU(P6); 256 channels.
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
    p6 = Conv(c5, out=256, kernel=3, stride=2, pad=:same)
    p7 = Conv(ReLU(p6), out=256, kernel=3, stride=2, pad=:same)
}

layer RetinaHead(x: [N, 256, H, W]; classes: int) -> (probs, deltas) {
    """
    Classification and box subnets shared by all levels: four 3x3 convolutions with ReLU each,
    then sigmoid class probabilities and class-agnostic box deltas of 9 anchors.
    """
    c = x
    b = x
    for i in 0:4 {
        c = ReLU(Conv(c, out=256, kernel=3, pad=:same))
    }
    for i in 0:4 {
        b = ReLU(Conv(b, out=256, kernel=3, pad=:same))
    }
    probs = sigmoid(Conv(c, out=9 * classes, kernel=3, pad=:same))
    deltas = Conv(b, out=36, kernel=3, pad=:same)
}

layer Candidates(probs: [1, P, H, W], deltas: [1, 36, H, W];
                 level: int, classes: int, thresh: float, scale: float, height: float,
                 width: float)
    -> (boxes, scores, labels) {
    """
    The 1000 best (anchor, class) pairs of one level with a probability above `thresh`, their
    decoded boxes in original image coordinates and their classes. Anchors are those of
    Detectron's `_create_cell_anchors`: sizes 4 * stride * 2^(octave / 3), ratios 1, 2, 1/2.
    """
    let stride = 2^level
    # Detectron's rounded base widths and heights of the ratios 1, 2 and 1/2 at this stride
    let bases = (((8, 8), (6, 12), (11, 6)), ((16, 16), (11, 22), (23, 12)),
                 ((32, 32), (23, 46), (45, 22)), ((64, 64), (45, 90), (91, 46)),
                 ((128, 128), (91, 182), (181, 90)))
    let ws = for a in 0:9 {
        yield bases[level - 3][a % 3][0] * 4 * exp(log(2.0) * (a ÷ 3) / 3)
    }
    let hs = for a in 0:9 {
        yield bases[level - 3][a % 3][1] * 4 * exp(log(2.0) * (a ÷ 3) / 3)
    }
    half_w = 0.5 * (const(ws) - 1.0)
    half_h = 0.5 * (const(hs) - 1.0)
    let center = (stride - 1) / 2.0
    cells = Stack(center - half_w, center - half_h, center + half_w, center + half_h, axis=-1)
    let K = 9 * H * W
    let xs = for i in 0:W {
        yield 1.0 * stride * i
    }
    let ys = for i in 0:H {
        yield 1.0 * stride * i
    }
    sx = Expand(Reshape(const(xs), [1, W]), [H, W])
    sy = Expand(Reshape(const(ys), [H, 1]), [H, W])
    shifts = Reshape(Stack(sx, sy, sx, sy, axis=-1), [1, H, W, 4])
    anchors = Reshape(shifts .+ Reshape(cells, [9, 1, 1, 4]), [K, 4])  # anchor, y, x
    p = Rearrange(probs, [1, (A, classes), H, W], [1, classes, (A, H, W)])
    # NMS at IoU 1 suppresses nothing: it lists (class, anchor) pairs above `thresh` by score
    above = NonMaxSuppression(Unsqueeze(anchors, axis=0), p, max_boxes=1000, iou_threshold=1.0,
                              score_threshold=thresh)
    s = Gather(Reshape(p, [classes * K]), above[:, 1] * K + above[:, 2])
    best = NonMaxSuppression(Unsqueeze(Gather(anchors, above[:, 2]), axis=0),
                             Reshape(s, [1, 1, _]), max_boxes=1000, iou_threshold=1.0)
    index = Gather(above[:, 2], best[:, 2])
    scores = Gather(s, best[:, 2])
    labels = Gather(above[:, 1], best[:, 2])
    a = Gather(anchors, index)
    d = Gather(Rearrange(deltas, [1, (A, F), H, W], [(A, H, W), F]), index)
    w = a[:, 2:3] - a[:, 0:1] + 1.0
    h = a[:, 3:4] - a[:, 1:2] + 1.0
    cx = d[:, 0:1] .* w .+ (a[:, 0:1] + 0.5 * w)
    cy = d[:, 1:2] .* h .+ (a[:, 1:2] + 0.5 * h)
    pw = exp(min(d[:, 2:3], log(1000.0 / 16))) .* w
    ph = exp(min(d[:, 3:4], log(1000.0 / 16))) .* h
    found = Concat(cx - 0.5 * pw, cy - 0.5 * ph, cx + 0.5 * pw - 1.0, cy + 0.5 * ph - 1.0, axis=-1)
    boxes = max(min(found / scale, const((width - 1, height - 1, width - 1, height - 1))), 0.0)
}

model RetinaNet(img: [1, 3, 896, 1280]; classes: int = 80, scale: float = 2.0)
    -> (boxes, scores, labels) {
    """
    RetinaNet ResNet-50-FPN (Detectron `retinanet_R-50-FPN_1x`) for one mean-subtracted BGR image
    resized by `scale` so that its shorter side is 800 (800x1216) and zero-padded to a multiple
    of 128. Detections are in original image coordinates, labels from 1.
    """
    let (height, width) = (800.0 / scale, 1216.0 / scale)
    (p3, p4, p5, p6, p7) = ResNetFPN(img)
    let head = RetinaHead(; classes)
    (c3, d3) = head(p3)
    (c4, d4) = head(p4)
    (c5, d5) = head(p5)
    (c6, d6) = head(p6)
    (c7, d7) = head(p7)
    (b3, s3, l3) = Candidates(c3, d3; level=3, thresh=0.05, classes, scale, height, width)
    (b4, s4, l4) = Candidates(c4, d4; level=4, thresh=0.05, classes, scale, height, width)
    (b5, s5, l5) = Candidates(c5, d5; level=5, thresh=0.05, classes, scale, height, width)
    (b6, s6, l6) = Candidates(c6, d6; level=6, thresh=0.05, classes, scale, height, width)
    # the coarsest level has no threshold (0.0)
    (b7, s7, l7) = Candidates(c7, d7; level=7, thresh=0.0, classes, scale, height, width)
    found = Concat(b3, b4, b5, b6, b7, axis=0)
    probs = Concat(s3, s4, s5, s6, s7, axis=0)
    owner = Concat(l3, l4, l5, l6, l7, axis=0)
    # per-class NMS at IoU 0.5 over all levels, on inclusive pixels (x2 + 1, y2 + 1)
    per_class = Where(Unsqueeze(owner, axis=0) .== Reshape(arange(classes), [classes, 1]),
                      Unsqueeze(probs, axis=0), 0.0)
    kept = NonMaxSuppression(Unsqueeze(found .+ const((0.0, 0.0, 1.0, 1.0)), axis=0),
                             Unsqueeze(per_class, axis=0), max_boxes=5000, iou_threshold=0.5,
                             score_threshold=0.0)
    s = Gather(probs, kept[:, 2])
    # the 100 best detections of the image, by score
    top = NonMaxSuppression(Unsqueeze(Gather(found, kept[:, 2]), axis=0), Reshape(s, [1, 1, _]),
                            max_boxes=100, iou_threshold=1.0)
    boxes = Gather(Gather(found, kept[:, 2]), top[:, 2])
    scores = Gather(s, top[:, 2])
    labels = Gather(kept[:, 1], top[:, 2]) + 1
}
```

- **Fidelity:** faithful: the test-time network of Detectron `retinanet_R-50-FPN_1x` (MSRA
  ResNet-50 with AffineChannel, FPN with `EXTRA_CONV_LEVELS`, `add_fpn_retinanet_outputs`) with
  `test_retinanet.im_detect_bbox` (`INFERENCE_TH` 0.05 and none on P7, `PRE_NMS_TOP_N` 1000 per
  level, NMS 0.5, 100 detections): 37,968,692 parameters. The cell anchors follow
  `_create_cell_anchors` and `generate_anchors` (the rounded base sizes are a table, the octave
  scales are computed); decoding follows `bbox_transform` with deltas clipped at log(1000/16), and
  the NMS boxes get `x2 + 1` and `y2 + 1` for Detectron's inclusive-pixel IoU. Detectron selects
  the best (anchor, class) pairs from flat indices; here `NonMaxSuppression` at IoU 1, which
  suppresses nothing, lists the pairs above the threshold by class and anchor (at most 1000 per
  class, enough for the best 1000 overall), and a second one sorts them. With scaled random
  weights, the ONNX export gives the same 100 detections as a transcription of the Detectron
  pipeline (largest difference 1.6e-3 with boxes in the hundreds of pixels). Left out: resizing,
  padding and mean subtraction, and training (anchor matching, focal and smooth L1 losses).
- **Std ops:** `Conv`, `ReLU`, `MaxPool`, `Resize` (nearest), `sigmoid`, `Reshape`, `Rearrange`,
  `Expand`, `Stack`, `Concat`, `Unsqueeze`, `const`, `arange`, `Where`, `exp`, `log`, `min`, `max`,
  `Gather`, `NonMaxSuppression`.
- **Local layers:** `ConvAffine`, `Stage`, `ResNetFPN`, `RetinaHead` (one shared instance for all
  levels), `Candidates` (anchors, selection and decoding of one level).
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Tsung-Yi Lin, Priya Goyal, Ross Girshick, Kaiming He, Piotr Dollár, "Focal loss for
  dense object detection", ICCV 2017. <https://arxiv.org/abs/1708.02002>
- **Code:** <https://github.com/facebookresearch/Detectron> (`detectron/modeling/retinanet_heads.py`,
  `detectron/core/test_retinanet.py`)
- **Reference implementation:** torchvision `retinanet_resnet50_fpn`
  <https://github.com/pytorch/vision/blob/main/torchvision/models/detection/retinanet.py>
- **Further reading:** Zhi Tian, Chunhua Shen, Hao Chen, Tong He, "FCOS: fully convolutional
  one-stage object detection", ICCV 2019, <https://arxiv.org/abs/1904.01355>
