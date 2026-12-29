---
name: Ultralytics YOLO
aliases: [YOLOv8, YOLO11, YOLO12]
authors: [Glenn Jocher, Ayush Chaurasia, Jing Qiu]
organization: [Ultralytics]
published: 2023-01-10
field: vision/detection
fields: [vision/segmentation, vision/dense]
tags: [cnn, one-stage-detector, anchor-free, decoupled-head, csp, feature-pyramid, distribution-focal-loss, nms]
parameters:
  YOLOv8n: 3.2M
  YOLOv8s: 11.2M
  YOLOv8m: 25.9M
  YOLOv8l: 43.7M
  YOLOv8x: 68.2M
  YOLO11n: 2.6M
compute:
  YOLOv8n: 8.7 GFLOPs @ 640² (as reported by Ultralytics)
  YOLOv8x: 257.8 GFLOPs @ 640² (as reported by Ultralytics)
license: AGPL-3.0 or Ultralytics Enterprise license (code and weights)
sinnd: faithful
---

# Ultralytics YOLO

YOLOv8 is the anchor-free YOLO of Ultralytics: a CSP backbone with `C2f` blocks, a PAN neck and
a decoupled head that predicts per location the class scores and the four side distances of the
box as discrete distributions (distribution focal loss). Released as a pip package with training,
export and five model sizes, it and its successors YOLO11 and YOLO12 became the most widely used
real-time detectors.

## Purpose and applications

Real-time object detection on GPUs, CPUs and edge devices, with one code base and one model
family that also covers instance segmentation, pose estimation, oriented boxes and classification.
The models are trained on COCO and fine-tuned on custom data sets; they are exported to ONNX,
TensorRT, OpenVINO, CoreML, TFLite and others, and are used in industry, robotics, video
analytics and as the detector of many downstream projects (YOLO-World builds on YOLOv8).

## Key innovations

- **`C2f` block**: a CSP block whose 1x1 convolution is split in two halves; a chain of
  bottlenecks runs on one half and the outputs of all bottlenecks are concatenated with both
  halves before the closing 1x1 convolution, a richer gradient flow than the `C3` block of
  YOLOv5.
- **Anchor-free decoupled head with distribution focal loss**: separate box and class branches
  per level; each side distance `(l, t, r, b)` is the expectation of a softmax over 16 bins
  (`reg_max`), decoded around the anchor point at the cell center and scaled by the stride. One
  prediction per location replaces the three anchors of YOLOv5.
- **Training recipe**: task-aligned assignment (top 10 locations by `score^0.5 * IoU^6`), binary
  cross-entropy for classes, CIoU and distribution focal loss for boxes (gains 0.5, 7.5, 1.5), no
  objectness branch, mosaic augmentation switched off for the last 10 epochs.

## Architecture

The backbone has five stride-2 convolutions (to stride 32) with `C2f` blocks after the last four
(with residual bottlenecks) and SPPF (three chained 5x5 max poolings) on top. The PAN neck goes
top-down with nearest upsampling and concatenation, then bottom-up with stride-2 convolutions,
using `C2f` blocks without residuals, and gives P3, P4 and P5. Every level has its own head: a box
branch (two 3x3 convolutions and a 1x1 to 64 = 4 x 16 channels) and a class branch (two 3x3
convolutions and a 1x1 to the classes); the convolutions are `ConvBNSiLU` = convolution, batch
normalization (eps 1e-3) and SiLU. At test time the box distributions are reduced to distances
(DFL), the boxes decoded, and each location keeps its best class if its probability is above
`conf` (0.25 in predict mode); class-wise NMS at IoU 0.7 and the best 300 follow. Sizes n, s, m,
l, x scale the depth by 0.33, 0.33, 0.67, 1, 1 and the width by 0.25, 0.5, 0.75, 1, 1.25 with a
channel cap. Reference variant: YOLOv8n at 640.

| Stage | Operation | Output shape |
|---|---|---|
| Input | letterboxed RGB image in [0, 1], gray padding | `[1, 3, 640, 640]` |
| Stem | two 3x3/2 `ConvBNSiLU` | `[1, 32, 160, 160]` |
| C3 to C5 | stride-2 `ConvBNSiLU` + `C2f` (1, 2, 2, 1 bottlenecks), SPPF | `[1, 64, 80, 80]`, `[1, 128, 40, 40]`, `[1, 256, 20, 20]` |
| PAN | top-down and bottom-up `C2f` | P3 `[1, 64, 80, 80]`, P4 `[1, 128, 40, 40]`, P5 `[1, 256, 20, 20]` |
| Head | per level box (64) and class (80) branches, DFL, decoding | boxes `[1, 8400, 4]`, probabilities `[1, 80, 8400]` |
| Output | best class above 0.25, class-wise NMS 0.7, best 300 | boxes `[_, 4]`, scores, labels `[_]` |

## Features

- Any input size that is a multiple of 32 (640 by default); predict mode letterboxes to the
  smallest such rectangle, export to a fixed square.
- Pre-trained COCO weights for five sizes, and for segmentation, pose, oriented boxes and
  classification variants of the same backbone.
- Python package and command line (`yolo predict`, `yolo train`, `yolo export`) with export to
  ONNX, TensorRT, OpenVINO, CoreML, TFLite, NCNN and more; INT8 quantization through the export
  targets.
- Plain convolutions, batch normalization and SiLU only: fuses conv and batch normalization at
  export, friendly to accelerators.

## Compute and data

- **Training data:** COCO train2017 (80 classes), trained from scratch.
- **Training cost:** not reported for YOLOv8; YOLOv10, which follows its recipe, trains from
  scratch for 500 epochs with SGD (momentum 0.937, learning rate 0.01 decaying linearly to 1e-4).
- **Results:** mAP val 50-95 on COCO val2017 at 640: YOLOv8n 37.3, s 44.9, m 50.2, l 52.9, x 53.9
  (0.99 to 3.53 ms on an A100 with TensorRT); YOLO11n 39.5; YOLO12n 40.6; YOLOv10-N 38.5
  without NMS.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| YOLOv8 s/m/l/x | 2023 | depth and width multipliers (0.33/0.5, 0.67/0.75, 1/1, 1/1.25), channel caps 1024, 768, 512, 512 | — |
| YOLOv8-seg, -pose, -obb, -cls | 2023 | the backbone and neck with mask prototypes, keypoint, rotated-box or classification heads | — |
| YOLOv10 | 2024 | consistent dual assignments: an extra one-to-one head used at test time without NMS; spatial-channel decoupled downsampling (`SCDown`), compact inverted blocks, partial self-attention (`PSA`) | — |
| YOLO11 | 2024 | `C3k2` blocks, `C2PSA` attention block after SPPF, depthwise convolutions in the class branch; YOLO11n 2.6M parameters, 39.5 mAP | — |
| YOLO12 | 2025 | attention-centric: area attention (feature map split into 4 areas), R-ELAN blocks (`A2C2f`) with scaled residuals, 7x7 separable position perceiver; YOLO12n 40.6 mAP | — |
| YOLO-World | 2024 | YOLOv8 with a CLIP text encoder and text-guided neck for open-vocabulary detection | [YOLO-World](yolo-world.md) |

## Lineage

- **Predecessors:** [YOLO](yolo.md) (v3 head and Darknet ideas, via YOLOv5's CSP backbone and
  PAN neck), [FCOS](fcos.md) (per-location side distances without anchors), GFL (distribution
  focal loss), TOOD (task-aligned assignment), [Feature Pyramid Network](fpn.md).
- **Successors:** YOLOv9, YOLOv10, YOLO11, YOLO12, YOLO26 (NMS-free),
  [YOLO-World](yolo-world.md), [RT-DETR](rt-detr.md) (an end-to-end real-time detector measured
  against it).

## Strengths and weaknesses

### Strengths

- Strong speed and accuracy trade-off for its size: YOLOv8n reaches 37.3 mAP with 3.2M
  parameters and 8.7 GFLOPs.
- Only convolutions, batch normalization, SiLU, pooling and upsampling: exports and quantizes to
  practically every runtime.
- One maintained package for training, validation, tracking and export, with segmentation and
  pose heads on the same model.

### Weaknesses

- Needs NMS (and a score threshold) at test time; its cost and the IoU threshold matter for
  latency and crowded scenes (removed by YOLOv10 and YOLO26).
- No paper: architecture and recipe are defined by the code, which changes between package
  versions.
- AGPL-3.0 license: commercial closed-source use requires an Enterprise license.
- Small objects below stride 8 and dense crowds stay hard with three levels and one prediction
  per location.

## SiNND

```sinnd
import std.nn

layer ConvBNSiLU(x: [N, C, H, W]; out: int, kernel: int = 1, stride: int = 1) -> (y) {
    """Convolution without bias, batch normalization (eps 1e-3) and SiLU (ultralytics `ConvBNSiLU`)."""
    y = Conv(x; out, kernel, stride, pad=kernel ÷ 2, use_bias=false)
    y = SiLU(BatchNorm(y, eps=1e-3))
}

layer Bottleneck(x: [N, C, H, W]; shortcut: bool) -> (y: [N, C, H, W]) {
    """Two 3x3 convolutions, with a residual connection in the backbone."""
    y = ConvBNSiLU(ConvBNSiLU(x, out=C, kernel=3), out=C, kernel=3)
    if shortcut {
        y = x + y
    }
}

layer C2f(x: [N, C, H, W]; out: int, blocks: int, shortcut: bool) -> (y) {
    """
    CSP bottleneck with two convolutions (`C2f`): a 1x1 convolution split into two halves, a
    chain of bottlenecks on the second half, and a 1x1 convolution over the concatenation of both
    halves and the output of every bottleneck.
    """
    let c = out / 2
    (a, b) = Split(ConvBNSiLU(x, out=2 * c), (c, c), axis=1)
    t = b
    chain = for i in 0:blocks {
        t = Bottleneck(t; shortcut)
        yield t
    }
    y = ConvBNSiLU(Concat(a, b, chain..., axis=1); out)
}

layer SPPF(x: [N, C, H, W]; out: int) -> (y) {
    """Spatial pyramid pooling, fast: three chained 5x5 max poolings of a halved 1x1 convolution."""
    a = ConvBNSiLU(x, out=C / 2)
    b = MaxPool(a, kernel=5, stride=1, pad=:same)
    c = MaxPool(b, kernel=5, stride=1, pad=:same)
    d = MaxPool(c, kernel=5, stride=1, pad=:same)
    y = ConvBNSiLU(Concat(a, b, c, d, axis=1); out)
}

layer DetectLevel(x: [N, C, H, W]; classes: int, width: int, stride: int, bins: int = 16)
    -> (boxes: [N, L, 4], probs: [N, classes, L]) {
    """
    Decoupled head of one level: a box branch and a class branch of two 3x3 convolutions and a
    1x1 prediction each; the class branch has `width` channels. Every side distance `(l, t, r, b)` of a location is the expectation of a
    softmax over `bins` distances 0 to 15 (distribution focal loss, `DFL`); the box is decoded
    around the anchor point at the cell center and scaled by the stride.
    """
    let L = H * W
    box = Conv(ConvBNSiLU(ConvBNSiLU(x, out=4 * bins, kernel=3), out=4 * bins, kernel=3), out=4 * bins,
               kernel=1)
    cls = Conv(ConvBNSiLU(ConvBNSiLU(x, out=width, kernel=3), out=width, kernel=3), out=classes, kernel=1)
    let steps = for i in 0:bins {
        yield 1.0 * i
    }
    spread = Softmax(Reshape(box, [N, 4, bins, L]), axis=2)
    dist = Sum(spread .* Reshape(const(steps), [bins, 1]), axes=2)            # [N, 4, L]
    let xs = for i in 0:W {
        yield i + 0.5
    }
    let ys = for i in 0:H {
        yield i + 0.5
    }
    ax = Reshape(Expand(Reshape(const(xs), [1, W]), [H, W]), [1, L])
    ay = Reshape(Expand(Reshape(const(ys), [H, 1]), [H, W]), [1, L])
    anchors = Concat(ax, ay, axis=0)                                         # [2, L]
    corners = Concat(anchors .- dist[:, 0:2], anchors .+ dist[:, 2:4], axis=1) * stride
    boxes = corners'
    probs = Reshape(sigmoid(cls), [N, classes, L])
}

model YOLOv8(img: [1, 3, 640, 640];
             classes: int = 80, conf: float = 0.25, iou: float = 0.7, max_det: int = 300,
             gain: float = 1.0, pad: (float, float) = (0.0, 80.0),
             size: (float, float) = (640.0, 480.0))
    -> (boxes, scores, labels) {
    """
    YOLOv8n at 640 (ultralytics predict path) for one letterboxed RGB image in [0, 1], padded
    with gray to 640x640. `gain` and `pad` undo the letterbox to the original image of `size`
    (width, height); boxes are `(x1, y1, x2, y2)` in its pixels, labels from 0.
    """
    x = ConvBNSiLU(img, out=16, kernel=3, stride=2)                                # P1/2
    x = ConvBNSiLU(x, out=32, kernel=3, stride=2)                                  # P2/4
    x = C2f(x, out=32, blocks=1, shortcut=true)
    x = ConvBNSiLU(x, out=64, kernel=3, stride=2)                                  # P3/8
    c3 = C2f(x, out=64, blocks=2, shortcut=true)
    x = ConvBNSiLU(c3, out=128, kernel=3, stride=2)                                # P4/16
    c4 = C2f(x, out=128, blocks=2, shortcut=true)
    x = ConvBNSiLU(c4, out=256, kernel=3, stride=2)                                # P5/32
    c5 = SPPF(C2f(x, out=256, blocks=1, shortcut=true), out=256)
    # PAN neck: top-down, then bottom-up
    t4 = C2f(Concat(Resize(c5, scale=(2, 2)), c4, axis=1), out=128, blocks=1, shortcut=false)
    p3 = C2f(Concat(Resize(t4, scale=(2, 2)), c3, axis=1), out=64, blocks=1, shortcut=false)
    p4 = C2f(Concat(ConvBNSiLU(p3, out=64, kernel=3, stride=2), t4, axis=1), out=128, blocks=1,
             shortcut=false)
    p5 = C2f(Concat(ConvBNSiLU(p4, out=128, kernel=3, stride=2), c5, axis=1), out=256, blocks=1,
             shortcut=false)
    # class branches: max(channels of P3, min(classes, 100)) channels on all levels
    let width = max(64, min(classes, 100))
    (b3, s3) = DetectLevel(p3; classes, width, stride=8)
    (b4, s4) = DetectLevel(p4; classes, width, stride=16)
    (b5, s5) = DetectLevel(p5; classes, width, stride=32)
    found = Concat(b3, b4, b5, axis=1)                                       # [1, 8400, 4]
    probs = Concat(s3, s4, s5, axis=2)                                       # [1, classes, 8400]
    # one label per box (the best class), then class-wise NMS as with class offsets
    best = Max(probs, axes=1)
    label = ArgMax(probs, axis=1)
    single = Where(Reshape(arange(classes), [1, classes, 1]) .== Unsqueeze(label, axis=1),
                   Unsqueeze(best, axis=1), 0.0)
    kept = NonMaxSuppression(found, single, max_boxes=8400, iou_threshold=iou,
                             score_threshold=conf)
    s = Gather(Reshape(best, [8400]), kept[:, 2])
    # the `max_det` best detections, by score
    top = NonMaxSuppression(Unsqueeze(Gather(found[0], kept[:, 2]), axis=0), Reshape(s, [1, 1, _]),
                            max_boxes=max_det, iou_threshold=1.0)
    picked = Gather(kept[:, 2], top[:, 2])
    shift = const((pad[0], pad[1], pad[0], pad[1]))
    limits = const((size[0], size[1], size[0], size[1]))
    boxes = max(min((Gather(found[0], picked) .- shift) / gain, limits), 0.0)
    scores = Gather(s, top[:, 2])
    labels = Gather(Reshape(label, [8400]), picked)
}
```

- **Fidelity:** faithful: the predict path of the ultralytics package (v8.2.0, `yolov8.yaml` at
  scale `n`) for a 640x640 letterboxed input as exported with a fixed size, with
  `non_max_suppression` (`conf` 0.25, `iou` 0.7, `max_det` 300, single label per box) and
  `scale_boxes` back to the original image: 3,157,184 parameters, plus the 16 fixed weights of the
  `DFL` convolution (here a constant), which gives the reported 3,157,200. The class offsets of the
  ultralytics NMS (`class * 7680`) make it a class-wise NMS, which `NonMaxSuppression` does
  directly; a second one at IoU 1 sorts the kept boxes by score for the `max_det` cut. Boxes are
  decoded straight to corners instead of through `(x, y, w, h)`. With scaled random weights the
  ONNX export gives the same detections as an own transcription of the ultralytics code on COCO
  val2017 image 39769 (largest difference 5e-3 in boxes of hundreds of pixels and 2.4e-5 in
  scores; only boxes of equal scores may change places). Left out: letterbox resizing and
  padding, and training (task-aligned assignment, BCE, CIoU and DFL losses).
- **Std ops:** `Conv`, `BatchNorm`, `SiLU`, `MaxPool`, `Resize` (nearest), `Split`, `Concat`,
  `Softmax`, `Sum`, `sigmoid`, `Reshape`, `Expand`, `Unsqueeze`, `const`, `arange`, `Max`, `ArgMax`,
  `Where`, `min`, `max`, `Gather`, `NonMaxSuppression`.
- **Local layers:** `ConvBNSiLU`, `Bottleneck`, `C2f`, `SPPF`, `DetectLevel` (head, DFL and decoding of
  one level).
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** none; Glenn Jocher, Ayush Chaurasia, Jing Qiu, "Ultralytics YOLOv8", software,
  version 8.0.0, 2023. <https://docs.ultralytics.com/models/yolov8/>
- **Code:** <https://github.com/ultralytics/ultralytics> (`ultralytics/cfg/models/v8/yolov8.yaml`,
  `ultralytics/nn/modules/block.py`, `ultralytics/nn/modules/head.py`, `ultralytics/utils/ops.py`,
  tag `v8.2.0`)
- **Reference implementation:** Ultralytics model docs and checkpoints
  <https://docs.ultralytics.com/models/yolo11/>
- **Further reading:** Ao Wang et al., "YOLOv10: real-time end-to-end object detection", NeurIPS
  2024, <https://arxiv.org/abs/2405.14458>; Yunjie Tian, Qixiang Ye, David Doermann, "YOLOv12:
  attention-centric real-time object detectors", NeurIPS 2025,
  <https://arxiv.org/abs/2502.12524>
