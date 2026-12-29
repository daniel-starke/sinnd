---
name: YOLO
aliases: [You Only Look Once, YOLOv1, YOLOv2, YOLO9000, YOLOv3, YOLOv4, YOLOv7]
authors: [Joseph Redmon, Santosh Divvala, Ross Girshick, Ali Farhadi]
organization: [University of Washington, Allen Institute for AI, Facebook AI Research]
published: 2015-06-08
venue: CVPR 2016
field: vision/detection
tags: [cnn, one-stage-detector, real-time, anchors, multi-scale, nms, darknet]
parameters:
  YOLOv3-416 Darknet-53 (COCO): 61.9M
  YOLOv4 (640): 64.4M
  YOLOv7: 36.9M
  YOLOv7-E6E: 151.7M
compute:
  YOLOv3-320: 38.97 BFLOPs @ 320²
  YOLOv3-416: 65.86 BFLOPs @ 416²
  YOLOv3-608: 140.69 BFLOPs @ 608²
  YOLOv7-E6E: 843.2 GFLOPs @ 1280²
license: Public domain (Darknet, YOLO LICENSE)
sinnd: faithful
---

# YOLO

YOLO ("you only look once") frames detection as one regression from the whole image to boxes and
class probabilities on a grid, computed by a single convolutional network in one pass. It made
detection real-time (45 fps for v1) and, through v2 (anchors, Darknet-19), v3 (Darknet-53,
three scales) and the later v4 and v7 by other authors, became the most widely deployed family
of one-stage detectors.

## Purpose and applications

Detectors before YOLO ran a classifier on many proposals or sliding windows (R-CNN, DPM), which
was slow and saw only local context. YOLO looks at the full image once and predicts all boxes
together, trading some localization accuracy for an order of magnitude in speed. It is used for
real-time detection on video, robotics, drones, surveillance, autonomous driving and embedded
devices; the Darknet versions are the basis of the later Ultralytics models
([Ultralytics YOLO](ultralytics-yolo.md)).

## Key innovations

- **Detection as one regression (v1)**: an S x S grid (7 x 7) where each cell predicts B boxes
  with confidences and one set of class probabilities, a 7 x 7 x 30 output for PASCAL VOC; one
  network evaluation per image, trained end to end with a sum-squared error.
- **Dimension clusters and direct location prediction (v2)**: anchor boxes from k-means on the
  training boxes; the center is a sigmoid offset inside its cell (`bx = σ(tx) + cx`) and the size
  scales the prior by `exp(t)`, which keeps training stable.
- **Multi-scale training (v2)**: the input size changes every few batches (320 to 608), so one
  network trades speed for accuracy at test time.
- **Three prediction scales (v3)**: like a feature pyramid, the 13x13 output is upsampled and
  concatenated with earlier maps for 26x26 and 52x52 predictions, three anchors each.
- **Logistic objectness and multi-label classes (v3)**: independent sigmoid classifiers with
  binary cross-entropy instead of a softmax; each ground-truth object is assigned to one prior.
- **Darknet-53 (v3)**: a 53-layer backbone of 3x3 and 1x1 convolutions with residual shortcuts and
  strided convolutions instead of pooling; ResNet-101 accuracy at 1.5x the speed.

## Architecture

YOLOv3 (reference variant, 416x416, COCO): Darknet-53 has a 3x3 stem and five stages, each a
strided 3x3 convolution followed by 1, 2, 8, 8 and 4 residual blocks (1x1 to half the channels,
3x3 back); every convolution has batch normalization and a leaky ReLU with slope 0.1. The detection
head on the stride-32 map has five alternating 1x1 and 3x3 layers, then a 3x3 layer and a linear
1x1 prediction of 3 x (4 + 1 + 80) = 255 channels. The fifth layer's output is reduced by a 1x1
convolution, upsampled by 2 (nearest), concatenated with the last map of the 512-channel stage
and passed through the same kind of head; this repeats once more with the 256-channel stage.
Each of the 10647 predictions decodes to a box from its cell and anchor, an objectness and 80
class probabilities; the class scores are objectness times class probability. At test time
Darknet keeps scores above 0.5 and applies per-class NMS at IoU 0.45.

| Stage | Operation | Output shape |
|---|---|---|
| Input | letterboxed RGB image in [0, 1] | `[N, 3, 416, 416]` |
| Stem | 3x3 conv, 32 | `[N, 32, 416, 416]` |
| Stages 1-2 | strided conv, 1 and 2 residual blocks | `[N, 128, 104, 104]` |
| Stage 3 | strided conv, 8 residual blocks | `[N, 256, 52, 52]` |
| Stage 4 | strided conv, 8 residual blocks | `[N, 512, 26, 26]` |
| Stage 5 | strided conv, 4 residual blocks | `[N, 1024, 13, 13]` |
| Heads | stride 32, 16 and 8 with upsampling and concatenation | `[N, 255, 13, 13]`, `[N, 255, 26, 26]`, `[N, 255, 52, 52]` |
| Decoding | boxes and scores of 3 anchors per cell | `[N, 10647, 4]`, `[N, 10647, 80]` |
| Output | per-class NMS at IoU 0.45 over scores above 0.5 | boxes `[_, 4]`, scores, labels, images `[_]` |

## Features

- Any input size divisible by 32 at test time (320, 416, 608 for the released YOLOv3 weights);
  images are letterboxed (resized with the aspect ratio kept, padded with gray).
- Boxes come relative to the network input; Darknet maps them back to the image after letterboxing.
- Pre-trained COCO weights and configs in Darknet's plain-text cfg format; YOLOv3-tiny and
  YOLOv3-SPP variants; widely reimplemented (PyTorch, TensorFlow, OpenCV DNN, TensorRT).

## Compute and data

- **Training data:** YOLOv3 on COCO trainval with an ImageNet-pre-trained Darknet-53; full
  images, no hard negative mining, multi-scale training and data augmentation.
- **Training cost:** `yolov3.cfg`: batch 64, learning rate 0.001 with 1000 burn-in iterations,
  500,200 iterations with steps at 400k and 450k.
- **Results:** v1 63.4% mAP on VOC 2007 at 45 fps; v2 76.8% mAP at 67 fps and 78.6% at 40 fps
  (VOC 2007); v3 on COCO test-dev 28.2 AP at 320 (22 ms), 31.0 AP / 55.3 AP50 at 416 (29 ms) and
  33.0 AP / 57.9 AP50 at 608 (51 ms) on a Titan X; Darknet-53 77.2% ImageNet top-1. v4 43.5% AP
  (65.7% AP50) at about 65 fps on a Tesla V100; v7-E6E 56.8% AP.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| YOLOv1 | 2015 | 24 convolutional and 2 fully connected layers, 7x7 grid, 2 boxes per cell, 448x448 input | — |
| Fast YOLO | 2015 | 9 convolutional layers, 155 fps | — |
| YOLOv2 / YOLO9000 | 2016 | Darknet-19, batch normalization, anchor clusters, passthrough layer, multi-scale training; joint COCO and ImageNet training for 9000 classes | — |
| YOLOv3-tiny | 2018 | 13 convolutions with max pooling, two scales | — |
| YOLOv3-SPP | 2018 | spatial pyramid pooling (max pools 5, 9, 13) in the first head | — |
| YOLOv4 | 2020 | CSPDarknet53 with Mish, SPP and PANet neck, Mosaic augmentation, CIoU loss, CmBN | — |
| Scaled-YOLOv4 / YOLOR | 2020 | CSP scaling of depth and width; implicit knowledge | — |
| YOLOv7 | 2022 | E-ELAN blocks, model scaling of concatenation models, planned re-parameterized convolutions, coarse-to-fine auxiliary heads | — |
| YOLOv5 / YOLOv8 / YOLO11 | 2020+ | Ultralytics PyTorch line, anchor-free decoupled heads from v8 | [Ultralytics YOLO](ultralytics-yolo.md) |

## Lineage

- **Predecessors:** [GoogLeNet](inception.md) (v1 backbone shape), [Network in Network](network-in-network.md)
  (1x1 reductions), [Faster R-CNN](faster-r-cnn.md) (anchors, v2), [SSD](ssd.md),
  [ResNet](resnet.md) (residual Darknet-53), [FPN](fpn.md) (v3 scales).
- **Successors:** [Ultralytics YOLO](ultralytics-yolo.md), YOLOX, [RT-DETR](rt-detr.md),
  [YOLO-World](yolo-world.md).

## Strengths and weaknesses

### Strengths

- Fast: YOLOv3-320 matches SSD321's 28.2 AP at three times the speed; YOLOv3-608 reaches 57.9 AP50
  in 51 ms against 57.5 in 198 ms for RetinaNet-101-800.
- One fully convolutional network with a simple decoding; easy to deploy and to quantize.
- Global context of the whole image gives fewer background false positives than proposal-based
  detectors (v1 analysis).

### Weaknesses

- Weaker at high IoU: YOLOv3 trails RetinaNet in COCO AP (33.0 against 37.8) although on par in
  AP50.
- Hand-set anchors per scale and dataset; v1 struggled with small objects in groups.
- Test-time NMS with fixed thresholds; duplicates and crowded scenes need tuning.

## SiNND

```sinnd
import std.nn

layer DarknetConv(x: [N, C, H, W]; out: int, kernel: int, stride: int = 1) -> (y) {
    """
    Darknet convolutional layer: convolution without bias, batch normalization with the epsilon
    added to the standard deviation as in Darknet, leaky ReLU with slope 0.1.
    """
    param scale: [out]
    param bias: [out]
    state mean: [out]
    state var: [out]
    z = Conv(x; out, kernel, stride, pad=kernel ÷ 2, use_bias=false)
    z = (z .- Reshape(mean, [out, 1, 1])) ./ (sqrt(Reshape(var, [out, 1, 1])) + 1e-6)
    y = LeakyReLU(z .* Reshape(scale, [out, 1, 1]) .+ Reshape(bias, [out, 1, 1]), slope=0.1)
}

layer Stage(x: [N, C, H, W]; out: int, blocks: int) -> (y) {
    """Darknet-53 stage: strided 3x3 convolution, then residual blocks of 1x1 and 3x3 layers."""
    y = DarknetConv(x; out, kernel=3, stride=2)
    for i in 0:blocks {
        y = y + DarknetConv(DarknetConv(y, out=out / 2, kernel=1); out, kernel=3)    # shortcut
    }
}

layer Head(x: [N, C, H, W]; mid: int, outputs: int) -> (route, p: [N, outputs, H, W]) {
    """
    Detection block: five alternating 1x1 and 3x3 layers (the last 1x1 output is routed to the
    next scale), a 3x3 layer and the linear 1x1 prediction.
    """
    route = x
    for i in 0:2 {
        route = DarknetConv(DarknetConv(route, out=mid, kernel=1), out=2mid, kernel=3)
    }
    route = DarknetConv(route, out=mid, kernel=1)
    p = Conv(DarknetConv(route, out=2mid, kernel=3), out=outputs, kernel=1)
}

layer Decode(p: [N, A, H, W]; anchors: ((int, int)...), classes: int, size: int)
    -> (boxes: [N, L, 4], scores: [N, L, classes]) {
    """
    YOLO layer at inference: per position and anchor the box (x, y, w, h) relative to the input,
    x and y from sigmoid offsets in the cell, w and h from the anchor scaled by exp; class scores
    are objectness times sigmoid class probability.
    """
    let B = len(anchors)
    let L = H * W * B
    let xs = for i in 0:W {
        yield 1.0 * i
    }
    let ys = for i in 0:H {
        yield 1.0 * i
    }
    let widths = for a in anchors {
        yield 1.0 * a[0] / size
    }
    let heights = for a in anchors {
        yield 1.0 * a[1] / size
    }
    t = Rearrange(p, [N, (B, F), H, W], [N, H, W, B, F])     # F: x, y, w, h, objectness, classes
    x = (sigmoid(t[..., 0]) .+ Reshape(const(xs), [W, 1])) / W
    y = (sigmoid(t[..., 1]) .+ Reshape(const(ys), [H, 1, 1])) / H
    w = exp(t[..., 2]) .* const(widths)
    h = exp(t[..., 3]) .* const(heights)
    boxes = Reshape(Stack(x, y, w, h, axis=-1), [N, L, 4])
    scores = Reshape(sigmoid(t[..., 4:5]) .* sigmoid(t[..., 5:end]), [N, L, classes])
}

model YOLOv3(img: [N, 3, 416, 416]; classes: int = 80, thresh: float = 0.5, nms: float = 0.45)
    -> (boxes, scores, labels, images) {
    """
    YOLOv3-416 with Darknet-53 on COCO for letterboxed RGB images in [0, 1]. Detections are boxes
    (x, y, w, h) relative to the input after per-class NMS.
    """
    let outputs = 3 * (5 + classes)
    x = DarknetConv(img, out=32, kernel=3)
    x = Stage(x, out=64, blocks=1)
    x = Stage(x, out=128, blocks=2)
    c3 = Stage(x, out=256, blocks=8)                                   # [N, 256, 52, 52]
    c4 = Stage(c3, out=512, blocks=8)                                  # [N, 512, 26, 26]
    c5 = Stage(c4, out=1024, blocks=4)                                 # [N, 1024, 13, 13]
    (r5, p5) = Head(c5; mid=512, outputs)
    up = Resize(DarknetConv(r5, out=256, kernel=1), scale=(2, 2))
    (r4, p4) = Head(Concat(up, c4, axis=1); mid=256, outputs)
    up = Resize(DarknetConv(r4, out=128, kernel=1), scale=(2, 2))
    (r3, p3) = Head(Concat(up, c3, axis=1); mid=128, outputs)
    (b5, s5) = Decode(p5; anchors=((116, 90), (156, 198), (373, 326)), classes, size=416)
    (b4, s4) = Decode(p4; anchors=((30, 61), (62, 45), (59, 119)), classes, size=416)
    (b3, s3) = Decode(p3; anchors=((10, 13), (16, 30), (33, 23)), classes, size=416)
    all_boxes = Concat(b5, b4, b3, axis=1)                             # [N, 10647, 4]
    probs = Concat(s5, s4, s3, axis=1)'                                # [N, classes, 10647]
    # a score above `thresh` implies an objectness above it, so one threshold does both filters
    picked = NonMaxSuppression(all_boxes, probs, max_boxes=10647, iou_threshold=nms,
                               score_threshold=thresh, center=true)
    boxes = Gather(Reshape(all_boxes, [N * 10647, 4]), picked[:, 0] * 10647 + picked[:, 2])
    index = (picked[:, 0] * classes + picked[:, 1]) * 10647 + picked[:, 2]
    scores = Gather(Reshape(probs, [N * classes * 10647]), index)
    labels = picked[:, 1]
    images = picked[:, 0]
}
```

- **Fidelity:** faithful: the test-time network of Darknet `cfg/yolov3.cfg` at 416x416 with
  `get_network_boxes` and `do_nms_sort` of `test_detector` (threshold 0.5, NMS 0.45): 61,949,149
  parameters. Darknet's batch normalization divides by `sqrt(var) + 1e-6` (`normalize_cpu`), so
  it is written out in `DarknetConv` instead of using `BatchNorm`. Darknet drops predictions with an
  objectness at or below the threshold and zeroes class scores at or below it; since a score is
  objectness times a probability, the NMS score threshold does both. Darknet's NMS compares
  center-form boxes, as `NonMaxSuppression` with `center=true` does. With scaled random weights,
  the ONNX export gives the same 8162 detections as a transcription of the Darknet layers driven
  by `yolov3.cfg` (largest difference after matching 9e-6). Left out: letterboxing and mapping the
  boxes back to the image (`correct_yolo_boxes`), and training (the cfg uses `ignore_thresh` 0.7,
  the paper 0.5).
- **Std ops:** `Conv`, `LeakyReLU`, `sqrt`, `Resize` (nearest), `Concat`, `Reshape`, `Rearrange`,
  `Stack`, `const`, `sigmoid`, `exp`, `NonMaxSuppression`, `Gather`.
- **Local layers:** `DarknetConv` (Darknet convolutional layer), `Stage`, `Head`, `Decode` (YOLO layer).
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Joseph Redmon, Santosh Divvala, Ross Girshick, Ali Farhadi, "You only look once:
  unified, real-time object detection", CVPR 2016. <https://arxiv.org/abs/1506.02640>
- **Code:** <https://github.com/pjreddie/darknet> (`cfg/yolov3.cfg`, `src/yolo_layer.c`)
- **Reference implementation:** <https://github.com/AlexeyAB/darknet>; Ultralytics YOLOv3 in
  PyTorch <https://github.com/ultralytics/yolov3>
- **Further reading:** Joseph Redmon, Ali Farhadi, "YOLO9000: better, faster, stronger", CVPR
  2017, <https://arxiv.org/abs/1612.08242>; Joseph Redmon, Ali Farhadi, "YOLOv3: an incremental
  improvement", 2018, <https://arxiv.org/abs/1804.02767>; Alexey Bochkovskiy, Chien-Yao Wang,
  Hong-Yuan Mark Liao, "YOLOv4: optimal speed and accuracy of object detection", 2020,
  <https://arxiv.org/abs/2004.10934>; Chien-Yao Wang, Alexey Bochkovskiy, Hong-Yuan Mark Liao,
  "YOLOv7: trainable bag-of-freebies sets new state-of-the-art for real-time object detectors",
  CVPR 2023, <https://arxiv.org/abs/2207.02696>
