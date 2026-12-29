---
name: SSD
aliases: [Single Shot MultiBox Detector, SSD300, SSD512]
authors: [Wei Liu, Dragomir Anguelov, Dumitru Erhan, Christian Szegedy, Scott Reed, et al.]
organization: [UNC Chapel Hill, Zoox, Google, University of Michigan]
published: 2015-12-08
venue: ECCV 2016
field: vision/detection
tags: [cnn, one-stage-detector, default-boxes, anchors, multi-scale, nms]
parameters:
  SSD300 VGG-16 (PASCAL VOC): 26.3M
  torchvision SSD300 VGG-16 (COCO): 35.6M
  torchvision SSDlite320 MobileNetV3-Large (COCO): 3.4M
license: BSD (Caffe SSD code)
sinnd: faithful
---

# SSD

The Single Shot MultiBox Detector predicts class scores and box offsets for a fixed set of
default boxes of several scales and aspect ratios directly from multiple feature maps of one
network, without a proposal stage or per-region resampling. SSD300 reached 74.3% mAP on VOC 2007
at 59 fps, more accurate than Faster R-CNN and faster than YOLO at the time, and its multi-scale
default boxes became the template of one-stage detectors (SSDLite, RetinaNet, YOLO v2+).

## Purpose and applications

Two-stage detectors were accurate but slow (Faster R-CNN 7 fps), the one-stage YOLO was fast
but less accurate. SSD makes a single network both, by predicting from feature maps of
decreasing resolution so that small objects come from fine maps and large ones from coarse maps.
It is used for real-time detection on embedded and mobile devices (SSDLite with MobileNet
backbones), in video analytics and as a baseline for anchor-based one-stage detection.

## Key innovations

- **Multi-scale feature maps for detection**: predictions from six maps (38x38 to 1x1) of the
  backbone and extra layers, each responsible for one range of object scales.
- **Default boxes**: at each position 4 or 6 boxes with scales from 0.2 to 0.9 of the image
  (plus a box of scale sqrt(s_k s_k+1)) and aspect ratios 1, 2, 1/2, 3, 1/3; 8732 boxes for SSD300.
- **Convolutional predictors**: a 3x3 convolution per map outputs 4 offsets and the class scores
  for every default box, instead of fully connected layers.
- **Training recipe**: matching of ground truth to default boxes by IoU above 0.5, hard negative
  mining at 3:1, and heavy data augmentation (random crops, zoom out), which adds 8.8 points of
  mAP (Table 2).

## Architecture

The backbone is VGG-16 up to conv5_3, with pool5 changed to 3x3 stride 1 and fc6/fc7 converted
to convolutions with subsampled weights (fc6 3x3 with dilation 6, 1024 channels; fc7 1x1, 1024).
conv4_3 is L2-normalized per position with a learned scale per channel (initialized to 20).
Four extra blocks (1x1 reduction, 3x3 convolution) reduce the resolution to 10, 5, 3 and 1. Each
of the six source maps has a 3x3 convolution for the offsets and one for the 21 class scores.
At test time the offsets are decoded with the variances (0.1, 0.1, 0.2, 0.2), scores are a
softmax over the classes, and each class keeps its 400 best boxes above 0.01 and applies NMS at
IoU 0.45. Reference variant: SSD300 on PASCAL VOC (Caffe `ssd_pascal.py`).

| Stage | Operation | Output shape |
|---|---|---|
| Input | mean-subtracted BGR image | `[N, 3, 300, 300]` |
| conv4_3 (L2 norm) | VGG-16 conv1 to conv4, 4 default boxes | `[N, 512, 38, 38]` |
| fc7 | pool5 3x3/1, atrous fc6, fc7, 6 boxes | `[N, 1024, 19, 19]` |
| Extra layers | conv6_2 to conv9_2: 6, 6, 4, 4 boxes | `[N, 512, 10, 10]` ... `[N, 256, 1, 1]` |
| Predictions | 3x3 conv per map, concatenated | `[N, 8732, 4]`, `[N, 8732, 21]` |
| Output | decoding, softmax, per-class top 400 and NMS 0.45 | boxes `[_, 4]`, scores, labels, images `[_]` |

## Features

- Fixed input of 300x300 (SSD300) or 512x512 (SSD512, an extra map and 24564 default boxes);
  boxes are relative to the image, so any image is resized to the input.
- Batched inference; all images of a batch share the network, NMS runs per image and class.
- Released Caffe code and models for PASCAL VOC, COCO and ILSVRC; reimplementations in
  torchvision (`ssd300_vgg16`, `ssdlite320_mobilenet_v3_large`), TensorFlow Object Detection API
  and MMDetection.

## Compute and data

- **Training data:** PASCAL VOC 2007 and 2012 trainval (07+12), COCO trainval35k; VGG-16
  pre-trained on ImageNet.
- **Training cost:** SGD with momentum 0.9, weight decay 0.0005, batch 32; on VOC learning rate
  1e-3 for 40k iterations, then 10k iterations each at 1e-4 and 1e-5.
- **Results:** PASCAL VOC 2007 test (Table 1): SSD300 74.3% mAP, SSD512 76.8% (07+12), SSD512
  81.6% with COCO pre-training; 77.2% and 79.8% with the later augmentation. COCO test-dev
  (Table 5): SSD300 23.2 AP, SSD512 26.8 AP. Speed on a Titan X (Table 7): SSD300 46 fps at batch
  1, 59 fps at batch 8; Faster R-CNN VGG-16 7 fps.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| SSD512 | 2015 | 512x512 input, extra prediction map, smaller minimum scale; 24564 default boxes | — |
| DSSD | 2017 | ResNet-101 backbone and deconvolution modules adding context to the prediction maps | — |
| SSDLite | 2018 | Depthwise separable convolutions in the heads, MobileNetV2 or V3 backbone | [MobileNet](mobilenet.md) |
| RetinaNet | 2017 | One-stage detector on an FPN with focal loss instead of hard negative mining | [RetinaNet](retinanet.md) |

## Lineage

- **Predecessors:** MultiBox (learned box priors), [Faster R-CNN](faster-r-cnn.md) (anchors),
  YOLO v1 (single-shot detection), [VGG](vgg.md), DeepLab-LargeFOV (atrous fc6).
- **Successors:** DSSD, SSDLite, [RetinaNet](retinanet.md), [FPN](fpn.md)-based one-stage
  detectors, anchor boxes in [YOLO](yolo.md) v2+.

## Strengths and weaknesses

### Strengths

- Real-time and accurate: 74.3% mAP on VOC 2007 at 46 fps, against 73.2% at 7 fps for Faster
  R-CNN (Table 7).
- Simple single network, easy to train end to end and to deploy; no RoI operations.
- Multi-scale default boxes cover a wide range of object sizes and shapes.

### Weaknesses

- Weak on small objects: conv4_3 is shallow and the input resolution low (COCO small-object AP
  5.3 for SSD300 and 9.0 for SSD512, Table 5).
- Many hand-set hyper-parameters: scales, ratios, matching threshold, negative ratio.
- Class imbalance of the 8732 boxes needs hard negative mining (addressed by focal loss).

## SiNND

```sinnd
import std.nn

layer PriorBoxes(; size: int, step: int, small: int, large: int, ratios: (int...))
    -> (priors: [P, 4]) {
    """
    Default boxes (cx, cy, w, h) of one square feature map relative to the 300x300 input, in the
    order of Caffe's PriorBox layer: per position the box of side `small`, of side sqrt(small *
    large),
    then for each ratio r the boxes of aspect ratio r and 1/r.
    """
    let P = (2 + 2 * len(ratios)) * size^2
    let centers = for i in 0:size {
        yield (i + 0.5) * step / 300
    }
    let ws = for k in 0:2 + 2 * len(ratios) {
        let r = ratios[ifelse(k < 2, 0, (k - 2) ÷ 2)]
        let side = ifelse(k % 2 == 0, small * sqrt(r), small / sqrt(r))
        yield ifelse(k == 0, small, ifelse(k == 1, sqrt(small * large), side)) / 300.0
    }
    let hs = for k in 0:2 + 2 * len(ratios) {
        yield ifelse(k < 2, ws[k], ws[k + 1 - 2 * (k % 2)])
    }
    let shape = [size, size, len(ws)]
    cx = Expand(Reshape(const(centers), [1, size, 1]), shape)
    cy = Expand(Reshape(const(centers), [size, 1, 1]), shape)
    priors = Reshape(Stack(cx, cy, Expand(const(ws), shape), Expand(const(hs), shape), axis=-1),
                     [P, 4])
}

layer MultiBoxHead(x: [N, C, S, S]; boxes: int, classes: int)
    -> (loc: [N, L, 4], conf: [N, L, classes]) {
    """3x3 convolutions predicting 4 offsets and `classes` scores per default box and position."""
    let L = S^2 * boxes
    loc = Rearrange(Conv(x, out=4boxes, kernel=3, pad=:same), [N, (boxes, F), Sy, Sx],
                    [N, (Sy, Sx, boxes), F])
    conf = Rearrange(Conv(x, out=classes * boxes, kernel=3, pad=:same),
                     [N, (boxes, classes), Sy, Sx], [N, (Sy, Sx, boxes), classes])
}

layer Extra(x: [N, C, H, W]; mid: int, out: int, stride: int, pad: int) -> (y) {
    """Extra feature layer: 1x1 reduction and 3x3 convolution, both with ReLU."""
    y = ReLU(Conv(ReLU(Conv(x, out=mid, kernel=1)); out, kernel=3, stride, pad))
}

model SSD(img: [N, 3, 300, 300]; classes: int = 21) -> (boxes, scores, labels, images) {
    """
    SSD300 with VGG-16 on PASCAL VOC (20 classes and background) for mean-subtracted BGR images:
    6 feature maps (38, 19, 10, 5, 3, 1) with 4 or 6 default boxes per position, 8732 in total.
    Detections are boxes (x1, y1, x2, y2) relative to the image after per-class NMS.
    """
    param norm_scale: [512]
    "Scale of the L2-normalized conv4_3 features, per channel, initialized to 20."
    x = img
    for (channels, count) in zip((64, 128, 256), (2, 2, 3)) {
        for i in 0:count {
            x = ReLU(Conv(x, out=channels, kernel=3, pad=:same))
        }
        x = MaxPool(x, kernel=2, ceil=true)                          # Caffe pooling rounds up
    }
    for i in 0:3 {
        x = ReLU(Conv(x, out=512, kernel=3, pad=:same))                  # conv4: [N, 512, 38, 38]
    }
    f1 = L2Normalize(x; axis=1, eps=1e-10, guard=:inside)
    f1 = f1 .* Reshape(norm_scale, [1, 512, 1, 1])                       # conv4_3_norm
    x = MaxPool(x, kernel=2, ceil=true)
    for i in 0:3 {
        x = ReLU(Conv(x, out=512, kernel=3, pad=:same))                  # conv5
    }
    x = MaxPool(x, kernel=3, stride=1, pad=:same)                        # pool5: [N, 512, 19, 19]
    x = ReLU(Conv(x, out=1024, kernel=3, pad=:same, dilation=6))         # fc6, atrous
    f2 = ReLU(Conv(x, out=1024, kernel=1))                           # fc7: [N, 1024, 19, 19]
    f3 = Extra(f2, mid=256, out=512, stride=2, pad=1)                  # conv6_2: 10x10
    f4 = Extra(f3, mid=128, out=256, stride=2, pad=1)                  # conv7_2: 5x5
    f5 = Extra(f4, mid=128, out=256, stride=1, pad=0)                  # conv8_2: 3x3
    f6 = Extra(f5, mid=128, out=256, stride=1, pad=0)                  # conv9_2: 1x1
    (l1, c1) = MultiBoxHead(f1; boxes=4, classes)
    (l2, c2) = MultiBoxHead(f2; boxes=6, classes)
    (l3, c3) = MultiBoxHead(f3; boxes=6, classes)
    (l4, c4) = MultiBoxHead(f4; boxes=6, classes)
    (l5, c5) = MultiBoxHead(f5; boxes=4, classes)
    (l6, c6) = MultiBoxHead(f6; boxes=4, classes)
    loc = Concat(l1, l2, l3, l4, l5, l6, axis=1)                       # [N, 8732, 4]
    conf = Concat(c1, c2, c3, c4, c5, c6, axis=1)                      # [N, 8732, classes]
    priors = Concat(PriorBoxes(size=38, step=8, small=30, large=60, ratios=(2,)),
                    PriorBoxes(size=19, step=16, small=60, large=111, ratios=(2, 3)),
                    PriorBoxes(size=10, step=32, small=111, large=162, ratios=(2, 3)),
                    PriorBoxes(size=5, step=64, small=162, large=213, ratios=(2, 3)),
                    PriorBoxes(size=3, step=100, small=213, large=264, ratios=(2,)),
                    PriorBoxes(size=1, step=300, small=264, large=315, ratios=(2,)), axis=0)
    # decoding with the variances (0.1, 0.1, 0.2, 0.2)
    center = priors[:, 0:2] .+ 0.1 * loc[..., 0:2] .* priors[:, 2:4]
    size = priors[:, 2:4] .* exp(0.2 * loc[..., 2:4])
    corners = Concat(center - 0.5 * size, center + 0.5 * size, axis=-1)    # [N, 8732, 4]
    # per class: the 400 best scores above 0.01, NMS at IoU 0.45
    probs = Softmax(conf)'[:, 1:end]                # [N, classes - 1, 8732]
    (top, _) = TopK(probs, k=400)
    probs = Where(probs .>= top[..., 399:400], probs, 0.0)
    picked = NonMaxSuppression(corners, probs, max_boxes=400, iou_threshold=0.45,
                               score_threshold=0.01)
    boxes = Gather(Reshape(corners, [N * 8732, 4]), picked[:, 0] * 8732 + picked[:, 2])
    index = (picked[:, 0] * (classes - 1) + picked[:, 1]) * 8732 + picked[:, 2]
    scores = Gather(Reshape(probs, [N * (classes - 1) * 8732]), index)
    labels = picked[:, 1] + 1
    images = picked[:, 0]
}
```

- **Fidelity:** faithful: the deploy network of Caffe `ssd_pascal.py` (SSD300, VGG-16 reduced and
  atrous, `use_batchnorm` false) with its `DetectionOutput` (CENTER_SIZE decoding with variances,
  no clipping, per class `confidence_threshold` 0.01, `top_k` 400, `nms_threshold` 0.45): 26,285,486
  parameters. The priors follow `prior_box_layer.cpp` (same order, `clip` false) as six small
  computed tables; the per-class top 400 is a threshold at the 400th best score, so one NMS call
  handles all images and classes. With random weights, the ONNX export gives the same 5774
  detections for two images as a transcription of the Caffe layers (max difference 2e-7). The
  map names follow the Caffe code (conv6_2 to conv9_2 are conv8_2 to conv11_2 in the paper).
  Left out: `keep_top_k` (at most 200 detections per image over all classes), resizing and mean
  subtraction, and training (matching, hard negative mining, augmentation).
- **Std ops:** `Conv` (with dilation), `ReLU`, `MaxPool` (ceil mode), `L2Normalize`, `Reshape`,
  `Rearrange`, `Concat`, `Stack`, `Expand`, `const`, `exp`, `Softmax`, `TopK`, `Where`,
  `NonMaxSuppression`, `Gather`.
- **Local layers:** `PriorBoxes`, `MultiBoxHead`, `Extra`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Wei Liu, Dragomir Anguelov, Dumitru Erhan, Christian Szegedy, Scott Reed, Cheng-Yang
  Fu, Alexander C. Berg, "SSD: single shot MultiBox detector", ECCV 2016.
  <https://arxiv.org/abs/1512.02325>
- **Code:** <https://github.com/weiliu89/caffe/tree/ssd>
- **Reference implementation:** torchvision `ssd300_vgg16`
  <https://github.com/pytorch/vision/blob/main/torchvision/models/detection/ssd.py>
- **Further reading:** Cheng-Yang Fu, Wei Liu, Ananth Ranga, Ambrish Tyagi, Alexander C. Berg,
  "DSSD: deconvolutional single shot detector", 2017, <https://arxiv.org/abs/1701.06659>; Mark
  Sandler et al., "MobileNetV2: inverted residuals and linear bottlenecks" (SSDLite), CVPR 2018,
  <https://arxiv.org/abs/1801.04381>
