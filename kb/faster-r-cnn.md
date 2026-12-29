---
name: Faster R-CNN
aliases: [Region Proposal Network, RPN, R-CNN, Fast R-CNN, Cascade R-CNN]
authors: [Shaoqing Ren, Kaiming He, Ross Girshick, Jian Sun]
organization: [Microsoft Research]
published: 2015-06-04
venue: NIPS 2015
field: vision/detection
fields: [vision/segmentation]
tags: [cnn, two-stage-detector, region-proposal, anchors, roi-pooling, nms]
parameters:
  Faster R-CNN VGG-16 (PASCAL VOC): 137.1M
  torchvision Faster R-CNN ResNet-50 FPN (COCO): 41.8M
license: MIT (py-faster-rcnn code)
sinnd: faithful
---

# Faster R-CNN

A two-stage object detector: a region proposal network (RPN) shares the convolutional features of
the detector and predicts objectness and box offsets for a fixed set of anchors at every feature
map position; the best proposals are pooled to a fixed size (RoI pooling) and classified and
refined by the Fast R-CNN head. Replacing external proposal methods made detection nearly real
time (5 fps with VGG-16) and accurate (73.2% mAP on VOC 2007), and the anchor-based two-stage
design underlies Mask R-CNN, FPN and Cascade R-CNN.

## Purpose and applications

R-CNN and Fast R-CNN classified regions proposed by Selective Search, which ran on the CPU and
took about 1.5 s per image, more than the network. Faster R-CNN learns the proposals with a small
network on the shared feature map, so proposals cost about 10 ms. It is the reference two-stage
detector for natural images, remote sensing, medical imaging and document layout analysis, and
the base of instance segmentation (Mask R-CNN) and many detection benchmarks.

## Key innovations

- **Region proposal network**: a 3x3 convolution on the shared feature map followed by two
  sibling 1x1 convolutions that give, for each of `k` anchors per position, an objectness score
  (2k outputs) and four box regression deltas (4k outputs).
- **Anchors**: reference boxes of 3 scales (128², 256², 512²) and 3 aspect ratios (1:2, 1:1,
  2:1) at every position, a pyramid of regression references that makes the proposals
  translation invariant and multi-scale on a single-scale feature map.
- **Shared features**: RPN and Fast R-CNN use the same convolutional layers, trained by 4-step
  alternating training or approximate joint training (end-to-end in the released code).

## Architecture

The image (shorter side 600 pixels, at most 1000) passes the 13 convolutional layers of VGG-16
(feature stride 16). The RPN scores the 9 anchors at each conv5_3 position, decodes the deltas,
clips the boxes to the image, drops boxes smaller than 16 pixels at the original scale, keeps the
6000 highest-scoring boxes, applies NMS at IoU 0.7 and keeps at most 300 proposals. RoI pooling
max-pools each proposal on conv5_3 into 7x7 bins; fc6 and fc7 (4096 units, dropout) feed a
softmax over 21 classes (20 PASCAL VOC classes and background) and class-specific box deltas.
At test time the boxes are decoded per class and reduced by per-class NMS at IoU 0.3 over scores
above 0.05. Reference variant: VGG-16 on PASCAL VOC with a 500x375 image scaled by 1.6.

| Stage | Operation | Output shape |
|---|---|---|
| Input | mean-subtracted BGR image | `[1, 3, 600, 800]` |
| Backbone | VGG-16 conv1_1 to conv5_3, 4 max pools | `[1, 512, 38, 50]` |
| RPN | 3x3 conv 512, objectness 18, deltas 36 | `[1, 18, 38, 50]`, `[1, 36, 38, 50]` |
| Proposals | 17100 anchors decoded, top 6000, NMS 0.7 | `[_, 4]` (at most 300) |
| RoI pooling | 7x7 max pooling per proposal | `[_, 512, 7, 7]` |
| Head | fc6, fc7, classifier and box regressor | `[_, 21]`, `[_, 84]` |
| Output | per-class decoding and NMS 0.3 | boxes `[_, 4]`, scores and labels `[_]` |

## Features

- Input of any size; images are rescaled to a shorter side of 600 pixels (at most 1000 on the
  longer side), single scale at test time.
- Released code and models: MATLAB (original) and py-faster-rcnn (Caffe, Python) with ZF and
  VGG-16 models for PASCAL VOC and COCO; later reimplementations in Detectron, Detectron2,
  MMDetection and torchvision, usually with ResNet and FPN.
- Proposals and class scores are separate outputs; the RPN alone is also used as a proposal
  generator.

## Compute and data

- **Training data:** PASCAL VOC 2007 trainval (about 5k images), VOC 2007 and 2012 trainval, MS
  COCO; backbones pre-trained on ImageNet.
- **Training cost:** SGD, learning rate 0.001 for 60k mini-batches and 0.0001 for 20k more on
  PASCAL VOC; 256 anchors per image for the RPN.
- **Results:** PASCAL VOC 2007 test (Table 3): VGG-16 69.9% mAP with VOC 2007 training, 73.2% with
  07+12, 78.8% with COCO+07+12; VOC 2012 test 70.4% (07++12). MS COCO test-dev (Table 11): 42.7%
  mAP@0.5 and 21.9% mAP@[.5, .95]. Speed on a K40 GPU (Table 5): 198 ms per image (5 fps) with
  VGG-16, 17 fps with ZF.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| R-CNN | 2013 | CNN features of each Selective Search region warped to a fixed size, SVM classifiers | — |
| Fast R-CNN | 2015 | One CNN pass per image, RoI pooling, softmax and box regression trained jointly | — |
| ZF and ResNet-101 backbones | 2015 | Smaller (ZF, 17 fps) or deeper backbones; ResNet-101 won ILSVRC and COCO 2015 detection | [ResNet](resnet.md) |
| Faster R-CNN with FPN | 2016 | Anchors and RoIs assigned to a feature pyramid by size; RoIAlign in later code | [FPN](fpn.md) |
| Mask R-CNN | 2017 | RoIAlign and a parallel mask branch | [Mask R-CNN](mask-r-cnn.md) |
| Cascade R-CNN | 2017 | A sequence of heads trained with increasing IoU thresholds | — |

## Lineage

- **Predecessors:** R-CNN, SPPnet, Fast R-CNN, MultiBox, [VGG](vgg.md).
- **Successors:** [FPN](fpn.md), [Mask R-CNN](mask-r-cnn.md), Cascade R-CNN, and the anchor
  design of [SSD](ssd.md), [YOLO](yolo.md) v2+ and [RetinaNet](retinanet.md).

## Strengths and weaknesses

### Strengths

- Accurate two-stage detection with learned, shared proposals; 300 proposals instead of 2000
  without loss of accuracy (Table 2).
- The RPN is nearly free (10 ms) next to the shared convolutions.
- Flexible: backbones, heads and RoI operations are exchangeable (FPN, RoIAlign, masks, keypoints).

### Weaknesses

- Slower than one-stage detectors: 7 fps with VGG-16 against 46 fps for SSD300 on a Titan X (SSD
  Table 7); the per-RoI fully connected layers dominate the region-wise cost.
- Hand-crafted anchors and NMS thresholds; RoI pooling quantizes boxes to the feature grid, which
  hurts localization (fixed by RoIAlign).
- Single-scale features of conv5_3 struggle with small objects (fixed by FPN).

## SiNND

```sinnd
import std.nn

layer DecodeBoxes(boxes: [K, B, 4], deltas: [K, C, 4]) -> (y: [K, C, 4]) {
    """Applies regression deltas (dx, dy, dw, dh) to boxes (x1, y1, x2, y2) of inclusive pixels."""
    w = boxes[..., 2:3] - boxes[..., 0:1] + 1.0
    h = boxes[..., 3:4] - boxes[..., 1:2] + 1.0
    cx = deltas[..., 0:1] .* w .+ (boxes[..., 0:1] + 0.5 * w)
    cy = deltas[..., 1:2] .* h .+ (boxes[..., 1:2] + 0.5 * h)
    pw = exp(deltas[..., 2:3]) .* w
    ph = exp(deltas[..., 3:4]) .* h
    y = Concat(cx - 0.5 * pw, cy - 0.5 * ph, cx + 0.5 * pw, cy + 0.5 * ph, axis=-1)
}

layer ClipBoxes(boxes: [S..., 4]; height: float, width: float) -> (y: [S..., 4]) {
    """Clips boxes to the image."""
    y = max(min(boxes, const((width - 1, height - 1, width - 1, height - 1))), 0.0)
}

layer RegionProposals(features: [1, 512, H, W]; height: float, width: float, scale: float,
                      pre_nms: int = 6000, post_nms: int = 300)
    -> (rois) {
    """
    Region proposal network on the conv5_3 map: 9 anchors (3 scales x 3 ratios) per position,
    objectness and box regression, decoding, clipping, removal of boxes below 16 pixels at the
    original scale, the best `pre_nms` by score, NMS at IoU 0.7, at most `post_nms` proposals.
    """
    let base = ((-84.0, -40.0, 99.0, 55.0), (-176.0, -88.0, 191.0, 103.0),
                (-360.0, -184.0, 375.0, 199.0), (-56.0, -56.0, 71.0, 71.0),
                (-120.0, -120.0, 135.0, 135.0), (-248.0, -248.0, 263.0, 263.0),
                (-36.0, -80.0, 51.0, 95.0), (-80.0, -168.0, 95.0, 183.0),
                (-168.0, -344.0, 183.0, 359.0))
    let K = H * W * 9
    x = ReLU(Conv(features, out=512, kernel=3, pad=:same))               # rpn_conv/3x3
    logits = Conv(x, out=18, kernel=1)                               # rpn_cls_score
    prob = Reshape(Softmax(Reshape(logits, [1, 2, 9H, W]), axis=1), [1, 18, H, W])
    scores = Rearrange(prob[:, 9:end], [1, A, H, W], [(H, W, A)])       # foreground
    deltas = Rearrange(Conv(x, out=36, kernel=1), [1, (A, F), H, W], [(H, W, A), 1, F])
    # anchors of every position (y, x, anchor), feature stride 16
    let xs = for i in 0:W {
        yield 16.0 * i
    }
    let ys = for i in 0:H {
        yield 16.0 * i
    }
    sx = Expand(Reshape(const(xs), [1, W]), [H, W])
    sy = Expand(Reshape(const(ys), [H, 1]), [H, W])
    shifts = Reshape(Stack(sx, sy, sx, sy, axis=-1), [H * W, 1, 4])
    anchors = Reshape(shifts .+ const(base), [K, 1, 4])
    boxes = ClipBoxes(Reshape(DecodeBoxes(anchors, deltas), [K, 4]); height, width)
    w = boxes[:, 2] - boxes[:, 0] + 1.0
    h = boxes[:, 3] - boxes[:, 1] + 1.0
    scores = Where((w .>= 16 * scale) .& (h .>= 16 * scale), scores, -1.0)
    (top, order) = TopK(scores, k=pre_nms)
    candidates = Gather(boxes, order)                                  # [pre_nms, 4]
    # inclusive pixel coordinates as in the original NMS: x2 + 1, y2 + 1
    corners = Unsqueeze(candidates .+ const((0.0, 0.0, 1.0, 1.0)), axis=0)
    keep = NonMaxSuppression(corners, Reshape(top, [1, 1, pre_nms]), max_boxes=post_nms,
                             iou_threshold=0.7, score_threshold=-0.5)
    rois = Gather(candidates, keep[:, 2])                              # [_, 4]
}

model FasterRCNN(img: [1, 3, 600, 800]; classes: int = 21, scale: float = 1.6)
    -> (boxes, scores, labels) {
    """
    Faster R-CNN VGG-16 on PASCAL VOC (20 classes and background) for one mean-subtracted BGR
    image, resized by `scale` so that its shorter side is 600 pixels. Detections are in original
    image coordinates.
    """
    let (height, width) = (600.0, 800.0)
    x = img
    for (channels, count) in zip((64, 128, 256, 512), (2, 2, 3, 3)) {
        for i in 0:count {
            x = ReLU(Conv(x, out=channels, kernel=3, pad=:same))
        }
        x = MaxPool(x, kernel=2, ceil=true)                          # Caffe pooling rounds up
    }
    for i in 0:3 {
        x = ReLU(Conv(x, out=512, kernel=3, pad=:same))                  # conv5_3: [1, 512, 38, 50]
    }
    rois = RegionProposals(x; height, width, scale)
    p = RoiPool(x, Concat(zeros_like(rois[:, 0:1]), rois, axis=1), size=(7, 7), scale=0.0625)
    h = Dropout(ReLU(Linear(Flatten(p), out=4096)))                     # fc6
    h = Dropout(ReLU(Linear(h, out=4096)))                              # fc7
    probs = Softmax(Linear(h, out=classes))[:, 1:end]                  # cls_score, no background
    deltas = Reshape(Linear(h, out=4 * classes), [_, classes, 4])[:, 1:end]    # bbox_pred
    found = ClipBoxes(DecodeBoxes(Unsqueeze(rois * (1 / scale), axis=1), deltas),
                      height=height / scale, width=width / scale)     # [_, classes - 1, 4]
    # per-class NMS at IoU 0.3 over scores above 0.05, the classes as the NMS batch
    corners = Rearrange(found .+ const((0.0, 0.0, 1.0, 1.0)), [R, M, F], [M, R, F])
    picked = NonMaxSuppression(corners, Unsqueeze(probs', axis=1),
                               max_boxes=300, iou_threshold=0.3, score_threshold=0.05)
    index = picked[:, 2] * (classes - 1) + picked[:, 0]
    boxes = Gather(Reshape(found, [_, 4]), index)
    scores = Gather(Reshape(probs, [_]), index)
    labels = picked[:, 0] + 1
}
```

- **Fidelity:** faithful: the test-time network of py-faster-rcnn (`VGG16/faster_rcnn_end2end/
  test.prototxt`, `proposal_layer.py` with the TEST settings, `im_detect` and the per-class NMS of
  `test_net`) for a 600x800 input: 137,078,239 parameters. The anchors and the RPN filters are
  those of `generate_anchors.py` and `proposal_layer.py`; boxes below the minimum size are not
  removed but scored -1 and dropped by the NMS score threshold, and the NMS boxes get `x2 + 1`
  and `y2 + 1`, so `NonMaxSuppression` computes the inclusive-pixel IoU of `py_cpu_nms`. With
  random weights, the ONNX export gives the same 485 detections as a transcription of the
  original pipeline (Caffe RoI pooling, NumPy proposals and NMS), coordinates within 6e-4. Left
  out: image resizing and mean subtraction (in `_get_blobs`), the limit of 100 detections per
  image over all classes, and training (anchor targets, losses).
- **Std ops:** `Conv`, `ReLU`, `MaxPool` (ceil mode), `Softmax`, `Reshape`, `Rearrange`, `Expand`,
  `Unsqueeze`, `Stack`, `const`, `exp`, `min`, `max`, `Where`, `TopK`, `Gather`,
  `NonMaxSuppression`, `RoiPool`, `Concat`, `zeros_like`, `Flatten`, `Linear`, `Dropout`.
- **Local layers:** `DecodeBoxes` (`bbox_transform_inv`), `ClipBoxes`, `RegionProposals`.
- **ONNX:** exports with `sinnd-onnx`; onnxruntime runs it with `--opset 21` or lower (it has no
  kernel for `MaxRoiPool` 22).

## References

- **Paper:** Shaoqing Ren, Kaiming He, Ross Girshick, Jian Sun, "Faster R-CNN: towards real-time
  object detection with region proposal networks", NIPS 2015 (extended in TPAMI 2017).
  <https://arxiv.org/abs/1506.01497>
- **Code:** <https://github.com/rbgirshick/py-faster-rcnn>
- **Reference implementation:** torchvision `fasterrcnn_resnet50_fpn`
  <https://github.com/pytorch/vision/blob/main/torchvision/models/detection/faster_rcnn.py>
- **Further reading:** Ross Girshick, "Fast R-CNN", ICCV 2015, <https://arxiv.org/abs/1504.08083>;
  Ross Girshick, Jeff Donahue, Trevor Darrell, Jitendra Malik, "Rich feature hierarchies for
  accurate object detection and semantic segmentation", CVPR 2014,
  <https://arxiv.org/abs/1311.2524>; Zhaowei Cai, Nuno Vasconcelos, "Cascade R-CNN: delving into
  high quality object detection", CVPR 2018, <https://arxiv.org/abs/1712.00726>
