---
name: CenterNet
aliases: [Objects as Points]
authors: [Xingyi Zhou, Dequan Wang, Philipp Krähenbühl]
organization: [UT Austin, UC Berkeley]
published: 2019-04-16
field: vision/detection
fields: [vision/dense, vision/3d]
tags: [cnn, one-stage-detector, anchor-free, keypoint, heatmap, deformable-convolution, dla]
parameters:
  CenterNet DLA-34 (COCO): 19.6M
license: MIT
sinnd: faithful
---

# CenterNet

CenterNet ("Objects as Points") detects every object as the peak of a class heatmap at its box
center and regresses the box size and a sub-pixel offset at that point. Decoding is a 3x3 max
pooling and a top-k, without anchors or IoU-based NMS. With a DLA-34 backbone it reached 37.4 AP
on COCO at 52 fps, and the same point representation covers 3D detection and human pose.

## Purpose and applications

Anchor-based detectors enumerate many boxes per position and need NMS, IoU-based assignment and
many hyper-parameters; corner-based keypoint detectors (CornerNet) need grouping. CenterNet
predicts one point per object and reads all other properties off the features at that point. It
is used for real-time detection, monocular 3D detection (depth, dimensions, orientation),
multi-person pose estimation and as the head of trackers (CenterTrack) and 3D detectors
(CenterPoint).

## Key innovations

- **Objects as center points**: one heatmap channel per class at stride 4, trained with a
  penalty-reduced pixel-wise focal loss against Gaussian splats of the ground-truth centers
  (α = 2, β = 4).
- **Properties regressed at the center**: box width and height in pixels (L1 loss, weight 0.1)
  and a class-agnostic offset that recovers the discretization error (L1 loss).
- **Peak extraction instead of NMS**: a 3x3 max pooling keeps local maxima; the 100 best peaks are
  the detections.
- **DLA-34 with deformable up-convolutions**: the deep layer aggregation backbone with
  iterative deep aggregation up to stride 4, every aggregation node a 3x3 deformable convolution
  (DCNv2).

## Architecture

DLA-34 (reference variant) has a 7x7 stem, two convolution levels and four tree levels with 64,
128, 256 and 512 channels at strides 4 to 32; each tree combines two residual basic blocks through
a root node (1x1 convolution over concatenated outputs) that also takes the outputs of earlier
trees. The up path (DLA-up) aggregates the levels from coarse to fine: each step projects a map
with a deformable convolution, upsamples it by a depthwise transposed convolution initialized
bilinearly, adds the finer map and applies another deformable convolution. A last
iterative-aggregation step merges the stride 16 and 8 results into the stride 4 map with 64
channels. Three heads (3x3 convolution with 256 channels, ReLU, 1x1 convolution) predict the 80
class heatmaps (sigmoid), the size and the offset. Reference variant: `ctdet_coco_dla_2x`.

| Stage | Operation | Output shape |
|---|---|---|
| Input | normalized RGB image | `[1, 3, 512, 512]` |
| Levels 0 to 5 | stem, convolution levels, trees | `[1, 16, 512, 512]` ... `[1, 512, 16, 16]` |
| DLA-up | deformable projection, depthwise up-convolution, sum, deformable node | `[1, 64, 128, 128]` (and stride 8, 16) |
| IDA-up | merge of the stride 4, 8 and 16 maps | `[1, 64, 128, 128]` |
| Heads | heatmap, size, offset | `[1, 80, 128, 128]`, `[1, 2, 128, 128]`, `[1, 2, 128, 128]` |
| Output | 3x3 max-pool peaks, best 100 | boxes `[_, 4]`, scores, labels `[_]` |

## Features

- Input 512x512 at training; the test resizes to 512x512 by default (`--keep_res` keeps the
  original resolution); flip and multi-scale test augmentation are optional (multi-scale merges
  with NMS).
- Output stride 4; one detection per center point, so two objects with the same center at the
  same class collide (rare on COCO).
- Official checkpoints for COCO and PASCAL VOC (DLA-34, ResNet-18/101 with DCN, Hourglass-104),
  KITTI and nuScenes 3D detection, COCO human pose.

## Compute and data

- **Training data:** COCO train2017 (118k images), ImageNet-pre-trained DLA-34; random flip,
  scaling, cropping and color jitter.
- **Training cost:** Adam, batch 128 on 8 GPUs, learning rate 5e-4; the `2x` schedule trains 230
  epochs (92 hours on 8 GPUs for DLA-34), the `1x` schedule 140 epochs.
- **Results:** COCO val2017 with DLA-34: 37.4 AP at 52 fps, 39.2 AP with flip test (28 fps), 41.7
  AP multi-scale (4 fps); ResNet-18: 28.1 AP at 142 fps; Hourglass-104: 45.1 AP multi-scale at 1.4
  fps (times on a Titan Xp).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| CenterNet ResNet-18/101 (DCN) | 2019 | ResNet with three up-convolution layers, each after a 3x3 deformable convolution | — |
| CenterNet Hourglass-104 | 2019 | two stacked hourglass networks from CornerNet | — |
| CenterNet 3D / pose | 2019 | extra heads for depth, dimensions and orientation, or joint offsets and heatmaps | — |
| CenterTrack | 2020 | previous frame and heatmap as input, offsets for tracking | — |
| CenterPoint | 2020 | center heatmaps on a LiDAR bird's-eye view | — |
| CenterNet2 | 2021 | probabilistic two-stage detector with CenterNet as the first stage | — |
| FCOS | 2019 | per-pixel distances to the box sides on FPN levels, centerness | [FCOS](fcos.md) |

## Lineage

- **Predecessors:** CornerNet and ExtremeNet (keypoint-based detection), Stacked Hourglass and
  simple baselines for pose (heatmaps, up-convolutions), DLA, deformable convolutions,
  [RetinaNet](retinanet.md) (focal loss).
- **Successors:** CenterTrack, CenterPoint, CenterNet2, [FCOS](fcos.md)-like anchor-free heads,
  [Ultralytics YOLO](ultralytics-yolo.md) (anchor-free decoding).

## Strengths and weaknesses

### Strengths

- Simple and fast: no anchors, no IoU assignment, no NMS; 37.4 AP at 52 fps with DLA-34, a better
  speed and accuracy trade-off than YOLOv3 and RetinaNet at the time.
- One representation for 2D boxes, 3D boxes and keypoints by adding heads.
- Easy to deploy: decoding is a max pooling and a top-k.

### Weaknesses

- Objects of one class sharing a center cell are merged; crowded scenes of small objects suffer
  at stride 4.
- Long training (140 to 230 epochs) compared with anchor-based detectors.
- Deformable convolutions in the best variants need custom kernels on some runtimes; the box size
  regression is not scale-normalized.

## SiNND

```sinnd
import std.nn

layer ConvBN(x: [N, C, H, W]; out: int, kernel: int, stride: int = 1) -> (y) {
    """Convolution without bias and batch normalization."""
    y = BatchNorm(Conv(x; out, kernel, stride, pad=kernel ÷ 2, use_bias=false))
}

layer Tree(x: [N, C, H, W], children = nothing; out: int, stride: int = 1,
           level_root: bool = false)
    -> (y) {
    """
    DLA tree of depth 1: two basic residual blocks and a root node, a 1x1 convolution over the
    concatenated block outputs, the downsampled input (`level_root`) and the outputs of earlier
    trees (`children`). Strided trees project the max-pooled input for the first shortcut.
    """
    bottom = x
    residual = x
    if stride > 1 {
        bottom = MaxPool(x, kernel=stride)
        residual = ConvBN(bottom; out, kernel=1)
    }
    x1 = ConvBN(ReLU(ConvBN(x; out, kernel=3, stride)); out, kernel=3)
    x1 = ReLU(x1 + residual)
    x2 = ReLU(ConvBN(ReLU(ConvBN(x1; out, kernel=3)); out, kernel=3) + x1)
    parts = Concat(x2, x1, axis=1)
    if level_root {
        parts = Concat(parts, bottom, axis=1)
    }
    if !isnothing(children) {
        parts = Concat(parts, children, axis=1)
    }
    y = ReLU(ConvBN(parts; out, kernel=1))
}

layer Deform(x: [N, C, H, W]; out: int) -> (y) {
    """
    DCNv2 3x3 convolution with batch normalization and ReLU: a 3x3 convolution predicts 18
    offsets and 9 modulation scalars (sigmoid) per position.
    """
    t = Conv(x, out=27, kernel=3, pad=:same)
    y = ReLU(BatchNorm(DeformConv(x, t[:, 0:18], sigmoid(t[:, 18:27]); out, kernel=3,
                                  pad=:same)))
}

layer Fuse(x: [N, C, H, W], previous: [N, out, Ho, Wo]; out: int, factor: int) -> (y) {
    """
    IDA-up step: deformable projection to `out` channels, depthwise transposed convolution that
    upsamples by `factor` (initialized bilinear), sum with the finer map, deformable node.
    """
    up = ConvTranspose(Deform(x; out); out, kernel=2 * factor, stride=factor,
                       pad=factor ÷ 2, groups=out, use_bias=false)
    y = Deform(up + previous; out)
}

layer Head(x: [N, C, H, W]; out: int) -> (y: [N, out, H, W]) {
    """Output head: 3x3 convolution with 256 channels, ReLU, 1x1 convolution."""
    y = Conv(ReLU(Conv(x, out=256, kernel=3, pad=:same)); out, kernel=1)
}

model CenterNet(img: [1, 3, 512, 512]; classes: int = 80, top: int = 100)
    -> (boxes, scores, labels) {
    """
    CenterNet (objects as points) with DLA-34 and deformable up-convolutions on COCO
    (`ctdet_coco_dla_2x`) for a normalized 512x512 RGB image: center heatmap, size and offset at
    stride 4. Detections are the `top` best peaks, boxes in input pixels.
    """
    # DLA-34: levels 0 to 5 with 16, 32, 64, 128, 256, 512 channels at strides 1 to 32
    x = ReLU(ConvBN(img, out=16, kernel=7))
    l0 = ReLU(ConvBN(x, out=16, kernel=3))
    l1 = ReLU(ConvBN(l0, out=32, kernel=3, stride=2))
    l2 = Tree(l1, out=64, stride=2)
    t = Tree(l2, out=128, stride=2)
    l3 = Tree(t, Concat(MaxPool(l2, kernel=2), t, axis=1), out=128)
    t = Tree(l3, out=256, stride=2)
    l4 = Tree(t, Concat(MaxPool(l3, kernel=2), t, axis=1), out=256)
    l5 = Tree(l4, out=512, stride=2, level_root=true)
    # DLA-up: iterative deep aggregation from coarse to fine
    a = Fuse(l5, l4, out=256, factor=2)                                # stride 16
    b4 = Fuse(l4, l3, out=128, factor=2)
    b = Fuse(a, b4, out=128, factor=2)                                 # stride 8
    c3 = Fuse(l3, l2, out=64, factor=2)
    c4 = Fuse(b4, c3, out=64, factor=2)
    c = Fuse(b, c4, out=64, factor=2)                                  # stride 4
    # IDA-up of the stride 4, 8 and 16 maps
    y = Fuse(a, Fuse(b, c, out=64, factor=2), out=64, factor=4)        # [1, 64, 128, 128]
    heat = sigmoid(Head(y, out=classes))
    size = Head(y, out=2)                                              # width, height
    offset = Head(y, out=2)                                            # sub-pixel center offset
    # peaks: 3x3 max pooling keeps the local maxima of the heatmap
    heat = Where(MaxPool(heat, kernel=3, stride=1, pad=:same) .== heat, heat, 0.0)
    let xs = for i in 0:128 {
        yield 1.0 * i
    }
    cx = Reshape(const(xs), [1, 128]) .+ offset[0, 0]
    cy = Reshape(const(xs), [128, 1]) .+ offset[0, 1]
    corners = Stack(cx - size[0, 0] / 2, cy - size[0, 1] / 2, cx + size[0, 0] / 2,
                    cy + size[0, 1] / 2, axis=-1)
    corners = Reshape(corners * 4, [1, 128 * 128, 4])
    probs = Reshape(heat, [1, classes, 128 * 128])
    # _topk: the `top` best positions per class, then the `top` best of all (NMS at IoU 1 only
    # sorts)
    per_class = NonMaxSuppression(corners, probs, max_boxes=top, iou_threshold=1.0)
    s = Gather(Reshape(probs, [classes * 128 * 128]), per_class[:, 1] * 128 * 128 + per_class[:, 2])
    best = NonMaxSuppression(Unsqueeze(Gather(corners[0], per_class[:, 2]), axis=0),
                             Reshape(s, [1, 1, _]), max_boxes=top, iou_threshold=1.0)
    boxes = Gather(Gather(corners[0], per_class[:, 2]), best[:, 2])
    scores = Gather(s, best[:, 2])
    labels = Gather(per_class[:, 1], best[:, 2])
}
```

- **Fidelity:** faithful: the test-time network of `ctdet_coco_dla_2x` (`pose_dla_dcn.py`:
  `DLASeg` with `dla34`, `DLAUp`, `IDAUp`, heads with `head_conv` 256) for a 512x512 input with
  `ctdet_decode` (`_nms`, `_topk`, K = 100): 19,634,164 parameters (batch normalization statistics
  not counted). The trees of depth 2 in the official module also compute a projection of the
  max-pooled input that their inner tree recomputes and drops; the block leaves it out (41,728
  parameters in the checkpoint). The DLA-up steps are unrolled in the order of the official
  `DLAUp.forward`. `DCN` splits its offset convolution into 18 offsets and 9 sigmoid masks, as
  std `DeformConv` takes them. `_topk` (the 100 best positions per class, then the 100 best of
  all) is written with `NonMaxSuppression` at IoU 1, which suppresses nothing but lists and sorts
  (class, position) pairs. Boxes are scaled by the output stride 4, which equals
  `ctdet_post_process` for an image of exactly 512x512. With scaled random weights, the ONNX
  export gives the same 100 detections as a transcription of the official forward pass and
  decoding (largest difference 3e-5). Left out: the affine warp of the input and of the boxes for
  other image sizes, flip and multi-scale testing, and training (focal and L1 losses).
- **Std ops:** `Conv`, `BatchNorm`, `ReLU`, `MaxPool`, `DeformConv`, `ConvTranspose`
  (depthwise), `sigmoid`, `Concat`, `Where`, `Reshape`, `Stack`, `Unsqueeze`, `const`, `Gather`,
  `NonMaxSuppression`.
- **Local layers:** `ConvBN`, `Tree` (DLA tree of depth 1 with root), `Deform` (DCNv2 block),
  `Fuse` (IDA-up step), `Head`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime; `DeformConv` needs
  opset 19, lower opsets use the std decomposition).

## References

- **Paper:** Xingyi Zhou, Dequan Wang, Philipp Krähenbühl, "Objects as points", 2019.
  <https://arxiv.org/abs/1904.07850>
- **Code:** <https://github.com/xingyizhou/CenterNet> (`src/lib/models/networks/pose_dla_dcn.py`,
  `src/lib/models/decode.py`)
- **Reference implementation:** MMDetection CenterNet
  <https://github.com/open-mmlab/mmdetection/tree/main/configs/centernet>
- **Further reading:** Fisher Yu, Dequan Wang, Evan Shelhamer, Trevor Darrell, "Deep layer
  aggregation", CVPR 2018, <https://arxiv.org/abs/1707.06484>; Xizhou Zhu, Han Hu, Stephen Lin,
  Jifeng Dai, "Deformable ConvNets v2: more deformable, better results", CVPR 2019,
  <https://arxiv.org/abs/1811.11168>
