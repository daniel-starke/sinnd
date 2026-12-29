---
name: PointPillars
authors: [Alex H. Lang, Sourabh Vora, Holger Caesar, Lubing Zhou, Jiong Yang, et al.]
organization: [nuTonomy (an Aptiv company)]
published: 2018-12-14
venue: CVPR 2019
field: vision/3d
fields: [vision/detection, robotics]
tags: [cnn, lidar, point-cloud, 3d-detection, bird's-eye-view, pillars, one-stage-detector, anchors, nms]
parameters:
  PointPillars KITTI car (xyres_16): 4.8M
license: MIT (official code)
sinnd: faithful
---

# PointPillars

PointPillars detects 3D objects in LiDAR point clouds by grouping the points into vertical
columns (pillars), encoding each pillar with a tiny PointNet and scattering the features into a
bird's-eye-view pseudo-image that an ordinary 2D convolutional detector processes. Without 3D
convolutions it ran at 62 Hz on a 1080 Ti while leading the KITTI benchmarks, and it became the
standard fast LiDAR detector of driving stacks.

## Purpose and applications

3D object detection for autonomous driving and robotics needs boxes with position, size and
heading from LiDAR at sensor rate. Voxel-based detectors (VoxelNet, SECOND) are accurate but slow
because of 3D (sparse) convolutions, projection-based ones lose information. PointPillars learns
the encoding of whole vertical columns, so only 2D convolutions remain; it is deployed on
embedded GPUs (TensorRT) and is a baseline in KITTI, nuScenes and Waymo benchmarks.

## Key innovations

- **Pillar encoder**: points are grouped into an x-y grid of unbounded height (0.16 m pillars);
  every point is decorated with its offset from the pillar's point mean and from the pillar
  center (9 features), passed through a shared linear layer with batch normalization and ReLU,
  and max-pooled per pillar; at most 12,000 non-empty pillars of 100 points each.
- **Pseudo-image by scattering**: the pillar features are scattered back to their grid cells,
  giving a dense `[64, 496, 432]` bird's-eye-view image for a 2D backbone, with no z
  discretization to tune and no 3D convolutions.
- **Speed**: the whole network is dense 2D convolutions plus a scatter, which made 62 Hz (105 Hz
  for a faster variant) possible at state-of-the-art accuracy.

## Architecture

The non-empty pillars of a sweep (`[P, 100, 4]`: x, y, z, reflectance) are decorated, encoded to
64 features and scattered onto the 496 x 432 canvas (x in [0, 69.12) m, y in [-39.68, 39.68) m).
The backbone (the RPN of VoxelNet/SECOND) has three blocks at strides 2, 4, 8 of the canvas with
4, 6, 6 3x3 convolutions (64, 128, 256 channels); transposed convolutions bring each block to
stride 2 with 128 channels, and their concatenation (384 channels, 248 x 216) feeds 1x1 heads for
the class score, the 7 box residuals and 2 direction logits of each of the two anchors per cell
(car anchor 1.6 x 3.9 x 1.56 m at yaw 0 and π/2). Boxes are decoded with the SECOND box coder
(center offsets scaled by the anchor diagonal, log size ratios, yaw residual). At test time the
anchors over occupied pillars with a sigmoid score of at least 0.05 are candidates; the best 1000
go through NMS of their axis-aligned bird's-eye-view boxes at IoU 0.5 and the best 300 remain;
the direction classifier flips the yaw by π where needed. Reference variant: nutonomy
`pointpillars/car/xyres_16` on KITTI.

| Stage | Operation | Output shape |
|---|---|---|
| Input | non-empty pillars, point counts, grid coordinates | `[P, 100, 4]`, `[P]`, `[P, 4]` |
| Pillar feature net | decoration, linear 9 to 64, BN, ReLU, max over points | `[P, 64]` |
| Scatter | pillar features onto the BEV canvas | `[1, 64, 496, 432]` |
| Backbone | three strided blocks, upsampled and concatenated | `[1, 384, 248, 216]` |
| Heads | class, box and direction per anchor | `[107136]`, `[107136, 7]`, `[107136, 2]` |
| Output | decoding, top 1000, BEV NMS 0.5, best 300, yaw flip | boxes `[_, 7]`, scores `[_]` |

## Features

- LiDAR-only, single sweep; any point count (at most 12,000 pillars of 100 points in the KITTI
  configuration); the grid resolution trades speed against accuracy (xyres 16 to 28).
- Separate KITTI models for cars and for pedestrians and cyclists in the official code; class
  generic in later implementations (OpenPCDet, MMDetection3D).
- Dense 2D network after one scatter: easy to export (ONNX `ScatterND`) and to run with TensorRT
  on embedded GPUs.

## Compute and data

- **Training data:** KITTI object detection (7,481 training sweeps, split into train and val);
  ground-truth database sampling and global and per-object augmentation.
- **Training cost:** Adam with learning rate 2e-4, decayed by 0.8 every 15 epochs, 160 epochs,
  batch size 2 (val) or 4 (test submission); runtime measured on an Intel i7 with a 1080 Ti.
- **Results:** KITTI test 3D AP for cars: 79.05 easy, 74.99 moderate, 68.30 hard (mAP over
  classes 59.20) at 62 Hz; KITTI val moderate cars: 87.98 BEV AP, 77.98 3D AP.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| PointPillars pedestrian and cyclist | 2018 | smaller anchors and their own model in the official code | — |
| Faster PointPillars | 2018 | larger pillars (0.28 m): 105 Hz at the accuracy of earlier methods | — |
| VoxelNet | 2017 | voxel feature encoding and 3D convolutions before the same RPN | — |
| SECOND | 2018 | sparse 3D convolutions over voxels, sine yaw loss and the box coder used here | — |
| CenterPoint | 2020 | center heatmap head on pillar or voxel backbones, two-stage refinement, tracking | — |
| OpenPCDet / MMDetection3D PointPillars | 2020 | multi-class anchors, rotated NMS, nuScenes and Waymo configurations | — |

## Lineage

- **Predecessors:** VoxelNet (voxel feature encoding, RPN), SECOND (box coder, data pipeline),
  PointNet (shared per-point layers with max pooling), [SSD](ssd.md) (anchor-based one-stage
  detection).
- **Successors:** CenterPoint, PointPillars in OpenPCDet and MMDetection3D,
  [BEVFormer](bevformer.md) and other bird's-eye-view detectors.

## Strengths and weaknesses

### Strengths

- Fast: 62 Hz on a 1080 Ti at KITTI-leading accuracy at publication, dense 2D convolutions only.
- No hand-crafted height discretization; the encoder learns from all points of a pillar.
- Simple to deploy and quantize; widely available in toolkits and embedded SDKs.

### Weaknesses

- Vertical detail is pooled away: objects stacked in z share a pillar, small objects
  (pedestrians) suffer at coarse resolutions.
- Axis-aligned anchors per class and an anchor-based head need per-dataset anchor sizes; the
  official model is single-class.
- The bird's-eye-view NMS of the official code works on axis-aligned (standup) boxes, which
  over- or under-suppresses rotated objects.

## SiNND

```sinnd
import std.nn

layer PillarFeatureNet(pillars: [P, M, 4], @dtype(:int64) counts: [P],
                       @dtype(:int64) coords: [P, 4];
                       voxel: (float, float), origin: (float, float), cols: int, rows: int,
                       width: int = 64)
    -> (features: [P, width]) {
    """
    Pillar feature net: every point `(x, y, z, r)` is augmented by its offset from the mean of
    its pillar's points and its `(x, y)` offset from the pillar center (9 features); padded points
    are zeroed; a linear layer without bias, batch normalization (eps 1e-3) and ReLU per point,
    then the maximum over the pillar's points.
    """
    let slots = for i in 0:M + 1 {
        yield 1.0 * i
    }
    let xs = for j in 0:cols {
        yield j * voxel[0] + voxel[0] / 2 + origin[0]
    }
    let ys = for i in 0:rows {
        yield i * voxel[1] + voxel[1] / 2 + origin[1]
    }
    n = Gather(const(slots), counts)                                   # point count as float
    xyz = pillars[:, :, 0:3]
    cluster = xyz .- Sum(xyz, axes=(1,), keepdims=true) ./ Reshape(n, [P, 1, 1])
    centers = Stack(Gather(const(xs), coords[:, 3]), Gather(const(ys), coords[:, 2]), axis=-1)
    offset = pillars[:, :, 0:2] .- Unsqueeze(centers, axis=1)
    f = Concat(pillars, cluster, offset, axis=-1)                     # [P, M, 9]
    valid = Unsqueeze(arange(M), axis=0) .< Unsqueeze(counts, axis=1)
    f = Where(Unsqueeze(valid, axis=-1), f, 0.0)
    h = Rearrange(Linear(f, out=width, use_bias=false), [P, M, width], [P, width, M])
    features = Max(ReLU(BatchNorm(h, eps=1e-3)), axes=(2,))
}

layer ConvBN(x: [N, C, H, W]; out: int, stride: int = 1) -> (y) {
    """3x3 convolution without bias, batch normalization (eps 1e-3) and ReLU."""
    y = ReLU(BatchNorm(Conv(x; out, kernel=3, stride, pad=:same, use_bias=false),
                       eps=1e-3))
}

layer Up(x: [N, C, H, W]; out: int, stride: int) -> (y) {
    """Transposed convolution with kernel and stride `stride`, batch normalization and ReLU."""
    y = ReLU(BatchNorm(ConvTranspose(x; out, kernel=stride, stride, use_bias=false), eps=1e-3))
}

layer RPN(x: [1, C, H, W]) -> (y: [1, 384, H / 2, W / 2]) {
    """
    Backbone of three strided blocks (3, 5, 5 extra convolutions; 64, 128, 256 channels) whose
    outputs are upsampled to half the canvas resolution and concatenated.
    """
    b1 = ConvBN(x, out=64, stride=2)
    for i in 0:3 {
        b1 = ConvBN(b1, out=64)
    }
    b2 = ConvBN(b1, out=128, stride=2)
    for i in 0:5 {
        b2 = ConvBN(b2, out=128)
    }
    b3 = ConvBN(b2, out=256, stride=2)
    for i in 0:5 {
        b3 = ConvBN(b3, out=256)
    }
    y = Concat(Up(b1, out=128, stride=1), Up(b2, out=128, stride=2), Up(b3, out=128, stride=4),
               axis=1)
}

layer Anchors(; rows: int, cols: int, stride: (float, float), offset: (float, float, float),
              size: (float, float, float))
    -> (anchors: [rows * cols * 2, 7]) {
    """
    Anchors `(x, y, z, w, l, h, yaw)` at every cell of the `rows` x `cols` feature map, with yaw
    0 and π/2, in the order (row, column, yaw).
    """
    let xs = for j in 0:cols {
        yield j * stride[0] + offset[0]
    }
    let ys = for i in 0:rows {
        yield i * stride[1] + offset[1]
    }
    let A = rows * cols * 2
    ax = Reshape(Expand(Reshape(const(xs), [1, cols, 1, 1]), [rows, cols, 2, 1]), [A, 1])
    ay = Reshape(Expand(Reshape(const(ys), [rows, 1, 1, 1]), [rows, cols, 2, 1]), [A, 1])
    yaw = Reshape(Expand(Reshape(const((0.0, 1.57)), [1, 1, 2, 1]), [rows, cols, 2, 1]), [A, 1])
    fixed = Expand(Reshape(const((offset[2], size[0], size[1], size[2])), [1, 4]), [A, 4])
    anchors = Concat(ax, ay, fixed[:, 0:1], fixed[:, 1:4], yaw, axis=1)
}

model PointPillars(pillars: [P, 100, 4], @dtype(:int64) counts: [P],
                   @dtype(:int64) coords: [P, 4], @dtype(:bool) anchor_mask: [107136];
                   score_thr: float = 0.05, iou: float = 0.5, pre_max: int = 1000,
                   post_max: int = 300)
    -> (boxes, scores) {
    """
    PointPillars for KITTI cars (nutonomy `pointpillars/car/xyres_16`): the non-empty pillars of
    a LiDAR sweep (`pillars` of at most 100 points `(x, y, z, reflectance)`, their point
    `counts` and grid `coords` (batch, z, y, x)) over x in [0, 69.12) and y in [-39.68, 39.68) with
    0.16 m pillars; `anchor_mask` marks the anchors over occupied pillars. Detections are boxes
    `(x, y, z, w, l, h, yaw)` in LiDAR coordinates with their scores.
    """
    let (rows, cols) = (496, 432)
    features = PillarFeatureNet(pillars, counts, coords; voxel=(0.16, 0.16),
                                origin=(0.0, -39.68), cols, rows)
    # scatter the pillar features onto the bird's-eye-view canvas
    cells = Unsqueeze(coords[:, 2] * cols + coords[:, 3], axis=1)
    canvas = ScatterND(zeros([rows * cols, 64]), cells, features)
    canvas = Rearrange(canvas, [(rows, cols), C], [1, C, rows, cols])
    x = RPN(canvas)                                                    # [1, 384, 248, 216]
    let A = 248 * 216 * 2
    let K = 2                                                          # anchors per cell
    deltas = Rearrange(Conv(x, out=14, kernel=1), [B, (K, Cd), H, W], [(B, H, W, K), Cd])
    logits = Rearrange(Conv(x, out=2, kernel=1), [B, K, H, W], [(B, H, W, K)])
    directions = Rearrange(Conv(x, out=4, kernel=1), [B, (K, Cr), H, W], [(B, H, W, K), Cr])
    # decode against the anchors (SECOND box coder)
    a = Anchors(rows=248, cols=216, stride=(0.32, 0.32), offset=(0.16, -39.52, -1.78),
                size=(1.6, 3.9, 1.56))
    diagonal = sqrt(a[:, 3:4] .* a[:, 3:4] + a[:, 4:5] .* a[:, 4:5])
    wlh = exp(deltas[:, 3:6]) .* a[:, 3:6]
    xy = deltas[:, 0:2] .* diagonal + a[:, 0:2]
    z = deltas[:, 2:3] .* a[:, 5:6] + (a[:, 2:3] + 0.5 * a[:, 5:6]) - 0.5 * wlh[:, 2:3]
    decoded = Concat(xy, z, wlh, deltas[:, 6:7] + a[:, 6:7], axis=1)
    probs = Where(anchor_mask, sigmoid(logits), 0.0)
    # the `pre_max` best anchors, then NMS of their axis-aligned BEV boxes (pixel-style areas)
    (best, top) = TopK(probs, k=pre_max)
    b = Gather(decoded, top)
    yaw = b[:, 6:7]
    ex = 0.5 * (abs(b[:, 3:4] .* cos(yaw)) + abs(b[:, 4:5] .* sin(yaw)))
    ey = 0.5 * (abs(b[:, 3:4] .* sin(yaw)) + abs(b[:, 4:5] .* cos(yaw)))
    standup = Concat(b[:, 0:1] - ex, b[:, 1:2] - ey, b[:, 0:1] + ex + 1.0, b[:, 1:2] + ey + 1.0,
                     axis=1)
    kept = NonMaxSuppression(Unsqueeze(standup, axis=0), Reshape(best, [1, 1, pre_max]),
                             max_boxes=post_max, iou_threshold=iou, score_threshold=score_thr)
    chosen = Gather(b, kept[:, 2])
    scores = Gather(best, kept[:, 2])
    # direction classifier: flip the yaw by π where its sign disagrees with the predicted class
    flip = ArgMax(Gather(directions, Gather(top, kept[:, 2])), axis=-1) .== 1
    turned = Where((chosen[:, 6] .> 0.0) .!= flip, chosen[:, 6] + 3.141592653589793, chosen[:, 6])
    boxes = Concat(chosen[:, 0:6], Unsqueeze(turned, axis=1), axis=1)
}
```

- **Fidelity:** faithful: the test path of the official nutonomy `second.pytorch`
  `configs/pointpillars/car/xyres_16.proto` (`PillarFeatureNet` with one 64-feature layer,
  `PointPillarsScatter`, `RPN` with layer numbers 3, 5, 5 and upsample strides 1, 2, 4,
  `GroundBox3dCoder`, `VoxelNet.predict` with `use_rotate_nms: false`, `nms_pre_max_size` 1000,
  `nms_post_max_size` 300, score threshold 0.05, IoU 0.5): 4,814,804 parameters. The standup NMS
  of `nms_gpu` uses areas with `+1` (pixel style, here in meters), which the export reproduces by
  adding 1 to the upper box corners. Voxelization and the `anchors_mask` of the data pipeline
  (anchors whose area covers an occupied pillar, `anchor_area_threshold` 1) are inputs; masked
  anchors get score 0. Point counts and grid indices become floats by table lookups, since the
  graph has no cast. `NonMaxSuppression` drops scores equal to the threshold, the official code
  keeps them (`>=`). With scaled random weights on synthetic sweeps of about 59,000 pillars, the
  ONNX export gives the same detections as an own transcription of the official code (scores
  within 2e-6, boxes within 2e-4 m), apart from a box with a score exactly at the threshold. Left
  out: voxelization, the camera projection of the boxes for KITTI evaluation, and training (focal,
  smooth L1 and direction losses, anchor assignment, augmentation).
- **Std ops:** `Linear`, `BatchNorm`, `ReLU`, `Conv`, `ConvTranspose`, `ScatterND`, `zeros`, `Max`,
  `Sum`, `ArgMax`, `TopK`, `Where`, `Gather`, `NonMaxSuppression`, `sigmoid`, `exp`, `sqrt`, `sin`,
  `cos`, `abs`, `arange`, `const`, `Reshape`, `Rearrange`, `Expand`, `Unsqueeze`, `Stack`, `Concat`.
- **Local layers:** `PillarFeatureNet`, `ConvBN`, `Up`, `RPN`, `Anchors`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Alex H. Lang, Sourabh Vora, Holger Caesar, Lubing Zhou, Jiong Yang, Oscar Beijbom,
  "PointPillars: fast encoders for object detection from point clouds", CVPR 2019.
  <https://arxiv.org/abs/1812.05784>
- **Code:** <https://github.com/nutonomy/second.pytorch> (`second/pytorch/models/pointpillars.py`,
  `second/pytorch/models/voxelnet.py`, `second/configs/pointpillars/car/xyres_16.proto`)
- **Reference implementation:** OpenPCDet PointPillar
  <https://github.com/open-mmlab/OpenPCDet/blob/master/tools/cfgs/kitti_models/pointpillar.yaml>
- **Further reading:** Yin Zhou, Oncel Tuzel, "VoxelNet: end-to-end learning for point cloud
  based 3D object detection", CVPR 2018, <https://arxiv.org/abs/1711.06396>; Tianwei Yin, Xingyi
  Zhou, Philipp Krähenbühl, "Center-based 3D object detection and tracking", CVPR 2021,
  <https://arxiv.org/abs/2006.11275>
