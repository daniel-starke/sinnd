---
name: BEVFormer
aliases: [BEVFormer-Base, BEVFormer-S]
authors: [Zhiqi Li, Wenhai Wang, Hongyang Li, Enze Xie, Chonghao Sima, et al.]
organization: [Nanjing University, Shanghai AI Laboratory, The University of Hong Kong]
published: 2022-03-31
venue: ECCV 2022
field: vision/3d
fields: [vision/detection, robotics]
tags: [transformer, bev, multi-camera, deformable-attention, temporal, 3d-detection, detr]
parameters:
  BEVFormer-Base (R101-DCN, released checkpoint): 69.0M
sinnd: faithful
---

# BEVFormer

BEVFormer builds a bird's-eye-view (BEV) feature map of the scene around a car from six camera
images with a transformer: a grid of learned BEV queries looks up image features of the 3D points
above each cell (spatial cross-attention) and the BEV map of the previous frame (temporal
self-attention). A DETR-style head detects 3D boxes on it. It raised camera-only nuScenes detection
to 56.9 NDS and made query-based BEV encoders the standard of vision-centric driving perception.

## Purpose and applications

Autonomous driving plans in a top-down frame, but cameras see the scene in perspective. BEVFormer
lifts multi-camera features into one BEV representation without predicting depth, fuses time to
estimate velocities and see occluded objects, and serves several heads (3D detection, map
segmentation). It is the basis of many camera-only and camera-LiDAR systems for detection,
segmentation, occupancy and planning (UniAD).

## Key innovations

- **Grid-shaped BEV queries**: one learned query per BEV cell (200x200 over ±51.2 m) with a
  learned row and column position embedding; the encoder refines them into the BEV features.
- **Spatial cross-attention**: every BEV query lifts its cell to a pillar of 4 reference heights,
  projects them into all cameras with the calibration, and runs deformable attention around the
  projections only in the cameras that see the pillar; the results are averaged.
- **Temporal self-attention**: the previous BEV map, shifted and rotated by the ego motion, is
  attended with deformable attention whose offsets and weights depend on both maps; a recurrent
  fusion of history at the cost of one map.
- **Multi-task BEV**: detection and map segmentation heads share the BEV features.

## Architecture

Every camera image (1600x900, padded to 928) passes a ResNet-101 with DCNv2 in stages 4 and 5 and
an FPN with four levels of 256 channels (strides 8 to 64); camera and level embeddings are added
to the flattened features. The 40,000 BEV queries, plus an MLP of the CAN-bus signal, go through 6
encoder layers of temporal self-attention (8 heads, 4 points, to the aligned previous BEV and the
initial queries), spatial cross-attention (8 heads, 4 levels, 8 points: 2 per reference height)
and an FFN, each followed by LayerNorm. The decoder is a Deformable DETR decoder of 900 object
queries with 3D reference points, 6 layers of self-attention and deformable attention into the
BEV map, refined per layer by its regression branch. The last layer's class and box branches give
10 class logits and boxes (center, log size, yaw as sine and cosine, velocity); the
`NMSFreeCoder` keeps the 300 best (query, class) pairs without NMS. Reference variant:
`bevformer_base` (R101-DCN, 24 epochs).

| Stage | Operation | Output shape |
|---|---|---|
| Input | six mean-subtracted BGR images, CAN bus, lidar2img, previous BEV | `[1, 6, 3, 928, 1600]` |
| Backbone and FPN | ResNet-101-DCN, 4 levels of 256 | `[6, 256, 116, 200]` ... `[6, 256, 15, 25]` |
| Camera tokens | flattened levels with camera and level embeddings | `[6, 30825, 256]` |
| Encoder | 6 x (temporal self-attention, spatial cross-attention, FFN) | BEV `[1, 40000, 256]` |
| Decoder | 6 x (self-attention, deformable BEV attention, FFN), box refinement | `[900, 256]` |
| Output | class and box branches, top 300 pairs in range | boxes `[_, 9]`, scores, labels |

## Features

- Six surround cameras with known calibration (lidar2img per camera); 1600x900 images.
- Temporal: each frame reuses the previous BEV map (aligned with the CAN-bus ego motion), so
  velocities come from one pass per frame; the first frame of a scene runs without history.
- BEV features for several heads (3D detection, map segmentation); tiny (R50, 50x50 BEV, 3
  encoder layers) and small (R101-DCN, 150x150, 3 layers) configurations are released.
- 1.7 FPS on a V100 for the base model (391 ms backbone, 130 ms BEVFormer, 19 ms head).

## Compute and data

- **Training data:** nuScenes (1000 scenes, six cameras, 10 detection classes), Waymo;
  ResNet-101-DCN initialized from FCOS3D, VoVNet-99 from DD3D; queues of 4 frames in training.
- **Training cost:** 24 epochs at a learning rate of 2e-4; about 28.5 GB of GPU memory for the
  base configuration.
- **Results:** BEVFormer-Base (R101-DCN) on nuScenes val: 51.7 NDS, 41.6 mAP; with VoVNet-99 on
  nuScenes test: 56.9 NDS, 48.1 mAP, against 47.9 NDS for DETR3D. Released tiny and small models:
  35.4 and 47.9 NDS on val.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| BEVFormer-S | 2022 | static: no temporal self-attention | — |
| BEVFormer tiny, small | 2022 | R50 or R101-DCN, 50x50 or 150x150 BEV, 3 encoder layers, one level | — |
| BEVFormer v2 | 2022 | modern backbones with perspective supervision, two-stage decoder | — |
| Lift-Splat-Shoot | 2020 | per-pixel depth distributions lift features into a BEV grid | — |
| BEVDet, BEVDepth | 2021 | LSS-style lifting with BEV encoders; supervised depth (BEVDepth) | — |
| BEVFusion | 2022 | camera BEV (LSS) fused with LiDAR BEV features | — |
| DETR3D, PETR | 2021 | object queries attend to image features without a BEV map | — |

## Lineage

- **Predecessors:** [Deformable DETR](deformable-detr.md) (deformable attention, decoder),
  [DETR](detr.md), DETR3D (3D-to-2D queries), Lift-Splat-Shoot (BEV from cameras),
  [ResNet](resnet.md) with DCN, [FPN](fpn.md).
- **Successors:** BEVFormer v2, UniAD (planning on BEVFormer features), occupancy networks;
  camera-LiDAR fusion with BEVFusion; [PointPillars](pointpillars.md) is the LiDAR BEV
  counterpart.

## Strengths and weaknesses

### Strengths

- Camera-only detection close to LiDAR baselines: 56.9 NDS on nuScenes test, 9.0 above DETR3D.
- Temporal fusion at the cost of one BEV map: velocity error 0.378 against 0.845 for DETR3D
  (mAVE, test).
- One BEV representation for several tasks, with no explicit depth prediction.

### Weaknesses

- Heavy: the R101-DCN backbone on six 1600x900 images dominates (391 ms of 540 ms on a V100), and
  the 40,000 queries attend to 6 cameras, 4 levels and 32 points each.
- Needs exact calibration and ego motion; the BEV range and resolution are fixed at training.
- Deformable attention with data-dependent sampling is hard to deploy on some accelerators.

## SiNND

```sinnd
import std.nn

layer ConvBN(x: [N, C, H, W]; out: int, kernel: int, stride: int = 1, pad: int = 0) -> (y) {
    """Convolution without bias and frozen batch normalization."""
    y = BatchNorm(Conv(x; out, kernel, stride, pad, use_bias=false))
}

layer DeformBN(x: [N, C, H, W]; out: int) -> (y) {
    """
    DCNv2 3x3 convolution (mmcv `ModulatedDeformConv2dPack`): a 3x3 convolution predicts 18
    offsets and 9 modulation scalars (sigmoid) per position; frozen batch normalization.
    """
    t = Conv(x, out=27, kernel=3, pad=:same)
    y = DeformConv(x, t[:, 0:18], sigmoid(t[:, 18:27]); out, kernel=3, pad=:same, use_bias=false)
    y = BatchNorm(y)
}

layer Stage(x: [N, C, H, W]; out: int, blocks: int, stride: int, deform: bool) -> (y) {
    """
    ResNet stage of caffe-style bottlenecks (stride in the first 1x1 convolution); `deform` makes
    the 3x3 convolutions DCNv2. The first block has a projection shortcut.
    """
    y = x
    for i in 0:blocks {
        let s = ifelse(i == 0, stride, 1)
        b = ReLU(ConvBN(y, out=out / 4, kernel=1, stride=s))
        if deform {
            b = ReLU(DeformBN(b, out=out / 4))
        } else {
            b = ReLU(ConvBN(b, out=out / 4, kernel=3, pad=1))
        }
        b = ConvBN(b; out, kernel=1)
        if i == 0 {
            y = ReLU(b + ConvBN(y; out, kernel=1, stride=s))
        } else {
            y = ReLU(b + y)
        }
    }
}

layer ResNet101FPN(img: [N, 3, H, W]; width: int) -> (p3, p4, p5, p6) {
    """
    ResNet-101 with DCNv2 in stages 4 and 5, and an FPN over C3 to C5 with an extra level from a
    strided 3x3 convolution of ReLU(P5).
    """
    x = ReLU(ConvBN(img, out=64, kernel=7, stride=2, pad=3))
    x = MaxPool(x, kernel=3, stride=2, pad=:same)
    c2 = Stage(x, out=256, blocks=3, stride=1, deform=false)
    c3 = Stage(c2, out=512, blocks=4, stride=2, deform=false)               # stride 8
    c4 = Stage(c3, out=1024, blocks=23, stride=2, deform=true)              # stride 16
    c5 = Stage(c4, out=2048, blocks=3, stride=2, deform=true)               # stride 32
    t3 = Conv(c3, out=width, kernel=1)
    t4 = Conv(c4, out=width, kernel=1)
    t5 = Conv(c5, out=width, kernel=1)
    t4 = t4 + Resize(t5, scale=(2, 2))
    t3 = t3 + Resize(t4, scale=(2, 2))
    p3 = Conv(t3, out=width, kernel=3, pad=:same)
    p4 = Conv(t4, out=width, kernel=3, pad=:same)
    p5 = Conv(t5, out=width, kernel=3, pad=:same)
    p6 = Conv(ReLU(p5), out=width, kernel=3, stride=2, pad=:same)             # stride 64
}

layer Centers(; rows: int, cols: int) -> (points: [rows * cols, 2]) {
    """Cell centers `(x, y)` in [0, 1] of a rows x cols grid in row-major order."""
    let xs = for j in 0:cols {
        yield (j + 0.5) / cols
    }
    let ys = for i in 0:rows {
        yield (i + 0.5) / rows
    }
    px = Expand(Reshape(const(xs), [1, cols, 1]), [rows, cols, 1])
    py = Expand(Reshape(const(ys), [rows, 1, 1]), [rows, cols, 1])
    points = Reshape(Concat(px, py, axis=-1), [rows * cols, 2])
}

layer EgoMotion(can_bus: [1, 18], prev_bev: [1, Q, D]; rows: int, cols: int, cell: float)
    -> (shift: [1, 2], rotated: [1, Q, D]) {
    """
    Aligns the previous BEV with the current ego pose: the BEV grid shift of the ego translation
    (can-bus deltas `x`, `y` and yaw `[16]`), and the previous BEV rotated by the yaw change
    `[17]` in degrees about the grid center (torchvision `rotate`, nearest, zero fill).
    """
    dx = can_bus[:, 0:1]
    dy = can_bus[:, 1:2]
    yaw = can_bus[:, 16:17]
    shift_x = (sin(yaw) .* dx - cos(yaw) .* dy) / (cell * cols)
    shift_y = (cos(yaw) .* dx + sin(yaw) .* dy) / (cell * rows)
    shift = Concat(shift_x, shift_y, axis=-1)
    angle = Reshape(can_bus[:, 17:18] * (3.141592653589793 / 180.0), [1, 1, 1])
    let xs = for j in 0:cols {
        yield j + 0.5 - cols / 2.0
    }
    let ys = for i in 0:rows {
        yield i + 0.5 - rows / 2.0
    }
    gx = Reshape(const(xs), [1, 1, cols])
    gy = Reshape(const(ys), [1, rows, 1])
    sample_x = (cos(angle) .* gx .- sin(angle) .* gy) / (cols / 2.0)
    sample_y = (sin(angle) .* gx .+ cos(angle) .* gy) / (rows / 2.0)
    grid = Stack(sample_x, sample_y, axis=-1)                                # [1, rows, cols, 2]
    maps = Rearrange(prev_bev, [B, (rows, cols), D], [B, D, rows, cols])
    rotated = GridSample(maps, grid, mode=:nearest)
    rotated = Rearrange(rotated, [B, D, rows, cols], [B, (rows, cols), D])
}

layer PointSampling(lidar2img: [1, V, 4, 4];
                    rows: int, cols: int, anchors: int, height: int, width: int,
                    range: (float, float, float, float, float, float))
    -> (points: [V, Q, anchors, 2], hit: [V, Q]) {
    """
    Projects `anchors` heights of every BEV pillar into every camera: image points in [0, 1] and
    whether a camera sees the query (some anchor in front of it and inside the image).
    """
    let Q = rows * cols
    # anchor heights: linspace(0.5, Z - 0.5, anchors) / Z for a range of Z meters
    let Z = range[5] - range[2]
    let zs = for k in 0:anchors {
        yield (0.5 + k * (Z - 1.0) / (anchors - 1)) / Z
    }
    xy = Centers(rows=rows, cols=cols)
    wx = xy[:, 0:1] * (range[3] - range[0]) + range[0]
    wy = xy[:, 1:2] * (range[4] - range[1]) + range[1]
    wz = Reshape(const(zs), [anchors, 1, 1]) * (range[5] - range[2]) + range[2]
    world = Concat(Expand(Concat(wx, wy, axis=-1), [anchors, Q, 2]), Expand(wz, [anchors, Q, 1]),
                   ones([anchors, Q, 1]), axis=-1)                           # [anchors, Q, 4]
    cam = Reshape(world, [1, anchors * Q, 4]) * lidar2img[0]'
    depth = cam[:, :, 2:3]                                                   # [V, anchors * Q, 1]
    uv = cam[:, :, 0:2] ./ max(depth, 1e-5) ./ const((1.0 * width, 1.0 * height))
    u = uv[:, :, 0:1]
    v = uv[:, :, 1:2]
    visible = (depth .> 1e-5) .& (v .> 0.0) .& (v .< 1.0) .& (u .< 1.0) .& (u .> 0.0)
    points = Rearrange(uv, [V, (anchors, Q), K], [V, Q, anchors, K])
    hit = Any(Reshape(visible, [V, anchors, Q]), axes=(1,))
}

layer DeformableSampling(value: [B, S, D], locations: [B, Q, M, L, P, 2],
                         weights: [B, Q, M, L, P];
                         levels: ((int, int)...))
    -> (y: [B, Q, D]) {
    """
    Core of multi-scale deformable attention (mmcv `multi_scale_deformable_attn_pytorch`): per
    head, bilinear samples of every level at `locations` in [0, 1], weighted and summed.
    """
    let Dh = D / M
    let sizes = for level in levels {
        yield level[0] * level[1]
    }
    grids = Rearrange(locations * 2.0 - 1.0, [B, Q, M, L, P, K], [(B, M), Q, L, P, K])
    mix = Rearrange(weights, [B, Q, M, L, P], [(B, M), 1, Q, L, P])
    values = Split(Reshape(value, [B, S, M, Dh]), sizes, axis=1)
    y = zeros([B * M, Dh, Q])
    for l in 0:L {
        let (Hl, Wl) = levels[l]
        maps = Rearrange(values[l], [B, (Hl, Wl), M, Dh], [(B, M), Dh, Hl, Wl])
        samples = GridSample(maps, grids[:, :, l])                          # [B * M, Dh, Q, P]
        y = y + Sum(samples .* mix[:, :, :, l], axes=(3,))
    }
    y = Rearrange(y, [(B, M), Dh, Q], [B, Q, (M, Dh)])
}

layer TemporalSelfAttention(x: [1, Q, D], pos: [Q, D], prev: [1, Q, D], current: [1, Q, D],
                            reference: [Q, 2], shift: [1, 2];
                            rows: int, cols: int, heads: int = 8, points: int = 4)
    -> (y: [1, Q, D]) {
    """
    Temporal self-attention: deformable attention into the aligned previous BEV (around the
    shifted reference points) and into the initial BEV queries; offsets and weights come from
    the previous BEV concatenated with the queries; the two results are averaged.
    """
    query = Concat(prev, x .+ pos, axis=-1)                                  # [1, Q, 2D]
    offsets = Reshape(Linear(query, out=heads * 2 * points * 2), [Q, heads, 2, points, 2])
    weights = Softmax(Reshape(Linear(query, out=heads * 2 * points), [Q, heads, 2, points]))
    values = Linear(Concat(prev, current, axis=0), out=D)                    # [2, Q, D]
    origins = Reshape(Stack(reference .+ shift, reference), [2, Q, 1, 1, 1, 2])
    steps = Rearrange(offsets, [Q, heads, F, points, K], [F, Q, heads, 1, points, K])
    locations = origins .+ steps ./ const((1.0 * cols, 1.0 * rows))
    mix = Rearrange(weights, [Q, heads, F, points], [F, Q, heads, 1, points])
    sampled = DeformableSampling(values, locations, mix, levels=((rows, cols),))
    y = x + Linear(Mean(sampled, axes=(0,), keepdims=true), out=D)
}

layer SpatialCrossAttention(x: [1, Q, D], value: [V, S, D], ref_cam: [V, Q, Z, 2], hit: [V, Q];
                            levels: ((int, int)...), heads: int = 8, points: int = 8)
    -> (y: [1, Q, D]) {
    """
    Spatial cross-attention: every BEV query samples `points` per head and level around the
    projections of its pillar anchors in every camera that sees it (points / Z per anchor); the
    results of the hit cameras are averaged.
    """
    let L = len(levels)
    let widths = for level in levels {
        yield 1.0 * level[1]
    }
    let heights = for level in levels {
        yield 1.0 * level[0]
    }
    sizes_xy = Rearrange(const((widths, heights)), [K, L], [L, 1, 1, K])
    offsets = Reshape(Linear(x, out=heads * L * points * 2), [1, Q, heads, L, points / Z, Z, 2])
    weights = Softmax(Reshape(Linear(x, out=heads * L * points), [1, Q, heads, L * points]))
    anchors = Reshape(ref_cam, [V, Q, 1, 1, 1, Z, 2])
    locations = Reshape(anchors .+ offsets ./ sizes_xy, [V, Q, heads, L, points, 2])
    mix = Expand(Reshape(weights, [1, Q, heads, L, points]), [V, Q, heads, L, points])
    per_camera = DeformableSampling(Linear(value, out=D), locations, mix; levels)
    seen = Where(hit, 1.0, 0.0)                                              # [V, Q]
    slots = Sum(per_camera .* Unsqueeze(seen, axis=-1), axes=(0,))           # [Q, D]
    count = max(Sum(seen, axes=(0,)), 1.0)                                   # [Q]
    y = x + Unsqueeze(Linear(slots ./ Unsqueeze(count, axis=-1), out=D), axis=0)
}

layer EncoderLayer(x: [1, Q, D], pos: [Q, D], prev: [1, Q, D], current: [1, Q, D],
                   reference: [Q, 2], shift: [1, 2], value: [V, S, D], ref_cam: [V, Q, Z, 2],
                   hit: [V, Q];
                   rows: int, cols: int, levels: ((int, int)...), ffn: int)
    -> (y) {
    """BEVFormer encoder layer: temporal self-attention, spatial cross-attention, FFN; post-norm."""
    y = LayerNorm(TemporalSelfAttention(x, pos, prev, current, reference, shift; rows, cols))
    y = LayerNorm(SpatialCrossAttention(y, value, ref_cam, hit; levels))
    y = LayerNorm(y + Linear(ReLU(Linear(y, out=ffn)), out=D))
}

layer SelfAttention(x: [1, Q, D], query_pos: [Q, D]; heads: int) -> (y: [1, Q, D]) {
    """`nn.MultiheadAttention` among the queries; positions are added to queries and keys."""
    qk = x .+ query_pos
    a = ScaledDotProductAttention(Linear(qk, out=D), Linear(qk, out=D), Linear(x, out=D); heads)
    y = Linear(a, out=D)
}

layer DecoderLayer(t: [1, Q, D], query_pos: [Q, D], reference: [1, Q, 3], bev: [1, S, D];
                   rows: int, cols: int, heads: int, ffn: int)
    -> (y) {
    """
    Detection decoder layer: self-attention among the object queries, deformable attention from
    each query's reference point into the BEV features, FFN; post-norm.
    """
    y = LayerNorm(t + SelfAttention(t, query_pos; heads))
    points = Reshape(reference[:, :, 0:2], [1, Q, 1, 2])
    a = MultiScaleDeformableAttention(y .+ query_pos, points, bev; levels=((rows, cols),), heads)
    y = LayerNorm(y + a)
    y = LayerNorm(y + Linear(ReLU(Linear(y, out=ffn)), out=D))
}

layer RegBranch(x: [B..., D]) -> (y: [B..., 10]) {
    """Box regression: (cx, cy, log w, log l, cz, log h, sin, cos, vx, vy), centers as logits."""
    y = Linear(ReLU(Linear(ReLU(Linear(x, out=D)), out=D)), out=10)
}

layer InverseSigmoid(x: [S...]) -> (y: [S...]) {
    """`log(x / (1 - x))` with both clamped at 1e-5."""
    p = min(max(x, 0.0), 1.0)
    y = log(max(p, 1e-5) ./ max(1.0 - p, 1e-5))
}

model BEVFormer(img: [1, 6, 3, 928, 1600], can_bus: [1, 18], lidar2img: [1, 6, 4, 4],
                prev_bev: [1, 40000, 256];
                classes: int = 10, width: int = 256, rows: int = 200, cols: int = 200,
                queries: int = 900, depth: int = 6, ffn: int = 512, max_boxes: int = 300)
    -> (bev: [1, 40000, 256], boxes: [_, 9], scores: [_], labels: [_]) {
    """
    BEVFormer-Base (official `bevformer_base`) for one frame of six mean-subtracted BGR camera
    images (1600x900 padded to 928): a ResNet-101-DCN FPN per camera, a 200x200 BEV grid over
    +-51.2 m refined by 6 encoder layers of temporal self-attention to `prev_bev` and spatial
    cross-attention to the cameras, and a deformable DETR decoder of 900 queries with box
    refinement. `can_bus[0:3]` and `can_bus[17]` hold the ego motion since the previous frame;
    `bev` is the `prev_bev` of the next frame. The best `max_boxes` (query, class) pairs with
    centers inside the post-processing range are the detections, without NMS.
    """
    let range = (-51.2, -51.2, -5.0, 51.2, 51.2, 3.0)
    let Q = rows * cols
    (p3, p4, p5, p6) = ResNet101FPN(Reshape(img, [6, 3, 928, 1600]); width)
    let levels = ((size(p3, 2), size(p3, 3)), (size(p4, 2), size(p4, 3)),
                  (size(p5, 2), size(p5, 3)), (size(p6, 2), size(p6, 3)))
    # camera tokens of all levels with camera and level embeddings
    param cams_embeds: [6, width]
    param level_embeds: [4, width]
    tokens = for (l, p) in enumerate((p3, p4, p5, p6)) {
        flat = Rearrange(p, [Vc, Cw, Hl, Wl], [Vc, (Hl, Wl), Cw])
        yield flat .+ Reshape(cams_embeds, [6, 1, width]) .+ level_embeds[l:l + 1]
    }
    value = Concat(tokens..., axis=1)                                        # [6, 30825, 256]
    # BEV queries with the can-bus signal, learned row and column positions
    param bev_embedding: [Q, width]
    param row_embed: [rows, width / 2]
    param col_embed: [cols, width / 2]
    signal = Linear(ReLU(Linear(can_bus, out=width / 2)), out=width)
    current = Unsqueeze(bev_embedding .+ LayerNorm(ReLU(signal)), axis=0)   # [1, Q, 256]
    let half = width / 2
    column_pos = Expand(Reshape(col_embed, [1, cols, half]), [rows, cols, half])
    row_pos = Expand(Reshape(row_embed, [rows, 1, half]), [rows, cols, half])
    pos = Reshape(Concat(column_pos, row_pos, axis=-1), [Q, width])
    let cell = (range[3] - range[0]) / rows
    (shift, prev) = EgoMotion(can_bus, prev_bev; rows, cols, cell)
    reference = Centers(rows=rows, cols=cols)
    (ref_cam, hit) = PointSampling(lidar2img; rows, cols, anchors=4, range, height=928, width=1600)
    bev = current
    for i in 0:depth {
        bev = EncoderLayer(bev, pos, prev, current, reference, shift, value, ref_cam, hit;
                           rows, cols, levels, ffn)
    }
    # decoder: learned query positions and contents, 3-D reference points refined per layer
    param query_embedding: [queries, 2 * width]
    query_pos = query_embedding[:, 0:width]
    t = Unsqueeze(query_embedding[:, width:2 * width], axis=0)
    anchors = Unsqueeze(sigmoid(Linear(query_pos, out=3)), axis=0)           # [1, 900, 3]
    for i in 0:depth - 1 {
        t = DecoderLayer(t, query_pos, anchors, bev; rows, cols, heads=8, ffn)
        d = RegBranch(t)
        centers = d[:, :, 0:2] + InverseSigmoid(anchors[:, :, 0:2])
        heights = d[:, :, 4:5] + InverseSigmoid(anchors[:, :, 2:3])
        anchors = sigmoid(Concat(centers, heights, axis=-1))
    }
    # the last layer's refined points are unused: its boxes are the detections
    t = DecoderLayer(t, query_pos, anchors, bev; rows, cols, heads=8, ffn)[0]
    d = RegBranch(t)
    a = anchors[0]
    h = Linear(t, out=width)
    h = ReLU(LayerNorm(Linear(ReLU(LayerNorm(h)), out=width)))
    logits = Linear(h, out=classes)
    # NMSFreeCoder: denormalized boxes of the best (query, class) pairs
    cx = sigmoid(d[:, 0:1] + InverseSigmoid(a[:, 0:1])) * (range[3] - range[0]) + range[0]
    cy = sigmoid(d[:, 1:2] + InverseSigmoid(a[:, 1:2])) * (range[4] - range[1]) + range[1]
    cz = sigmoid(d[:, 4:5] + InverseSigmoid(a[:, 2:3])) * (range[5] - range[2]) + range[2]
    sizes = exp(Concat(d[:, 2:4], d[:, 5:6], axis=-1))                       # w, l, h
    yaw = atan2(d[:, 6:7], d[:, 7:8])
    all = Concat(cx, cy, cz - 0.5 * sizes[:, 2:3], sizes, yaw, d[:, 8:10], axis=-1) # [900, 9]
    (best_scores, best) = TopK(Reshape(sigmoid(logits), [queries * classes]), k=max_boxes)
    owner = Reshape(Expand(Reshape(arange(queries), [queries, 1]), [queries, classes]), [_])
    kinds = Reshape(Expand(Reshape(arange(classes), [1, classes]), [queries, classes]), [_])
    picked = Gather(all, Gather(owner, best))
    centers = Concat(cx, cy, cz, axis=-1)
    inside = All((Gather(centers, Gather(owner, best)) .>= const((-61.2, -61.2, -10.0)))
                 .& (Gather(centers, Gather(owner, best)) .<= const((61.2, 61.2, 10.0))), axes=(1,))
    # keep the pairs inside the range in score order: NMS at IoU 1 suppresses nothing
    masked = Where(inside, best_scores, -1.0)
    kept = NonMaxSuppression(zeros([1, max_boxes, 4]), Reshape(masked, [1, 1, max_boxes]);
                             max_boxes, iou_threshold=1.0, score_threshold=0.0)[:, 2]
    boxes = Gather(picked, kept)
    scores = Gather(best_scores, kept)
    labels = Gather(Gather(kinds, best), kept)
}
```

- **Fidelity:** faithful: the test path of the official `bevformer_base` for one frame with a
  previous BEV (`video_test_mode`): 68,359,047 parameters plus 105,344 BN statistics, equal to the
  released `bevformer_r101_dcn_24ep.pth` without the class branches of decoder layers 1 to 5
  (675,890 parameters used only by the training losses). The CAN-bus vector holds the ego motion
  since the previous frame (the detector subtracts the previous position and yaw change before);
  the BEV shift follows from it by the angle-difference identity (no atan2 needed), and the
  previous BEV is rotated by `can_bus[17]` degrees with `GridSample` (nearest), as torchvision
  `rotate`. The image size for the projections is the padded 928x1600, as `img_shape` in the
  code. Spatial cross-attention runs on all 6 x 40,000 (camera, query) pairs and masks those a
  camera does not see, which equals the official compaction ("rebatch") of the visible queries.
  The pillar heights are `linspace(0.5, 7.5, 4)` of an 8 m range, -4.5 to 2.5 m (the paper says
  -5 to 3 m); the FPN uses C3 to C5 (strides 8 to 64; the paper says 1/16 to 1/64). Center filter
  of the `NMSFreeCoder`: the pairs whose box center lies inside ±61.2 m and ±10 m are kept in score
  order with `NonMaxSuppression` at IoU 1, which suppresses nothing. With the released weights, on
  six random images with nuScenes-like intrinsics and a random previous BEV, the ONNX export gives
  the BEV map of a PyTorch transcription of the official code within 1.5e-4 and the same 300
  detections (boxes within 0.01, scores within 5e-5; near-tied scores may swap ranks). Left out:
  grid mask and the other training parts (queue of 4 frames, Hungarian matching, focal and L1
  losses), the first frame without history and the map segmentation head.
- **Std ops:** `Conv`, `BatchNorm`, `ReLU`, `MaxPool`, `DeformConv`, `Resize`, `GridSample`
  (`:nearest` and linear), `MultiScaleDeformableAttention`, `ScaledDotProductAttention`, `Linear`,
  `LayerNorm`, `Softmax`, `MatMul`, `sigmoid`, `log`, `exp`, `sin`, `cos`, `atan2`, `min`, `max`,
  `Where`, `Any`, `All`, `TopK`, `Gather`, `NonMaxSuppression`, `Split`, `Sum`, `Mean`, `Stack`,
  `Concat`, `Reshape`, `Rearrange`, `Expand`, `Unsqueeze`, `const`, `zeros`, `ones`, `arange`.
- **Local layers:** `ConvBN`, `DeformBN` (DCNv2 with BN), `Stage`, `ResNet101FPN`, `Centers`,
  `EgoMotion` (BEV shift and rotated previous BEV), `PointSampling` (pillar projection and
  visibility), `DeformableSampling` (sampling core of deformable attention),
  `TemporalSelfAttention`, `SpatialCrossAttention`, `EncoderLayer`, `SelfAttention`,
  `DecoderLayer`, `RegBranch`, `InverseSigmoid`.
- **ONNX:** exports with `sinnd-onnx` (runs in onnxruntime; heavy on a CPU, since spatial
  cross-attention samples 6 x 40,000 queries with 32 points per head).

## References

- **Paper:** Zhiqi Li, Wenhai Wang, Hongyang Li, Enze Xie, Chonghao Sima, Tong Lu, Yu Qiao, Jifeng
  Dai, "BEVFormer: learning bird's-eye-view representation from multi-camera images via
  spatiotemporal transformers", ECCV 2022. <https://arxiv.org/abs/2203.17270>
- **Code:** <https://github.com/fundamentalvision/BEVFormer>
  (`projects/configs/bevformer/bevformer_base.py`, `projects/mmdet3d_plugin/bevformer/`)
- **Reference implementation:** TensorRT port with custom plugins
  <https://github.com/DerryHub/BEVFormer_tensorrt>; UniAD, which builds on the BEVFormer encoder
  <https://github.com/OpenDriveLab/UniAD>
- **Further reading:** Jonah Philion, Sanja Fidler, "Lift, Splat, Shoot: Encoding Images From
  Arbitrary Camera Rigs by Implicitly Unprojecting to 3D", ECCV 2020,
  <https://arxiv.org/abs/2008.05711>; Yue Wang et al., "DETR3D: 3D object detection from multi-view
  images via 3D-to-2D queries", CoRL 2021, <https://arxiv.org/abs/2110.06922>; Chenyu Yang et al.,
  "BEVFormer v2: Adapting Modern Image Backbones to Bird's-Eye-View Recognition via Perspective
  Supervision", CVPR 2023, <https://arxiv.org/abs/2211.10439>; Zhijian Liu et al., "BEVFusion:
  multi-task multi-sensor fusion with unified bird's-eye view representation", ICRA 2023,
  <https://arxiv.org/abs/2205.13542>
