---
name: PointNet
aliases: [PointNet++, PointNet2]
authors: [Charles R. Qi, Hao Su, Kaichun Mo, Leonidas J. Guibas]
organization: [Stanford University]
published: 2016-12-02
venue: CVPR 2017
field: vision/3d
fields: [vision/classification, vision/segmentation, robotics]
tags: [point-cloud, set-function, permutation-invariance, max-pooling, shared-mlp, spatial-transformer, farthest-point-sampling, ball-query, hierarchical]
parameters:
  PointNet (classification): 3.5M
  PointNet++ SSG (classification): 1.48M
  PointNet++ MSG (classification): 1.75M
compute:
  PointNet (classification): 440M FLOPs @ 1024 points
license: MIT (official code)
sinnd: faithful
---

# PointNet

PointNet classifies and segments raw 3D point clouds with one network that applies a shared
MLP to every point and aggregates them with max pooling, so the result does not depend on the
order of the points. PointNet++ (NIPS 2017) applies PointNet recursively to local regions
picked by farthest point sampling and ball queries, adding the local, multi-scale context that
plain PointNet lacks. Both became the standard point encoders of 3D deep learning.

## Purpose and applications

Point clouds from LiDAR, depth sensors and photogrammetry are unordered sets of coordinates.
Before PointNet they were turned into voxel grids (large, sparse 3D convolutions) or rendered
views (lossy); PointNet consumes the points directly. It is used for shape classification
(ModelNet40), part segmentation (ShapeNet), indoor scene segmentation (S3DIS, ScanNet), as the
per-point or per-group feature extractor of 3D detectors (Frustum PointNets, VoteNet,
PointPillars, PointRCNN) and in grasping and robot perception. The set abstraction of
PointNet++ (sampling, grouping, PointNet) is the template of later point networks.

## Key innovations

- **Symmetric function on a set (PointNet)**: `f({x_1, ..., x_n}) ≈ γ(max_i h(x_i))` with a
  shared per-point MLP `h` and max pooling; the paper proves it approximates any continuous set
  function, and the points that survive the max (critical points) form a sparse skeleton of the
  shape, which makes the network robust to missing and outlier points.
- **Input and feature transforms (PointNet)**: mini PointNets (T-Nets) predict a 3x3 alignment
  of the input coordinates and a 64x64 transform of the point features, regularized towards an
  orthogonal matrix (`||I - A A^T||²`, weight 0.001).
- **Set abstraction (PointNet++)**: farthest point sampling picks well spread centroids, a ball
  query groups up to `K` neighbors within a metric radius, and a PointNet on the local
  coordinates (relative to the centroid) summarizes each region; stacked levels give a hierarchy
  like the receptive fields of a CNN.
- **Density-adaptive grouping (PointNet++)**: multi-scale grouping (MSG, several radii per
  level) and multi-resolution grouping (MRG, features of two levels), trained with random input
  dropout, keep accuracy when the sampling density varies.
- **Feature propagation (PointNet++)**: for segmentation, features are interpolated back to the
  denser level (inverse distance weights of the three nearest neighbors) and fused with skip
  links by unit PointNets.

## Architecture

The block is PointNet++ SSG classification without normals (`pointnet2_cls_ssg` of the
PyTorch reference, 1024 points, ModelNet40). The cloud is centered and scaled into the unit
sphere. The first set abstraction level samples 512 centroids by farthest point sampling,
groups the first 32 points within radius 0.2 of each, and runs a shared MLP (64, 64, 128) with
max pooling per region on the local coordinates. The second level does the same with 128
centroids, radius 0.4, 64 points and MLP (128, 128, 256), now on the local coordinates and the
level 1 features. A global level runs a PointNet (256, 512, 1024) on all 128 points with their
coordinates. Three fully connected layers (512, 256, 40, with batch normalization, ReLU and
dropout) give the class scores.

| Stage | Operation | Output shape |
|---|---|---|
| Input | xyz coordinates of `P` points | `[N, 1024, 3]` |
| Normalize | subtract centroid, divide by the largest norm | `[N, 1024, 3]` |
| Level 1 sampling | farthest point sampling, 512 centroids | `[N, 512, 3]` |
| Level 1 grouping | ball query r=0.2, 32 points; local coordinates | `[N, 512, 32, 3]` |
| Level 1 PointNet | 1x1 conv 64, 64, 128 (BN, ReLU), max over the region | `[N, 512, 128]` |
| Level 2 | FPS 128, ball query r=0.4, 64 points, coordinates + features, PointNet 128, 128, 256 | `[N, 128, 256]` |
| Global level | coordinates + features of all 128 points, PointNet 256, 512, 1024, max | `[N, 1024]` |
| Head | FC 512, 256 (BN, ReLU, dropout 0.4), FC 40, log-softmax | `[N, 40]` |
| Output | argmax | `[N]` |

PointNet itself (classification) maps every point through a 3x3 input transform, a shared MLP
(64, 64), a 64x64 feature transform and a shared MLP (64, 128, 1024), max pools to a 1024-d
global feature and classifies with FC 512, 256, `k`; its segmentation network concatenates the
global feature to every point feature.

## Features

- Input: unordered point sets, `xyz` and optionally per-point features (normals, color,
  intensity); 1024 points for ModelNet40, 2048 for ShapeNet parts, 4096 or 8192 per block for
  scenes. Any point count works at inference, since all weights are shared per point.
- Output: one label per cloud (classification) or per point (segmentation).
- Invariant to point order by construction; not invariant to rotation (augmentation or the
  input transform handle it).
- Checkpoints: the official TensorFlow repositories release no weights; the PyTorch reference
  ships ModelNet40 checkpoints of PointNet++ SSG (without normals) and MSG (with normals).
- Farthest point sampling is sequential over the sampled points; it dominates the latency of
  PointNet++ at large point counts.

## Compute and data

- **Training data:** ModelNet40 (12,311 CAD models, 40 classes, 1024 points sampled on the mesh
  faces, normalized to the unit sphere); ShapeNet part (16,881 shapes, 50 parts); S3DIS and
  ScanNet for scenes.
- **Training cost:** PointNet: 3 to 6 hours on one GTX 1080 for ModelNet (Adam, learning rate
  0.001, batch 32). PointNet++ forward time at batch 8 on a GTX 1080: SSG 82.4 ms, MSG 163.2 ms
  (PointNet 25.3 ms).
- **Results:** ModelNet40 overall accuracy: PointNet 89.2%, PointNet++ SSG 90.7% (xyz),
  PointNet++ MSG with normals 91.9%; PyTorch reference: SSG without normals 92.2%, MSG with
  normals 92.8%. ShapeNet part mIoU: PointNet 83.7%, PointNet++ 85.1%. S3DIS mIoU: PointNet
  47.71%.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| PointNet (vanilla) | 2016 | no input and feature transforms; 87.2% on ModelNet40 | — |
| PointNet | 2016 | T-Net input (3x3) and feature (64x64) transforms around shared MLPs, max pooling, FC 512, 256, `k`; 3.5M parameters | — |
| PointNet segmentation | 2016 | global feature concatenated to every point feature, shared MLP to per-point scores; part and scene segmentation | — |
| PointNet++ SSG | 2017 | single-scale grouping: SA(512, 0.2), SA(128, 0.4), global SA; this block | — |
| PointNet++ MSG | 2017 | three radii per level (0.1/0.2/0.4 and 0.2/0.4/0.8) with own PointNets, features concatenated; 2x the cost of SSG | — |
| PointNet++ MRG | 2017 | multi-resolution grouping: features of the lower level concatenated with a PointNet on the raw points of the region | — |
| PointNet++ segmentation | 2017 | four SA levels and feature propagation (inverse-distance interpolation of three neighbors, skip links, unit PointNets) | — |
| Frustum PointNets | 2017 | PointNet segmentation and box regression in the frustum of a 2D detection | — |
| PointNeXt | 2022 | PointNet++ with modern training, inverted residual MLPs and scaling; 94.0% on ModelNet40 | — |

## Lineage

- **Predecessors:** [Deep Sets](deep-sets.md) (concurrent theory of permutation-invariant set
  functions), spatial transformer networks (the T-Nets), volumetric CNNs (VoxNet, 3D ShapeNets)
  and multi-view CNNs (MVCNN), which it replaced for point input.
- **Successors:** [PointPillars](pointpillars.md) (PointNet per pillar), VoteNet, PointRCNN,
  DGCNN (edge convolution on k-nearest neighbors), PointCNN, KPConv, PointNeXt,
  [Point Transformer](point-transformer.md).

## Strengths and weaknesses

### Strengths

- Works on raw points: no voxelization or rendering, memory linear in the number of points.
- Order invariance by construction; robust to missing points and outliers (critical points).
- Tiny models (1.5M to 3.5M parameters) that are easy to embed as encoders of larger systems.
- PointNet++ captures local structure at several scales and adapts to non-uniform density
  (MSG, MRG).

### Weaknesses

- PointNet has no local context: every point is processed alone until the global max pool.
- Farthest point sampling and ball queries are sequential or irregular; PointNet++ is several
  times slower than PointNet and harder to deploy than dense convolutions.
- Max pooling keeps one value per channel; DGCNN, KPConv and point transformers model
  neighborhoods more richly and reach higher accuracy on scenes.
- Not rotation invariant; results depend on the normalization and on augmentation.

## SiNND

```sinnd
import std.nn

layer GatherPoints(x: [N, P, C], @dtype(:int64) indices: [N, I...]) -> (y: [N, I..., C]) {
    """Batched gather: `y[n, i...] = x[n, indices[n, i...]]`."""
    offsets = Reshape(arange(N) * P, [N, 1])
    flat = Reshape(indices, [N, _]) .+ offsets
    y = Reshape(Gather(Reshape(x, [N * P, C]), flat), [N, I..., C])
}

layer FarthestPointSample(xyz: [N, P, 3]; samples: int) -> (indices: [N, samples]) {
    """
    Farthest point sampling: starting at point 0, repeatedly pick the point farthest from all
    picked points (squared Euclidean distance, first index on ties).
    """
    distance = full([N, P], 1e10)
    farthest = Expand(arange(1), [N])
    picked = scan step in arange(samples) {
        centroid = GatherPoints(xyz, Unsqueeze(farthest, axis=1))         # [N, 1, 3]
        distance = min(distance, Sum((xyz .- centroid).^2, axes=(2,)))
        previous = farthest
        farthest = ArgMax(distance, axis=1)
        yield previous
    }
    indices = picked'
}

layer BallQuery(xyz: [N, P, 3], centers: [N, S, 3]; radius: float, samples: int)
    -> (indices: [N, S, samples]) {
    """
    Ball query: the first `samples` points (in input order) within `radius` of every center;
    slots without a point repeat the first one.
    """
    distance = -2 * (centers * Transpose(xyz)) .+ Sum(centers.^2, axes=(2,), keepdims=true) .+
        Unsqueeze(Sum(xyz.^2, axes=(2,)), axis=1)                      # [N, S, P]
    positions = Reshape(arange(P), [1, 1, P])
    order = Where(distance .> radius^2, positions .+ P, positions)
    (ordered, _) = TopK(order, k=samples, largest=false)
    indices = Where(ordered .< P, ordered, ordered[:, :, 0:1])
}

layer SharedMLP(x: [N, C, K, S]; widths: (int...)) -> (y: [N, last, S]) {
    """
    PointNet on every local region: 1x1 convolutions with batch normalization and ReLU, then the
    maximum over the `K` points of the region (symmetric function).
    """
    let last = widths[-1]
    for width in widths {
        x = ReLU(BatchNorm(Conv(x, out=width, kernel=1)))
    }
    y = Max(x, axes=(2,))
}

layer SetAbstraction(xyz: [N, P, 3], features: [N, P, D]; centroids: int, radius: float,
                     samples: int, widths: (int...))
    -> (centers: [N, centroids, 3], y: [N, centroids, widths[-1]]) {
    """
    Set abstraction level: sampling (farthest points), grouping (ball query) and PointNet on
    each region; local coordinates relative to the centroid come first, then the point features.
    """
    centers = GatherPoints(xyz, FarthestPointSample(xyz, samples=centroids))
    members = BallQuery(xyz, centers; radius, samples)
    local = GatherPoints(xyz, members) .- Unsqueeze(centers, axis=2)   # [N, S, K, 3]
    regions = Concat(local, GatherPoints(features, members), axis=-1)
    regions = Rearrange(regions, [N, centroids, samples, C], [N, C, samples, centroids])
    y = SharedMLP(regions; widths)'
}

model PointNet2(points: [N, P, 3]; classes: int = 40)
    -> (log_probs: [N, classes], label: [N]) {
    """
    PointNet++ SSG classification without normals: `pc_normalize` (centered, unit sphere), set
    abstraction 512 / 0.2 / 32 (64, 64, 128) and 128 / 0.4 / 64 (128, 128, 256), a global
    PointNet (256, 512, 1024) and fully connected layers 512, 256, `classes`.
    """
    centered = points .- Mean(points, axes=(1,), keepdims=true)
    scale = Max(sqrt(Sum(centered.^2, axes=(2,))), axes=(1,))
    xyz = centered ./ Reshape(scale, [N, 1, 1])
    group "Level 1" {
        centers = GatherPoints(xyz, FarthestPointSample(xyz, samples=512))
        members = BallQuery(xyz, centers, radius=0.2, samples=32)
        local = GatherPoints(xyz, members) .- Unsqueeze(centers, axis=2)
        f1 = SharedMLP(Rearrange(local, [N, S, K, F], [N, F, K, S]), widths=(64, 64, 128))'
    }
    (xyz2, f2) = SetAbstraction(centers, f1, centroids=128, radius=0.4, samples=64,
                                widths=(128, 128, 256))
    group "Global" {
        regions = Concat(xyz2, f2, axis=-1)                                  # [N, 128, 259]
        g = Squeeze(SharedMLP(Rearrange(regions, [N, M, G], [N, G, M, 1]), widths=(256, 512, 1024)),
                    axis=2)
    }
    h = Dropout(ReLU(BatchNorm(Linear(g, out=512))), p=0.4)
    h = Dropout(ReLU(BatchNorm(Linear(h, out=256))), p=0.4)
    log_probs = LogSoftmax(Linear(h, out=classes))
    label = ArgMax(log_probs, axis=1)
}
```

- **Fidelity:** faithful: PointNet++ SSG classification without normals of the PyTorch reference
  (`pointnet2_cls_ssg`, 40 classes) with the test path of `test_classification.py`
  (`pc_normalize`, network, log-probabilities and argmax). 1,475,688 parameters, equal to the
  released `pointnet2_ssg_wo_normals` checkpoint. Farthest point sampling starts at point 0 as in
  the official CUDA op (the PyTorch reference starts at a random point). Squared distances in
  the ball query are computed as `|c|² + |p|² - 2 c·p` and points with `d² <= r²` count, like
  the PyTorch reference (the official op tests `d < r`). Dropout (0.4 in the reference, 0.5 in
  the paper) only matters for training. Picking the first 1024 points of the data loader, voting
  and the training loss are left out.
- **Verification:** the export with the released checkpoint matches the PyTorch reference (with
  the FPS start patched to 0) within 7.6e-6 on the log-probabilities of four synthetic 1024-point
  clouds (same labels) and within 1.1e-5 on three 2048-point clouds.
- **Std ops:** `Conv`, `BatchNorm`, `ReLU`, `Linear`, `Dropout`, `LogSoftmax`, `ArgMax`, `TopK`,
  `Gather`, `Where`, `min`, `full`, `arange`, `Max`, `Mean`, `Sum`, `sqrt`, `Concat`, `Reshape`,
  `Rearrange`, `Transpose`, `Squeeze`, `Unsqueeze`, `Expand`.
- **Local layers:** `GatherPoints`, `FarthestPointSample` (a `scan` over the sampled points),
  `BallQuery` (`TopK` of the point positions, out-of-ball points pushed behind), `SharedMLP`,
  `SetAbstraction`.
- **ONNX:** exports with `sinnd-onnx` (211 nodes, two ONNX `Scan` loops; runs in onnxruntime).

## References

- **Paper:** Charles R. Qi, Hao Su, Kaichun Mo, Leonidas J. Guibas, "PointNet: Deep learning on
  point sets for 3D classification and segmentation", CVPR 2017.
  <https://arxiv.org/abs/1612.00593>
- **Code:** <https://github.com/charlesq34/pointnet>, <https://github.com/charlesq34/pointnet2>
  (TensorFlow, MIT; PointNet++ sampling and grouping as CUDA ops).
- **Reference implementation:** PyTorch PointNet / PointNet++ with ModelNet40 checkpoints
  <https://github.com/yanx27/Pointnet_Pointnet2_pytorch> (MIT).
- **Further reading:** Charles R. Qi, Li Yi, Hao Su, Leonidas J. Guibas, "PointNet++: Deep
  hierarchical feature learning on point sets in a metric space", NIPS 2017,
  <https://arxiv.org/abs/1706.02413>; Charles R. Qi, Wei Liu, Chenxia Wu, Hao Su, Leonidas J.
  Guibas, "Frustum PointNets for 3D object detection from RGB-D data", CVPR 2018,
  <https://arxiv.org/abs/1711.08488>; Guocheng Qian et al., "PointNeXt: Revisiting PointNet++
  with improved training and scaling strategies", NeurIPS 2022,
  <https://arxiv.org/abs/2206.04670>.
