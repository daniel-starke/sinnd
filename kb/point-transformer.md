---
name: Point Transformer
aliases: [PTv1, PTv2, PTv3, Point Transformer V2, Point Transformer V3]
authors: [Hengshuang Zhao, Li Jiang, Jiaya Jia, Philip Torr, Vladlen Koltun]
organization: [University of Oxford, The University of Hong Kong, The Chinese University of Hong Kong, Intel Labs]
published: 2020-12-16
venue: ICCV 2021
field: vision/3d
fields: [vision/segmentation, vision/classification, robotics]
tags: [point-cloud, transformer, vector-attention, serialization, space-filling-curve, sparse-convolution, grid-pooling, u-net, semantic-segmentation]
parameters:
  PTv2: 12.8M
  PTv3 (ScanNet semantic segmentation): 46.2M
license: MIT (Pointcept code and released PTv3 weights); CC BY-NC 4.0 (PointTransformerV3 repository)
sinnd: faithful
---

# Point Transformer

Point Transformer brings self-attention to 3D point clouds. PTv1 applies vector attention in the
k-nearest neighborhood of every point inside a U-Net, PTv2 groups the attention weights and pools
on grid partitions, and PTv3 drops the neighbor search altogether: it orders the points along
space-filling curves and attends inside patches of 1024 consecutive points. That makes it about
3x faster and 10x leaner than PTv2 while reaching state-of-the-art accuracy on indoor and
outdoor segmentation. PTv3 is the backbone of the Pointcept codebase and its pretrained models.

## Purpose and applications

The family targets dense 3D understanding of point clouds from depth sensors and LiDAR:
semantic and instance segmentation of indoor scans (ScanNet, ScanNet200, S3DIS), LiDAR scene
segmentation for driving (nuScenes, SemanticKITTI, Waymo), 3D object detection, shape
classification (ModelNet40) and part segmentation (ShapeNetPart). PTv3 is also the encoder of
self-supervised and multi-dataset point cloud pretraining (PPT, Sonata, Concerto in Pointcept).

## Key innovations

- **Vector self-attention on local neighborhoods (PTv1)**: for each point, attention over its
  16 nearest neighbors with a channel-wise weight vector `γ(φ(x_i) - ψ(x_j) + δ)` instead of a
  scalar, and a learned relative position encoding `δ = θ(p_i - p_j)` added to keys and
  values; transition-down (farthest point sampling, kNN, max pooling) and transition-up
  (trilinear interpolation) layers form a U-Net.
- **Grouped vector attention and partition pooling (PTv2)**: the weight encoding shares weights
  across channel groups (multi-head attention and vector attention are its special cases), a
  position encoding multiplier strengthens the positional term, and pooling over a uniform grid
  partition replaces sampling-based downsampling.
- **Point cloud serialization (PTv3)**: the voxels are ordered along four space-filling curves
  (Z-order and Hilbert, each also with `x` and `y` swapped); neighbors on the curve are
  mostly neighbors in space, so the costly kNN search and relative position encoding of PTv1
  and PTv2 disappear.
- **Serialized attention (PTv3)**: plain multi-head dot-product attention inside patches of
  1024 consecutive voxels of the order, with the curve switching from block to block (shift
  order) so that information crosses patch borders; the receptive field grows from 16 to 1024
  points at lower latency.
- **xCPE (PTv3)**: a submanifold sparse convolution with a skip connection before each
  attention gives the conditional position encoding.
- **Serialized pooling (PTv3)**: dropping the lowest three bits of the curve codes merges every
  2x2x2 group of voxels, so pooling and the order of the coarser level come from the codes
  alone.

## Architecture

Reference variant: PTv3 for ScanNet semantic segmentation (Pointcept `PT-v3m1`, released
`scannet-semseg-pt-v3m1-0-base`). The input is one fragment of a scene voxelized at 2 cm: the
distinct voxel coordinates with the color and normal of one point per voxel. A 5x5x5
submanifold convolution embeds the six input features into 32 channels. The encoder has five
levels (2, 2, 2, 6, 2 blocks with 32, 64, 128, 256, 512 channels and 2 to 32 heads); between
them, serialized pooling halves the grid. Each block is xCPE, pre-norm serialized attention and
an MLP (ratio 4), all with residuals; block `i` of a level uses curve `i mod 4`. The decoder
unpools back to the full resolution, adding projected skip features, with two blocks per level
(256, 128, 64, 64 channels). A linear head gives the 20 class logits per voxel.

| Stage | Operation | Output shape |
|---|---|---|
| Input | voxel coordinates `grid`, color (0..255), normal | `[P, 3]` each |
| Serialize | Z, Z-trans, Hilbert, Hilbert-trans codes; orders and inverses | `[4, P]` |
| Embedding | submanifold conv 5x5x5, BatchNorm, GELU | `[P, 32]` |
| Encoder 0 | 2 blocks (xCPE, serialized attention, 2 heads, patch 1024, MLP) | `[P, 32]` |
| Encoder 1-3 | grid pool by 2 (`Linear`, max over children, BatchNorm, GELU), 2 / 2 / 6 blocks | `[M3, 256]` |
| Encoder 4 | grid pool, 2 blocks, 32 heads | `[M4, 512]` |
| Decoder 3-0 | unpool (projected parent + projected skip), 2 blocks each | `[P, 64]` |
| Head | `Linear` 64 → 20 | `[P, 20]` |
| Output | argmax | `[P]` |

`M1` to `M4` are the numbers of occupied voxels at 4, 8, 16 and 32 cm; they depend on the scene.

## Features

- Input: voxelized point clouds of any size; in the released ScanNet model color and normal per
  voxel at a 2 cm grid. At test time the scene is voxelized several times (one point per voxel
  each), rotated and flipped, and the class probabilities of all fragments are averaged per
  point.
- Output: one class per voxel (and per point through the voxelization); also used as a feature
  backbone (`enc_mode` for encoder-only use).
- Patches of 1024 voxels, so the attention is linear in the number of points; FlashAttention
  for training and inference in the release.
- Checkpoints: PTv3 weights for ScanNet, ScanNet200, S3DIS, nuScenes, with and without PPT
  multi-dataset training (Hugging Face `Pointcept/PointTransformerV3`); no released weights for
  PTv1 and PTv2.
- The released model shuffles the curve orders at every pooling, also at inference (its
  `SerializedPooling` default), so outputs vary between runs; the block uses the fixed order.

## Compute and data

- **Training data:** ScanNet v2 (1,513 indoor scans, 20 classes), ScanNet200, S3DIS (Area 5
  held out), nuScenes, SemanticKITTI, Waymo; the PPT variants train on several datasets
  together.
- **Training cost:** PTv3 on nuScenes: 119 ms per training iteration and 44 ms inference at
  1.2 GB memory (batch size 1), against 146 ms and 12.3 GB inference for PTv2; the ScanNet
  model trains 800 epochs with batch size 12.
- **Results:** ScanNet val mIoU: PTv1 70.6%, PTv2 75.4%, PTv3 77.5% (78.6% with PPT; released
  checkpoint 77.6%); S3DIS Area 5 mIoU: PTv1 70.4%, PTv2 71.6%, PTv3 73.4%; ScanNet200 val
  PTv3 35.2%; ModelNet40 overall accuracy PTv1 93.7%; ShapeNetPart instance mIoU PTv1 86.6%.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| PTv1 | 2020 | vector attention over 16 nearest neighbors with relative position encoding; FPS + kNN transition down, interpolation up; ScanNet 70.6% | — |
| PTv2 | 2022 | grouped vector attention, position encoding multiplier, grid partition pooling; 12.8M parameters | — |
| PTv3 | 2023 | serialization, patch attention of 1024 voxels, xCPE, serialized pooling; 46.2M parameters; this block | — |
| PTv3 + PPT | 2023 | trained on ScanNet, S3DIS and Structured3D together with dataset-specific normalization; ScanNet 78.6% | — |
| PTv3 encoder (`enc_mode`) | 2023 | decoder removed, used as a feature encoder (pretraining, detection) | — |
| Sonata / Concerto | 2025 | self-supervised PTv3 encoders of Pointcept | — |

## Lineage

- **Predecessors:** [PointNet](pointnet.md) (PointNet++ set abstraction and interpolation),
  [Transformer](transformer.md) (attention), [Swin Transformer](swin-transformer.md) (window
  attention with shifted windows, the model of serialized patch attention), sparse
  convolutional U-Nets (MinkUNet, spconv), OctFormer (octree serialization).
- **Successors:** PPT and the Pointcept pretraining models built on PTv3 (Sonata, Concerto).

## Strengths and weaknesses

### Strengths

- Large receptive field at low cost: no kNN search, linear attention cost, 10x less memory
  than PTv2.
- State-of-the-art indoor and outdoor segmentation with one backbone; strong pretraining base.
- Simple building blocks (curve order, dense attention in patches, sparse conv), easy to scale.

### Weaknesses

- Needs sparse convolution (spconv) and benefits from FlashAttention: hard to deploy outside
  CUDA and to export to standard formats.
- Patches cut the curve at fixed positions: neighbors in space may land in different patches,
  which the shifting orders only partly repair.
- Data-dependent sizes at every level (voxel counts after pooling), and nondeterministic order
  shuffling in the released code.
- PTv1 and PTv2 are slow and memory hungry because of neighbor queries and relative position
  encoding.

## SiNND

```sinnd
import std.nn

layer MortonCode(@dtype(:int64) grid: [P, 3]) -> (code: [P]) {
    """
    Z-order (Morton) code of grid coordinates below 2^16: bit `i` of `x`, `y`, `z` becomes bit
    `3i + 2`, `3i + 1`, `3i` of the code.
    """
    code = grid[:, 0] .* 0
    for i in 0:16 {
        bits = BitwiseAnd(BitShift(grid, i, direction=:right), 1)              # [P, 3]
        moved = BitShift(bits, const((3 * i + 2, 3 * i + 1, 3 * i)), direction=:left)
        code = code .+ Sum(moved, axes=(1,))
    }
}

layer HilbertCode(@dtype(:int64) grid: [P, 3], @dtype(:int64) depth: []) -> (code: [P]) {
    """
    Hilbert code of grid coordinates with `depth` bits per axis (a run-time value, at most 16):
    Skilling's transform of the bit planes from the most significant one, then the Gray code
    of the interleaved bits decoded. Planes above `depth` stay zero and are skipped.
    """
    shifts = const((15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0))
    planes = BitwiseAnd(BitShift(Unsqueeze(grid, axis=2), shifts, direction=:right), 1) .== 1
    gx = planes[:, 0, :]                                                         # [P, 16]
    gy = planes[:, 1, :]
    gz = planes[:, 2, :]
    for bit in 0:16 {
        lower = (arange(16) .> bit) .& (depth .> 15 - bit)                        # planes below
        for axis in 0:3 {
            if axis == 0 {
                mask = gx[:, bit:bit + 1]
            } else if axis == 1 {
                mask = gy[:, bit:bit + 1]
            } else {
                mask = gz[:, bit:bit + 1]
            }
            gx = gx .!= (lower .& mask)
            if axis == 1 {
                flip = lower .& !mask .& (gx .!= gy)
                gy = gy .!= flip
                gx = gx .!= flip
            } else if axis == 2 {
                flip = lower .& !mask .& (gx .!= gz)
                gz = gz .!= flip
                gx = gx .!= flip
            }
        }
    }
    gray = Where(Reshape(Stack(gx, gy, gz, axis=2), [P, 48]), 1, 0)
    binary = Mod(CumSum(gray, axis=1), 2)
    code = Sum(BitShift(binary, arange(-1, start=47, step=-1), direction=:left), axes=(1,))
}

layer Serialize(@dtype(:int64) grid: [P, 3])
    -> (codes: [4, P], orders: [4, P], inverses: [4, P]) {
    """
    Serialization of the voxels along four space-filling curves (`z`, `z-trans`, `hilbert`,
    `hilbert-trans`; `-trans` swaps `x` and `y`): their codes, the voxel order along each curve
    and the position of every voxel in it. The depth is the bit length of the largest
    coordinate plus one.
    """
    swapped = Gather(grid, const((1, 0, 2)), axis=1)
    powers = BitShift(1, arange(17), direction=:left)
    depth = Sum(Where(Max(grid) + 1 .>= powers, 1, 0))
    codes = Stack(MortonCode(grid), MortonCode(swapped), HilbertCode(grid, depth),
                  HilbertCode(swapped, depth), axis=0)
    orders = ArgSort(codes, axis=1)
    inverses = ArgSort(orders, axis=1)
}

layer SerializedAttention(x: [M, C], @dtype(:int64) order: [M], @dtype(:int64) inverse: [M];
                          heads: int, patch: int = 1024) -> (y: [M, C]) {
    """
    Serialized attention: multi-head attention inside patches of `patch` consecutive voxels of
    the curve order. A last partial patch is filled with the voxels before it, so it holds the
    last `patch` voxels; a cloud of at most `patch` voxels is one patch.
    """
    let K = min(M, patch)
    let patches = cdiv(M, K)
    slot = arange(patches * K)
    picked = Gather(order, Where(slot .< M, slot, slot .- K))
    qkv = Reshape(Gather(Linear(x, out=3C), picked), [patches, K, 3C])
    a = ScaledDotProductAttention(qkv[:, :, 0:C], qkv[:, :, C:2C], qkv[:, :, 2C:3C]; heads)
    y = Linear(Gather(Reshape(a, [patches * K, C]), inverse), out=C)
}

layer Block(x: [M, C], @dtype(:int64) neighbors: [M, 27], @dtype(:int64) order: [M],
            @dtype(:int64) inverse: [M], source: [M, C] = nothing; heads: int) -> (y: [M, C]) {
    """
    PTv3 block: conditional positional encoding (xCPE: submanifold convolution, `Linear`,
    `LayerNorm`) of `source` (default `x`), then pre-norm serialized attention and MLP, each
    with a residual.
    """
    if isnothing(source) {
        source = x
    }
    x = x + LayerNorm(Linear(SubmanifoldConv3d(source, neighbors, out=C), out=C))
    x = x + SerializedAttention(LayerNorm(x), order, inverse; heads)
    y = x + MLP(LayerNorm(x))
}

layer Stage(x: [M, C], @dtype(:int64) neighbors: [M, 27], @dtype(:int64) orders: [4, M],
            @dtype(:int64) inverses: [4, M], source: [M, C] = nothing; blocks: int, heads: int)
    -> (y: [M, C]) {
    """
    Blocks of one level; block `i` attends along curve `i % 4`. The xCPE of the first block
    reads `source` if given.
    """
    for i in 0:blocks {
        if i == 0 {
            x = Block(x, neighbors, orders[0], inverses[0], source; heads)
        } else {
            x = Block(x, neighbors, orders[i % 4], inverses[i % 4]; heads)
        }
    }
    y = x
}

layer GridPool(x: [M, C], @dtype(:int64) grid: [M, 3], @dtype(:int64) codes: [4, M]; out: int)
    -> (y, coarse, parents, orders, inverses, cluster) {
    """
    Serialized grid pooling by 2: voxels with equal codes after dropping three bits share a
    parent voxel; `Linear`, the maximum over the (at most 8) children of each parent,
    `BatchNorm` and `GELU`. The parents keep the shifted codes and are ordered again along every
    curve; `cluster` maps each voxel to its parent. The children are gathered into a table of 8
    slots per parent (unused slots repeat the first child): onnxruntime computes `ScatterND`
    with `reduction` and repeated indices wrongly on several threads.
    """
    shifted = BitShift(codes, 3, direction=:right)
    (_, first, cluster, counts) = Unique(shifted[0])
    let Mc = size(first, 0)
    h = Linear(x; out)
    by_parent = ArgSort(cluster)
    owner = Gather(cluster, by_parent)
    slot = arange(M) .- Gather(CumSum(counts, exclusive=true), owner)
    table = ScatterND(Expand(Unsqueeze(first, axis=1), [Mc, 8]), Stack(owner, slot, axis=1),
                      by_parent)
    y = GELU(BatchNorm(Max(Gather(h, table), axes=(1,)), eps=0.001))
    coarse = BitShift(Gather(grid, first), 1, direction=:right)
    parents = Gather(shifted, first, axis=1)
    orders = ArgSort(parents, axis=1)
    inverses = ArgSort(orders, axis=1)
}

layer GridUnpool(coarse: [Mc, Cc], skip: [M, Cs], @dtype(:int64) cluster: [M]; out: int)
    -> (y: [M, out], projected: [M, out]) {
    """
    Unpooling: both inputs projected (`Linear`, `BatchNorm`, `GELU`), the parent's added; also
    the projected skip alone, which the release's next xCPE convolves (its sparse tensor keeps
    the features before the sum).
    """
    up = GELU(BatchNorm(Linear(coarse; out), eps=0.001))
    projected = GELU(BatchNorm(Linear(skip; out), eps=0.001))
    y = projected + Gather(up, cluster)
}

model PointTransformerV3(@dtype(:int64) grid: [P, 3], color: [P, 3], normal: [P, 3];
                         classes: int = 20) -> (logits: [P, classes], label: [P]) {
    """
    PTv3 semantic segmentation of one voxelized fragment (Pointcept `PT-v3m1`, ScanNet, 2 cm
    grid): `grid` are the distinct voxel coordinates, `color` is in 0..255. Encoder depths 2, 2,
    2, 6, 2 with 32 to 512 channels, decoder depths 2 each, patches of 1024 voxels.
    """
    feat = Concat(color / 255.0, normal, axis=1)
    (codes, orders, inverses) = Serialize(grid)
    stem = SubmanifoldConv3d(feat, VoxelNeighbors(grid, kernel=5), out=32, kernel=5,
                             use_bias=false)
    x0 = GELU(BatchNorm(stem, eps=0.001))
    group "Encoder" {
        n0 = VoxelNeighbors(grid)
        e0 = Stage(x0, n0, orders, inverses, blocks=2, heads=2)
        (x1, g1, c1, o1, i1, k1) = GridPool(e0, grid, codes, out=64)
        n1 = VoxelNeighbors(g1)
        e1 = Stage(x1, n1, o1, i1, blocks=2, heads=4)
        (x2, g2, c2, o2, i2, k2) = GridPool(e1, g1, c1, out=128)
        n2 = VoxelNeighbors(g2)
        e2 = Stage(x2, n2, o2, i2, blocks=2, heads=8)
        (x3, g3, c3, o3, i3, k3) = GridPool(e2, g2, c2, out=256)
        n3 = VoxelNeighbors(g3)
        e3 = Stage(x3, n3, o3, i3, blocks=6, heads=16)
        (x4, g4, _, o4, i4, k4) = GridPool(e3, g3, c3, out=512)
        e4 = Stage(x4, VoxelNeighbors(g4), o4, i4, blocks=2, heads=32)
    }
    group "Decoder" {
        (u3, s3) = GridUnpool(e4, e3, k4, out=256)
        d3 = Stage(u3, n3, o3, i3, s3, blocks=2, heads=16)
        (u2, s2) = GridUnpool(d3, e2, k3, out=128)
        d2 = Stage(u2, n2, o2, i2, s2, blocks=2, heads=8)
        (u1, s1) = GridUnpool(d2, e1, k2, out=64)
        d1 = Stage(u1, n1, o1, i1, s1, blocks=2, heads=4)
        (u0, s0) = GridUnpool(d1, e0, k1, out=64)
        d0 = Stage(u0, n0, orders, inverses, s0, blocks=2, heads=4)
    }
    logits = Linear(d0, out=classes)
    label = ArgMax(logits, axis=1)
}
```

- **Fidelity:** faithful: PTv3 ScanNet semantic segmentation (`scannet-semseg-pt-v3m1-0-base`,
  config of the Hugging Face release) on one voxelized fragment, with the curve orders not
  shuffled (the release shuffles them at every pooling, even in eval). 46,167,572 parameters,
  equal to the released checkpoint. Voxelization, fragment voting and test-time augmentation
  are left out; the input is the voxel grid with color and normal. The decoder reproduces a
  quirk of the release: the xCPE of the first block after unpooling convolves the projected skip
  features only, because `SerializedUnpooling` updates `feat` but not the sparse tensor. The
  pooling needs a cloud whose largest coordinate is at least 15 (four poolings); smaller clouds
  pool fewer times in the release.
- **Verification:** the export with the released weights matches the official Pointcept code
  (FlashAttention off, shuffling off, spconv and torch_scatter replaced by pure-torch stand-ins
  that follow spconv's submanifold index generation) within 3e-5, 4.4e-5 and 1.8e-4 on the logits
  of clouds with 700, 5,000 and 47,094 voxels, with equal labels. A synthetic room was too
  unlike ScanNet to confirm the kernel orientation empirically; it follows spconv's source.
- **Std ops:** `VoxelNeighbors`, `SubmanifoldConv3d`, `ScaledDotProductAttention`, `Linear`,
  `LayerNorm`, `BatchNorm`, `GELU`, `MLP`, `Unique`, `ArgSort`, `CumSum`, `ScatterND`, `Gather`,
  `BitShift`, `BitwiseAnd`, `Mod`, `Where`, `Stack`, `Concat`, `Expand`, `Reshape`, `Unsqueeze`,
  `Max`, `Sum`, `ArgMax`, `arange`, `const`.
- **Local layers:** `MortonCode`, `HilbertCode` (Skilling's transform with run-time depth),
  `Serialize`, `SerializedAttention`, `Block`, `Stage`, `GridPool`, `GridUnpool`.
- **ONNX:** exports with `sinnd-onnx` (opset 23, data-dependent voxel counts as run-time dims)
  and runs in onnxruntime. The grid pooling takes the maximum over a table of 8 child slots
  instead of `ScatterND` with `reduction=max`: onnxruntime computes the latter wrongly on
  several threads when indices repeat.

## References

- **Paper:** Hengshuang Zhao, Li Jiang, Jiaya Jia, Philip Torr, Vladlen Koltun, "Point
  Transformer", ICCV 2021. <https://arxiv.org/abs/2012.09164>
- **Code:** <https://github.com/Pointcept/Pointcept> (PTv1, PTv2, PTv3; MIT),
  <https://github.com/Pointcept/PointTransformerV3>,
  <https://github.com/POSTECH-CVLab/point-transformer> (PTv1 with the first author's code).
- **Reference implementation:** released PTv3 weights and configs
  <https://huggingface.co/Pointcept/PointTransformerV3>.
- **Further reading:** Xiaoyang Wu, Yixing Lao, Li Jiang, Xihui Liu, Hengshuang Zhao, "Point
  Transformer V2: Grouped vector attention and partition-based pooling", NeurIPS 2022,
  <https://arxiv.org/abs/2210.05666>; Xiaoyang Wu, Li Jiang, Peng-Shuai Wang, Zhijian Liu,
  Xihui Liu, Yu Qiao, Wanli Ouyang, Tong He, Hengshuang Zhao, "Point Transformer V3: Simpler,
  faster, stronger", CVPR 2024, <https://arxiv.org/abs/2312.10035>.
