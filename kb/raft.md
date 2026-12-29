---
name: RAFT
aliases: [Recurrent All-Pairs Field Transforms, RAFT-S]
authors: [Zachary Teed, Jia Deng]
organization: [Princeton University]
published: 2020-03-26
venue: ECCV 2020
field: vision/dense
fields: [vision/video, vision/3d]
tags: [cnn, optical-flow, correlation, cost-volume, recurrent, conv-gru, iterative-refinement, weight-tying]
parameters:
  RAFT: 5.26M
  RAFT-S: 0.99M
license: BSD-3-Clause
sinnd: faithful
---

# RAFT

RAFT (Recurrent All-Pairs Field Transforms) estimates optical flow by correlating every pixel of
the first image with every pixel of the second and refining one flow field at 1/8 resolution
with a recurrent update operator that looks up this correlation volume. It cut the errors of the
best published methods by 16 to 30% with 5.3M parameters and became the template of most later
flow, stereo and dense correspondence networks.

## Purpose and applications

Optical flow is the per-pixel motion between two video frames. Before RAFT, learned methods
([FlowNet](flownet.md), [FlowNet 2.0](flownet-2.md), PWC-Net) refined flow coarse to fine: errors
at a coarse level could not be recovered, small fast objects were lost, and stacked or
per-level networks were large and trained for over a million iterations. RAFT keeps a single
high resolution and mimics an iterative optimizer: the same small update operator is applied 12
to 32 times, and it can run 100 or more times without diverging. RAFT is widely used as a flow
extractor for video tasks, and its design was transferred to stereo (RAFT-Stereo) and SLAM
(DROID-SLAM).

## Key innovations

- **All-pairs correlation pyramid**: one matrix product correlates every feature vector of image
  1 with every one of image 2 (`[H, W, H, W]` at 1/8 resolution); average pooling of the last two
  dims by 1, 2, 4 and 8 gives four levels. They cover large displacements while the first two
  dims stay at full feature resolution, so small fast objects are kept.
- **Correlation lookup**: around the current correspondence `x + f(x)` of every pixel, each
  level is sampled bilinearly on a 9x9 grid (radius 4, scaled by the level). This gives 324
  correlation features per pixel and iteration; the lowest level covers ±256 pixels.
- **Weight-tied recurrent update operator**: a convolutional GRU takes the correlation features,
  the current flow and context features of image 1 and predicts a flow update. Its weights are
  shared over all iterations (2.7M parameters; untied weights did worse in the ablation), and the
  hidden state is bounded by `tanh`, so the iteration converges to a fixed point.
- **Convex upsampling**: every full-resolution flow vector is a convex combination of the 3x3
  coarse neighbors, with weights predicted from the hidden state (softmax over 9). Motion
  boundaries stay sharp, unlike bilinear upsampling.

## Architecture

Two `BasicEncoder`s with the same structure map the images to 1/8 resolution: a 7x7 stride-2
convolution and six residual blocks (64, 96 and 128 channels, stride 2 in the third and fifth)
then a 1x1 convolution. The feature encoder (instance normalization, 256 channels) runs on
both images and feeds the correlation pyramid. The context encoder (batch normalization) runs
on image 1 only. Its 256 channels give the initial hidden state (128, `tanh`) and the context
(128, ReLU). The flow starts at zero. In every iteration the correlation features are looked up
at the current coordinates, and the update operator predicts the flow update. The update operator
has a motion encoder (two convolutions on the correlation, two on the flow, one merging both to
126 channels plus the flow), a separable ConvGRU (1x5, then 5x1) and a two-layer flow head. A
mask head on the last hidden state gives the convex upsampling weights. The release pads the
input to a multiple of 8 (replicate, centered for Sintel) and crops the flow back. Reference
variant: RAFT (`raft-things.pth`) at Sintel resolution 436x1024 with 12 updates.

| Stage | Operation | Output shape |
|---|---|---|
| Input | two RGB images, 0..255 scaled to -1..1, replicate-padded to a multiple of 8 | 2x `[N, 3, 440, 1024]` |
| Feature encoder | conv 7x7/2, 6 residual blocks with instance norm, conv 1x1; shared by both images | 2x `[N, 256, 55, 128]` |
| Correlation | dot products of all pairs / 16, then average pooled 3 times | `[N·7040, 1, 55, 128]` to `[N·7040, 1, 6, 16]` |
| Context encoder | same structure with batch norm, on image 1; split into hidden state and context | 2x `[N, 128, 55, 128]` |
| Lookup | 4 levels x 9x9 bilinear samples around the current coordinates | `[N, 324, 55, 128]` |
| Motion encoder | correlation and flow convolutions, merged to 126 channels plus the flow | `[N, 128, 55, 128]` |
| ConvGRU | separable (1x5, 5x1) on hidden state, context and motion features | `[N, 128, 55, 128]` |
| Flow head | conv 3x3 to 256, conv 3x3 to 2; added to the flow; lookup to flow head repeated 12 times | `[N, 2, 55, 128]` |
| Convex upsampling | mask head (576 = 9 x 8 x 8 weights), softmax over 9 neighbors, 8x flow | `[N, 2, 440, 1024]` |
| Output | crop of the padding | `[N, 2, 436, 1024]` |

## Features

- Input: two RGB frames of any size (padded to multiples of 8). Output: the flow (u, v) in pixels
  from the first frame to the second, at full resolution; every iteration gives a usable
  estimate.
- The number of updates is a test-time choice: the release evaluates with 32 on Sintel and 24 on
  KITTI, the demo and torchvision use 12. Accuracy saturates around 32 and does not degrade up to
  200.
- Warm start on video: the flow of the previous frame pair, forward projected, initializes the
  next one (the Sintel test submission with 2.86 EPE).
- Memory grows with the square of the pixel count (all-pairs volume). An alternative CUDA kernel
  computes the correlations on demand from pooled features in O(N·M) memory.
- Checkpoints of the release: `raft-chairs`, `raft-things`, `raft-sintel`, `raft-kitti`,
  `raft-small`. torchvision ships `raft_large` and `raft_small` with ported and retrained weights.

## Compute and data

- **Training data:** FlyingChairs, then FlyingThings3D (C+T); for the Sintel submission
  fine-tuned on Sintel, KITTI-2015 and HD1K, for KITTI further on KITTI-2015.
- **Training cost:** two RTX 2080Ti GPUs; 100k iterations each on Chairs and Things (batch 10
  and 6 in the official scripts), 100k on the Sintel mix, 50k on KITTI. The paper reports about
  10x fewer training iterations than earlier flow networks. Loss: L1 on the upsampled flow of
  every iteration, with weights rising by a factor of 1/0.8 per iteration.
- **Results:** RAFT (C+T): Sintel train EPE 1.43 clean / 2.71 final, KITTI-15 train EPE 5.04,
  Fl-all 17.4%. Fine-tuned: Sintel test EPE 1.94 clean / 3.18 final (two-frame), 1.61 / 2.86
  (warm start), KITTI-15 test Fl-all 5.10%. RAFT-S (C+T): Sintel train 2.21 / 3.35. Speed: 10
  frames per second at 1088x436 on a GTX 1080Ti (RAFT-S 20); 550 ms for 12 updates at 1088x1920.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| RAFT-S | 2020 | encoders with bottleneck blocks (32 to 96 channels), plain 3x3 ConvGRU (hidden 96, context 64), lookup radius 3, bilinear 8x upsampling; 0.99M parameters | — |
| RAFT (warm start) | 2020 | initializes the flow from the forward-projected flow of the previous frame pair | — |
| GMA | 2021 | global motion aggregation: attention over context features of image 1 aggregates motion features, for occluded pixels | — |
| RAFT-Stereo | 2021 | correlation only along image rows (3D volume), multi-level ConvGRUs at 1/8, 1/16 and 1/32 resolution | — |
| DROID-SLAM | 2021 | RAFT-style recurrent updates of correspondences, coupled with a dense bundle adjustment layer over camera poses and depth | — |
| FlowFormer | 2022 | transformer that tokenizes and encodes the 4D cost volume, recurrent transformer decoder | — |
| SEA-RAFT | 2024 | directly regressed initial flow, mixture-of-Laplace loss, rigid-motion pre-training; at least 2.3x faster | — |

## Lineage

- **Predecessors:** [FlowNet](flownet.md), [FlowNet 2.0](flownet-2.md), PWC-Net (cost volumes
  and warping), [GRU](gru.md) (ConvGRU), learning-to-optimize methods and variational flow (Horn
  and Schunck).
- **Successors:** GMA, RAFT-Stereo, DROID-SLAM, FlowFormer, SEA-RAFT.

## Strengths and weaknesses

### Strengths

- Accurate and general: trained only on synthetic data it beat all earlier methods on Sintel and
  KITTI train (KITTI-15 EPE 5.04 vs. 8.36 for VCN); 16 to 30% lower test errors than the best
  published results.
- Small (5.3M parameters vs. 162M for FlowNet2) and trains in far fewer iterations.
- Anytime estimate: accuracy against runtime is a test-time choice of the number of updates.

### Weaknesses

- The all-pairs volume needs memory quadratic in the number of pixels (1/8 resolution), which
  limits high resolutions or needs the slower on-demand correlation kernel.
- Sequential iterations: runtime grows linearly with the number of updates, and every update
  samples four pyramid levels.
- Two-frame matching struggles at occlusions and in textureless regions; GMA and FlowFormer add
  global context for them.

## SiNND

```sinnd
import std.nn

layer Norm(x: [N, C, H, W]; norm: enum(:instance, :batch)) -> (y: [N, C, H, W]) {
    """Instance normalization without affine parameters (feature encoder) or batch normalization."""
    if norm == :instance {
        y = InstanceNorm(x, affine=false)
    } else {
        y = BatchNorm(x)
    }
}

layer ResidualBlock(x: [N, C, H, W]; planes: int, stride: int, norm: enum(:instance, :batch))
    -> (y) {
    """Two 3x3 convolutions with normalization; a strided 1x1 projection on the shortcut."""
    y = ReLU(Norm(Conv(x; out=planes, kernel=3, stride, pad=:same); norm))
    y = ReLU(Norm(Conv(y, out=planes, kernel=3, pad=:same); norm))
    if stride == 1 {
        y = ReLU(x + y)
    } else {
        y = ReLU(Norm(Conv(x; out=planes, kernel=1, stride); norm) + y)
    }
}

layer Encoder(x: [N, 3, H, W]; out: int, norm: enum(:instance, :batch))
    -> (y: [N, out, H / 8, W / 8]) {
    """
    Feature or context encoder (`BasicEncoder`): a 7x7 stride-2 convolution and three stages of
    two residual blocks (64, 96, 128 channels), the last two with stride 2, then a 1x1
    convolution to `out` channels at 1/8 resolution.
    """
    x = ReLU(Norm(Conv(x, out=64, kernel=7, stride=2, pad=:same); norm))
    for (planes, stride) in zip((64, 64, 96, 96, 128, 128), (1, 1, 2, 1, 2, 1)) {
        x = ResidualBlock(x; planes, stride, norm)
    }
    y = Conv(x; out, kernel=1)
}

layer AllPairsCorrelation(fmap1: [N, D, H, W], fmap2: [N, D, H, W]) -> (y: [N * H * W, 1, H, W]) {
    """
    All-pairs correlation volume: the dot product of every feature vector of `fmap1` with every
    one of `fmap2`, divided by √D, one `[H, W]` map per pixel of `fmap1`.
    """
    corr = Transpose(Reshape(fmap1, [N, D, H * W])) * Reshape(fmap2, [N, D, H * W]) / sqrt(1.0 * D)
    y = Reshape(corr, [N * H * W, 1, H, W])
}

layer Lookup(coords: [N, 2, H, W], pyramid...; radius: int) -> (y) {
    """
    Correlation lookup: for every pixel, samples each pyramid level bilinearly on a
    `(2 radius + 1)²` grid around its current correspondence `coords / 2^i` (zero outside). As
    in the release, the first grid axis offsets x and the second y; channels run over the levels,
    then over the grid.
    """
    let side = 2 * radius + 1
    let offsets = for k in 0:side * side * 2 {
        # element (i, j, c) of the `[side, side, 2]` offset grid
        yield 1.0 * ((k ÷ ifelse(k % 2 == 0, 2 * side, 2)) % side - radius)
    }
    centers = Rearrange(coords, [N, XY, H, W], [(N, H, W), 1, 1, XY])
    features = for i in 0:len(pyramid) {
        level = pyramid[i]
        let h = size(level, 2)
        let w = size(level, 3)
        points = centers / 2.0^i .+ Reshape(const(value=offsets), [1, side, side, 2])                  # [N * H * W, side, side, 2]
        grid = points .* const(value=(2.0 / (w - 1), 2.0 / (h - 1))) .- 1.0
        sampled = GridSample(level, grid, align_corners=true)               # [N * H * W, 1, side, side]
        yield Reshape(sampled, [N, H, W, side * side])
    }
    y = Rearrange(Concat(features..., axis=3), [N, H, W, K], [N, K, H, W])
}

layer ConvGRU(h: [N, C, H, W], x: [N, I, H, W]; kernel: (int, int)) -> (h: [N, C, H, W]) {
    """Convolutional GRU step with `kernel`-sized gates."""
    let pad = ((kernel[0] - 1) ÷ 2, (kernel[1] - 1) ÷ 2)
    hx = Concat(h, x, axis=1)
    z = sigmoid(Conv(hx; out=C, kernel, pad))
    r = sigmoid(Conv(hx; out=C, kernel, pad))
    q = tanh(Conv(Concat(r .* h, x, axis=1); out=C, kernel, pad))
    h = (1.0 .- z) .* h + z .* q
}

layer UpdateBlock(net: [N, C, H, W], inp: [N, I, H, W], corr: [N, K, H, W], flow: [N, 2, H, W])
    -> (net: [N, C, H, W], delta: [N, 2, H, W]) {
    """
    Update operator: the motion encoder turns correlation features and the current flow into 128
    channels, the separable ConvGRU (1x5, then 5x1) updates the hidden state from them and the
    context, and the flow head predicts the flow update `delta`.
    """
    cor = ReLU(Conv(ReLU(Conv(corr, out=256, kernel=1)), out=192, kernel=3, pad=:same))
    flo = ReLU(Conv(ReLU(Conv(flow, out=128, kernel=7, pad=:same)), out=64, kernel=3, pad=:same))
    motion = ReLU(Conv(Concat(cor, flo, axis=1), out=126, kernel=3, pad=:same))
    x = Concat(inp, motion, flow, axis=1)
    net = ConvGRU(net, x, kernel=(1, 5))
    net = ConvGRU(net, x, kernel=(5, 1))
    delta = Conv(ReLU(Conv(net, out=256, kernel=3, pad=:same)), out=2, kernel=3, pad=:same)
}

layer ConvexUpsample(flow: [N, 2, H, W], net: [N, C, H, W]) -> (y: [N, 2, 8H, 8W]) {
    """
    Convex upsampling: every pixel of the 8x finer flow is a convex combination (softmax over 9
    weights predicted from the hidden state, scaled by 0.25) of the 3x3 coarse neighbors of its
    coarse pixel, times 8.
    """
    logits = 0.25 * Conv(ReLU(Conv(net, out=256, kernel=3, pad=:same)), out=576, kernel=1)
    weights = Softmax(Reshape(logits, [N, 1, 9, 8, 8, H, W]), axis=2)
    padded = Pad(8 * flow, pads=(0, 0, 1, 1, 0, 0, 1, 1))
    patches = for k in 0:9 {
        let dy = k ÷ 3
        let dx = k % 3
        yield padded[:, :, dy:dy + H, dx:dx + W]
    }
    neighbors = Reshape(Stack(patches..., axis=2), [N, 2, 9, 1, 1, H, W])
    fine = Sum(weights .* neighbors, axes=(2,))                              # [N, 2, 8, 8, H, W]
    y = Rearrange(fine, [N, XY, Sy, Sx, H, W], [N, XY, (H, Sy), (W, Sx)])
}

model RAFT(image1: [N, 3, height, width], image2: [N, 3, height, width]; height: int = 436,
           width: int = 1024, iters: int = 12)
    -> (flow: [N, 2, height, width]) {
    """
    RAFT (`raft-things.pth` architecture). `image1`, `image2` are RGB images with values 0 to
    255; `flow` holds the displacement (u, v) in pixels from `image1` to `image2` after `iters`
    updates (the release evaluates with 32 on Sintel and 24 on KITTI).
    """
    # InputPadder (Sintel mode): replicate-pad to a multiple of 8, centered
    let pad_h = (8 - height % 8) % 8
    let pad_w = (8 - width % 8) % 8
    let top = pad_h ÷ 2
    let left = pad_w ÷ 2
    let pads = (0, 0, top, left, 0, 0, pad_h - top, pad_w - left)
    x1 = Pad(2 * (image1 / 255.0) .- 1.0; pads, mode=:edge)
    x2 = Pad(2 * (image2 / 255.0) .- 1.0; pads, mode=:edge)
    let h = (height + pad_h) ÷ 8
    let w = (width + pad_w) ÷ 8
    # feature encoder, shared by both images, and the correlation pyramid
    let fnet = Encoder(; out=256, norm=:instance)
    corr = AllPairsCorrelation(fnet(x1), fnet(x2))                     # [N * 55 * 128, 1, 55, 128]
    pyramid = for i in 0:4 {
        if i > 0 {
            corr = AvgPool(corr, kernel=2)
        }
        yield corr
    }
    # context encoder: initial hidden state and context features
    (net, inp) = Split(Encoder(x1, out=256, norm=:batch), (128, 128), axis=1)
    net = tanh(net)
    inp = ReLU(inp)
    # coordinates of the pixels at 1/8 resolution; flow = coords1 - coords0
    let grid = for c in 0:2 {
        let plane = for i in 0:h {
            let row = for j in 0:w {
                yield 1.0 * ifelse(c == 0, j, i)
            }
            yield row
        }
        yield plane
    }
    coords0 = Reshape(const(value=grid), [1, 2, h, w])
    coords1 = zeros([N, 2, h, w]) .+ coords0
    # the same update operator in every iteration
    let update = UpdateBlock(;)
    for t in 0:iters {
        corr = Lookup(coords1, pyramid..., radius=4)                     # [N, 324, 55, 128]
        (net, delta) = update(net, inp, corr, coords1 - coords0)
        coords1 = coords1 + delta
    }
    up = ConvexUpsample(coords1 - coords0, net)                           # [N, 2, 440, 1024]
    flow = up[:, :, top:top + height, left:left + width]
}
```

- **Fidelity:** faithful: `core/raft.py` of the release (`raft-things.pth` architecture, as
  torchvision `raft_large`), test mode with `InputPadder` in Sintel mode; 5,257,536 parameters
  as in torchvision. The torchvision `Raft_Large_Weights.C_T_V1` weights (ported from the
  original) loaded into the ONNX export give the flow of torchvision's `raft_large` on the
  release's demo frames (`frame_0016.png`, `frame_0017.png`, 436x1024) within 4.7e-4 px after 12
  updates (mean 1.1e-5 px; median flow (-1.42, 0.34)) and within 2.8e-3 px after 32. The mask
  head of the update block is applied only after the last update, since only the last upsampled
  flow is returned. The lookup grid follows the release: its first axis offsets x, its second y,
  so the 81 channels of a level are transposed against a row-major window. Left out: the
  upsampled predictions of the earlier iterations (training loss), warm start (`flow_init`),
  mixed precision, the alternative correlation kernel and dropout (0 in the release).
- **Std ops:** `Conv`, `InstanceNorm` (without `affine`), `BatchNorm`, `ReLU`, `sigmoid`, `tanh`,
  `Softmax`, `MatMul` (`*`), `Transpose`, `AvgPool`, `GridSample`, `Pad` (`:edge`), `Split`,
  `Concat`, `Stack`, `Reshape`, `Rearrange`, `Sum`, `zeros`, `const`.
- **Local layers:** `Norm`, `ResidualBlock`, `Encoder`, `AllPairsCorrelation`, `Lookup`,
  `ConvGRU`, `UpdateBlock` (shared by all iterations through `let`), `ConvexUpsample`.
- **ONNX:** exports with `sinnd-onnx` (1,591 nodes at 12 updates, runs in onnxruntime with the
  torchvision weights). `GridSample` needs opset 20 (lower opsets use its decomposition).

## References

- **Paper:** Zachary Teed, Jia Deng, "RAFT: Recurrent All-Pairs Field Transforms for Optical
  Flow", ECCV 2020. <https://arxiv.org/abs/2003.12039>
- **Code:** <https://github.com/princeton-vl/RAFT> (`core/raft.py`, `core/update.py`,
  `core/extractor.py`, `core/corr.py`)
- **Reference implementation:** torchvision `raft_large`, `raft_small`
  (<https://github.com/pytorch/vision/blob/main/torchvision/models/optical_flow/raft.py>)
- **Further reading:** Shihao Jiang et al., "Learning to Estimate Hidden Motions with Global Motion
  Aggregation" (GMA), ICCV 2021, <https://arxiv.org/abs/2104.02409>; Lahav Lipson, Zachary Teed, Jia
  Deng, "RAFT-Stereo: Multilevel Recurrent Field Transforms for Stereo Matching", 2021,
  <https://arxiv.org/abs/2109.07547>; Zachary Teed, Jia Deng, "DROID-SLAM: Deep Visual SLAM for
  Monocular, Stereo, and RGB-D Cameras", NeurIPS 2021, <https://arxiv.org/abs/2108.10869>; Zhaoyang
  Huang et al., "FlowFormer: A Transformer Architecture for Optical Flow", ECCV 2022,
  <https://arxiv.org/abs/2203.16194>; Yihan Wang, Lahav Lipson, Jia Deng, "SEA-RAFT: Simple,
  Efficient, Accurate RAFT for Optical Flow", 2024, <https://arxiv.org/abs/2405.14793>
