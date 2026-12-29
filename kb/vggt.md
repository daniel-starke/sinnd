---
name: VGGT
aliases: [Visual Geometry Grounded Transformer, VGGT-1B]
authors: [Jianyuan Wang, Minghao Chen, Nikita Karaev, Andrea Vedaldi, Christian Rupprecht, et al.]
organization: [Visual Geometry Group, University of Oxford, Meta AI]
published: 2025-03-14
venue: CVPR 2025
field: vision/3d
fields: [vision/dense]
tags: [transformer, vision-transformer, alternating-attention, rope, qk-norm, dpt, pointmap, depth, camera-pose, point-tracking, multi-view, 3d-reconstruction, feed-forward, dinov2]
parameters:
  VGGT-1B: 1.26B
compute:
  VGGT-1B: 0.14 s and 3.63 GB for 10 frames @ 336x518 on one H100 (backbone)
license: VGGT License (code; VGGT-1B weights non-commercial, VGGT-1B-Commercial weights by application)
sinnd: faithful
---

# VGGT

VGGT is a 1.2-billion-parameter feed-forward transformer that takes one, a few or hundreds of
images of a scene and predicts in one pass all its key 3D attributes: the camera of every image,
depth maps, point maps in the frame of the first camera and 2D tracks of query points. It replaces
the pairwise prediction and global optimization of [DUSt3R](dust3r.md)-style methods by joint
reasoning over all frames, and often beats optimization-based pipelines without post-processing.

## Purpose and applications

Built to make 3D reconstruction from an unordered image collection a single network evaluation
instead of structure from motion with feature matching, triangulation and bundle adjustment. It is
used for camera pose estimation, multi-view depth and point clouds, dense and sparse
correspondence, as the initialization of bundle adjustment (the official code writes COLMAP
files), for Gaussian splatting from casual photos and as a feature backbone for downstream tasks
(the paper fine-tunes it for novel view synthesis and dynamic point tracking).

## Key innovations

- **Alternating-Attention**: a plain transformer whose blocks alternate between frame-wise
  self-attention (the tokens of each image among themselves) and global self-attention (all tokens
  of all images), 24 of each; no cross-attention and no 3D inductive bias beyond this.
- **First-frame reference by learned tokens**: every image gets one camera token and four register
  tokens; the first image uses its own learned set, all other images a second shared set, so the
  network knows the world frame (the first camera) while being permutation-equivariant over the
  other frames.
- **Over-complete multi-task prediction**: cameras (translation, quaternion, field of view), depth
  maps, point maps and tracking features are predicted jointly from the same tokens; the paper
  shows that the redundant outputs improve each other and that depth plus camera unprojection is
  more accurate than the directly predicted point map.
- **One network for many views**: trained on 2 to 24 frames per scene, it runs on hundreds of
  frames (200 frames in 8.75 s on one H100 for the backbone) because all reasoning is attention.

## Architecture

Reference variant `facebook/VGGT-1B`. The S images (RGB 0..1, width 518 and height a multiple of
14 in the default `crop` preprocessing) are normalized with the ImageNet statistics and embedded
by a complete DINOv2 ViT-L/14 with four registers (24 layers, final LayerNorm, patch tokens
only); its 37x37 position embedding is resized by antialiased bicubic interpolation for non-square
inputs. Per image one camera token and four register tokens are prepended (one set for the first
image, another for the rest), giving `P = 5 + rows * cols` tokens of width 1024. The aggregator
then runs 24 alternating pairs of blocks: a frame block attends within each image (`[S, P, 1024]`),
a global block over all `S * P` tokens (`[1, S * P, 1024]`). Both blocks are pre-norm with
LayerScale, 16 heads, QK-norm (LayerNorm per head) and 2D RoPE with base 100 (the first half of
each 64-dim head rotated by the patch row, the second half by the column; special tokens at
position 0, patches from 1). The outputs of the frame and global blocks of the layers 4, 11, 17
and 23 are concatenated to 2048-dim tokens for the heads.

- **Camera head**: the camera tokens of the last layer (LayerNorm) are refined in 4 iterations:
  the current 9-dim pose encoding (starting from a learned empty pose) is embedded and modulates
  the tokens adaLN-style (shift, scale, gate), a 4-layer transformer of width 2048 attends across
  the frames and an MLP adds an update to the encoding. The encoding is translation (3),
  quaternion xyzw (4) and the vertical and horizontal field of view (2, through a ReLU); the
  extrinsics are world-to-camera with the first camera as the world frame.
- **Depth and point heads**: DPT heads on the four tapped layers (one shared LayerNorm, patch
  tokens only): 1x1 projections to 256, 512, 1024, 1024 channels with a sinusoidal embedding of
  normalized image coordinates added, resampling to 4, 2, 1 and 1/2 of the patch grid, four
  RefineNet fusion blocks of width 256, bilinear upsampling to the image size, the coordinate
  embedding again, a 3x3 conv to 32, ReLU and a 1x1 conv. The depth head gives `exp(d)` and the
  point head `sign(p) (exp(|p|) - 1)` per pixel, both with a confidence `1 + exp(c)`.
- **Track head**: a DPT head of width 128 without coordinate embedding gives feature maps at half
  the image size; a CoTracker2-style tracker samples the query features in the first image,
  builds a 7-level correlation pyramid (9x9 windows) against every image and refines the tracks in
  4 iterations with a transformer of 6 time-attention layers and 6 space-attention rounds through
  64 virtual tracks; visibility and confidence come from the final track features.

| Stage | Operation | Output shape |
|---|---|---|
| Input | S images, RGB 0..1, e.g. 392x518; Q query points in image 0 | `[S, 3, 392, 518]`, `[Q, 2]` |
| Patch embedding | normalize, DINOv2 ViT-L/14 with registers (24 layers), patch tokens | `[S, 1036, 1024]` |
| Tokens | camera token and 4 registers per image (first image: own set) | `[S, 1041, 1024]` |
| Aggregator | 24 x (frame attention, global attention), RoPE2D, QK-norm | 4 taps `[S, 1041, 2048]` |
| Camera head | 4 refinements: adaLN modulation, 4 transformer layers over frames, MLP | `pose_enc [S, 9]`, extrinsic `[S, 3, 4]`, intrinsic `[S, 3, 3]` |
| Depth head | DPT (256), coordinate embedding, conv, `exp` | depth `[S, 392, 518, 1]`, confidence `[S, 392, 518]` |
| Point head | DPT (256), coordinate embedding, conv, inverse log | points `[S, 392, 518, 3]`, confidence `[S, 392, 518]` |
| Track head | DPT (128) at half size, correlation pyramid, 4 tracker iterations | tracks `[S, Q, 2]`, visibility and confidence `[S, Q]` |

## Features

- Input: 1 to hundreds of RGB images of a static scene, unordered, no intrinsics; trained at a
  maximum side of 518 with aspect ratios 0.33 to 1.0. `load_and_preprocess_images` sets the width
  to 518 (height rounded to a multiple of 14, center-cropped above 518) or pads to 518x518.
- Output: cameras (OpenCV convention, principal point at the image center), depth and point maps
  with confidences, tracks of arbitrary query points of the first image with visibility; all up to
  a global scale fixed by normalizing the ground truth during training.
- Runs in 0.04 s for one frame and 0.14 s for 10 frames at 336x518 on one H100 (backbone); the
  official code runs the aggregator in bfloat16 and the heads in float32.
- Optional bundle adjustment on its tracks (the "with BA" results) and export to COLMAP for
  Gaussian splatting.
- Checkpoints `facebook/VGGT-1B` (non-commercial) and `facebook/VGGT-1B-Commercial` (by
  application, same architecture).

## Compute and data

- **Training data:** Co3Dv2, BlendMVS, DL3DV, MegaDepth, Kubric, WildRGB, ScanNet, HyperSim,
  Mapillary, Habitat, Replica, MVS-Synth, PointOdyssey, Virtual KITTI, Aria Synthetic Environments,
  Aria Digital Twin and a synthetic Objaverse-like dataset; 2 to 24 frames per batch item.
- **Training cost:** 160K AdamW iterations (peak learning rate 2e-4, cosine, 8K warmup) on 64 A100
  GPUs for nine days, bfloat16 with gradient checkpointing; loss = camera + depth + point map +
  0.05 tracking.
- **Results:** camera pose AUC@30 with 10 frames: RealEstate10K 85.3 (unseen) and CO3Dv2 88.2 feed
  forward in 0.2 s, 93.5 and 91.8 with bundle adjustment, ahead of VGGSfM v2 (78.9, 83.4) and
  MASt3R (76.4, 81.8); ETH3D point maps overall 0.677 (depth + camera) vs. 0.826 for MASt3R; DTU
  without known cameras overall 0.382 vs. 1.741 for DUSt3R.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| VGGT-1B | 2025 | Reference: DINOv2 ViT-L patch embedding, 24 alternating pairs, four heads | — |
| VGGT-1B-Commercial | 2025 | Retrained checkpoint under a commercial-use license, same architecture | — |
| VGGT with BA | 2025 | Predicted cameras and tracks refined by bundle adjustment | — |
| Fine-tuned for novel view synthesis | 2025 | Target views given as Plücker ray tokens, DPT head predicts RGB (paper §4) | — |

## Lineage

- **Predecessors:** [DUSt3R](dust3r.md) and MASt3R (pointmap regression), VGGSfM (differentiable
  SfM), CoTracker (track head), [DINO](dino.md) (DINOv2 patch embedding), [DPT](dpt.md) (dense
  heads), PoseDiffusion (camera parametrization).

## Strengths and weaknesses

### Strengths

- One forward pass for all frames: no pairwise predictions and no global alignment as in
  DUSt3R/MASt3R, 0.2 s instead of seconds to minutes.
- Cameras, depth, points and tracks from shared tokens, consistent with each other.
- Scales to hundreds of images; strong zero-shot accuracy across indoor, outdoor and object
  datasets.

### Weaknesses

- Global attention is quadratic in `S * P` tokens: 40.6 GB for 200 frames at 336x518.
- 1.26B parameters, 216M of them in the camera head alone; the original weights are
  non-commercial.
- Static scenes only; no fisheye or panoramic images; large rotations and strong non-rigid motion
  fail (paper limitations).
- Predictions are up to scale; the first image fixes the world frame and the track queries.

## SiNND

```sinnd
import std.nn

layer DinoBlock(x: [N, T, D]; heads: int) -> (y: [N, T, D]) {
    """DINOv2 transformer layer: pre-norm attention and MLP, each scaled by a learned LayerScale."""
    param scale_attention: [D]
    param scale_mlp: [D]
    x = x + scale_attention .* MultiHeadAttention(LayerNorm(x, eps=1e-6); heads)
    y = x + scale_mlp .* MLP(LayerNorm(x, eps=1e-6))
}

layer PatchEmbedder(img: [S, 3, H, W]; rows: int, cols: int) -> (y: [S, rows * cols, 1024]) {
    """
    DINOv2 ViT-L/14 with 4 registers as the patch embedding: patch convolution, class token,
    position embeddings resized from the 37x37 training grid by antialiased bicubic interpolation
    (not at 518x518), registers, 24 layers and the final LayerNorm; the patch tokens are kept.
    """
    param class_token: [1, 1, 1024]
    param position: [1, 1370, 1024]
    param registers: [1, 4, 1024]
    p = Conv(img, out=1024, kernel=14, stride=14)
    z = Rearrange(p, [S, E, rows, cols], [S, (rows, cols), E])
    let (Gr, Gc) = (37, 37)
    grid = Rearrange(position[:, 1:end], [B, (Gr, Gc), E], [B, E, Gr, Gc])
    if rows != 37 || cols != 37 {
        grid = Resize(grid, size=(rows, cols), mode=:cubic, antialias=true)
    }
    z = z .+ Rearrange(grid, [B, E, rows, cols], [B, (rows, cols), E])
    z = Concat(Expand(class_token + position[:, 0:1], [S, 1, 1024]), Expand(registers, [S, 4, 1024]),
               z, axis=1)
    for i in 0:24 {
        z = DinoBlock(z, heads=16)
    }
    y = LayerNorm(z, eps=1e-6)[:, 5:end]
}

layer Rope2d(x: [N, T, D], rope: [4, N, T, R]; heads: int) -> (y: [N, T, D]) {
    """
    RoPE2D: the first half of every head is rotated by the patch row, the second half by the patch
    column (rotate-half pairs); `rope` stacks cos and sin of the rows, then of the columns.
    """
    let half = D / (2 * heads)
    z = Reshape(x, [N, T, heads, 2, half])
    rows = RotaryEmbedding(Reshape(z[:, :, :, 0], [N, T, heads * half]), rope[0], rope[1]; heads)
    cols = RotaryEmbedding(Reshape(z[:, :, :, 1], [N, T, heads * half]), rope[2], rope[3]; heads)
    y = Reshape(Stack(Reshape(rows, [N, T, heads, half]), Reshape(cols, [N, T, heads, half]),
                      axis=3), [N, T, D])
}

layer Attention(x: [N, T, D], rope: [4, N, T, R]; heads: int) -> (y: [N, T, D]) {
    """Self-attention with a fused qkv projection, QK-norm (LayerNorm per head) and RoPE2D."""
    let head_dim = D / heads
    let q_norm = LayerNorm(; eps=1e-5)
    let k_norm = LayerNorm(; eps=1e-5)
    qkv = Linear(x, out=3D)
    q = Reshape(q_norm(Reshape(qkv[:, :, 0:D], [N, T, heads, head_dim])), [N, T, D])
    k = Reshape(k_norm(Reshape(qkv[:, :, D:2D], [N, T, heads, head_dim])), [N, T, D])
    a = ScaledDotProductAttention(Rope2d(q, rope; heads), Rope2d(k, rope; heads),
                                  qkv[:, :, 2D:3D]; heads)
    y = Linear(a, out=D)
}

layer AggregatorBlock(x: [N, T, D], rope: [4, N, T, R]; heads: int) -> (y: [N, T, D]) {
    """Pre-norm block of the aggregator with LayerScale."""
    param scale_attention: [D]
    param scale_mlp: [D]
    x = x + scale_attention .* Attention(LayerNorm(x), rope; heads)
    y = x + scale_mlp .* MLP(LayerNorm(x))
}

layer AlternatingAttention(x: [S, P, D], frame_rope: [4, S, P, R], global_rope: [4, 1, SP, R])
    -> (frame: [S, P, D], y: [S, P, D]) {
    """
    One alternating-attention step: frame-wise attention (the tokens of each frame among
    themselves), then global attention over the tokens of all frames.
    """
    frame = AggregatorBlock(x, frame_rope, heads=16)
    y = Reshape(AggregatorBlock(Reshape(frame, [1, S * P, D]), global_rope, heads=16), [S, P, D])
}

layer TrunkBlock(x: [N, T, D]; heads: int) -> (y: [N, T, D]) {
    """Pre-norm transformer block with LayerScale over the camera tokens of all frames."""
    param scale_attention: [D]
    param scale_mlp: [D]
    x = x + scale_attention .* MultiHeadAttention(LayerNorm(x); heads)
    y = x + scale_mlp .* MLP(LayerNorm(x))
}

layer CameraRefinement(tokens: [S, D], pose: [S, 9]) -> (delta: [S, 9]) {
    """
    One refinement step of the camera head: the current pose encoding modulates the normalized
    camera tokens (adaLN shift, scale, gate), a 4-layer trunk attends across frames and an MLP
    predicts the update of the encoding.
    """
    m = Modulation(Linear(pose, out=D), dim=D, chunks=3)
    h = LayerNorm(tokens, affine=false, eps=1e-6)
    x = m[:, 2] .* (h .* (1.0 + m[:, 1]) + m[:, 0]) + tokens
    x = Reshape(x, [1, S, D])
    for i in 0:4 {
        x = TrunkBlock(x, heads=16)
    }
    delta = Linear(GELU(Linear(Reshape(LayerNorm(x), [S, D]), out=D / 2)), out=9)
}

layer CameraHead(tokens: [S, D]) -> (pose: [S, 9]) {
    """
    Camera head: 4 iterative refinements of the pose encoding (translation, quaternion, field of
    view) from the camera tokens of the last aggregator layer; the fields of view pass a ReLU.
    """
    param empty_pose: [1, 1, 9]
    let refine = CameraRefinement(;)
    normed = LayerNorm(tokens)
    encoding = refine(normed, Reshape(Expand(empty_pose, [1, S, 9]), [S, 9]))
    for i in 0:3 {
        encoding = encoding + refine(normed, encoding)
    }
    pose = Concat(encoding[:, 0:7], ReLU(encoding[:, 7:9]), axis=1)
}

layer UvEmbedding(x: [S, C, h, w]; height: int, width: int) -> (y: [S, C, h, w]) {
    """
    Adds 0.1 times a sinusoidal embedding (base 100) of normalized image coordinates: the
    horizontal coordinate in the first half of the channels, the vertical one in the second;
    the coordinates span the image diagonal to 1.
    """
    let aspect = 1.0 * width / height
    let span_x = aspect / sqrt(aspect * aspect + 1.0)
    let span_y = 1.0 / sqrt(aspect * aspect + 1.0)
    let xs = for j in 0:w {
        yield span_x * (w - 1) / w * (2.0 * j / (w - 1) - 1.0)
    }
    let ys = for i in 0:h {
        yield span_y * (h - 1) / h * (2.0 * i / (h - 1) - 1.0)
    }
    let quarter = C / 4
    let omega = for k in 0:quarter {
        yield 100.0^(-1.0 * k / quarter)
    }
    ax = Unsqueeze(const(xs), axis=0) .* Unsqueeze(const(omega), axis=1)             # [C/4, w]
    ay = Unsqueeze(const(ys), axis=0) .* Unsqueeze(const(omega), axis=1)             # [C/4, h]
    ex = Expand(Unsqueeze(Concat(sin(ax), cos(ax), axis=0), axis=1), [C / 2, h, w])
    ey = Expand(Unsqueeze(Concat(sin(ay), cos(ay), axis=0), axis=2), [C / 2, h, w])
    y = x .+ 0.1 * Concat(ex, ey, axis=0)
}

layer ResidualConvUnit(x: [N, C, H, W]) -> (y: [N, C, H, W]) {
    """
    Pre-activation residual unit: ReLU, 3x3 conv, ReLU, 3x3 conv, plus the activated input (the
    official in-place ReLU also rectifies the skip).
    """
    a = ReLU(x)
    y = a + Conv(ReLU(Conv(a, out=C, kernel=3, pad=:same)), out=C, kernel=3, pad=:same)
}

layer Fusion(x: [N, C, H, W], skip: [N, C, H, W] = nothing; rows: int, cols: int)
    -> (y: [N, C, rows, cols]) {
    """
    RefineNet fusion block: the refined skip features are added (not for the coarsest level), one
    more residual unit, bilinear resize (aligned corners) to the next level and a 1x1 conv.
    """
    if !isnothing(skip) {
        x = x + ResidualConvUnit(skip)
    }
    y = Conv(Resize(ResidualConvUnit(x), size=(rows, cols), mode=:linear,
                    coordinates=:align_corners), out=C, kernel=1)
}

layer Reassemble(x: [S, T, E]; out: int, rows: int, cols: int, height: int, width: int,
                 uv: bool)
    -> (y: [S, out, rows, cols]) {
    """Patch tokens back on the grid, a 1x1 convolution and optionally the UV embedding."""
    y = Conv(Rearrange(x, [S, (rows, cols), E], [S, E, rows, cols]); out, kernel=1)
    if uv {
        y = UvEmbedding(y; height, width)
    }
}

layer DptHead(t4: [S, P, E], t11: [S, P, E], t17: [S, P, E], t23: [S, P, E];
              features: int, head: int, rows: int, cols: int, out_rows: int, out_cols: int,
              height: int, width: int, uv: bool)
    -> (y: [S, head, out_rows, out_cols]) {
    """
    DPT head on the aggregator layers 4, 11, 17 and 23 (frame and global tokens concatenated,
    patch tokens only, one shared LayerNorm): reassembled to the scales 4, 2, 1 and 1/2 of the
    patch grid (with the UV embedding for the dense heads), fused coarse to fine and resized to
    the output size.
    """
    let norm = LayerNorm(;)
    g1 = Reassemble(norm(t4[:, 5:end]); out=256, rows, cols, height, width, uv)
    g2 = Reassemble(norm(t11[:, 5:end]); out=512, rows, cols, height, width, uv)
    g3 = Reassemble(norm(t17[:, 5:end]); out=1024, rows, cols, height, width, uv)
    g4 = Reassemble(norm(t23[:, 5:end]); out=1024, rows, cols, height, width, uv)
    f1 = ConvTranspose(g1, out=256, kernel=4, stride=4)
    f2 = ConvTranspose(g2, out=512, kernel=2, stride=2)
    f4 = Conv(g4, out=1024, kernel=3, stride=2, pad=:same)
    r1 = Conv(f1, out=features, kernel=3, pad=:same, use_bias=false)
    r2 = Conv(f2, out=features, kernel=3, pad=:same, use_bias=false)
    r3 = Conv(g3, out=features, kernel=3, pad=:same, use_bias=false)
    r4 = Conv(f4, out=features, kernel=3, pad=:same, use_bias=false)
    p = Fusion(r4; rows, cols)
    p = Fusion(p, r3, rows=2 * rows, cols=2 * cols)
    p = Fusion(p, r2, rows=4 * rows, cols=4 * cols)
    p = Fusion(p, r1, rows=8 * rows, cols=8 * cols)
    y = Resize(Conv(p, out=head, kernel=3, pad=:same), size=(out_rows, out_cols), mode=:linear,
               coordinates=:align_corners)
}

layer DenseHead(t4: [S, P, E], t11: [S, P, E], t17: [S, P, E], t23: [S, P, E];
                channels: int, rows: int, cols: int)
    -> (y: [S, 14rows, 14cols, channels]) {
    """
    Depth or point head: DPT at the image size, the UV embedding once more, then 3x3 conv, ReLU,
    1x1 conv to the value channels and one confidence channel (channels last).
    """
    f = DptHead(t4, t11, t17, t23; features=256, head=128, rows, cols,
                out_rows=14 * rows, out_cols=14 * cols, height=14 * rows, width=14 * cols,
                uv=true)
    f = UvEmbedding(f, height=14 * rows, width=14 * cols)
    y = Rearrange(Conv(ReLU(Conv(f, out=32, kernel=3, pad=:same)), out=channels, kernel=1),
                  [S, channels, Hd, Wd], [S, Hd, Wd, channels])
}

layer CameraMatrices(pose: [S, 9]; height: int, width: int)
    -> (extrinsic: [S, 3, 4], intrinsic: [S, 3, 3]) {
    """
    Pose encoding to OpenCV camera matrices: world-to-camera rotation from the quaternion (xyzw)
    and translation, focal lengths from the fields of view, principal point at the image center.
    """
    i = pose[:, 3]
    j = pose[:, 4]
    k = pose[:, 5]
    r = pose[:, 6]
    s = 2.0 ./ (i .* i + j .* j + k .* k + r .* r)
    rotation = Reshape(Stack(1.0 - s .* (j .* j + k .* k), s .* (i .* j - k .* r),
                             s .* (i .* k + j .* r), s .* (i .* j + k .* r),
                             1.0 - s .* (i .* i + k .* k), s .* (j .* k - i .* r),
                             s .* (i .* k - j .* r), s .* (j .* k + i .* r),
                             1.0 - s .* (i .* i + j .* j), axis=1), [S, 3, 3])
    extrinsic = Concat(rotation, Unsqueeze(pose[:, 0:3], axis=2), axis=2)
    fy = height / 2.0 * cos(pose[:, 7] / 2.0) ./ sin(pose[:, 7] / 2.0)
    fx = width / 2.0 * cos(pose[:, 8] / 2.0) ./ sin(pose[:, 8] / 2.0)
    zero = zeros([S])
    intrinsic = Reshape(Stack(fx, zero, zero + width / 2.0, zero, fy, zero + height / 2.0, zero,
                              zero, zero + 1.0, axis=1), [S, 3, 3])
}

layer AttnBlock(x: [N, T, D]) -> (y: [N, T, D]) {
    """Self-attention block of the tracker; the residual starts from the normalized input."""
    x = LayerNorm(x)
    x = x + MultiHeadAttention(x, heads=8)
    y = x + MLP(LayerNorm(x))
}

layer CrossAttnBlock(x: [N, T, D], context: [N, S, D]) -> (y: [N, T, D]) {
    """Cross-attention block of the tracker; the residual starts from the normalized input."""
    x = LayerNorm(x)
    x = x + MultiHeadAttention(x, LayerNorm(context), heads=8)
    y = x + MLP(LayerNorm(x))
}

layer UpdateFormer(x: [Q, S, 388]) -> (y: [Q, S, 130]) {
    """
    EfficientUpdateFormer of CoTracker: 6 rounds of attention over time per track, then space
    attention through 64 learned virtual tracks (virtual from points, virtual among themselves,
    points from virtual); a coordinate and feature update per track and frame.
    """
    param virtual: [1, 64, 1, 384]
    init = Linear(LayerNorm(x), out=384)
    tokens = Concat(init, Reshape(Expand(virtual, [1, 64, S, 384]), [64, S, 384]), axis=0)
    for i in 0:6 {
        tokens = Rearrange(AttnBlock(tokens), [K, S, Dm], [S, K, Dm])          # time attention
        points = tokens[:, 0:Q]
        virtual_tokens = AttnBlock(CrossAttnBlock(tokens[:, Q:end], points))
        points = CrossAttnBlock(points, virtual_tokens)
        tokens = Rearrange(Concat(points, virtual_tokens, axis=1), [S, K, Dm], [K, S, Dm])
    }
    y = Linear(LayerNorm(tokens[0:Q] + init), out=130)
}

layer CorrelationSample(feats: [S, Q, C], fmap: [S, C, h, w], coords: [S, Q, 2]; level: int)
    -> (y: [S, Q, 81]) {
    """
    Correlation of the track features with one pyramid level, sampled bilinearly (zero padding)
    on a 9x9 window around the current position.
    """
    let offset_x = for t in 0:81 {
        yield t ÷ 9 - 4.0
    }
    let offset_y = for t in 0:81 {
        yield t % 9 - 4.0
    }
    corr = Reshape(feats * Reshape(fmap, [S, C, h * w]) / sqrt(1.0 * C), [S * Q, 1, h, w])
    points = Reshape(coords / (2.0^level), [S * Q, 1, 1, 2]) .+ Reshape(Stack(const(offset_x), const(offset_y), axis=1), [1, 9, 9, 2])
    grid = points .* Reshape(const((2.0 / max(w - 1, 1), 2.0 / max(h - 1, 1))), [1, 1, 1, 2]) - 1.0
    y = Reshape(GridSample(corr, grid, align_corners=true), [S, Q, 81])
}

layer TrackerStep(corr: [S, Q, 567], coords: [S, Q, 2], feats: [S, Q, C], query_pos: [Q, 388])
    -> (coords_out: [S, Q, 2], feats_out: [S, Q, C]) {
    """
    One tracker iteration: correlation MLP, sinusoidal embedding of the motion since the first
    frame, track features, query position embedding and a frame-0/other-frames token into the
    update transformer; the first frame keeps the query point.
    """
    param query_token: [1, 2, 388]
    let frequencies = for i in 0:32 {
        yield i * 31.25
    }
    c = Linear(GELU(Linear(Rearrange(corr, [S, Q, Cc], [Q, S, Cc]), out=384)), out=C)
    flows = Rearrange(coords .- coords[0:1], [S, Q, K], [Q, S, K])
    fx = Unsqueeze(flows[:, :, 0:1] .* const(frequencies), axis=3)
    fy = Unsqueeze(flows[:, :, 1:2] .* const(frequencies), axis=3)
    ex = Reshape(Concat(sin(fx), cos(fx), axis=3), [Q, S, 64])
    ey = Reshape(Concat(sin(fy), cos(fy), axis=3), [Q, S, 64])
    tokens = Concat(Concat(ex, ey, flows / 518.0, flows / 518.0, axis=2), c,
                    Rearrange(feats, [S, Q, C], [Q, S, C]), axis=2)
    frame_tokens = Concat(query_token[:, 0:1], Expand(query_token[:, 1:2], [1, S - 1, 388]), axis=1)
    delta = UpdateFormer(tokens .+ Unsqueeze(query_pos, axis=1) .+ frame_tokens)
    update = GELU(Linear(LayerNorm(delta[:, :, 2:end]), out=C))
    feats_out = feats + Rearrange(update, [Q, S, C], [S, Q, C])
    moved = coords + Rearrange(delta[:, :, 0:2], [Q, S, K], [S, Q, K])
    coords_out = Concat(coords[0:1], moved[1:end], axis=0)
}

layer TrackHead(t4: [S, P, E], t11: [S, P, E], t17: [S, P, E], t23: [S, P, E], queries: [Q, 2];
                rows: int, cols: int)
    -> (track: [S, Q, 2], vis: [S, Q], conf: [S, Q]) {
    """
    Track head: DPT features at half the image size (128 channels), a 7-level correlation
    pyramid and 4 tracker iterations from the query points of the first frame.
    """
    let fh = 7 * rows
    let fw = 7 * cols
    let step = TrackerStep(;)
    let omega = for k in 0:97 {
        yield 10000.0^(-1.0 * k / 97)
    }
    let columns = for j in 0:fw {
        yield 1.0 * j
    }
    let lines = for i in 0:fh {
        yield 1.0 * i
    }
    f = DptHead(t4, t11, t17, t23; features=128, head=128, rows, cols, out_rows=fh,
                out_cols=fw, height=14 * rows, width=14 * cols, uv=false)
    f = LayerNorm(f, axis=1)
    q = queries / 2.0
    first = GridSample(f[0:1], Reshape(q .* const((2.0 / (fw - 1), 2.0 / (fh - 1))) - 1.0,
                                       [1, Q, 1, 2]), padding=:border, align_corners=true)
    feats = Expand(Rearrange(first, [B, Cf, Q, 1], [B, Q, Cf]), [S, Q, 128])
    ax = Unsqueeze(const(columns), axis=0) .* Unsqueeze(const(omega), axis=1)  # [97, fw]
    ay = Unsqueeze(const(lines), axis=0) .* Unsqueeze(const(omega), axis=1)
    mx = Reshape(Concat(sin(ax), cos(ax), axis=0), [1, 194, 1, fw])
    my = Reshape(Concat(sin(ay), cos(ay), axis=0), [1, 194, 1, fh])
    zero = zeros([Q, 1])
    gx = Reshape(Concat(q[:, 0:1] * (2.0 / (fw - 1)) - 1.0, zero, axis=1), [1, 1, Q, 2])
    gy = Reshape(Concat(q[:, 1:2] * (2.0 / (fh - 1)) - 1.0, zero, axis=1), [1, 1, Q, 2])
    query_pos = Rearrange(Concat(GridSample(mx, gx, padding=:border, align_corners=true),
                                 GridSample(my, gy, padding=:border, align_corners=true), axis=1),
                          [1, Ce, 1, Q], [Q, Ce])
    pyramid = for level in 0:7 {
        yield f
        f = AvgPool(f, kernel=2)
    }
    coords = Expand(Unsqueeze(q, axis=0), [S, Q, 2])
    for i in 0:4 {
        corr = CorrelationSample(feats, pyramid[0], coords, level=0)
        for level in 1:7 {
            corr = Concat(corr, CorrelationSample(feats, pyramid[level], coords; level), axis=2)
        }
        (coords, feats) = step(corr, coords, feats, query_pos)
    }
    track = coords * 2.0
    vis = sigmoid(Reshape(Linear(feats, out=1), [S, Q]))
    conf = sigmoid(Reshape(Linear(feats, out=1), [S, Q]))
}

model VGGT(images: [S, 3, height, width], queries: [Q, 2]; height: int = 392, width: int = 518)
    -> (pose_enc: [S, 9], extrinsic: [S, 3, 4], intrinsic: [S, 3, 3], depth: [S, height, width, 1],
        depth_conf: [S, height, width], world_points: [S, height, width, 3],
        world_points_conf: [S, height, width], track: [S, Q, 2], vis: [S, Q], conf: [S, Q]) {
    """
    VGGT-1B: S images of one scene (RGB 0..1, as `load_and_preprocess_images` gives them, sides
    multiples of 14) and Q query points (pixels of the first image) in; per image the camera
    (pose encoding and OpenCV matrices, the first camera is the world frame), depth map and world
    point map with confidences, and the tracks of the query points with visibility and
    confidence.
    """
    assert height % 14 == 0 && width % 14 == 0, "the image sides must be multiples of 14"
    let rows = height ÷ 14
    let cols = width ÷ 14
    let P = 5 + rows * cols
    let row_of_token = for t in 0:P {
        yield ifelse(t < 5, 0.0, 1.0 * ((t - 5) ÷ cols + 1))
    }
    let col_of_token = for t in 0:P {
        yield ifelse(t < 5, 0.0, 1.0 * ((t - 5) % cols + 1))
    }
    param camera_token: [1, 2, 1, 1024]
    param register_token: [1, 2, 4, 1024]
    (cos_rows, sin_rows) = RotaryCache(Reshape(const(row_of_token), [1, P]), dim=32, theta=100.0)
    (cos_cols, sin_cols) = RotaryCache(Reshape(const(col_of_token), [1, P]), dim=32, theta=100.0)
    rope = Stack(cos_rows, sin_rows, cos_cols, sin_cols)                          # [4, 1, P, 16]
    frame_rope = Expand(rope, [4, S, P, 16])
    global_rope = Reshape(frame_rope, [4, 1, S * P, 16])
    mean = Reshape(const((0.485, 0.456, 0.406)), [1, 3, 1, 1])
    deviation = Reshape(const((0.229, 0.224, 0.225)), [1, 3, 1, 1])
    patches = PatchEmbedder((images .- mean) ./ deviation; rows, cols)
    special = Concat(camera_token, register_token, axis=2)                       # [1, 2, 5, 1024]
    z = Concat(Concat(special[0, 0:1], Expand(special[0, 1:2], [S - 1, 5, 1024]), axis=0),
               patches, axis=1)
    frame = z
    taps = for count in (5, 7, 6, 6) {
        for i in 0:count {
            (frame, z) = AlternatingAttention(z, frame_rope, global_rope)
        }
        yield Concat(frame, z, axis=2)
    }
    pose_enc = CameraHead(taps[3][:, 0])
    (extrinsic, intrinsic) = CameraMatrices(pose_enc; height, width)
    d = DenseHead(taps[0], taps[1], taps[2], taps[3]; channels=2, rows, cols)
    depth = exp(d[:, :, :, 0:1])
    depth_conf = 1.0 + exp(d[:, :, :, 1])
    p = DenseHead(taps[0], taps[1], taps[2], taps[3]; channels=4, rows, cols)
    xyz = p[:, :, :, 0:3]
    world_points = Where(xyz .< 0.0, 1.0 - exp(abs(xyz)), exp(abs(xyz)) - 1.0)
    world_points_conf = 1.0 + exp(p[:, :, :, 3])
    (track, vis, conf) = TrackHead(taps[0], taps[1], taps[2], taps[3], queries; rows, cols)
}
```

- **Fidelity:** faithful: `facebook/VGGT-1B` on the model's forward pass plus the camera matrices of
  `pose_encoding_to_extri_intri`: S images (RGB 0..1, as `load_and_preprocess_images` resizes,
  crops or pads them; that resizing is outside the graph) and Q query points in pixels of the first
  image in, every output of `VGGT.forward` (without the batch dim, last tracker iteration) plus
  extrinsics and intrinsics out. The image size is a pair of hyper-parameters (`height`, `width`,
  default 392x518): RoPE2D positions, the coordinate embeddings and the position-embedding resize
  are static for one size; S and Q stay symbolic. 1,256,536,492 parameters = the checkpoint minus
  the unused DINOv2 `mask_token` (1,024). With the released weights fed to the export, all outputs
  match the official code (CPU, float32) on the repository's kitchen images at 350x518 (2 and 4
  frames, crop) and 518x518 (3 frames, pad): pose encodings within 1.4e-6, intrinsics 6e-4 on
  focal lengths of about 520, depth 1.2e-4 on a range of 3, world points 1.7e-3 on a range of 3,
  confidences 9e-4 on a range of 30. Tracks match after the first tracker iteration (1.4e-4 px);
  after four they differ by 0.07 to 9 px per query, as much as the official tracker itself moves
  when its features get noise of 1e-5: the flow embedding uses frequencies up to 968.75 per pixel,
  so float rounding is amplified (visibility differs by up to 0.08). Found on the way: the
  official `ResidualConvUnit` applies `ReLU(inplace=True)` to its input, so the skip adds the
  rectified input (DPT and Depth Anything add the raw input); the tracker's attention blocks add
  the residual to the normalized input; the extrinsics are world-to-camera with the first camera
  as the world.
- **Std ops:** `Conv`, `ConvTranspose`, `Linear`, `LayerNorm`, `MLP` (exact `GELU`),
  `MultiHeadAttention`, `ScaledDotProductAttention`, `RotaryEmbedding`, `RotaryCache` (base 100),
  `Modulation`, `Resize` (`:cubic` with `antialias`, `:linear` with `:align_corners`), `GridSample`,
  `AvgPool`, `ReLU`, `GELU`, `sigmoid`, `Where`, `Concat`, `Stack`, `Expand`, `Reshape`,
  `Rearrange`, `Unsqueeze`, `max`, `sqrt`, `exp`, `abs`, `sin`, `cos`, `zeros`, `const`.
- **Local layers:** `DinoBlock`, `PatchEmbedder`, `Rope2d`, `Attention`, `AggregatorBlock`,
  `AlternatingAttention`, `TrunkBlock`, `CameraRefinement`, `CameraHead`, `UvEmbedding`,
  `ResidualConvUnit`, `Fusion`, `Reassemble`, `DptHead`, `DenseHead`,
  `CameraMatrices`, `AttnBlock`, `CrossAttnBlock`, `UpdateFormer`, `CorrelationSample`,
  `TrackerStep`, `TrackHead`.
- **ONNX:** exports with `sinnd-onnx` (7,965 nodes, runs in onnxruntime); initializers need
  `--external-data <file>` (5 GB of weights). The `Resize` of the position embedding uses ONNX
  `antialias` (opset 18 and later).

## References

- **Paper:** Jianyuan Wang, Minghao Chen, Nikita Karaev, Andrea Vedaldi, Christian Rupprecht,
  David Novotny, "VGGT: Visual Geometry Grounded Transformer", CVPR 2025.
  <https://arxiv.org/abs/2503.11651>
- **Code:** <https://github.com/facebookresearch/vggt>
- **Reference implementation:** checkpoint and model card <https://huggingface.co/facebook/VGGT-1B>
