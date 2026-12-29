---
name: NeRF
aliases: [Neural Radiance Fields]
authors: [Ben Mildenhall, Pratul P. Srinivasan, Matthew Tancik, Jonathan T. Barron, Ravi Ramamoorthi, et al.]
organization: [UC Berkeley, Google Research, UC San Diego]
published: 2020-03-19
venue: ECCV 2020
field: vision/3d
fields: [robotics]
tags: [neural-field, implicit-representation, view-synthesis, volume-rendering, positional-encoding, mlp, hierarchical-sampling, per-scene-optimization]
parameters:
  NeRF (coarse + fine): 1.19M
license: MIT (official code)
sinnd: faithful
---

# NeRF

NeRF (neural radiance fields) represents one scene as an MLP that maps a 3D position and a
viewing direction to a volume density and a view-dependent color, and renders new views by
classical volume rendering along camera rays. Fitted to a few dozen posed photos, it produced
novel views of a quality that earlier view synthesis methods did not reach, and started the
field of neural fields and radiance-field reconstruction.

## Purpose and applications

NeRF was built for novel view synthesis: given images of a static scene with known camera
poses, render it from new viewpoints. Every scene is a separate optimization (no generalization
across scenes); the network is the scene representation, about 5 MB in place of the gigabytes
of voxel grids of earlier methods. Radiance fields are used for photorealistic captures of
objects and places, virtual and augmented reality, visual effects, scene reconstruction in
robotics, and 3D content creation (text-to-3D such as DreamFusion optimizes a NeRF through a 2D
diffusion model).

## Key innovations

- **Radiance field as an MLP**: `F_Θ: (x, d) → (c, σ)`. The density `σ` depends only on the
  position, the color `c` also on the viewing direction, so the field models view-dependent
  effects (specularities) while keeping one consistent geometry across views.
- **Differentiable volume rendering**: a pixel color is the quadrature
  `Ĉ(r) = Σ_i T_i (1 - exp(-σ_i δ_i)) c_i` with transmittance `T_i = exp(-Σ_{j<i} σ_j δ_j)`
  over samples along the ray; only posed images are needed for training (photometric loss).
- **Positional encoding**: `γ(p) = (sin(2^0 π p), cos(2^0 π p), ..., sin(2^(L-1) π p),
  cos(2^(L-1) π p))` with `L = 10` for positions and `L = 4` for directions lifts the input to
  high frequencies, which plain MLPs fit poorly (spectral bias). The official code leaves out
  the `π` and keeps the raw input.
- **Hierarchical sampling**: a coarse network evaluated at stratified depths gives a
  piecewise-constant PDF along the ray; a fine network is evaluated at the coarse depths plus
  depths drawn from that PDF by inverse transform sampling, so samples concentrate near
  surfaces.

## Architecture

The block is the official `lego_example` model (Blender Lego scene, half resolution 400x400,
64 coarse and 64 fine samples, white background). A camera-to-world pose gives one ray per
pixel; positions along each ray between the near (2) and far (6) bounds are encoded and passed
through the coarse network, whose rendering weights place 64 more samples; all 128 sorted depths
go through the fine network, and its volume rendering is the image. Both networks have the same
layout: eight ReLU layers of width 256 on the encoded position (63 values, re-fed after the
fifth layer as in DeepSDF), a linear density output, a 256-d feature joined with the encoded direction (27
values), one ReLU layer of width 128 and a sigmoid RGB output.

| Stage | Operation | Output shape |
|---|---|---|
| Input | camera-to-world pose | `[3, 4]` |
| Rays | pinhole camera, focal 555.56, one ray per pixel; unit view directions | `[R, 3]`, `R = 160,000` |
| Coarse samples | 64 evenly spaced depths in [2, 6] | `[R, 64, 3]` |
| Coarse network | γ(x) 63, 8 × FC 256 (skip at 5), σ; feature + γ(d) 27, FC 128, RGB | `[R, 64, 4]` |
| Coarse rendering | `α_i`, transmittance, weights | `[R, 64]` |
| Hierarchical sampling | inverse CDF of the weights at 64 quantiles; sorted with the coarse depths | `[R, 128]` |
| Fine network | same layout, own weights | `[R, 128, 4]` |
| Fine rendering | weighted color, depth, opacity; white background `+ (1 - opacity)` | `[R, 3]` |
| Output | image, disparity `1 / (depth / opacity)` | `[400, 400, 3]`, `[400, 400]` |

## Features

- Input: posed RGB images of one static scene (poses from COLMAP for real data); inference
  needs only a camera pose and intrinsics.
- Output: images at any viewpoint and resolution, depth and disparity maps, opacity.
- Bounded scenes (360° captures) sample linearly in depth; forward-facing real scenes use
  normalized device coordinates (NDC), which map unbounded depth to [0, 1].
- Checkpoints: the official repository releases example weights for Lego (half resolution) and
  Fern; nerf-pytorch releases PyTorch checkpoints for several scenes.
- Rendering is slow: one 800x800 image of the paper configuration evaluates the MLP at 164M
  points (64 + 192 samples per ray), about 97 TMACs (counted from the layer sizes).

## Compute and data

- **Training data:** Realistic Synthetic 360 (8 Blender objects, 100 training and 200 test views
  at 800x800), DeepVoxels Diffuse Synthetic 360 (4 Lambertian objects), Real Forward-Facing (8
  scenes, 20 to 62 photos, 1008x756).
- **Training cost:** 100k to 300k iterations of 4096 rays (Adam, learning rate 5e-4 decaying to
  5e-5) on one V100, about 1 to 2 days per scene.
- **Results:** PSNR 31.01 on Realistic Synthetic 360, 40.15 on Diffuse Synthetic 360, 26.50 on
  Real Forward-Facing. Ablation on Realistic Synthetic 360: without positional encoding 28.77,
  without view dependence 27.66, without hierarchical sampling (256 coarse samples) 30.06.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| NeRF `lego_example` | 2020 | official example config: 64 + 64 samples, 400x400, 200k iterations; this block | — |
| NeRF (paper) | 2020 | 64 coarse + 128 fine samples, full resolution, 4096 rays per batch | — |
| NeRF forward-facing | 2020 | rays in normalized device coordinates (near 0, far 1), density noise (std 1) during training | — |
| NeRF in the Wild | 2020 | per-image appearance and transient embeddings for unconstrained photo collections | — |
| pixelNeRF | 2020 | conditions the MLP on CNN features of one or few input views; generalizes across scenes | — |
| Mip-NeRF | 2021 | casts cones instead of rays; integrated positional encoding of conical frustums against aliasing; one multiscale MLP | — |
| Plenoxels | 2021 | no network: sparse voxel grid of densities and spherical harmonics, trained in minutes (11 on bounded scenes) | — |
| Mip-NeRF 360 | 2021 | scene contraction for unbounded scenes, proposal MLP distilled from the NeRF MLP, distortion loss | — |
| Instant-NGP | 2022 | multiresolution hash encoding (16 levels, hash tables of 2^14 to 2^24 trainable features, XOR spatial hash) and tiny MLPs (64 wide); trains in seconds | — |
| TensoRF | 2022 | radiance field as a factorized 4D tensor (vector-matrix decomposition) | — |
| Zip-NeRF | 2023 | Mip-NeRF 360 anti-aliasing combined with the Instant-NGP grid | — |
| 3D Gaussian Splatting | 2023 | explicit anisotropic 3D Gaussians rasterized with α-blending; real-time rendering (≥ 30 fps at 1080p) at Mip-NeRF 360 quality | — |

## Lineage

- **Predecessors:** Neural Volumes, scene representation networks (SRN) and DeepVoxels, local
  light field fusion (LLFF), occupancy networks and DeepSDF (coordinate MLPs), classical volume
  rendering (Max) and alpha compositing (Porter and Duff).
- **Successors:** Mip-NeRF, NeRF-W, Instant-NGP, Plenoxels, TensoRF, Zip-NeRF, 3D Gaussian
  Splatting, feed-forward reconstruction models such as [DUSt3R](dust3r.md) and
  [VGGT](vggt.md), text-to-3D with score distillation (DreamFusion).

## Strengths and weaknesses

### Strengths

- Photorealistic novel views with view-dependent effects from a few dozen posed images.
- Compact: about 1.2M parameters (5 MB) per scene in place of multi-gigabyte voxel grids.
- Fully differentiable: needs only images and poses, no 3D supervision.
- Continuous representation that renders at any resolution and gives depth for free.

### Weaknesses

- Slow: one or two days of training per scene and hundreds of MLP evaluations per pixel;
  Instant-NGP and 3D Gaussian Splatting train in minutes and render in real time.
- One network per scene, no generalization (pixelNeRF and feed-forward models address it).
- Needs accurate camera poses and a static scene with constant lighting (NeRF-W relaxes it).
- Aliasing at changing distances and resolutions (Mip-NeRF), unbounded scenes need NDC or
  contraction (Mip-NeRF 360).

## SiNND

```sinnd
import std.nn

layer Linspace(; count: int) -> (t: [count]) {
    """`count` evenly spaced values from 0 to 1 (both included)."""
    t = arange(count, step=1.0) / (count - 1)
}

layer CameraRays(c2w: [3, 4]; height: int, width: int, focal: float)
    -> (origins: [height * width, 3], directions: [height * width, 3]) {
    """
    One ray per pixel of a pinhole camera looking down -z (OpenGL convention): the direction
    `((i - W/2) / f, -(j - H/2) / f, -1)` rotated by the camera-to-world matrix, the origin at
    the camera center.
    """
    i = Expand(Reshape(arange(width, step=1.0), [1, width, 1]), [height, width, 1])
    j = Expand(Reshape(arange(height, step=1.0), [height, 1, 1]), [height, width, 1])
    camera = Concat((i .- width * 0.5) / focal, -(j .- height * 0.5) / focal,
                    -ones([height, width, 1]), axis=-1)
    directions = Reshape(camera, [height * width, 3]) * Transpose(c2w[:, 0:3])
    origins = Expand(Reshape(c2w[:, 3:4], [1, 3]), [height * width, 3])
}

layer PositionalEncoding(x: [B..., 3]; frequencies: int) -> (y: [B..., 3 + 6 * frequencies]) {
    """`γ(p) = (p, sin(2^0 p), cos(2^0 p), ..., sin(2^(L-1) p), cos(2^(L-1) p))`."""
    y = x
    for k in 0:frequencies {
        y = Concat(y, sin(x * 2.0^k), cos(x * 2.0^k), axis=-1)
    }
}

layer RadianceField(points: [R, S, 3], view: [R, 3]; depth: int = 8, width: int = 256,
                    skip: int = 4, frequencies: int = 10, view_frequencies: int = 4)
    -> (rgb: [R, S, 3], sigma: [R, S]) {
    """
    NeRF MLP `F_Θ: (x, d) -> (c, σ)`: eight ReLU layers of width 256 on the encoded position
    (re-fed after the fifth), density `σ` from the position only, a 256-d feature that is
    joined with the encoded view direction and a 128-wide layer for the color `c`.
    """
    let V = 3 + 6 * view_frequencies
    position = PositionalEncoding(points; frequencies)
    direction = Expand(Unsqueeze(PositionalEncoding(view, frequencies=view_frequencies), axis=1),
                       [R, S, V])
    h = position
    for index in 0:depth {
        h = ReLU(Linear(h, out=width))
        if index == skip {
            h = Concat(position, h, axis=-1)
        }
    }
    feature = Linear(h, out=256)
    color = ReLU(Linear(Concat(feature, direction, axis=-1), out=width ÷ 2))
    rgb = sigmoid(Linear(color, out=3))
    sigma = Squeeze(Linear(h, out=1), axis=-1)
}

layer VolumeRender(rgb: [R, S, 3], sigma: [R, S], depths: [R, S], directions: [R, 3])
    -> (color: [R, 3], weights: [R, S], depth: [R], opacity: [R]) {
    """
    Quadrature of the volume rendering integral: `α_i = 1 - exp(-relu(σ_i) δ_i)`,
    `T_i = Π_{j<i} (1 - α_j)` (as the exponential of an exclusive sum of logarithms) and
    `w_i = T_i α_i`; color and depth are the `w`-weighted sums, opacity is `Σ w_i`.
    """
    gaps = depths[:, 1:S] - depths[:, 0:S - 1]
    lengths = sqrt(Sum(directions.^2, axes=(1,)))
    deltas = Concat(gaps, full([R, 1], 1e10), axis=1) .* Unsqueeze(lengths, axis=1)
    alpha = 1 .- exp(-ReLU(sigma) .* deltas)
    transmittance = exp(CumSum(log(1 .- alpha .+ 1e-10), axis=1, exclusive=true))
    weights = alpha .* transmittance
    color = Sum(Unsqueeze(weights, axis=2) .* rgb, axes=(1,))
    depth = Sum(weights .* depths, axes=(1,))
    opacity = Sum(weights, axes=(1,))
}

layer SamplePdf(bins: [R, M], weights: [R, M - 1]; samples: int) -> (z: [R, samples]) {
    """
    Hierarchical sampling: inverse transform sampling of the piecewise-constant PDF given by the
    coarse weights at `samples` evenly spaced quantiles (deterministic test-time sampling).
    """
    padded = weights .+ 1e-5
    pdf = padded ./ Sum(padded, axes=(1,), keepdims=true)
    cdf = Concat(zeros([R, 1]), CumSum(pdf, axis=1), axis=1)
    u = Linspace(count=samples)
    positions = Reshape(arange(M), [1, 1, M])
    passed = Unsqueeze(cdf, axis=1) .<= Reshape(u, [1, samples, 1])          # [R, samples, M]
    below = Max(Where(passed, positions, 0), axes=(2,))
    above = min(below .+ 1, M - 1)
    cdf_below = GatherElements(cdf, below, axis=1)
    bins_below = GatherElements(bins, below, axis=1)
    span = GatherElements(cdf, above, axis=1) - cdf_below
    span = Where(span .< 1e-5, ones_like(span), span)
    t = (Unsqueeze(u, axis=0) .- cdf_below) ./ span
    z = bins_below + t .* (GatherElements(bins, above, axis=1) - bins_below)
}

model NeRF(c2w: [3, 4]; height: int = 400, width: int = 400, focal: float = 555.5555155968841,
           near: float = 2.0, far: float = 6.0, coarse: int = 64, fine: int = 64)
    -> (image: [height, width, 3], disparity: [height, width]) {
    """
    NeRF `lego_example` (Blender scene, half resolution): rays of the camera pose, 64 stratified
    depths through the coarse network, 64 more depths from its weights (hierarchical sampling),
    all 128 through the fine network, volume rendering on a white background.
    """
    let R = height * width
    (origins, directions) = CameraRays(c2w; height, width, focal)
    view = L2Normalize(directions; eps=0.0)
    t = Linspace(count=coarse)
    depths = Expand(Unsqueeze(near * (1 .- t) .+ far * t, axis=0), [R, coarse])
    group "Coarse" {
        points = Unsqueeze(origins, axis=1) .+ Unsqueeze(directions, axis=1) .* Unsqueeze(depths, axis=2)
        (rgb, sigma) = RadianceField(points, view)
        (_, weights, _, _) = VolumeRender(rgb, sigma, depths, directions)
    }
    group "Hierarchical sampling" {
        middles = 0.5 * (depths[:, 1:coarse] + depths[:, 0:coarse - 1])
        extra = SamplePdf(middles, weights[:, 1:coarse - 1], samples=fine)
        (all_depths, _) = TopK(Concat(depths, extra, axis=1), k=coarse + fine, largest=false)
    }
    group "Fine" {
        points = Unsqueeze(origins, axis=1) .+ Unsqueeze(directions, axis=1) .* Unsqueeze(all_depths, axis=2)
        (rgb, sigma) = RadianceField(points, view)
        (color, _, depth, opacity) = VolumeRender(rgb, sigma, all_depths, directions)
    }
    image = Reshape(color .+ Unsqueeze(1 .- opacity, axis=1), [height, width, 3])
    disparity = Reshape(1 ./ max(1e-10, depth ./ opacity), [height, width])
}
```

- **Fidelity:** faithful: the official `lego_example` (bmild/nerf, 64 coarse + 64 fine samples,
  white background, `render_path` at test time: deterministic depths, no density noise) from the
  camera pose to the image and disparity. 1,191,688 parameters, equal to the released coarse and
  fine checkpoints (595,844 each). The transmittance is the exponential of an exclusive
  cumulative sum of `log(1 - α + 1e-10)` in place of the official exclusive cumulative product
  (std has no `CumProd`). Rays with zero opacity give a NaN disparity, as in the official code.
  Training (stratified jitter, photometric loss of both networks), NDC rays and the chunking of
  rays are left out.
- **Verification:** the export with the released `lego_example` weights matches the official
  code (TensorFlow 2.20) on four poses at 40x40, 80x80 and 100x100 (focal scaled with the
  resolution): images within 2.6e-4 except one pixel of 1.4e-3 (99th percentile 7.6e-6),
  disparities within 6.6e-4, NaN disparities at the same pixels.
- **Std ops:** `Linear`, `ReLU`, `sigmoid`, `sin`, `cos`, `exp`, `log`, `sqrt`, `CumSum`,
  `L2Normalize`, `TopK`, `GatherElements`, `Where`, `Max`, `Sum`, `min`, `max`, `arange`, `ones`,
  `zeros`, `full`, `ones_like`, `Concat`, `Expand`, `Reshape`, `Squeeze`, `Unsqueeze`, `Transpose`.
- **Local layers:** `Linspace`, `CameraRays`, `PositionalEncoding`, `RadianceField` (the NeRF
  MLP), `VolumeRender`, `SamplePdf` (inverse transform sampling: `Max` over the positions with
  `cdf <= u` replaces `searchsorted`).
- **ONNX:** exports with `sinnd-onnx` (408 nodes, no casts). The whole image is one batch: at
  400x400 the input of the fine network alone takes 26 GB, so verification used smaller
  `height`, `width` and `focal`.

## References

- **Paper:** Ben Mildenhall, Pratul P. Srinivasan, Matthew Tancik, Jonathan T. Barron, Ravi
  Ramamoorthi, Ren Ng, "NeRF: Representing scenes as neural radiance fields for view synthesis",
  ECCV 2020. <https://arxiv.org/abs/2003.08934>
- **Code:** <https://github.com/bmild/nerf> (TensorFlow, MIT; example weights for Lego and Fern).
- **Reference implementation:** nerf-pytorch <https://github.com/yenchenlin/nerf-pytorch> (MIT).
- **Further reading:** Thomas Müller, Alex Evans, Christoph Schied, Alexander Keller, "Instant
  neural graphics primitives with a multiresolution hash encoding", SIGGRAPH 2022,
  <https://arxiv.org/abs/2201.05989>; Jonathan T. Barron et al., "Mip-NeRF: A multiscale
  representation for anti-aliasing neural radiance fields", 2021,
  <https://arxiv.org/abs/2103.13415>; Jonathan T. Barron et al., "Mip-NeRF 360: Unbounded
  anti-aliased neural radiance fields", 2021, <https://arxiv.org/abs/2111.12077>; Ricardo
  Martin-Brualla et al., "NeRF in the wild: Neural radiance fields for unconstrained photo
  collections", 2020, <https://arxiv.org/abs/2008.02268>; Alex Yu et al., "pixelNeRF: Neural
  radiance fields from one or few images", CVPR 2021, <https://arxiv.org/abs/2012.02190>; Sara
  Fridovich-Keil, Alex Yu et al., "Plenoxels: Radiance fields without neural networks", 2021,
  <https://arxiv.org/abs/2112.05131>; Anpei Chen et al., "TensoRF: Tensorial radiance fields", 2022,
  <https://arxiv.org/abs/2203.09517>; Jonathan T. Barron et al., "Zip-NeRF: Anti-aliased grid-based
  neural radiance fields", 2023, <https://arxiv.org/abs/2304.06706>; Bernhard Kerbl, Georgios
  Kopanas, Thomas Leimkühler, George Drettakis, "3D Gaussian splatting for real-time radiance field
  rendering", SIGGRAPH 2023, <https://arxiv.org/abs/2308.04079>.
