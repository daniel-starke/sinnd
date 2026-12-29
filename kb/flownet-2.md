---
name: FlowNet 2.0
aliases: [FlowNet2, FlowNet2-CSS, FlowNet2-SD]
authors: [Eddy Ilg, Nikolaus Mayer, Tonmoy Saikia, Margret Keuper, Alexey Dosovitskiy, et al.]
organization: [University of Freiburg]
published: 2016-12-06
venue: CVPR 2017
field: vision/dense
fields: [vision/video]
tags: [cnn, optical-flow, correlation, encoder-decoder, warping, stacking, synthetic-data]
parameters:
  FlowNet2: 162.5M
  FlowNet2-CSS: 116.6M
  FlowNet2-SD: 45.4M
license: research only (commercial use requires consent of the authors)
sinnd: faithful
---

# FlowNet 2.0

FlowNet 2.0 stacks several FlowNets: each one warps the second image with the flow estimated so
far and predicts a refined flow. A network for small displacements and a fusion network are
added on top. With these changes and a better schedule of training data it halves the error of
[FlowNet](flownet.md). It was the first learned optical flow method on par with the best
variational methods, at 8 to 140 frames per second depending on the variant.

## Purpose and applications

FlowNet showed that a network can learn optical flow end to end, but it lost to variational
methods on benchmarks, on small displacements and on real-world video. FlowNet 2.0 closes this
gap with the training data, the architecture and a specialization on subpixel motion. The authors
show that the better flow pays off in applications: motion segmentation and action recognition
(two-stream networks) reach the accuracy of classical flow at a fraction of the runtime. FlowNet2
and its PyTorch port became a standard flow extractor for video tasks (frame interpolation, video
inpainting, video super-resolution, action recognition) until PWC-Net and RAFT took over.

## Key innovations

- **Dataset schedules**: the order of training data matters. Training on Flying Chairs first and
  fine-tuning on the more realistic FlyingThings3D works better than either dataset alone or a
  mixture. With the longer schedule, FlowNetC beats FlowNetS, contrary to the original paper.
- **Stacking with warping**: the next network receives both images, the second image warped
  backward with the current flow, the flow itself and the brightness error (norm of the
  difference between the first image and the warped second one). It only has to learn the
  correction. Each network is trained while the earlier ones are kept fixed.
- **Small-displacement network (FlowNet2-SD)**: a FlowNetS without the large stride-2 7x7 and 5x5
  kernels at the input, with 3x3 kernels, a convolution after each strided convolution and
  intermediate convolutions in the expanding part. It is trained on ChairsSDHom, a new Chairs
  variant with small displacements and homogeneous backgrounds.
- **Fusion network**: a small encoder-decoder that merges FlowNet2-CSS and FlowNet2-SD at full
  resolution. It sees the first image, both flows, their magnitudes and both brightness errors.

## Architecture

FlowNet2 has five subnetworks. FlowNetC (as in FlowNet, with leaky ReLUs and a correlation of
21x21 displacements) predicts a stride-4 flow. Its flow is multiplied by 20 and bilinearly
upsampled to the image size. The second image is warped backward with it and the brightness
error is computed. Two FlowNetS follow, each on 12 channels: both images, the warped image, the
flow / 20 and the brightness error. This chain is FlowNet2-CSS. FlowNet2-SD gets only the image
pair. Its flow is scaled by 0.05 instead of 20; this factor comes from training, as the
release's prototxt shows. The fusion network contracts its 11 input channels to stride 4 and
expands back to the full resolution. In the release, inputs are resampled to a multiple of 64,
and the fused flow is resampled to the input size and rescaled. Reference variant: the released
FlowNet2 at Sintel resolution 436x1024, which is processed at 448x1024.

| Stage | Operation | Output shape |
|---|---|---|
| Input | two BGR images, scaled to 0..1, per-channel mean subtracted, resampled to a multiple of 64 | 2x `[N, 3, 448, 1024]` |
| FlowNetC | siamese conv1 to conv3, correlation, contracting to stride 64, refinement | `[N, 2, 112, 256]` |
| Upsample, warp | flow x 20, bilinear to full size; warped image 2, brightness error | `[N, 12, 448, 1024]` |
| FlowNetS | encoder-decoder on the 12 channels | `[N, 2, 112, 256]` |
| Upsample, warp | as above | `[N, 12, 448, 1024]` |
| FlowNetS | second refinement: FlowNet2-CSS flow x 20, nearest to full size | `[N, 2, 448, 1024]` |
| FlowNet2-SD | image pair, 3x3 kernels, stride 64 down to 4; flow x 0.05, nearest to full size | `[N, 2, 448, 1024]` |
| Fusion input | image 1, both flows, both magnitudes, both brightness errors | `[N, 11, 448, 1024]` |
| Fusion | contracts to stride 4, expands to stride 1 | `[N, 2, 448, 1024]` |
| Output | resampled to the input size, (u, v) rescaled | `[N, 2, 436, 1024]` |

## Features

- Input: two RGB frames of any size, resampled internally to multiples of 64. Output: the flow
  (u, v) in pixels from the first to the second image at full resolution.
- A family of trade-offs from one design: FlowNet2-s (thin FlowNetS, 7 ms per frame) to the full
  FlowNet2 (123 ms) on a GTX 1080. Lower-case letters mark networks thinned to 3/8 of the
  channels.
- Fine-tuned checkpoints for Sintel (FlowNet2-ft-sintel) and KITTI (FlowNet2-ft-kitti).
- Released as Caffe models with custom layers (Correlation, FlowWarp, Accum, ChannelNorm,
  Resample); the NVIDIA PyTorch port (flownet2-pytorch) converts the weights and adds CUDA
  kernels for the same layers.

## Compute and data

- **Training data:** Flying Chairs (22k pairs), then FlyingThings3D (22k renderings of ShapeNet
  objects in 3D scenes). FlowNet2-SD and the fine-tuning of FlowNet2-CSS for small
  displacements also use ChairsSDHom, a Chairs variant with small displacements and homogeneous
  backgrounds. The fusion network is trained on top of the fixed FlowNet2-CSS-ft-sd and
  FlowNet2-SD.
- **Training cost:** each network is trained separately in the stack, the earlier ones fixed:
  first the long schedule S_long on Chairs (1.2M iterations, learning rate from 1e-4), then the
  fine-tuning schedule S_fine with smaller learning rates on Things3D. The small-displacement
  fine-tuning uses mini-batches of 8 (2 Things3D, 6 ChairsSDHom samples). Timings are from an
  NVIDIA GTX 1080.
- **Results:** average endpoint error (pixels). FlowNet2: Sintel clean 2.02 (train) / 3.96
  (test), Sintel final 3.14 / 6.02, KITTI 2012 train 4.09, Middlebury 0.35 / 0.52, at 123 ms per
  frame. FlowNet2-ft-sintel: Sintel final test 5.74 (FlowFields 5.81 at 22.8 s on a CPU).
  FlowNet2-ft-kitti: KITTI 2012 test 1.8, KITTI 2015 test Fl-all 11.48%. FlowNet2-CSS: Sintel
  clean train 2.10 at 69 ms; original FlowNetC: 4.31.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| FlowNet2-C, FlowNet2-S | 2016 | single FlowNetC or FlowNetS trained with the Chairs-Things3D schedule | [FlowNet](flownet.md) |
| FlowNet2-CS, FlowNet2-CSS | 2016 | stacks of FlowNetC and one or two FlowNetS with warping; no SD and fusion | — |
| FlowNet2-s, -ss, -cs, -css | 2016 | the same stacks with channels thinned to 3/8; 7 to 31 ms per frame | — |
| FlowNet2-CSS-ft-sd | 2016 | FlowNet2-CSS fine-tuned on Things3D and ChairsSDHom; the CSS part of FlowNet2 | — |
| FlowNet2-ft-sintel, -ft-kitti | 2016 | FlowNet2 fine-tuned on Sintel or on KITTI 2012 and 2015 | — |
| LiteFlowNet, PWC-Net | 2018 | warping and cost volumes inside one pyramid network instead of stacked networks; far smaller | — |

## Lineage

- **Predecessors:** [FlowNet](flownet.md), DispNet and the FlyingThings3D dataset (Mayer et
  al.), coarse-to-fine warping of variational flow (Brox et al.).
- **Successors:** LiteFlowNet, PWC-Net, IRR-PWC, [RAFT](raft.md) (iterative refinement with one
  shared update operator instead of stacked networks).

## Strengths and weaknesses

### Strengths

- On par with the best variational methods of 2016 (Sintel final test 6.02 vs. 5.81 for
  FlowFields) at 123 ms instead of 23 s per frame; FlowNet2-CSS halves the error of FlowNetC.
- Crisp motion boundaries and small displacements through the full-resolution fusion network.
- Size and speed scale with the depth and width of the stack, from 140 down to 8 frames per
  second.

### Weaknesses

- Large: 162.5M parameters and five subnetworks, each trained separately in a long schedule.
- Every stage is limited by the ±20 correlation range at stride 8 of FlowNetC, and warping
  inherits the errors of the earlier stages at occlusions.
- Superseded by PWC-Net and RAFT, which put warping or iterative refinement inside one much
  smaller network.

## SiNND

```sinnd
import std.nn

layer ResampleAxis(x: [N, C, H, W]; axis: int, out: int, other_in: int, other_out: int,
                   antialias: bool) -> (y) {
    """
    One axis of the Caffe `Resample` layer (type LINEAR): output `o` reads input position
    `o * f + g / 2 - 0.5` with the scale `f` of this axis and `g` of the other axis (the kernel
    swaps them), weights the inputs with a triangle (stretched by `f` when antialiasing) and
    normalizes the weights inside the image.
    """
    let size_in = ifelse(axis == 2, H, W)
    let f = 1.0 * size_in / out
    let g = 1.0 * other_in / other_out
    let a = ifelse(antialias, 1 / f, 1.0)
    let reach = ifelse(antialias && size_in > out, cdiv(size_in, out), 1)
    let taps = 2 * reach
    let first = for o in 0:out {
        let num = 2 * o * size_in * other_out + other_in * out - out * other_out
        yield num ÷ (2 * out * other_out) - reach + 1
    }
    let indices = for o in 0:out {
        let row = for t in 0:taps {
            yield min(max(first[o] + t, 0), size_in - 1)
        }
        yield row
    }
    let weights = for o in 0:out {
        let pos = o * f + g / 2 - 0.5
        let raw = for t in 0:taps {
            let p = first[o] + t
            yield ifelse(p >= 0 && p < size_in, max(0.0, 1 - a * abs(pos - p)), 0.0)
        }
        let total = sum(raw)
        let row = for t in 0:taps {
            yield raw[t] / total
        }
        yield row
    }
    picked = Gather(x, const(value=indices); axis)
    if axis == 2 {
        y = Sum(picked .* Reshape(const(value=weights), [out, taps, 1]), axes=(3,))
    } else {
        y = Sum(picked .* const(value=weights), axes=(4,))
    }
}

layer CaffeResample(x: [N, C, H, W]; height: int, width: int, antialias: bool = true)
    -> (y: [N, C, height, width]) {
    """
    Caffe `Resample` layer (type LINEAR) of the FlowNet 2.0 release: separable, antialiased
    (triangle stretched to the scale) only when one of the axes is downsampled.
    """
    let down = antialias && (H > height || W > width)
    rows = ResampleAxis(x, axis=2, out=height, other_in=W, other_out=width, antialias=down)
    y = ResampleAxis(rows, axis=3, out=width, other_in=H, other_out=height, antialias=down)
}

layer FlowWarp(x: [N, C, H, W], flow: [N, 2, H, W]) -> (y: [N, C, H, W]) {
    """
    Caffe `FlowWarp`: samples `x` bilinearly at `(i, j) + flow`; zero where the position lies
    outside the image, the last row and column repeated within the last pixel.
    """
    let xs = for j in 0:W {
        yield 1.0 * j
    }
    let ys = for i in 0:H {
        yield 1.0 * i
    }
    px = flow[:, 0, :, :] .+ Reshape(const(value=xs), [1, 1, W])
    py = flow[:, 1, :, :] .+ Reshape(const(value=ys), [1, H, 1])
    inside = (px .>= 0.0) .& (px .< 1.0 * W) .& (py .>= 0.0) .& (py .< 1.0 * H)
    grid = Stack(px * (2.0 / (W - 1)) .- 1.0, py * (2.0 / (H - 1)) .- 1.0, axis=3)
    warped = GridSample(x, grid, mode=:linear, padding=:border, align_corners=true)
    y = Where(Reshape(inside, [N, 1, H, W]), warped, const(value=0.0))
}

layer ChannelNorm(x: [N, C, H, W]) -> (y: [N, 1, H, W]) {
    """Euclidean norm over the channels (Caffe `ChannelNorm`)."""
    y = Reshape(sqrt(Sum(x .* x, axes=(1,))), [N, 1, H, W])
}

layer Correlation(a: [N, C, H, W], b: [N, C, H, W]; max_displacement: int, stride: int)
    -> (y) {
    """
    Correlation layer with kernel size 1: the mean over channels of `a` times `b` displaced by
    `(dx, dy)` for all displacements up to `max_displacement` in steps of `stride`, zero outside
    `b`; channel `iy * g + ix` holds the displacement `(ix, iy) * stride - max_displacement`.
    """
    let d = max_displacement
    let g = 2 * (d ÷ stride) + 1
    padded = Pad(b, pads=(0, 0, d, d, 0, 0, d, d))
    maps = for i in 0:g * g {
        let dy = (i ÷ g) * stride
        let dx = (i % g) * stride
        yield Mean(a .* padded[:, :, dy:dy + H, dx:dx + W], axes=(1,))
    }
    y = Stack(maps..., axis=1)
}

layer ConvLeaky(x: [N, C, H, W]; out: int, kernel: int = 3, stride: int = 1) -> (y) {
    """Convolution with "same" padding and leaky ReLU (slope 0.1)."""
    y = LeakyReLU(Conv(x; out, kernel, stride, pad=(kernel - 1) ÷ 2), slope=0.1)
}

layer Refine(x: [N, C, H, W], skip: [N, S, 2H, 2W], flow: [N, 2, H, W]; out: int,
             inter: bool = false)
    -> (y: [N, S + out + 2, 2H, 2W], flow: [N, 2, 2H, 2W]) {
    """
    Refinement step: deconvolve the features, upsample the coarse flow with a learned 4x4
    deconvolution and concatenate both with the skip features; the next flow is predicted from
    the result, in FlowNet2-SD and the fusion network through an intermediate convolution
    (`interconv`, no activation).
    """
    up = LeakyReLU(ConvTranspose(x; out, kernel=4, stride=2, pad=1), slope=0.1)
    coarse = ConvTranspose(flow, out=2, kernel=4, stride=2, pad=1)
    y = Concat(skip, up, coarse, axis=1)
    if inter {
        flow = Conv(Conv(y; out, kernel=3, pad=:same), out=2, kernel=3, pad=:same)
    } else {
        flow = Conv(y, out=2, kernel=3, pad=:same)
    }
}

layer Decoder(conv3: [N, C, H, W], conv2: [N, 128, 2H, 2W]) -> (flow: [N, 2, 2H, 2W]) {
    """
    Common part of FlowNetC and FlowNetS from conv3_1 on: contracting to stride 64, then four
    refinement steps to the stride-4 flow `predict_flow2`.
    """
    conv3_1 = ConvLeaky(conv3, out=256)
    conv4_1 = ConvLeaky(ConvLeaky(conv3_1, out=512, stride=2), out=512)
    conv5_1 = ConvLeaky(ConvLeaky(conv4_1, out=512, stride=2), out=512)
    conv6_1 = ConvLeaky(ConvLeaky(conv5_1, out=1024, stride=2), out=1024)
    flow6 = Conv(conv6_1, out=2, kernel=3, pad=:same)
    (concat5, flow5) = Refine(conv6_1, conv5_1, flow6, out=512)
    (concat4, flow4) = Refine(concat5, conv4_1, flow5, out=256)
    (concat3, flow3) = Refine(concat4, conv3_1, flow4, out=128)
    (_, flow) = Refine(concat3, conv2, flow3, out=64)
}

layer FlowNetC(x0: [N, 3, H, W], x1: [N, 3, H, W]) -> (flow: [N, 2, H / 4, W / 4]) {
    """FlowNetC: siamese conv1 to conv3, correlation (d = 20, stride 2) and conv_redir."""
    let conv1 = ConvLeaky(; out=64, kernel=7, stride=2)
    let conv2 = ConvLeaky(; out=128, kernel=5, stride=2)
    let conv3 = ConvLeaky(; out=256, kernel=5, stride=2)
    conv2a = conv2(conv1(x0))
    conv3a = conv3(conv2a)
    conv3b = conv3(conv2(conv1(x1)))
    corr = LeakyReLU(Correlation(conv3a, conv3b, max_displacement=20, stride=2), slope=0.1)
    redir = ConvLeaky(conv3a, out=32, kernel=1)
    flow = Decoder(Concat(redir, corr, axis=1), conv2a)
}

layer FlowNetS(x: [N, 12, H, W]) -> (flow: [N, 2, H / 4, W / 4]) {
    """FlowNetS on both images, the warped second image, the flow / 20 and the brightness error."""
    conv2 = ConvLeaky(ConvLeaky(x, out=64, kernel=7, stride=2), out=128, kernel=5, stride=2)
    flow = Decoder(ConvLeaky(conv2, out=256, kernel=5, stride=2), conv2)
}

layer FlowNetSD(x: [N, 6, H, W]) -> (flow: [N, 2, H / 4, W / 4]) {
    """
    FlowNet2-SD for small displacements: 3x3 kernels, stride 1 in conv0, a convolution after
    every strided one and an `interconv` in every refinement step.
    """
    conv1_1 = ConvLeaky(ConvLeaky(ConvLeaky(x, out=64), out=64, stride=2), out=128)
    conv2_1 = ConvLeaky(ConvLeaky(conv1_1, out=128, stride=2), out=128)
    conv3_1 = ConvLeaky(ConvLeaky(conv2_1, out=256, stride=2), out=256)
    conv4_1 = ConvLeaky(ConvLeaky(conv3_1, out=512, stride=2), out=512)
    conv5_1 = ConvLeaky(ConvLeaky(conv4_1, out=512, stride=2), out=512)
    conv6_1 = ConvLeaky(ConvLeaky(conv5_1, out=1024, stride=2), out=1024)
    flow6 = Conv(conv6_1, out=2, kernel=3, pad=:same)
    (concat5, flow5) = Refine(conv6_1, conv5_1, flow6, out=512, inter=true)
    (concat4, flow4) = Refine(concat5, conv4_1, flow5, out=256, inter=true)
    (concat3, flow3) = Refine(concat4, conv3_1, flow4, out=128, inter=true)
    (_, flow) = Refine(concat3, conv2_1, flow3, out=64, inter=true)
}

layer FlowNetFusion(x: [N, 11, H, W]) -> (flow: [N, 2, H, W]) {
    """Fusion network: contracts to stride 4 only and expands back to full resolution."""
    conv0 = ConvLeaky(x, out=64)
    conv1_1 = ConvLeaky(ConvLeaky(conv0, out=64, stride=2), out=128)
    conv2_1 = ConvLeaky(ConvLeaky(conv1_1, out=128, stride=2), out=128)
    flow2 = Conv(conv2_1, out=2, kernel=3, pad=:same)
    (concat1, flow1) = Refine(conv2_1, conv1_1, flow2, out=32, inter=true)
    (_, flow) = Refine(concat1, conv0, flow1, out=16, inter=true)
}

layer BrightnessError(x0: [N, 3, H, W], x1: [N, 3, H, W], flow: [N, 2, H, W])
    -> (warped: [N, 3, H, W], error: [N, 1, H, W]) {
    """The second image warped back with `flow` and its per-pixel distance to the first."""
    warped = FlowWarp(x1, flow)
    error = ChannelNorm(x0 - warped)
}

model FlowNet2(img0: [N, 3, height, width], img1: [N, 3, height, width]; height: int = 436,
               width: int = 1024)
    -> (flow: [N, 2, height, width]) {
    """
    FlowNet2 of the FlowNet 2.0 release (`FlowNet2_deploy.prototxt.template`): FlowNetC and two
    FlowNetS stacked with warping (FlowNet2-CSS), FlowNet2-SD for small displacements and the
    fusion network. `img0`, `img1` are BGR images with values 0 to 255; `flow` holds the
    displacement (u, v) in pixels from `img0` to `img1`.
    """
    # the networks need sizes divisible by 64: 436x1024 (Sintel) is resampled to 448x1024
    let h = cdiv(height, 64) * 64
    let w = cdiv(width, 64) * 64
    # per-channel means of the training images, one per input (DataAugmentation layers)
    mean0 = Reshape(const(value=(0.37815553, 0.39473096, 0.4008415)), [1, 3, 1, 1])
    mean1 = Reshape(const(value=(0.3784785, 0.39482617, 0.40066648)), [1, 3, 1, 1])
    x0 = CaffeResample(img0 * 0.00392156862745098 .- mean0, height=h, width=w)
    x1 = CaffeResample(img1 * 0.00392156862745098 .- mean1, height=h, width=w)
    # FlowNet2-CSS: each stage sees both images, the warped second image, the flow / 20 and
    # the brightness error of the previous stage; Accum layers upsample bilinearly (corners)
    flow_c = Resize(FlowNetC(x0, x1) * 20, size=(h, w), mode=:linear, coordinates=:align_corners)
    (warped_c, error_c) = BrightnessError(x0, x1, flow_c)
    flow_cs = FlowNetS(Concat(x0, x1, warped_c, flow_c * 0.05, error_c, axis=1))
    flow_cs = Resize(flow_cs * 20, size=(h, w), mode=:linear, coordinates=:align_corners)
    (warped_cs, error_cs) = BrightnessError(x0, x1, flow_cs)
    flow_css = FlowNetS(Concat(x0, x1, warped_cs, flow_cs * 0.05, error_cs, axis=1))
    flow_css = Resize(flow_css * 20, scale=(4, 4), mode=:nearest)
    # FlowNet2-SD on the image pair; its flow is scaled by 0.05, not 20
    flow_sd = Resize(FlowNetSD(Concat(x0, x1, axis=1)) * 0.05, scale=(4, 4), mode=:nearest)
    (_, error_sd) = BrightnessError(x0, x1, flow_sd)
    (_, error_css) = BrightnessError(x0, x1, flow_css)
    fusion_in = Concat(x0, flow_sd, flow_css, ChannelNorm(flow_sd), ChannelNorm(flow_css), error_sd,
                       error_css, axis=1)                               # [N, 11, 448, 1024]
    fused = FlowNetFusion(fusion_in)
    # resample to the input size, then the diagonal 1x1 convolution rescales u and v
    flow = CaffeResample(fused; height, width)
    scale = Reshape(const(value=(1.0 * width / w, 1.0 * height / h)), [1, 2, 1, 1])
    flow = flow .* scale
}
```

- **Fidelity:** faithful: `FlowNet2/FlowNet2_deploy.prototxt.template` of the FlowNet 2.0 release
  (`flownet2-models.tar.gz`), 162,518,850 parameters (the caffemodel holds three more scalars:
  iteration counters of training-only augmentation layers). The released
  `FlowNet2_weights.caffemodel.h5` loaded into the ONNX export gives the flow of an own
  NumPy/PyTorch transcription of the Caffe layers (literal `Correlation`, `FlowWarp`, `Accum`,
  `ChannelNorm` and `Resample` kernels) within 1.1e-4 px on a 436x1024 pair and within 1.6e-3 px
  on a 384x512 Flying Chairs pair. On the 436x1024 pair (the FlowNet release's `fish-bike.jpg`,
  content shifted by (8, 4) pixels) the median flow is (7.90, 4.02). Caffe `Resample` (LINEAR,
  antialiased when downsampling) is written exactly as two separable `Gather` and weighted
  sums with constant taps. Like in FlowNet, the kernel swaps the scale factors in its half-pixel
  offsets, and the output resampling from 448 to 436 rows uses a triangle filter widened by
  448/436. `Accum` is bilinear `Resize` with aligned corners, and the NEAREST `Resample` by 4
  is `Resize` with `:nearest`. The `DataAugmentation` layers only subtract their stored
  per-channel means, which differ slightly between the two images. Left out: data augmentation,
  the multi-scale training losses and the `.flo` writer.
- **Std ops:** `Conv`, `ConvTranspose`, `LeakyReLU`, `Pad`, `Mean`, `Sum`, `sqrt`, `Stack`,
  `Concat`, `Gather`, `GridSample`, `Resize`, `Where`, comparisons and `.&`, `Reshape`, `const`.
- **Local layers:** `ResampleAxis`, `CaffeResample`, `FlowWarp` (`GridSample` with aligned
  corners and border padding, zero outside the image as in Caffe), `ChannelNorm`, `Correlation`
  (441 displacements unrolled by `for`), `ConvLeaky`, `Refine`, `Decoder`, `FlowNetC`, `FlowNetS`,
  `FlowNetSD`, `FlowNetFusion`, `BrightnessError`.
- **ONNX:** exports with `sinnd-onnx` (3,082 nodes, runs in onnxruntime with the released
  weights). `GridSample` needs opset 20 (lower opsets use its decomposition).

## References

- **Paper:** Eddy Ilg, Nikolaus Mayer, Tonmoy Saikia, Margret Keuper, Alexey Dosovitskiy, Thomas
  Brox, "FlowNet 2.0: evolution of optical flow estimation with deep networks", CVPR 2017.
  <https://arxiv.org/abs/1612.01925>
- **Code:** <https://github.com/lmb-freiburg/flownet2> (Caffe; models from
  `models/download-models.sh`)
- **Reference implementation:** <https://github.com/NVIDIA/flownet2-pytorch> (`models.py`,
  `networks/FlowNetSD.py`, `networks/FlowNetFusion.py`)
- **Further reading:** Nikolaus Mayer et al., "A large dataset to train convolutional networks
  for disparity, optical flow, and scene flow estimation" (FlyingThings3D, DispNet), CVPR 2016,
  <https://arxiv.org/abs/1512.02134>
