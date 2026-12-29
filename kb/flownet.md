---
name: FlowNet
aliases: [FlowNetSimple, FlowNetS, FlowNetCorr, FlowNetC]
authors: [Philipp Fischer, Alexey Dosovitskiy, Eddy Ilg, Philip Häusser, Caner Hazırbaş, et al.]
organization: [University of Freiburg, Technical University of Munich]
published: 2015-04-26
venue: ICCV 2015
field: vision/dense
fields: [vision/video]
tags: [cnn, optical-flow, correlation, encoder-decoder, siamese, synthetic-data]
parameters:
  FlowNetC: 39.2M
  FlowNetS: 38.7M
compute:
  FlowNetC: 53.0 GMACs @ 448x1024
sinnd: faithful
---

# FlowNet

FlowNet was the first convolutional network trained end to end to estimate optical flow, the
per-pixel motion between two images. Its FlowNetC variant compares the feature maps of the two
images with a correlation layer, and both variants run at 5 to 10 image pairs per second on a
GPU. They were trained only on the synthetic Flying Chairs dataset.

## Purpose and applications

Optical flow is a classic dense estimation problem. Until 2015 it was solved by variational
energy minimization and patch matching, which are accurate but take seconds to minutes per frame.
FlowNet showed that a network can learn the matching and the regularization from data, provided
there is enough data. The authors built the Flying Chairs dataset for this. FlowNet is the base
of learned optical flow (FlowNet 2.0, PWC-Net, RAFT), of disparity networks for stereo (DispNet),
and of flow inputs for action recognition, video segmentation and video processing.

## Key innovations

- **End-to-end flow regression**: a convolutional encoder-decoder maps an image pair directly to a
  dense flow field. It is trained with the endpoint error (EPE), with a loss on each prediction
  of the refinement.
- **Correlation layer**: the "multiplicative patch comparison" of two feature maps. For each pixel
  of the first map it takes the scalar product with the second map at every displacement within
  ±d (d = 20, stride 2 at stride-8 features: 441 channels). The layer has no weights; it gives
  the network an explicit matching cost (FlowNetC).
- **Refinement by upconvolution**: each refinement step deconvolves the features, upsamples the
  coarser flow prediction, concatenates both with the skip features of the contracting part and
  predicts a finer flow (stride 64 down to stride 4).
- **Flying Chairs**: 22,872 synthetic image pairs of 3D chair models over Flickr backgrounds,
  moved by random affine transformations, with exact ground-truth flow. Synthetic data enough
  to train a network that generalizes to real images.

## Architecture

FlowNetS (simple) stacks the two images into six channels and feeds them to one generic
network. FlowNetC (correlation) runs the two images through two identical streams that share
weights (conv1 to conv3, kernels 7, 5, 5, stride 2 each). It correlates the two stride-8 maps,
concatenates the correlation (441 channels) with a 1x1 projection of the first map (32
channels) and continues with a common contracting part to stride 64. Every convolution is
followed by a leaky ReLU with slope 0.1. The expanding part has four refinement steps. The
stride-4 flow (scaled by 1/20 during training) is multiplied by 20 and resampled bilinearly to
the input size. Inputs are resampled to a multiple of 64 first, and the flow is rescaled to
match. Reference variant: the released FlowNetC (`model_corr`) at Sintel resolution 436x1024,
which is processed at 448x1024.

| Stage | Operation | Output shape |
|---|---|---|
| Input | two BGR images, mean subtracted, resampled to a multiple of 64 | 2x `[N, 3, 448, 1024]` |
| Siamese streams | conv1 to conv3 with shared weights | 2x `[N, 256, 56, 128]` |
| Correlation | displacements ±20 in steps of 2; plus conv_redir of the first map | `[N, 473, 56, 128]` |
| Contracting part | conv3_1 to conv6_1 | `[N, 1024, 7, 16]` |
| Refinement | four upconvolution steps with skip features, flow6 to flow2 | `[N, 2, 112, 256]` |
| Output | flow x 20, resampled to the input size, (u, v) rescaled | `[N, 2, 436, 1024]` |

## Features

- Input: two RGB frames of any size; the release resamples them to multiples of 64. Output: the
  flow (u, v) in pixels from the first to the second image.
- Real-time on 2015 GPUs: 0.08 s (FlowNetS) and 0.15 s (FlowNetC) per Sintel frame on a GTX Titan.
- The maximum displacement of the correlation (±20 at stride 8, i.e. ±160 pixels) limits the
  matching range of FlowNetC.
- Optional variational refinement (`+v`) from LDOF smooths the flow, at about 1 s per frame.
- Released Caffe models: FlowNetS and FlowNetC trained on Flying Chairs; community PyTorch ports
  (FlowNetPytorch, flownet2-pytorch).

## Compute and data

- **Training data:** Flying Chairs (22,232 training and 640 test pairs of 512x384) with strong
  online augmentation (translation, rotation, scaling, Gaussian noise, brightness, contrast,
  gamma, color). Optional fine-tuning on Sintel (`+ft`, clean and final together).
- **Training cost:** Adam (β1 = 0.9, β2 = 0.999), batches of 8 pairs, learning rate 1e-4,
  halved every 100k iterations after the first 300k. FlowNetC starts at 1e-6 and warms up over
  10k iterations to avoid exploding gradients. Modified Caffe on an NVIDIA GTX Titan.
- **Results:** average endpoint error (pixels). FlowNetC: Flying Chairs test 2.19, Sintel clean
  4.31 (train) / 7.28 (test), Sintel final 5.87 / 8.81, KITTI 2012 train 9.35. FlowNetS: Chairs
  2.71, Sintel final test 8.43. FlowNetS+ft+v: Sintel final test 7.22. EpicFlow, the best
  classical method then: Sintel final test 6.29 at 16 s per frame on a CPU.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| FlowNetS | 2015 | both images stacked into 6 input channels, no correlation | — |
| FlowNet+v, +ft | 2015 | variational refinement of the output; fine-tuning on Sintel | — |
| DispNet / DispNetC | 2016 | 1-D correlation along epipolar lines for stereo disparity | — |
| FlowNet 2.0 | 2016 | FlowNetC and FlowNetS stacked with warping, small-displacement net, fusion | [FlowNet 2.0](flownet-2.md) |
| LiteFlowNet, PWC-Net | 2018 | feature pyramid, warping and cost volume at every level; far smaller | — |

## Lineage

- **Predecessors:** [FCN](fcn.md) (upconvolution, skip connections), [Siamese
  network](siamese-network.md) (shared streams), learned matching costs for stereo (Zbontar and
  LeCun), variational flow (LDOF, EpicFlow).
- **Successors:** [FlowNet 2.0](flownet-2.md), DispNet, LiteFlowNet, PWC-Net, [RAFT](raft.md).

## Strengths and weaknesses

### Strengths

- One forward pass, 0.08 to 0.15 s per frame, versus seconds to minutes for variational methods.
- Learns from synthetic data and generalizes to real images (Sintel, KITTI, Middlebury) without
  hand-designed priors.
- The correlation layer makes matching explicit and lowers the Flying Chairs EPE from 2.71
  (FlowNetS) to 2.19.

### Weaknesses

- Less accurate than classical methods on benchmarks in 2015 (Sintel final test 8.81 vs. 6.29
  for EpicFlow), especially for small displacements and on real data.
- The fixed displacement range of the correlation limits large motions, and FlowNetC overfits
  more than FlowNetS.
- Coarse stride-4 output with bilinear upsampling gives blurry motion boundaries.

## SiNND

```sinnd
import std.nn

layer CaffeResample(x: [N, C, H, W]; height: int, width: int) -> (y: [N, C, height, width]) {
    """
    Caffe `Resample` layer (type LINEAR) of the FlowNet release for upsampling: bilinear with
    clamped borders, sample positions `x_out * fx + fy / 2 - 0.5` and `y_out * fy + fx / 2 - 0.5`
    (the kernel swaps the scale factors in the half-pixel offsets), so it is a `GridSample`.
    """
    let fx = 1.0 * W / width
    let fy = 1.0 * H / height
    let xs = for j in 0:width {
        yield (2 * (j * fx + fy / 2 - 0.5) + 1) / W - 1
    }
    let ys = for i in 0:height {
        yield (2 * (i * fy + fx / 2 - 0.5) + 1) / H - 1
    }
    gx = Expand(Reshape(const(value=xs), [1, width, 1]), [height, width, 1])
    gy = Expand(Reshape(const(value=ys), [height, 1, 1]), [height, width, 1])
    grid = Expand(Reshape(Concat(gx, gy, axis=2), [1, height, width, 2]), [N, height, width, 2])
    y = GridSample(x, grid, mode=:linear, padding=:border)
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

layer Encoder(x: [N, 3, H, W]) -> (conv2: [N, 128, H / 4, W / 4], conv3: [N, 256, H / 8, W / 8]) {
    """Siamese stream: conv1 to conv3, applied to both images with the same weights."""
    conv1 = ConvLeaky(x, out=64, kernel=7, stride=2)
    conv2 = ConvLeaky(conv1, out=128, kernel=5, stride=2)
    conv3 = ConvLeaky(conv2, out=256, kernel=5, stride=2)
}

layer Refine(x: [N, C, H, W], skip: [N, S, 2H, 2W], flow: [N, 2, H, W]; out: int)
    -> (y: [N, S + out + 2, 2H, 2W], flow: [N, 2, 2H, 2W]) {
    """
    Refinement step ("upconvolution"): deconvolve the features, upsample the coarse flow with a
    learned 4x4 deconvolution and concatenate both with the contracting part's skip features;
    the next flow is predicted from the result.
    """
    up = LeakyReLU(ConvTranspose(x; out, kernel=4, stride=2, pad=1), slope=0.1)
    coarse = ConvTranspose(flow, out=2, kernel=4, stride=2, pad=1)
    y = Concat(skip, up, coarse, axis=1)
    flow = Conv(y, out=2, kernel=3, pad=:same)
}

model FlowNetC(img0: [N, 3, height, width], img1: [N, 3, height, width]; height: int = 436,
               width: int = 1024)
    -> (flow: [N, 2, height, width]) {
    """
    FlowNetCorr of the FlowNet release (`model_corr/deploy.tpl.prototxt`): two siamese streams,
    a correlation of their stride-8 features over 21x21 displacements (d = 20, stride 2),
    a contracting part to stride 64 and four refinement steps to a stride-4 flow, scaled by 20
    and resampled to the input size. `img0`, `img1` are BGR images with values 0 to 255;
    `flow` holds the displacement (u, v) in pixels from `img0` to `img1`.
    """
    # the network needs sizes divisible by 64: 436x1024 (Sintel) is resampled to 448x1024
    let h = cdiv(height, 64) * 64
    let w = cdiv(width, 64) * 64
    mean = Reshape(const(value=(0.411451, 0.432060, 0.450141)), [1, 3, 1, 1])
    x0 = CaffeResample(img0 * 0.0039216 .- mean, height=h, width=w)
    x1 = CaffeResample(img1 * 0.0039216 .- mean, height=h, width=w)
    let encoder = Encoder(;)
    (conv2a, conv3a) = encoder(x0)
    (_, conv3b) = encoder(x1)
    corr = LeakyReLU(Correlation(conv3a, conv3b, max_displacement=20, stride=2), slope=0.1)
    redir = ConvLeaky(conv3a, out=32, kernel=1)
    conv3_1 = ConvLeaky(Concat(redir, corr, axis=1), out=256)                # [N, 256, 56, 128]
    conv4_1 = ConvLeaky(ConvLeaky(conv3_1, out=512, stride=2), out=512)           # [N, 512, 28, 64]
    conv5_1 = ConvLeaky(ConvLeaky(conv4_1, out=512, stride=2), out=512)           # [N, 512, 14, 32]
    conv6_1 = ConvLeaky(ConvLeaky(conv5_1, out=1024, stride=2), out=1024)         # [N, 1024, 7, 16]
    flow6 = Conv(conv6_1, out=2, kernel=3, pad=:same)
    (concat5, flow5) = Refine(conv6_1, conv5_1, flow6, out=512)         # [N, 1026, 14, 32]
    (concat4, flow4) = Refine(concat5, conv4_1, flow5, out=256)         # [N, 770, 28, 64]
    (concat3, flow3) = Refine(concat4, conv3_1, flow4, out=128)         # [N, 386, 56, 128]
    (_, flow2) = Refine(concat3, conv2a, flow3, out=64)                 # [N, 2, 112, 256]
    # Resample to the input size, then the diagonal 1x1 convolution rescales u and v
    flow = CaffeResample(flow2 * 20; height, width)
    scale = Reshape(const(value=(1.0 * width / w, 1.0 * height / h)), [1, 2, 1, 1])
    flow = flow .* scale
}
```

- **Fidelity:** faithful: `model_corr/deploy.tpl.prototxt` of the FlowNet release, 39,175,298
  parameters. The released `flownet_official.caffemodel` loaded into the ONNX export gives the
  flow of an own NumPy/PyTorch transcription of the Caffe layers (literal `Correlation` and
  `Resample` kernels) within 7.2e-5 px on the 436x1024 test pair. On that pair (the release's
  `fish-bike.jpg`, content shifted by (8, 4) pixels) the median flow is (8.00, 3.88). The
  Caffe `Resample` layer (LINEAR, no antialiasing when upsampling) swaps the scale factors in
  its half-pixel offsets, so it is written as `GridSample` with a constant grid, not as
  `Resize`. The `Mean` layer scales by 0.0039216 and subtracts the per-channel means. The
  diagonal 1x1 convolution `Convolution6` rescales (u, v) to the original size. Left out: data
  augmentation, the multi-scale training loss, variational refinement and the `.flo` writer.
- **Std ops:** `Conv`, `ConvTranspose`, `LeakyReLU`, `Pad`, `Mean`, `Stack`, `Concat`,
  `GridSample`, `Expand`, `Reshape`, `const`.
- **Local layers:** `CaffeResample`, `Correlation` (441 displacements unrolled by `for`), `ConvLeaky`,
  `Encoder`, `Refine`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime). The correlation
  becomes 441 `Slice`/`Mul`/`ReduceMean` groups, and `GridSample` needs opset 20 (lower opsets
  use its decomposition).

## References

- **Paper:** Philipp Fischer, Alexey Dosovitskiy, Eddy Ilg, Philip Häusser, Caner Hazırbaş,
  Vladimir Golkov, Patrick van der Smagt, Daniel Cremers, Thomas Brox, "FlowNet: learning optical
  flow with convolutional networks", ICCV 2015. <https://arxiv.org/abs/1504.06852>
- **Code:** <https://lmb.informatik.uni-freiburg.de/resources/binaries/flownet/flownet-release-1.0.tar.gz>
  (Caffe, `models/flownet/model_corr`)
- **Reference implementation:** <https://github.com/ClementPinard/FlowNetPytorch> (PyTorch
  FlowNetS/C), <https://github.com/NVIDIA/flownet2-pytorch> (`networks/FlowNetC.py`)
- **Further reading:** Eddy Ilg, Nikolaus Mayer, Tonmoy Saikia, Margret Keuper, Alexey
  Dosovitskiy, Thomas Brox, "FlowNet 2.0: evolution of optical flow estimation with deep
  networks", CVPR 2017, <https://arxiv.org/abs/1612.01925>
