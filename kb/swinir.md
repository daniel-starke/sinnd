---
name: SwinIR
aliases: [SwinIR-M, SwinIR-S, SwinIR-L]
authors: [Jingyun Liang, Jiezhang Cao, Guolei Sun, Kai Zhang, Luc Van Gool, et al.]
organization: [ETH Zurich, KU Leuven]
published: 2021-08-23
venue: ICCV 2021 Workshops
field: vision/restoration
tags: [transformer, swin, window-attention, super-resolution, denoising, jpeg-artifact-removal, gan, image-to-image]
parameters:
  SwinIR-M classical x4: 11.9M
  SwinIR-M real-world x4: 11.7M
  SwinIR-S lightweight x4: 0.93M
  SwinIR-L real-world x4: 28.0M
  SwinIR-M color denoising: 11.5M
compute:
  SwinIR-M real-world x4: 56.0 GMACs @ 64² input (256² output)
  SwinIR-M classical x4: 53.6 GMACs @ 64² input
  SwinIR-S lightweight x4: 49.6 GMACs @ 1280x720 output (paper)
license: Apache-2.0
sinnd: faithful
---

# SwinIR

An image restoration network built from residual groups of Swin Transformer layers: shifted-window
self-attention on the full-resolution feature map between a shallow convolution and a task-specific
reconstruction head. One architecture covers super-resolution (classical, lightweight and
real-world), denoising and JPEG artifact removal, and outperformed the CNNs of its time with fewer
parameters.

## Purpose and applications

Built to bring transformers to low-level vision without the huge models and pre-training of the
earlier IPT: local window attention keeps the cost linear in the image size, so SwinIR runs on
whole images of any size. Used for bicubic and real-world 4x upscaling of photos, denoising and
JPEG artifact reduction, as a baseline of restoration benchmarks and as the backbone of later
restoration and super-resolution transformers.

## Key innovations

- **Residual Swin Transformer block (RSTB)**: several Swin Transformer layers followed by a 3x3
  convolution inside a residual connection; the convolution adds translation equivariance and the
  residuals connect every block to the reconstruction module.
- **Shallow, deep, reconstruction split**: one 3x3 convolution gives low-frequency features, the
  RSTB stack (with a final convolution) the high-frequency ones; a long skip adds both before the
  reconstruction head, which is a pixel-shuffle upsampler for super-resolution or a single
  convolution with a global image residual for denoising and JPEG artifact reduction.
- **Window attention without downsampling**: all layers work at the input resolution (patch size
  1), with relative position bias and alternating shifted windows (window 8, 7 for JPEG to avoid
  aligning with the 8x8 JPEG blocks); any image whose sides are multiples of the window size fits.

## Architecture

Reference variant: real-world SwinIR-M x4 (`003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN`). The RGB
input in [0, 1] minus the DIV2K mean passes a 3x3 convolution with 180 channels. Every pixel is one
token: after a LayerNorm (patch embedding), six RSTBs of six Swin Transformer layers each (six
heads, window 8x8, shift 4 in every second layer, MLP ratio 2) and a final LayerNorm and 3x3
convolution give the deep features, added to the shallow ones. The real-world model reconstructs
with a 3x3 convolution to 64 channels and LeakyReLU, two steps of nearest x2 upsampling with a 3x3
convolution and LeakyReLU 0.2 (fewer artifacts than pixel shuffle), one more convolution and a 3x3
output convolution; the mean is added back. Classical SR replaces the upsampler by convolution and
pixel shuffle steps, lightweight SR by one convolution and one pixel shuffle.

| Stage | Operation | Output shape |
|---|---|---|
| Input | RGB image minus mean, sides multiples of 8 | `[N, 3, H, W]` |
| Shallow features | Conv 3x3, 180 | `[N, 180, H, W]` |
| Tokens | One token per pixel, LayerNorm | `[N, H, W, 180]` |
| Deep features | 6 RSTB (6 Swin layers, window 8, 6 heads, conv 3x3), LayerNorm, Conv 3x3, + shallow | `[N, 180, H, W]` |
| Reconstruction | Conv 3x3, 64; 2x (nearest x2, Conv 3x3, LeakyReLU); Conv 3x3; Conv 3x3, 3; + mean | `[N, 3, 4H, 4W]` |

## Features

- Fully convolutional over windows: any input size; the official test script mirrors the image to
  the next multiple of the window size, crops the output and can split large images into tiles.
- Released models: classical SR x2/x3/x4/x8 trained on DIV2K (48x48 patches) or DIV2K+Flickr2K
  (64x64), lightweight SR x2/x3/x4, real-world SR x4 (SwinIR-M and the larger SwinIR-L, both GAN),
  grayscale and color denoising (noise 15, 25, 50), grayscale and color JPEG artifact reduction
  (quality 10 to 40).
- Training code in KAIR; also in BasicSR and a PlayTorch mobile demo of the real-world model.

## Compute and data

- **Training data:** classical and lightweight SR: DIV2K (800 images) or DIV2K + Flickr2K
  (2,650 images); real-world SwinIR-M: DIV2K + Flickr2K + OST (10,324 images) with the BSRGAN
  degradation model; SwinIR-L adds WED, FFHQ faces, Manga109 and SCUT-CTW1500 text images.
- **Training cost:** classical SR x4 on DIV2K: 1.8 days on eight RTX 2080 Ti, batch 32, 500k
  iterations (RCAN 1.6 days). Losses: L1 for classical and lightweight SR, Charbonnier for
  denoising and JPEG, L1 + perceptual + GAN for real-world SR (KAIR option file: VGG layers weighted
  0.1, 0.1, 1, 1, 1, U-Net discriminator with weight 0.1, learning rate 1e-4, 64x64 LR patches).
- **Results:** classical SwinIR-M x4 (DIV2K + Flickr2K): Set5 32.92 dB, Urban100 27.45 dB,
  Manga109 32.03 dB PSNR (RRDB 32.73, 27.03, 31.66); lightweight x4: Set5 32.44 dB with 897K
  parameters. Real-world SR is compared only visually (with ESRGAN, RealSR, BSRGAN, Real-ESRGAN).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| SwinIR-M classical SR | 2021 | Upsampler conv 3x3 + LeakyReLU, then per factor 2 a conv to 4x channels and pixel shuffle (x3: one step to 9x), output conv; L1 on bicubic data | — |
| SwinIR-S lightweight SR | 2021 | 4 RSTBs, 60 channels, one conv to `3·scale²` channels and pixel shuffle | — |
| SwinIR-L real-world SR | 2021 | 9 RSTBs, 240 channels, 8 heads, RSTB convolution replaced by three convolutions (3x3, 1x1, 3x3 with 60 channels), more training data | — |
| SwinIR denoising / JPEG | 2021 | No upsampling: output conv plus the input image (global residual); window 7 for JPEG; grayscale models with one channel | — |
| Swin2SR | 2022 | Swin Transformer V2 layers (scaled cosine attention, log-spaced continuous position bias, post-norm) for compressed-image SR | — |
| HAT | 2022 | Channel attention next to window attention and overlapping cross-attention blocks | — |
| [Restormer](restormer.md) | 2021 | Transposed (channel) attention in a U-Net instead of spatial windows | [Restormer](restormer.md) |

## Lineage

- **Predecessors:** [Swin Transformer](swin-transformer.md) (window attention, relative position
  bias), [SRCNN](srcnn.md), EDSR and RCAN (residual SR CNNs), [ESRGAN](esrgan.md) and BSRGAN
  (real-world degradations, GAN training), IPT (first restoration transformer).
- **Successors:** Swin2SR, HAT, [Restormer](restormer.md) and other restoration transformers,
  diffusion-based super-resolution.

## Strengths and weaknesses

### Strengths

- Better PSNR than CNNs of comparable size (11.9M vs RCAN's 15.6M at x4) on all SR, denoising and
  JPEG benchmarks of the paper, and faster convergence in training.
- One architecture and code base for six restoration tasks; arbitrary image sizes.

### Weaknesses

- Attention at full resolution is slow and memory hungry: 0.54 s vs RCAN's 0.18 s for a 256x256 LR
  image at x4, with 1.7 times the test memory; large images need tiling.
- The receptive field grows only through window shifts; per-window attention and the mirror padding
  to multiples of the window size add boundary effects.

## SiNND

```sinnd
import std.nn

layer WindowAttention(x: [N, G, T, D], index: [T, T], mask = nothing; heads: int, window: int)
    -> (y: [N, G, T, D]) {
    """
    Multi-head self-attention inside each of the `G` windows of `T` tokens with a relative
    position bias `B` (MSA of the Swin Transformer); `mask` separates the shifted sub-windows.
    """
    let d = D / heads
    param table: [(2window - 1)^2, heads]
    "Relative position bias table, indexed by the relative position of two tokens."
    qkv = Rearrange(Linear(x, out=3D), [N, G, T, (K, heads, d)], [K, N, G, heads, T, d])
    scores = qkv[0] * (1 / sqrt(d)) * qkv[1]' .+ Rearrange(Gather(table, index), [T, Tk, heads],
                                                           [heads, T, Tk])
    if !isnothing(mask) {
        scores = scores .+ Unsqueeze(mask, axis=1)                     # [G, 1, T, T]
    }
    a = Softmax(scores) * qkv[2]                                       # [N, G, heads, T, d]
    y = Linear(Rearrange(a, [N, G, heads, T, d], [N, G, T, (heads, d)]), out=D)
}

layer CyclicShift(x: [N, H, W, C]; shift: int) -> (y: [N, H, W, C]) {
    """Rolls the map by `shift` along height and width, like `torch.roll`."""
    let kh = ifelse(shift < 0, -shift, H - shift)
    let kw = ifelse(shift < 0, -shift, W - shift)
    y = Concat(x[:, kh:end], x[:, 0:kh], axis=1)
    y = Concat(y[:, :, kw:end], y[:, :, 0:kw], axis=2)
}

layer ShiftMask(x: [N, H, W, C]; window: int, shift: int) -> (mask: [H * W / window^2, T, T]) {
    """
    Attention mask of the shifted windows: tokens of different regions of the rolled map (the
    windows that wrap around) get -100, so they do not attend to each other.
    """
    let T = window^2
    rows = Where(GreaterEqual(arange(H), H - window), 1, 0) + Where(GreaterEqual(arange(H), H - shift), 1, 0)
    cols = Where(GreaterEqual(arange(W), W - window), 1, 0) + Where(GreaterEqual(arange(W), W - shift), 1, 0)
    region = Unsqueeze(rows, axis=1) * 3 .+ Unsqueeze(cols, axis=0)   # [H, W]
    let (M1, M2) = (window, window)
    region = Rearrange(region, [(Gh, M1), (Gw, M2)], [(Gh, Gw), (M1, M2)])
    mask = Where(Equal(Unsqueeze(region, axis=2), Unsqueeze(region, axis=1)), 0.0, -100.0)
}

layer SwinBlock(x: [N, H, W, C], index: [T, T]; heads: int, window: int, shift: int,
                mlp_ratio: int)
    -> (y: [N, H, W, C]) {
    """W-MSA (`shift` 0) or SW-MSA on the windows of the map, then the MLP, both pre-norm."""
    let G = H * W / window^2
    h = LayerNorm(x)
    if shift > 0 {
        h = CyclicShift(h, shift=-shift)
    }
    let (M1, M2) = (window, window)
    windows = Rearrange(h, [N, (Gh, M1), (Gw, M2), C], [N, (Gh, Gw), (M1, M2), C])
    if shift > 0 {
        a = WindowAttention(windows, index, ShiftMask(x; window, shift); heads, window)
    } else {
        a = WindowAttention(windows, index; heads, window)
    }
    a = Rearrange(a, [N, (Gh, Gw), (M1, M2), C], [N, (Gh, M1), (Gw, M2), C])
    if shift > 0 {
        a = CyclicShift(a; shift)
    }
    x = x + a
    y = x + MLP(LayerNorm(x), hidden=mlp_ratio * C)
}

layer RSTB(x: [N, H, W, C], index: [T, T]; depth: int, heads: int, window: int,
           mlp_ratio: int)
    -> (y: [N, H, W, C]) {
    """
    Residual Swin Transformer block: `depth` Swin Transformer layers with alternating window
    shifts and a 3x3 convolution, inside a residual connection.
    """
    h = x
    for i in 0:depth {
        h = SwinBlock(h, index; heads, window, shift=ifelse(i % 2 == 1, window ÷ 2, 0), mlp_ratio)
    }
    h = Conv(Rearrange(h, [N, H, W, C], [N, C, H, W]), out=C, kernel=3, pad=:same)
    y = Rearrange(h, [N, C, H, W], [N, H, W, C]) + x
}

model SwinIR(lr: [N, 3, H, W]; dim: int = 180, blocks: int = 6, depth: int = 6, heads: int = 6,
             window: int = 8, mlp_ratio: int = 2, scale: int = 4)
    -> (sr: [N, 3, scale * H, scale * W]) {
    """
    SwinIR-M for real-world super-resolution (nearest+conv upsampler), RGB in [0, 1].

    Image sides must be multiples of `window`; the official test script mirrors the image to the
    next multiple and crops the output.
    """
    assert scale == 2 || scale == 4, "the nearest+conv upsampler supports scale 2 and 4"
    # relative position of token i to token j inside a window, as an index into the bias table
    let index = for i in 0:window^2 {
        let row = for j in 0:window^2 {
            let dy = i ÷ window - j ÷ window + window - 1
            let dx = i % window - j % window + window - 1
            yield dy * (2window - 1) + dx
        }
        yield row
    }
    relative = const(index)                                            # [64, 64]
    mean = Reshape(const((0.4488, 0.4371, 0.4040)), [1, 3, 1, 1])
    shallow = Conv(lr - mean, out=dim, kernel=3, pad=:same)                # [N, 180, H, W]
    group "Deep feature extraction" {
        x = LayerNorm(Rearrange(shallow, [N, dim, H, W], [N, H, W, dim]))   # patch embedding
        for i in 0:blocks {
            x = RSTB(x, relative; depth, heads, window, mlp_ratio)
        }
        x = Rearrange(LayerNorm(x), [N, H, W, dim], [N, dim, H, W])
        deep = Conv(x, out=dim, kernel=3, pad=:same) + shallow
    }
    group "Reconstruction" {
        f = LeakyReLU(Conv(deep, out=64, kernel=3, pad=:same))
        f = Resize(f, scale=(2, 2), mode=:nearest)
        f = LeakyReLU(Conv(f, out=64, kernel=3, pad=:same), slope=0.2)
        if scale == 4 {
            f = Resize(f, scale=(2, 2), mode=:nearest)
            f = LeakyReLU(Conv(f, out=64, kernel=3, pad=:same), slope=0.2)
        }
        f = LeakyReLU(Conv(f, out=64, kernel=3, pad=:same), slope=0.2)
        sr = Conv(f, out=3, kernel=3, pad=:same) + mean
    }
}
```

- **Fidelity:** faithful: the real-world SwinIR-M x4 of `network_swinir.py` (`upsampler =
  'nearest+conv'`, `resi_connection = '1conv'`); 11,715,559 parameters as in the released
  checkpoint (the relative position indices and attention masks are buffers, computed in the
  block). The released `003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN` weights in the export match
  the official model within 1e-5 on a mirror-padded crop of the sample image `ETH_LR.png` and on
  random input. The input sides must be multiples of `window`: the mirror padding and cropping of
  the test script stay outside the block. The first LeakyReLU of the reconstruction has PyTorch's
  default slope 0.01, the others 0.2, as in the official code. `scale=2` gives the x2 layout.
- **Std ops:** `Conv`, `LayerNorm`, `Linear`, `MLP` (GELU), `Softmax`, `Gather`, `Reshape`,
  `Rearrange`, `Unsqueeze`, `Concat`, `arange`, `Where`, `GreaterEqual`, `Equal`, `Resize`
  (`:nearest`), `LeakyReLU`.
- **Local layers:** `WindowAttention`, `CyclicShift`, `ShiftMask` (the -100 mask of the shifted
  windows for any map size), `SwinBlock`, `RSTB`.
- **ONNX:** exports with `sinnd-onnx`.

## References

- **Paper:** Jingyun Liang, Jiezhang Cao, Guolei Sun, Kai Zhang, Luc Van Gool, Radu Timofte,
  "SwinIR: Image restoration using Swin Transformer", ICCV 2021 Workshops,
  <https://arxiv.org/abs/2108.10257>
- **Code:** <https://github.com/JingyunLiang/SwinIR>
- **Reference implementation:** KAIR training code
  <https://github.com/cszn/KAIR/blob/master/docs/README_SwinIR.md>
- **Further reading:** Conde et al., "Swin2SR: SwinV2 transformer for compressed image
  super-resolution and restoration", ECCV 2022 Workshops, <https://arxiv.org/abs/2209.11345>
