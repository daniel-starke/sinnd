---
name: Restormer
aliases: [Restoration Transformer]
authors: [Syed Waqas Zamir, Aditya Arora, Salman Khan, Munawar Hayat, Fahad Shahbaz Khan, et al.]
organization: [Inception Institute of AI, Mohamed bin Zayed University of AI, Monash University, University of California Merced, Yonsei University, Google Research]
published: 2021-11-18
venue: CVPR 2022
field: vision/restoration
tags: [transformer, u-net, channel-attention, transposed-attention, gated-ffn, deblurring, deraining, denoising, image-to-image]
parameters:
  Restormer: 26.1M
compute:
  Restormer: 155 GMACs @ 256²
license: MIT
sinnd: faithful
---

# Restormer

An encoder-decoder transformer for high-resolution image restoration whose attention runs across
channels instead of pixels, so its cost grows linearly with the image size. With gated depthwise
feed-forward networks and progressive patch-size training, one architecture set the state of the art
in deraining, motion and defocus deblurring and Gaussian and real denoising.

## Purpose and applications

Built to make transformers practical for restoring large images: spatial self-attention is
quadratic in the number of pixels, and window attention (SwinIR) limits the context. Restormer is
used for removing rain, motion blur, defocus blur and noise from photos, as a restoration backbone
and as a baseline that later simpler networks (NAFNet) and restoration transformers compare with.

## Key innovations

- **Multi-Dconv head transposed attention (MDTA)**: queries, keys and values come from a 1x1 and a
  depthwise 3x3 convolution (local context); attention is computed between channels, a `C/h x C/h`
  map per head over the L2-normalized features, scaled by a learned temperature. The global
  context is implicit and the cost linear in the number of pixels.
- **Gated-Dconv feed-forward network (GDFN)**: the expanded features (factor 2.66) go through a
  depthwise 3x3 convolution and split in two; the GELU of one branch gates the other, so the FFN
  decides which information flows on.
- **Progressive learning**: training starts on small patches with large batches and moves to
  larger patches (128² up to 384²) with smaller batches, so the model learns global statistics
  for full-resolution testing.

## Architecture

Reference variant: Restormer for motion deblurring (GoPro), the configuration of all RGB tasks. A 3x3
convolution embeds the image into 48 channels. The encoder has three levels of 4, 6 and 6
transformer blocks (1, 2, 4 heads), each followed by downsampling (3x3 convolution to half the
channels and pixel unshuffle), and a latent level of 8 blocks with 8 heads at 1/8 resolution. The
decoder upsamples with a 3x3 convolution and pixel shuffle, concatenates the encoder features of the
same level and reduces the channels by a 1x1 convolution (not at level 1, which keeps 96
channels). Four refinement blocks and a 3x3 convolution give the residual image, added to the input.
Every transformer block is `x + MDTA(LN(x))`, then `x + GDFN(LN(x))`, with LayerNorm over the
channels; no convolution has a bias.

| Stage | Operation | Output shape |
|---|---|---|
| Input | Degraded RGB image, sides multiples of 8 | `[N, 3, H, W]` |
| Embedding | Conv 3x3, 48 | `[N, 48, H, W]` |
| Encoder level 1 | 4 blocks, 1 head | `[N, 48, H, W]` |
| Encoder level 2 | Conv 3x3 + pixel unshuffle, 6 blocks, 2 heads | `[N, 96, H/2, W/2]` |
| Encoder level 3 | Conv 3x3 + pixel unshuffle, 6 blocks, 4 heads | `[N, 192, H/4, W/4]` |
| Latent | Conv 3x3 + pixel unshuffle, 8 blocks, 8 heads | `[N, 384, H/8, W/8]` |
| Decoder level 3 | Conv 3x3 + pixel shuffle, concat, Conv 1x1, 6 blocks | `[N, 192, H/4, W/4]` |
| Decoder level 2 | Conv 3x3 + pixel shuffle, concat, Conv 1x1, 6 blocks | `[N, 96, H/2, W/2]` |
| Decoder level 1 | Conv 3x3 + pixel shuffle, concat, 4 blocks, 4 refinement blocks | `[N, 96, H, W]` |
| Output | Conv 3x3, 3, + input | `[N, 3, H, W]` |

## Features

- Any image size; the test scripts reflect-pad to a multiple of 8, crop and clamp the result.
- Released models: deraining, motion deblurring, single-image and dual-pixel defocus deblurring,
  real denoising, and Gaussian color and grayscale denoising (blind and per noise level 15, 25, 50),
  with a demo script and a Hugging Face / Colab demo.
- Denoising models use the bias-free LayerNorm (no mean subtraction, no bias); the dual-pixel
  model takes both views (6 channels) and replaces the global image residual by a 1x1 skip
  convolution from the embedding.

## Compute and data

- **Training data:** per task: GoPro (motion deblurring, also tested on HIDE and RealBlur without
  retraining), Rain13K (deraining), DPDD (defocus), SIDD (real denoising), DIV2K + Flickr2K +
  WED + BSD with synthetic Gaussian noise.
- **Training cost:** AdamW (weight decay 1e-4), L1 loss, 300K iterations, learning rate 3e-4
  cosine-annealed to 1e-6; progressive patch and batch sizes from (128², 64) to (384², 8),
  horizontal and vertical flips.
- **Results:** motion deblurring: GoPro 32.92 dB, HIDE 31.22 dB PSNR (MPRNet 32.66, 30.96); real
  denoising: SIDD 40.02 dB, DND 40.03 dB; deraining average 33.96 dB over five test sets (MPRNet
  32.73).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Restormer (denoising) | 2021 | Bias-free LayerNorm: `x / sqrt(var + 1e-5) * weight`; 1 or 3 channels | — |
| Restormer (dual-pixel defocus) | 2021 | Two input views (6 channels); a 1x1 convolution of the embedding is added before the output instead of the input image | — |
| NAFNet | 2022 | Single-stage U-Net of convolutional blocks without nonlinear activations: LayerNorm, 1x1 and depthwise 3x3 convolutions, SimpleGate (element-wise product of two channel halves) and simplified channel attention; GoPro 33.69 dB with 8.4% of the previous best method's MACs, SIDD 40.30 dB | — |

## Lineage

- **Predecessors:** [U-Net](u-net.md), MPRNet and MIRNet (multi-scale restoration CNNs),
  [SwinIR](swinir.md), IPT and Uformer (restoration transformers),
  [Vision Transformer](vision-transformer.md), gated linear units, pixel (un)shuffle resampling.
- **Successors:** NAFNet (activation-free simplification), later restoration transformers and
  all-in-one restoration models that reuse the Restormer backbone.

## Strengths and weaknesses

### Strengths

- Global (channel) attention at linear cost: handles high-resolution images without windows.
- One architecture with state-of-the-art results on deraining, deblurring and denoising at its time;
  81% fewer FLOPs than MPRNet with 0.26 dB better average deblurring PSNR.
- Plain operators (convolutions, matmul over channels, pixel shuffle): exports to ONNX directly.

### Weaknesses

- 26.1M parameters and 155 GMACs at 256x256; slower than CNNs of similar quality (NAFNet beats it
  with far less compute).
- Channel attention gives no explicit spatial interaction beyond the depthwise convolutions and
  the U-Net; one model per task and degradation.

## SiNND

```sinnd
import std.nn

layer MDTA(x: [N, C, H, W]; heads: int) -> (y: [N, C, H, W]) {
    """
    Multi-Dconv head transposed attention: queries, keys and values from 1x1 and depthwise 3x3
    convolutions; attention between channels (a `C/heads` x `C/heads` map per head) over
    L2-normalized features, scaled by a learned temperature, so the cost is linear in pixels.
    """
    let d = C / heads
    param temperature: [heads, 1, 1]
    "Learned scale of the attention logits per head."
    qkv = Conv(Conv(x, out=3C, kernel=1, use_bias=false), out=3C, kernel=3, pad=:same, groups=3C,
               use_bias=false)
    qkv = Reshape(qkv, [N, 3, heads, d, H * W])
    q = L2Normalize(qkv[:, 0])
    k = L2Normalize(qkv[:, 1])
    attn = Softmax(q * k' .* temperature)                              # [N, heads, d, d]
    out = Reshape(attn * qkv[:, 2], [N, C, H, W])
    y = Conv(out, out=C, kernel=1, use_bias=false)
}

layer GDFN(x: [N, C, H, W]; expansion: float) -> (y: [N, C, H, W]) {
    """
    Gated-Dconv feed-forward network: 1x1 expansion to two branches, depthwise 3x3 convolution,
    GELU gate of one branch times the other, 1x1 projection.
    """
    let hidden = floor(C * expansion)
    h = Conv(Conv(x, out=2hidden, kernel=1, use_bias=false), out=2hidden, kernel=3, pad=:same,
             groups=2hidden, use_bias=false)
    (gate, value) = Split(h, (hidden, hidden), axis=1)
    y = Conv(GELU(gate) .* value, out=C, kernel=1, use_bias=false)
}

layer TransformerBlock(x: [N, C, H, W]; heads: int, expansion: float = 2.66)
    -> (y: [N, C, H, W]) {
    """Pre-norm residual MDTA and GDFN."""
    x = x + MDTA(LayerNorm(x, axis=1); heads)
    y = x + GDFN(LayerNorm(x, axis=1); expansion)
}

layer Stage(x: [N, C, H, W]; blocks: int, heads: int) -> (y: [N, C, H, W]) {
    """A sequence of transformer blocks at one resolution."""
    y = x
    for i in 0:blocks {
        y = TransformerBlock(y; heads)
    }
}

model Restormer(img: [N, 3, H, W]; dim: int = 48, blocks: (int, int, int, int) = (4, 6, 6, 8),
                heads: (int, int, int, int) = (1, 2, 4, 8), refinement: int = 4)
    -> (restored: [N, 3, H, W]) {
    """
    Restormer for motion deblurring (GoPro), RGB in [0, 1]: a four-level U-Net of transformer
    blocks, pixel-unshuffle downsampling and pixel-shuffle upsampling; image sides must be
    multiples of 8.
    """
    feat = Conv(img, out=dim, kernel=3, pad=:same, use_bias=false)
    group "Encoder" {
        enc1 = Stage(feat, blocks=blocks[0], heads=heads[0])                       # [N, 48, H, W]
        enc2 = PixelUnshuffle(Conv(enc1, out=dim / 2, kernel=3, pad=:same, use_bias=false),
                              factor=2)
        enc2 = Stage(enc2, blocks=blocks[1], heads=heads[1])                       # [N, 96, H/2, W/2]
        enc3 = PixelUnshuffle(Conv(enc2, out=dim, kernel=3, pad=:same, use_bias=false), factor=2)
        enc3 = Stage(enc3, blocks=blocks[2], heads=heads[2])                       # [N, 192, H/4, W/4]
        latent = PixelUnshuffle(Conv(enc3, out=2dim, kernel=3, pad=:same, use_bias=false), factor=2)
        latent = Stage(latent, blocks=blocks[3], heads=heads[3])                   # [N, 384, H/8, W/8]
    }
    group "Decoder" {
        dec3 = PixelShuffle(Conv(latent, out=16dim, kernel=3, pad=:same, use_bias=false), factor=2)
        dec3 = Conv(Concat(dec3, enc3, axis=1), out=4dim, kernel=1, use_bias=false)
        dec3 = Stage(dec3, blocks=blocks[2], heads=heads[2])
        dec2 = PixelShuffle(Conv(dec3, out=8dim, kernel=3, pad=:same, use_bias=false), factor=2)
        dec2 = Conv(Concat(dec2, enc2, axis=1), out=2dim, kernel=1, use_bias=false)
        dec2 = Stage(dec2, blocks=blocks[1], heads=heads[1])
        dec1 = PixelShuffle(Conv(dec2, out=4dim, kernel=3, pad=:same, use_bias=false), factor=2)
        dec1 = Stage(Concat(dec1, enc1, axis=1), blocks=blocks[0], heads=heads[0])  # [N, 96, H, W]
        dec1 = Stage(dec1, blocks=refinement, heads=heads[0])
    }
    restored = Conv(dec1, out=3, kernel=3, pad=:same, use_bias=false) + img
}
```

- **Fidelity:** faithful: the `Restormer` of `restormer_arch.py` with the motion deblurring
  configuration (WithBias LayerNorm, no biases); 26,126,644 parameters as in the released
  `motion_deblurring.pth`. The released weights in the export match the official module within
  1e-6 on a crop of the sample `RealBlur_J-scene100-5-input.jpg` and on random input. The reflect
  padding to multiples of 8, cropping and clamping of the test script are left out. `F.normalize`
  is `L2Normalize`; the hidden width of the GDFN is `floor(C · 2.66)` (127, 255, 510, 1021
  channels) as `int()` in the official code.
- **Std ops:** `Conv` (depthwise with `groups`), `LayerNorm`, `Softmax`, `GELU`, `Split`, `Concat`,
  `L2Normalize`, `PixelShuffle`, `PixelUnshuffle`, `Reshape`.
- **Local layers:** `MDTA`, `GDFN`, `TransformerBlock`, `Stage`.
- **ONNX:** exports with `sinnd-onnx`.

## References

- **Paper:** Syed Waqas Zamir, Aditya Arora, Salman Khan, Munawar Hayat, Fahad Shahbaz Khan,
  Ming-Hsuan Yang, "Restormer: Efficient transformer for high-resolution image restoration",
  CVPR 2022, <https://arxiv.org/abs/2111.09881>
- **Code:** <https://github.com/swz30/Restormer>
- **Reference implementation:** official `restormer_arch.py` with released weights
  <https://github.com/swz30/Restormer/releases/tag/v1.0>
- **Further reading:** Liangyu Chen, Xiaojie Chu, Xiangyu Zhang, Jian Sun, "Simple baselines for
  image restoration" (NAFNet), ECCV 2022, <https://arxiv.org/abs/2204.04676>
