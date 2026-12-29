---
name: ESRGAN
aliases: [Enhanced Super-Resolution GAN, Real-ESRGAN, RRDBNet]
authors: [Xintao Wang, Ke Yu, Shixiang Wu, Jinjin Gu, Yihao Liu, et al.]
organization: [The Chinese University of Hong Kong, SenseTime, Shenzhen Institutes of Advanced Technology, Nanyang Technological University, Tencent ARC]
published: 2018-09-01
venue: ECCV 2018 Workshops (PIRM)
field: vision/restoration
tags: [cnn, gan, super-resolution, dense-connections, residual, image-to-image, blind-restoration]
parameters:
  RRDBNet (ESRGAN, Real-ESRGAN x4plus): 16.7M
  Real-ESRGAN x2plus: 16.7M
  Real-ESRGAN x4plus anime 6B: 4.5M
  U-Net discriminator (Real-ESRGAN): 4.4M
compute:
  RRDBNet x4: 294 GMACs @ 128² input (512² output)
  RRDBNet x2: 73 GMACs @ 128² input (256² output)
  U-Net discriminator: 26 GMACs @ 256²
license: Apache-2.0 (ESRGAN, BasicSR), BSD-3-Clause (Real-ESRGAN code and models)
sinnd: faithful
---

# ESRGAN

A super-resolution GAN whose generator stacks residual-in-residual dense blocks (RRDB) without batch
normalization, trained with a relativistic discriminator and a perceptual loss on VGG features before
activation. ESRGAN won the perceptual track of the PIRM 2018 super-resolution challenge. Its
follow-up Real-ESRGAN keeps the same generator (RRDBNet) but trains it on synthetic real-world
degradations with a U-Net discriminator, and became one of the most used open upscalers.

## Purpose and applications

Built to upscale an image by 4 with realistic textures instead of the smooth results of networks
trained for PSNR. ESRGAN assumes bicubic downsampling; Real-ESRGAN targets blind super-resolution of
real photos with unknown blur, noise, resizing and JPEG artifacts. Used to upscale and restore
photos, anime images and videos (also through the portable ncnn executables) and as the background
upscaler of GFPGAN face restoration.

## Key innovations

- **RRDB without batch normalization**: SRGAN's residual blocks are replaced by residual-in-residual
  dense blocks: three dense blocks of five convolutions each, all inside one more residual. Batch
  normalization is removed, as it causes artifacts in deep GAN training; residuals are scaled by 0.2
  for stable training of the deep network.
- **Relativistic average discriminator**: the discriminator predicts whether a real image is more
  realistic than the average fake one, `D(x_r, x_f) = σ(C(x_r) − E[C(x_f)])`, and the generator gets
  gradients from real and generated images.
- **Perceptual loss before activation**: VGG19 `conv5_4` features before ReLU, which are denser and
  keep brightness consistent; total generator loss `L_percep + 5e-3 L_G^Ra + 1e-2 L1`.
- **Network interpolation**: the weights of the PSNR-oriented and the GAN model are blended,
  `θ = (1 − α) θ_PSNR + α θ_GAN`, to trade fidelity for texture continuously without retraining.
- **Real-ESRGAN, high-order degradations**: training pairs come from a second-order degradation
  process (blur, resize, noise and JPEG compression twice, with random parameters) plus 2-D sinc
  filters for ringing and overshoot artifacts, synthesized on the GPU from clean images.
- **Real-ESRGAN, U-Net discriminator with spectral normalization**: a realness score per pixel
  gives the generator detailed local feedback; spectral normalization keeps training stable.

## Architecture

The generator (RRDBNet) works on the low-resolution RGB image in [0, 1]. A 3x3 convolution maps it
to 64 channels, 23 RRDB blocks and one more convolution form the trunk, and a long skip adds the
trunk to the first features. The upsampler repeats nearest-neighbor x2 interpolation followed by a
3x3 convolution with LeakyReLU (slope 0.2) twice; two final convolutions give the RGB output. Every
RRDB holds three residual dense blocks: five 3x3 convolutions, each seeing the concatenation of the
block input and all earlier outputs (growth 32 channels), the last one projecting back to 64
channels, with the residual scaled by 0.2. Real-ESRGAN x2 (and x1) keeps the trunk's x4 upsampler and
first folds 2x2 (4x4) pixel blocks into channels with pixel unshuffle, so the trunk runs at a quarter
of the input size. Reference variant: Real-ESRGAN x4plus.

| Stage | Operation | Output shape |
|---|---|---|
| Input | Low-resolution RGB image | `[N, 3, H, W]` |
| Pixel unshuffle | x2 models: 2x2 blocks to channels | `[N, 12, H/2, W/2]` |
| First convolution | Conv 3x3, 64 | `[N, 64, H, W]` |
| Trunk | 23 RRDB (3 dense blocks of 5 convs, growth 32), Conv 3x3, long skip | `[N, 64, H, W]` |
| Upsampling | 2x (nearest x2, Conv 3x3, LeakyReLU) | `[N, 64, 4H, 4W]` |
| Reconstruction | Conv 3x3, LeakyReLU, Conv 3x3, 3 | `[N, 3, 4H, 4W]` |

The Real-ESRGAN discriminator is a U-Net: a 3x3 convolution with 64 channels, three strided 4x4
convolutions down to 1/8 resolution and 512 channels, three steps of bilinear x2 upsampling with a
3x3 convolution, each added to the encoder feature of the same size, two more 3x3 convolutions and a
3x3 output convolution with one channel, all with LeakyReLU 0.2 (image sides must be multiples
of 8 for the skips to match). Spectral normalization wraps every
convolution except the first and the last. ESRGAN itself uses the VGG-style image-level
discriminator of SRGAN.

## Features

- Fully convolutional: any input size (multiples of 2 for x2, of 4 for x1); the official inference
  code clamps the output to [0, 1], can split large images into tiles, upscales an alpha channel
  separately, and resizes the output for arbitrary scales (`--outscale`).
- Released models: ESRGAN `RRDB_ESRGAN_x4` and the PSNR-oriented `RRDB_PSNR_x4` (bicubic, DF2K +
  OST); Real-ESRGAN `RealESRGAN_x4plus`, `RealESRNet_x4plus` (L1 only), `RealESRGAN_x2plus`, the
  six-block `RealESRGAN_x4plus_anime_6B`, the discriminator `RealESRGAN_x4plus_netD`, and the small
  VGG-style `realesr-general-x4v3` and anime video models (another architecture, SRVGGNetCompact).
- Training code in BasicSR; Real-ESRGAN also ships ncnn Vulkan executables for Windows, Linux and
  macOS.

## Compute and data

- **Training data:** ESRGAN: DIV2K (800 images), Flickr2K (2,650 images) and OutdoorSceneTraining,
  low-resolution images by Matlab bicubic downsampling, 128x128 HR patches, batch 16, random flips
  and 90° rotations. Real-ESRGAN: the same datasets, 256x256 HR patches, degradations synthesized on
  the fly with a training pair pool of 180.
- **Training cost:** ESRGAN: PSNR-oriented pre-training with L1 (learning rate 2e-4, halved every
  200k iterations), then GAN training with learning rate 1e-4 halved at 50k, 100k, 200k and 300k
  iterations, Adam, NVIDIA Titan Xp GPUs. Real-ESRGAN: Real-ESRNet fine-tuned from ESRGAN for 1000K
  iterations (L1, learning rate 2e-4), then Real-ESRGAN for 400K iterations (learning rate 1e-4,
  L1, perceptual and GAN loss with weights 1, 1, 0.1; VGG19 `conv1` to `conv5` before activation
  weighted 0.1, 0.1, 1, 1, 1), EMA of the generator, four V100 GPUs, total batch 48.
- **Results:** ESRGAN, baboon from Set14 x4: 20.35 dB PSNR, perceptual index 1.98 (SRGAN 21.15 dB,
  2.62; RCAN 23.12 dB, 4.20). Real-ESRGAN, NIQE on RealSR-Canon: 4.59 (Real-ESRGAN+ with sharpened
  ground truth 4.53, ESRGAN 6.77, BSRGAN 5.75, bicubic 6.13).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| SRResNet / SRGAN | 2016 | 16 residual blocks with batch normalization and PReLU, sub-pixel convolution (pixel shuffle) upsampling; VGG-style discriminator with dense layers, loss `l_VGG + 1e-3 l_Gen` | — |
| ESRGAN (16 blocks) | 2018 | SRGAN-sized generator: 16 residual blocks without batch normalization | — |
| ESRGAN `RRDB_PSNR_x4` | 2018 | Same RRDBNet trained with L1 only; interpolated with the GAN weights | — |
| ESRGAN (original) | 2018 | Same generator, bicubic degradation, relativistic VGG-style discriminator; other weight names (`RRDB_trunk.0.RDB1.conv1`, `upconv1`, `HRconv`) | — |
| Real-ESRNet | 2021 | Same generator trained with L1 on the high-order degradations | — |
| Real-ESRGAN x2plus | 2021 | Pixel unshuffle by 2 in front (`scale=2`) | — |
| Real-ESRGAN x4plus anime 6B | 2021 | Six RRDB blocks (`blocks=6`), trained on anime images | — |
| realesr-general-x4v3 | 2022 | SRVGGNetCompact: plain 3x3 convolutions with PReLU on the low-resolution image, pixel shuffle and a nearest-upsampled input skip | — |
| BSRGAN | 2021 | RRDBNet (x2 with one upsampling step) trained with randomly shuffled degradations | — |

## Lineage

- **Predecessors:** [SRCNN](srcnn.md), SRResNet and SRGAN (adversarial and perceptual losses), EDSR
  (residual scaling, no batch normalization), [DenseNet](densenet.md) and residual dense networks,
  relativistic GAN, spectral normalization, [U-Net](u-net.md).
- **Successors:** BSRGAN and Real-ESRGAN (blind real-world degradations); [SwinIR](swinir.md)
  (transformer, also with Real-ESRGAN's degradation pipeline); diffusion-based super-resolution;
  Real-ESRGAN's inference script upscales the background for GFPGAN face restoration.

## Strengths and weaknesses

### Strengths

- Sharp, natural textures where PSNR-oriented networks blur; network interpolation sets the balance.
- Real-ESRGAN generalizes to real photos with unknown degradations, trained on synthetic data only.
- Plain convolutions and nearest-neighbor upsampling: exports and runs everywhere (ONNX, ncnn).

### Weaknesses

- Heavy: 16.7M parameters and 294 GMACs for a 128² input at x4, so large images need tiling.
- GAN training hallucinates textures: low PSNR, occasional artifacts, unwanted detail on text and
  faces; aliasing and overshoot need extra degradation modeling (sinc filters) or sharpened targets.
- One model per scale; Real-ESRGAN's x2 model runs the x4 trunk at a quarter of the input size.

## SiNND

```sinnd
import std.nn

layer ConvLReLU(x: [N, C, H, W]; out: int) -> (y: [N, out, H, W]) {
    """3x3 convolution followed by LeakyReLU with slope 0.2."""
    y = LeakyReLU(Conv(x; out, kernel=3, pad=:same), slope=0.2)
}

layer ResidualDenseBlock(x: [N, C, H, W]; growth: int) -> (y: [N, C, H, W]) {
    """Five densely connected 3x3 convolutions, residual scaled by 0.2, no batch normalization."""
    x1 = ConvLReLU(x, out=growth)
    x2 = ConvLReLU(Concat(x, x1, axis=1), out=growth)
    x3 = ConvLReLU(Concat(x, x1, x2, axis=1), out=growth)
    x4 = ConvLReLU(Concat(x, x1, x2, x3, axis=1), out=growth)
    x5 = Conv(Concat(x, x1, x2, x3, x4, axis=1), out=C, kernel=3, pad=:same)
    y = 0.2 * x5 + x
}

layer RRDB(x: [N, C, H, W]; growth: int) -> (y: [N, C, H, W]) {
    """Residual-in-residual dense block: three dense blocks inside a residual scaled by 0.2."""
    out = ResidualDenseBlock(x; growth)
    out = ResidualDenseBlock(out; growth)
    out = ResidualDenseBlock(out; growth)
    y = 0.2 * out + x
}

model ESRGAN(lr: [N, 3, H, W]; scale: int = 4, width: int = 64, blocks: int = 23,
             growth: int = 32)
    -> (sr: [N, 3, 4 * Hi, 4 * Wi]) {
    """
    RRDBNet generator of ESRGAN in the Real-ESRGAN x4plus configuration, RGB in [0, 1].

    Scale 2 and 1 first fold 2x2 or 4x4 pixel blocks into channels (pixel unshuffle), so the
    trunk always upsamples by 4 with nearest-neighbor interpolation and convolutions.
    """
    assert scale == 1 || scale == 2 || scale == 4, "scale must be 1, 2 or 4"
    let fold = 4 / scale
    if fold > 1 {
        folded = PixelUnshuffle(lr, factor=fold)
    } else {
        folded = lr
    }
    let Hi = H / fold
    let Wi = W / fold
    feat = Conv(folded, out=width, kernel=3, pad=:same)
    trunk = feat
    for i in 0:blocks {
        trunk = RRDB(trunk; growth)
    }
    feat = feat + Conv(trunk, out=width, kernel=3, pad=:same)
    up = ConvLReLU(Resize(feat, scale=(2, 2), mode=:nearest), out=width)
    up = ConvLReLU(Resize(up, scale=(2, 2), mode=:nearest), out=width)
    sr = Conv(ConvLReLU(up, out=width), out=3, kernel=3, pad=:same)
}

model ESRGANDiscriminator(img: [N, 3, H, W]; width: int = 64) -> (realness: [N, 1, H, W]) {
    """
    U-Net discriminator of Real-ESRGAN: a realness score per pixel instead of one per image.

    Spectral normalization of conv1 to conv8 is a training-time reparametrization of their
    weights; the block holds the normalized (plain) convolution weights.
    """
    x0 = LeakyReLU(Conv(img, out=width, kernel=3, pad=:same), slope=0.2)
    x1 = LeakyReLU(Conv(x0, out=2 * width, kernel=4, stride=2, pad=1, use_bias=false), slope=0.2)
    x2 = LeakyReLU(Conv(x1, out=4 * width, kernel=4, stride=2, pad=1, use_bias=false), slope=0.2)
    x3 = LeakyReLU(Conv(x2, out=8 * width, kernel=4, stride=2, pad=1, use_bias=false), slope=0.2)
    u3 = Resize(x3, scale=(2, 2), mode=:linear)
    x4 = LeakyReLU(Conv(u3, out=4 * width, kernel=3, pad=:same, use_bias=false), slope=0.2) + x2
    u4 = Resize(x4, scale=(2, 2), mode=:linear)
    x5 = LeakyReLU(Conv(u4, out=2 * width, kernel=3, pad=:same, use_bias=false), slope=0.2) + x1
    u5 = Resize(x5, scale=(2, 2), mode=:linear)
    x6 = LeakyReLU(Conv(u5, out=width, kernel=3, pad=:same, use_bias=false), slope=0.2) + x0
    out = LeakyReLU(Conv(x6, out=width, kernel=3, pad=:same, use_bias=false), slope=0.2)
    out = LeakyReLU(Conv(out, out=width, kernel=3, pad=:same, use_bias=false), slope=0.2)
    realness = Conv(out, out=1, kernel=3, pad=:same)
}
```

- **Fidelity:** faithful: the generator `ESRGAN` is the RRDBNet of BasicSR with Real-ESRGAN's pixel
  unshuffle for `scale=2` and `scale=1`; 16,697,987 parameters for x4plus, 16,703,171 for x2plus.
  `ESRGANDiscriminator` is Real-ESRGAN's `UNetDiscriminatorSN` with 4,376,897 parameters: spectral
  normalization (the stored `weight_orig` and power-iteration vectors `u`, `v`) is a training-time
  reparametrization, so the block holds the normalized weights `weight_orig / (uᵀ W v)` as used in
  evaluation. The released `RealESRGAN_x4plus`, `RealESRGAN_x2plus` and `RealESRGAN_x4plus_netD`
  weights in the exports match the official BasicSR and Real-ESRGAN modules within 1.4e-5, 5.6e-6
  and 5.9e-5 (discriminator outputs up to 24) on the official sample images and on random input.
  The clamp to [0, 1], tiling and alpha handling of the inference script are left out.
- **Std ops:** `Conv`, `LeakyReLU`, `Concat`, `Resize` (`:nearest`, `:linear`), `PixelUnshuffle`.
- **Local layers:** `ConvLReLU`, `ResidualDenseBlock`, `RRDB`.
- **ONNX:** exports with `sinnd-onnx`.

## References

- **Paper:** Xintao Wang, Ke Yu, Shixiang Wu, Jinjin Gu, Yihao Liu, Chao Dong, Chen Change Loy,
  Yu Qiao, Xiaoou Tang, "ESRGAN: Enhanced super-resolution generative adversarial networks", ECCV
  2018 Workshops, <https://arxiv.org/abs/1809.00219>; Xintao Wang, Liangbin Xie, Chao Dong, Ying
  Shan, "Real-ESRGAN: Training real-world blind super-resolution with pure synthetic data", ICCV
  Workshops 2021, <https://arxiv.org/abs/2107.10833>
- **Code:** official ESRGAN test code and models <https://github.com/xinntao/ESRGAN>; official
  Real-ESRGAN <https://github.com/xinntao/Real-ESRGAN>
- **Reference implementation:** BasicSR `RRDBNet`
  <https://github.com/XPixelGroup/BasicSR/blob/master/basicsr/archs/rrdbnet_arch.py>
- **Further reading:** Ledig et al., "Photo-realistic single image super-resolution using a
  generative adversarial network" (SRResNet, SRGAN), CVPR 2017, <https://arxiv.org/abs/1609.04802>
