---
name: Pix2Pix
aliases: [pix2pix, Image-to-image translation with conditional adversarial networks, PatchGAN]
authors: [Phillip Isola, Jun-Yan Zhu, Tinghui Zhou, Alexei A. Efros]
organization: [UC Berkeley (BAIR)]
published: 2016-11-21
venue: CVPR 2017
field: generative/image
fields: [vision/restoration]
tags: [gan, conditional-gan, image-to-image, u-net, patchgan, cnn, batch-normalization]
parameters:
  U-Net 256 generator: 54.4M
  70x70 PatchGAN discriminator: 2.8M
compute:
  U-Net 256 generator: 6.0 GMACs @ 256²
  70x70 PatchGAN discriminator: 3.2 GMACs @ 256²
license: BSD-3-Clause (official code and PyTorch port)
sinnd: faithful
---

# Pix2Pix

A general-purpose conditional GAN for paired image-to-image translation: a U-Net generator maps an
input image (labels, edges, a map, a grayscale photo) to an output image, trained with an L1 loss
plus a conditional PatchGAN discriminator that judges local patches of the input-output pair.
One architecture and loss solve many translation tasks without task-specific losses, and the
PatchGAN became a standard discriminator.

## Purpose and applications

Built to replace hand-designed losses of individual image prediction problems by a learned
adversarial loss: labels to street scenes and facades, edges to photos, aerial photos to maps and
back, day to night, colorization, inpainting. Widely used by artists (edges2cats, sketch tools),
for data synthesis, medical image translation and as the baseline of paired translation.

## Key innovations

- **Conditional GAN for image-to-image translation**: the discriminator sees the input image
  together with the real or generated output, `L_cGAN = E[log D(x, y)] + E[log(1 − D(x, G(x)))]`,
  combined with `λ L1(y, G(x))`, `λ = 100`: L1 handles the low frequencies, the GAN the sharp
  details.
- **PatchGAN discriminator**: a fully convolutional discriminator classifies each 70x70 patch as
  real or fake and averages the results, modeling the image as a Markov random field; fewer
  parameters, any image size, and the best FCN-scores of the receptive fields tried (1x1 PixelGAN
  to 286x286 ImageGAN).
- **U-Net generator**: skip connections between mirrored encoder and decoder layers pass the
  low-level structure that input and output share (edges, layout) around the bottleneck.
- **Noise as dropout**: Gaussian input noise was ignored by the generator, so stochasticity comes
  from dropout, applied also at test time; batch normalization uses the statistics of the test
  batch (instance normalization at batch size 1).

## Architecture

The generator (`unet_256`) halves the 256x256 input eight times with 4x4 convolutions of stride 2
(64, 128, 256 and then 512 channels) down to 1x1, each after a LeakyReLU (slope 0.2) and followed by
normalization (none on the first and the innermost layer). The decoder doubles the size eight times
with 4x4 transposed convolutions after ReLU; every decoder output is normalized and concatenated
with the mirrored encoder features, and the first three 512-channel decoder layers after the
innermost one apply dropout 0.5. A last transposed convolution with tanh gives the RGB output in
`[−1, 1]`. Normalization is batch normalization run with the statistics of each test image. The 70x70
PatchGAN takes input and output image concatenated (6 channels): three 4x4 stride-2 convolutions
(64, 128, 256 channels), one 4x4 stride-1 convolution (512), all with LeakyReLU 0.2 and
normalization except the first, and a 4x4 convolution to one logit per patch. Reference variant:
the PyTorch port with the released `facades_label2photo` generator.

| Stage | Operation | Output shape |
|---|---|---|
| Input | Source image in `[−1, 1]` | `[N, 3, 256, 256]` |
| Encoder | 8x (LeakyReLU, Conv 4x4 stride 2, norm), 64 to 512 channels | `[N, 512, 1, 1]` |
| Decoder | 7x (ReLU, ConvTranspose 4x4 stride 2, norm, dropout in 3), concat skip | `[N, 128, 128, 128]` |
| Output | ReLU, ConvTranspose 4x4 stride 2, tanh | `[N, 3, 256, 256]` |
| Discriminator input | Source and target image concatenated | `[N, 6, 256, 256]` |
| PatchGAN | Conv 4x4 stride 2 (64, 128, 256), Conv 4x4 stride 1 (512), norm, LeakyReLU | `[N, 512, 31, 31]` |
| Patch logits | Conv 4x4 stride 1, 1 channel | `[N, 1, 30, 30]` |

## Features

- Paired training data; one model per task and direction (`AtoB` or `BtoA`).
- 256x256 images in the paper; the fully convolutional networks also run at larger sizes that are
  multiples of 256 (U-Net) or any size (PatchGAN).
- Stochastic outputs from test-time dropout, though the variation is small.
- Original Torch code and the PyTorch port (also CycleGAN); released PyTorch generators:
  `facades_label2photo`, `edges2shoes`, `sat2map`, `map2sat`, `day2night`.

## Compute and data

- **Training data:** Cityscapes labels to photo (2,975 images, 200 epochs), CMP facades (400
  images, 200 epochs, batch size 1), maps and aerial photos from Google Maps (1,096 images),
  ImageNet colorization (1.2M images, 6 epochs), edges to shoes (50K Zappos50K images, 15 epochs)
  and handbags (137K), day to night (17,823 webcam images); random jitter (resize to 286, random
  256 crop) and mirroring.
- **Training cost:** Adam, learning rate 2e-4, `β1 = 0.5`, `β2 = 0.999`, batch sizes 1 to 10, the
  discriminator objective halved; facades train in under two hours on one Pascal Titan X.
- **Results:** Cityscapes labels to photo, FCN-score of L1 + cGAN with the 70x70 PatchGAN: 0.66
  per-pixel accuracy, 0.23 per-class accuracy, 0.17 class IoU (ground truth 0.80, 0.26, 0.21);
  colorization fooled AMT participants on 22.5% of trials.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Encoder-decoder generator | 2016 | Same layers without skip connections; much worse | — |
| PixelGAN, ImageGAN | 2016 | 1x1 or 286x286 discriminator receptive field instead of 70x70 | — |
| `--eval` inference | 2017 | Batch normalization with running statistics and no dropout | — |
| U-Net 128, ResNet generators | 2017 | Seven down-samplings (`unet_128`) or the CycleGAN ResNet generator | [CycleGAN](cyclegan.md) |
| pix2pixHD | 2017 | Coarse-to-fine generators, multi-scale discriminators and feature matching for 2048x1024 | — |
| SPADE / GauGAN | 2019 | Spatially-adaptive normalization from the label map | — |
| CycleGAN | 2017 | Unpaired translation with cycle consistency | [CycleGAN](cyclegan.md) |

## Lineage

- **Predecessors:** [GAN](gan.md), conditional GAN, [DCGAN](dcgan.md) (convolution blocks),
  [U-Net](u-net.md), Markovian GANs (texture synthesis), context encoders.
- **Successors:** [CycleGAN](cyclegan.md), pix2pixHD, BicycleGAN, SPADE, vid2vid,
  [ControlNet](controlnet.md) (paired conditions for diffusion); the PatchGAN is used in
  [VQGAN](vqgan.md), [CycleGAN](cyclegan.md) and many restoration GANs.

## Strengths and weaknesses

### Strengths

- One architecture and loss for many paired translation tasks; small datasets (400 facades) suffice.
- Sharp, locally realistic outputs; the PatchGAN is light and works at any size.
- U-Net skips keep the input's structure precisely aligned in the output.

### Weaknesses

- Needs pixel-aligned pairs (CycleGAN removes this requirement).
- Nearly deterministic: dropout noise gives little output diversity (BicycleGAN addresses this).
- Limited to 256x256 and local realism; global consistency and high resolution need pix2pixHD or
  diffusion models. Outputs depend on test-time batch statistics.

## SiNND

```sinnd
import std.nn

layer UnetSkipBlock(x: [N, C, H, W]; level: int, downs: int, ngf: int) -> (y: [N, 2 * C, H, W]) {
    """
    U-Net skip connection block of level 1 to downs - 1: LeakyReLU, 4x4 convolution with stride 2,
    the next block, ReLU, 4x4 transposed convolution back to C channels; the input is
    concatenated with the result. Normalization uses per-image statistics (batch normalization in
    training mode at batch size 1) with learned scale and shift; the innermost block has none on
    its way down. Dropout 0.5 acts in the 512-channel blocks at 1/16 to 1/64 resolution.
    """
    let inner = ngf * 2^min(level, 3)
    h = Conv(LeakyReLU(x, slope=0.2), out=inner, kernel=4, stride=2, pad=1, use_bias=false)
    if level < downs - 1 {
        h = UnetSkipBlock(InstanceNorm(h); level=level + 1, downs, ngf)
    }
    up = InstanceNorm(ConvTranspose(ReLU(h), out=C, kernel=4, stride=2, pad=1, use_bias=false))
    if level >= 4 && level < downs - 1 {
        up = Dropout(up, p=0.5)
    }
    y = Concat(x, up, axis=1)
}

model Pix2Pix(a: [N, 3, 256, 256]; ngf: int = 64, downs: int = 8) -> (b: [N, 3, 256, 256]) {
    """
    U-Net 256 generator G of pix2pix (`unet_256`): eight 4x4 stride-2 convolutions from 256x256 to
    1x1 and eight transposed convolutions back, with skip connections between mirrored layers.
    Image a in [-1, 1] is translated into image b in [-1, 1].
    """
    e1 = Conv(a, out=ngf, kernel=4, stride=2, pad=1, use_bias=false)
    h = UnetSkipBlock(e1; level=1, downs, ngf)
    b = Tanh(ConvTranspose(ReLU(h), out=3, kernel=4, stride=2, pad=1))
}

model Pix2PixDiscriminator(a: [N, 3, H, W], b: [N, 3, H, W]; ndf: int = 64)
    -> (logits: [N, 1, H / 8 - 2, W / 8 - 2]) {
    """
    70x70 PatchGAN discriminator D (`basic`): real-vs-fake logits for overlapping 70x70 patches of
    the input pair (a, b), 30x30 patches for 256x256 images.
    """
    x = LeakyReLU(Conv(Concat(a, b, axis=1), out=ndf, kernel=4, stride=2, pad=1), slope=0.2)
    for width in (2 * ndf, 4 * ndf) {
        x = Conv(x, out=width, kernel=4, stride=2, pad=1, use_bias=false)
        x = LeakyReLU(InstanceNorm(x), slope=0.2)
    }
    x = LeakyReLU(InstanceNorm(Conv(x, out=8 * ndf, kernel=4, pad=1, use_bias=false)), slope=0.2)
    logits = Conv(x, out=1, kernel=4, pad=1)
}
```

- **Fidelity:** faithful: generator `Pix2Pix` (54,413,955 parameters) and discriminator
  `Pix2PixDiscriminator` (2,768,705 parameters) of the PyTorch port (`unet_256`, `basic`, batch
  normalization). Batch normalization runs with the statistics of each image as in the default
  `test.py` (batch size 1, no `--eval`), written as `InstanceNorm` with the learned scale and shift
  (running statistics unused); with `--eval` it would be `BatchNorm`. Test-time dropout is the
  noise source of pix2pix; SiNND models `Dropout` as identity at inference (spec §1.2). The
  released `facades_label2photo` generator in the export matches the official `UnetGenerator`
  (training-mode batch normalization, dropout off) within 6e-6 on a synthetic label map and on
  noise; the discriminator matches `NLayerDiscriminator` with random weights within 5e-6.
- **Std ops:** `Conv`, `ConvTranspose`, `InstanceNorm`, `LeakyReLU`, `ReLU`, `Tanh`, `Dropout`,
  `Concat`.
- **Local layers:** `UnetSkipBlock` (recursive, like the official `UnetSkipConnectionBlock`).
- **ONNX:** both models export with `sinnd-onnx`.

## References

- **Paper:** Phillip Isola, Jun-Yan Zhu, Tinghui Zhou, Alexei A. Efros, "Image-to-image translation
  with conditional adversarial networks", CVPR 2017, <https://arxiv.org/abs/1611.07004>
- **Code:** original Torch code <https://github.com/phillipi/pix2pix>
- **Reference implementation:** official PyTorch port
  <https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix> (`models/networks.py`)
- **Further reading:** Ting-Chun Wang et al., "High-resolution image synthesis and semantic
  manipulation with conditional GANs" (pix2pixHD), <https://arxiv.org/abs/1711.11585>
