---
name: CycleGAN
aliases: [Cycle-consistent adversarial network, Unpaired image-to-image translation]
authors: [Jun-Yan Zhu, Taesung Park, Phillip Isola, Alexei A. Efros]
organization: [UC Berkeley (BAIR)]
published: 2017-03-30
venue: ICCV 2017
field: generative/image
fields: [vision/restoration]
tags: [gan, image-to-image, unpaired, cycle-consistency, resnet, patchgan, instance-normalization, style-transfer]
parameters:
  ResNet 9-block generator: 11.4M
  70x70 PatchGAN discriminator: 2.8M
  Training system (G, F, D_X, D_Y): 28.3M
compute:
  ResNet 9-block generator: 49.6 GMACs @ 256²
  70x70 PatchGAN discriminator: 3.1 GMACs @ 256²
license: BSD-3-Clause (official PyTorch code)
sinnd: faithful
---

# CycleGAN

Unpaired image-to-image translation: two generators map between domains X and Y (horses and
zebras, photos and Monet paintings) and are trained with adversarial losses plus a cycle-consistency
loss that requires `F(G(x)) ≈ x` and `G(F(y)) ≈ y`. No aligned image pairs are needed, which opened
translation to the many tasks where paired data cannot be collected.

## Purpose and applications

Built for translation tasks without paired training data: object transfiguration (horse to zebra,
apple to orange), season transfer, style transfer to and from paintings of a given artist, photo
enhancement (smartphone to DSLR depth of field), and labels and photos when pairs are unused. Used
for domain adaptation (synthetic to real, CyCADA), medical modality translation (MRI and CT), data
augmentation and artistic tools.

## Key innovations

- **Cycle consistency**: `L_cyc = E_x‖F(G(x)) − x‖₁ + E_y‖G(F(y)) − y‖₁` makes the two mappings
  approximate inverses, constraining the under-determined unpaired problem; total loss
  `L_GAN(G, D_Y) + L_GAN(F, D_X) + λ L_cyc` with `λ = 10`.
- **Two GANs trained jointly**: generators `G: X → Y`, `F: Y → X` and discriminators `D_Y`, `D_X`;
  each pair is a GAN, the cycle ties them together like two autoencoders with an adversarial
  bottleneck.
- **Stable training recipe**: least-squares GAN loss instead of the log loss, a history buffer of the
  50 last generated images for the discriminator updates, the discriminator objective halved.
- **Identity loss**: for painting and photo translation, `L_identity = E_y‖G(y) − y‖₁ + E_x‖F(x) −
  x‖₁` (weight `0.5 λ`) keeps the color composition of the input.

## Architecture

The generators are the residual networks of Johnson et al. for style transfer (`c7s1-64, d128,
d256, R256 x9, u128, u64, c7s1-3`): a reflection-padded 7x7 convolution, two 3x3 stride-2
convolutions down to a quarter of the resolution, nine residual blocks of two reflection-padded
3x3 convolutions, two 3x3 fractionally-strided convolutions back to full resolution and a 7x7
convolution with tanh. Every convolution except the last is followed by instance normalization
(without affine parameters) and ReLU. The discriminators are 70x70 PatchGANs as in
[Pix2Pix](pix2pix.md), with instance normalization and only the image as input. Reference variant:
`resnet_9blocks` with the released `horse2zebra` generator.

| Stage | Operation | Output shape |
|---|---|---|
| Input | Image in `[−1, 1]` | `[N, 3, 256, 256]` |
| c7s1-64 | Reflect pad 3, Conv 7x7, IN, ReLU | `[N, 64, 256, 256]` |
| d128, d256 | Conv 3x3 stride 2, IN, ReLU | `[N, 128, 128, 128]`, `[N, 256, 64, 64]` |
| R256 x9 | Residual block: 2x (reflect pad 1, Conv 3x3, IN), ReLU between | `[N, 256, 64, 64]` |
| u128, u64 | ConvTranspose 3x3 stride 2, IN, ReLU | `[N, 128, 128, 128]`, `[N, 64, 256, 256]` |
| c7s1-3 | Reflect pad 3, Conv 7x7, tanh | `[N, 3, 256, 256]` |
| PatchGAN | C64 (no IN), C128, C256 stride 2, C512 stride 1, Conv 4x4 to 1 | `[N, 1, 30, 30]` |

## Features

- Unpaired training sets of two domains; one model gives both directions (`G` and `F`).
- Fully convolutional: inference at any size whose sides are multiples of 4 (trained on 256x256
  crops, run on 256x256 or full-size images).
- Instance normalization without batch dependence; deterministic outputs (no dropout).
- Torch and PyTorch code; released generators: horse2zebra, zebra2horse, apple2orange,
  summer2winter_yosemite, monet2photo, style_monet, style_cezanne, style_ukiyoe, style_vangogh,
  sat2map, map2sat, Cityscapes and facades labels and photos, iphone2dslr_flower.

## Compute and data

- **Training data:** Cityscapes (2,975 images at 128x128), maps and aerial photos (1,096 at
  256x256), facades, ImageNet classes (939 wild horse and 1,177 zebra images, apples and navel
  oranges), Flickr Yosemite summer and winter photos, landscape photos and WikiArt paintings (Monet,
  Cézanne, Van Gogh, Ukiyo-e), Flickr flower photos; images scaled to 256x256.
- **Training cost:** Adam, learning rate 2e-4 for 100 epochs then linearly decayed to zero over
  100 more, batch size 1, weights from `N(0, 0.02)`.
- **Results:** AMT "real vs fake" on maps and aerial photos at 256x256: participants labeled 26.8% ±
  2.8% of the generated photos (map → photo) and 23.2% ± 3.4% of the generated maps as real
  (baselines at most 2.6%). Cityscapes labels → photo FCN-score: 0.52 per-pixel accuracy, 0.17 per-class
  accuracy, 0.11 class IoU (paired pix2pix 0.71, 0.25, 0.18).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| ResNet 6-block generator | 2017 | Six residual blocks for 128x128 images (`resnet_6blocks`) | — |
| U-Net generator | 2017 | The Pix2Pix generator in the CycleGAN setup | [Pix2Pix](pix2pix.md) |
| DiscoGAN, DualGAN | 2017 | Concurrent unpaired translation with reconstruction losses | — |
| UNIT, MUNIT | 2017 | Shared latent space (UNIT); multimodal translation with content and style codes (MUNIT, 2018) | — |
| CyCADA | 2017 | CycleGAN with semantic consistency for domain adaptation | — |
| StarGAN | 2017 | One generator for many domains, conditioned on a target domain label | — |
| CUT (contrastive unpaired translation) | 2020 | One-sided translation with a patchwise contrastive loss instead of the cycle | — |

## Lineage

- **Predecessors:** [Pix2Pix](pix2pix.md) (PatchGAN, training setup), [GAN](gan.md), LSGAN,
  perceptual-loss style transfer networks (Johnson et al.), [ResNet](resnet.md), instance
  normalization, dual learning in machine translation.
- **Successors:** UNIT, MUNIT, StarGAN, CyCADA, CUT, unpaired translation with diffusion models;
  cycle consistency in domain adaptation and unsupervised translation.

## Strengths and weaknesses

### Strengths

- No paired data: works on any two image collections.
- Both directions from one training run; simple architecture that exports and runs everywhere.
- Strong at texture and color changes (style, season, horse to zebra).

### Weaknesses

- Geometric changes fail (dog to cat): the cycle and the residual generator favor appearance edits.
- Cycle consistency favors one-to-one mappings: no diversity per input (MUNIT addresses this).
- Mode-specific artifacts, e.g. zebra stripes on people riding horses, which were absent in the
  training data; far below paired pix2pix on label tasks.

## SiNND

```sinnd
import std.nn

layer ReflectConv(x: [N, C, H, W]; out: int, kernel: int) -> (y: [N, out, H, W]) {
    """Reflection padding by kernel ÷ 2 and a convolution without zero padding."""
    let p = kernel ÷ 2
    y = Conv(Pad(x, pads=(0, 0, p, p, 0, 0, p, p), mode=:reflect); out, kernel)
}

layer ResnetBlock(x: [N, C, H, W]) -> (y: [N, C, H, W]) {
    """Residual block: two reflection-padded 3x3 convolutions with instance normalization."""
    h = ReLU(InstanceNorm(ReflectConv(x, out=C, kernel=3), affine=false))
    y = x + InstanceNorm(ReflectConv(h, out=C, kernel=3), affine=false)
}

model CycleGAN(x: [N, 3, H, W]; ngf: int = 64, blocks: int = 9) -> (y: [N, 3, H, W]) {
    """
    ResNet generator of CycleGAN (`resnet_9blocks`, Johnson et al.): a 7x7 convolution, two
    stride-2 convolutions, nine residual blocks at 1/4 resolution, two fractionally-strided
    convolutions and a 7x7 convolution with tanh; images in [-1, 1], sides multiples of 4. Both
    mappings G: X -> Y and F: Y -> X use this network.
    """
    h = ReLU(InstanceNorm(ReflectConv(x, out=ngf, kernel=7), affine=false))
    h = ReLU(InstanceNorm(Conv(h, out=2 * ngf, kernel=3, stride=2, pad=:same), affine=false))
    h = ReLU(InstanceNorm(Conv(h, out=4 * ngf, kernel=3, stride=2, pad=:same), affine=false))
    for i in 0:blocks {
        h = ResnetBlock(h)
    }
    h = ConvTranspose(h, out=2 * ngf, kernel=3, stride=2, pad=1, out_pad=1)
    h = ReLU(InstanceNorm(h, affine=false))
    h = ReLU(InstanceNorm(ConvTranspose(h, out=ngf, kernel=3, stride=2, pad=1, out_pad=1),
                          affine=false))
    y = Tanh(ReflectConv(h, out=3, kernel=7))
}

model CycleGANDiscriminator(x: [N, 3, H, W]; ndf: int = 64)
    -> (logits: [N, 1, H / 8 - 2, W / 8 - 2]) {
    """
    70x70 PatchGAN discriminator D_X or D_Y with instance normalization: real-vs-fake logits of
    overlapping 70x70 patches, 30x30 patches for 256x256 images.
    """
    h = LeakyReLU(Conv(x, out=ndf, kernel=4, stride=2, pad=1), slope=0.2)
    for width in (2 * ndf, 4 * ndf) {
        h = LeakyReLU(InstanceNorm(Conv(h, out=width, kernel=4, stride=2, pad=1), affine=false),
                      slope=0.2)
    }
    h = LeakyReLU(InstanceNorm(Conv(h, out=8 * ndf, kernel=4, pad=1), affine=false), slope=0.2)
    logits = Conv(h, out=1, kernel=4, pad=1)
}
```

- **Fidelity:** faithful: generator `CycleGAN` (11,378,179 parameters, `resnet_9blocks`) and
  discriminator `CycleGANDiscriminator` (2,764,737 parameters, `basic` with instance
  normalization) of the official PyTorch code. The released `horse2zebra` generator in the export
  matches the official `ResnetGenerator` within 1.3e-5 on a smooth 256x320 test pattern and on
  noise at 128x128; the discriminator matches `NLayerDiscriminator` with random weights within
  6e-6. The training system holds `G`, `F`, `D_X` and `D_Y`; losses, the image history buffer and
  the identity loss are left out.
- **Std ops:** `Conv`, `ConvTranspose`, `Pad` (`:reflect`), `InstanceNorm` (`affine = false`),
  `ReLU`, `LeakyReLU`, `Tanh`.
- **Local layers:** `ReflectConv`, `ResnetBlock`.
- **ONNX:** both models export with `sinnd-onnx`.

## References

- **Paper:** Jun-Yan Zhu, Taesung Park, Phillip Isola, Alexei A. Efros, "Unpaired image-to-image
  translation using cycle-consistent adversarial networks", ICCV 2017,
  <https://arxiv.org/abs/1703.10593>
- **Code:** official PyTorch code <https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix>;
  original Torch code <https://github.com/junyanz/CycleGAN>
- **Reference implementation:** `ResnetGenerator` and `NLayerDiscriminator` in
  <https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/master/models/networks.py>
- **Further reading:** Justin Johnson, Alexandre Alahi, Li Fei-Fei, "Perceptual losses for
  real-time style transfer and super-resolution", ECCV 2016, <https://arxiv.org/abs/1603.08155>
