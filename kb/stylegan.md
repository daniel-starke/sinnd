---
name: StyleGAN
aliases: [Style-based generator, StyleGAN2, StyleGAN3, Alias-free GAN, ProGAN, Progressive GAN]
authors: [Tero Karras, Samuli Laine, Timo Aila]
organization: [NVIDIA]
published: 2018-12-12
venue: CVPR 2019
field: generative/image
fields: [vision/restoration]
tags: [gan, style-based-generator, mapping-network, adain, weight-demodulation, noise-injection, truncation, minibatch-std, equalized-learning-rate]
parameters:
  StyleGAN2 config F generator (1024²): 30.4M
  StyleGAN2 config F discriminator (1024²): 29.0M
compute:
  StyleGAN2 config F generator: 75.4 GMACs @ 1024²
  StyleGAN2 config F discriminator: 78.8 GMACs @ 1024²
license: CC BY-NC 4.0 (StyleGAN), NVIDIA Source Code License-NC (StyleGAN2, StyleGAN2-ADA, StyleGAN3)
sinnd: faithful
---

# StyleGAN

A style-based GAN generator: a mapping network turns the latent `z` into an intermediate latent `w`
that controls every synthesis layer through per-channel styles, while per-pixel noise adds
stochastic detail. StyleGAN (2018) set the quality bar for unconditional image synthesis (FFHQ
faces at 1024x1024); StyleGAN2 (2019) removed its artifacts with weight demodulation and a new
architecture, StyleGAN3 (2021) made it alias-free.

## Purpose and applications

Built for high-resolution unconditional image synthesis with an interpretable, disentangled latent
space: faces, cars, cats, churches, bedrooms, art. The `W` space made StyleGAN the base of
latent-space editing (InterFaceGAN, GANSpace, StyleCLIP), GAN inversion and image projection
(pSp, e4e), face reenactment, domain adaptation with few images (ADA, StyleGAN-NADA), synthetic
training data and deepfake research; the FFHQ dataset was released with it.

## Key innovations

- **Mapping network and styles** (StyleGAN): an 8-layer MLP maps `z` to `w ∈ W`; learned affine
  transforms of `w` give the styles that scale and bias the features of every layer (AdaIN), so
  coarse layers control pose and shape and fine layers color and texture; the synthesis network
  starts from a learned 4x4 constant instead of `z`.
- **Noise inputs**: per-pixel Gaussian noise with learned per-layer strength after each
  convolution produces stochastic detail (hair, freckles) without spending latent capacity.
- **Style mixing and truncation in `W`**: two latents control different layer ranges
  (mixing regularization); `w' = w̄ + ψ (w − w̄)` trades variety for quality.
- **Weight demodulation** (StyleGAN2): instead of normalizing activations (the cause of the
  "water droplet" artifacts), the convolution weights are modulated by the style and normalized
  per output channel, `w''_ijk = s_i w_ijk / sqrt(Σ (s_i w_ijk)² + ε)`.
- **No progressive growing** (StyleGAN2): a skip-connection generator (tRGB outputs summed over
  resolutions) and a residual discriminator, plus lazy R1 and path length regularization for a
  smoother `W → image` mapping.
- **Alias-free generation** (StyleGAN3): signals treated as continuous, filtered upsampling around
  nonlinearities and Fourier-feature input, so details move with the object instead of sticking
  to pixel coordinates (translation and rotation equivariance).

## Architecture

Reference variant: StyleGAN2 config F at 1024x1024 (FFHQ), as in `stylegan2-ada-pytorch`
(`--cfg=stylegan2`). The mapping network normalizes `z` to unit second moment and applies eight
512-wide dense layers with leaky ReLU (learning-rate multiplier 0.01). The synthesis network
starts from a learned constant `[512, 4, 4]` and has one block per resolution 4, 8, ..., 1024
with widths `min(32768 / res, 512)` (512 up to 64², then 256, 128, 64, 32): an upsampling
modulated 3x3 convolution (transposed convolution with stride 2 and the [1, 3, 3, 1] low-pass
filter), a modulated 3x3 convolution, each followed by noise, bias and leaky ReLU with gain √2,
and a modulated 1x1 tRGB layer without demodulation whose output is added to the upsampled image
of the block below. All 18 layers receive their style from `w` (18 copies, or different `w` for
style mixing). Every weight is stored with unit variance and scaled at run time (equalized
learning rate). The discriminator mirrors it: 1x1 fromRGB, one residual block per resolution
1024..8 (two 3x3 convolutions, the second downsampling with the low-pass filter and stride 2, a
1x1 downsampling skip, both branches scaled by √0.5), then minibatch standard deviation, a 3x3
convolution and two dense layers at 4x4.

| Stage | Operation | Output shape |
|---|---|---|
| Input | Latent `z` | `[N, 512]` |
| Mapping | Normalize, 8x (dense 512, leaky ReLU), optional truncation | `[N, 512]` |
| Constant | Learned input, repeated over the batch | `[N, 512, 4, 4]` |
| Block 4² | Modulated conv 3x3, noise, tRGB | `[N, 512, 4, 4]`, image `[N, 3, 4, 4]` |
| Blocks 8²..64² | Up modulated conv, modulated conv, tRGB; image upsampled and summed | `[N, 512, 64, 64]` |
| Blocks 128²..1024² | Same with 256, 128, 64, 32 channels | `[N, 32, 1024, 1024]` |
| Output | Sum of tRGB outputs | `[N, 3, 1024, 1024]` |
| Discriminator | fromRGB, 8 residual blocks, minibatch std, conv, dense 512, dense 1 | `[N, 1]` |

## Features

- Unconditional (class-conditional through an embedding in StyleGAN2-ADA); fixed square
  resolution of the trained network (256² to 1024²).
- Interpretable latent spaces `Z`, `W` and `W+` (one `w` per layer) for editing, mixing and
  inversion; truncation `ψ` for a quality/diversity trade-off.
- Noise inputs can be random, fixed (stored per layer) or off.
- Released networks: StyleGAN on FFHQ, CelebA-HQ, LSUN bedroom, car, cat; StyleGAN2 on FFHQ, LSUN
  car, cat, church, horse; StyleGAN2-ADA on MetFaces, AFHQ, CIFAR-10, BreCaHAD; StyleGAN3 on
  FFHQ(-U), MetFaces(-U), AFHQv2.

## Compute and data

- **Training data:** FFHQ, 70,000 Flickr face images at 1024x1024 (released with StyleGAN); LSUN
  categories, CelebA-HQ.
- **Training cost:** StyleGAN2 config F trains at 31 images/s on an NVIDIA DGX-1 (8 Tesla V100);
  9 days for FFHQ (the discriminator saw 25M images) and 13 days for LSUN car; the whole project
  used about 51 single-GPU years.
- **Results:** FID on FFHQ 1024²: Progressive GAN baseline 8.04, StyleGAN 4.40, StyleGAN2
  config F 2.84 (precision 0.689, recall 0.492 in Table 1); LSUN car 512x384: StyleGAN 3.27,
  StyleGAN2 2.32.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| ProGAN (Progressive GAN) | 2017 | Generator and discriminator grown from 4² to 1024² during training; pixel norm, minibatch std, equalized learning rate | — |
| StyleGAN | 2018 | Mapping network, AdaIN styles, constant input, noise, style mixing; progressive growing | — |
| StyleGAN2 config E / F | 2019 | Weight demodulation, skip G and residual D without growing, path length regularization; F doubles the widths at high resolutions | — |
| StyleGAN2-ADA | 2020 | Adaptive discriminator augmentation for small datasets, class conditioning; PyTorch reimplementation | — |
| StyleGAN3-T / -R | 2021 | Alias-free layers with filtered nonlinearities, Fourier-feature input; translation (T) or rotation (R) equivariance | — |
| StyleGAN-XL | 2022 | Class-conditional ImageNet synthesis with projected discriminators and StyleGAN3 | — |
| StyleGAN-T | 2023 | Text-to-image StyleGAN with a CLIP text encoder | — |

## Lineage

- **Predecessors:** [GAN](gan.md), [DCGAN](dcgan.md), ProGAN (progressive growing), AdaIN style
  transfer, [BigGAN](biggan.md) (concurrent class-conditional scaling).
- **Successors:** StyleGAN2-ADA, StyleGAN3, StyleGAN-XL, StyleGAN-T; GAN inversion and editing
  methods; diffusion models replaced GANs for most text-to-image synthesis
  ([DDPM](ddpm.md), [latent diffusion](latent-diffusion.md)).

## Strengths and weaknesses

### Strengths

- Photorealistic faces and objects in one forward pass (milliseconds per image), far faster than
  diffusion sampling.
- Disentangled `W` space: semantic editing, style mixing and smooth interpolation.
- Deterministic export: no data-dependent control flow, only convolutions and elementwise ops.

### Weaknesses

- Needs aligned, single-domain data; diversity drops on multi-class or complex scenes (ImageNet,
  text-to-image) compared with diffusion models.
- GAN training is unstable and costly at 1024² (9 days on 8 V100 for FFHQ); small datasets need
  ADA.
- StyleGAN2 textures stick to screen coordinates during interpolation (fixed by StyleGAN3);
  truncation trades diversity for quality.

## SiNND

```sinnd
import std.nn

layer FullyConnected(x: [B, I]; out: int, lr: float = 1.0, act: bool = false) -> (y: [B, out]) {
    """
    Dense layer with equalized learning rate: the stored weight is scaled by lr / sqrt(fan_in)
    and the bias by lr at run time; optional leaky ReLU (slope 0.2) with gain sqrt(2).
    """
    param weight: [out, I]
    param bias: [out]
    h = x * weight' * (lr / sqrt(1.0 * I)) .+ bias * lr
    if act {
        y = LeakyReLU(h, slope=0.2) * sqrt(2.0)
    } else {
        y = h
    }
}

layer Blur(x: [N, C, H, W]; pads: (int, int), gain: float = 1.0) -> (y: [N, C, Ho, Wo]) {
    """
    FIR low-pass filter of upfirdn2d: the separable kernel [1, 3, 3, 1] ⊗ [1, 3, 3, 1],
    normalized to sum `gain`, applied per channel with zero padding (before, after).
    """
    let Ho = H + pads[0] + pads[1] - 3
    let Wo = W + pads[0] + pads[1] - 3
    taps = const(((1, 3, 3, 1), (3, 9, 9, 3), (3, 9, 9, 3), (1, 3, 3, 1))) * (gain / 64)
    kernel = Expand(Reshape(taps, [1, 1, 4, 4]), [C, 1, 4, 4])
    y = Convolve(x, kernel, pad=(pads[0], pads[0], pads[1], pads[1]), groups=C)
}

layer Upsample(x: [N, C, H, W]) -> (y: [N, C, 2H, 2W]) {
    """
    upsample2d of upfirdn2d: zero insertion and the [1, 3, 3, 1] filter with gain 4, written as a
    depthwise transposed convolution with stride 2.
    """
    taps = const(((1, 3, 3, 1), (3, 9, 9, 3), (3, 9, 9, 3), (1, 3, 3, 1))) * (4.0 / 64)
    kernel = Expand(Reshape(taps, [1, 1, 4, 4]), [C, 1, 4, 4])
    y = ConvolveTranspose(x, kernel, stride=2, pad=1, groups=C)
}

layer ModulatedConv(x: [N, C, H, W], w: [N, D]; out: int, kernel: int, up: bool = false,
                    demodulate: bool = true) -> (y: [N, out, Ho, Wo]) {
    """
    Weight modulation and demodulation (StyleGAN2 §2.2): the affine style s = A(w) scales the
    input channels, demodulation divides every output channel by sqrt(Σ (s·W)² + 1e-8). Written
    as the unfused form of the official code (scale input, shared convolution, scale output),
    which equals a per-sample convolution with the modulated weight. `up` is the transposed
    convolution with stride 2 followed by the [1, 3, 3, 1] filter.
    """
    let Ho = ifelse(up, 2H, H)
    let Wo = ifelse(up, 2W, W)
    styles = FullyConnected(w, out=C)
    param weight: [out, C, kernel, kernel]
    h = x .* Reshape(styles, [N, C, 1, 1])
    if up {
        h = ConvolveTranspose(h, Rearrange(weight, [out, C, Kh, Kw], [C, out, Kh, Kw]), stride=2)
        h = Blur(h, pads=(1, 1), gain=4.0)
    } else {
        h = Convolve(h, weight, pad=kernel ÷ 2)
    }
    if demodulate {
        energy = (styles .* styles) * Sum(weight .* weight, axes=(2, 3))'
        y = h ./ Reshape(sqrt(energy .+ 1e-8), [N, out, 1, 1])
    } else {
        y = h * (1 / sqrt(1.0 * C * kernel * kernel))
    }
}

layer SynthesisLayer(x: [N, C, H, W], w: [N, D]; out: int, up: bool = false,
                     noise: enum(:random, :const, :none) = :random) -> (y: [N, out, Ho, Wo]) {
    """
    Modulated 3x3 convolution, per-pixel noise B scaled by a learned strength, bias and leaky
    ReLU with gain sqrt(2).
    """
    let Ho = ifelse(up, 2H, H)
    let Wo = ifelse(up, 2W, W)
    h = ModulatedConv(x, w; out, kernel=3, up)
    param noise_strength: []
    param bias: [out]
    if noise == :random {
        h = h .+ random_normal_like(h[:, 0:1, :, :]) .* noise_strength
    } else if noise == :const {
        state noise_const: [Ho, Wo]
        h = h .+ noise_const .* noise_strength
    }
    y = LeakyReLU(h .+ Reshape(bias, [out, 1, 1]), slope=0.2) * sqrt(2.0)
}

layer ToRGB(x: [N, C, H, W], w: [N, D]) -> (y: [N, 3, H, W]) {
    """Modulated 1x1 convolution to RGB without demodulation, plus bias."""
    param bias: [3]
    y = ModulatedConv(x, w, out=3, kernel=1, demodulate=false) .+ Reshape(bias, [3, 1, 1])
}

layer MappingNetwork(z: [N, Z]; w_dim: int = 512, layers: int = 8, psi: float = 1.0)
    -> (w: [N, w_dim]) {
    """
    Mapping network f: z normalized to unit second moment, eight dense layers with leaky ReLU
    and learning-rate multiplier 0.01; truncation trick w' = w_avg + ψ (w - w_avg) for ψ != 1.
    """
    h = z ./ Reshape(sqrt(Mean(z .* z, axes=(1,)) .+ 1e-8), [N, 1])
    for i in 0:layers {
        h = FullyConnected(h, out=w_dim, lr=0.01, act=true)
    }
    if psi != 1.0 {
        state w_avg: [w_dim]
        w = w_avg .+ psi * (h .- w_avg)
    } else {
        w = h
    }
}

model StyleGAN2(z: [N, z_dim]; z_dim: int = 512, w_dim: int = 512, resolution: int = 1024,
                psi: float = 1.0, noise: enum(:random, :const, :none) = :random)
    -> (img: [N, 3, resolution, resolution]) {
    """
    StyleGAN2 config F generator (FFHQ 1024x1024): mapping network, learned 4x4 constant, one
    synthesis block per resolution 4..1024 (upsampling modulated convolution, modulated
    convolution, noise), skip architecture that sums upsampled tRGB outputs. Widths
    min(32768 / res, 512); every layer gets the same w (no style mixing).
    """
    w = MappingNetwork(z; w_dim, psi)
    param constant: [512, 4, 4]
    x = Expand(Reshape(constant, [1, 512, 4, 4]), [N, 512, 4, 4])
    x = SynthesisLayer(x, w; out=512, noise)
    img = ToRGB(x, w)
    let blocks = floor(log(1.0 * resolution) / log(2.0) + 0.5) - 2
    for b in 1:blocks + 1 {
        let width = min(32768 ÷ 2^(b + 2), 512)
        x = SynthesisLayer(x, w; out=width, up=true, noise)
        x = SynthesisLayer(x, w; out=width, noise)
        img = Upsample(img) + ToRGB(x, w)
    }
}

layer EqualizedConv(x: [N, C, H, W]; out: int, kernel: int, down: bool = false,
                    use_bias: bool = true, act: bool = true, gain: float = 1.0)
    -> (y: [N, out, Ho, Wo]) {
    """
    Convolution with equalized learning rate (weight scaled by 1 / sqrt(fan_in)); `down` blurs
    with [1, 3, 3, 1] and halves the resolution (stride 2, or subsampling for 1x1 kernels);
    bias, leaky ReLU with gain sqrt(2) and an extra `gain`.
    """
    let Ho = ifelse(down, H ÷ 2, H)
    let Wo = ifelse(down, W ÷ 2, W)
    param weight: [out, C, kernel, kernel]
    scaled = weight * (1 / sqrt(1.0 * C * kernel * kernel))
    if down && kernel == 1 {
        b = Blur(x, pads=(1, 1))
        h = Convolve(b[:, :, 0:2:end, 0:2:end], scaled)
    } else if down {
        h = Convolve(Blur(x, pads=(2, 2)), scaled, stride=2)
    } else {
        h = Convolve(x, scaled, pad=kernel ÷ 2)
    }
    if use_bias {
        param bias: [out]
        h = h .+ Reshape(bias, [out, 1, 1])
    }
    if act {
        y = LeakyReLU(h, slope=0.2) * (sqrt(2.0) * gain)
    } else {
        y = h * gain
    }
}

layer MinibatchStd(x: [N, C, H, W]; group_size: int) -> (y: [N, C + 1, H, W]) {
    """
    Minibatch standard deviation: for groups of `group_size` samples (strided over the batch) the
    standard deviation of every feature, averaged to one extra channel.
    """
    g = Reshape(x, [group_size, _, 1, C, H, W])
    centered = g .- Mean(g, axes=(0,))
    deviation = Mean(sqrt(Mean(centered .* centered, axes=(0,)) .+ 1e-8), axes=(2, 3, 4))
    s = Reshape(Expand(Reshape(deviation, [1, _, 1, 1, 1]), [group_size, N / group_size, 1, H, W]),
                [N, 1, H, W])
    y = Concat(x, s, axis=1)
}

model StyleGAN2Discriminator(img: [N, 3, resolution, resolution]; resolution: int = 1024,
                             group_size: int = 4) -> (logits: [N, 1]) {
    """
    StyleGAN2 config F residual discriminator: fromRGB, one residual block per resolution
    1024..8 (3x3 convolution, downsampling 3x3 convolution, 1x1 downsampling skip, both scaled by
    sqrt(0.5)), then minibatch standard deviation, a 3x3 convolution and two dense layers at
    4x4. The batch is a multiple of `group_size`.
    """
    let blocks = floor(log(1.0 * resolution) / log(2.0) + 0.5) - 2
    x = EqualizedConv(img, out=min(32768 ÷ resolution, 512), kernel=1)
    for b in 0:blocks {
        let res = resolution ÷ 2^b
        let tmp = min(32768 ÷ res, 512)
        let width = min(32768 ÷ (res ÷ 2), 512)
        skip = EqualizedConv(x, out=width, kernel=1, down=true, use_bias=false, act=false,
                             gain=sqrt(0.5))
        h = EqualizedConv(x, out=tmp, kernel=3)
        x = skip + EqualizedConv(h, out=width, kernel=3, down=true, gain=sqrt(0.5))
    }
    x = EqualizedConv(MinibatchStd(x; group_size), out=512, kernel=3)
    logits = FullyConnected(FullyConnected(Flatten(x), out=512, act=true), out=1)
}
```

- **Fidelity:** faithful: StyleGAN2 config F generator `StyleGAN2` (30,370,060 parameters at
  1024²) and residual discriminator `StyleGAN2Discriminator` (29,012,513 parameters) of
  `stylegan2-ada-pytorch` (`--cfg=stylegan2`, no class conditioning, fp32, no clamping). Weights
  are the stored equalized-learning-rate tensors, scaled at run time; the bias of the affine style
  layers is part of the weights (initialized to 1). Modulation and demodulation are written in the
  unfused form of the official code (input scaled by the styles, convolution with the shared
  weight, output scaled by the demodulation coefficients), which equals the per-sample modulated
  convolution; the upsampling convolution is a transposed convolution with stride 2
  (`ConvolveTranspose`) followed by the [1, 3, 3, 1] filter (upfirdn2d), and the image upsampling
  a depthwise transposed convolution with that filter. With random weights at 128²
  (`-D resolution=128`, fixed noise, `psi = 0.7`) the export matches an own torch transcription
  of the official code (fused grouped convolutions, upfirdn2d reference) within 1.3e-5, the discriminator within 8e-7 (batch 8). Style mixing,
  truncation cutoff and the training losses (non-saturating loss, R1, path length) are left out;
  the released networks are Python pickles and were not loaded. Compute counted with
  `FlopCounterMode` on the transcription, the low-pass filters included.
- **Std ops:** `Convolve`, `ConvolveTranspose`, `MatMul`, `Reshape`, `Rearrange`,
  `Expand`, `Concat`, `Flatten`, `Sum`, `Mean`, `LeakyReLU`, `random_normal_like`, `const`.
- **Local layers:** `FullyConnected`, `Blur`, `Upsample`, `ModulatedConv`, `SynthesisLayer`,
  `ToRGB`, `MappingNetwork`, `EqualizedConv`, `MinibatchStd`.
- **ONNX:** both models export with `sinnd-onnx`; the default random noise exports as
  `RandomNormalLike` (onnxruntime runs it with `--opset 21`), `-D noise=:const` uses the stored
  noise maps.

## References

- **Paper:** Tero Karras, Samuli Laine, Timo Aila, "A style-based generator architecture for
  generative adversarial networks", CVPR 2019, <https://arxiv.org/abs/1812.04948>; Tero Karras,
  Samuli Laine, Miika Aittala, Janne Hellsten, Jaakko Lehtinen, Timo Aila, "Analyzing and
  improving the image quality of StyleGAN", CVPR 2020, <https://arxiv.org/abs/1912.04958>
- **Code:** <https://github.com/NVlabs/stylegan>, <https://github.com/NVlabs/stylegan2>
- **Reference implementation:** `Generator` and `Discriminator` in
  <https://github.com/NVlabs/stylegan2-ada-pytorch/blob/main/training/networks.py>
- **Further reading:** Tero Karras, Timo Aila, Samuli Laine, Jaakko Lehtinen, "Progressive growing
  of GANs for improved quality, stability, and variation", ICLR 2018,
  <https://arxiv.org/abs/1710.10196>; Tero Karras, Miika Aittala, Samuli Laine, Erik Härkönen,
  Janne Hellsten, Jaakko Lehtinen, Timo Aila, "Alias-free generative adversarial networks",
  NeurIPS 2021, <https://arxiv.org/abs/2106.12423>; StyleGAN3 code
  <https://github.com/NVlabs/stylegan3>
