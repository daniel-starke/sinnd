---
name: Denoising Diffusion Probabilistic Models
aliases: [DDPM, denoising diffusion]
authors: [Jonathan Ho, Ajay Jain, Pieter Abbeel]
organization: [UC Berkeley]
published: 2020-06-19
venue: NeurIPS 2020
field: generative/image
fields: [generative/video, speech, science]
tags: [diffusion, denoising, u-net, group-normalization, self-attention, variational-bound, denoising-score-matching, ancestral-sampling, unconditional]
parameters:
  CIFAR-10: 35.7M
  LSUN / CelebA-HQ (256x256): 114M
  LSUN Bedroom (large): 256M
compute:
  CIFAR-10 U-Net: 6.2 GMACs @ 32²
  CIFAR-10 sampling: 6.2 TMACs for 1000 steps @ 32²
license: Apache-2.0 (released CIFAR-10 weights)
sinnd: faithful
---

# Denoising Diffusion Probabilistic Models

A diffusion model generates data by reversing a fixed noising process: a U-Net learns to predict the
noise added at each of 1000 steps, and ancestral sampling walks the chain back from Gaussian noise
to an image. DDPM (2020) made that recipe work by training on a simplified noise-prediction loss
connected to denoising score matching. It reached FID 3.17 on unconditional CIFAR-10 and is the base
of the diffusion models that followed.

## Purpose and applications

Diffusion models had been known since Sohl-Dickstein et al. (2015) as latent-variable models trained
with a variational bound, but nobody had shown that they can generate high-quality samples. DDPM
shows that a particular parameterization and loss, both related to denoising score matching, turn
the same model into a strong image generator: predict the noise `ε` with a U-Net, weight all steps
equally in the objective `L_simple`, and sample with 1000 small Gaussian denoising steps. Denoising
diffusion is the generator behind text-to-image systems (GLIDE, DALL·E 2, Imagen, Stable Diffusion),
and it is used for image editing and super-resolution, video and audio synthesis, protein structures
(AlphaFold 3) and robot actions.

## Key innovations

- **Simplified noise-prediction objective**: the variational bound is replaced by
  `L_simple = E_{t,x0,ε} ‖ε − ε_θ(√ᾱ_t x0 + √(1−ᾱ_t) ε, t)‖²`, which drops the weights of the bound
  and so emphasizes the steps with more noise. On CIFAR-10 it improves the FID from 13.51 (the same
  network with the weighted bound) to 3.17.
- **Connection to score matching**: with this parameterization, the bound is denoising score
  matching over many noise levels, and sampling resembles annealed Langevin dynamics with the score
  `−ε_θ`.
- **Time-conditioned U-Net**: one network with the backbone of PixelCNN++ (a U-Net of Wide ResNet
  blocks) serves all steps; group normalization replaces weight normalization, the sinusoidal
  embedding of `t` is added in every residual block, and self-attention works at 16x16.
- **Fixed variances**: the reverse process learns only the mean; its variance is `β_t` (or the
  posterior variance, with similar results), since learned variances made the training unstable.
- **Diffusion as progressive lossy decoding**: the variational bound is a lossless codelength (at
  most 3.75 bits/dim on CIFAR-10), of which more than half describes imperceptible distortions;
  decoding step by step generalizes autoregressive decoding to an order that no permutation of
  pixels has.

## Architecture

Reference variant: the unconditional CIFAR-10 model (`unet2d16b2`), 32x32 RGB. A 3x3 convolution
maps to 128 channels; four resolutions (32², 16², 8², 4²) with two residual blocks each, widths 128,
256, 256 and 256. Every residual block applies GroupNorm (32 groups, `eps = 1e-6`), Swish and a 3x3
convolution, adds the projection of the time embedding to every channel, then GroupNorm, Swish and a
second 3x3 convolution, plus a 1x1 shortcut where the width changes. Self-attention (GroupNorm, 1x1
q/k/v, one head over the 256 spatial positions, scale `C^-1/2`, 1x1 projection) follows every block
at 16x16, and the middle block is residual-attention-residual. Downsampling is a 3x3 convolution of
stride 2 (TF `SAME` padding), upsampling nearest 2x followed by a 3x3 convolution. The time
embedding is the 128-dim sinusoidal embedding (`sin`, `cos`, frequencies `10000^(-i/63)`), projected
by two dense layers of 512 with Swish between them. The up path concatenates the skipped features,
three blocks per resolution; the output is GroupNorm, Swish and a 3x3 convolution to the three noise
channels. Sampling starts from `x_T ~ N(0, I)` and applies `x_{t-1} = mean_t + √β_t ε` (no noise at
`t = 0`) for `t = T-1 ... 0`, with `T = 1000` and the linear schedule `β_1 = 1e-4` to `β_T = 0.02`.

| Stage | Operation | Output shape |
|---|---|---|
| Input | `x_t` and the step `t`, image in [-1, 1] | `[N, 3, 32, 32]`, `[N]` |
| Time embedding | sinusoidal 128, dense 512, Swish, dense 512 | `[N, 512]` |
| Stem | 3x3 convolution to 128 | `[N, 128, 32, 32]` |
| Level 0 | 2 residual blocks, 128 channels, downsample | `[N, 128, 16, 16]` |
| Level 1 | 2 residual blocks + attention, 256, downsample | `[N, 256, 8, 8]` |
| Level 2 | 2 residual blocks, 256, downsample | `[N, 256, 4, 4]` |
| Level 3 | 2 residual blocks, 256 | `[N, 256, 4, 4]` |
| Middle | residual, attention, residual | `[N, 256, 4, 4]` |
| Up 3, 2, 1 | 3 blocks per level with skips; attention at 16x16 | `[N, 256, 16, 16]` |
| Up 0 | 3 blocks with skips, 128 channels | `[N, 128, 32, 32]` |
| Output | GroupNorm, Swish, 3x3 convolution to `ε` | `[N, 3, 32, 32]` |

## Features

- Unconditional 32x32 RGB generation; the same U-Net with six resolutions (114M parameters) for
  CelebA-HQ and LSUN 256x256, and a 256M variant with more filters.
- 1000 network evaluations per sample; every step also gives an estimate of the clean image.
- Images are in [-1, 1] during sampling.
- No conditioning on classes or text; class conditioning and classifier guidance are later work.
- Released checkpoints for CIFAR-10, CelebA-HQ, LSUN Bedroom, Church and Cat: the official
  TensorFlow weights and their PyTorch conversions `google/ddpm-*`.

## Compute and data

- **Training data:** CIFAR-10 (50,000 training images, no labels); CelebA-HQ and LSUN
  Bedroom/Church/Cat at 256x256 for the larger models.
- **Training cost:** on a TPU v3-8, CIFAR-10: batch size 128, 21 steps/s, 800k steps (10.6 h);
  256x256: batch size 64, 2.2 steps/s, 0.5M (CelebA-HQ), 2.4M (Bedroom), 1.8M (Cat) and 1.2M
  (Church) steps. Adam with a learning rate of 2e-4 (2e-5 at 256x256), weight averaging with 0.9999,
  dropout 0.1 on CIFAR-10.
- **Results:** unconditional CIFAR-10: Inception score 9.46 and FID 3.17 (StyleGAN2 + ADA: 9.74 and
  3.26), NLL ≤ 3.75 bits/dim (3.72 on the training set). LSUN 256x256: FID 6.36 on Bedroom (4.90
  with the 256M model), 7.89 on Church, 19.75 on Cat. Sampling: 256 CIFAR images in 17 s on a TPU
  v3-8, 128 256x256 images in 300 s.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| NCSN | 2019 | Score-based model with annealed Langevin dynamics; same denoising idea, no variational bound | — |
| DDIM | 2020 | Non-Markovian, optionally deterministic sampling with the same network in 10 to 50 times fewer steps | — |
| Score SDE | 2020 | Diffusion in continuous time as a stochastic differential equation; predictor-corrector samplers | — |
| Improved DDPM | 2021 | Cosine schedule and learned variances: better likelihoods, sampling in far fewer steps | — |
| Classifier guidance | 2021 | Gradient of a classifier steers the reverse process; class-conditional sampling | — |
| Latent diffusion / Stable Diffusion | 2021 | Diffusion in the latent space of a VAE instead of pixels | [Latent diffusion](latent-diffusion.md) |
| DiT | 2022 | Transformer denoiser with adaLN modulation instead of a U-Net | [Diffusion Transformer](diffusion-transformer.md) |
| EDM | 2022 | Preconditioned networks, a second-order sampler and a new choice of noise levels | — |
| Consistency models | 2023 | One- or few-step generation, distilled from a diffusion model or trained alone | [Consistency model](consistency-model.md) |

## Lineage

- **Predecessors:** Sohl-Dickstein, Weiss, Maheswaranathan and Ganguli, "Deep Unsupervised Learning
  using Nonequilibrium Thermodynamics" (2015), which introduced the forward and reverse diffusion
  chain; NCSN (Song and Ermon, 2019), denoising score matching with Langevin sampling;
  [PixelCNN++](pixelcnn.md) (the backbone of the U-Net); the sinusoidal embedding of the
  [Transformer](transformer.md).
- **Successors:** DDIM and Improved DDPM, guided diffusion, GLIDE, [Imagen](imagen.md),
  [Latent diffusion](latent-diffusion.md), [Diffusion Transformer](diffusion-transformer.md),
  [Consistency models](consistency-model.md), [Diffusion policy](diffusion-policy.md) (robot
  actions), [TimeGrad](timegrad.md) and [CSDI](csdi.md) (time series).

## Strengths and weaknesses

### Strengths

- Stable, simple training: a plain regression on noise, no adversarial game, no auxiliary
  discriminator, one loss.
- The best FID on unconditional CIFAR-10 at its publication, and a bound on the likelihood.
- One network of moderate size serves all steps; the step enters through a small embedding, which
  later models extend by a class or a text.

### Weaknesses

- 1000 sequential forward passes per sample, where a GAN or VAE needs one; faster samplers (DDIM)
  and distillation came later.
- The log likelihood is not competitive with other likelihood-based models (3.75 bits/dim on
  CIFAR-10 against 2.80 of the Sparse Transformer).
- On LSUN at 256x256 its FID stays behind StyleGAN and StyleGAN2.
- The network works on pixels, so cost grows with the resolution; latent diffusion avoids this.

## SiNND

```sinnd
import std.nn

# --- the denoising U-Net ---

layer ResidualBlock(x: [N, C, H, W], temb: [N, E]; out: int) -> (y: [N, out, H, W]) {
    """
    GroupNorm, Swish and a 3x3 convolution, twice, with the projected time embedding added to
    every channel in between, plus the input (1x1 convolution if `C != out`).
    """
    h = Conv(SiLU(GroupNorm(x, groups=32, eps=1e-6)); out, kernel=3, pad=:same)
    h = h .+ Reshape(Linear(SiLU(temb); out), [N, out, 1, 1])
    h = Conv(SiLU(GroupNorm(h, groups=32, eps=1e-6)); out, kernel=3, pad=:same)
    if C == out {
        y = x + h
    } else {
        y = Conv(x; out, kernel=1) + h
    }
}

layer AttentionBlock(x: [N, C, H, W]) -> (y: [N, C, H, W]) {
    """One attention head over the spatial positions, added to the input."""
    h = GroupNorm(x, groups=32, eps=1e-6)
    q = Rearrange(Conv(h, out=C, kernel=1), [N, C, H, W], [N, (H, W), C])
    k = Rearrange(Conv(h, out=C, kernel=1), [N, C, H, W], [N, (H, W), C])
    v = Rearrange(Conv(h, out=C, kernel=1), [N, C, H, W], [N, (H, W), C])
    a = Rearrange(ScaledDotProductAttention(q, k, v), [N, (H, W), C], [N, C, H, W])
    y = x + Conv(a, out=C, kernel=1)
}

layer Downsample(x: [N, C, H, W]) -> (y: [N, C, H / 2, W / 2]) {
    """3x3 convolution with stride 2, the right and bottom border padded by one."""
    y = Conv(Pad(x, pads=(0, 0, 0, 0, 0, 0, 1, 1)), out=C, kernel=3, stride=2)
}

layer Upsample(x: [N, C, H, W]) -> (y: [N, C, 2H, 2W]) {
    """Nearest-neighbor 2x upsampling followed by a 3x3 convolution."""
    y = Conv(Resize(x, scale=(2, 2)), out=C, kernel=3, pad=:same)
}

layer UNet(x: [N, C, S, S], t: [N]; ch: int, multipliers: (int...)) -> (eps: [N, C, S, S]) {
    """
    Predicts the noise in `x` at step `t`. Every resolution has two residual blocks on the way
    down and three on the way up, `multipliers[level] * ch` wide, each followed by self-attention
    at the resolution 16x16. The blocks on the way up also get the feature maps of the way down
    (the first convolution, the blocks and the downsampled maps), the last one first.
    """
    let levels = len(multipliers)
    temb = Linear(TimestepEmbedding(t, dim=ch, order=:sin_cos, shift=1.0), out=4 * ch)
    temb = Linear(SiLU(temb), out=4 * ch)
    h = x
    skips = for i in 0:3levels {
        let level = i ÷ 3
        if i == 0 {
            h = Conv(h, out=ch, kernel=3, pad=:same)
        } else if i % 3 == 0 {
            h = Downsample(h)
        } else {
            h = ResidualBlock(h, temb, out=multipliers[level] * ch)
            if S / 2^level == 16 {
                h = AttentionBlock(h)
            }
        }
        yield h
    }
    h = ResidualBlock(h, temb, out=multipliers[levels - 1] * ch)
    h = ResidualBlock(AttentionBlock(h), temb, out=multipliers[levels - 1] * ch)
    for i in 0:3levels {
        let from = 3levels - 1 - i
        let level = from ÷ 3
        h = ResidualBlock(Concat(h, skips[from], axis=1), temb, out=multipliers[level] * ch)
        if S / 2^level == 16 {
            h = AttentionBlock(h)
        }
        if from % 3 == 0 && level > 0 {
            h = Upsample(h)
        }
    }
    eps = Conv(SiLU(GroupNorm(h, groups=32, eps=1e-6)), out=C, kernel=3, pad=:same)
}

model DDPMDenoiser(x: [N, 3, size, size], t: [N]; size: int = 32, ch: int = 128,
                   multipliers: (int...) = (1, 2, 2, 2))
    -> (eps: [N, 3, size, size]) {
    """
    The U-Net of the CIFAR-10 model: the noise in the images `x` at the steps `t` (0 to 999). The
    models for 256x256 images have `multipliers=(1, 1, 2, 2, 4, 4)`.
    """
    eps = UNet(x, t; ch, multipliers)
}

# --- ancestral sampling ---

model DDPM(noise: [N, 3, size, size]; size: int = 32, ch: int = 128,
           multipliers: (int...) = (1, 2, 2, 2), steps: int = 1000, beta_first: float = 1.0e-4,
           beta_last: float = 0.02)
    -> (sample: [N, 3, size, size]) {
    """
    Draws CIFAR-10 images in [-1, 1] from Gaussian noise with `steps` ancestral steps. A step
    predicts the noise, the clean image from it (clipped to [-1, 1]), and draws the next image
    from a Gaussian with the mean of the posterior `q(x_t-1 | x_t, x_0)` and the variance `β_t`;
    the last step adds no noise. The coefficients of all steps are constants of the linear
    schedule of `β`.
    """
    let betas = for t in 0:steps {
        yield beta_first + (beta_last - beta_first) * t / (steps - 1)
    }
    let logs = for beta in betas { yield log(1.0 - beta) }
    let (to_clean, from_noise, mean_clean, mean_x, sigma) = for t in 0:steps {
        let alpha_bar = exp(sum(logs[0:t + 1]))
        let previous = alpha_bar / (1.0 - betas[t])
        yield (sqrt(1.0 / alpha_bar), sqrt(1.0 / alpha_bar - 1.0),
               betas[t] * sqrt(previous) / (1.0 - alpha_bar),
               (1.0 - previous) * sqrt(1.0 - betas[t]) / (1.0 - alpha_bar),
               ifelse(t > 0, sqrt(betas[t]), 0.0))
    }
    let predict = UNet(; ch, multipliers)
    x = noise
    scan (t, a, b, c, d, s) in (arange(steps, step=1.0), const(to_clean), const(from_noise),
                                const(mean_clean), const(mean_x), const(sigma)), reverse=true {
        eps = predict(x, Expand(t, [N]))
        clean = min(max(a .* x - b .* eps, -1.0), 1.0)
        x = c .* clean + d .* x + s .* random_normal_like(x)
    }
    sample = x
}
```

- **Fidelity:** faithful: the unconditional CIFAR-10 model (`unet2d16b2`), 35,746,307 parameters as
  in the released checkpoint; with `multipliers=(1, 1, 2, 2, 4, 4)` and `size=256` it is the model
  of CelebA-HQ and LSUN (113,673,219 parameters). With the released weights, `DDPMDenoiser` matches
  `UNet2DModel` of `diffusers` within 9.5e-6 at the steps 0, 1, 137, 500 and 999. `DDPM` is the
  official `p_sample_loop` with `T = 1000`, the linear schedule, clipped `x_0` and the variance
  `β_t` (`fixedlarge`): its coefficients equal those of the official code, which computes them with
  64 bits, and with the same random numbers the image after all 1000 steps matches a transcription
  of the loop around `UNet2DModel` within 1.7e-6.
- **Left out:** dropout, the average of the weights and the training losses (training only), and the
  decoder for the likelihood. Steps are floats, the official code uses integers. Compute counted
  with `FlopCounterMode` on `UNet2DModel`.
- **Std ops:** `Conv`, `SiLU`, `GroupNorm`, `Reshape`, `Linear`, `Rearrange`,
  `ScaledDotProductAttention`, `Pad`, `Resize`, `TimestepEmbedding`, `Concat`, `sqrt`, `arange`,
  `const`, `Expand`, `min`, `max`, `random_normal_like`.
- **Local layers:** `ResidualBlock`, `AttentionBlock`, `Downsample`, `Upsample`, `UNet`.
- **ONNX:** both models export with `sinnd-onnx`; the steps of `DDPM` are one `Scan` whose body
  holds the U-Net (506 nodes). onnxruntime has no kernel for the opset 22 version of
  `RandomNormalLike`, so `DDPM` runs there with `--opset 21` or lower.

## References

- **Paper:** Jonathan Ho, Ajay Jain, Pieter Abbeel, "Denoising Diffusion Probabilistic Models",
  NeurIPS 2020, <https://arxiv.org/abs/2006.11239>
- **Code:** <https://github.com/hojonathanho/diffusion> (TensorFlow 1.15; the repository has no
  license file)
- **Reference implementation:** `UNet2DModel` and `DDPMScheduler` of
  <https://github.com/huggingface/diffusers>; weights
  <https://huggingface.co/google/ddpm-cifar10-32> (Apache-2.0)
- **Further reading:** Jascha Sohl-Dickstein et al., "Deep Unsupervised Learning using
  Nonequilibrium Thermodynamics", 2015, <https://arxiv.org/abs/1503.03585>; Yang Song, Stefano
  Ermon, "Generative Modeling by Estimating Gradients of the Data Distribution", 2019,
  <https://arxiv.org/abs/1907.05600>; Jiaming Song, Chenlin Meng, Stefano Ermon, "Denoising
  Diffusion Implicit Models", 2020, <https://arxiv.org/abs/2010.02502>; Yang Song et al.,
  "Score-Based Generative Modeling through Stochastic Differential Equations", 2020,
  <https://arxiv.org/abs/2011.13456>; Alex Nichol, Prafulla Dhariwal, "Improved Denoising Diffusion
  Probabilistic Models", 2021, <https://arxiv.org/abs/2102.09672>
