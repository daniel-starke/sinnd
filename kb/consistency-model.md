---
name: Consistency Models
aliases: [Consistency Model, CM, consistency distillation, consistency training]
authors: [Yang Song, Prafulla Dhariwal, Mark Chen, Ilya Sutskever]
organization: [OpenAI]
published: 2023-03-02
venue: ICML 2023
field: generative/image
fields: [vision/restoration]
tags: [diffusion, distillation, one-step, few-step, probability-flow-ode, self-consistency, u-net, class-conditional]
parameters:
  ImageNet 64x64: 296M
compute:
  ImageNet 64x64: 110 GMACs per evaluation @ 64²
license: MIT
sinnd: faithful
---

# Consistency Models

A consistency model learns the map from any point of a diffusion model's probability-flow ODE
trajectory directly to the image at its start, so one network evaluation turns noise into an image,
and a few more improve it. It is trained either by distilling a pretrained diffusion model or on its
own; distilled, it beat earlier distillation methods in one and two steps, with FIDs of 3.55 and
2.93 on CIFAR-10.

## Purpose and applications

Diffusion models need tens to thousands of network evaluations per image, since they solve an ODE or
SDE in small steps. Faster ODE solvers still need more than 10 evaluations for good samples, and
most distillation methods need a large dataset of samples of the diffusion model; progressive
distillation avoids that, but halves the steps in several stages.

A consistency model learns a function `f(x, t)` that is constant along each trajectory of the ODE:
all points of a trajectory map to its start, the clean image. One evaluation at the highest noise
level gives a sample; more evaluations with noise added between them trade compute for quality.
Consistency distillation (CD) trains the function with a pretrained diffusion model, consistency
training (CT) without one. The idea is the base of few-step samplers for text-to-image models, such
as latent consistency models.

## Key innovations

- **Self-consistency as the training objective**: the outputs for two adjacent points of the same
  trajectory shall be equal. The target comes from a slowly moving average of the network, as in
  deep Q-learning and momentum contrastive learning.
- **Boundary condition by parameterization**: `f(x, σ) = c_skip(σ) x + c_out(σ) F(x, σ)` with
  `c_skip = 1` and `c_out = 0` at the smallest noise level, so `f(x, σ_min) = x` holds for every
  network `F`; without it, a constant function would be a trivial solution.
- **Two ways to train**: CD gets the adjacent point from one step of an ODE solver with the
  pretrained diffusion model; CT replaces it by the same image with the same noise at a lower level,
  which is an unbiased estimate, so consistency models are a family of generative models of their
  own.
- **Multistep sampling**: the clean image gets new noise up to a lower level and is predicted again;
  the levels are found by a ternary search for the best FID.
- **Zero-shot editing**: changes of the multistep sampler give inpainting, colorization,
  super-resolution, stroke-guided generation and interpolation without training for them.

## Architecture

Reference variant: the class-conditional model for ImageNet 64x64 (`cd_imagenet64_l2`). The network
is the U-Net of guided diffusion (ADM): 192 base channels, four levels of widths 192, 384, 576 and
768, three residual blocks per level, self-attention with 64 channels per head at the resolutions
32, 16 and 8, and residual blocks that also halve and double the resolution. The embeddings of the
noise level and of the class are added and scale and shift the second normalization of every
residual block. The input is divided by `√(σ² + 0.25)`, the network gets `250 log σ` as its time,
and its output is mixed with the input by `c_skip` and `c_out`.

| Stage | Operation | Output shape |
|---|---|---|
| Input | noisy image, noise level, class | `[N, 3, 64, 64]`, `[N]`, `[N]` |
| Embedding | sinusoidal 192, Linear 768, SiLU, Linear 768, plus class embedding | `[N, 768]` |
| Stem | 3x3 convolution | `[N, 192, 64, 64]` |
| Level 0 | 3 residual blocks, downsampling block | `[N, 192, 32, 32]` |
| Level 1 | 3x residual block + attention, downsampling block | `[N, 384, 16, 16]` |
| Level 2 | 3x residual block + attention, downsampling block | `[N, 576, 8, 8]` |
| Level 3 | 3x residual block + attention | `[N, 768, 8, 8]` |
| Middle | residual block, attention, residual block | `[N, 768, 8, 8]` |
| Up 3, 2, 1, 0 | 4 residual blocks per level with skips, attention at levels 3 to 1 | `[N, 192, 64, 64]` |
| Output | GroupNorm, SiLU, 3x3 convolution; mixed with the input | `[N, 3, 64, 64]` |

Sampling starts from noise with the standard deviation 80. For two steps, the released settings
evaluate the model at the levels 80 and 1.38, the entries 0 and 22 of 40 levels between 80 and
0.002; predictions are clipped to [-1, 1].

## Features

- One evaluation per image, or a few for better quality, with the same weights.
- The same noise gives similar images as the diffusion model with an ODE sampler, which allows
  interpolation and editing in the space of the noise.
- Released models for ImageNet 64x64 (class-conditional) and LSUN Bedroom and Cat 256x256, trained
  by CD (with the ℓ2 and the LPIPS metric) and by CT, together with their diffusion models.

## Compute and data

- **Training data:** CIFAR-10, ImageNet 64x64, LSUN Bedroom and Cat 256x256. The diffusion models
  for distillation are EDMs that the authors trained themselves.
- **Training cost:** CD on ImageNet 64x64: 600k iterations with batch size 2048 on 64 A100 GPUs,
  learning rate 8e-6, 40 noise levels with Heun's solver, weight average 0.999943. CIFAR-10: 800k
  iterations with batch size 512 on 8 GPUs, learning rate 4e-4, 18 levels.
- **Results (FID, one and two steps):** CD: CIFAR-10 3.55 and 2.93, ImageNet 64x64 6.20 and 4.70,
  LSUN Bedroom 7.80 and 5.22, LSUN Cat 11.0 and 8.84. CT: CIFAR-10 8.70 and 5.83, ImageNet 64x64
  13.0 and 11.1. Progressive distillation: ImageNet 64x64 15.39 and 8.95. The EDM teachers need 35
  steps for 2.04 on CIFAR-10 and 79 for 2.44 on ImageNet 64x64.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Progressive distillation | 2022 | Predecessor: a student learns to do two sampling steps in one, repeated in stages | — |
| Consistency training (CT) | 2023 | The same network trained without a diffusion model | — |
| Latent consistency model | 2023 | Distilled from guided latent diffusion models; the guidance scale is an input | [Latent diffusion](latent-diffusion.md) |
| Improved consistency training (iCT) | 2023 | No moving average for the target, pseudo-Huber loss, new noise schedule: FID 2.51 on CIFAR-10 in one step | — |
| sCM | 2024 | Continuous-time consistency models with a simplified parameterization, up to 1.5B parameters at 512x512 | — |

## Lineage

- **Predecessors:** [DDPM](ddpm.md) and score-based generative models (the probability-flow ODE),
  EDM (noise levels, preconditioning and teachers), guided diffusion (the U-Net), progressive
  distillation.
- **Successors:** latent consistency models for [latent diffusion](latent-diffusion.md), improved
  consistency training, sCM.

## Strengths and weaknesses

### Strengths

- One or two evaluations instead of tens: with two steps, CD is close to the diffusion model it was
  distilled from (2.93 against 2.04 on CIFAR-10).
- The network is that of the diffusion model; only the mixing with the input changes.
- CD needs no dataset of generated samples and is better than progressive distillation in almost all
  settings.
- CT needs no diffusion model and beats other one-step models that are not adversarial on CIFAR-10.

### Weaknesses

- One step costs quality: 6.20 against 2.44 of the diffusion model on ImageNet 64x64, where
  BigGAN-deep reaches 4.06, also in one step.
- CT is clearly behind CD, and sensitive to the number of noise levels during training.
- The LPIPS metric of the best models uses a network trained on ImageNet, which may favor the FID.
- The levels for multistep sampling have to be searched per model.

## SiNND

```sinnd
import std.nn

# --- the U-Net of guided diffusion (ADM) ---

layer ResidualBlock(x: [N, C, H, W], emb: [N, E]; out: int, resample: layer = nothing)
    -> (y: [N, out, _, _]) {
    """
    GroupNorm, SiLU and a 3x3 convolution, twice; the second normalization is scaled and shifted
    per channel by the projected embedding of noise level and class (adaptive GroupNorm). The
    input is added (after a 1x1 convolution if `C != out`). A block that halves or doubles the
    resolution applies `resample` before the first convolution and to the added input.
    """
    h = SiLU(GroupNorm(x, groups=32))
    if !isnothing(resample) {
        h = resample(h)
        x = resample(x)
    }
    h = Conv(h; out, kernel=3, pad=:same)
    (scale, shift) = Split(Linear(SiLU(emb), out=2out), (out, out), axis=1)
    h = GroupNorm(h, groups=32) .* (1.0 + Reshape(scale, [N, out, 1, 1])) .+
        Reshape(shift, [N, out, 1, 1])
    h = Conv(SiLU(h); out, kernel=3, pad=:same)
    if C == out {
        y = x + h
    } else {
        y = Conv(x; out, kernel=1) + h
    }
}

layer AttentionBlock(x: [N, C, H, W]; head_dim: int) -> (y: [N, C, H, W]) {
    """Self-attention over the spatial positions, `head_dim` channels per head, plus the input."""
    h = Rearrange(Conv(GroupNorm(x, groups=32), out=3C, kernel=1), [N, Q, H, W], [N, (H, W), Q])
    (q, k, v) = Split(h, (C, C, C), axis=-1)
    a = ScaledDotProductAttention(q, k, v, heads=C / head_dim)
    y = x + Conv(Rearrange(a, [N, (H, W), C], [N, C, H, W]), out=C, kernel=1)
}

layer UNet(x: [N, C, S, S], t: [N], @dtype(:int64) label: [N]; ch: int, multipliers: (int...),
           blocks: int, head_dim: int, classes: int)
    -> (y: [N, C, S, S]) {
    """
    Every level has `blocks` residual blocks on the way down and one more on the way up,
    `multipliers[level] * ch` wide, each followed by self-attention at resolutions up to 32x32;
    residual blocks also change the resolution between the levels. The blocks on the way up also
    get the feature maps of the way down (the first convolution, the blocks and the downsampled
    maps), the last one first.
    """
    let levels = len(multipliers)
    let stages = blocks + 1
    emb = Linear(TimestepEmbedding(t, dim=ch), out=4 * ch)
    emb = Linear(SiLU(emb), out=4 * ch) + Embedding(label, num=classes, dim=4 * ch)
    h = x
    skips = for i in 0:stages * levels {
        let level = i ÷ stages
        if i == 0 {
            h = Conv(h, out=ch, kernel=3, pad=:same)
        } else if i % stages == 0 {
            h = ResidualBlock(h, emb, out=multipliers[level - 1] * ch, resample=AvgPool(; kernel=2))
        } else {
            h = ResidualBlock(h, emb, out=multipliers[level] * ch)
            if S / 2^level <= 32 {
                h = AttentionBlock(h; head_dim)
            }
        }
        yield h
    }
    h = ResidualBlock(h, emb, out=multipliers[levels - 1] * ch)
    h = ResidualBlock(AttentionBlock(h; head_dim), emb, out=multipliers[levels - 1] * ch)
    for i in 0:stages * levels {
        let from = stages * levels - 1 - i
        let level = from ÷ stages
        h = ResidualBlock(Concat(h, skips[from], axis=1), emb, out=multipliers[level] * ch)
        if S / 2^level <= 32 {
            h = AttentionBlock(h; head_dim)
        }
        if from % stages == 0 && level > 0 {
            h = ResidualBlock(h, emb, out=multipliers[level] * ch, resample=Resize(; scale=(2, 2)))
        }
    }
    y = Conv(SiLU(GroupNorm(h, groups=32)), out=C, kernel=3, pad=:same)
}

# --- the consistency function and its samplers ---

layer ConsistencyFunction(x: [N, 3, S, S], sigma: [N], @dtype(:int64) label: [N]; ch: int,
                          multipliers: (int...), blocks: int, head_dim: int, classes: int,
                          sigma_data: float = 0.5, sigma_min: float = 0.002)
    -> (clean: [N, 3, S, S]) {
    """
    `f(x, σ) = c_skip(σ) x + c_out(σ) F(c_in(σ) x, 250 log σ)` with the U-Net `F`. At the smallest
    noise level `c_skip = 1` and `c_out = 0`, so `f(x, σ_min) = x` (the boundary condition).
    """
    let variance = sigma_data^2
    norm = sqrt(sigma .* sigma + variance)
    offset = sigma - sigma_min
    c_skip = Reshape(variance ./ (offset .* offset + variance), [N, 1, 1, 1])
    c_out = Reshape(sigma_data * offset ./ norm, [N, 1, 1, 1])
    f = UNet(x ./ Reshape(norm, [N, 1, 1, 1]), 250.0 * log(sigma), label; ch, multipliers, blocks,
             head_dim, classes)
    clean = c_skip .* x + c_out .* f
}

model ConsistencyModel(x: [N, 3, size, size], sigma: [N], @dtype(:int64) label: [N];
                       size: int = 64, ch: int = 192, multipliers: (int...) = (1, 2, 3, 4),
                       blocks: int = 3, head_dim: int = 64, classes: int = 1000)
    -> (clean: [N, 3, size, size]) {
    """
    The class-conditional ImageNet model: maps images `x` with Gaussian noise of the standard
    deviation `sigma` (0.002 to 80) to the clean images at the start of their trajectories.
    """
    clean = ConsistencyFunction(x, sigma, label; ch, multipliers, blocks, head_dim, classes)
}

model ConsistencySampler(noise: [N, 3, size, size], @dtype(:int64) label: [N]; size: int = 64,
                         ch: int = 192, multipliers: (int...) = (1, 2, 3, 4), blocks: int = 3,
                         head_dim: int = 64, classes: int = 1000, points: (int...) = (0, 22),
                         grid: int = 40, sigma_min: float = 0.002, sigma_max: float = 80.0,
                         rho: float = 7.0)
    -> (sample: [N, 3, size, size]) {
    """
    Draws images in [-1, 1] for the class `label` from standard Gaussian noise with one evaluation
    per entry of `points`: predict the clean image, then add noise up to the next level. The
    entries are indices into `grid` noise levels that fall from `sigma_max` to `sigma_min`;
    `points=(0,)` samples in one step.
    """
    let levels = for i in points {
        let position = 1.0 * i / (grid - 1)
        yield ((1.0 - position) * sigma_max^(1 / rho) + position * sigma_min^(1 / rho))^rho
    }
    let renoise = for i in 0:len(points) {
        yield ifelse(i + 1 < len(points), sqrt(levels[min(i + 1, len(points) - 1)]^2 - sigma_min^2), 0.0)
    }
    let consistency = ConsistencyFunction(; ch, multipliers, blocks, head_dim, classes, sigma_min)
    x = sigma_max * noise
    scan (sigma, s) in (const(levels), const(renoise)) {
        clean = min(max(consistency(x, Expand(sigma, [N]), label), -1.0), 1.0)
        x = clean + s .* random_normal_like(clean)
    }
    sample = x
}
```

- **Fidelity:** faithful: the released ImageNet 64x64 model (295,899,267 parameters) with the
  preconditioning of the official code and its multistep sampler. With the released weights of
  `cd_imagenet64_l2`, `ConsistencyModel` matches the official formulas around `UNet2DModel` of
  `diffusers` within 8e-6 at the noise levels 80, 5.8, 0.37 and 0.002, and returns the input exactly
  at 0.002; `ConsistencySampler` with two steps matches within 5.6e-5 for the same random numbers.
- **Other models:** the CT and LPIPS models for ImageNet have the same architecture (CT samples with
  the entries 0 and 106 of 201 levels). The models for LSUN add the embedding instead of scaling and
  shifting, and have no classes.
- **Left out:** the training losses and the metrics. Compute counted with `FlopCounterMode` on
  `UNet2DModel`.
- **Std ops:** `SiLU`, `GroupNorm`, `Conv`, `Split`, `Linear`, `Reshape`, `Rearrange`,
  `ScaledDotProductAttention`, `TimestepEmbedding`, `Embedding`, `AvgPool`, `Concat`, `Resize`,
  `sqrt`, `log`, `min`, `const`, `max`, `Expand`, `random_normal_like`.
- **Local layers:** `ResidualBlock`, `AttentionBlock`, `UNet`, `ConsistencyFunction`.
- **ONNX:** both models export with `sinnd-onnx`; the steps of `ConsistencySampler` are one `Scan`
  whose body holds the U-Net (1035 nodes). onnxruntime has no kernel for the opset 22 version of
  `RandomNormalLike`, so the sampler runs there with `--opset 21` or lower.

## References

- **Paper:** Yang Song, Prafulla Dhariwal, Mark Chen, Ilya Sutskever, "Consistency Models", ICML
  2023, <https://arxiv.org/abs/2303.01469>
- **Code:** <https://github.com/openai/consistency_models> (MIT), CIFAR-10
  <https://github.com/openai/consistency_models_cifar10>
- **Reference implementation:** `ConsistencyModelPipeline` of
  <https://github.com/huggingface/diffusers>; weights
  <https://huggingface.co/openai/diffusers-cd_imagenet64_l2>
- **Further reading:** Tim Salimans, Jonathan Ho, "Progressive Distillation for Fast Sampling of
  Diffusion Models", 2022, <https://arxiv.org/abs/2202.00512>; Tero Karras et al., "Elucidating the
  Design Space of Diffusion-Based Generative Models", 2022, <https://arxiv.org/abs/2206.00364>;
  Simian Luo et al., "Latent Consistency Models: Synthesizing High-Resolution Images with Few-Step
  Inference", 2023, <https://arxiv.org/abs/2310.04378>; Yang Song, Prafulla Dhariwal, "Improved
  Techniques for Training Consistency Models", 2023, <https://arxiv.org/abs/2310.14189>; Cheng Lu,
  Yang Song, "Simplifying, Stabilizing and Scaling Continuous-Time Consistency Models", 2024,
  <https://arxiv.org/abs/2410.11081>
