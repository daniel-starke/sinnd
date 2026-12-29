---
name: RealNVP
aliases: [Real NVP, Real-valued non-volume preserving transformations, Glow, NICE, normalizing flow]
authors: [Laurent Dinh, Jascha Sohl-Dickstein, Samy Bengio]
organization: [Google Brain]
published: 2016-05-27
venue: ICLR 2017
field: generative/image
tags: [normalizing-flow, affine-coupling, invertible, likelihood, multi-scale, actnorm, invertible-1x1-convolution]
parameters:
  Glow CIFAR-10 (3 levels x 32 steps, width 512): 44.6M
compute:
  Glow CIFAR-10: 4.1 GMACs @ 32² (x → z)
license: MIT (Glow code)
sinnd: faithful
---

# RealNVP

A normalizing flow for images: a stack of invertible affine coupling layers maps an image to a
Gaussian latent of the same size, so the exact log-likelihood follows from the change of variables
and sampling is a single inverse pass. RealNVP (2016) made coupling flows competitive on natural
images with a multi-scale architecture; Glow (2018) simplified and improved it with actnorm and
invertible 1x1 convolutions and produced high-resolution face samples.

## Purpose and applications

Built for exact maximum-likelihood density estimation with efficient, parallel sampling and an
exactly invertible encoder: images, also audio (WaveGlow), molecules and physics. The bijective
latent space supports interpolation and attribute manipulation without an inference network
(Glow's face editing), lossless compression, and anomaly detection; coupling layers became the
building block of later flows (Flow++, WaveGlow) and of invertible networks in general.

## Key innovations

- **Affine coupling layer** (RealNVP): half of the dimensions pass unchanged and parametrize a scale
  and shift of the other half, `y₂ = x₂ ⊙ exp(s(x₁)) + t(x₁)`, with a triangular Jacobian whose
  log-determinant is `Σ s(x₁)`; `s` and `t` can be arbitrary networks since they never need to be
  inverted.
- **Masking and multi-scale architecture** (RealNVP): spatial checkerboard and channel-wise masks,
  a squeeze operation that trades space for channels, and factoring out half of the dimensions at
  every scale.
- **Actnorm** (Glow): a per-channel affine normalization initialized from the first batch, instead
  of batch normalization, so training works with batch size 1 per GPU.
- **Invertible 1x1 convolution** (Glow): a learned channel mixing `W` generalizes the fixed
  permutations between couplings; its log-determinant is `H·W·log|det W|` (optionally through an
  LU decomposition `W = PL(U + diag(s))`).
- **Temperature sampling** (Glow): latents drawn with reduced variance give smoother samples.

## Architecture

Reference variant: Glow for CIFAR-10 as in the official code (`--n_level 3 --depth 32
--flow_permutation 2 --flow_coupling 1 --learntop`, width 512). The 8-bit image is scaled to
`[−0.5, 0.5]`, uniform dequantization noise of one bin is added, and it is squeezed to
16x16x12. Each of three levels applies 32 steps of flow: actnorm, an invertible 1x1 convolution
and an affine coupling whose network NN() is a 3x3 convolution, a 1x1 convolution (both 512 wide
with actnorm and ReLU) and a zero-initialized 3x3 convolution; it outputs a shift and a scale
`sigmoid(h + 2)` for the second half of the channels. The 3x3 convolutions see an extra input
channel that marks the zero padding. After the first two levels half of the channels are factored
out with a Gaussian whose mean and log-scale come from a zero-initialized convolution of the other
half, which is squeezed and passed on. A learned Gaussian prior models the 4x4x48 top latent. The
reverse pass runs every operation inverted in reverse order (`W⁻¹`, division by the scale).

| Stage | Operation | Output shape |
|---|---|---|
| Input | 8-bit image, scaled to `[−0.5, 0.5]`, dequantization noise | `[N, 3, 32, 32]` |
| Squeeze | 2x2 blocks to channels | `[N, 12, 16, 16]` |
| Level 1 | 32 steps (actnorm, 1x1 conv, affine coupling); split: 6 channels out | `eps0 [N, 6, 16, 16]` |
| Squeeze, level 2 | 32 steps; split: 12 channels out | `eps1 [N, 12, 8, 8]` |
| Squeeze, level 3 | 32 steps; learned top prior | `eps2 [N, 48, 4, 4]` |
| Output | Negative log-likelihood in bits per sub-pixel | `[N]` |

## Features

- Exact log-likelihood (bits per dimension) and exact latent encoding of any image.
- Fast parallel sampling in one inverse pass; temperature controls sample diversity.
- Meaningful latent arithmetic: interpolation and attribute vectors (e.g. young, male) on
  CelebA-HQ.
- Class-conditional prior variant; released CelebA-HQ 256x256 Glow for the interactive demo.

## Compute and data

- **Training data:** CIFAR-10, ImageNet 32x32 and 64x64, LSUN (bedroom, tower, church outdoor),
  CelebA (RealNVP) and CelebA-HQ 256x256 (Glow, 5-bit).
- **Training cost:** Glow CIFAR-10 with Adam (learning rate 0.001) and minibatch 512 (official
  command on 8 GPUs); CelebA-HQ 256x256 with 6 levels of 32 steps on 40 GPUs.
- **Results:** bits per dimension, RealNVP / Glow: CIFAR-10 3.49 / 3.35, ImageNet 32x32 4.28 /
  4.09, ImageNet 64x64 3.98 / 3.81, LSUN bedroom 2.72 / 2.38.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| NICE | 2014 | Additive coupling layers (unit Jacobian) with a diagonal scaling at the end | — |
| RealNVP | 2016 | Affine coupling with checkerboard and channel masks, multi-scale factoring, batch norm and ResNet couplings | — |
| Glow | 2018 | Actnorm, invertible 1x1 convolution (optionally LU), simpler coupling network, learned top prior | — |
| Glow additive | 2018 | Additive couplings for the high-resolution 5-bit models | — |
| Flow++ | 2019 | Variational dequantization, logistic mixture couplings with self-attention | — |
| WaveGlow | 2018 | Glow on audio conditioned on mel spectrograms | — |

## Lineage

- **Predecessors:** NICE, [VAE](vae.md) (latent variable models), [ResNet](resnet.md) (coupling
  networks), batch normalization.
- **Successors:** Glow, Flow++, WaveGlow, MAF (autoregressive flow), continuous
  normalizing flows ([Neural ODE](neural-ode.md)); flow matching and rectified flow in diffusion
  models ([MMDiT](mmdit.md)).

## Strengths and weaknesses

### Strengths

- Exact likelihood and exact inference of latents; no posterior approximation or adversary.
- Parallel sampling in one pass, unlike autoregressive models ([PixelCNN](pixelcnn.md)).
- Invertibility allows gradients with memory constant in depth (activations recomputed from the
  outputs).

### Weaknesses

- Worse likelihood than autoregressive models (CIFAR-10 3.35 vs PixelCNN++ 2.92 bits/dim) and lower
  sample quality than GANs or diffusion models.
- Latent size equals data size; many large layers needed (44.6M parameters for CIFAR-10).
- The 1x1 convolution needs determinants and matrix inverses; numerics of deep inverse passes are
  sensitive.

## SiNND

```sinnd
import std.nn

layer ActNorm(x: [N, C, H, W]; reverse: bool = false) -> (y: [N, C, H, W], logdet: []) {
    """
    Activation normalization: a per-channel bias and log-scale (stored divided by 3) that are
    initialized from the first batch; log-determinant H·W·Σ log-scale.
    """
    param bias: [C]
    param logs: [C]
    scale = Reshape(exp(logs * 3.0), [C, 1, 1])
    if reverse {
        y = x ./ scale .- Reshape(bias, [C, 1, 1])
    } else {
        y = (x .+ Reshape(bias, [C, 1, 1])) .* scale
    }
    logdet = Sum(logs) * (3.0 * H * W)
}

layer EdgeConv(x: [N, C, H, W]; out: int, kernel: int = 3) -> (y: [N, out, H, W]) {
    """
    Convolution without bias whose input is zero padded and gets an extra channel marking the
    padding (1 on the border), so that border pixels can be told apart.
    """
    let p = kernel ÷ 2
    if kernel > 1 {
        border = 1.0 - Pad(ones_like(x[:, 0:1, :, :]), pads=(0, 0, p, p, 0, 0, p, p))
        h = Concat(Pad(x, pads=(0, 0, p, p, 0, 0, p, p)), border, axis=1)
        param weight: [out, C + 1, kernel, kernel]
        y = Convolve(h, weight)
    } else {
        param weight: [out, C, kernel, kernel]
        y = Convolve(x, weight)
    }
}

layer ZeroConv(x: [N, C, H, W]; out: int) -> (y: [N, out, H, W]) {
    """Zero-initialized 3x3 edge-padded convolution with bias and a log-scale (times 3) output."""
    param bias: [out]
    param logs: [out]
    y = (EdgeConv(x; out) .+ Reshape(bias, [out, 1, 1])) .* Reshape(exp(logs * 3.0), [out, 1, 1])
}

layer CouplingNet(x: [N, C, H, W]; out: int, width: int = 512) -> (y: [N, out, H, W]) {
    """NN() of the affine coupling: 3x3 conv, 1x1 conv (each with actnorm and ReLU), zero conv."""
    (h, _) = ActNorm(EdgeConv(x, out=width))
    (h, _) = ActNorm(EdgeConv(ReLU(h), out=width, kernel=1))
    y = ZeroConv(ReLU(h); out)
}

layer FlowStep(z: [N, C, H, W]; width: int = 512, reverse: bool = false)
    -> (y: [N, C, H, W], logdet: [N]) {
    """
    One step of flow: actnorm, invertible 1x1 convolution W (log-determinant H·W·log|det W|,
    inverse W⁻¹ in reverse) and affine coupling: the first half of the channels gives the shift
    and the scale sigmoid(h + 2) of the second half. `reverse` runs the inverse in reverse order.
    """
    let half = C / 2
    param weight: [C, C]
    rotate_logdet = log(abs(Det(weight))) * (1.0 * H * W)
    if reverse {
        z1 = z[:, 0:half, :, :]
        st = CouplingNet(z1; out=C, width)
        scale = sigmoid(st[:, 1:2:end, :, :] .+ 2.0)
        z2 = z[:, half:C, :, :] ./ scale .- st[:, 0:2:end, :, :]
        h = Convolve(Concat(z1, z2, axis=1), Reshape(Transpose(Inverse(weight)), [C, C, 1, 1]))
        (y, norm_logdet) = ActNorm(h, reverse=true)
        logdet = -((norm_logdet + rotate_logdet) .+ Sum(log(scale), axes=(1, 2, 3)))
    } else {
        (h, norm_logdet) = ActNorm(z)
        h = Convolve(h, Reshape(Transpose(weight), [C, C, 1, 1]))
        z1 = h[:, 0:half, :, :]
        st = CouplingNet(z1; out=C, width)
        scale = sigmoid(st[:, 1:2:end, :, :] .+ 2.0)
        y = Concat(z1, (h[:, half:C, :, :] + st[:, 0:2:end, :, :]) .* scale, axis=1)
        logdet = (norm_logdet + rotate_logdet) .+ Sum(log(scale), axes=(1, 2, 3))
    }
}

layer GaussianLogp(x: [N, C, H, W], mean: [N, C, H, W], logs: [N, C, H, W]) -> (logp: [N]) {
    """Log-density of a diagonal Gaussian, summed over all dims but the batch."""
    let log_two_pi = log(2.0 * 3.141592653589793)
    logp = Sum(-0.5 * (log_two_pi + 2.0 * logs + (x - mean) .* (x - mean) ./ exp(2.0 * logs)),
               axes=(1, 2, 3))
}

model Glow(x: [N, 3, 32, 32]; depth: int = 32, width: int = 512, dequantize: bool = true)
    -> (bits: [N], eps0: [N, 6, 16, 16], eps1: [N, 12, 8, 8], eps2: [N, 48, 4, 4]) {
    """
    Glow for CIFAR-10 (x → z, `--n_level 3 --depth 32 --flow_permutation 2 --flow_coupling 1
    --learntop`): 8-bit pixels in [0, 255] scaled to [-0.5, 0.5] (plus uniform dequantization
    noise), squeezed to 16x16x12, three levels of 32 flow steps with a split after the first two
    (half of the channels factored out with a learned conditional Gaussian, the rest squeezed),
    a learned Gaussian prior at the top. Outputs the negative log-likelihood in bits per
    sub-pixel and the standardized latents of every level.
    """
    if dequantize {
        h = x / 256.0 - 0.5 + random_uniform_like(x, high=1.0 / 256)
    } else {
        h = x / 256.0 - 0.5
    }
    z = PixelUnshuffle(h, factor=2)
    objective = zeros_like(x[:, 0, 0, 0]) - 3072 * log(256.0)
    for i in 0:depth {
        (z, logdet) = FlowStep(z; width)
        objective = objective + logdet
    }
    prior = ZeroConv(z[:, 0:6, :, :], out=12)
    eps0 = (z[:, 6:12, :, :] - prior[:, 0:2:end, :, :]) ./ exp(prior[:, 1:2:end, :, :])
    objective = objective + GaussianLogp(z[:, 6:12, :, :], prior[:, 0:2:end, :, :],
                                         prior[:, 1:2:end, :, :])
    z = PixelUnshuffle(z[:, 0:6, :, :], factor=2)
    for i in 0:depth {
        (z, logdet) = FlowStep(z; width)
        objective = objective + logdet
    }
    prior = ZeroConv(z[:, 0:12, :, :], out=24)
    eps1 = (z[:, 12:24, :, :] - prior[:, 0:2:end, :, :]) ./ exp(prior[:, 1:2:end, :, :])
    objective = objective + GaussianLogp(z[:, 12:24, :, :], prior[:, 0:2:end, :, :],
                                         prior[:, 1:2:end, :, :])
    z = PixelUnshuffle(z[:, 0:12, :, :], factor=2)
    for i in 0:depth {
        (z, logdet) = FlowStep(z; width)
        objective = objective + logdet
    }
    top = ZeroConv(zeros_like(Concat(z, z, axis=1)), out=96)
    eps2 = (z - top[:, 0:48, :, :]) ./ exp(top[:, 48:96, :, :])
    objective = objective + GaussianLogp(z, top[:, 0:48, :, :], top[:, 48:96, :, :])
    bits = -objective / (3072 * log(2.0))
}

model GlowSample(eps0: [N, 6, 16, 16], eps1: [N, 12, 8, 8], eps2: [N, 48, 4, 4]; depth: int = 32,
                 width: int = 512) -> (x: [N, 3, 32, 32]) {
    """
    Glow for CIFAR-10 in reverse (z → x): standardized latents of the three levels (drawn from
    N(0, T²) for temperature T, or from the encoder) are scaled by the learned priors, run
    through the inverse flow steps in reverse order and unsqueezed; pixels in [-0.5, 0.5]
    (8-bit value floor(256 (x + 0.5)), clipped).
    """
    top = ZeroConv(zeros_like(Concat(eps2, eps2, axis=1)), out=96)
    z = top[:, 0:48, :, :] + exp(top[:, 48:96, :, :]) .* eps2
    for i in 0:depth {
        (z, _) = FlowStep(z; width, reverse=true)
    }
    z = PixelShuffle(z, factor=2)
    prior = ZeroConv(z, out=24)
    z = Concat(z, prior[:, 0:2:end, :, :] + exp(prior[:, 1:2:end, :, :]) .* eps1, axis=1)
    for i in 0:depth {
        (z, _) = FlowStep(z; width, reverse=true)
    }
    z = PixelShuffle(z, factor=2)
    prior = ZeroConv(z, out=12)
    z = Concat(z, prior[:, 0:2:end, :, :] + exp(prior[:, 1:2:end, :, :]) .* eps0, axis=1)
    for i in 0:depth {
        (z, _) = FlowStep(z; width, reverse=true)
    }
    x = PixelShuffle(z, factor=2)
}
```

- **Fidelity:** faithful: Glow for CIFAR-10 of the official code (the quantitative command of the
  README), both directions: `Glow` (x → bits per sub-pixel and the standardized latents of the three
  levels, 44,603,604 parameters) and `GlowSample` (latents → image, the same parameters). The 1x1
  convolution keeps the plain weight `W` of the official runs: `log|det W|` from std `Det` and
  `W⁻¹` from std `Inverse` (exported as a Gauss-Jordan decomposition, so `GlowSample` has about
  80,000 ONNX nodes). Edge padding (the extra border channel of the 3x3 convolutions), actnorm and
  the zero convolutions with their log-scale factor 3 are as in `tfops.py`. With random weights
  (couplings kept near identity so that the 96 inverse steps stay well conditioned) both exports
  match an own TensorFlow transcription of `model.py` within 6e-6 (bits), 3e-6 (latents) and
  1.7e-5 (samples at temperature 0.7), and `GlowSample(Glow(x))` returns `x` within 1e-5.
  `dequantize = false` drops the noise; the final 8-bit quantization of samples, the
  data-dependent initialization and class conditioning are left out. The two models name their
  parameters by position (the reverse model visits the steps in reverse order). Compute counts the
  convolutions analytically.
- **Std ops:** `Convolve`, `Det`, `Inverse`, `PixelUnshuffle`, `PixelShuffle`, `Pad`, `Concat`,
  `Reshape`, `Transpose`, `ReLU`, `Sum`, `exp`, `log`, `abs`, `sigmoid`, `zeros_like`, `ones_like`,
  `random_uniform_like`.
- **Local layers:** `ActNorm`, `EdgeConv`, `ZeroConv`, `CouplingNet`, `FlowStep`,
  `GaussianLogp`.
- **ONNX:** both models export with `sinnd-onnx` (`Det` as ONNX `Det`, `Inverse` decomposed).

## References

- **Paper:** Laurent Dinh, Jascha Sohl-Dickstein, Samy Bengio, "Density estimation using Real NVP",
  ICLR 2017, <https://arxiv.org/abs/1605.08803>
- **Code:** Glow (official, TensorFlow) <https://github.com/openai/glow>
- **Reference implementation:** `revnet2d_step`, `split2d` and `prior` in
  <https://github.com/openai/glow/blob/master/model.py>, layers in `tfops.py`
- **Further reading:** Diederik P. Kingma, Prafulla Dhariwal, "Glow: generative flow with invertible
  1x1 convolutions", 2018, <https://arxiv.org/abs/1807.03039>; Laurent Dinh, David Krueger, Yoshua
  Bengio, "NICE: non-linear independent components estimation", 2014,
  <https://arxiv.org/abs/1410.8516>
