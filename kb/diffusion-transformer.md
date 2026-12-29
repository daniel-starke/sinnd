---
name: Diffusion Transformer
aliases: [DiT, DiT-XL/2]
authors: [William Peebles, Saining Xie]
organization: [UC Berkeley, New York University]
published: 2022-12-19
venue: ICCV 2023
field: generative/image
fields: [generative/video, multimodal]
tags: [diffusion, transformer, latent-space, adaln, classifier-free-guidance, class-conditional, image-generation, scaling]
parameters:
  DiT-S/2: 33M
  DiT-B/2: 130M
  DiT-L/2: 458M
  DiT-XL/2: 675M
compute:
  DiT-XL/2: 118.6 GMACs @ 32² latent (256² pixels)
  DiT-XL/2 (512x512): 524.6 GMACs @ 64² latent (512² pixels)
license: CC-BY-NC (code and weights)
sinnd: faithful
---

# Diffusion Transformer

DiT replaces the U-Net of a latent diffusion model with a plain vision transformer: 2x2 patches of a
32x32 Stable Diffusion latent become 256 tokens, and every block is modulated by the timestep and
class embedding through adaptive layer norm. The result is a simpler denoiser whose FID improves
with the compute of the transformer, down to 2.27 on class-conditional ImageNet 256x256.

## Purpose and applications

Diffusion models of images had been built on convolutional U-Nets. DiT asks whether their inductive
bias is needed and replaces the U-Net with the standard transformer of language and vision models,
so that diffusion inherits its scaling properties. The paper answers yes for class-conditional
generation, and DiT became the base of text-to-image systems (PixArt-α, Stable Diffusion 3, FLUX),
of text-to-video systems (CogVideoX, Wan) and of further diffusion transformers such as SiT.

## Key innovations

- **Transformer denoiser in latent space**: the image is encoded by a frozen Stable Diffusion VAE
  (8x, 4 channels), patchified into tokens, and processed by a ViT without downsampling and without
  the long skip connections of a U-Net; only the linear patchify and unpatchify layers and the
  position embedding know the grid.
- **adaLN-Zero conditioning**: each block regresses six vectors from the sum of timestep and class
  embeddings (shift, scale and gate for the attention branch and for the MLP), and the last layer
  regresses a shift and scale; the modulation linear layers are initialized to zero, so every block
  starts as the identity and conditioning is learned as a modulation of a normalized activation.
- **Compute, not parameters, predicts quality**: over four sizes and three patch sizes, FID after
  400K steps is strongly correlated with the Gflops of the transformer, whichever way they are added
  (depth, width, smaller patches): DiT-S/2 (6.06 Gflops, 33M) and DiT-B/4 (5.56 Gflops, 130M) reach
  the same FID of 68.4. More sampling steps do not make up for a smaller model.

## Architecture

Reference variant: DiT-XL/2 at 256x256, class-conditional. For training, a 256x256 RGB image is
encoded to a 32x32x4 latent by the frozen VAE. A 2x2 convolution with stride 2 (with bias) makes 256
tokens of width 1152, the fixed 2-D sine-cosine position table of MAE is added, and 28 transformer
blocks process them. Each block applies adaptive layer norm with six modulations, 16-head
self-attention with qkv biases and a 4x-wide MLP with tanh-GELU, all with residual gates; the final
layer applies a shift and a scale, a linear decoder to 2x2x8 values per token, and unpatchify
rebuilds the 8-channel 32x32 output (the first four channels are the noise prediction, the last four
the learned variance). Timestep and label are embedded separately (a 256-wide sine-cosine table
through a two-layer MLP, and a 1001-row embedding table with one null row for classifier-free
guidance) and summed into the conditioning vector.

| Stage | Operation | Output shape |
|---|---|---|
| Input | latent noise, timestep, class label | `[N, 4, 32, 32]`, `[N]`, `[N]` |
| Patchify | 2x2 convolution to 1152, fixed 2-D sine-cosine table | `[N, 256, 1152]` |
| Conditioning | 256-wide sine-cosine table, Linear 1152, SiLU, Linear 1152; label embedding | `[N, 1152]` |
| Blocks | 28x: adaLN-Zero, 16-head self-attention, adaLN-Zero, MLP 4608 | `[N, 256, 1152]` |
| Final layer | adaLN, Linear to 32 values per token | `[N, 256, 32]` |
| Unpatchify | 16x16 grid of 2x2 patches | `[N, 8, 32, 32]` |
| Sampling | 250 ancestral steps, classifier-free guidance | `[N, 4, 32, 32]` |
| Decoder | frozen decoder of the Stable Diffusion VAE | `[N, 3, 256, 256]` |

Sampling follows the official `sample.py`: 250 of the 1000 training steps are kept and the betas are
rebuilt over the skipped spans; each step predicts the noise for the label and for the null label
and combines them with guidance, then draws the next latent from a Gaussian with the posterior mean
and the learned variance, a log-space interpolation between the two bounds `β` and `β̃` of the
variance. Classifier-free guidance is applied to the first three noise channels only, which the
released code keeps for reproducibility; the paper finds that all four channels give similar results
with a smaller scale.

## Features

- Class-conditional ImageNet generation at 256x256 and 512x512; the 512 model runs on 64x64 latents
  (1024 tokens).
- Latent diffusion with the off-the-shelf VAE of Stable Diffusion, `decode(sample / 0.18215)`; the
  decoders fine-tuned by Stability AI (ft-MSE, ft-EMA) can be swapped in without retraining.
- Four sizes (S 33M, B 130M, L 458M, XL 675M) and patch sizes 2, 4 and 8, all with the same training
  recipe; the released checkpoints are DiT-XL/2 at both resolutions.
- 250 DDPM steps by default; every step runs the 675M denoiser twice for guidance, 59.3 TMACs per
  256x256 image without the decoder. The Gflops of the paper count a multiply-add as one operation.
- Code and weights are under CC-BY-NC, so commercial use is excluded.

## Compute and data

- **Training data:** ImageNet; horizontal flips as the only augmentation.
- **Training cost:** AdamW, constant learning rate 1e-4, batch 256, EMA 0.9999, no warmup or weight
  decay. DiT-XL/2 trains at 5.7 iterations/s on a TPU v3-256 pod, 7M steps at 256x256 (3M at
  512x512); the ablations use 400K steps.
- **Results:** class-conditional ImageNet 256x256 FID-50K 2.27 with guidance 1.5, against 3.60 for
  the previous best diffusion model LDM-4-G; 3.04 at 512x512 (3.85 for ADM-G with upsampling).
  Without guidance DiT-XL/2 reaches 9.62 after 7M steps and 19.47 after 400K.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| DiT-S/B/L | 2022 | 33M/130M/458M, the same recipe at 6.06, 23.01 and 80.71 Gflops | — |
| DiT-XL/2 512x512 | 2022 | 64x64 latent, 1024 tokens, 524.6 Gflops, 3M steps, FID 3.04 | — |
| in-context / cross-attention / adaLN | 2022 | block-design ablations of the paper: FID 35.24, 26.14 and 25.21 after 400K steps, against 19.47 for adaLN-Zero | — |
| PixArt-α | 2023 | text-to-image: T5 cross-attention in every block, one modulation shared by all blocks (adaLN-single), 0.6B, trained in 753 A100 GPU days | — |
| SiT | 2024 | the same backbone trained as a stochastic interpolant (flow matching); FID 2.06 at 256x256 | — |
| MMDiT | 2024 | two streams (text and image) with joint attention, rectified flow (Stable Diffusion 3) | [MMDiT](mmdit.md) |
| FLUX.1 | 2024 | 12B rectified-flow transformer with two-stream and parallel single-stream blocks | [FLUX](flux.md) |
| CogVideoX | 2024 | text-to-video: text and video tokens in one sequence with separate adaptive layer norms | [CogVideoX](cogvideox.md) |
| Wan | 2025 | text-to-video: cross-attention to the text, modulation shared by all blocks | [Wan](wan.md) |

## Lineage

- **Predecessors:** [Vision Transformer](vision-transformer.md) (the block and the patchify scheme),
  [Latent diffusion](latent-diffusion.md) (the latent space and the autoencoder), [DDPM](ddpm.md)
  (the objective and the noise schedule), ADM (the learned variance, the adaptive normalization, the
  embedding of time and class, the evaluation), classifier-free guidance.
- **Successors:** [MMDiT](mmdit.md) and [FLUX](flux.md) (two-stream transformers), SiT, PixArt-α,
  [CogVideoX](cogvideox.md) and [Wan](wan.md) (video), [F5-TTS](f5-tts.md) (speech).

## Strengths and weaknesses

### Strengths

- A simple, homogeneous backbone: one block type, one resolution, and the same training recipe for
  every size and patch size, without warmup or regularization.
- Predictable scaling: FID tracks the Gflops of the transformer at a fixed number of training steps.
- Cheaper than pixel-space diffusion: 118.6 Gflops per pass at 256x256 against 1120 for ADM.
- Conditioning by modulation adds almost no compute (cross-attention costs about 15 % more), and a
  learned null label gives classifier-free guidance with a single network.

### Weaknesses

- Only class-conditional ImageNet models were trained and released; adaLN applies the same function
  to all tokens, so text needs another mechanism (cross-attention in PixArt-α, joint attention in
  MMDiT).
- Global attention over all latent tokens is quadratic: 512x512 has four times the tokens of 256x256
  and costs 4.4 times the compute.
- FID 2.27 needs 250 sampling steps with two denoiser passes each.
- A modulation layer per block holds a third of the parameters (223M of 675M in DiT-XL/2); later
  models share it between the blocks.
- Needs the separately trained VAE of Stable Diffusion (84M parameters), which limits the detail.

## SiNND

```sinnd
import std.nn

# --- the denoising transformer ---

layer GridPositions(; rows: int, cols: int, dim: int) -> (p: [rows * cols, dim]) {
    """
    Fixed sine-cosine embedding of a grid of patches in row-major order (that of MAE): the first
    half of the channels encodes the column, the second half the row.
    """
    col = SinusoidalPositions(arange(cols), dim=dim / 2, order=:sin_cos)
    row = SinusoidalPositions(arange(rows), dim=dim / 2, order=:sin_cos)
    grid = Concat(Expand(Unsqueeze(col, axis=0), [rows, cols, dim / 2]),
                  Expand(Unsqueeze(row, axis=1), [rows, cols, dim / 2]), axis=-1)
    p = Rearrange(grid, [H, W, D], [(H, W), D])
}

layer DiTBlock(x: [N, L, D], c: [N, D]; heads: int) -> (y: [N, L, D]) {
    """
    Transformer block with adaLN-Zero: the condition `c` gives a shift and a scale for the input of
    the self-attention and of the MLP, and a gate for the output of each.
    """
    m = Modulation(c, dim=D, chunks=6)
    h = Modulate(LayerNorm(x, eps=1e-6, affine=false), m[:, 0], m[:, 1])
    x = x + m[:, 2:3] .* MultiHeadAttention(h; heads)
    h = Modulate(LayerNorm(x, eps=1e-6, affine=false), m[:, 3], m[:, 4])
    y = x + m[:, 5:6] .* MLP(h, act=GELU(; approximate=:tanh))
}

model DiffusionTransformer(x: [N, 4, Hz, Wz], @dtype(:float32) t: [N], @dtype(:int64) labels: [N];
                           patch: int = 2, dim: int = 1152, depth: int = 28, heads: int = 16,
                           classes: int = 1000)
    -> (y: [N, 8, Hz, Wz]) {
    """
    DiT-XL/2: the noise (the first 4 channels) and the interpolation between the bounds of the
    variance (the others) for the latents `x` at the steps `t` (0 to 999). The label `classes`
    stands for no class.
    """
    let P = patch
    let Q = patch
    h = Rearrange(Conv(x, out=dim, kernel=patch, stride=patch), [N, D, H, W], [N, (H, W), D])
    h = h .+ GridPositions(rows=H, cols=W; dim)
    c = Linear(SiLU(Linear(TimestepEmbedding(t, dim=256), out=dim)), out=dim)
    c = c + Embedding(labels, num=classes + 1; dim)
    for i in 0:depth {
        h = DiTBlock(h, c; heads)
    }
    m = Modulation(c, chunks=2; dim)
    h = Linear(Modulate(LayerNorm(h, eps=1e-6, affine=false), m[:, 0], m[:, 1]), out=P * Q * 8)
    y = Rearrange(h, [N, (H, W), (P, Q, C)], [N, C, (H, P), (W, Q)])
}

# --- the decoder of Stable Diffusion's autoencoder ---

layer ResidualBlock(x: [N, C, H, W]; out: int = C) -> (y: [N, out, H, W]) {
    """GroupNorm, SiLU, 3x3 convolution twice, plus the input (1x1 convolution if `C != out`)."""
    h = Conv(SiLU(GroupNorm(x, groups=32, eps=1e-6)); out, kernel=3, pad=:same)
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

layer Upsample(x: [N, C, H, W]) -> (y: [N, C, 2H, 2W]) {
    """Nearest-neighbor 2x upsampling followed by a 3x3 convolution."""
    y = Conv(Resize(x, scale=(2, 2)), out=C, kernel=3, pad=:same)
}

layer Decoder(z: [N, Cz, Hz, Wz]; ch: int, multipliers: (int...)) -> (x: [N, 3, H, W]) {
    """
    A 1x1 and a 3x3 convolution, a middle block with attention, then three residual blocks per
    level (width `multipliers[i] * ch`, the last level first) with upsampling between the levels;
    ends with GroupNorm, SiLU and a 3x3 convolution to RGB.
    """
    let last = len(multipliers) - 1
    let H = Hz * 2^last
    let W = Wz * 2^last
    h = Conv(Conv(z, out=Cz, kernel=1), out=multipliers[last] * ch, kernel=3, pad=:same)
    h = ResidualBlock(AttentionBlock(ResidualBlock(h)))
    for i in 0:last + 1 {
        if i > 0 {
            h = Upsample(h)
        }
        for j in 0:3 {
            h = ResidualBlock(h, out=multipliers[last - i] * ch)
        }
    }
    x = Conv(SiLU(GroupNorm(h, groups=32, eps=1e-6)), out=3, kernel=3, pad=:same)
}

# --- sampling with classifier-free guidance ---

model DiffusionTransformerSampler(noise: [N, 4, Hz, Wz], @dtype(:int64) labels: [N];
                                  patch: int = 2, dim: int = 1152, depth: int = 28,
                                  heads: int = 16, classes: int = 1000, steps: int = 250,
                                  guidance: float = 4.0, beta_first: float = 1e-4,
                                  beta_last: float = 0.02, decoder_ch: int = 128,
                                  multipliers: (int...) = (1, 2, 4, 4), scale: float = 0.18215)
    -> (image: [N, 3, 8Hz, 8Wz]) {
    """
    Draws images in [0, 1] of the classes `labels` from Gaussian noise (32x32 for 256x256 pixels):
    `steps` ancestral steps of the diffusion process at equally spaced times of the 1000 training
    steps. Each step predicts the noise with and without the class in one batch, extrapolates the
    first three channels from the prediction without it by the factor `guidance`, and draws the next
    latent with the predicted variance; the last step adds no noise.
    """
    let train_steps = 1000
    let logs = for t in 0:train_steps {
        yield log(1.0 - beta_first - (beta_last - beta_first) * t / (train_steps - 1))
    }
    let (times, to_clean, from_noise, mean_clean, mean_x, log_min, log_max,
         noisy) = for i in 0:steps {
        let t = round(i * (train_steps - 1.0) / (steps - 1))
        let before = round((i - 1) * (train_steps - 1.0) / (steps - 1))
        let alpha_bar = exp(sum(logs[0:t + 1]))
        let previous = ifelse(i > 0, exp(sum(logs[0:max(before, 0) + 1])), 1.0)
        let beta = 1.0 - alpha_bar / previous
        let variance = ifelse(i > 0, beta * (1.0 - previous) / (1.0 - alpha_bar), beta)
        yield (1.0 * t, sqrt(1.0 / alpha_bar), sqrt(1.0 / alpha_bar - 1.0),
               beta * sqrt(previous) / (1.0 - alpha_bar),
               (1.0 - previous) * sqrt(1.0 - beta) / (1.0 - alpha_bar), log(variance), log(beta),
               ifelse(i > 0, 1.0, 0.0))
    }
    let predict = DiffusionTransformer(; patch, dim, depth, heads, classes)
    no_label = Expand(arange(classes + 1, start=classes), [N])
    both_labels = Concat(labels, no_label, axis=0)
    z = noise
    scan (t, a, b, c, d, low, high, s) in (const(times), const(to_clean), const(from_noise),
                                           const(mean_clean), const(mean_x), const(log_min),
                                           const(log_max), const(noisy)), reverse=true {
        both = predict(Concat(z, z, axis=0), Expand(t, [2N]), both_labels)
        (guided, free) = Split(both, (N, N), axis=0)
        eps = Concat(free[:, 0:3] + guidance * (guided[:, 0:3] - free[:, 0:3]), guided[:, 3:4],
                     axis=1)
        mean = c .* (a .* z - b .* eps) + d .* z
        mix = 0.5 * (guided[:, 4:8] + 1.0)
        std = exp(0.5 * (mix .* high + (1.0 - mix) .* low))
        z = mean + s .* std .* random_normal_like(mean)
    }
    image = min(max(0.5 * Decoder(z / scale, ch=decoder_ch; multipliers) + 0.5, 0.0), 1.0)
}
```

- **Fidelity:** faithful: `DiffusionTransformerSampler` is the path of the official `sample.py` for
  DiT-XL/2 at 256x256 with 724,324,919 parameters: 674,834,720 in the transformer
  `DiffusionTransformer` and 49,490,199 in the decoder of the VAE. The official checkpoint has
  294,912 values more, the fixed position table, which the block computes. With the released
  weights, `DiffusionTransformer` matches `DiTTransformer2DModel` of `diffusers` with the constants
  of the official code within 7.7e-6 at two latent sizes, and `DiffusionTransformerSampler` with 10
  steps, two classes and the decoder ft-MSE gives the images of a transcription of the official
  sampling loop around the reference networks with a mean difference of 4.1e-6 (at most 2.8e-4).
- **Difference to `diffusers`:** its DiT spaces the frequencies of the time embedding with 1/127
  instead of 1/128 in the exponent and has a LayerNorm with `eps` 1e-5 instead of 1e-6 in every
  block, which changes the output by up to 1.2e-2. The block follows the official code.
- **Sampler:** the `steps` times are equally spaced from 0 to 999 and rounded; every kept step has
  the beta that spans the skipped steps. Each step draws from a Gaussian with the posterior mean and
  the predicted variance; the last step adds no noise. All coefficients are constants computed with
  64 bits.
- **Other sizes:** the latent may have any even height and width, but the released weights are
  trained for 32x32 or 64x64.
- **Left out:** the encoder of the VAE and the training. The official code computes queries, keys
  and values with one projection.
- **Std ops:** `SinusoidalPositions`, `arange`, `Concat`, `Expand`, `Unsqueeze`, `Rearrange`,
  `Modulation`, `Modulate`, `LayerNorm`, `MultiHeadAttention`, `MLP`, `GELU`, `Conv`, `Linear`,
  `SiLU`, `TimestepEmbedding`, `Embedding`, `GroupNorm`, `ScaledDotProductAttention`, `Resize`,
  `const`, `Split`, `exp`, `random_normal_like`, `min`, `max`.
- **Local layers:** `GridPositions`, `DiTBlock`, `ResidualBlock`, `AttentionBlock`, `Upsample`,
  `Decoder`.
- **ONNX:** both models export with `sinnd-onnx`; the weights need `--external-data` (2.7 GB for
  `DiffusionTransformer`, 2.9 GB for the sampler). The sampling steps are one `Scan` whose body
  holds the transformer (1737 nodes as a model of its own). onnxruntime has no kernel for the opset
  22 version of `RandomNormalLike`, so the sampler runs there with `--opset 21` or lower.

## References

- **Paper:** William Peebles, Saining Xie, "Scalable Diffusion Models with Transformers", ICCV 2023,
  <https://arxiv.org/abs/2212.09748>
- **Code:** <https://github.com/facebookresearch/DiT> (CC-BY-NC), with links to the released weights
- **Reference implementation:** `DiTTransformer2DModel` and `DiTPipeline` of
  <https://github.com/huggingface/diffusers>; weights <https://huggingface.co/facebook/DiT-XL-2-256>
  and <https://huggingface.co/facebook/DiT-XL-2-512>
- **Further reading:** Nanye Ma et al., "SiT: Exploring Flow and Diffusion-based Generative Models
  with Scalable Interpolant Transformers", ECCV 2024, <https://arxiv.org/abs/2401.08740>; Junsong
  Chen et al., "PixArt-α: Fast Training of Diffusion Transformer for Photorealistic Text-to-Image
  Synthesis", 2023, <https://arxiv.org/abs/2310.00426>; Prafulla Dhariwal, Alex Nichol, "Diffusion
  Models Beat GANs on Image Synthesis" (ADM), NeurIPS 2021, <https://arxiv.org/abs/2105.05233>
