---
name: Latent Diffusion Models
aliases: [LDM, latent diffusion, Stable Diffusion]
authors: [Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, Björn Ommer]
organization: [LMU Munich, Heidelberg University, Runway ML]
published: 2021-12-20
venue: CVPR 2022
field: generative/image
fields: [multimodal, vision/restoration]
tags: [diffusion, latent-space, autoencoder, cross-attention, classifier-free-guidance, ddim, text-to-image, u-net, inpainting, super-resolution]
parameters:
  LDM-4 (ImageNet 256x256): 400M
  LDM-KL-8 (text-to-image): 1.45B
  Stable Diffusion 1.5 (U-Net): 860M
  Stable Diffusion 1.5 (with text encoder and autoencoder): 1.07B
  Stable Diffusion XL (U-Net): 2.6B
compute:
  Stable Diffusion 1.5 U-Net: 402 GMACs @ 64² latent (512² pixels)
  Stable Diffusion 1.5 sampling: 40 TMACs for 50 guided steps @ 512²
license: MIT (code of the paper), CreativeML Open RAIL-M (Stable Diffusion)
sinnd: faithful
---

# Latent Diffusion Models

Latent diffusion moves the denoising network of a diffusion model from the pixel grid into the
latent space of a pre-trained autoencoder, so a 512x512 image becomes a 64x64x4 latent that a U-Net
denoises. Conditioning enters through cross-attention, which turns the same denoiser into a
text-to-image or layout-to-image model; Stable Diffusion, an open text-to-image model, is a latent
diffusion model.

## Purpose and applications

Pixel-space diffusion is expensive: every denoising step runs a large network on all 786k values of
a 512x512 RGB image, although most bits of an image describe imperceptible details. The paper splits
the job: a convolutional autoencoder (the *first stage*) learns a perceptually equivalent, spatially
smaller latent, and diffusion (the *second stage*) models the distribution of those latents. The
U-Net then works at 64x64x4, a 48 times smaller tensor. The paper also gives the denoiser one
general interface for conditions: class labels, text and layouts become a sequence that
cross-attention reads, while semantic maps, low-resolution and masked images are concatenated to the
latent.

That design is the base of Stable Diffusion 1.x and 2.x and of many later text-to-image models. It
is used for image editing (inpainting, outpainting, image-to-image), super-resolution, video
generation, and with adapters such as LoRA, ControlNet and IP-Adapter that are trained on top of a
frozen model.

## Key innovations

- **Mild compression as a separate stage**: an autoencoder trained with a perceptual and an
  adversarial loss and a small KL or VQ regularization maps `[N, 3, H, W]` to a two-dimensional
  latent, which the decoder turns back into pixels in one pass. Since a U-Net exploits the spatial
  structure, it needs less compression than the autoregressive transformers of earlier two-stage
  models. The paper compares the downsampling factors 1 to 32: 4 and 8 give the best results.
- **Cross-attention conditioning of a convolutional U-Net**: transformer blocks in the U-Net attend
  from the image positions (queries) to the output of a task-specific encoder (keys and values): a
  class embedding, a transformer over text tokens or over the boxes of a layout.
- **Convolutional sampling beyond the training resolution**: with spatially aligned conditions, a
  model trained at 256x256 generates larger images, up to the megapixel range.

## Architecture

Reference variant: Stable Diffusion 1.5, text-to-image at 512x512. The prompt is padded to 77 tokens
and encoded by the frozen text tower of [CLIP](clip.md) ViT-L/14 into 77 states of width 768 (after
the final layer norm, without the projection). The sampler starts from a 64x64x4 Gaussian latent;
each of 50 DDIM steps runs the U-Net with 860M parameters on the prompt and on the empty prompt and
combines both predictions with the guidance scale 7.5. The latent is divided by 0.18215, decoded to
512x512 and mapped from [-1, 1] to [0, 1].

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids of the prompt, latent noise | `[N, 77]`, `[N, 4, 64, 64]` |
| Text encoder | 49408 embeddings, 12 pre-norm blocks, LayerNorm | `[N, 77, 768]` |
| Time embedding | sinusoidal 320, Linear to 1280, SiLU, Linear to 1280 | `[N, 1280]` |
| Stem | 3x3 convolution to 320 | `[N, 320, 64, 64]` |
| Level 0 | 2x residual block + spatial transformer, 320 | `[N, 320, 64, 64]` |
| Level 1 | downsample, 2x residual block + spatial transformer, 640 | `[N, 640, 32, 32]` |
| Level 2 | downsample, 2x residual block + spatial transformer, 1280 | `[N, 1280, 16, 16]` |
| Level 3 | downsample, 2 residual blocks, 1280 | `[N, 1280, 8, 8]` |
| Middle | residual block, spatial transformer, residual block | `[N, 1280, 8, 8]` |
| Up 3, 2, 1, 0 | 3 residual blocks per level with skips, spatial transformers at levels 2 to 0 | `[N, 1280, 16, 16]` to `[N, 320, 64, 64]` |
| Output | GroupNorm, SiLU, 3x3 convolution to 4 channels | `[N, 4, 64, 64]` |
| Decoder | widths 512, 512, 256 and 128, upsampling by 8 | `[N, 3, 512, 512]` |

A residual block of the U-Net is GroupNorm (32 groups), SiLU and a 3x3 convolution, the projected
time embedding added to every channel, then GroupNorm, SiLU and a second 3x3 convolution, with a 1x1
convolution on the shortcut where the width changes. A spatial transformer is GroupNorm, a 1x1
convolution, one transformer block over the positions (self-attention, cross-attention to the text,
GEGLU feed-forward, all pre-norm, 8 heads) and a 1x1 convolution, added to the input. The blocks on
the way up get the skipped features by concatenation. The decoder of the autoencoder starts with a
1x1 and a 3x3 convolution and a middle block with single-head attention, then has three residual
blocks per level and nearest-neighbor upsampling; the encoder mirrors it with two blocks per level
and gives the mean and log variance of the 4 latent channels.

## Features

- Text-to-image at 512x512 (Stable Diffusion 1.5), 768x768 (2.1) and 1024x1024 (SDXL); the prompt
  has at most 77 tokens, start and end included.
- A negative prompt takes the place of the empty prompt in the guidance.
- Image-to-image: encode an image, add noise up to an intermediate step, and denoise from there.
- Inpainting with 5 more input channels: 4 for the encoded masked image and 1 for the mask.
- The network trains without knowledge of the sampler: DDIM, PLMS and DPM-Solver use the same
  weights.
- Released weights for all variants; Stable Diffusion runs on GPUs with 10 GB of memory.

## Compute and data

- **Training data:** ImageNet, CelebA-HQ, FFHQ, LSUN Churches and Bedrooms, OpenImages, COCO and
  Places for the models of the paper, LAION-400M for its text-to-image model. Stable Diffusion 1.x:
  LAION-2B (English captions), then subsets with high resolution and a high aesthetics score.
- **Training cost:** LDM-4 on ImageNet: 178k steps with batch size 1200, 271 V100-days (916 for
  ADM). Stable Diffusion 1.5: 237k steps at 256x256, then 194k, 515k and 595k steps at 512x512, the
  last with 10 % of the texts dropped for guidance; batch size 2048 on 256 A100 GPUs, 150,000 GPU
  hours for the 1.x models.
- **Results:** class-conditional ImageNet 256x256, LDM-4-G: FID 3.60 and Inception score 247.67 with
  guidance 1.5 (10.56 without; ADM-G: 4.59 with 608M parameters). Unconditional 256x256: FID 5.11 on
  CelebA-HQ, 4.98 on FFHQ, 4.02 on LSUN Churches, 2.95 on LSUN Bedrooms. Text-to-image LDM-KL-8-G:
  FID 12.63 on MS-COCO 256x256, against 12.24 for GLIDE and 11.84 for Make-A-Scene. Inpainting on
  Places: FID 1.50 (LaMa: 2.21).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| LDM-1 to LDM-32 | 2021 | The downsampling factors 1 (pixels) to 32 of the first stage | — |
| LDM-4 (ImageNet) | 2021 | VQ-regularized latent of 64x64x3; the class is one token of width 512 for the cross-attention | — |
| LDM-KL-8 (text-to-image) | 2022 | Transformer over BERT tokens (width 1280), trained with the U-Net on LAION-400M at 256x256 | — |
| Stable Diffusion 1.x | 2022 | Frozen CLIP ViT-L/14 text encoder, 512x512, open weights | — |
| Stable Diffusion 2.x | 2022 | OpenCLIP ViT-H/14 text encoder (width 1024), 768x768 with v-prediction | — |
| Stable Diffusion XL | 2023 | Two text encoders (CLIP ViT-L and OpenCLIP ViT-bigG), 2.6B U-Net, 1024x1024, optional refiner | — |
| Latent consistency model | 2023 | Consistency distillation in the latent space, 1 to 8 steps | [Consistency models](consistency-model.md) |
| SDXL-Turbo | 2023 | Adversarial diffusion distillation, 1 to 4 steps | — |
| Stable Video Diffusion | 2023 | Temporal layers on video latents | [Stable Video Diffusion](stable-video-diffusion.md) |

## Lineage

- **Predecessors:** [DDPM](ddpm.md) (the denoising objective and the U-Net), guided diffusion (ADM,
  the code of the U-Net), [VQ-VAE](vq-vae.md) and [VQGAN](vqgan.md) (two-stage models; the
  autoencoder with a perceptual and an adversarial loss), the cross-attention of the
  [Transformer](transformer.md), DDIM (sampling in few steps), classifier-free guidance.
- **Successors:** [ControlNet](controlnet.md), [Stable Video Diffusion](stable-video-diffusion.md),
  [Diffusion Transformer](diffusion-transformer.md), Stable Diffusion 3 ([MMDiT](mmdit.md)) and
  [FLUX](flux.md) (transformers as denoisers in a latent space).

## Strengths and weaknesses

### Strengths

- The cost follows the latent, not the pixels: training took less than a third of the compute of ADM
  on ImageNet, with a better FID.
- One denoiser for many tasks: cross-attention reads text, classes and layouts, and concatenated
  inputs give super-resolution and inpainting.
- The autoencoder is trained once and serves many diffusion models.
- Moderate size and open weights made it the base of many adapters and fine-tuned models.

### Weaknesses

- The autoencoder limits the quality where pixel-level accuracy matters; the model card of Stable
  Diffusion names illegible text and badly formed faces as limitations.
- Sampling is sequential and slower than a GAN: 50 steps with guidance are 100 passes of the U-Net.
- Prompts are cut at 77 tokens, and compositions such as "a red cube on top of a blue sphere" often
  fail.
- The license of the released weights restricts some uses, and the training data was scraped from
  the web.

## SiNND

```sinnd
import std.nn

# --- the frozen text encoder: the text tower of CLIP ViT-L/14 ---

layer TextBlock(x: [N, T, D]; heads: int) -> (y: [N, T, D]) {
    """Pre-norm block: causal self-attention and an MLP of width `4D` with CLIP's quick GELU."""
    h = x + MultiHeadAttention(LayerNorm(x); heads, causal=true)
    y = h + MLP(LayerNorm(h), act=QuickGELU)
}

layer TextEncoder(@dtype(:int64) tokens: [N, T]; dim: int, heads: int, layers: int,
                  vocab: int = 49408)
    -> (context: [N, T, dim]) {
    """
    Token and learned position embeddings, `layers` blocks and a final LayerNorm. The U-Net gets
    the states of all tokens, also of the padding.
    """
    param positions: [T, dim]
    h = Embedding(tokens, num=vocab; dim) .+ positions
    for i in 0:layers {
        h = TextBlock(h; heads)
    }
    context = LayerNorm(h)
}

# --- the denoising U-Net with cross-attention ---

layer TimeResidualBlock(x: [N, C, H, W], temb: [N, E]; out: int) -> (y: [N, out, H, W]) {
    """
    GroupNorm, SiLU and a 3x3 convolution, twice, with the projected time embedding added to
    every channel in between, plus the input (1x1 convolution if `C != out`).
    """
    h = Conv(SiLU(GroupNorm(x, groups=32)); out, kernel=3, pad=:same)
    h = h .+ Reshape(Linear(SiLU(temb); out), [N, out, 1, 1])
    h = Conv(SiLU(GroupNorm(h, groups=32)); out, kernel=3, pad=:same)
    if C == out {
        y = x + h
    } else {
        y = Conv(x; out, kernel=1) + h
    }
}

layer Attention(x: [N, L, D], context: [N, S, Dc]; heads: int) -> (y: [N, L, D]) {
    """Queries from the image positions `x`, keys and values from `context`, without biases."""
    q = Linear(x, out=D, use_bias=false)
    k = Linear(context, out=D, use_bias=false)
    v = Linear(context, out=D, use_bias=false)
    y = Linear(ScaledDotProductAttention(q, k, v; heads), out=D)
}

layer SpatialTransformer(x: [N, C, H, W], context: [N, S, Dc]; heads: int) -> (y: [N, C, H, W]) {
    """
    A pre-norm transformer block over the `H * W` positions between two 1x1 convolutions:
    self-attention, cross-attention to the conditioning `context` and a GEGLU feed-forward
    network; the input is added to the result.
    """
    h = Conv(GroupNorm(x, groups=32, eps=1e-6), out=C, kernel=1)
    h = Rearrange(h, [N, C, H, W], [N, (H, W), C])
    n = LayerNorm(h)
    h = h + Attention(n, n; heads)
    h = h + Attention(LayerNorm(h), context; heads)
    h = h + GatedMLP(LayerNorm(h), hidden=4C, act=GELU, use_bias=true)
    y = x + Conv(Rearrange(h, [N, (H, W), C], [N, C, H, W]), out=C, kernel=1)
}

layer Upsample(x: [N, C, H, W]) -> (y: [N, C, 2H, 2W]) {
    """Nearest-neighbor 2x upsampling followed by a 3x3 convolution."""
    y = Conv(Resize(x, scale=(2, 2)), out=C, kernel=3, pad=:same)
}

layer UNet(z: [N, C, H, W], t: [N], context: [N, S, Dc]; ch: int, multipliers: (int...),
           heads: int)
    -> (eps: [N, C, H, W]) {
    """
    Predicts the noise in the latent `z` at step `t`. Every level has two residual blocks on the
    way down and three on the way up, `multipliers[level] * ch` wide, each followed by a spatial
    transformer except on the lowest level. The blocks on the way up also get the feature maps of
    the way down (the first convolution, the blocks and the downsampled maps), the last one first.
    """
    let levels = len(multipliers)
    temb = Linear(TimestepEmbedding(t, dim=ch), out=4 * ch)
    temb = Linear(SiLU(temb), out=4 * ch)
    h = z
    skips = for i in 0:3levels {
        let level = i ÷ 3
        if i == 0 {
            h = Conv(h, out=ch, kernel=3, pad=:same)
        } else if i % 3 == 0 {
            h = Conv(h, out=multipliers[level - 1] * ch, kernel=3, stride=2, pad=1)
        } else {
            h = TimeResidualBlock(h, temb, out=multipliers[level] * ch)
            if level < levels - 1 {
                h = SpatialTransformer(h, context; heads)
            }
        }
        yield h
    }
    h = TimeResidualBlock(h, temb, out=multipliers[levels - 1] * ch)
    h = SpatialTransformer(h, context; heads)
    h = TimeResidualBlock(h, temb, out=multipliers[levels - 1] * ch)
    for i in 0:3levels {
        let from = 3levels - 1 - i
        let level = from ÷ 3
        h = TimeResidualBlock(Concat(h, skips[from], axis=1), temb, out=multipliers[level] * ch)
        if level < levels - 1 {
            h = SpatialTransformer(h, context; heads)
        }
        if from % 3 == 0 && level > 0 {
            h = Upsample(h)
        }
    }
    eps = Conv(SiLU(GroupNorm(h, groups=32)), out=C, kernel=3, pad=:same)
}

model LatentDiffusionDenoiser(z: [N, 4, H, W], t: [N], context: [N, S, 768]; ch: int = 320,
                              multipliers: (int...) = (1, 2, 4, 4), heads: int = 8)
    -> (eps: [N, 4, H, W]) {
    """
    The U-Net of Stable Diffusion 1.x: the noise in the latents `z` at the steps `t` (0 to 999),
    given the states `context` of the text encoder.
    """
    eps = UNet(z, t, context; ch, multipliers, heads)
}

# --- the first stage: a KL-regularized autoencoder with the compression 8 ---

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

layer Encoder(x: [N, 3, H, W]; ch: int, multipliers: (int...), z_channels: int)
    -> (z: [N, z_channels, Hz, Wz]) {
    """
    Two residual blocks per level (width `multipliers[i] * ch`), convolutions with stride 2
    between the levels (the right and bottom border padded by one), a middle block with
    attention, then GroupNorm, SiLU and a 3x3 convolution.
    """
    let last = len(multipliers) - 1
    let Hz = H / 2^last
    let Wz = W / 2^last
    h = Conv(x, out=ch, kernel=3, pad=:same)
    for i in 0:last + 1 {
        if i > 0 {
            h = Conv(Pad(h, pads=(0, 0, 0, 0, 0, 0, 1, 1)), out=multipliers[i - 1] * ch,
                     kernel=3, stride=2)
        }
        for j in 0:2 {
            h = ResidualBlock(h, out=multipliers[i] * ch)
        }
    }
    h = ResidualBlock(AttentionBlock(ResidualBlock(h)))
    z = Conv(SiLU(GroupNorm(h, groups=32, eps=1e-6)), out=z_channels, kernel=3, pad=:same)
}

layer Decoder(z: [N, Cz, Hz, Wz]; ch: int, multipliers: (int...)) -> (x: [N, 3, H, W]) {
    """
    The mirror of the encoder: a 1x1 and a 3x3 convolution, the middle block with attention,
    three residual blocks per level and upsampling between the levels; ends with GroupNorm, SiLU
    and a 3x3 convolution to RGB.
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

model LatentDiffusionAutoencoder(x: [N, 3, H, W]; ch: int = 128,
                                 multipliers: (int...) = (1, 2, 4, 4), channels: int = 4,
                                 scale: float = 0.18215)
    -> (z: [N, channels, Hz, Wz], reconstruction: [N, 3, H, W]) {
    """
    The autoencoder `kl-f8` of Stable Diffusion: maps an image in [-1, 1] to the mean and log
    variance of a Gaussian, draws the latent from it and decodes the latent. The diffusion model
    works on `z`, the latent times `scale`, which gives it about unit variance.
    """
    let Hz = H / 2^(len(multipliers) - 1)
    let Wz = W / 2^(len(multipliers) - 1)
    moments = Conv(Encoder(x; ch, multipliers, z_channels=2channels), out=2channels, kernel=1)
    (mean, logvar) = Split(moments, (channels, channels), axis=1)
    std = exp(0.5 * min(max(logvar, -30.0), 20.0))
    latent = mean + std .* random_normal_like(mean)
    z = scale * latent
    reconstruction = Decoder(latent; ch, multipliers)
}

# --- text to image: guided DDIM sampling in the latent space ---

model LatentDiffusion(@dtype(:int64) prompt: [N, length], @dtype(:int64) negative: [N, length],
                      noise: [N, 4, H, W]; length: int = 77, ch: int = 320,
                      multipliers: (int...) = (1, 2, 4, 4), heads: int = 8, text_dim: int = 768,
                      text_heads: int = 12, text_layers: int = 12, decoder_ch: int = 128,
                      scale: float = 0.18215, steps: int = 50, guidance: float = 7.5,
                      beta_first: float = 0.00085, beta_last: float = 0.012)
    -> (image: [N, 3, 8H, 8W]) {
    """
    Stable Diffusion 1.5: draws images in [0, 1] for the tokens of a prompt from Gaussian noise
    (64x64 for 512x512 pixels). Each of the `steps` DDIM steps without noise (`eta = 0`) predicts
    the noise with and without the prompt in one batch, extrapolates from the prediction without
    it by the factor `guidance`, and moves the latent to the previous step. The decoder of the
    autoencoder gives the image. `negative` are the tokens of the empty prompt, or of a text that
    the image should not show.
    """
    let train_steps = 1000
    let stride = train_steps ÷ steps
    let logs = for t in 0:train_steps {
        let root = sqrt(beta_first) + (sqrt(beta_last) - sqrt(beta_first)) * t / (train_steps - 1)
        yield log(1.0 - root^2)
    }
    let (times, signal, sigma, signal_next, sigma_next) = for i in 0:steps {
        let t = i * stride + 1
        let alpha_bar = exp(sum(logs[0:t + 1]))
        let next = exp(sum(logs[0:max(t - stride, 0) + 1]))
        yield (1.0 * t, sqrt(alpha_bar), sqrt(1.0 - alpha_bar), sqrt(next), sqrt(1.0 - next))
    }
    context = TextEncoder(Concat(negative, prompt, axis=0), dim=text_dim, heads=text_heads,
                          layers=text_layers)
    let predict = UNet(; ch, multipliers, heads)
    z = noise
    scan (t, a, s, a_next, s_next) in (const(times), const(signal), const(sigma),
                                       const(signal_next), const(sigma_next)), reverse=true {
        both = predict(Concat(z, z, axis=0), Expand(t, [2N]), context)
        (free, guided) = Split(both, (N, N), axis=0)
        eps = free + guidance * (guided - free)
        z = a_next .* (z - s .* eps) ./ a + s_next .* eps
    }
    image = min(max(0.5 * Decoder(z / scale, ch=decoder_ch; multipliers) + 0.5, 0.0), 1.0)
}
```

- **Fidelity:** faithful: Stable Diffusion 1.5 as configured in `v1-inference.yaml` with the default
  sampler of `txt2img.py`: 859,520,964 parameters in the U-Net, 123,060,480 in the text encoder and
  83,653,863 in the autoencoder, of which `LatentDiffusion` uses the decoder (49,490,199;
  1,032,071,643 in all). With the released weights, `LatentDiffusionDenoiser` matches
  `UNet2DConditionModel` of `diffusers` within 6.7e-6, and `LatentDiffusionAutoencoder` matches
  `AutoencoderKL` within 9.4e-5 on a photo and the same random numbers. `LatentDiffusion` with 5
  steps, two prompts and a negative prompt gives the images of a transcription of the official DDIM
  loop around the reference networks with a mean difference of 1.7e-5 (at most 4.7e-4; the guidance
  amplifies rounding errors).
- **Sampler:** 1000 steps with `√β` linear from `√0.00085` to `√0.012`; `steps` of them are used, 1,
  21, ..., 981 for the default 50. The last step goes to the noise level of step 0, not to the clean
  latent. All coefficients are constants computed with 64 bits.
- **Left out:** training losses, the tokenizer, the safety checker and the watermark of the official
  script. The official code computes the value and the gate of the feed-forward network with one
  projection, `GatedMLP` with two; `context` of `LatentDiffusionDenoiser` may have any length.
- **Std ops:** `MultiHeadAttention`, `LayerNorm`, `MLP`, `QuickGELU`, `Embedding`, `Conv`, `SiLU`,
  `GroupNorm`, `Reshape`, `Linear`, `ScaledDotProductAttention`, `Rearrange`, `GatedMLP`, `GELU`,
  `Resize`, `TimestepEmbedding`, `Concat`, `Pad`, `Split`, `exp`, `min`, `max`,
  `random_normal_like`, `const`, `Expand`.
- **Local layers:** `TextBlock`, `TextEncoder`, `TimeResidualBlock`, `Attention`,
  `SpatialTransformer`, `Upsample`, `UNet`, `ResidualBlock`, `AttentionBlock`, `Encoder`, `Decoder`.
- **ONNX:** all three models export with `sinnd-onnx`; the weights of `LatentDiffusion` need
  `--external-data` (4.1 GB). The sampling steps are one `Scan` whose body holds the U-Net (1154
  nodes). onnxruntime has no kernel for the opset 22 version of `RandomNormalLike`, so
  `LatentDiffusionAutoencoder` runs there with `--opset 21` or lower.

## References

- **Paper:** Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, Björn Ommer,
  "High-Resolution Image Synthesis with Latent Diffusion Models", CVPR 2022,
  <https://arxiv.org/abs/2112.10752>
- **Code:** <https://github.com/CompVis/latent-diffusion> (MIT), Stable Diffusion
  <https://github.com/CompVis/stable-diffusion> (CreativeML Open RAIL-M)
- **Reference implementation:** `UNet2DConditionModel` and `AutoencoderKL` of
  <https://github.com/huggingface/diffusers>, `CLIPTextModel` of
  <https://github.com/huggingface/transformers>; weights
  <https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5>
- **Further reading:** Jiaming Song, Chenlin Meng, Stefano Ermon, "Denoising Diffusion Implicit
  Models", 2020, <https://arxiv.org/abs/2010.02502>; Jonathan Ho, Tim Salimans, "Classifier-Free
  Diffusion Guidance", 2022, <https://arxiv.org/abs/2207.12598>; Dustin Podell et al., "SDXL:
  Improving Latent Diffusion Models for High-Resolution Image Synthesis", 2023,
  <https://arxiv.org/abs/2307.01952>; Simian Luo et al., "Latent Consistency Models: Synthesizing
  High-Resolution Images with Few-Step Inference", 2023, <https://arxiv.org/abs/2310.04378>; Axel
  Sauer et al., "Adversarial Diffusion Distillation", 2023, <https://arxiv.org/abs/2311.17042>
