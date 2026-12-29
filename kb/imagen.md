---
name: Imagen
authors: [Chitwan Saharia, William Chan, Saurabh Saxena, Lala Li, Jay Whang, et al.]
organization: [Google Research]
published: 2022-05-23
venue: NeurIPS 2022
field: generative/image
fields: [multimodal, vision/restoration]
tags: [diffusion, text-to-image, cascade, t5, cross-attention, classifier-free-guidance, dynamic-thresholding, u-net, super-resolution, pixel-space]
parameters:
  Base model (64x64): 2B
  Super-resolution (256x256): 600M
  Super-resolution (1024x1024): 400M
  T5-XXL encoder: 4.6B
sinnd: simplified
---

# Imagen

Imagen generates 1024x1024 images from text with a frozen T5-XXL language model as the text encoder
and a cascade of three diffusion models in pixel space: a 64x64 base model, then a 64-to-256 and a
256-to-1024 super-resolution model. It showed that scaling a frozen text encoder matters more than
scaling the image model, and it introduced dynamic thresholding, which makes high guidance weights
usable.

## Purpose and applications

Text-to-image synthesis needs a deep understanding of the prompt as well as photorealistic images.
Other systems used encoders trained on pairs of images and texts, such as [CLIP](clip.md), or
trained one with the image model. The paper asks whether a large language model trained on text
alone is a good encoder, and finds that a frozen T5-XXL is: a larger text encoder improves fidelity
and alignment more than a larger U-Net.

Neither code nor weights nor a public demo were released with the paper, which gives the risk of
misuse and the social biases of web-scale training data as the reasons. The paper is a reference for
later text-to-image and video models, and reimplementations exist.

## Key innovations

- **A frozen large language model as text encoder**: all three diffusion models are conditioned on
  the sequence of states of T5-XXL. The embeddings can be computed once and stored, so the size of
  the encoder adds little to the training.
- **Dynamic thresholding**: at every sampling step, `s` is a high percentile of the absolute values
  of the predicted clean image; if `s > 1`, the prediction is clipped to `[-s, s]` and divided by
  `s`. With high guidance weights the predictions leave the range of the data, and clipping to
  `[-1, 1]` oversaturates the images.
- **Efficient U-Net** for super-resolution: more residual blocks at the low resolutions and fewer at
  the high ones, skip connections scaled by `1/√2`, and downsampling before and upsampling after the
  convolutions of a block. It converges faster and samples 2 to 3 times faster.
- **Text and noise conditioning in the cascade**: the super-resolution models also read the text,
  and get the smaller image with Gaussian noise of a known strength, a technique of cascaded
  diffusion models that the paper finds critical.
- **DrawBench**: 200 prompts in 11 categories for the comparison of text-to-image models by human
  raters.

## Architecture

Reference variant: the full cascade. The encoder of T5-XXL turns the prompt into a sequence of
states of width 4096. The base model has the U-Net of guided diffusion (ADM) with 512 base channels,
widths 512, 1024, 1536 and 2048, three residual blocks per level and attention with 64 channels per
head at the resolutions 32, 16 and 8. The attention layers read the text, too: its projected states
are put before the keys and values of the image. An attention-pooled vector of the text is added to
the time embedding, which scales and shifts the normalizations.

The super-resolution models are Efficient U-Nets with 128, 256, 512 and 1024 channels and 2, 4, 8
and 8 residual blocks. The 64-to-256 model has self-attention with text on the lowest level; the
256-to-1024 model has only cross-attention to the text there and is trained on crops from 64 to 256
pixels.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids, noise | `[N, T]`, `[N, 3, 64, 64]` |
| Text encoder | T5-XXL: 24 blocks, width 4096, 64 heads | `[N, T, 4096]` |
| Embedding | time (sinusoidal, two linear layers) plus pooled text | `[N, 2048]` |
| Base, level 0 | 3x3 convolution, 3 residual blocks, downsampling block | `[N, 512, 32, 32]` |
| Base, level 1 to 3 | 3x residual block + attention; downsampling blocks between the levels | `[N, 1024, 16, 16]`, `[N, 1536, 8, 8]`, `[N, 2048, 8, 8]` |
| Base, middle and up | residual block, attention, residual block; 4 blocks per level with skips | `[N, 512, 64, 64]` |
| Base sampler | guided ancestral steps with dynamic thresholding | `[N, 3, 64, 64]` |
| Super-resolution 1 | the same sampler with an Efficient U-Net on the enlarged image and noise | `[N, 3, 256, 256]` |
| Super-resolution 2 | the same without self-attention | `[N, 3, 1024, 1024]` |

All models predict the noise in continuous time. The first two use the cosine schedule, the last the
linear schedule of [DDPM](ddpm.md).

## Features

- Text-to-image at 1024x1024.
- Guidance weights far above those of earlier models without saturated images; the paper reports its
  COCO result with 1.35 for the base model and 8.0 for super-resolution.
- The strength of the noise on the smaller image is a setting for sampling: with noise and high
  guidance, the super-resolution models remove artifacts and give varied results.
- No release of code or weights.

## Compute and data

- **Training data:** about 460M image-text pairs from internal datasets and 400M from LAION.
- **Training cost:** batch size 2048 and 2.5M steps for every model, 256 TPU v4 chips for the base
  model and 128 for each super-resolution model; Adafactor for the base model, Adam for the others.
  The text embeddings are set to zero for 10 % of the samples.
- **Results:** zero-shot FID-30K on MS-COCO 256x256: 7.27, against 10.39 for DALL-E 2, 12.24 for
  GLIDE and 7.55 for Make-A-Scene, which was trained on COCO. Human raters prefer Imagen's image to
  the real one in 39.5 % of the cases and rate the alignment with the caption alike (91.4 against
  91.9). On DrawBench they prefer it to DALL-E 2, GLIDE, latent diffusion and VQGAN+CLIP in fidelity
  and alignment.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Base model, 300M to 2B | 2022 | Smaller U-Nets of the ablation; a larger text encoder helps more | — |
| T5 small to XXL, BERT, CLIP as encoder | 2022 | CLIP is similar to T5-XXL on COCO, but raters prefer T5-XXL on DrawBench | — |
| Imagen Video | 2022 | Cascade of seven video diffusion models with the same text encoder | — |
| Latent diffusion | 2021 | Diffusion in the latent space of an autoencoder instead of a cascade in pixel space | [Latent diffusion](latent-diffusion.md) |

## Lineage

- **Predecessors:** [DDPM](ddpm.md), improved DDPM and guided diffusion (the U-Net, the cosine
  schedule), cascaded diffusion models (the cascade and its noise conditioning), GLIDE
  (text-conditional diffusion), [T5](t5.md) (the text encoder), classifier-free guidance.
- **Successors:** Imagen Video; T5 as text encoder in Stable Diffusion 3 ([MMDiT](mmdit.md)) and
  [FLUX](flux.md).

## Strengths and weaknesses

### Strengths

- The best zero-shot FID on COCO at its publication, better than models trained on COCO.
- The text encoder needs no training with images, and improves with the size of the language model.
- Dynamic thresholding is a change of the sampler only.
- Simpler than DALL-E 2, which needs a learned prior for image embeddings.

### Weaknesses

- Three diffusion models in a row in pixel space, each with two evaluations per step, and a text
  encoder larger than all of them together.
- Raters prefer its images of people clearly less than its other images (39.5 % overall, 43.9 %
  without people).
- Without released code and weights, results cannot be reproduced exactly; the paper leaves details
  of the architecture and the sampler open.

## SiNND

```sinnd
import std.nn

# --- the frozen text encoder: T5 v1.1 ---

layer TextBlock(x: [N, T, D], bias: [N, H, T, T]; heads: int, ffn: int) -> (y: [N, T, D]) {
    """Pre-norm self-attention with unscaled scores plus `bias`, then a gated GELU network."""
    n = RMSNorm(x, eps=1e-6)
    q = Linear(n, out=D, use_bias=false)
    k = Linear(n, out=D, use_bias=false)
    v = Linear(n, out=D, use_bias=false)
    a = ScaledDotProductAttention(q, k, v, mask=bias, scale=1.0; heads)
    h = x + Linear(a, out=D, use_bias=false)
    y = h + GatedMLP(RMSNorm(h, eps=1e-6), hidden=ffn, act=GELU(; approximate=:tanh))
}

layer TextEncoder(@dtype(:int64) tokens: [N, T]; vocab: int, dim: int, heads: int, ffn: int,
                  layers: int)
    -> (context: [N, T, dim]) {
    """
    The encoder of T5: token embeddings, `layers` blocks that share one table of relative
    position biases, and a final RMSNorm. Padding (token 0) is masked.
    """
    padding = Unsqueeze(Unsqueeze(Where(Equal(tokens, 0), -1e9, 0.0), axis=1), axis=1)
    bias = RelativePositionBias(; heads, rows=T)() .+ padding
    h = Embedding(tokens, num=vocab; dim)
    for i in 0:layers {
        h = TextBlock(h, bias; heads, ffn)
    }
    context = RMSNorm(h, eps=1e-6)
}

# --- parts of the U-Nets ---

layer ResidualBlock(x: [N, C, H, W], emb: [N, E]; out: int, resample: layer = nothing,
                    project: bool = false)
    -> (y: [N, out, _, _]) {
    """
    GroupNorm, SiLU and a 3x3 convolution, twice; the second normalization is scaled and shifted
    per channel by the projected embedding of the time and the text. The input is added, after a
    1x1 convolution if `C != out` or `project`. A block that halves or doubles the resolution applies
    `resample` before the first convolution and to the added input.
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
    if C == out && !project {
        y = x + h
    } else {
        y = Conv(x; out, kernel=1) + h
    }
}

layer TextAttention(x: [N, C, H, W], context: [N, T, D]; heads: int, hidden: int = C,
                    self_attention: bool = true)
    -> (y: [N, C, H, W]) {
    """
    Attention of the spatial positions to the text, and with `self_attention` also to all
    positions: the keys and values of the text are put before those of the image. `hidden` is the
    width of queries, keys and values. The input is added to the result.
    """
    h = Rearrange(GroupNorm(x, groups=32), [N, C, H, W], [N, (H, W), C])
    text = LayerNorm(context)
    q = Linear(h, out=hidden)
    k = Linear(text, out=hidden)
    v = Linear(text, out=hidden)
    if self_attention {
        k = Concat(k, Linear(h, out=hidden), axis=1)
        v = Concat(v, Linear(h, out=hidden), axis=1)
    }
    a = Linear(ScaledDotProductAttention(q, k, v; heads), out=C)
    y = x + Rearrange(a, [N, (H, W), C], [N, C, H, W])
}

layer AttentionPool(context: [N, T, D]) -> (y: [N, D]) {
    """One vector for the text: the mean of its states, weighted by attention to a learned query."""
    param query: [D]
    h = LayerNorm(context)
    weights = Softmax(Sum(h .* query, axes=-1) / sqrt(D))
    y = Sum(Unsqueeze(weights, axis=-1) .* h, axes=1)
}

layer TimeTextEmbedding(t: [N], context: [N, T, D]; dim: int, out: int) -> (emb: [N, out]) {
    """The embedding of the time `t` (0 to 1000) plus the projected text vector."""
    h = Linear(SiLU(Linear(TimestepEmbedding(t; dim); out)); out)
    emb = h + Linear(AttentionPool(context); out)
}

# --- the text-conditional U-Net of the 64x64 model ---

layer BaseUNet(x: [N, 3, S, S], t: [N], context: [N, T, D]; ch: int, multipliers: (int...),
               blocks: int, head_dim: int)
    -> (eps: [N, 3, S, S]) {
    """
    Every level has `blocks` residual blocks on the way down and one more on the way up,
    `multipliers[level] * ch` wide, each followed by attention at resolutions up to 32x32;
    residual blocks also change the resolution between the levels. The blocks on the way up also
    get the feature maps of the way down (the first convolution, the blocks and the downsampled
    maps), the last one first.
    """
    let levels = len(multipliers)
    let stages = blocks + 1
    emb = TimeTextEmbedding(t, context, dim=ch, out=4 * ch)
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
                h = TextAttention(h, context, heads=multipliers[level] * ch / head_dim)
            }
        }
        yield h
    }
    h = ResidualBlock(h, emb, out=multipliers[levels - 1] * ch)
    h = TextAttention(h, context, heads=multipliers[levels - 1] * ch / head_dim)
    h = ResidualBlock(h, emb, out=multipliers[levels - 1] * ch)
    for i in 0:stages * levels {
        let from = stages * levels - 1 - i
        let level = from ÷ stages
        h = ResidualBlock(Concat(h, skips[from], axis=1), emb, out=multipliers[level] * ch)
        if S / 2^level <= 32 {
            h = TextAttention(h, context, heads=multipliers[level] * ch / head_dim)
        }
        if from % stages == 0 && level > 0 {
            h = ResidualBlock(h, emb, out=multipliers[level] * ch, resample=Resize(; scale=(2, 2)))
        }
    }
    eps = Conv(SiLU(GroupNorm(h, groups=32)), out=3, kernel=3, pad=:same)
}

# --- the Efficient U-Net of the super-resolution models ---

layer EfficientUNet(x: [N, 3, S, S], t: [N], context: [N, T, D], low: [N, 3, L, L], aug_level: [N];
                    widths: (int...), blocks: (int...), heads: int, self_attention: bool)
    -> (eps: [N, 3, S, S]) {
    """
    Predicts the noise in `x` given the smaller image `low` with noise of the strength
    `aug_level` (0 to 1). Every down block starts with a convolution of stride 2 and every up block ends with
    2x upsampling and a convolution, so all residual blocks work at the lower resolution; most of
    them are on the lowest levels, and only the lowest level has attention. The features of the
    way down are added on the way up, scaled by `1 / √2`.
    """
    let levels = len(widths)
    emb = TimeTextEmbedding(t, context, dim=widths[0], out=4 * widths[0])
    noise_level = Linear(TimestepEmbedding(1000.0 * aug_level, dim=widths[0]), out=4 * widths[0])
    emb = emb + Linear(SiLU(noise_level), out=4 * widths[0])
    wide = Resize(low, size=(S, S), mode=:linear)
    h = Conv(Concat(x, wide, axis=1), out=widths[0], kernel=3, pad=:same)
    skips = for i in 0:levels {
        yield h
        h = Conv(h, out=widths[i], kernel=3, stride=2, pad=1)
        for j in 0:blocks[i] {
            h = ResidualBlock(h, emb, out=widths[i], project=true)
        }
        if i == levels - 1 {
            h = TextAttention(h, context, hidden=2 * widths[i]; heads, self_attention)
        }
    }
    for i in 0:levels {
        let level = levels - 1 - i
        for j in 0:blocks[level] {
            h = ResidualBlock(h, emb, out=widths[level], project=true)
        }
        if i == 0 {
            h = TextAttention(h, context, hidden=2 * widths[level]; heads, self_attention)
        }
        h = Conv(Resize(h, scale=(2, 2)), out=widths[max(level - 1, 0)], kernel=3, pad=:same)
        h = h + skips[level] / sqrt(2.0)
    }
    eps = Conv(h, out=3, kernel=1)
}

# --- guided ancestral sampling with dynamic thresholding ---

layer DynamicThreshold(x: [N, C, H, W]; percentile: float) -> (y: [N, C, H, W]) {
    """
    Clips every image to `[-s, s]` and divides it by `s`, the given percentile of its absolute
    values, but at least 1.
    """
    let count = C * H * W
    let position = percentile / 100.0 * (count - 1)
    let below = floor(position)
    (largest, _) = TopK(Reshape(abs(x), [N, count]), k=count - below)
    lower = largest[:, count - below - 1]
    upper = largest[:, count - below - 2]
    s = Reshape(max(lower + (position - below) * (upper - lower), 1.0), [N, 1, 1, 1])
    y = min(max(x, -s), s) ./ s
}

layer Sampler(noise: [N, C, S, S], context: [N, T, D], low: [N, C, L, L] = nothing;
              denoiser: layer, guidance: float, steps: int, schedule: enum(:cosine, :linear),
              percentile: float = 99.5, gamma: float = 0.0, aug_level: float = 0.0)
    -> (image: [N, C, S, S]) {
    """
    Ancestral sampling from the time 1 to 0 in uniform steps. A step predicts the noise with and
    without the text (zeros) in one batch, extrapolates from the prediction without it by the
    factor `guidance`, thresholds the clean image and draws the next image; the result is the
    last clean image. The noise levels follow from the log signal-to-noise ratio of `schedule`,
    `gamma` blends the lower (0) and the upper (1) bound of the variance. The smaller image `low`
    gets noise of the strength `aug_level`.
    """
    let half_pi = 1.5707963267948966
    let limit = atan(exp(-10.0))
    let log_snr = for i in 0:steps + 1 {
        let time = 1.0 * i / steps
        let angle = limit + (half_pi - 2.0 * limit) * time
        let decay = 1.0e-4 + 0.1 * time + 9.95 * time^2
        yield ifelse(schedule == :cosine, 2.0 * log(cos(angle) / sin(angle)), -log(exp(decay) - 1.0))
    }
    let (times, to_clean, from_noise, mean_clean, mean_x, sigma) = for i in 0:steps {
        let alpha = sqrt(1.0 / (1.0 + exp(-log_snr[i + 1])))
        let variance = 1.0 / (1.0 + exp(log_snr[i + 1]))
        let next_alpha = sqrt(1.0 / (1.0 + exp(-log_snr[i])))
        let next_variance = 1.0 / (1.0 + exp(log_snr[i]))
        let kept = exp(log_snr[i + 1] - log_snr[i])
        yield (1000.0 * (i + 1) / steps, 1.0 / alpha, sqrt(variance) / alpha,
               (1.0 - kept) * next_alpha, kept * next_alpha / alpha,
               sqrt((1.0 - kept) * next_variance^(1.0 - gamma) * variance^gamma))
    }
    states = Concat(zeros_like(context), context, axis=0)
    if !isnothing(low) {
        let angle = limit + (half_pi - 2.0 * limit) * aug_level
        low = cos(angle) * low + sin(angle) * random_normal_like(low)
        low = Concat(low, low, axis=0)
    }
    x = noise
    clean = noise
    scan (t, a, b, c, d, s) in (const(times), const(to_clean), const(from_noise),
                                const(mean_clean), const(mean_x), const(sigma)), reverse=true {
        if isnothing(low) {
            both = denoiser(Concat(x, x, axis=0), Expand(t, [2N]), states)
        } else {
            both = denoiser(Concat(x, x, axis=0), Expand(t, [2N]), states, low,
                            full([2N], value=aug_level))
        }
        (free, guided) = Split(both, (N, N), axis=0)
        eps = guidance * guided + (1.0 - guidance) * free
        clean = DynamicThreshold(a .* x - b .* eps; percentile)
        x = c .* clean + d .* x + s .* random_normal_like(x)
    }
    image = clean
}

# --- the models ---

model ImagenTextEncoder(@dtype(:int64) tokens: [N, T]; vocab: int = 32128, dim: int = 4096,
                        heads: int = 64, ffn: int = 10240, layers: int = 24)
    -> (context: [N, T, dim]) {
    """The encoder of T5 v1.1 XXL: a state for every token of the prompt."""
    context = TextEncoder(tokens; vocab, dim, heads, ffn, layers)
}

model ImagenDenoiser(x: [N, 3, size, size], t: [N], context: [N, T, text_dim]; size: int = 64,
                     ch: int = 512, multipliers: (int...) = (1, 2, 3, 4), blocks: int = 3,
                     head_dim: int = 64, text_dim: int = 4096)
    -> (eps: [N, 3, size, size]) {
    """The 64x64 model (2B parameters): the noise in the images `x` at the times `t` (0 to 1000)."""
    eps = BaseUNet(x, t, context; ch, multipliers, blocks, head_dim)
}

model ImagenSuperResolution(x: [N, 3, size, size], t: [N], context: [N, T, text_dim],
                            low: [N, 3, L, L], aug_level: [N]; size: int = 256,
                            widths: (int...) = (128, 256, 512, 1024),
                            blocks: (int...) = (2, 4, 8, 8), heads: int = 8,
                            self_attention: bool = true, text_dim: int = 4096)
    -> (eps: [N, 3, size, size]) {
    """
    The model for 64x64 to 256x256; with `self_attention=false` and `size=1024` the one for
    256x256 to 1024x1024.
    """
    eps = EfficientUNet(x, t, context, low, aug_level; widths, blocks, heads, self_attention)
}

model Imagen(@dtype(:int64) tokens: [N, T], noise: [N, 3, 64, 64], noise_256: [N, 3, 256, 256],
             noise_1024: [N, 3, 1024, 1024]; vocab: int = 32128, text_dim: int = 4096,
             text_heads: int = 64, text_ffn: int = 10240, text_layers: int = 24, ch: int = 512,
             multipliers: (int...) = (1, 2, 3, 4), base_blocks: int = 3, head_dim: int = 64,
             widths: (int...) = (128, 256, 512, 1024), blocks: (int...) = (2, 4, 8, 8),
             heads: int = 8, steps: int = 250, guidance: float = 1.35,
             upper_guidance: float = 8.0, aug_level: float = 0.1)
    -> (image: [N, 3, 1024, 1024]) {
    """
    Text to image: draws 64x64 images in [-1, 1] for the tokens of a prompt from Gaussian noise,
    then the 256x256 and the 1024x1024 images from the smaller ones.
    """
    context = TextEncoder(tokens, dim=text_dim, heads=text_heads, ffn=text_ffn,
                          layers=text_layers; vocab)
    base = Sampler(noise, context, denoiser=BaseUNet(; ch, multipliers, blocks=base_blocks, head_dim),
                   schedule=:cosine; guidance, steps)
    middle = Sampler(noise_256, context, base, guidance=upper_guidance, schedule=:cosine,
                     denoiser=EfficientUNet(; widths, blocks, heads, self_attention=true);
                     steps, aug_level)
    image = Sampler(noise_1024, context, middle, guidance=upper_guidance, schedule=:linear,
                    denoiser=EfficientUNet(; widths, blocks, heads, self_attention=false);
                    steps, aug_level)
}
```

- **Fidelity:** simplified: the whole cascade at the sizes of the paper (8,148,218,121 parameters),
  but there is no code, and some details are not published. The text encoder is that of T5 v1.1 XXL
  (4,762,310,656 parameters; 4.63B without the token embeddings, the 4.6B of the paper). The base
  model follows Appendix F.1 and the code of guided diffusion, which the paper names as its source:
  2,387,243,011 parameters (paper: 2B). The Efficient U-Nets follow Figures A.27 to A.30 and
  Appendices F.2 and F.3: 503,530,627 and 495,133,827 parameters (paper: 600M and 400M).
- **Verification:** at reduced sizes with random weights, `ImagenTextEncoder` matches
  `T5EncoderModel` of `transformers` within 5e-6, `ImagenDenoiser` a transcription of the U-Net of
  guided diffusion with text keys and values within 9.6e-6, and `ImagenSuperResolution` a
  transcription of the figures within 3.4e-5. `Imagen` with 3 steps per model matches a
  transcription of the sampler formulas of Appendix A within 1.4e-5.
- **Own choices where the paper is silent:** the pooling (one learned query), the way the noise
  strength is embedded, the widths of the skip connections of the Efficient U-Net (the upsampling
  convolution already has the width of the next level), bilinear enlargement of the smaller image,
  the limits of the log signal-to-noise ratio (±20), 250 steps, the noise strength 0.1 and the lower
  bound of the variance (`gamma=0.0`). The percentile 99.5 is that of Figure A.10. The configuration
  lists four levels with stride 2, which the block follows; Figure A.30 shows five.
- **Left out:** the tokenizer and the training losses.
- **Std ops:** `RMSNorm`, `Linear`, `ScaledDotProductAttention`, `GatedMLP`, `GELU`, `Unsqueeze`,
  `Where`, `Equal`, `RelativePositionBias`, `Embedding`, `SiLU`, `GroupNorm`, `Conv`, `Split`,
  `Reshape`, `Rearrange`, `LayerNorm`, `Concat`, `Softmax`, `Sum`, `TimestepEmbedding`, `AvgPool`,
  `Resize`, `max`, `TopK`, `abs`, `min`, `zeros_like`, `random_normal_like`, `const`, `Expand`,
  `full`.
- **Local layers:** `TextBlock`, `TextEncoder`, `ResidualBlock`, `TextAttention`, `AttentionPool`,
  `TimeTextEmbedding`, `BaseUNet`, `EfficientUNet`, `DynamicThreshold`, `Sampler`.
- **ONNX:** all models export with `sinnd-onnx`; the weights of `Imagen` need `--external-data` (33
  GB). The three samplers are `Scan` nodes with 1316, 1054 and 1042 nodes in their bodies.
  onnxruntime has no kernel for the opset 22 version of `RandomNormalLike`, so `Imagen` runs there
  with `--opset 21` or lower.

## References

- **Paper:** Chitwan Saharia, William Chan, Saurabh Saxena, Lala Li, Jay Whang, et al.,
  "Photorealistic Text-to-Image Diffusion Models with Deep Language Understanding", NeurIPS 2022,
  <https://arxiv.org/abs/2205.11487>
- **Code:** not released.
- **Reference implementation:** <https://github.com/lucidrains/imagen-pytorch> (unofficial), the
  text encoder as `T5EncoderModel` of <https://github.com/huggingface/transformers>
- **Further reading:** Jonathan Ho et al., "Cascaded Diffusion Models for High Fidelity Image
  Generation", 2021, <https://arxiv.org/abs/2106.15282>; Alex Nichol, Prafulla Dhariwal, "Improved
  Denoising Diffusion Probabilistic Models", 2021, <https://arxiv.org/abs/2102.09672>; Prafulla
  Dhariwal, Alex Nichol, "Diffusion Models Beat GANs on Image Synthesis", 2021,
  <https://arxiv.org/abs/2105.05233>; Jonathan Ho et al., "Imagen Video: High Definition Video
  Generation with Diffusion Models", 2022, <https://arxiv.org/abs/2210.02303>
