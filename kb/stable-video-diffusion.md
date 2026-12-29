---
name: Stable Video Diffusion
aliases: [SVD, SVD-XT]
authors: [Andreas Blattmann, Tim Dockhorn, Sumith Kulal, Daniel Mendelevitch, Maciej Kilian, et al.]
organization: [Stability AI]
published: 2023-11-25
field: generative/video
fields: [generative/image, vision/3d]
tags: [diffusion, latent-space, image-to-video, u-net, temporal-attention, temporal-convolution, edm, classifier-free-guidance, data-curation]
parameters:
  U-Net (SVD and SVD-XT): 1.52B
  SVD-XT with image encoder and autoencoder: 2.25B
compute:
  SVD U-Net: 22.4 TMACs @ 14x576x1024
  SVD-XT U-Net: 40.0 TMACs @ 25x576x1024
license: MIT (code), Stability AI Community License (weights)
sinnd: faithful
---

# Stable Video Diffusion

SVD is a latent video diffusion model built from the image model Stable Diffusion 2.1 by inserting
temporal layers into its U-Net. The released models continue a single image to a video of 14 frames
at 576x1024 (SVD-XT: 25 frames). The paper is as much about data: it separates three training stages
and curates a pretraining set of 152M clips systematically.

## Purpose and applications

Latent video models had been made from image models by inserting temporal layers and fine-tuning on
small, high-quality video sets, but the training methods varied widely, and there was no agreement
on how to select video data. The paper identifies three stages (text-to-image pretraining, video
pretraining at low resolution, high-resolution video fine-tuning) and shows that a well-curated
pretraining set gives gains that persist after high-quality fine-tuning.

The resulting base model is a general representation of motion, which the authors fine-tune for
text-to-video, image-to-video, frame interpolation, camera motion (LoRA) and the generation of
multiple views of an object. The released weights are for image-to-video; SV3D (views around an
object) and SV4D (views of a moving object) build on them.

## Key innovations

- **Systematic curation of video data**: clips are split by a cascade of cut detectors at several
  frame rates, captioned, and annotated with optical flow, detected text, aesthetics and text-image
  similarity. For each annotation, models trained on filtered subsets are ranked by human
  preference, which sets the threshold; that reduces LVD from 577M to 152M clips.
- **Separate training stages**: studies with human raters show that both a pretrained image model
  and curated video pretraining improve the result.
- **Noise schedule for higher resolutions**: the image model is first fine-tuned to the continuous
  noise levels of EDM, and the noise is shifted upwards for every larger resolution.
- **Guidance that grows along the frames**: a constant guidance scale either loses the input image
  or oversaturates; the scale increases linearly from the first to the last frame.
- **A video prior for 3D**: fine-tuned on orbits around objects, the model beats a fine-tuned image
  model and earlier specialized methods in multi-view generation.

The temporal layers themselves are those of Video LDM.

## Architecture

Reference variant: SVD-XT, 25 frames at 576x1024, as latents of 72x128x4. The U-Net has 1521M
parameters, 656M of them in temporal layers. It has the levels of Stable Diffusion 2.1 (320, 640,
1280 and 1280 channels). Each residual block works on every frame and is followed by a second one
with 3x1x1 convolutions along the frames. Each spatial transformer (self-attention over the
positions of a frame, cross-attention, GEGLU feed-forward) is followed by a transformer over the
frames at every position, which gets an embedding of the frame number. A learned weight per block
blends the spatial output with the temporal one.

| Stage | Operation | Output shape |
|---|---|---|
| Input | image, noise | `[N, 3, 576, 1024]`, `[N, 25, 4, 72, 128]` |
| Image encoder | CLIP ViT-H/14 on the image at 224x224 | `[N, 1, 1024]` |
| Autoencoder | encoder on the image with a little noise, repeated for every frame | `[N, 25, 4, 72, 128]` |
| Stem | noisy and image latents concatenated, 3x3 convolution | `[N, 25, 320, 72, 128]` |
| Level 0 | 2x residual block + transformer (spatial and temporal) | `[N, 25, 320, 72, 128]` |
| Level 1, 2 | downsample, 2x residual block + transformer | `[N, 25, 640, 36, 64]`, `[N, 25, 1280, 18, 32]` |
| Level 3 | downsample, 2 residual blocks | `[N, 25, 1280, 9, 16]` |
| Middle | residual block, transformer, residual block | `[N, 25, 1280, 9, 16]` |
| Up 3, 2, 1, 0 | 3 residual blocks per level with skips, transformers at levels 2 to 0 | `[N, 25, 320, 72, 128]` |
| Output | GroupNorm, SiLU, 3x3 convolution | `[N, 25, 4, 72, 128]` |
| Decoder | autoencoder with temporal layers | `[N, 25, 3, 576, 1024]` |

The embeddings of the frame rate, of a *motion bucket* (the amount of motion) and of the strength of
the noise on the input image are added to the time embedding. Sampling uses 30 Euler steps (SVD: 25)
between the noise levels 700 and 0.002 on the v-prediction, with a guidance from 1.5 for the first
to 3.0 for the last frame; the prediction without the image has zeros in place of both its embedding
and its latent. The decoder is the one of Stable Diffusion, fine-tuned with temporal residual blocks
for consistent frames.

## Features

- Image-to-video at 576x1024: 14 frames (SVD) or 25 frames (SVD-XT), at most 4 seconds.
- Frame rate and amount of motion are inputs.
- No text input in the released models; the CLIP embedding of the image takes the place of the text.
- A variant with the frame-wise decoder of the image model is available for both models.
- About 100 s per video for SVD and 180 s for SVD-XT on an A100, according to the model card.

## Compute and data

- **Training data:** LVD, 577M annotated clips (212 years of video), filtered to LVD-F with 152M
  clips; fine-tuning on about 1M clips of high quality. The image model was trained on subsets of
  LAION-5B.
- **Training cost:** about 200,000 A100 hours. Video pretraining: 150k iterations at 256x384 with 14
  frames and batch size 1536, then 100k at 320x576 with batch size 768. Image-to-video: 50k
  iterations at 320x576 and 50k at 576x1024, batch size 768.
- **Results:** zero-shot text-to-video on UCF-101 (the base model): FVD 242.02, against 355.20 for
  PYOCO, 367.23 for Make-A-Video and 550.61 for Video LDM. Human raters prefer the 25-frame
  image-to-video model to Gen-2 and Pika. Multi-view generation on Google Scanned Objects: PSNR
  16.83, against 15.29 for SyncDreamer and 14.87 for Zero123.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Video LDM | 2023 | Predecessor with the same kind of temporal layers in Stable Diffusion | — |
| SVD | 2023 | 14 frames, 25 sampling steps, guidance 1.0 to 2.5; same U-Net | — |
| SVD-XT | 2023 | Fine-tuned from SVD for 25 frames | — |
| SVD-MV | 2023 | Fine-tuned on renderings of Objaverse and on MVImgNet for multiple views of an object | — |
| SV3D | 2024 | 21 views on an orbit around an object at 576x576, optionally with a given camera path | — |
| SV4D | 2024 | Views of a moving object: 5 frames from 8 cameras at a time | — |

## Lineage

- **Predecessors:** [Latent diffusion](latent-diffusion.md) (Stable Diffusion 2.1), Video LDM
  ("Align your Latents": the temporal layers), EDM (noise levels and preconditioning),
  [CLIP](clip.md) (the image encoder).
- **Successors:** SV3D and SV4D. Later open video models such as [CogVideoX](cogvideox.md) and
  [Wan](wan.md) use diffusion transformers over all frames instead of a U-Net.

## Strengths and weaknesses

### Strengths

- Starts from a strong image model and adds only temporal layers.
- Its base model can be fine-tuned to new tasks with few iterations (about 10k for interpolation,
  12k for multiple views).
- Released code and weights for image-to-video.
- The curation method does not depend on the model.

### Weaknesses

- Short clips of at most 4 seconds; some videos have no motion or only a slow camera pan.
- Expensive: every step runs the U-Net on all frames twice, 80 TMACs for SVD-XT.
- The released models cannot be controlled with text, and render text and faces badly.

- The license of the weights restricts commercial use by larger companies.

## SiNND

```sinnd
import std.nn

# --- the spatio-temporal U-Net ---

layer VideoResidualBlock(x: [N, F, C, H, W], temb: [N, E]; out: int) -> (y: [N, F, out, H, W]) {
    """
    The residual block of the image model on every frame, then one with 3x1x1 convolutions along
    the frames; both add the projected time embedding. A learned weight blends the output of the
    first with that of the second.
    """
    param mix: [1]
    per_frame = Rearrange(x, [N, F, C, H, W], [(N, F), C, H, W])
    h = Conv(SiLU(GroupNorm(per_frame, groups=32)); out, kernel=3, pad=:same)
    h = Rearrange(h, [(N, F), out, H, W], [N, F, out, H, W]) .+
        Reshape(Linear(SiLU(temb); out), [N, 1, out, 1, 1])
    h = Rearrange(h, [N, F, out, H, W], [(N, F), out, H, W])
    h = Conv(SiLU(GroupNorm(h, groups=32)); out, kernel=3, pad=:same)
    if C == out {
        h = per_frame + h
    } else {
        h = Conv(per_frame; out, kernel=1) + h
    }
    spatial = Rearrange(h, [(N, F), out, H, W], [N, out, F, H, W])
    h = Conv(SiLU(GroupNorm(spatial, groups=32)); out, kernel=(3, 1, 1), pad=:same)
    h = h .+ Reshape(Linear(SiLU(temb); out), [N, out, 1, 1, 1])
    h = Conv(SiLU(GroupNorm(h, groups=32)); out, kernel=(3, 1, 1), pad=:same)
    temporal = spatial + h
    alpha = sigmoid(mix)
    y = Rearrange(alpha .* spatial + (1.0 - alpha) .* temporal, [N, out, F, H, W],
                  [N, F, out, H, W])
}

layer Attention(x: [N, L, D], context: [N, S, Dc]; heads: int) -> (y: [N, L, D]) {
    """Queries from the tokens `x`, keys and values from `context`, without biases."""
    q = Linear(x, out=D, use_bias=false)
    k = Linear(context, out=D, use_bias=false)
    v = Linear(context, out=D, use_bias=false)
    y = Linear(ScaledDotProductAttention(q, k, v; heads), out=D)
}

layer TransformerBlock(x: [N, L, D], context: [N, S, Dc]; heads: int) -> (y: [N, L, D]) {
    """Pre-norm self-attention, cross-attention to `context` and a GEGLU feed-forward network."""
    n = LayerNorm(x)
    h = x + Attention(n, n; heads)
    h = h + Attention(LayerNorm(h), context; heads)
    y = h + GatedMLP(LayerNorm(h), hidden=4D, act=GELU, use_bias=true)
}

layer VideoTransformer(x: [N, F, C, H, W], context: [N, S, Dc]; head_dim: int)
    -> (y: [N, F, C, H, W]) {
    """
    A transformer block over the `H * W` positions of every frame, then one over the `F` frames
    at every position. The second gets an embedding of the frame number and starts with another
    feed-forward network; a learned weight blends the outputs of both.
    """
    let heads = C / head_dim
    param mix: [1]
    h = Rearrange(x, [N, F, C, H, W], [(N, F), C, H, W])
    h = Rearrange(GroupNorm(h, groups=32, eps=1e-6), [(N, F), C, H, W], [(N, F), (H, W), C])
    per_frame = Rearrange(Expand(Unsqueeze(context, axis=1), [N, F, S, Dc]), [N, F, S, Dc],
                          [(N, F), S, Dc])
    spatial = TransformerBlock(Linear(h, out=C), per_frame; heads)
    frame = Linear(SiLU(Linear(TimestepEmbedding(arange(F), dim=C), out=4C)), out=C)
    h = Rearrange(spatial, [(N, F), (H, W), C], [(N, H, W), F, C]) .+ frame
    h = h + GatedMLP(LayerNorm(h), hidden=4C, act=GELU, use_bias=true)
    per_position = Rearrange(Expand(Reshape(context, [N, 1, 1, S, Dc]), [N, H, W, S, Dc]),
                             [N, H, W, S, Dc], [(N, H, W), S, Dc])
    temporal = Rearrange(TransformerBlock(h, per_position; heads), [(N, H, W), F, C],
                         [(N, F), (H, W), C])
    alpha = sigmoid(mix)
    h = Linear(alpha .* spatial + (1.0 - alpha) .* temporal, out=C)
    y = x + Rearrange(h, [(N, F), (H, W), C], [N, F, C, H, W])
}

layer PerFrameConv(x: [N, F, C, H, W]; out: int, stride: int = 1, factor: int = 1)
    -> (y: [N, F, out, Ho, Wo]) {
    """3x3 convolution on every frame, with a stride or after nearest-neighbor upsampling."""
    let Ho = H * factor / stride
    let Wo = W * factor / stride
    h = Rearrange(x, [N, F, C, H, W], [(N, F), C, H, W])
    if factor > 1 {
        h = Resize(h, scale=(factor, factor))
    }
    h = Conv(h; out, kernel=3, stride, pad=1)
    y = Rearrange(h, [(N, F), out, Ho, Wo], [N, F, out, Ho, Wo])
}

layer VideoUNet(z: [N, F, C, H, W], t: [N], context: [N, S, Dc], ids: [N, K]; out: int,
                ch: int, multipliers: (int...), head_dim: int, id_dim: int)
    -> (y: [N, F, out, H, W]) {
    """
    Every level has two residual blocks on the way down and three on the way up,
    `multipliers[level] * ch` wide, each followed by a transformer except on the lowest level. The
    blocks on the way up also get the feature maps of the way down (the first convolution, the
    blocks and the downsampled maps), the last one first. The sinusoidal embeddings of the `K`
    numbers `ids` are added to the time embedding.
    """
    let levels = len(multipliers)
    temb = Linear(SiLU(Linear(TimestepEmbedding(t, dim=ch), out=4 * ch)), out=4 * ch)
    numbers = Reshape(SinusoidalPositions(ids, dim=id_dim, order=:cos_sin), [N, K * id_dim])
    temb = temb + Linear(SiLU(Linear(numbers, out=4 * ch)), out=4 * ch)
    h = z
    skips = for i in 0:3levels {
        let level = i ÷ 3
        if i == 0 {
            h = PerFrameConv(h, out=ch)
        } else if i % 3 == 0 {
            h = PerFrameConv(h, out=multipliers[level - 1] * ch, stride=2)
        } else {
            h = VideoResidualBlock(h, temb, out=multipliers[level] * ch)
            if level < levels - 1 {
                h = VideoTransformer(h, context; head_dim)
            }
        }
        yield h
    }
    h = VideoResidualBlock(h, temb, out=multipliers[levels - 1] * ch)
    h = VideoTransformer(h, context; head_dim)
    h = VideoResidualBlock(h, temb, out=multipliers[levels - 1] * ch)
    for i in 0:3levels {
        let from = 3levels - 1 - i
        let level = from ÷ 3
        h = VideoResidualBlock(Concat(h, skips[from], axis=2), temb, out=multipliers[level] * ch)
        if level < levels - 1 {
            h = VideoTransformer(h, context; head_dim)
        }
        if from % 3 == 0 && level > 0 {
            h = PerFrameConv(h, out=multipliers[level] * ch, factor=2)
        }
    }
    h = Rearrange(h, [N, F, D, H, W], [(N, F), D, H, W])
    h = Rearrange(SiLU(GroupNorm(h, groups=32)), [(N, F), D, H, W], [N, F, D, H, W])
    y = PerFrameConv(h; out)
}

model StableVideoDiffusionDenoiser(z: [N, F, 8, H, W], t: [N], context: [N, S, 1024],
                                   ids: [N, 3]; ch: int = 320,
                                   multipliers: (int...) = (1, 2, 4, 4), head_dim: int = 64,
                                   id_dim: int = 256)
    -> (v: [N, F, 4, H, W]) {
    """
    The U-Net of SVD and SVD-XT: the v-prediction for `F` latent frames. `z` holds the scaled
    noisy frames and the latent of the input image (4 channels each), `t` is `log(σ) / 4`,
    `context` the embedding of the input image, and `ids` are the frame rate minus one, the motion
    bucket and the strength of the noise added to the input image.
    """
    v = VideoUNet(z, t, context, ids, out=4; ch, multipliers, head_dim, id_dim)
}

# --- the image encoder of CLIP ViT-H/14 ---

layer ImageEncoder(view: [N, 3, S, S]; dim: int, heads: int, layers: int, patch: int, out: int)
    -> (embedding: [N, out]) {
    """
    Vision Transformer: patches and a class token with learned positions, `layers` pre-norm
    blocks between two LayerNorms, and a projection of the class token.
    """
    param class: [1, 1, dim]
    param positions: [(S / patch)^2 + 1, dim]
    h = Conv(view, out=dim, kernel=patch, stride=patch, use_bias=false)
    h = Rearrange(h, [N, dim, Hp, Wp], [N, (Hp, Wp), dim])
    h = LayerNorm(Concat(Expand(class, [N, 1, dim]), h, axis=1) .+ positions)
    for i in 0:layers {
        h = h + MultiHeadAttention(LayerNorm(h); heads)
        h = h + MLP(LayerNorm(h))
    }
    embedding = Linear(LayerNorm(h[:, 0]); out, use_bias=false)
}

# --- the autoencoder with a temporal decoder ---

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

layer DecoderBlock(x: [N, F, C, H, W]; out: int = C) -> (y: [N, F, out, H, W]) {
    """
    The residual block of the image decoder on every frame, then one with 3x1x1 convolutions along
    the frames, blended by a learned weight (here `alpha` belongs to the second).
    """
    param mix: [1]
    h = ResidualBlock(Rearrange(x, [N, F, C, H, W], [(N, F), C, H, W]); out)
    spatial = Rearrange(h, [(N, F), out, H, W], [N, out, F, H, W])
    h = Conv(SiLU(GroupNorm(spatial, groups=32)); out, kernel=(3, 1, 1), pad=:same)
    h = Conv(SiLU(GroupNorm(h, groups=32)); out, kernel=(3, 1, 1), pad=:same)
    temporal = spatial + h
    alpha = sigmoid(mix)
    y = Rearrange((1.0 - alpha) .* spatial + alpha .* temporal, [N, out, F, H, W],
                  [N, F, out, H, W])
}

layer TemporalDecoder(z: [N, F, Cz, Hz, Wz]; ch: int, multipliers: (int...))
    -> (video: [N, F, 3, H, W]) {
    """
    The decoder of the image model with temporal layers: a middle block with attention per frame,
    three residual blocks per level and upsampling between the levels; the last convolution is
    followed by one along the frames.
    """
    let last = len(multipliers) - 1
    let H = Hz * 2^last
    let W = Wz * 2^last
    let top = multipliers[last] * ch
    h = DecoderBlock(PerFrameConv(z, out=top))
    h = AttentionBlock(Rearrange(h, [N, F, top, Hz, Wz], [(N, F), top, Hz, Wz]))
    h = DecoderBlock(Rearrange(h, [(N, F), top, Hz, Wz], [N, F, top, Hz, Wz]))
    for i in 0:last + 1 {
        if i > 0 {
            h = PerFrameConv(h, out=multipliers[last + 1 - i] * ch, factor=2)
        }
        for j in 0:3 {
            h = DecoderBlock(h, out=multipliers[last - i] * ch)
        }
    }
    h = SiLU(GroupNorm(Rearrange(h, [N, F, D, H, W], [(N, F), D, H, W]), groups=32, eps=1e-6))
    h = Rearrange(Conv(h, out=3, kernel=3, pad=:same), [(N, F), RGB, H, W], [N, RGB, F, H, W])
    video = Rearrange(Conv(h, out=3, kernel=(3, 1, 1), pad=:same), [N, RGB, F, H, W],
                      [N, F, RGB, H, W])
}

# --- image to video ---

model StableVideoDiffusion(image: [N, 3, Hi, Wi], view: [N, 3, 224, 224], ids: [N, 3],
                           noise: [N, F, 4, H, W]; ch: int = 320,
                           multipliers: (int...) = (1, 2, 4, 4), head_dim: int = 64,
                           id_dim: int = 256, clip_dim: int = 1280, clip_heads: int = 16,
                           clip_layers: int = 32, context_dim: int = 1024,
                           decoder_ch: int = 128, scale: float = 0.18215, steps: int = 30,
                           sigma_min: float = 0.002, sigma_max: float = 700.0,
                           rho: float = 7.0, guidance_first: float = 1.5,
                           guidance_last: float = 3.0)
    -> (video: [N, F, 3, Hi, Wi]) {
    """
    SVD-XT: continues the first frame `image` in [-1, 1] (576x1024 pixels) to a video in [0, 1].
    `view` is the same image, resized to 224x224 and normalized for CLIP; `ids` are the frame rate
    minus one (6), the motion bucket (127) and the strength (0.02) of the noise that is added to
    `image`; `noise` is standard Gaussian (25 frames of 72x128). Each of the `steps` Euler steps
    predicts the video with and without the image in one batch; the guidance grows linearly from
    the first to the last frame.
    """
    let root = 1 / rho
    let sigmas = for i in 0:steps {
        let position = 1.0 * i / (steps - 1)
        yield ((1.0 - position) * sigma_max^root + position * sigma_min^root)^rho
    }
    let next_sigmas = for i in 0:steps {
        yield ifelse(i + 1 < steps, sigmas[min(i + 1, steps - 1)], 0.0)
    }
    embedding = ImageEncoder(view, dim=clip_dim, heads=clip_heads, layers=clip_layers, patch=14,
                             out=context_dim)
    noisy = image + Reshape(ids[:, 2], [N, 1, 1, 1]) .* random_normal_like(image)
    moments = Conv(Encoder(noisy, ch=decoder_ch, z_channels=8; multipliers), out=8, kernel=1)
    first = Expand(Unsqueeze(moments[:, 0:4], axis=1), [N, F, 4, H, W])
    context = Unsqueeze(Concat(zeros_like(embedding), embedding, axis=0), axis=1)
    condition = Concat(zeros_like(first), first, axis=0)
    growth = arange(F, step=1.0) / (F - 1)
    guidance = Reshape(guidance_first + (guidance_last - guidance_first) * growth, [F, 1, 1, 1])
    let predict = VideoUNet(; out=4, ch, multipliers, head_dim, id_dim)
    z = sqrt(1.0 + sigma_max^2) * noise
    scan (sigma, next) in (const(sigmas), const(next_sigmas)) {
        norm = sqrt(sigma .* sigma + 1.0)
        scaled = z ./ norm
        v = predict(Concat(Concat(scaled, scaled, axis=0), condition, axis=2),
                    Expand(0.25 * log(sigma), [2N]), context, Concat(ids, ids, axis=0))
        (free, guided) = Split(v, (N, N), axis=0)
        v = free + guidance .* (guided - free)
        clean = scaled ./ norm - sigma ./ norm .* v
        z = z + (next - sigma) .* (z - clean) ./ sigma
    }
    video = min(max(0.5 * TemporalDecoder(z / scale, ch=decoder_ch; multipliers) + 0.5, 0.0), 1.0)
}
```

- **Fidelity:** faithful: SVD-XT as configured in `svd_xt.yaml` with the sampler of the official
  script: 1,524,623,082 parameters in the U-Net, 632,076,800 in the image encoder and 97,742,847 in
  the autoencoder, together 2,254,442,729. With the released weights, `StableVideoDiffusionDenoiser`
  matches `UNetSpatioTemporalConditionModel` of `diffusers` within 1.4e-3 (values up to 2.9), which
  is rounding: the reference itself moves by 8.5e-4 between 32 and 64 bits. `StableVideoDiffusion`
  with 4 frames of 192x320 and 4 steps matches a transcription of the official sampler, scaling and
  guidance around the reference networks with a mean difference of 4.5e-5 (at most 3.4e-3).
- **Normalization constants:** the block has the GroupNorm `eps` of the official code, 1e-5 in all
  residual blocks of the U-Net. `diffusers` uses 1e-6 on the way down, so it was compared after
  setting them to 1e-5.
- **Inputs:** `F` is the number of frames, 25 for SVD-XT. SVD is the same block with 14 frames,
  `steps=25`, `guidance_first=1.0` and `guidance_last=2.5`. The official code resizes the image for
  CLIP with an antialiased bicubic filter; here `view` is an input.
- **Left out:** training losses, the watermark and the content filter. The official script decodes
  at most 14 frames at a time, which cuts the temporal convolutions of the decoder there; the block
  decodes all frames at once. Compute counted with `FlopCounterMode` on the reference.
- **Std ops:** `Rearrange`, `Conv`, `SiLU`, `GroupNorm`, `Reshape`, `Linear`, `sigmoid`,
  `ScaledDotProductAttention`, `LayerNorm`, `GatedMLP`, `GELU`, `Expand`, `Unsqueeze`,
  `TimestepEmbedding`, `arange`, `Resize`, `SinusoidalPositions`, `Concat`, `MultiHeadAttention`,
  `MLP`, `Pad`, `min`, `random_normal_like`, `zeros_like`, `sqrt`, `const`, `log`, `Split`, `max`.
- **Local layers:** `VideoResidualBlock`, `Attention`, `TransformerBlock`, `VideoTransformer`,
  `PerFrameConv`, `VideoUNet`, `ImageEncoder`, `ResidualBlock`, `AttentionBlock`, `Encoder`,
  `DecoderBlock`, `TemporalDecoder`.
- **ONNX:** both models export with `sinnd-onnx`; the weights need `--external-data` (9.0 GB). The
  sampling steps are one `Scan` whose body holds the U-Net (2820 nodes). onnxruntime has no kernel
  for the opset 22 version of `RandomNormalLike`, so `StableVideoDiffusion` runs there with
  `--opset 21` or lower.

## References

- **Paper:** Andreas Blattmann, Tim Dockhorn, Sumith Kulal, Daniel Mendelevitch, Maciej Kilian, et
  al., "Stable Video Diffusion: Scaling Latent Video Diffusion Models to Large Datasets", 2023,
  <https://arxiv.org/abs/2311.15127>
- **Code:** <https://github.com/Stability-AI/generative-models> (MIT)
- **Reference implementation:** `UNetSpatioTemporalConditionModel` and
  `AutoencoderKLTemporalDecoder` of <https://github.com/huggingface/diffusers>; weights
  <https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt>
- **Further reading:** Andreas Blattmann et al., "Align your Latents: High-Resolution Video
  Synthesis with Latent Diffusion Models", 2023, <https://arxiv.org/abs/2304.08818>; Vikram Voleti
  et al., "SV3D: Novel Multi-view Synthesis and 3D Generation from a Single Image using Latent Video
  Diffusion", 2024, <https://arxiv.org/abs/2403.12008>; Yiming Xie et al., "SV4D: Dynamic 3D Content
  Generation with Multi-Frame and Multi-View Consistency", 2024, <https://arxiv.org/abs/2407.17470>
