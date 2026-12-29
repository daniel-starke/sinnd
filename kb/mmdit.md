---
name: MMDiT
aliases: [Stable Diffusion 3, SD3, MM-DiT, MMDiT-X]
authors: [Patrick Esser, Sumith Kulal, Andreas Blattmann, Rahim Entezari, Jonas Müller, et al.]
organization: [Stability AI]
published: 2024-03-05
venue: ICML 2024
field: generative/image
fields: [generative/video, multimodal]
tags: [diffusion, transformer, rectified-flow, text-to-image, joint-attention, adaln, qk-norm, latent-space, scaling]
parameters:
  SD3 Medium: 2.03B
  SD3 Medium (with text encoders and decoder): 7.66B
  SD3 (depth 38): 8B
  SD3.5 Medium: 2.24B
  SD3.5 Large: 8.06B
compute:
  SD3 Medium: 4.22 TMACs @ 128² latent (1024² pixels), 154 text tokens
license: MIT (code), Stability AI Community License (weights)
sinnd: faithful
---

# MMDiT

The multimodal diffusion transformer of Stable Diffusion 3 keeps the image and the text tokens in
two streams with separate weights and joins them only for the attention, so that both modalities
keep their own representation while information flows both ways. Trained with rectified flow, it
scales predictably up to 8B parameters, and the largest model beats SDXL, PixArt-α and DALL-E 3 in
human ratings and on GenEval.

## Purpose and applications

Most text-to-image models before SD3 fed a fixed text representation into the network, for example
through cross-attention: every block reads the same text states, and nothing flows back from the
image. The paper asks two questions — which formulation of diffusion trains and samples best, and
which backbone uses text best — and answers both with a large controlled study. The result is the
architecture behind Stable Diffusion 3 and 3.5 and the starting point of later text-to-image models
such as FLUX.1 and Qwen-Image.

It targets prompts that must be followed precisely: written text in images, spatial composition,
counting and the binding of attributes. The paper also finetunes the 2B model for instruction-based
image editing and extends the block to video, with a full attention over all frames after the
spatial one.

## Key innovations

- **Two streams, one attention**: image and text tokens have their own layer norms, q/k/v
  projections, output projections and MLPs, and are concatenated only for the attention itself. This
  is equivalent to two transformers that exchange information in every block, and on CC12M it
  outperforms a DiT with shared weights for the concatenated tokens, a DiT with cross-attention and
  the UViT. A third set of weights (CLIP and T5 tokens apart) gains little.
- **Rectified flow with a logit-normal timestep sampler**: the model predicts the straight-line
  velocity `v = eps - x0` between data and noise, and training draws the time from a logit-normal
  distribution, which prefers the middle of the path. Of the 61 formulations of the study, the one
  with location 0 and scale 1 ranks best on average, ahead of epsilon- and v-prediction with linear
  or cosine schedules and of EDM; a rectified flow with uniform times does not beat
  epsilon-prediction with the linear schedule.
- **Resolution-dependent shift**: more pixels need more noise to destroy their signal, so a time `t`
  of `n` pixels becomes `α t / (1 + (α - 1) t)` with `α = sqrt(m / n)` for `m` pixels. Raters prefer
  shifts above 1.5 at 1024x1024; the paper uses `α = 3` for training and sampling there.
- **QK-norm in both streams**: an RMSNorm with a learnable scale on the queries and keys, known from
  ViT-22B, prevents the growth of the attention logits that makes mixed-precision training diverge
  at high resolution. The models of the paper and SD3.5 use it, the released SD3 Medium does not.
- **A 16-channel autoencoder**: the latent keeps 16 instead of 4 channels at the same 8x
  compression, which lowers the reconstruction FID from 2.41 to 1.06; the generator needs more
  capacity to profit from it.

## Architecture

Reference variant: SD3 Medium (2B, depth 24) at 1024x1024, whose latent is 128x128x16. A 2x2
convolution makes 4096 tokens of width 1536, and the fixed 2-D sine-cosine table of a 192x192 grid
is cropped to its centre 64x64 positions and added; the positions advance in steps of 1/4, so that
these 64 cover the range 0 to 16 of the 256x256 pretraining. The text conditioning has 154 tokens of
width 4096: the states before the last block of CLIP ViT-L/14 and OpenCLIP bigG/14 (77 tokens, 768 +
1280 channels, zero-padded to 4096) and the 77 output states of the T5-v1.1-XXL encoder. The pooled
outputs of both CLIP models (768 + 1280) pass an MLP and are added to the timestep embedding, which
gives one conditioning vector. 23 joint blocks and one last block process the two streams; the last
block only reads the text tokens. A final adaLN layer and a linear decoder give 2x2x16 values per
token, the velocity.

| Stage | Operation | Output shape |
|---|---|---|
| Input | latent noise, tokens of the prompt for three text encoders | `[N, 16, 128, 128]`, 3x `[N, 77]` |
| Text encoders | CLIP ViT-L/14, OpenCLIP bigG/14, T5-v1.1-XXL | `[N, 154, 4096]`, `[N, 2048]` |
| Patchify | 2x2 convolution to 1536, cropped 2-D sine-cosine table | `[N, 4096, 1536]` |
| Conditioning | 256-wide sine-cosine table through an MLP, pooled text through a SiLU MLP | `[N, 1536]` |
| Context | Linear 4096 to 1536 | `[N, 154, 1536]` |
| Blocks | 23x joint block, 1x last block (joint attention, 6144-wide MLPs) | `[N, 4096, 1536]`, `[N, 154, 1536]` |
| Final layer | adaLN, Linear to 64 values per token | `[N, 4096, 64]` |
| Unpatchify | 64x64 grid of 2x2 patches | `[N, 16, 128, 128]` |
| Sampling | 28 Euler steps, shift 3.0, classifier-free guidance 7.0 | `[N, 16, 128, 128]` |
| Decoder | 16-channel VAE decoder, `decode(sample / 1.5305 + 0.0609)` | `[N, 3, 1024, 1024]` |

The model is parameterized by its depth `d`: the width is `64 d`, the MLP `4 * 64 d` and the head
count `d`, which gives the 2B model at `d = 24` and the 8B model at `d = 38`. Every block modulates
both streams from the same conditioning vector (six vectors per stream: shift, scale and gate for
the attention and for the MLP). The last block has only a shift and a scale for the text and neither
an output projection nor an MLP, since the text tokens are not used afterwards.

The sampler starts from Gaussian noise and takes Euler steps along the predicted velocity. The times
run from 1 to 0 and are shifted towards the noise with `α = 3`. Classifier-free guidance combines
the predictions for the prompt and for the empty (or a negative) prompt.

## Features

- Text-to-image around 1024x1024 pixels with flexible aspect ratios, from three frozen text
  encoders: CLIP ViT-L/14, OpenCLIP bigG/14 and T5-v1.1-XXL (4.8B parameters, more than the rest
  together).
- Any subset of the text encoders can be replaced by zeros at inference (each was dropped 46.3 % of
  the time in training). Without T5 the visual quality is the same (50 % win rate) and prompt
  following almost (46 %), but written text suffers (38 %).
- The model card uses 28 steps and guidance 7.0, the official script 50 steps and guidance 5.
- Released: SD3 Medium (June 2024), SD3.5 Large, Large Turbo (4 steps) and Medium (October 2024),
  under a license that is free below 1M US dollars of annual revenue.

## Compute and data

- **Training data:** images filtered for sexual content, low aesthetic scores and near-duplicates,
  with a 50/50 mix of original and synthetic (CogVLM) captions. SD3 Medium: 1 billion images for
  pretraining, 30M high-quality images and 3M preference samples for finetuning.
- **Training cost:** latents and text states are computed beforehand. The scaling study trains 500k
  steps with batch size 4096 at 256x256; the largest model takes 5·10^22 FLOPs. Then finetuning at
  1024x1024 with mixed aspect ratios, and direct preference optimization (DPO).
- **Results:** GenEval overall 0.74 for the model with depth 38 at 1024x1024 with DPO (0.71 at
  512x512 with and 0.68 without DPO, 0.62 for depth 24), against 0.67 for DALL-E 3 and 0.55 for
  SDXL. In human ratings on Parti-prompts for visual quality, prompt following and typography the 8B
  model compares favorably with the open and closed models of its time.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| SD3 Medium | 2024 | 2B (depth 24) without QK-norm, the released model of this sheet | — |
| SD3 (depth 38) | 2024 | 8B with QK-norm, the largest model of the paper | — |
| SD3.5 Large | 2024 | 8B (depth 38) with QK-norm, open weights | — |
| SD3.5 Large Turbo | 2024 | adversarial diffusion distillation of SD3.5 Large, 4 steps | — |
| SD3.5 Medium | 2024 | MMDiT-X: QK-norm, and a second attention over the image tokens only in the first 13 of 24 blocks; positions for 384x384 patches; 2.24B (announced as 2.5B, which includes the position table) | — |
| FLUX.1 | 2024 | 12B: 19 joint blocks, then 38 blocks with shared weights for both modalities; rotary positions | [FLUX](flux.md) |
| CrossDiT | 2024 | baseline of the paper: DiT with cross-attention to the text, as PixArt-α | [Diffusion Transformer](diffusion-transformer.md) |

## Lineage

- **Predecessors:** [Diffusion Transformer](diffusion-transformer.md) (the block, adaLN and the
  patchified latent), [Latent diffusion](latent-diffusion.md) (the latent space, the autoencoder and
  the text conditioning), rectified flow and flow matching (Liu et al., Lipman et al.), ViT-22B
  (QK-norm), [CLIP](clip.md) and [T5](t5.md) (the text encoders).
- **Successors:** [FLUX](flux.md), Qwen-Image (joint blocks with a vision-language model as text
  encoder), SD3.5.

## Strengths and weaknesses

### Strengths

- Text and image keep separate weights, so each modality is modelled in its own space while every
  block lets them exchange information; validation loss, CLIP score and FID are better than with
  shared weights or cross-attention.
- Predictable scaling: the validation loss falls smoothly with depth and steps and correlates with
  GenEval, T2I-CompBench and human preference; the paper sees no saturation up to 8B.
- Larger models need fewer steps: from 50 to 5 steps the CLIP score drops by 2.71 % at depth 38 and
  by 4.30 % at depth 15.
- Flexible conditioning: any subset of the three text encoders can be used at inference, trading
  quality for memory.

### Weaknesses

- Expensive: 4096 image tokens at 1024x1024 with full attention and two passes per step for
  guidance, 236 TMACs for the 28 steps of one image.
- Three text encoders with 5.6B parameters accompany the 2B denoiser; the T5 encoder alone needs 19
  GB of memory in the paper's measurement.
- Two sets of weights: a joint block has twice the parameters of a DiT block of the same width, also
  for the few text tokens.
- The released weights are gated, and commercial use above 1M US dollars of annual revenue needs a
  license.

## SiNND

```sinnd
import std.nn

# --- the frozen text encoders: CLIP ViT-L/14, OpenCLIP ViT-bigG/14 and T5-v1.1-XXL ---

layer ClipBlock(x: [N, T, D]; heads: int, act: layer) -> (y: [N, T, D]) {
    """Pre-norm block with causal self-attention and an MLP of width `4D`."""
    h = x + MultiHeadAttention(LayerNorm(x); heads, causal=true)
    y = h + MLP(LayerNorm(h); act)
}

layer ClipTextEncoder(@dtype(:int64) tokens: [N, T]; dim: int, heads: int, layers: int,
                      act: layer, project: bool, vocab: int = 49408)
    -> (states: [N, T, dim], pooled: [N, dim]) {
    """
    The text tower of CLIP. Gives the states before the last block, without the final LayerNorm, and
    the normalized output at the end token, which has the largest id (`project`: times CLIP's
    projection).
    """
    param positions: [T, dim]
    h = Embedding(tokens, num=vocab; dim) .+ positions
    for i in 0:layers - 1 {
        h = ClipBlock(h; heads, act)
    }
    states = h
    h = LayerNorm(ClipBlock(h; heads, act))
    end_token = Expand(Reshape(ArgMax(tokens, axis=1), [N, 1, 1]), [N, 1, dim])
    pooled = Squeeze(GatherElements(h, end_token, axis=1), axis=1)
    if project {
        pooled = Linear(pooled, out=dim, use_bias=false)
    }
}

layer T5Block(x: [N, T, D], bias: [H, T, T]; heads: int, ffn: int) -> (y: [N, T, D]) {
    """Pre-norm self-attention with unscaled scores plus `bias`, then a gated GELU network."""
    n = RMSNorm(x, eps=1e-6)
    q = Linear(n, out=D, use_bias=false)
    k = Linear(n, out=D, use_bias=false)
    v = Linear(n, out=D, use_bias=false)
    a = ScaledDotProductAttention(q, k, v, mask=bias, scale=1.0; heads)
    h = x + Linear(a, out=D, use_bias=false)
    y = h + GatedMLP(RMSNorm(h, eps=1e-6), hidden=ffn, act=GELU(; approximate=:tanh))
}

layer T5Encoder(@dtype(:int64) tokens: [N, T]; dim: int, heads: int, ffn: int, layers: int,
                vocab: int = 32128)
    -> (states: [N, T, dim]) {
    """
    The encoder of T5: token embeddings, `layers` blocks that share one table of relative
    position biases, and a final RMSNorm. The padding is not masked.
    """
    bias = RelativePositionBias(; heads, rows=T)()
    h = Embedding(tokens, num=vocab; dim)
    for i in 0:layers {
        h = T5Block(h, bias; heads, ffn)
    }
    states = RMSNorm(h, eps=1e-6)
}

# --- the denoising transformer ---

layer GridPositions(; rows: int, cols: int, dim: int, max_size: int, base: int)
    -> (p: [rows * cols, dim]) {
    """
    Fixed sine-cosine embedding of a grid of patches in row-major order: the first half of the
    channels encodes the column, the second half the row. The grid is the centre of `max_size` x
    `max_size` positions in steps of `16 / base`, scaled so that `base` patches per side
    (1024 pixels) cover the range 0 to 16 of the low-resolution pretraining.
    """
    let half = dim / 2
    let step = 16.0 / base
    x = step * (arange(cols, step=1.0) + ((max_size - cols) ÷ 2 - (max_size - base) ÷ 2))
    y = step * (arange(rows, step=1.0) + ((max_size - rows) ÷ 2 - (max_size - base) ÷ 2))
    col = SinusoidalPositions(x, dim=half, order=:sin_cos)
    row = SinusoidalPositions(y, dim=half, order=:sin_cos)
    grid = Concat(Expand(Unsqueeze(col, axis=0), [rows, cols, half]),
                  Expand(Unsqueeze(row, axis=1), [rows, cols, half]), axis=-1)
    p = Rearrange(grid, [H, W, D], [(H, W), D])
}

layer QueryKeyValue(x: [N, L, D]) -> (q: [N, L, D], k: [N, L, D], v: [N, L, D]) {
    """The projections of one stream."""
    q = Linear(x, out=D)
    k = Linear(x, out=D)
    v = Linear(x, out=D)
}

layer JointBlock(x: [N, L, D], text: [N, S, D], c: [N, D]; heads: int, last: bool)
    -> (x: [N, L, D], text: [N, S, D]) {
    """
    MM-DiT block: the image tokens `x` and the text tokens have their own adaptive layer norms,
    projections and MLPs; only the attention sees the concatenation of both. The condition `c` gives
    the shifts, scales and gates (adaLN-Zero). The last block does not update the text.
    """
    m = Modulation(c, dim=D, chunks=6)
    n = Modulation(c, dim=D, chunks=ifelse(last, 2, 6))
    (qx, kx, vx) = QueryKeyValue(Modulate(LayerNorm(x, eps=1e-6, affine=false), m[:, 0], m[:, 1]))
    (qt, kt, vt) = QueryKeyValue(Modulate(LayerNorm(text, eps=1e-6, affine=false),
                                          n[:, 0], n[:, 1]))
    a = ScaledDotProductAttention(Concat(qt, qx, axis=1), Concat(kt, kx, axis=1),
                                  Concat(vt, vx, axis=1); heads)
    (at, ax) = Split(a, (S, L), axis=1)
    x = x + m[:, 2:3] .* Linear(ax, out=D)
    h = Modulate(LayerNorm(x, eps=1e-6, affine=false), m[:, 3], m[:, 4])
    x = x + m[:, 5:6] .* MLP(h, act=GELU(; approximate=:tanh))
    if !last {
        text = text + n[:, 2:3] .* Linear(at, out=D)
        h = Modulate(LayerNorm(text, eps=1e-6, affine=false), n[:, 3], n[:, 4])
        text = text + n[:, 5:6] .* MLP(h, act=GELU(; approximate=:tanh))
    }
}

model MMDiT(x: [N, 16, Hz, Wz], @dtype(:float32) t: [N], context: [N, S, 4096], pooled: [N, 2048];
            patch: int = 2, depth: int = 24, heads: int = depth, dim: int = 64heads,
            max_size: int = 192, base: int = 64)
    -> (v: [N, 16, Hz, Wz]) {
    """
    The denoiser of Stable Diffusion 3 Medium: predicts the velocity `noise - image` in the latents
    `x` at the times `t` (0 for the image, 1000 for the noise) from the text tokens `context` and
    the pooled text states. Width and heads follow from the depth.
    """
    let P = patch
    let Q = patch
    h = Rearrange(Conv(x, out=dim, kernel=patch, stride=patch), [N, D, H, W], [N, (H, W), D])
    h = h .+ GridPositions(rows=H, cols=W; dim, max_size, base)
    c = Linear(SiLU(Linear(TimestepEmbedding(t, dim=256), out=dim)), out=dim)
    c = c + Linear(SiLU(Linear(pooled, out=dim)), out=dim)
    text = Linear(context, out=dim)
    for i in 0:depth {
        (h, text) = JointBlock(h, text, c; heads, last=(i == depth - 1))
    }
    m = Modulation(c, chunks=2; dim)
    h = Linear(Modulate(LayerNorm(h, eps=1e-6, affine=false), m[:, 0], m[:, 1]), out=P * Q * 16)
    v = Rearrange(h, [N, (H, W), (P, Q, C)], [N, C, (H, P), (W, Q)])
}

# --- the decoder of the autoencoder with 16 latent channels ---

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

layer Decoder(z: [N, C, Hz, Wz]; ch: int, multipliers: (int...)) -> (x: [N, 3, H, W]) {
    """
    A 3x3 convolution, a middle block with attention, then three residual blocks per
    level (width `multipliers[i] * ch`, the last level first) with upsampling between the levels;
    ends with GroupNorm, SiLU and a 3x3 convolution to RGB.
    """
    let last = len(multipliers) - 1
    let H = Hz * 2^last
    let W = Wz * 2^last
    h = Conv(z, out=multipliers[last] * ch, kernel=3, pad=:same)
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

# --- text to image ---

model StableDiffusion3(noise: [N, 16, Hz, Wz], @dtype(:int64) clip_l: [2N, length],
                       @dtype(:int64) clip_g: [2N, length], @dtype(:int64) t5: [2N, S];
                       length: int = 77, steps: int = 28, guidance: float = 7.0,
                       shift: float = 3.0, patch: int = 2, depth: int = 24, heads: int = depth,
                       dim: int = 64heads, l_dim: int = 768, l_heads: int = 12, l_layers: int = 12,
                       g_dim: int = 1280, g_heads: int = 20, g_layers: int = 32,
                       t5_heads: int = 64, t5_ffn: int = 10240, t5_layers: int = 24,
                       decoder_ch: int = 128, multipliers: (int...) = (1, 2, 4, 4),
                       scale: float = 1.5305, offset: float = 0.0609)
    -> (image: [N, 3, 8Hz, 8Wz]) {
    """
    Stable Diffusion 3 Medium: draws images in [0, 1] from Gaussian noise (128x128 for 1024x1024
    pixels). The token inputs hold the `N` prompts and then the `N` negative prompts (the empty text,
    or what the image should not show) for each of the three text encoders. `steps` Euler steps
    follow the velocity from the noise to the image; each predicts it with both texts in one batch
    and extrapolates from the negative one by the factor `guidance`. `shift` moves the steps towards
    the noise.
    """
    (states_l, pooled_l) = ClipTextEncoder(clip_l, dim=l_dim, heads=l_heads, layers=l_layers,
                                           act=QuickGELU, project=false)
    (states_g, pooled_g) = ClipTextEncoder(clip_g, dim=g_dim, heads=g_heads, layers=g_layers,
                                           act=GELU, project=true)
    states = Pad(Concat(states_l, states_g, axis=-1), pads=(0, 0, 0, 0, 0, 4096 - l_dim - g_dim))
    states_t5 = T5Encoder(t5, dim=4096, heads=t5_heads, ffn=t5_ffn, layers=t5_layers)
    context = Concat(states, states_t5, axis=1)
    pooled = Concat(pooled_l, pooled_g, axis=-1)
    let shifted = for i in 0:steps + 1 {
        let first = shift / 1000 / (1.0 + (shift - 1.0) / 1000)
        let s = 1.0 - (1.0 - first) * i / (steps - 1)
        yield ifelse(i < steps, shift * s / (1.0 + (shift - 1.0) * s), 0.0)
    }
    let changes = for i in 0:steps {
        yield shifted[i + 1] - shifted[i]
    }
    let predict = MMDiT(; patch, depth, heads, dim)
    z = noise
    scan (s, change) in (const(shifted[0:steps]), const(changes)) {
        both = predict(Concat(z, z, axis=0), Expand(1000.0 * s, [2N]), context, pooled)
        (guided, free) = Split(both, (N, N), axis=0)
        z = z + change .* (free + guidance * (guided - free))
    }
    image = Decoder(z / scale + offset, ch=decoder_ch; multipliers)
    image = min(max(0.5 * image + 0.5, 0.0), 1.0)
}
```

- **Fidelity:** faithful: `StableDiffusion3` is the inference path of the official code for Stable
  Diffusion 3 Medium with 7,657,904,451 parameters: 2,028,328,000 in the denoiser `MMDiT` (as the
  released model), 5,580,030,976 in the text encoders (123,060,480, 694,659,840 and 4,762,310,656)
  and 49,545,475 in the decoder. The released weights are gated, so the check uses random weights at
  a reduced depth: `MMDiT` with 3 blocks matches `SD3Transformer2DModel` of `diffusers` within
  1.7e-5 at two image sizes, and `StableDiffusion3` with 4 steps and two pairs of prompts gives the
  images of a transcription of the official Euler sampler around the reference networks
  (`transformers`, `diffusers`) within 7.4e-6.
- **Position table:** the released model stores the sine-cosine table of the 192x192 grid as a
  buffer, the block computes the part it needs. The positions are `p / 4 - 16` for `p` from 0 to
  191, as in the paper; `diffusers` builds a table with other positions, which the released weights
  replace.
- **Sampler:** `steps` times from 1 to 0.003 in equal distances, shifted by 3, and a last step to 0.
  Steps and guidance are those of the model card. The network gets the time times 1000. The latent
  is divided by 1.5305 and shifted by 0.0609 before decoding.
- **Left out:** the tokenizers, the encoder of the autoencoder (for image-to-image) and the
  training. The official code computes queries, keys and values with one projection. Both CLIP
  encoders get the same tokens, but `clip_l` is padded with the end token (49407) and `clip_g` with
  0; the padding of T5 is 0 and not masked, as in the official code.
- **Std ops:** `MultiHeadAttention`, `LayerNorm`, `MLP`, `Embedding`, `Expand`, `Reshape`, `ArgMax`,
  `Squeeze`, `GatherElements`, `Linear`, `RMSNorm`, `ScaledDotProductAttention`, `GatedMLP`, `GELU`,
  `RelativePositionBias`, `arange`, `SinusoidalPositions`, `Concat`, `Unsqueeze`, `Rearrange`,
  `Modulation`, `Modulate`, `Split`, `Conv`, `SiLU`, `TimestepEmbedding`, `GroupNorm`, `Resize`,
  `QuickGELU`, `Pad`, `const`, `min`, `max`.
- **Local layers:** `ClipBlock`, `ClipTextEncoder`, `T5Block`, `T5Encoder`, `GridPositions`,
  `QueryKeyValue`, `JointBlock`, `ResidualBlock`, `AttentionBlock`, `Upsample`, `Decoder`.
- **ONNX:** both models export with `sinnd-onnx`; the weights need `--external-data` (8.1 GB for
  `MMDiT`, 30.6 GB for `StableDiffusion3` as 32-bit floats). The sampling steps are one `Scan` whose
  body holds the denoiser (2960 nodes as a model of its own).

## References

- **Paper:** Patrick Esser, Sumith Kulal, Andreas Blattmann, Rahim Entezari, Jonas Müller et al.,
  "Scaling Rectified Flow Transformers for High-Resolution Image Synthesis", ICML 2024,
  <https://arxiv.org/abs/2403.03206>
- **Code:** <https://github.com/Stability-AI/sd3-ref> (SD3) and
  <https://github.com/Stability-AI/sd3.5> (SD3 and SD3.5), inference only, MIT
- **Reference implementation:** `SD3Transformer2DModel` and `StableDiffusion3Pipeline` of
  <https://github.com/huggingface/diffusers>; weights (gated)
  <https://huggingface.co/stabilityai/stable-diffusion-3-medium>,
  <https://huggingface.co/stabilityai/stable-diffusion-3.5-large>,
  <https://huggingface.co/stabilityai/stable-diffusion-3.5-medium>
- **Further reading:** Xingchao Liu, Chengyue Gong, Qiang Liu, "Flow Straight and Fast: Learning to
  Generate and Transfer Data with Rectified Flow", ICLR 2023, <https://arxiv.org/abs/2209.03003>;
  Yaron Lipman et al., "Flow Matching for Generative Modeling", ICLR 2023,
  <https://arxiv.org/abs/2210.02747>; William Peebles, Saining Xie, "Scalable Diffusion Models with
  Transformers", ICCV 2023, <https://arxiv.org/abs/2212.09748>
