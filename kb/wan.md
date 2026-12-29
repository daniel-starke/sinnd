---
name: Wan
aliases: [Wan2.1, Wan2.2, Wan-Video]
authors: [Team Wan, Ang Wang, Baole Ai, Bin Wen, Chaojie Mao, et al.]
organization: [Alibaba Group]
published: 2025-02-25
field: generative/video
fields: [generative/image, multimodal]
tags: [diffusion, latent-diffusion, video, text-to-video, dit, rope, flow-matching, causal-vae, moe]
parameters:
  Wan2.1-T2V-1.3B: 1.4B
  Wan2.1-T2V-1.3B (with text encoder and decoder): 7.2B
  Wan2.1-T2V-14B: 14.3B
  Wan2.2-TI2V-5B: 5.0B
  Wan2.2-T2V-A14B: 28.6B / 14.3B
compute:
  Wan2.1-T2V-1.3B: 142 TMACs @ 21x60x104 latent (81 frames of 832x480), 512 text tokens
  Wan2.1-T2V-14B: 3262 TMACs @ 21x90x160 latent (81 frames of 1280x720), 512 text tokens
license: Apache-2.0
sinnd: faithful
---

# Wan

Wan is a family of open text-to-video diffusion models in which a **DiT** denoises the latents of a
**3-D causal VAE**, conditioned on **umT5** text states through **cross-attention** and on the
timestep through one **shared adaLN** MLP; Wan2.2 adds a **mixture of experts over the denoising
steps** and a high-compression VAE. The 14B model reaches 86.22 % on VBench, more than Sora, and the
1.3B model runs in 8.19 GB of GPU memory.

## Purpose and applications

Wan aims at open video models that match commercial ones and also run on consumer hardware. Other
open models such as CogVideoX put the text and the video tokens into one sequence; Wan is a plain
diffusion transformer whose video tokens attend among themselves, while the text enters through a
separate cross-attention in every block. That keeps the text out of the expensive self-attention, so
long prompts are cheap.

The family covers text-to-video, image-to-video, first-last-frame-to-video, text-to-image and video
editing (VACE), later also speech-driven video and character animation, and many published models
for control and personalization are finetuned from it. Wan2.2's 5B model generates 5 seconds of 720p
video at 24 fps in under nine minutes on a single consumer GPU.

## Key innovations

- **3-D causal video VAE (Wan-VAE)**: 4x8x8 compression to 16 channels with 127M parameters, in the
  `1 + T` format — the first frame is coded on its own so that images are one-frame videos. All
  normalizations are RMSNorms over the channels instead of GroupNorms, so a frame depends on the
  past only and a video of any length can be coded in pieces, with the last two frames of every
  causal convolution as a cache. Decoding is 2.5 times faster than with the VAE of HunyuanVideo.
  Wan2.2 adds a variant with 4x16x16 compression.
- **Shared adaLN with per-block biases**: one MLP turns the timestep embedding into six modulation
  vectors for all blocks, and every block learns only its own six bias vectors. That saves about a
  quarter of the parameters, and at the same number of parameters it performs better than an MLP per
  block.
- **Cross-attention conditioning**: the umT5-XXL states (512 tokens) are projected once and read by
  a cross-attention in every block; the self-attention stays over the video tokens only.
- **3-D RoPE on the latent grid**: the head dim is cut into a temporal block and equal height and
  width blocks (`22/21/21` complex pairs of a 128-dim head), each rotated with its own 1-D table.
- **Mixture of experts over timesteps (Wan2.2)**: a high-noise expert for the layout and a low-noise
  expert for the details, each a full DiT; a fixed threshold on the signal-to-noise ratio decides
  which one computes a step, so the cost per step stays that of one model.
- **Wan-Bench**: an automated benchmark of dynamic quality, image quality and instruction following
  with 14 metrics, weighted by their correlation with human preference.

## Architecture

Reference variant: Wan2.1-T2V-1.3B at 832x480 and 81 frames (5 s at 16 fps), whose latent has 21
frames of `16 x 60 x 104`. A 1x2x2 convolution turns them into `21 x 30 x 52 = 32760` tokens of
width 1536.

| Stage | Operation | Output shape |
|---|---|---|
| Input | latent noise, 512 tokens each of the prompt and of a negative prompt | `[N, 16, 21, 60, 104]`, 2x `[N, 512]` |
| Text encoder | umT5-XXL, padding set to 0 | `[N, 512, 4096]` |
| Patchify | 3-D convolution 1x2x2, 1536 wide | `[N, 32760, 1536]` |
| Text | two linear layers with tanh-GELU | `[N, 512, 1536]` |
| Condition | sinusoidal 256, two linear layers with SiLU, six chunks | `[N, 6, 1536]` |
| Blocks | 30 DiT blocks, 12 heads of 128 | `[N, 32760, 1536]` |
| Output | modulated layer norm, linear to `1x2x2x16`, unpatchify | `[N, 16, 21, 60, 104]` |
| Sampling | 50 steps with classifier-free guidance | `[N, 16, 21, 60, 104]` |
| Decoder | Wan-VAE decoder, 4x8x8 | `[N, 3, 81, 480, 832]` |

Inside a block the normed tokens are modulated (shift, scale) and turned into queries, keys and
values; queries and keys get an RMS norm over the whole width (not per head) and the 3-D RoPE, and
the result is gated. A cross-attention to the text follows, with a learned layer norm in front and
without modulation, and then a modulated and gated tanh-GELU feed-forward with a hidden width of
8960. The head adds two learned vectors to the timestep embedding *before* its projection for its
own shift and scale.

Sampling follows the velocity of the rectified flow with the UniPC solver of order 2: every
evaluation of the network first corrects the current latents and then predicts the next ones. The
times are shifted towards the noise by a factor (5 by default, 8 to 12 recommended for the 1.3B
model) and guidance is 5 or 6.

The decoder has a middle block with attention inside each frame and four levels of three residual
blocks. Between the first levels a causal convolution turns every frame except the first into two,
before the pixels are repeated.

## Features

- Text-to-video: 81 frames of 832x480 (1.3B) or up to 1280x720 (14B) at 16 fps; Wan2.2-TI2V-5B
  generates 720p at 24 fps.
- Image-to-video and first-last-frame variants of Wan2.1 read CLIP image features through additional
  keys and values in the cross-attention.
- The 1.3B model needs 8.19 GB of GPU memory and generates a 5-second 480p clip on an RTX 4090 in
  about four minutes.
- Prompts in English and Chinese with up to 512 tokens, and both languages as written text in the
  video. A language model can rewrite short prompts in the style of the training captions.
- Weights: Apache-2.0 for the whole family, with the VAE and the text encoder.

## Compute and data

- **Training data:** "billions of videos and images", deduplicated and filtered in four steps
  (fundamental dimensions such as duration and resolution, visual quality with a LAION-5B aesthetic
  classifier, motion quality, and OCR/text detection), then recaptioned.
- **Training cost:** not reported. Training starts with text-to-image at 256 pixels, continues with
  images and 5-second clips at 192, 480 and 720 pixels, and ends with a post-training on selected
  data. Wan2.2 was trained on 65.6 % more images and 83.2 % more videos than Wan2.1.
- **Results:** VBench total 86.22 % for Wan2.1-T2V-14B (quality 86.67 %, semantics 84.44 %) and
  83.96 % for the 1.3B model, against 84.28 % for Sora, 83.24 % for HunyuanVideo and 82.17 % for
  CogVideoX1.5; Wan-Bench 0.724 (14B) and 0.689 (1.3B) against 0.700 for Sora.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Wan2.1-T2V-1.3B | 2025 | the sheet's block: 30 blocks, 1536 wide, 12x128 heads, 480p, 8.19 GB | — |
| Wan2.1-T2V-14B | 2025 | 40 blocks, 5120 wide, 40 heads of 128, feed-forward 13824, up to 720p | — |
| Wan2.1-I2V-14B | 2025 | the conditioning image as additional latent channels and, through its CLIP features, as further keys and values of the cross-attention | — |
| Wan2.1-FLF2V-14B | 2025 | as I2V with the first and the last frame | — |
| Wan2.1-VACE | 2025 | one model for the creation and editing of videos from references, masks and control videos | — |
| Wan2.2-T2V-A14B | 2025 | two experts of 14.3B each, for the noisy and for the later steps | — |
| Wan2.2-TI2V-5B | 2025 | 5B dense model with a 4x16x16 VAE, 720p at 24 fps, text and image conditioning in one model | — |
| CogVideoX | 2024 | text and video in one sequence with separate adaptive layer norms instead of cross-attention | [CogVideoX](cogvideox.md) |

## Lineage

- **Predecessors:** [Diffusion Transformer](diffusion-transformer.md) (adaLN blocks, patchify and
  unpatchify), [Latent diffusion](latent-diffusion.md) (the latent space, cross-attention to the
  text), [MMDiT](mmdit.md) (the rectified flow with logit-normal times), MagViT-v2 (the causal 3-D
  autoencoder), RoPE, umT5 (the multilingual version of [T5](t5.md)), PixArt-α (one modulation
  network for all blocks).
- **Successors:** Wan2.2, VACE and the finetuned models of the family.

## Strengths and weaknesses

### Strengths

- The 1.3B model fits consumer GPUs (8.19 GB, 480p) and exceeds larger open models such as
  HunyuanVideo and CogVideoX1.5 on VBench.
- Cross-attention keeps the self-attention over video tokens only, so the length of the prompt
  hardly matters.
- Shared adaLN plus per-block biases saves about a quarter of the parameters against an MLP per
  block.
- The autoencoder is small (127M parameters), fast and codes videos of any length in pieces.
- Apache-2.0 for code and weights, with variants for images, first and last frames and editing.

### Weaknesses

- Clips of 5 seconds at 16 fps; 720p needs the 14B models of Wan2.1 or the 5B model of Wan2.2.
- 50 sampling steps with guidance are 100 passes of the network: 14 PMACs per clip for the 1.3B
  model at 480p and 326 PMACs for the 14B model at 720p.
- The umT5-XXL encoder (5.7B parameters) is four times as large as the 1.3B denoiser.
- The experts of Wan2.2 are chosen by the timestep alone, and both have to be kept or loaded: 28.6B
  parameters for one video.

## SiNND

```sinnd
import std.nn

# --- the frozen text encoder: umT5-XXL ---

layer T5Block(x: [N, T, D], padding: [N, 1, 1, T]; heads: int, ffn: int) -> (y: [N, T, D]) {
    """
    Pre-norm self-attention with unscaled scores plus the relative position bias of this block and
    the padding mask, then a gated GELU network.
    """
    bias = RelativePositionBias(; heads, rows=T)() .+ padding
    n = RMSNorm(x, eps=1e-6)
    q = Linear(n, out=D, use_bias=false)
    k = Linear(n, out=D, use_bias=false)
    v = Linear(n, out=D, use_bias=false)
    a = ScaledDotProductAttention(q, k, v, mask=bias, scale=1.0; heads)
    h = x + Linear(a, out=D, use_bias=false)
    y = h + GatedMLP(RMSNorm(h, eps=1e-6), hidden=ffn, act=GELU(; approximate=:tanh))
}

layer T5Encoder(@dtype(:int64) tokens: [N, T]; dim: int, heads: int, ffn: int, layers: int,
                vocab: int = 256384)
    -> (states: [N, T, dim]) {
    """
    The encoder of umT5, a T5 for many languages: token embeddings, `layers` blocks and a final
    RMSNorm. Padding (token 0) is masked, and its states are set to 0.
    """
    padding = Unsqueeze(Unsqueeze(Where(Equal(tokens, 0), -1e9, 0.0), axis=1), axis=1)
    h = Embedding(tokens, num=vocab; dim)
    for i in 0:layers {
        h = T5Block(h, padding; heads, ffn)
    }
    states = Where(Unsqueeze(Equal(tokens, 0), axis=-1), 0.0, RMSNorm(h, eps=1e-6))
}

# --- the denoising transformer ---

layer VideoRotary(; frames: int, rows: int, cols: int, head: int)
    -> (cos_cache: [1, T, _], sin_cache: [1, T, _]) {
    """
    Angles of the rotary embedding for the patches of all frames: about a third of the `head`
    channels of an attention head each for the frame, the row and the column of a patch.
    """
    let T = frames * rows * cols
    let size = [frames, rows, cols]
    t = Expand(Reshape(arange(frames, step=1.0), [frames, 1, 1]), size)
    y = Expand(Reshape(arange(rows, step=1.0), [1, rows, 1]), size)
    x = Expand(Reshape(arange(cols, step=1.0), [1, 1, cols]), size)
    let third = 2 * (head ÷ 6)
    (cos_t, sin_t) = RotaryCache(Rearrange(t, [F, H, W], [1, (F, H, W)]), dim=head - 2third)
    (cos_y, sin_y) = RotaryCache(Rearrange(y, [F, H, W], [1, (F, H, W)]), dim=third)
    (cos_x, sin_x) = RotaryCache(Rearrange(x, [F, H, W], [1, (F, H, W)]), dim=third)
    cos_cache = Concat(cos_t, cos_y, cos_x, axis=-1)
    sin_cache = Concat(sin_t, sin_y, sin_x, axis=-1)
}

layer Attention(x: [N, T, D], source: [N, S, D], cos_cache: [N, T, R] = nothing,
                sin_cache: [N, T, R] = nothing; heads: int)
    -> (y: [N, T, D]) {
    """
    Attention from `x` to `source` with RMSNorm on the queries and keys over their whole width; with
    caches they are rotated, neighbouring channels forming the pairs.
    """
    q = RMSNorm(Linear(x, out=D), eps=1e-6)
    k = RMSNorm(Linear(source, out=D), eps=1e-6)
    v = Linear(source, out=D)
    if !isnothing(cos_cache) {
        q = RotaryEmbedding(q, cos_cache, sin_cache; heads, interleaved=true)
        k = RotaryEmbedding(k, cos_cache, sin_cache; heads, interleaved=true)
    }
    y = Linear(ScaledDotProductAttention(q, k, v; heads), out=D)
}

layer WanBlock(x: [N, T, D], context: [N, S, D], c: [N, 6, D], cos_cache: [N, T, R],
               sin_cache: [N, T, R]; heads: int, ffn: int)
    -> (y: [N, T, D]) {
    """
    Self-attention over all patches of the video, cross-attention to the text and an MLP. The shifts,
    scales and gates of the self-attention and the MLP are `c`, which all blocks share, plus a
    learned offset of this block.
    """
    param modulation: [1, 6, D]
    m = c .+ modulation
    h = Modulate(LayerNorm(x, eps=1e-6, affine=false), m[:, 0], m[:, 1])
    x = x + m[:, 2:3] .* Attention(h, h, cos_cache, sin_cache; heads)
    x = x + Attention(LayerNorm(x, eps=1e-6), context; heads)
    h = Modulate(LayerNorm(x, eps=1e-6, affine=false), m[:, 3], m[:, 4])
    y = x + m[:, 5:6] .* MLP(h, hidden=ffn, act=GELU(; approximate=:tanh))
}

model WanTransformer(x: [N, 16, F, Hz, Wz], @dtype(:float32) t: [N], states: [N, S, 4096];
                     dim: int = 1536, heads: int = 12, depth: int = 30, ffn: int = 8960)
    -> (v: [N, 16, F, Hz, Wz]) {
    """
    Wan2.1-T2V-1.3B: predicts the velocity `noise - video` in the latent frames `x` at the times `t`
    (0 for the video, 1000 for the noise) from the umT5 states of the text, 0 at the padding.
    """
    let P = 2
    let Q = 2
    h = Conv(x, out=dim, kernel=(1, 2, 2), stride=(1, 2, 2))
    h = Rearrange(h, [N, D, F, H, W], [N, (F, H, W), D])
    c = Linear(SiLU(Linear(TimestepEmbedding(t, dim=256), out=dim)), out=dim)
    m = Modulation(c, chunks=6; dim)
    context = Linear(GELU(Linear(states, out=dim), approximate=:tanh), out=dim)
    let T = F * H * W
    let R = dim / heads / 2
    (cos_cache, sin_cache) = VideoRotary(frames=F, rows=H, cols=W, head=dim / heads)
    cos_cache = Expand(cos_cache, [N, T, R])
    sin_cache = Expand(sin_cache, [N, T, R])
    for i in 0:depth {
        h = WanBlock(h, context, m, cos_cache, sin_cache; heads, ffn)
    }
    param modulation: [1, 2, dim]
    m = Unsqueeze(c, axis=1) .+ modulation
    h = Linear(Modulate(LayerNorm(h, eps=1e-6, affine=false), m[:, 0], m[:, 1]), out=P * Q * 16)
    v = Rearrange(h, [N, (F, H, W), (P, Q, C)], [N, C, F, (H, P), (W, Q)])
}

# --- the decoder of the 3-D causal autoencoder (Wan-VAE) ---

layer ChannelNorm(x: [N, C, S...]) -> (y: [N, C, S...]) {
    """Scales the channels of every position to the root mean square 1, then each by a factor."""
    param gamma: [C, 1, 1, 1]
    y = L2Normalize(x, axis=1) .* (√C * gamma)
}

layer CausalConv(x: [N, C, T, H, W]; out: int) -> (y: [N, out, T, H, W]) {
    """3x3x3 convolution whose output frame sees no later frame."""
    y = Conv(x; out, kernel=3, pad=(2, 1, 1, 0, 1, 1))
}

layer DecoderBlock(x: [N, C, T, H, W]; out: int = C) -> (y: [N, out, T, H, W]) {
    """Normalization, SiLU, causal convolution, twice, plus the input (1x1x1 convolution if needed)."""
    h = CausalConv(SiLU(ChannelNorm(x)); out)
    h = CausalConv(SiLU(ChannelNorm(h)); out)
    if C == out {
        y = x + h
    } else {
        y = Conv(x; out, kernel=1) + h
    }
}

layer FrameAttention(x: [N, C, T, H, W]) -> (y: [N, C, T, H, W]) {
    """One attention head over the positions of every frame, added to the input."""
    h = Rearrange(ChannelNorm(x), [N, C, T, H, W], [(N, T), (H, W), C])
    q = Linear(h, out=C)
    k = Linear(h, out=C)
    v = Linear(h, out=C)
    a = Linear(ScaledDotProductAttention(q, k, v), out=C)
    y = x + Rearrange(a, [(N, T), (H, W), C], [N, C, T, H, W])
}

layer Enlarge(x: [N, C, T, H, W]; time: bool) -> (y: [N, _, _, 2H, 2W]) {
    """
    Doubles height and width (nearest neighbor and a 3x3 convolution to half the channels). With
    `time`, a causal convolution first turns every frame but the first into two.
    """
    if time {
        let A = 2
        rest = Conv(x[:, :, 1:T], out=A * C, kernel=(3, 1, 1), pad=(2, 0, 0, 0, 0, 0))
        rest = Rearrange(rest, [N, (A, C), M, H, W], [N, C, (M, A), H, W])
        x = Concat(x[:, :, 0:1], rest, axis=2)
    }
    y = Conv(Resize(x, scale=(1, 2, 2)), out=C / 2, kernel=(1, 3, 3), pad=:same)
}

layer VideoDecoder(z: [N, C, F, Hz, Wz]; ch: int, multipliers: (int...)) -> (x: [N, 3, _, _, _]) {
    """
    A 1x1x1 and a causal convolution, a middle block with attention, then three residual blocks per
    level (width `multipliers[i] * ch`, the last level first) with an enlargement between the levels,
    the first two also in time. `F` latent frames (at least 2) give `4F - 3` frames of 8 times the
    size.
    """
    let last = len(multipliers) - 1
    h = CausalConv(Conv(z, out=C, kernel=1), out=multipliers[last] * ch)
    h = DecoderBlock(FrameAttention(DecoderBlock(h)))
    for i in 0:last + 1 {
        if i > 0 {
            h = Enlarge(h, time=(i <= 2))
        }
        for j in 0:3 {
            h = DecoderBlock(h, out=multipliers[last - i] * ch)
        }
    }
    x = CausalConv(SiLU(ChannelNorm(h)), out=3)
}

# --- text to video ---

model Wan(noise: [N, 16, F, Hz, Wz], @dtype(:int64) prompt: [N, S],
          @dtype(:int64) negative: [N, S];
          steps: int = 50, shift: float = 8.0, guidance: float = 6.0, dim: int = 1536,
          heads: int = 12, depth: int = 30, ffn: int = 8960, t5_heads: int = 64,
          t5_ffn: int = 10240, t5_layers: int = 24, decoder_ch: int = 96,
          multipliers: (int...) = (1, 2, 4, 4))
    -> (video: [N, 3, _, _, _]) {
    """
    Wan2.1-T2V-1.3B: draws videos in [0, 1] (`[N, 3, 81, 480, 832]`) for the umT5 tokens of the
    prompts (512 with padding) from the Gaussian noise of 21 latent frames of 60x104. `negative` are
    the tokens of a text that the video should not show. `steps` steps of the UniPC solver of
    order 2 follow the velocity from the noise to the video: each evaluates the network once for both
    texts in one batch, corrects the current latents with the video that this evaluation predicts,
    and extrapolates to the next time. `shift` moves the steps towards the noise. The latents are
    normalized per channel, which is undone before decoding.
    """
    let means = (-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134,
                 -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921)
    let deviations = (2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687,
                      2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160)
    let sigma = for i in 0:steps + 1 {
        let s = 0.999 * (steps - i) / steps
        yield shift * s / (1.0 + (shift - 1.0) * s)
    }
    let snr = for i in 0:steps {
        yield log(1.0 / sigma[i] - 1.0)
    }
    # the predictor from step i to i + 1: next = ratio * z + gain * x + bend * (old - x)
    let (times, ratio, gain, bend) = for i in 0:steps {
        if i == steps - 1 {
            let (g, c) = (1.0, 0.0)
        } else {
            let h = snr[i + 1] - snr[i]
            let g = (1.0 - sigma[i + 1]) * (1.0 - exp(-h))
            if i == 0 {
                let c = 0.0
            } else {
                let c = 0.5 * g * h / (snr[i - 1] - snr[i])
            }
        }
        yield (floor(1000.0 * sigma[i]), sigma[i + 1] / sigma[i], g, c)
    }
    # the corrector of step i: it repeats the last predictor and adds the new prediction x,
    # z = skip * z + back * last + pull * old + second * (older - old) + first * (x - old)
    let (skip, back, pull, second, first) = for i in 0:steps {
        if i == 0 {
            let row = (1.0, 0.0, 0.0, 0.0, 0.0)
        } else if i == 1 {
            let row = (0.0, ratio[0], gain[0], 0.0, 0.5 * gain[0])
        } else {
            let h = snr[i] - snr[i - 1]
            let k = (snr[i - 2] - snr[i - 1]) / h
            let e = 1.0 - exp(-h)
            let u = 1.0 / e - 1.0 / h
            let w = (2.0 / (h * e) - 1.0 / h - 2.0 / h^2) / (1.0 - k)
            let row = (0.0, ratio[i - 1], gain[i - 1], gain[i - 1] * w / k, gain[i - 1] * (u - w))
        }
        yield (row[0], row[1], row[2], row[3], row[4])
    }
    states = T5Encoder(Concat(prompt, negative, axis=0), dim=4096, heads=t5_heads, ffn=t5_ffn,
                       layers=t5_layers)
    let predict = WanTransformer(; dim, heads, depth, ffn)
    z = noise
    last = noise
    old = zeros_like(noise)
    older = old
    scan (t, s, c_z, c_last, c_old, c_second, c_first, p_z, p_x, p_bend) in (
        const(times), const(sigma[0:steps]), const(skip), const(back), const(pull),
        const(second), const(first), const(ratio), const(gain), const(bend)) {
        both = predict(Concat(z, z, axis=0), Expand(t, [2N]), states)
        (guided, free) = Split(both, (N, N), axis=0)
        x = z - s .* (free + guidance * (guided - free))
        z = c_z .* z + c_last .* last + c_old .* old + c_second .* (older - old) +
            c_first .* (x - old)
        last = z
        z = p_z .* z + p_x .* x + p_bend .* (old - x)
        older = old
        old = x
    }
    z = z .* Reshape(const(deviations), [16, 1, 1, 1]) .+ Reshape(const(means), [16, 1, 1, 1])
    video = min(max(0.5 * VideoDecoder(z, ch=decoder_ch; multipliers) + 0.5, 0.0), 1.0)
}
```

- **Fidelity:** faithful: `Wan` is the inference path of the official code for Wan2.1-T2V-1.3B with
  7,173,202,739 parameters: 1,418,996,800 in the denoiser `WanTransformer` (as the released
  checkpoint), 5,680,910,336 in the text encoder and 73,295,603 in the decoder. With the released
  weights, `WanTransformer` matches `WanTransformer3DModel` of `diffusers` within 6.1e-5 (outputs up
  to 5.5), and the decoder matches `AutoencoderKLWan`, which decodes frame by frame with a cache,
  within 8.6e-6, each at two sizes. With random weights, the text encoder matches `UMT5EncoderModel`
  of `transformers` within 1.2e-6, and `Wan` with a small denoiser, the released decoder and 6 steps
  gives the videos of a transcription of the official UniPC sampler around the reference networks
  within 5.4e-6.
- **Sampler:** `FlowUniPCMultistepScheduler`, the default of the official script; the network gets
  the times times 1000, rounded down to integers. All coefficients are constants computed with 64
  bits: for order 2 the linear systems of the corrector have a closed solution. The first step has
  no corrector, and the last one is of order 1, which gives the predicted video itself. `shift` and
  `guidance` are the values that the authors recommend for the 1.3B model.
- **Decoder:** the causal convolutions see zeros before the first frame, and the convolutions that
  double the frames leave out the first latent frame; computing the whole video at once is therefore
  the same as the official frame-by-frame decoding. At least 2 latent frames are needed.
- **Left out:** the tokenizer, the prompt expansion, the encoder of the autoencoder and the
  training. The official code uses a fixed Chinese text about typical faults as the negative prompt.
  The network sees the zeros in place of the padded text states; they are not masked in the
  cross-attention.
- **Std ops:** `RelativePositionBias`, `RMSNorm`, `Linear`, `ScaledDotProductAttention`, `GatedMLP`,
  `GELU`, `Unsqueeze`, `Where`, `Equal`, `Embedding`, `Expand`, `Reshape`, `arange`, `RotaryCache`,
  `Rearrange`, `Concat`, `RotaryEmbedding`, `Modulate`, `LayerNorm`, `MLP`, `Conv`, `SiLU`,
  `TimestepEmbedding`, `Modulation`, `L2Normalize`, `Resize`, `zeros_like`, `const`, `Split`, `min`,
  `max`.
- **Local layers:** `T5Block`, `T5Encoder`, `VideoRotary`, `Attention`, `WanBlock`, `ChannelNorm`,
  `CausalConv`, `DecoderBlock`, `FrameAttention`, `Enlarge`, `VideoDecoder`.
- **ONNX:** both models export with `sinnd-onnx`; the weights need `--external-data` (5.7 GB for
  `WanTransformer`, 28.7 GB for `Wan` as 32-bit floats). The sampling steps are one `Scan` whose
  body holds the denoiser (2257 nodes as a model of its own).

## References

- **Paper:** Team Wan, Ang Wang, Baole Ai, Bin Wen, Chaojie Mao et al., "Wan: Open and Advanced
  Large-Scale Video Generative Models", 2025, <https://arxiv.org/abs/2503.20314>
- **Code:** <https://github.com/Wan-Video/Wan2.1> and <https://github.com/Wan-Video/Wan2.2>
  (Apache-2.0)
- **Reference implementation:** `WanTransformer3DModel`, `AutoencoderKLWan` and `WanPipeline` of
  <https://github.com/huggingface/diffusers>; weights
  <https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B>, <https://huggingface.co/Wan-AI/Wan2.1-T2V-14B>
  and <https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B>
- **Further reading:** Hyung Won Chung et al., "UniMax: Fairer and more Effective Language Sampling
  for Large-Scale Multilingual Pretraining" (umT5), ICLR 2023, <https://arxiv.org/abs/2304.09151>;
  Wenliang Zhao et al., "UniPC: A Unified Predictor-Corrector Framework for Fast Sampling of
  Diffusion Models", NeurIPS 2023, <https://arxiv.org/abs/2302.04867>; Zeyinzi Jiang et al., "VACE:
  All-in-One Video Creation and Editing", 2025, <https://arxiv.org/abs/2503.07598>
