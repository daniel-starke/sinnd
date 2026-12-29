---
name: CogVideoX
aliases: [CogVideoX-2B, CogVideoX-5B, CogVideoX1.5]
authors: [Zhuoyi Yang, Jiayan Teng, Wendi Zheng, Ming Ding, Shiyu Huang, et al.]
organization: [Zhipu AI, Tsinghua University]
published: 2024-08-06
venue: ICLR 2025
field: generative/video
fields: [generative/image, multimodal]
tags: [diffusion, latent-diffusion, video, text-to-video, transformer, dit, rope, causal-vae, adaln]
parameters:
  CogVideoX-2B: 1.7B
  CogVideoX-5B: 5.6B
  CogVideoX-5B (with text encoder and decoder): 10.5B
compute:
  CogVideoX-2B: 60.0 TMACs @ 13x60x90 latent (49 frames of 720x480), 226 text tokens
  CogVideoX-5B: 166 TMACs @ 13x60x90 latent (49 frames of 720x480), 226 text tokens
license: Apache-2.0 (code, 2B weights), CogVideoX License (5B weights)
sinnd: faithful
---

# CogVideoX

CogVideoX is an open text-to-video diffusion model that pairs a **3-D causal VAE** with an **expert
transformer**: the video and the text tokens live in one sequence and share one attention and one
feed-forward, while each modality gets its own adaptive layer norm. It generates 6-second 720x480
clips at 8 fps from a text prompt; the weights of the 2B and the 5B model are public.

## Purpose and applications

Earlier video models often use separate spatial and temporal attention. That is hard for large
motion: an object in frame `t+1` cannot attend to itself in frame `t`, so information has to travel
through patches of the background. CogVideoX attacks that from three sides: a causal 3-D VAE that
compresses the temporal axis as well as space, so a video becomes a short sequence of 3-D latents;
joint 3-D attention over all text and video tokens with 3-D RoPE, so any two spatio-temporal
positions can interact; and a training recipe that packs clips of different lengths and resolutions
into one batch, treating images as one-frame videos.

The models are used for text-to-video, image-to-video and video continuation, and as a base for
finetuning; later releases (CogVideoX1.5) reach 1360x768 and 10 seconds at 16 fps.

## Key innovations

- **A 3-D causal VAE**: 4x temporal and 8x8 spatial compression to 16 channels, with temporal
  convolutions that only pad at the beginning of a clip (causality), so a latent frame depends on
  the past only. Trained in two stages (17 then 161 frames, the long one with context-parallel
  convolution) with L1, LPIPS and KL losses plus a 3-D discriminator; on videos of 17 frames it has
  a higher PSNR (29.1) and less flickering than the VAEs of Open-Sora and Open-Sora-Plan.
- **Expert adaptive layer norm**: text and video tokens share the attention and the feed-forward
  network, but each stream has its own shift, scale and gate from the timestep embedding. At equal
  parameters this beats MMDiT with separate projections and MLPs per modality (FVD and CLIP4Clip
  score), and it adds few parameters.
- **3-D full attention with 3-D RoPE**: one attention over the joint text-video sequence instead of
  a spatial and a temporal one, with the head dim split into temporal (2/8), height (3/8) and width
  (3/8) blocks rotated independently. For other resolutions and durations the paper takes the front
  portion of a larger table (extrapolation) instead of scaling the positions, which keeps the
  relative positions of the pixels and more local detail.
- **Multi-resolution frame pack**: clips of different duration and resolution are packed into one
  batch of fixed shape, together with images as single-frame videos, so no clip is discarded or cut
  and the model does not split into an image and a video mode.
- **Explicit uniform sampling**: each data-parallel rank draws its timesteps from its own part of
  the range, which makes the loss curve more stable and speeds up the convergence.

## Architecture

Reference variant: CogVideoX-5B, 720x480 and 49 frames, whose latent has 13 frames of
`16 x 60 x 90`. A linear projection of 2x2 patches turns every latent frame into `30 x 45 = 1350`
tokens, which join the 226 T5-XXL states (with padding) in one sequence of 17,776 tokens.

| Stage | Operation | Output shape |
|---|---|---|
| Input | latent noise, 226 tokens of the prompt | `[N, 13, 16, 60, 90]`, `[N, 226]` |
| Text encoder | T5-v1.1-XXL | `[N, 226, 4096]` |
| Patchify | linear layer over 2x2 patches, linear layer over the text states, concatenation | `[N, 17776, 3072]` |
| Condition | sinusoidal timestep features of width 3072, two linear layers with SiLU | `[N, 512]` |
| Blocks | 42 expert transformer blocks, 48 heads of 64 | `[N, 17776, 3072]` |
| Output | layer norm, adaLN, linear to `2x2x16`, unpatchify | `[N, 13, 16, 60, 90]` |
| Sampling | 50 steps with classifier-free guidance | `[N, 13, 16, 60, 90]` |
| Decoder | 3-D causal decoder, 4x8x8 | `[N, 3, 49, 480, 720]` |

Inside a block, both modalities pass a shared layer norm and are modulated by their own shift and
scale, projected to queries, keys and values by one shared set of weights, layer-normed per head,
rotated on the video part by the 3-D RoPE, attended in full and gated per modality; the second half
repeats this with the shared feed-forward (4x width, tanh-GELU).

The network predicts `v` on the noise schedule of latent diffusion, rescaled so that the last step
is pure noise (zero terminal SNR). The official sampler is a stochastic DPM-Solver++ (2M) with 50
steps and a guidance factor that varies between 1 and 7 from step to step.

The decoder starts with two residual blocks and has four levels of four blocks. Its GroupNorms get
their scale and shift at every position from the latents (spatially adaptive normalization); the
enlargement between the levels repeats pixels, in the first two also frames except the first. The
video is decoded in pieces of 2 latent frames (the first has 3); the causal convolutions keep the
last frames of the previous piece.

## Features

- Text-to-video: 49 frames of 720x480 at 8 fps (6 s) from an English prompt of up to 226 T5 tokens;
  the 1.5 models generate 81 or 161 frames of 1360x768 at 16 fps (5 or 10 s).
- Image-to-video variants (5B-I2V, 1.5-I2V) condition on a first frame.
- The model is trained on long captions, so short prompts are better expanded by a language model
  first.
- 50 steps take 49 s (2B) or 113 s (5B) on an H800 and 18 or 26 GB of memory; with offloading and
  tiled decoding the 5B model runs in 5 GB.
- Weights: 2B under Apache-2.0, 5B and 1.5 under the CogVideoX license; implementations in
  `diffusers` and in SAT, the framework of the authors.

## Compute and data

- **Training data:** about 35M single-shot clips of roughly 6 s after filtering with negative labels
  (editing, motion discontinuity, low quality, lecture, text-dominated, screen capture) and
  recaptioning, plus 2B aesthetic images from LAION-5B and COYO-700M.
- **Training cost:** progressive training in four stages — 256x384, 480x720, 768x1360 and a
  high-quality finetune — with batch sizes 2000/1000/250/100, 400k/220k/120k/10k steps and sequences
  of 25k/75k/700k/700k tokens. The hardware is not reported.
- **Results:** CogVideoX-5B on metrics of VBench: human action 96.8, scene 55.44, dynamic degree
  62.22, multiple objects 70.95, appearance style 24.44; dynamic quality 69.5 and GPT4o-MT score
  3.36 (2B: 96.6, 55.35, 66.39, 57.68, 24.37, 57.7 and 3.09). Human raters prefer it to Kling (July
  2024) in sensory quality, instruction following, physics and cover quality (total 2.74 against
  2.17 of 4).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| CogVideoX-2B | 2024 | 30 layers, 1920 wide, 30 heads; a fixed 3-D sine-cosine table instead of RoPE; noise schedule shifted by 3 | — |
| CogVideoX-5B | 2024 | the sheet's block: 42 layers, 3072 wide, 48x64 heads, 3-D RoPE | — |
| CogVideoX-5B-I2V | 2024 | image-to-video: the latent of the image, padded with empty frames, is concatenated to the channels; learned positions in addition to RoPE | — |
| CogVideoX1.5-5B | 2024 | 1360x768, 5 or 10 s at 16 fps, patches of two latent frames | — |
| Wan | 2025 | cross-attention to the text, one modulation network for all blocks, flow matching, own 3-D causal VAE | [Wan](wan.md) |
| MMDiT | 2024 | text and image with separate projections and MLPs; the baseline for the expert adaLN | [MMDiT](mmdit.md) |

## Lineage

- **Predecessors:** CogVideo (2022, autoregressive),
  [Diffusion Transformer](diffusion-transformer.md) (adaLN blocks), [MMDiT](mmdit.md) (attention
  over text and image tokens), [Latent diffusion](latent-diffusion.md) (the latent space and the
  noise schedule), MagViT-v2 (the causal 3-D convolutions), RoPE, [T5](t5.md) (the text encoder).
- **Successors:** CogVideoX1.5; [Wan](wan.md) compares with it and also combines a 3-D causal VAE
  with a diffusion transformer and 3-D RoPE.

## Strengths and weaknesses

### Strengths

- Open weights in two sizes, the 2B model under Apache-2.0; both run on desktop GPUs.
- The expert adaLN fuses text and video in one sequence without a second set of projections and
  MLPs, which an MMDiT of the same depth needs.
- Full 3-D attention converges faster and is more stable than separate spatial and temporal
  attention in the paper's ablation.
- The 3-D causal VAE compresses time as well as space, so a 6-second clip is only 13 latent frames,
  and its causality permits decoding in pieces and context-parallel training.

### Weaknesses

- The first models support only 720x480 at 8 fps and at most 6 seconds; the model card excludes
  other resolutions.
- Full attention over 17,776 tokens: a step of the 5B model with guidance takes 332 TMACs. At
  1360x768 the paper measures 9.60 s per step, against 4.17 s with separate spatial and temporal
  attention.
- The T5-XXL text encoder (4.8B parameters) is larger than the 2B model itself.
- The paper reports only a part of the VBench metrics; those that favor static videos are left out.
- The 5B weights have a custom license, unlike the 2B ones.

## SiNND

```sinnd
import std.nn

# --- the frozen text encoder: T5-v1.1-XXL ---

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

layer VideoRotary(; text: int, frames: int, rows: int, cols: int, head: int)
    -> (cos_cache: [1, T, _], sin_cache: [1, T, _]) {
    """
    Angles of the rotary embedding for the sequence of `text` tokens and the patches of all frames.
    A quarter of the `head` channels of an attention head stands for the frame, three eighths each for
    the row and the column; the text tokens have position 0 on all axes, so they are not rotated.
    """
    let T = text + frames * rows * cols
    let size = [frames, rows, cols]
    t = Expand(Reshape(arange(frames, step=1.0), [frames, 1, 1]), size)
    y = Expand(Reshape(arange(rows, step=1.0), [1, rows, 1]), size)
    x = Expand(Reshape(arange(cols, step=1.0), [1, 1, cols]), size)
    pad = zeros([1, text])
    (cos_t, sin_t) = RotaryCache(Concat(pad, Rearrange(t, [F, H, W], [1, (F, H, W)]), axis=1),
                                 dim=head / 4)
    (cos_y, sin_y) = RotaryCache(Concat(pad, Rearrange(y, [F, H, W], [1, (F, H, W)]), axis=1),
                                 dim=3 * head / 8)
    (cos_x, sin_x) = RotaryCache(Concat(pad, Rearrange(x, [F, H, W], [1, (F, H, W)]), axis=1),
                                 dim=3 * head / 8)
    cos_cache = Concat(cos_t, cos_y, cos_x, axis=-1)
    sin_cache = Concat(sin_t, sin_y, sin_x, axis=-1)
}

layer HeadNorm(x: [N, T, D]; heads: int) -> (y: [N, T, D]) {
    """LayerNorm of the queries or keys of every head, with one scale and bias per head channel."""
    h = LayerNorm(Rearrange(x, [N, T, (heads, C)], [N, T, heads, C]), eps=1e-6)
    y = Rearrange(h, [N, T, heads, C], [N, T, (heads, C)])
}

layer ExpertModulate(x: [N, T, D], video: [N, 2, D], text: [N, 2, D]; split: int)
    -> (y: [N, T, D]) {
    """
    Expert adaptive layer norm: a shift and a scale for the first `split` tokens (`text`) and others for
    the rest (`video`).
    """
    y = Concat(Modulate(x[:, 0:split], text[:, 0], text[:, 1]),
               Modulate(x[:, split:T], video[:, 0], video[:, 1]), axis=1)
}

layer ExpertGate(x: [N, T, D], video: [N, 1, D], text: [N, 1, D]; split: int) -> (y: [N, T, D]) {
    """Scales the output of a sublayer, again separately for the text and the video tokens."""
    y = Concat(text .* x[:, 0:split], video .* x[:, split:T], axis=1)
}

layer ExpertBlock(x: [N, T, D], c: [N, E], cos_cache: [N, T, R], sin_cache: [N, T, R];
                  heads: int, split: int)
    -> (y: [N, T, D]) {
    """
    Block of the expert transformer: full attention over the text and the video tokens and an MLP,
    with shared weights for both; only the shifts, scales and gates that the time embedding `c` gives
    differ between text and video.
    """
    m = Modulation(c, dim=D, chunks=12)
    h = ExpertModulate(LayerNorm(x), m[:, 0:2], m[:, 6:8]; split)
    q = HeadNorm(Linear(h, out=D); heads)
    k = HeadNorm(Linear(h, out=D); heads)
    v = Linear(h, out=D)
    q = RotaryEmbedding(q, cos_cache, sin_cache; heads, interleaved=true)
    k = RotaryEmbedding(k, cos_cache, sin_cache; heads, interleaved=true)
    a = Linear(ScaledDotProductAttention(q, k, v; heads), out=D)
    x = x + ExpertGate(a, m[:, 2:3], m[:, 8:9]; split)
    h = ExpertModulate(LayerNorm(x), m[:, 3:5], m[:, 9:11]; split)
    y = x + ExpertGate(MLP(h, act=GELU(; approximate=:tanh)), m[:, 5:6], m[:, 11:12]; split)
}

model CogVideoXTransformer(x: [N, F, 16, Hz, Wz], @dtype(:float32) t: [N],
                           context: [N, S, 4096];
                           dim: int = 3072, heads: int = 48, depth: int = 42, time_dim: int = 512)
    -> (v: [N, F, 16, Hz, Wz]) {
    """
    The expert transformer of CogVideoX-5B: predicts the velocity in the latent frames `x` at the
    steps `t` (0 to 999) from the T5 states `context`.
    """
    let P = 2
    let Q = 2
    h = Linear(Rearrange(x, [N, F, C, (H, P), (W, Q)], [N, (F, H, W), (C, P, Q)]), out=dim)
    h = Concat(Linear(context, out=dim), h, axis=1)
    c = Linear(SiLU(Linear(TimestepEmbedding(t; dim), out=time_dim)), out=time_dim)
    let T = S + F * H * W
    let R = dim / heads / 2
    (cos_cache, sin_cache) = VideoRotary(text=S, frames=F, rows=H, cols=W, head=dim / heads)
    cos_cache = Expand(cos_cache, [N, T, R])
    sin_cache = Expand(sin_cache, [N, T, R])
    for i in 0:depth {
        h = ExpertBlock(h, c, cos_cache, sin_cache; heads, split=S)
    }
    m = Modulation(c, chunks=2; dim)
    h = Modulate(LayerNorm(LayerNorm(h)[:, S:T], eps=1e-6), m[:, 0], m[:, 1])
    v = Rearrange(Linear(h, out=C * P * Q), [N, (F, H, W), (C, P, Q)], [N, F, C, (H, P), (W, Q)])
}

# --- the decoder of the 3-D causal autoencoder ---

layer CausalConv(x: [N, C, T, H, W]; out: int) -> (y: [N, out, T, H, W]) {
    """3x3x3 convolution whose output frame sees no later frame; the first frame is repeated twice."""
    first = x[:, :, 0:1]
    y = Conv(Concat(first, first, x, axis=2); out, kernel=3, pad=(0, 1, 1, 0, 1, 1))
}

layer SpatialNorm(x: [N, C, T, H, W], z: [N, Cz, T, H, W]; chunk: int) -> (y: [N, C, T, H, W]) {
    """
    GroupNorm whose scale and shift at every position come from the latents `z`, enlarged to the
    size of `x`. The statistics are those of a chunk of frames, since the official decoder works in
    pieces of 2 latent frames (`chunk` frames here), the first with one frame more.
    """
    let norm = GroupNorm(; groups=32, eps=1e-6)
    let M = chunk
    first = norm(x[:, :, 0:chunk + 1])
    rest = Rearrange(x[:, :, chunk + 1:T], [N, C, (K, M), H, W], [(N, K), C, M, H, W])
    rest = Rearrange(norm(rest), [(N, K), C, M, H, W], [N, C, (K, M), H, W])
    y = Concat(first, rest, axis=2) .* Conv(z, out=C, kernel=1) + Conv(z, out=C, kernel=1)
}

layer DecoderBlock(x: [N, C, T, H, W], z: [N, Cz, T, H, W]; out: int, chunk: int)
    -> (y: [N, out, T, H, W]) {
    """Normalization, SiLU, causal convolution, twice, plus the input (1x1x1 convolution if needed)."""
    h = CausalConv(SiLU(SpatialNorm(x, z; chunk)); out)
    h = CausalConv(SiLU(SpatialNorm(h, z; chunk)); out)
    if C == out {
        y = x + h
    } else {
        y = Conv(x; out, kernel=1) + h
    }
}

layer Enlarge(x: [N, C, T, H, W]; time: int) -> (y: [N, C, _, 2H, 2W]) {
    """Repeats every pixel twice in height and width and every frame but the first `time` times."""
    y = Concat(Resize(x[:, :, 0:1], scale=(1, 2, 2)), Resize(x[:, :, 1:T], scale=(time, 2, 2)),
               axis=2)
}

layer VideoDecoder(z: [N, Cz, F, Hz, Wz]; ch: int, multipliers: (int...), blocks: int)
    -> (x: [N, 3, _, _, _]) {
    """
    A causal convolution, two residual blocks, then per level (width `multipliers[i] * ch`, the last
    one first) `blocks` residual blocks and between the levels an enlargement by 2, the first two also
    in time, followed by a 3x3 convolution of every frame. `F` latent frames (odd, at least 5) give
    `4F - 3` frames of 8 times the size.
    """
    let last = len(multipliers) - 1
    h = CausalConv(z, out=multipliers[last] * ch)
    h = DecoderBlock(h, z, out=multipliers[last] * ch, chunk=2)
    h = DecoderBlock(h, z, out=multipliers[last] * ch, chunk=2)
    for i in 0:last + 1 {
        if i > 0 {
            h = Enlarge(h, time=ifelse(i <= 2, 2, 1))
            h = Conv(h, out=multipliers[last - i + 1] * ch, kernel=(1, 3, 3), pad=:same)
            z = Enlarge(z, time=ifelse(i <= 2, 2, 1))
        }
        for j in 0:blocks {
            h = DecoderBlock(h, z, out=multipliers[last - i] * ch, chunk=2^(1 + min(i, 2)))
        }
    }
    x = CausalConv(SiLU(SpatialNorm(h, z, chunk=8)), out=3)
}

# --- text to video ---

model CogVideoX(noise: [N, F, 16, Hz, Wz], @dtype(:int64) tokens: [N, S];
                steps: int = 50, guidance: float = 6.0, dim: int = 3072, heads: int = 48,
                depth: int = 42, time_dim: int = 512, t5_heads: int = 64, t5_ffn: int = 10240,
                t5_layers: int = 24, decoder_ch: int = 128, multipliers: (int...) = (1, 2, 2, 4),
                decoder_blocks: int = 4, scale: float = 0.7, beta_first: float = 0.00085,
                beta_last: float = 0.012)
    -> (video: [N, 3, _, _, _]) {
    """
    CogVideoX-5B: draws videos in [0, 1] (`[N, 3, 49, 480, 720]`) for the T5 tokens of the prompts
    (226 with padding) from the Gaussian noise of 13 latent frames of 60x90. `steps` steps of the
    stochastic DPM-Solver++ (2M) run from pure noise to the clean latents. Each step evaluates the
    network with and without the text (zeros) in one batch, extrapolates with a factor between 1 and
    `guidance + 1` that changes from step to step, and uses the clean latents that the last two
    evaluations predict.
    """
    let logs = for t in 0:1000 {
        let root = sqrt(beta_first) + (sqrt(beta_last) - sqrt(beta_first)) * t / 999
        yield log(1.0 - root^2)
    }
    let (times, roots) = for i in 0:steps {
        let t = (999 * (steps - i)) ÷ steps
        yield (t, sqrt(exp(sum(logs[0:t + 1]))))
    }
    let (lowest, highest) = (roots[0], roots[steps - 1])
    let signal = for i in 0:steps + 1 {
        yield ifelse(i < steps, (roots[min(i, steps - 1)] - lowest) * highest / (highest - lowest), 1.0)
    }
    let (sigma, factor, keep, clean, before, fresh) = for i in 0:steps {
        let (a, b) = (signal[i], signal[i + 1])
        let g = 1.0 + guidance * (1.0 - cos(3.141592653589793 * ((steps - times[i]) * 1.0 / steps)^5)) / 2
        let s = sqrt(1.0 - a^2)
        if i == steps - 1 {
            let (from_z, from_x, from_old, from_noise) = (0.0, 1.0, 0.0, 0.0)
        } else if i == 0 {
            let (from_z, from_x, from_old, from_noise) = (0.0, b, 0.0, sqrt(1.0 - b^2))
        } else {
            let ratio = a * sqrt(1.0 - b^2) / (s * b)
            let gain = b * (1.0 - ratio^2)
            if i == 1 {
                let w = 0.0
            } else {
                let c = signal[i - 1]
                let w = 0.5 * log(1.0 / ratio) / log(a * sqrt(1.0 - c^2) / (s * c))
            }
            let from_z = sqrt(1.0 - b^2) / s * ratio
            let (from_x, from_old) = (gain * (1.0 + w), -gain * w)
            let from_noise = sqrt((1.0 - b^2) * (1.0 - ratio^2))
        }
        yield (s, g, from_z, from_x, from_old, from_noise)
    }
    text = T5Encoder(tokens, dim=4096, heads=t5_heads, ffn=t5_ffn, layers=t5_layers)
    context = Concat(zeros_like(text), text, axis=0)
    let predict = CogVideoXTransformer(; dim, heads, depth, time_dim)
    z = noise
    old = zeros_like(noise)
    scan (t, a, s, g, z_factor, x_factor, old_factor, noise_factor) in (
        const(times), const(signal[0:steps]), const(sigma), const(factor), const(keep),
        const(clean), const(before), const(fresh)) {
        both = predict(Concat(z, z, axis=0), Expand(t, [2N]), context)
        (free, guided) = Split(both, (N, N), axis=0)
        x = a .* z - s .* (free + g .* (guided - free))
        z = z_factor .* z + x_factor .* x + old_factor .* old + noise_factor .* random_normal_like(z)
        old = x
    }
    video = VideoDecoder(Rearrange(z / scale, [N, F, C, H, W], [N, C, F, H, W]), ch=decoder_ch,
                         blocks=decoder_blocks; multipliers)
    video = min(max(0.5 * video + 0.5, 0.0), 1.0)
}
```

- **Fidelity:** faithful: `CogVideoX` is the inference path of the official SAT code for
  CogVideoX-5B with 10,455,962,179 parameters: 5,570,283,072 in the denoiser `CogVideoXTransformer`
  (as the released model), 4,762,310,656 in the T5 encoder and 123,368,451 in the decoder. With the
  released weights, the decoder matches `AutoencoderKLCogVideoX` of `diffusers` within 7.7e-6 at two
  sizes, which decodes in pieces. The other checks use random weights at a reduced size:
  `CogVideoXTransformer` with 3 blocks matches `CogVideoXTransformer3DModel` within 1.3e-5 (outputs
  up to 4.4), and `CogVideoX` with 6 steps gives the videos of a transcription of the official
  sampler around the reference networks within 5.7e-5.
- **Epsilon:** the last LayerNorm has 1e-6 as in the official code; `diffusers` uses 1e-5 there.
- **Sampler:** `VPSDEDPMPP2MSampler` with `DynamicCFG`. The guidance factor is
  `1 + 3 (1 - cos(π ((50 - t) / 50)^5))` for the steps `t` from 999 down to 19; the official code
  passes the timestep and not the index of the step to this formula, so the factor jumps between 1
  and 7. The signal levels are rescaled with the first and the last of the 50 selected timesteps.
  The prediction without text gets zeros instead of text states, as in the training.
- **Decoder:** the pieces matter only for the statistics of the GroupNorms, so the block computes
  the whole video at once and normalizes in pieces. The number of latent frames is odd and at least
  5.
- **Left out:** the tokenizer, the prompt expansion, the encoder of the autoencoder and the
  training. The official code computes queries, keys and values with one projection. The padding of
  T5 (0) is not masked, as in the official code.
- **Std ops:** `RMSNorm`, `Linear`, `ScaledDotProductAttention`, `GatedMLP`, `GELU`,
  `RelativePositionBias`, `Embedding`, `Expand`, `Reshape`, `arange`, `zeros`, `RotaryCache`,
  `Concat`, `Rearrange`, `LayerNorm`, `Modulate`, `Modulation`, `RotaryEmbedding`, `MLP`, `SiLU`,
  `TimestepEmbedding`, `Conv`, `GroupNorm`, `Resize`, `min`, `zeros_like`, `const`, `Split`,
  `random_normal_like`, `max`.
- **Local layers:** `T5Block`, `T5Encoder`, `VideoRotary`, `HeadNorm`, `ExpertModulate`,
  `ExpertGate`, `ExpertBlock`, `CausalConv`, `SpatialNorm`, `DecoderBlock`, `Enlarge`,
  `VideoDecoder`.
- **ONNX:** both models export with `sinnd-onnx`; the weights need `--external-data` (22.3 GB for
  `CogVideoXTransformer`, 41.8 GB for `CogVideoX` as 32-bit floats). The sampling steps are one
  `Scan` whose body holds the denoiser (3960 nodes as a model of its own). onnxruntime has no kernel
  for the opset 22 version of `RandomNormalLike`, so `CogVideoX` runs there with `--opset 21` or
  lower.

## References

- **Paper:** Zhuoyi Yang, Jiayan Teng, Wendi Zheng, Ming Ding, Shiyu Huang et al., "CogVideoX:
  Text-to-Video Diffusion Models with An Expert Transformer", ICLR 2025,
  <https://arxiv.org/abs/2408.06072>
- **Code:** <https://github.com/zai-org/CogVideo> (Apache-2.0)
- **Reference implementation:** `CogVideoXTransformer3DModel`, `AutoencoderKLCogVideoX` and
  `CogVideoXPipeline` of <https://github.com/huggingface/diffusers>; weights
  <https://huggingface.co/zai-org/CogVideoX-5b> and <https://huggingface.co/zai-org/CogVideoX-2b>
- **Further reading:** Wenyi Hong et al., "CogVideo: Large-scale Pretraining for Text-to-Video
  Generation via Transformers", ICLR 2023, <https://arxiv.org/abs/2205.15868>; Cheng Lu et al.,
  "DPM-Solver++: Fast Solver for Guided Sampling of Diffusion Probabilistic Models", 2022,
  <https://arxiv.org/abs/2211.01095>; Shanchuan Lin et al., "Common Diffusion Noise Schedules and
  Sample Steps are Flawed", WACV 2024, <https://arxiv.org/abs/2305.08891>
