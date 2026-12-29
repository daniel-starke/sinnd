---
name: FLUX.1
aliases: [FLUX, FLUX.1 dev, FLUX.1 schnell]
authors: [Black Forest Labs]
organization: [Black Forest Labs]
published: 2024-08-01
field: generative/image
fields: [generative/video, multimodal]
tags: [diffusion, transformer, rectified-flow, text-to-image, mmdit, joint-attention, rope, qk-norm, guidance-distillation, latent-space]
parameters:
  FLUX.1 [dev]: 11.9B
  FLUX.1 [schnell]: 11.9B
  FLUX.1 [dev] (with text encoders and decoder): 16.8B
compute:
  FLUX.1 [dev]: 37.2 TMACs @ 128² latent (1024² pixels), 512 text tokens
license: Apache-2.0 (code, [schnell]), FLUX.1 [dev] Non-Commercial License
sinnd: faithful
---

# FLUX.1

FLUX.1 is a 12B rectified-flow transformer for text-to-image generation that extends the MMDiT of
Stable Diffusion 3 with a hybrid stack: 19 double-stream blocks with separate weights per modality,
then 38 single-stream blocks whose attention and MLP run in parallel on one joint sequence. Its
weights were released in 2024, and it became the base of a family of models for editing, inpainting
and structural conditioning.

## Purpose and applications

FLUX.1 is the first model family of Black Forest Labs, whose team includes authors of latent
diffusion and of Stable Diffusion 3. It keeps the separate weights per modality of [MMDiT](mmdit.md)
only for the first third of the blocks; afterwards text and image are one sequence in blocks with
shared weights, which are cheaper. The family has three variants: [pro] is only offered as a
service, [dev] is distilled from it and imitates classifier-free guidance, so that sampling needs
one pass of the network per step instead of two, and [schnell] is distilled to 1 to 4 steps.

It is used as a general text-to-image model and as the base of an editing model (Kontext), of
variants for inpainting (Fill), structural conditioning (Canny, Depth) and image variation (Redux),
and of an aesthetic fine-tune (Krea).

## Key innovations

- **Hybrid double- and single-stream stack**: the first 19 blocks keep separate weights for image
  and text tokens, the remaining 38 run on the concatenated sequence with one set of weights. A
  single-stream block has 141.6M parameters, a double-stream block 340M.
- **Fused single-stream blocks**: the attention and the MLP read the same normalized input, as in
  the parallel layers of ViT-22B; the input projections of both are one matrix, and so are the
  output projections. That halves the modulation parameters of a block and uses the GPU better.
- **3-axis rotary position embedding in place of a position table**: every image token has the
  position (time, row, column), with time 0 for a single image, and every text token (0, 0, 0). Of
  the 128 channels of a head, 16 are rotated by the time, 56 by the row and 56 by the column.
- **Distilled guidance**: [dev] gets the guidance scale as an embedding like the time and predicts
  the guided velocity in one pass; [schnell] is trained with latent adversarial diffusion
  distillation for 1 to 4 steps and has no such input.

## Architecture

Reference variant: FLUX.1 [dev] at 1024x1024, whose latent is 128x128x16. The latent is packed as
2x2 patches, giving 4096 tokens of 64 values, which a linear projection makes 3072 wide. The text
conditioning has two parts: the 512 output states of the T5-v1.1-XXL encoder become the text tokens,
and the pooled output of CLIP ViT-L/14 (768) passes an MLP and is added to the embeddings of the
time and of the guidance scale. 19 double-stream and 38 single-stream blocks process the tokens with
24 heads of 128, RMSNorm on the queries and keys of every head, rotary positions and 12288-wide
MLPs. The text tokens are dropped after the last block; a final adaLN layer and a linear decoder
return 64 values per image token, the velocity.

| Stage | Operation | Output shape |
|---|---|---|
| Input | latent noise, tokens of the prompt for two text encoders | `[N, 16, 128, 128]`, `[N, 77]`, `[N, 512]` |
| Text encoders | CLIP ViT-L/14 (pooled), T5-v1.1-XXL | `[N, 768]`, `[N, 512, 4096]` |
| Projection | 2x2 patches, Linear 64 to 3072; Linear 4096 to 3072 for the text | `[N, 4096, 3072]`, `[N, 512, 3072]` |
| Conditioning | MLPs over the time, the guidance (sine-cosine features of width 256) and the pooled text, added | `[N, 3072]` |
| Rotary | cosines and sines of 64 angles per token | `[N, 4608, 64]` |
| Double-stream blocks | 19x: modulated joint attention and one MLP per stream | `[N, 4096, 3072]`, `[N, 512, 3072]` |
| Single-stream blocks | 38x: modulated attention and MLP in parallel on the joint sequence | `[N, 4608, 3072]` |
| Final layer | adaLN, Linear to 64 values per image token, unpack | `[N, 16, 128, 128]` |
| Sampling | 50 Euler steps, one pass each | `[N, 16, 128, 128]` |
| Decoder | 16-channel decoder | `[N, 3, 1024, 1024]` |

The sampler starts from Gaussian noise and takes Euler steps along the predicted velocity. The times
run from 1 to 0 and are shifted towards the noise depending on the number of image tokens: the log
of the shift is 0.5 for 256 tokens, 1.15 for 4096 and linear in between.

## Features

- Text-to-image with diverse aspect ratios between 0.1 and 2 megapixels, in multiples of 16 pixels.
- Prompts of up to 512 ([dev]) or 256 ([schnell]) T5 tokens; CLIP sees the first 77 tokens.
- Own autoencoder with 16 channels at 8x compression, trained from scratch: PSNR 31.1 on ImageNet,
  against 29.6 for that of SD3 and 25.9 for that of SDXL.
- [dev]: 50 steps at guidance 3.5 in the model card; [schnell]: 1 to 4 steps without guidance.
- [schnell] is under Apache-2.0, the weights of [dev] are for non-commercial use.
- Variants for editing (Kontext), inpainting (Fill) and structural conditioning (Canny, Depth) use
  the same backbone with more input tokens or channels.

## Compute and data

- **Training data:** not published.
- **Training cost:** not published.
- **Results:** the announcement states that [pro] and [dev] surpass Midjourney v6.0, DALL-E 3 (HD)
  and SD3-Ultra in visual quality, prompt following, size and aspect variability, typography and
  output diversity, but gives no table; the later paper about FLUX.1 Kontext evaluates that model.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| FLUX.1 [dev] | 2024 | guidance-distilled, 50 steps, non-commercial license; the model of this sheet | — |
| FLUX.1 [schnell] | 2024 | distilled to 1 to 4 steps, no guidance embedding, no shift of the times, Apache-2.0 | — |
| FLUX.1 [pro] | 2024 | the model that [dev] is distilled from, only as a service | — |
| FLUX.1 Fill, Canny, Depth [dev] | 2024 | the encoded condition is concatenated to the channels of the latent | — |
| FLUX.1 Kontext | 2025 | editing: the tokens of a context image are appended to the image tokens, with time position 1 | — |
| FLUX.1 Krea [dev] | 2025 | the same architecture, trained for aesthetic photography | — |
| MMDiT | 2024 | double-stream blocks only, position table (Stable Diffusion 3) | [MMDiT](mmdit.md) |
| Qwen-Image | 2025 | 20B, 60 double-stream blocks, a frozen Qwen2.5-VL as text encoder | — |

## Lineage

- **Predecessors:** [MMDiT](mmdit.md) (the double-stream block, the shifted rectified flow, the
  16-channel latent), [Diffusion Transformer](diffusion-transformer.md) (adaLN on latent patches),
  [Latent diffusion](latent-diffusion.md) (the autoencoder), ViT-22B (parallel attention and MLP,
  QK-norm), RoPE, guidance distillation (Meng et al.), [CLIP](clip.md) and [T5](t5.md) (the text
  encoders).
- **Successors:** the variants of the family (Kontext, Fill, Canny, Depth, Krea).

## Strengths and weaknesses

### Strengths

- More depth per parameter than a pure MMDiT: only 19 of the 57 blocks carry two sets of weights.
- Embedded guidance halves the sampling cost of classifier-free guidance, and [schnell] needs at
  most four steps.
- One backbone serves text-to-image, editing and structural conditioning, with released weights for
  most variants.
- Rotary positions need no table of a maximum size, and the time axis takes further images.

### Weaknesses

- 11.9B parameters and 37.2 TMACs per step at 1024x1024, nine times SD3 Medium; the T5 encoder adds
  4.8B parameters.
- Training data, cost and an evaluation of the text-to-image models are not published.
- The weights of [dev] are gated and for non-commercial use; [pro] has no public weights.
- [dev] takes no negative prompt: the guidance is distilled into the network.

## SiNND

```sinnd
import std.nn

# --- the frozen text encoders: CLIP ViT-L/14 and T5-v1.1-XXL ---

layer ClipBlock(x: [N, T, D]; heads: int) -> (y: [N, T, D]) {
    """Pre-norm block with causal self-attention and an MLP of width `4D` with CLIP's quick GELU."""
    h = x + MultiHeadAttention(LayerNorm(x); heads, causal=true)
    y = h + MLP(LayerNorm(h), act=QuickGELU)
}

layer ClipTextEncoder(@dtype(:int64) tokens: [N, T]; dim: int, heads: int, layers: int,
                      vocab: int = 49408)
    -> (pooled: [N, dim]) {
    """
    The text tower of CLIP. Gives the normalized output at the end token, which has the largest id,
    without CLIP's projection.
    """
    param positions: [T, dim]
    h = Embedding(tokens, num=vocab; dim) .+ positions
    for i in 0:layers {
        h = ClipBlock(h; heads)
    }
    end_token = Expand(Reshape(ArgMax(tokens, axis=1), [N, 1, 1]), [N, 1, dim])
    pooled = Squeeze(GatherElements(LayerNorm(h), end_token, axis=1), axis=1)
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

layer AxialRotary(; text: int, rows: int, cols: int, axes: (int...))
    -> (cos_cache: [1, T, _], sin_cache: [1, T, _]) {
    """
    Angles of the rotary embedding for the sequence of `text` tokens and `rows * cols` patches.
    Every token has a position on three axes with `axes[i]` channels of a head each: (0, 0, 0) for
    the text, (0, row, column) for the patches.
    """
    let T = text + rows * cols
    row = Expand(Unsqueeze(arange(rows, step=1.0), axis=1), [rows, cols])
    col = Expand(Unsqueeze(arange(cols, step=1.0), axis=0), [rows, cols])
    y = Concat(zeros([1, text]), Rearrange(row, [H, W], [1, (H, W)]), axis=1)
    x = Concat(zeros([1, text]), Rearrange(col, [H, W], [1, (H, W)]), axis=1)
    (cos_0, sin_0) = RotaryCache(zeros([1, T]), dim=axes[0])
    (cos_y, sin_y) = RotaryCache(y, dim=axes[1])
    (cos_x, sin_x) = RotaryCache(x, dim=axes[2])
    cos_cache = Concat(cos_0, cos_y, cos_x, axis=-1)
    sin_cache = Concat(sin_0, sin_y, sin_x, axis=-1)
}

layer HeadNorm(x: [N, T, D]; heads: int) -> (y: [N, T, D]) {
    """RMSNorm of the queries or keys of every head, with one scale per channel of a head."""
    h = RMSNorm(Rearrange(x, [N, T, (heads, C)], [N, T, heads, C]), eps=1e-6)
    y = Rearrange(h, [N, T, heads, C], [N, T, (heads, C)])
}

layer QueryKeyValue(x: [N, T, D]; heads: int) -> (q: [N, T, D], k: [N, T, D], v: [N, T, D]) {
    """The projections of one stream, queries and keys normalized."""
    q = HeadNorm(Linear(x, out=D); heads)
    k = HeadNorm(Linear(x, out=D); heads)
    v = Linear(x, out=D)
}

layer RotaryAttention(q: [N, T, D], k: [N, T, D], v: [N, T, D], cos_cache: [N, T, R],
                      sin_cache: [N, T, R]; heads: int)
    -> (y: [N, T, D]) {
    """Attention with rotated queries and keys; neighbouring channels form the rotated pairs."""
    q = RotaryEmbedding(q, cos_cache, sin_cache; heads, interleaved=true)
    k = RotaryEmbedding(k, cos_cache, sin_cache; heads, interleaved=true)
    y = ScaledDotProductAttention(q, k, v; heads)
}

layer DoubleStreamBlock(x: [N, L, D], text: [N, S, D], c: [N, D], cos_cache: [N, T, R],
                        sin_cache: [N, T, R]; heads: int)
    -> (x: [N, L, D], text: [N, S, D]) {
    """
    The MM-DiT block: the image tokens `x` and the text tokens have their own adaptive layer norms,
    projections and MLPs; only the attention sees the concatenation of both. The condition `c`
    gives the shifts, scales and gates.
    """
    m = Modulation(c, dim=D, chunks=6)
    n = Modulation(c, dim=D, chunks=6)
    (qx, kx, vx) = QueryKeyValue(Modulate(LayerNorm(x, eps=1e-6, affine=false), m[:, 0], m[:, 1]);
                                 heads)
    (qt, kt, vt) = QueryKeyValue(Modulate(LayerNorm(text, eps=1e-6, affine=false),
                                          n[:, 0], n[:, 1]); heads)
    a = RotaryAttention(Concat(qt, qx, axis=1), Concat(kt, kx, axis=1), Concat(vt, vx, axis=1),
                        cos_cache, sin_cache; heads)
    (at, ax) = Split(a, (S, L), axis=1)
    x = x + m[:, 2:3] .* Linear(ax, out=D)
    h = Modulate(LayerNorm(x, eps=1e-6, affine=false), m[:, 3], m[:, 4])
    x = x + m[:, 5:6] .* MLP(h, act=GELU(; approximate=:tanh))
    text = text + n[:, 2:3] .* Linear(at, out=D)
    h = Modulate(LayerNorm(text, eps=1e-6, affine=false), n[:, 3], n[:, 4])
    text = text + n[:, 5:6] .* MLP(h, act=GELU(; approximate=:tanh))
}

layer SingleStreamBlock(x: [N, T, D], c: [N, D], cos_cache: [N, T, R], sin_cache: [N, T, R];
                        heads: int)
    -> (y: [N, T, D]) {
    """
    Text and image tokens in one sequence with shared weights: the attention and the MLP read the
    same modulated input, and one projection maps their concatenated outputs back.
    """
    m = Modulation(c, dim=D, chunks=3)
    h = Modulate(LayerNorm(x, eps=1e-6, affine=false), m[:, 0], m[:, 1])
    (q, k, v) = QueryKeyValue(h; heads)
    a = RotaryAttention(q, k, v, cos_cache, sin_cache; heads)
    f = GELU(Linear(h, out=4D), approximate=:tanh)
    y = x + m[:, 2:3] .* Linear(Concat(a, f, axis=-1), out=D)
}

layer Embedder(x: [N, C]; dim: int) -> (y: [N, dim]) {
    """Two linear layers with a SiLU: one part of the condition."""
    y = Linear(SiLU(Linear(x, out=dim)), out=dim)
}

model FluxTransformer(x: [N, 16, Hz, Wz], t: [N], guidance: [N], context: [N, S, 4096],
                      pooled: [N, 768];
                      dim: int = 3072, heads: int = 24, double_blocks: int = 19,
                      single_blocks: int = 38, axes: (int...) = (16, 56, 56))
    -> (v: [N, 16, Hz, Wz]) {
    """
    The denoiser of FLUX.1 [dev]: predicts the velocity `noise - image` in the latents `x` at the
    times `t` (0 for the image, 1 for the noise) from the T5 states `context` and the pooled CLIP
    state. `guidance` is the scale of the classifier-free guidance that the network imitates.
    """
    let P = 2
    let Q = 2
    h = Linear(Rearrange(x, [N, C, (H, P), (W, Q)], [N, (H, W), (C, P, Q)]), out=dim)
    c = Embedder(TimestepEmbedding(1000.0 * t, dim=256); dim)
    c = c + Embedder(TimestepEmbedding(1000.0 * guidance, dim=256); dim)
    c = c + Embedder(pooled; dim)
    text = Linear(context, out=dim)
    let T = S + H * W
    let R = sum(axes) / 2
    (cos_cache, sin_cache) = AxialRotary(text=S, rows=H, cols=W; axes)
    cos_cache = Expand(cos_cache, [N, T, R])
    sin_cache = Expand(sin_cache, [N, T, R])
    for i in 0:double_blocks {
        (h, text) = DoubleStreamBlock(h, text, c, cos_cache, sin_cache; heads)
    }
    h = Concat(text, h, axis=1)
    for i in 0:single_blocks {
        h = SingleStreamBlock(h, c, cos_cache, sin_cache; heads)
    }
    m = Modulation(c, chunks=2; dim)
    h = Modulate(LayerNorm(h[:, S:T], eps=1e-6, affine=false), m[:, 0], m[:, 1])
    v = Rearrange(Linear(h, out=C * P * Q), [N, (H, W), (C, P, Q)], [N, C, (H, P), (W, Q)])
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

model Flux(noise: [N, 16, Hz, Wz], @dtype(:int64) clip: [N, length], @dtype(:int64) t5: [N, S];
           length: int = 77, steps: int = 50, guidance: float = 3.5, dim: int = 3072,
           heads: int = 24, double_blocks: int = 19, single_blocks: int = 38,
           axes: (int...) = (16, 56, 56), clip_heads: int = 12, clip_layers: int = 12,
           t5_heads: int = 64, t5_ffn: int = 10240, t5_layers: int = 24, decoder_ch: int = 128,
           multipliers: (int...) = (1, 2, 4, 4), scale: float = 0.3611, offset: float = 0.1159)
    -> (image: [N, 3, 8Hz, 8Wz]) {
    """
    FLUX.1 [dev]: draws images in [0, 1] from Gaussian noise (128x128 for 1024x1024 pixels) and the
    tokens of the prompts for both text encoders (512 for T5). `steps` Euler steps follow the velocity
    from the noise to the image, one evaluation of the network each. The larger the image, the
    more steps are spent near the noise: the log of the shift grows linearly from 0.5 at 256 patches
    to 1.15 at 4096.
    """
    pooled = ClipTextEncoder(clip, dim=768, heads=clip_heads, layers=clip_layers)
    context = T5Encoder(t5, dim=4096, heads=t5_heads, ffn=t5_ffn, layers=t5_layers)
    let patches = (Hz / 2) * (Wz / 2)
    shift = exp(0.5 + (1.15 - 0.5) / (4096 - 256) * (patches * ones([1]) - 256.0))
    let times = for i in 0:steps + 1 {
        yield 1.0 - 1.0 * i / steps
    }
    s = const(times)
    s = shift .* s ./ (1.0 + (shift - 1.0) .* s)
    let predict = FluxTransformer(; dim, heads, double_blocks, single_blocks, axes)
    z = noise
    scan (t, t_next) in (s[0:steps], s[1:steps + 1]) {
        v = predict(z, Expand(t, [N]), Expand(full([1], guidance), [N]), context, pooled)
        z = z + (t_next - t) .* v
    }
    image = Decoder(z / scale + offset, ch=decoder_ch; multipliers)
    image = min(max(0.5 * image + 0.5, 0.0), 1.0)
}
```

- **Fidelity:** faithful: `Flux` is the inference path of the official code for FLUX.1 [dev] with
  16,836,324,931 parameters: 11,901,408,320 in the denoiser `FluxTransformer` (as the released
  model), 4,885,371,136 in the text encoders and 49,545,475 in the decoder. The released weights are
  gated, so the check uses random weights at a reduced size: `FluxTransformer` with 2 double-stream
  and 3 single-stream blocks matches `FluxTransformer2DModel` of `diffusers` within 9.2e-5 (outputs
  up to 5.9) at two image sizes, and `Flux` with 4 steps gives the images of a transcription of the
  official sampler around the reference networks (`transformers`, `diffusers`) within 2.4e-5.
- **Sampler:** `steps + 1` times from 1 to 0 in equal distances, shifted with the number of patches
  of the image, which the exported model computes from the size of `noise`. The latent is divided by
  0.3611 and shifted by 0.1159 before decoding.
- **Variant [schnell]:** no `guidance` embedding, no shift, 4 steps and 256 T5 tokens.
- **Left out:** the tokenizers, the encoder of the autoencoder and the filters of the official
  script. The official code computes queries, keys, values and the hidden layer of the single-stream
  MLP with one projection. The padding of T5 (0) is not masked, as in the official code; the padding
  of CLIP is the end token.
- **Std ops:** `MultiHeadAttention`, `LayerNorm`, `MLP`, `QuickGELU`, `Embedding`, `Expand`,
  `Reshape`, `ArgMax`, `Squeeze`, `GatherElements`, `RMSNorm`, `Linear`,
  `ScaledDotProductAttention`, `GatedMLP`, `GELU`, `RelativePositionBias`, `Unsqueeze`, `arange`,
  `Concat`, `zeros`, `Rearrange`, `RotaryCache`, `RotaryEmbedding`, `Modulation`, `Modulate`,
  `Split`, `SiLU`, `TimestepEmbedding`, `Conv`, `GroupNorm`, `Resize`, `exp`, `ones`, `const`,
  `full`, `min`, `max`.
- **Local layers:** `ClipBlock`, `ClipTextEncoder`, `T5Block`, `T5Encoder`, `AxialRotary`,
  `HeadNorm`, `QueryKeyValue`, `RotaryAttention`, `DoubleStreamBlock`, `SingleStreamBlock`,
  `Embedder`, `ResidualBlock`, `AttentionBlock`, `Upsample`, `Decoder`.
- **ONNX:** both models export with `sinnd-onnx`; the weights need `--external-data` (47.6 GB for
  `FluxTransformer`, 67.3 GB for `Flux` as 32-bit floats). The sampling steps are one `Scan` whose
  body holds the denoiser (4357 nodes as a model of its own).

## References

- **Paper:** Black Forest Labs, "Announcing Black Forest Labs", 2024 (no paper about the
  text-to-image models), <https://bfl.ai/announcements/24-08-01-bfl>
- **Architecture:** section 2 of Black Forest Labs, "FLUX.1 Kontext: Flow Matching for In-Context
  Image Generation and Editing in Latent Space", 2025, <https://arxiv.org/abs/2506.15742>
- **Code:** <https://github.com/black-forest-labs/flux> (Apache-2.0)
- **Reference implementation:** `FluxTransformer2DModel` and `FluxPipeline` of
  <https://github.com/huggingface/diffusers>; weights (gated)
  <https://huggingface.co/black-forest-labs/FLUX.1-dev> and
  <https://huggingface.co/black-forest-labs/FLUX.1-schnell>
- **Further reading:** Patrick Esser et al., "Scaling Rectified Flow Transformers for
  High-Resolution Image Synthesis", ICML 2024, <https://arxiv.org/abs/2403.03206>; Mostafa Dehghani
  et al., "Scaling Vision Transformers to 22 Billion Parameters", ICML 2023,
  <https://arxiv.org/abs/2302.05442>; Chenlin Meng et al., "On Distillation of Guided Diffusion
  Models", CVPR 2023, <https://arxiv.org/abs/2210.03142>; Chenfei Wu et al., "Qwen-Image Technical
  Report", 2025, <https://arxiv.org/abs/2508.02324>
