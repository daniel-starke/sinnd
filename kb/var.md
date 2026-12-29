---
name: Visual Autoregressive modeling
aliases: [VAR, next-scale prediction]
authors: [Keyu Tian, Yi Jiang, Zehuan Yuan, Bingyue Peng, Liwei Wang]
organization: [Peking University, ByteDance]
published: 2024-04-03
venue: NeurIPS 2024
field: generative/image
tags: [autoregressive, transformer, vector-quantization, residual-quantization, next-scale, adaln, qk-norm, class-conditional, scaling-laws, two-stage]
parameters:
  VAR-d16: 310M
  VAR-d20: 600M
  VAR-d24: 1.0B
  VAR-d30: 2.0B
  Tokenizer f=16: 109M
compute:
  VAR-d16 with guidance: 497 GMACs @ 256²
license: MIT
sinnd: faithful
---

# Visual Autoregressive modeling

VAR replaces the raster-scan next-token prediction of image autoregression with *next-scale
prediction*: a multi-scale VQ tokenizer gives `K` token maps of growing resolution, and a GPT-2-like
transformer generates one whole map per pass, conditioned on all maps before it. With an FID of 1.73
on ImageNet 256x256 in ten passes it was the first autoregressive model to beat diffusion
transformers, and its loss follows a power law in the model size like that of language models.

## Purpose and applications

Autoregressive image models such as VQGAN lagged behind diffusion models. Flattening a 2D grid into
raster order destroys spatial locality, and every token is generated sequentially (`n²` passes and
`O(n⁶)` work for an `n x n` latent). VAR keeps the locality and reduces the work: the tokens of one
scale are generated in parallel, so an image needs `O(log n)` passes and `O(n⁴)` work, and models
that grow in depth, width and heads together follow a clean scaling law.

The family is used for class-conditional ImageNet generation, for zero-shot in-painting,
out-painting and editing with the same class-conditional model, for text-to-image and video
generation through its bitwise successors (Infinity, InfinityStar), and as the token order of hybrid
autoregressive-diffusion models such as HART.

## Key innovations

- **Next-scale prediction**: the sequence is the pyramid of token maps `r_1 ... r_K`, and the model
  predicts map `r_k` from the maps before it, all positions of a scale at once:
  `p(r_1, ..., r_K) = ∏_k p(r_k | r_1, ..., r_k-1)`. No map is flattened into a causal order, and
  the model works coarse to fine, as humans perceive or draw an image.
- **Multi-scale residual quantization**: the VQGAN encoder gives one feature map `f`; for each scale
  the residual is averaged down to the grid of the scale, quantized against a shared codebook of
  4096 codes, looked up, upsampled to 16x16 and passed through a convolution `φ_k`, whose output is
  subtracted from the residual. Decoding sums up the `K` refined code maps; the convolutions add
  only 0.03M parameters.
- **Scaling laws for image generation**: with width `64 d`, `d` heads and drop path rate
  `0.1 d / 24` for the depth `d`, a model has about `73,728 d³` parameters; over 12 models from
  18.5M to 2.0B the test loss and the token error rate follow power laws in the parameters and in
  the training compute (correlation near −0.998).

## Architecture

Reference variant: VAR-d16 on ImageNet 256x256 with ten scales of 1, 2, 3, 4, 5, 6, 8, 10, 13 and 16
tokens per side, depth 16, width 1024 and 16 heads. The tokenizer is a VQGAN with 16x downsampling
(base width 160, 32-dim codes) whose quantizer turns an image into the ten token maps, 680 codes in
total; the ten scales share four refinement convolutions.

The transformer sees the pyramid as one sequence. The input of the 1x1 scale is the class embedding;
the input of every later scale is the sum of the refined code maps so far, averaged down to the grid
of that scale and projected to the model width. Learned position and scale embeddings are added. The
blocks have the layout of GPT-2 with adaptive layer norms: a linear layer turns the class embedding
into the scale, shift and gate of both branches. Queries and keys are normalized to unit length and
the scores multiplied by a learned factor per head (at most 100), which stabilizes the training.

A token attends to its own scale and all earlier ones, never to later ones. One pass predicts all
codes of one scale; sampling caches the keys and values of the earlier scales. Classifier-free
guidance runs a second batch without the label, with a weight that grows linearly from zero at the
first scale to its full value at the last one.

| Stage | Operation | Output shape |
|---|---|---|
| Input | ImageNet class label | `[N]` |
| Start | Class + position + scale embedding | `[N, 1, 1024]` |
| Pass `k` | 16 adaLN blocks, adaptive layer norm and linear head | logits `[N, p_k², 4096]` |
| Sampling | Guidance, top-k and nucleus filter, codebook lookup | `[N, 32, p_k, p_k]` |
| Refinement | Bicubic upsampling, `φ_k`, added to the feature map | `[N, 32, 16, 16]` |
| Next input | Area average on the next grid, projection, embeddings | `[N, p_k+1², 1024]` |
| Decoder | 17 residual blocks, 4 attention blocks, 4 upsamplings | `[N, 3, 256, 256]` |

Training runs with teacher forcing over all 680 positions at once under a block-wise causal mask.

## Features

- Class-conditional ImageNet generation at 256x256 (`d16` to `d30`) and 512x512 (`d36-s`).
- Ten transformer passes per image at 256x256; the 2B model is about 20 times faster than the VQGAN
  baseline with 256 passes and 45 times faster than DiT-XL/2 with 250 steps.
- One codebook of 4096 codes for all scales.
- Sampling with top-k, nucleus filter and classifier-free guidance: the released code is evaluated
  with guidance 1.5, top-k 900 and top-p 0.96; a stronger guidance (4 to 5) gives better looking and
  less diverse images.
- Zero-shot in-painting, out-painting and editing by teacher forcing the known scales and generating
  the rest, from the same class-conditional checkpoint.
- Released weights for `d16`, `d20`, `d24`, `d30` (256x256), `d36` (512x512) and the tokenizer
  (MIT).

## Compute and data

- **Training data:** the transformer on ImageNet-1k, the tokenizer on OpenImages with the VQGAN
  compound loss.
- **Training cost:** 200 to 350 epochs depending on the size, up to 305 billion tokens; batch size
  768 to 1024, AdamW with a learning rate of 1e-4 per 256 images.
- **Results:** ImageNet 256x256 FID / IS in the paper: `d16` 3.30 / 274.4, `d20` 2.57 / 302.6, `d24`
  2.09 / 312.9, `d30` 1.92 / 323.1, `d30` with rejection sampling 1.73 / 350.2 (the validation set
  scores 1.78 / 236.9); the released checkpoints reach 3.55, 2.95, 2.33, 1.97 and 1.80. ImageNet
  512x512: `d36-s` 2.63 / 303.2.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| VAR-d20 / d24 / d30 | 2024 | Depths 20, 24 and 30 with width `64 d` and `d` heads | — |
| VAR-d36-s | 2024 | 512x512 synthesis with one adaptive layer norm projection shared by all blocks (about `49,152 d³` parameters) | — |
| HART | 2024 | Text-to-image at 1024x1024; discrete tokens as in VAR plus continuous residual tokens from a small diffusion module (37M) | — |
| Infinity | 2024 | Text-to-image at 1024x1024; predicts bits instead of code indices, which scales the vocabulary | — |
| MaskGIT | 2022 | Parallel decoding of one token map in the order of confidence, no pyramid | [MaskGIT](maskgit.md) |
| RQ-Transformer | 2022 | Several residual codes per position, predicted by a second transformer, raster order | — |

## Lineage

- **Predecessors:** [VQGAN](vqgan.md) (the tokenizer architecture and the autoregressive baseline),
  [MaskGIT](maskgit.md) (parallel prediction of image tokens), RQ-Transformer (residual
  quantization), GPT-2 (the transformer block).
- **Successors:** HART, Infinity (text-to-image), InfinityStar (text-to-video).

## Strengths and weaknesses

### Strengths

- Ten sequential passes instead of 256, and `O(n⁴)` instead of `O(n⁶)` work.
- The 2B model beats DiT-XL/2 (FID 2.27), L-DiT-3B (2.10) and L-DiT-7B (2.28), with 45 times less
  inference time than DiT-XL/2 and a quarter of its training epochs.
- Predictable scaling from 18.5M to 2.0B parameters.
- The same checkpoint does zero-shot in-painting, out-painting and editing, because scales are token
  maps and can be teacher-forced.
- A plain GPT-2 transformer with adaptive layer norms, without RoPE, SwiGLU or RMSNorm.

### Weaknesses

- Depends on a multi-scale tokenizer trained for its scale schedule, and quality is bounded by its
  4096 codes.
- The sequence is longer than the final token map (680 tokens for 256), and the last scales, whose
  tokens attend to all others, dominate the compute.
- Sample quality depends on top-k, top-p and guidance.
- The model of the paper is class-conditional only; text-to-image came with the successors.

## SiNND

```sinnd
import std.nn

# --- the convolutional autoencoder (VQGAN with 16x downsampling) ---

layer ResidualBlock(x: [N, C, H, W]; out: int = C) -> (y: [N, out, H, W]) {
    """GroupNorm, Swish, 3x3 convolution twice, plus the input (1x1 convolution if `C != out`)."""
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
    qkv = Conv(GroupNorm(x, groups=32, eps=1e-6), out=3 * C, kernel=1)
    (q, k, v) = Split(Rearrange(qkv, [N, C3, H, W], [N, (H, W), C3]), (C, C, C), axis=-1)
    a = Rearrange(ScaledDotProductAttention(q, k, v), [N, (H, W), C], [N, C, H, W])
    y = x + Conv(a, out=C, kernel=1)
}

layer Encoder(x: [N, 3, H, W]; ch: int, z_channels: int) -> (z: [N, z_channels, H / 16, W / 16]) {
    """
    Two residual blocks per level (widths 1, 1, 2, 2 and 4 times `ch`), strided 3x3 convolutions
    between the levels, attention after each block of the last level and in the middle block;
    GroupNorm, Swish and two 3x3 convolutions.
    """
    h = Conv(x, out=ch, kernel=3, pad=:same)
    for multiplier in (1, 1, 2, 2) {
        h = ResidualBlock(ResidualBlock(h, out=multiplier * ch))
        h = Conv(Pad(h, pads=(0, 0, 0, 0, 0, 0, 1, 1)), out=multiplier * ch, kernel=3, stride=2)
    }
    for i in 0:2 {
        h = AttentionBlock(ResidualBlock(h, out=4 * ch))
    }
    h = ResidualBlock(AttentionBlock(ResidualBlock(h)))
    z = Conv(SiLU(GroupNorm(h, groups=32, eps=1e-6)), out=z_channels, kernel=3, pad=:same)
    z = Conv(z, out=z_channels, kernel=3, pad=:same)
}

layer Decoder(z: [N, Cz, H, W]; ch: int) -> (x: [N, 3, 16H, 16W]) {
    """
    The mirror of the encoder with three residual blocks per level and nearest-neighbor
    upsampling; the image is clipped to [-1, 1] and mapped to [0, 1].
    """
    h = Conv(Conv(z, out=Cz, kernel=3, pad=:same), out=4 * ch, kernel=3, pad=:same)
    h = ResidualBlock(AttentionBlock(ResidualBlock(h)))
    for i in 0:3 {
        h = AttentionBlock(ResidualBlock(h))
    }
    for (above, multiplier) in ((4, 2), (2, 2), (2, 1), (1, 1)) {
        h = Conv(Resize(h, scale=(2, 2)), out=above * ch, kernel=3, pad=:same)
        for i in 0:3 {
            h = ResidualBlock(h, out=multiplier * ch)
        }
    }
    h = Conv(SiLU(GroupNorm(h, groups=32, eps=1e-6)), out=3, kernel=3, pad=:same)
    x = 0.5 * (min(max(h, -1.0), 1.0) + 1.0)
}

# --- the multi-scale residual quantizer ---

layer Refine(x: [N, C, H, W]) -> (y: [N, C, H, W]) {
    """Mean of the upsampled code vectors and their 3x3 convolution (the paper's `φ_k`)."""
    y = 0.5 * x + 0.5 * Conv(x, out=C, kernel=3, pad=:same)
}

layer AreaResize(x: [N, C, S, S]; size: int) -> (y: [N, C, size, size]) {
    """Mean over the input cells that every output cell touches (PyTorch's `area` mode)."""
    let weights = for i in 0:size {
        let first = i * S ÷ size
        let stop = ((i + 1) * S + size - 1) ÷ size
        let row = for j in 0:S {
            yield ifelse(j >= first && j < stop, 1.0 / (stop - first), 0.0)
        }
        yield row
    }
    w = const(weights)
    y = ((x * w')' * w')'
}

model VARTokenizer(x: [N, 3, 16patches[len(patches) - 1], 16patches[len(patches) - 1]];
                   patches: (int...) = (1, 2, 3, 4, 5, 6, 8, 10, 13, 16),
                   phi: (int...) = (0, 0, 1, 1, 1, 2, 2, 3, 3, 3), codebook: int = 4096,
                   z_channels: int = 32, ch: int = 160)
    -> (reconstruction: [N, 3, H, H], codes: [N, T]) {
    """
    Multi-scale tokenizer: encodes an image in [-1, 1] and quantizes the feature map scale by
    scale (`patches`, 1x1 to 16x16). Every scale picks the nearest codes of the shared codebook for
    the area-averaged residual and subtracts their refined upsampling; `phi` assigns one of four
    refinement convolutions to each scale. Returns the 680 codes, coarse to fine, and the image.
    """
    let side = patches[len(patches) - 1]
    let H = 16side
    let areas = for p in patches { yield p * p }
    let T = sum(areas)
    param embed: [codebook, z_channels]
    let refine = (Refine(;), Refine(;), Refine(;), Refine(;))
    residual = Encoder(x; ch, z_channels)
    features = zeros([N, z_channels, side, side])
    maps = for i in 0:len(patches) {
        z = Rearrange(AreaResize(residual, size=patches[i]), [N, C, P, Q], [N, (P, Q), C])
        distance = Sum(z .* z, axes=-1, keepdims=true) .+ Sum(embed .* embed, axes=-1) .-
            2.0 * (z * embed')
        ids = ArgMin(distance, axis=-1)
        z = Reshape(Gather(embed, ids)', [N, z_channels, patches[i], patches[i]])
        update = refine[phi[i]](Resize(z, size=(side, side), mode=:cubic))
        features = features + update
        residual = residual - update
        yield ids
    }
    codes = Concat(maps..., axis=1)
    reconstruction = Decoder(features; ch)
}

# --- the transformer that predicts the next scale ---

layer VARBlock(x: [N, L, D], condition: [N, D], mask: [L, L]; heads: int, hidden: int)
    -> (y: [N, L, D]) {
    """
    Self-attention and a GELU MLP, each with an adaptive layer norm (scale, shift and gate from
    the class embedding). Queries and keys are normalized to unit length per head and scaled by a
    learned factor of at most 100 instead of `1 / √d`.
    """
    let d = D / heads
    param q_bias: [D]
    param v_bias: [D]
    param log_scale: [heads, 1]
    m = Modulation(condition, dim=D, chunks=6)
    h = Modulate(LayerNorm(x, eps=1e-6, affine=false), m[:, 4], m[:, 2])
    qkv = Linear(h, out=3 * D, use_bias=false) .+ Concat(q_bias, zeros([D]), v_bias, axis=0)
    (q, k, v) = Split(qkv, (D, D, D), axis=-1)
    q = L2Normalize(Rearrange(q, [N, L, (heads, d)], [N, L, heads, d]))
    k = L2Normalize(Rearrange(k, [N, L, (heads, d)], [N, L, heads, d]))
    q = q .* exp(min(log_scale, log(100.0)))
    h = ScaledDotProductAttention(Rearrange(q, [N, L, heads, d], [N, L, (heads, d)]),
                                  Rearrange(k, [N, L, heads, d], [N, L, (heads, d)]), v,
                                  mask=mask; heads, scale=1.0)
    x = x + m[:, 0:1] .* Linear(h, out=D)
    h = Modulate(LayerNorm(x, eps=1e-6, affine=false), m[:, 5], m[:, 3])
    y = x + m[:, 1:2] .* Linear(GELU(Linear(h, out=hidden), approximate=:tanh), out=D)
}

layer VARTransformer(x: [N, L, D], condition: [N, D]; patches: (int...), layers: int, heads: int,
                     hidden: int, codebook: int)
    -> (logits: [N, L, codebook]) {
    """
    The blocks with a block-wise causal mask, by which every token sees its own scale and all
    earlier ones, and the head with an adaptive layer norm. Sampling with cached keys and values
    gives the same result without the mask.
    """
    let areas = for p in patches { yield p * p }
    let ends = for i in 0:len(patches) { yield sum(areas[0:i + 1]) }
    position = Unsqueeze(arange(L, step=1.0), axis=1)
    scale_index = Sum(Where(GreaterEqual(position, const(ends)), 1.0, 0.0), axes=1, keepdims=true)
    mask = Where(LessEqual(scale_index', scale_index), 0.0, -inf)
    for i in 0:layers {
        x = VARBlock(x, condition, mask; heads, hidden)
    }
    m = Modulation(condition, dim=D, chunks=2)
    h = Modulate(LayerNorm(x, eps=1e-6, affine=false), m[:, 1], m[:, 0])
    logits = Linear(h, out=codebook)
}

# --- class-conditional generation by next-scale prediction ---

layer SampleCodes(logits: [N, T, V]; top_k: int, top_p: float) -> (codes: [N, T]) {
    """
    Draws a code per token from the `top_k` most likely ones, restricted to the smallest set with
    a probability of more than `top_p`, by adding Gumbel noise to the logits.
    """
    (values, indices) = TopK(logits, k=top_k)
    tail = CumSum(Softmax(values), axis=-1, reverse=true)
    noise = -log(-log(random_uniform_like(values, low=1.2e-38)))
    choice = ArgMax(Where(Greater(tail, 1.0 - top_p), values, -inf) + noise, axis=-1)
    codes = Squeeze(GatherElements(indices, Unsqueeze(choice, axis=-1), axis=-1), axis=-1)
}

model VAR(@dtype(:int64) label: [N];
          patches: (int...) = (1, 2, 3, 4, 5, 6, 8, 10, 13, 16),
          phi: (int...) = (0, 0, 1, 1, 1, 2, 2, 3, 3, 3), dim: int = 1024, layers: int = 16,
          heads: int = 16, hidden: int = 4096, classes: int = 1000, codebook: int = 4096,
          z_channels: int = 32, ch: int = 160, guidance: float = 1.5, top_k: int = 900,
          top_p: float = 0.96)
    -> (image: [N, 3, 16patches[len(patches) - 1], 16patches[len(patches) - 1]]) {
    """
    VAR-d16 for ImageNet at 256x256. Every pass predicts all codes of one scale at once from the
    class embedding and the features of the earlier scales; the refined code vectors are summed up
    to the feature map, whose area average on the next grid is the input of the next pass. The
    second half of the batch runs without the label for classifier-free guidance, whose weight
    grows linearly with the scale.
    """
    let scales = len(patches)
    let side = patches[scales - 1]
    let areas = for p in patches { yield p * p }
    param class_table: [classes + 1, dim]
    param start_position: [areas[0], dim]
    param positions: [sum(areas), dim]
    param scale_table: [scales, dim]
    param embed: [codebook, z_channels]
    let predict = VARTransformer(; patches, layers, heads, hidden, codebook)
    let project = Linear(; out=dim)
    let refine = (Refine(;), Refine(;), Refine(;), Refine(;))
    no_label = Expand(arange(classes + 1, start=classes), [N])
    condition = Gather(class_table, Concat(label, no_label, axis=0))
    x = Unsqueeze(condition, axis=1) .+ start_position .+ positions[0:areas[0]] .+ scale_table[0]
    features = zeros([N, z_channels, side, side])
    for i in 0:scales {
        let p = patches[i]
        let start = sum(areas[0:i])
        let weight = guidance * i / (scales - 1)
        logits = predict(x, condition)[:, start:start + areas[i]]
        logits = (1.0 + weight) * logits[0:N] - weight * logits[N:2N]
        codes = SampleCodes(logits; top_k, top_p)
        z = Reshape(Gather(embed, codes)', [N, z_channels, p, p])
        features = features + refine[phi[i]](Resize(z, size=(side, side), mode=:cubic))
        if i < scales - 1 {
            let next = start + areas[i]
            h = Rearrange(AreaResize(features, size=patches[i + 1]), [N, C, P, Q], [N, (P, Q), C])
            h = project(h) .+ positions[next:next + areas[i + 1]] .+ scale_table[i + 1]
            x = Concat(x, Concat(h, h, axis=0), axis=1)
        }
    }
    image = Decoder(features; ch)
}
```

- **Fidelity:** faithful: `VAR` is the released VAR-d16 with the complete sampling loop
  (`autoregressive_infer_cfg`), 375,114,755 parameters: 310,283,520 in the transformer (the
  checkpoint without its buffers) and 64,831,235 in the codebook, the refinement convolutions and
  the decoder. `VARTokenizer` is the whole tokenizer, 108,948,355 parameters. With the released
  weights the export gives the same 680 codes as an own torch transcription of the official modules
  for two 256x256 patterns, and the same reconstructions within 5.1e-6. For two labels, sampled with
  the same random numbers, the logits of all ten scales match a transcription with cached keys and
  values within 1e-4 and the images for the same codes within 1.4e-5; 2 of 1,360 codes were drawn
  differently, where nearly equal logits swap places.
- **Sampling:** the defaults are those of the official evaluation (guidance 1.5, top-k 900, top-p
  0.96). The block recomputes the earlier scales in every pass under the block-wise causal mask of
  the training, which gives the same values as the cache of the official code. A draw from the
  filtered distribution is written as the maximum of the logits plus Gumbel noise.
- **Left out:** the `more_smooth` option of the demo, the training losses, and the shared adaptive
  layer norm of the 512x512 model. Compute counted with `FlopCounterMode` on the transcription (with
  cache, for the batch of two that guidance needs), of which the decoder takes 197 GMACs.
- **Std ops:** `Conv`, `SiLU`, `GroupNorm`, `Split`, `Rearrange`, `ScaledDotProductAttention`,
  `Pad`, `Resize`, `min`, `max`, `const`, `zeros`, `Sum`, `ArgMin`, `Reshape`, `Gather`, `Concat`,
  `Modulation`, `Modulate`, `LayerNorm`, `Linear`, `L2Normalize`, `exp`, `log`, `GELU`, `Unsqueeze`,
  `arange`, `Where`, `GreaterEqual`, `LessEqual`, `TopK`, `CumSum`, `Softmax`,
  `random_uniform_like`, `ArgMax`, `Greater`, `Squeeze`, `GatherElements`, `Expand`.
- **Local layers:** `ResidualBlock`, `AttentionBlock`, `Encoder`, `Decoder`, `Refine`, `AreaResize`,
  `VARBlock`, `VARTransformer`, `SampleCodes`.
- **ONNX:** both models export with `sinnd-onnx` (718 and 12,838 nodes; the ten passes are unrolled
  and share their weights). onnxruntime has no kernel for the opset 22 version of
  `RandomUniformLike`, so `VAR` runs there with `--opset 21` or lower.

## References

- **Paper:** Keyu Tian, Yi Jiang, Zehuan Yuan, Bingyue Peng, Liwei Wang, "Visual Autoregressive
  Modeling: Scalable Image Generation via Next-Scale Prediction", NeurIPS 2024,
  <https://arxiv.org/abs/2404.02905>
- **Code:** <https://github.com/FoundationVision/VAR> (MIT)
- **Reference implementation:** `VAR`
  <https://github.com/FoundationVision/VAR/blob/main/models/var.py>, `VectorQuantizer2`
  <https://github.com/FoundationVision/VAR/blob/main/models/quant.py>; weights
  <https://huggingface.co/FoundationVision/var>
- **Further reading:** Haotian Tang et al., "HART: Efficient Visual Generation with Hybrid
  Autoregressive Transformer", 2024, <https://arxiv.org/abs/2410.10812>; Jian Han et al., "Infinity:
  Scaling Bitwise AutoRegressive Modeling for High-Resolution Image Synthesis", 2024,
  <https://arxiv.org/abs/2412.04431>; Doyup Lee et al., "Autoregressive Image Generation using
  Residual Quantization", 2022, <https://arxiv.org/abs/2203.01941>
