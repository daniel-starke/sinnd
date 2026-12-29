---
name: ControlNet
aliases: [ControlNet 1.0, ControlNet 1.1]
authors: [Lvmin Zhang, Anyi Rao, Maneesh Agrawala]
organization: [Stanford University]
published: 2023-02-10
venue: ICCV 2023
field: generative/image
fields: [multimodal]
tags: [diffusion, latent-space, adapter, zero-convolution, spatial-conditioning, fine-tuning, stable-diffusion, u-net, edges, depth, pose]
parameters:
  ControlNet (Stable Diffusion 1.5): 361M
  Stable Diffusion 1.5 U-Net with ControlNet: 1.22B
compute:
  U-Net with ControlNet: 543 GMACs @ 64² latent (512² pixels)
  U-Net alone: 402 GMACs @ 64² latent (512² pixels)
license: Apache-2.0 (code), CreativeML Open RAIL-M (weights)
sinnd: faithful
---

# ControlNet

ControlNet adds a spatial condition, such as edges, depth, a human pose or a segmentation map, to a
pretrained text-to-image diffusion model. It trains a copy of the encoder of the U-Net that is
connected to the frozen model through zero-initialized convolutions, so the base model stays intact
and the condition can be learned from small datasets.

## Purpose and applications

A text prompt can say *what* to draw but hardly *where*: layouts, poses, shapes and forms are
difficult to express in words, and users try many prompts until an image fits. The datasets for such
conditions are often small (about 100,000 samples), and fine-tuning a large model on them directly
may cause overfitting and catastrophic forgetting.

ControlNet treats control as an architecture problem: the production-ready model stays locked, and a
trainable copy of its encoder learns the new condition. It is used wherever an image must follow a
given structure: images from edges, lines or sketches, from depth or normal maps, from human poses
and from segmentation maps. The released models are for Stable Diffusion; the same recipe has been
applied to later models.

## Key innovations

- **Trainable copy next to a locked model**: the 12 encoder blocks and the middle block of the U-Net
  are cloned. The locked copy preserves the model trained with billions of images, and the trainable
  copy reuses its weights as a strong backbone for the condition.
- **Zero convolutions**: every connection between the copy and the locked model is a 1x1 convolution
  whose weight and bias start at zero. The first training step thus sees exactly the pretrained
  model, and no harmful noise reaches its features. Replaced by convolutions with Gaussian weights,
  the quality drops to about that of a small network trained from scratch.
- **Sudden convergence**: since the zero convolutions add no noise, the model predicts high-quality
  images during the whole training. It does not learn the condition gradually but succeeds abruptly,
  usually in less than 10,000 steps.

## Architecture

Reference variant: ControlNet for Stable Diffusion 1.5 at 512x512. A small network brings the
control image (3 channels) to 320 channels at 64x64, which are added to the output of the copy's
first convolution. The copy then runs the encoder of the U-Net (two residual blocks with spatial
transformers per level at 320, 640 and 1280 channels, two residual blocks at the lowest level) and
the middle block on the same latent, time and prompt as the locked model. Its 12 skip outputs and
its middle output pass through 13 zero convolutions and are added to the skip connections and to the
middle output of the locked U-Net, whose decoder is unchanged.

| Stage | Operation | Output shape |
|---|---|---|
| Input | latent, step, states of the prompt, control image | `[N, 4, 64, 64]`, `[N]`, `[N, 77, 768]`, `[N, 3, 512, 512]` |
| Control encoder | eight 3x3 convolutions, three with stride 2, SiLU | `[N, 320, 64, 64]` |
| Trainable copy | first convolution plus control, 11 encoder blocks, middle block | 12 skips, `[N, 1280, 8, 8]` |
| Zero convolutions | 13 1x1 convolutions, zero-initialized | the shapes of the skips and the middle |
| Locked encoder | the same blocks with the original weights | 12 skips, `[N, 1280, 8, 8]` |
| Locked decoder | 12 blocks on the sums of both | `[N, 320, 64, 64]` |
| Output | GroupNorm, SiLU, 3x3 convolution | `[N, 4, 64, 64]` |

The connections are one-directional: the copy never receives a feature of the locked model. Several
conditions are combined by adding the outputs of one ControlNet per condition. In the guidance, the
control image goes to both the prediction with and without the prompt; for sampling without a prompt
the paper adds it only to the first and weights each connection by `64 / h` with the size `h` of the
block (*CFG resolution weighting*).

## Features

- Spatial control at 512x512 for Stable Diffusion 1.5, also without a prompt: half of the prompts
  are replaced by the empty string in training.
- Conditions of the first release: Canny edges, straight lines (M-LSD), HED boundaries, scribbles,
  human pose (OpenPose), segmentation maps, depth and normal maps.
- Works with other models that share the U-Net of the base model without retraining.
- Conditions can be composed, for example depth and pose.
- A strength per connection; the released code also has a *guess mode* for sampling without prompts
  that weakens the connections with the resolution.

## Compute and data

- **Training data:** pairs of an image and its condition, made with detectors such as Canny, HED,
  M-LSD, OpenPose or a depth estimator; the method is robust to small (below 50k) and large (above
  1M) datasets.
- **Training cost:** 23 % more GPU memory and 34 % more time per iteration than training Stable
  Diffusion without it, since the locked encoder needs no gradients. The Canny model of version 1.1:
  8 A100 GPUs for 3 days with batch size 256.
- **Results:** a depth model for Stable Diffusion 2 trained with 200k samples on one RTX 3090 Ti in
  5 days is almost indistinguishable from the depth model of Stability AI trained on a cluster
  (users tell them apart with a precision of 0.52). Images from ADE20K segmentation maps: FID 15.27,
  against 17.92 for ControlNet-lite and 19.74 for PITI, and an IoU of 0.35 (PITI: 0.26). User
  ranking (1 to 5) for sketches: 4.22 for quality and 4.28 for fidelity, against 3.93 and 4.09 for
  ControlNet-lite.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| ControlNet-lite | 2023 | Ablation of the paper: one convolution per block instead of the trainable copy; fails without a sufficient prompt | — |
| T2I-Adapter | 2023 | Small network (77M parameters) that adds features to the encoder of the locked model; no copy of its weights | — |
| ControlNet 1.1 | 2023 | The same architecture, retrained with better data: 14 models, among them line art, inpainting, shuffle and tile | — |
| Uni-ControlNet | 2023 | Two adapters for all local and all global conditions | — |
| IP-Adapter | 2023 | Image prompt through a decoupled cross-attention, 22M parameters | — |
| ControlNet-XS | 2023 | Small copy (55M) that exchanges features with the locked encoder in both directions | — |
| ControlNet++ | 2024 | Trained with a consistency loss between the condition and the one extracted from the generated image | — |

## Lineage

- **Predecessors:** [Latent diffusion](latent-diffusion.md) (the locked Stable Diffusion model), the
  zero-initialized layers of earlier networks, among them the residual blocks of guided diffusion,
  and adapters for pretrained networks, such as ViT-Adapter.
- **Successors:** ControlNet-XS, ControlNet++, Uni-ControlNet, and ControlNets for later models such
  as Stable Diffusion XL and [FLUX](flux.md).

## Strengths and weaknesses

### Strengths

- The base model stays exactly as it is; a condition is a separate network that can be loaded,
  combined and weighted at run time.
- Trains on one consumer GPU and on small datasets, and stays stable since the zero convolutions
  start as no change at all.
- The condition can replace the prompt.

### Weaknesses

- The copy makes a U-Net pass 35 % more expensive, and every further condition adds the same cost
  and 361M parameters.
- Every kind of condition needs its own training.
- The control is one-way: the copy does not see what the locked model generates, which ControlNet-XS
  improves with far fewer parameters.

## SiNND

```sinnd
import std.nn

# --- the blocks of the Stable Diffusion U-Net ---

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

layer EncoderBlock(x: [N, C, H, W], temb: [N, E], context: [N, S, Dc]; index: int, ch: int,
                   multipliers: (int...), heads: int)
    -> (y: [N, _, _, _]) {
    """
    Block `index` of the U-Net encoder, three per level: a convolution (the first one of the
    network, or with stride 2 between the levels), then two residual blocks of the width
    `multipliers[level] * ch`, each followed by a spatial transformer except on the lowest level.
    """
    let level = index ÷ 3
    if index == 0 {
        y = Conv(x, out=ch, kernel=3, pad=:same)
    } else if index % 3 == 0 {
        y = Conv(x, out=C, kernel=3, stride=2, pad=1)
    } else {
        y = TimeResidualBlock(x, temb, out=multipliers[level] * ch)
        if level < len(multipliers) - 1 {
            y = SpatialTransformer(y, context; heads)
        }
    }
}

layer MiddleBlock(x: [N, C, H, W], temb: [N, E], context: [N, S, Dc]; heads: int)
    -> (y: [N, C, H, W]) {
    """Residual block, spatial transformer and residual block on the lowest level."""
    h = SpatialTransformer(TimeResidualBlock(x, temb, out=C), context; heads)
    y = TimeResidualBlock(h, temb, out=C)
}

# --- the locked U-Net and its trainable copy ---

layer ControlEncoder(control: [N, 3, Hc, Wc]; ch: int) -> (y: [N, ch, _, _]) {
    """
    Brings the control image to the resolution of the latent: 3x3 convolutions with SiLU, three of
    them with stride 2; the last convolution starts with zeros in training.
    """
    h = SiLU(Conv(control, out=16, kernel=3, pad=:same))
    for (width, next) in ((16, 32), (32, 96), (96, 256)) {
        h = SiLU(Conv(h, out=width, kernel=3, pad=:same))
        h = SiLU(Conv(h, out=next, kernel=3, stride=2, pad=1))
    }
    y = Conv(h, out=ch, kernel=3, pad=:same)
}

layer ControlledUNet(z: [N, C, H, W], t: [N], context: [N, S, Dc], control: [N, 3, 8H, 8W];
                     ch: int, multipliers: (int...), heads: int)
    -> (eps: [N, C, H, W]) {
    """
    Predicts the noise in the latent `z` at step `t`. The trainable copy of the encoder and the
    middle block gets the control image on top of its first convolution. A zero convolution (1x1,
    initialized with zeros) of each of its 13 outputs is added to the same feature map of the
    locked U-Net, whose decoder is unchanged.
    """
    let levels = len(multipliers)
    # the trainable copy
    temb = Linear(TimestepEmbedding(t, dim=ch), out=4 * ch)
    temb = Linear(SiLU(temb), out=4 * ch)
    hint = ControlEncoder(control; ch)
    h = z
    residuals = for index in 0:3levels {
        h = EncoderBlock(h, temb, context; index, ch, multipliers, heads)
        if index == 0 {
            h = h + hint
        }
        yield Conv(h, out=size(h, 1), kernel=1)
    }
    middle = Conv(MiddleBlock(h, temb, context; heads), out=size(h, 1), kernel=1)
    # the locked U-Net
    temb = Linear(TimestepEmbedding(t, dim=ch), out=4 * ch)
    temb = Linear(SiLU(temb), out=4 * ch)
    h = z
    skips = for index in 0:3levels {
        h = EncoderBlock(h, temb, context; index, ch, multipliers, heads)
        yield h
    }
    h = MiddleBlock(h, temb, context; heads) + middle
    for i in 0:3levels {
        let from = 3levels - 1 - i
        let level = from ÷ 3
        h = Concat(h, skips[from] + residuals[from], axis=1)
        h = TimeResidualBlock(h, temb, out=multipliers[level] * ch)
        if level < levels - 1 {
            h = SpatialTransformer(h, context; heads)
        }
        if from % 3 == 0 && level > 0 {
            h = Upsample(h)
        }
    }
    eps = Conv(SiLU(GroupNorm(h, groups=32)), out=C, kernel=3, pad=:same)
}

model ControlNet(z: [N, 4, H, W], t: [N], context: [N, S, 768], control: [N, 3, 8H, 8W];
                 ch: int = 320, multipliers: (int...) = (1, 2, 4, 4), heads: int = 8)
    -> (eps: [N, 4, H, W]) {
    """
    Stable Diffusion 1.5 with a ControlNet: the noise in the latents `z` at the steps `t` (0 to
    999), given the states `context` of the text encoder and an image `control` in [0, 1], such
    as an edge map, at the resolution of the output.
    """
    eps = ControlledUNet(z, t, context, control; ch, multipliers, heads)
}

# --- the text encoder and the decoder of Stable Diffusion ---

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

# --- text and control image to image: guided DDIM sampling ---

model ControlNetSampler(@dtype(:int64) prompt: [N, length], @dtype(:int64) negative: [N, length],
                        noise: [N, 4, H, W], control: [N, 3, 8H, 8W]; length: int = 77, ch: int = 320,
                        multipliers: (int...) = (1, 2, 4, 4), heads: int = 8, text_dim: int = 768,
                        text_heads: int = 12, text_layers: int = 12, decoder_ch: int = 128,
                        scale: float = 0.18215, steps: int = 20, guidance: float = 9.0,
                        beta_first: float = 0.00085, beta_last: float = 0.012)
    -> (image: [N, 3, 8H, 8W]) {
    """
    Draws images in [0, 1] for the tokens of a prompt and a control image from Gaussian noise
    (64x64 for 512x512 pixels): the sampler of Stable Diffusion with `steps` DDIM steps without
    noise (`eta = 0`) and classifier-free guidance, both predictions with the control image.
    `negative` are the tokens of the empty prompt, or of a text that the image should not show.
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
    let predict = ControlledUNet(; ch, multipliers, heads)
    controls = Concat(control, control, axis=0)
    z = noise
    scan (t, a, s, a_next, s_next) in (const(times), const(signal), const(sigma),
                                       const(signal_next), const(sigma_next)), reverse=true {
        both = predict(Concat(z, z, axis=0), Expand(t, [2N]), context, controls)
        (free, guided) = Split(both, (N, N), axis=0)
        eps = free + guidance * (guided - free)
        z = a_next .* (z - s .* eps) ./ a + s_next .* eps
    }
    image = min(max(0.5 * Decoder(z / scale, ch=decoder_ch; multipliers) + 0.5, 0.0), 1.0)
}
```

- **Fidelity:** faithful: the released ControlNet for Stable Diffusion 1.5. The locked U-Net has
  859,520,964 parameters, the trainable copy with its control encoder and zero convolutions
  361,279,120, together 1,220,800,084 in `ControlNet`; `ControlNetSampler` adds the text encoder and
  the decoder of the autoencoder (1,393,350,763). With the released weights of the Canny model,
  `ControlNet` matches `ControlNetModel` and `UNet2DConditionModel` of `diffusers` within 5.5e-6.
  `ControlNetSampler` with 5 steps, two prompts and a negative prompt gives the images of a
  transcription of the official DDIM loop around the reference networks with a mean difference of
  4.4e-5 (at most 3.5e-3; the guidance amplifies rounding errors).
- **Differences between paper and code:** the block follows the code. The paper describes the
  control encoder as four convolutions with 4x4 kernels, ReLU and 16, 32, 64 and 128 channels. The
  copy has its own time embedding, like all its other weights.
- **Sampler:** the DDIM sampler of the [Latent diffusion](latent-diffusion.md) sheet with the 20
  steps and the guidance 9.0 of the official examples. Guess mode, resolution weighting and the
  strength of the connections (1 here) are left out.
- **Left out:** the detectors that make the control image, the tokenizer and the training losses.
- **Std ops:** `Conv`, `SiLU`, `GroupNorm`, `Reshape`, `Linear`, `ScaledDotProductAttention`,
  `Rearrange`, `LayerNorm`, `GatedMLP`, `GELU`, `Resize`, `TimestepEmbedding`, `Concat`,
  `MultiHeadAttention`, `MLP`, `QuickGELU`, `Embedding`, `const`, `Expand`, `Split`, `min`, `max`.
- **Local layers:** `TimeResidualBlock`, `Attention`, `SpatialTransformer`, `Upsample`,
  `EncoderBlock`, `MiddleBlock`, `ControlEncoder`, `ControlledUNet`, `TextBlock`, `TextEncoder`,
  `ResidualBlock`, `AttentionBlock`, `Decoder`.
- **ONNX:** both models export with `sinnd-onnx`; the weights need `--external-data` (4.9 GB). The
  sampling steps are one `Scan`, whose body holds both networks (1609 nodes).

## References

- **Paper:** Lvmin Zhang, Anyi Rao, Maneesh Agrawala, "Adding Conditional Control to Text-to-Image
  Diffusion Models", ICCV 2023, <https://arxiv.org/abs/2302.05543>
- **Code:** <https://github.com/lllyasviel/ControlNet> (Apache-2.0), version 1.1
  <https://github.com/lllyasviel/ControlNet-v1-1-nightly>
- **Reference implementation:** `ControlNetModel` of <https://github.com/huggingface/diffusers>;
  weights <https://huggingface.co/lllyasviel/sd-controlnet-canny>
- **Further reading:** Chong Mou et al., "T2I-Adapter: Learning Adapters to Dig out More
  Controllable Ability for Text-to-Image Diffusion Models", 2023,
  <https://arxiv.org/abs/2302.08453>; Shihao Zhao et al., "Uni-ControlNet: All-in-One Control to
  Text-to-Image Diffusion Models", 2023, <https://arxiv.org/abs/2305.16322>; Hu Ye et al.,
  "IP-Adapter: Text Compatible Image Prompt Adapter for Text-to-Image Diffusion Models", 2023,
  <https://arxiv.org/abs/2308.06721>; Denis Zavadski, Johann-Friedrich Feiden, Carsten Rother,
  "ControlNet-XS: Rethinking the Control of Text-to-Image Diffusion Models as Feedback-Control
  Systems", 2023, <https://arxiv.org/abs/2312.06573>; Ming Li et al., "ControlNet++: Improving
  Conditional Controls with Efficient Consistency Feedback", 2024,
  <https://arxiv.org/abs/2404.07987>
