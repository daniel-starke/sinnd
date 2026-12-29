---
name: VQGAN
aliases: [Vector Quantized Generative Adversarial Network, VQ-GAN, Taming Transformers]
authors: [Patrick Esser, Robin Rombach, Björn Ommer]
organization: [Heidelberg University]
published: 2020-12-17
venue: CVPR 2021
field: generative/image
fields: [generative/video, multimodal]
tags: [autoencoder, vector-quantization, discrete-latents, gan, perceptual-loss, patch-discriminator, transformer, autoregressive, two-stage, high-resolution]
parameters:
  VQGAN f16 / 16384 codes (autoencoder): 76.1M
  VQGAN f16 / 1024 codes (autoencoder): 72.1M
  Transformer (GPT-2 medium, most datasets): 307M
  Transformer (class-conditional ImageNet): 1.4B
compute:
  VQGAN f16 encode + decode: 197 GMACs @ 256²
license: MIT (taming-transformers)
sinnd: faithful
---

# VQGAN

A VQ-VAE whose codebook is made *perceptually* rich by a perceptual loss and a patch-based
adversarial loss, so images can be compressed by a large factor `f` without blurry reconstructions,
and a transformer that models the resulting codes. VQGAN (2020) gave the first results on
semantically guided synthesis of megapixel images with transformers; such autoencoders became the
image tokenizers of two-stage generators, text-to-image models and multimodal models.

## Purpose and applications

Transformers model images well, but the cost of attention grows quadratically with the sequence
length, here the number of pixels. VQGAN splits the problem: a convolutional autoencoder maps the
image to a short sequence of codes (256 codes for a 256x256 image, 16x16 at `f=16`), and a
decoder-only transformer learns the distribution of those codes. The autoencoder is trained with a
perceptual and an adversarial loss instead of the L2 loss of VQ-VAE, which keeps reconstructions
sharp at compression rates where a plain VQ-VAE blurs. Used for class-conditional and semantic image
synthesis, depth-to-image and pose-guided synthesis, super-resolution, image completion, face
synthesis and, guided by CLIP, text-to-image generation; the same codes serve as the visual tokens
of later autoregressive and masked generative models.

## Key innovations

- **Perceptually rich discrete codebook**: the L2 reconstruction loss of VQ-VAE is replaced by a
  perceptual loss, and a patch-based discriminator is trained against the autoencoder,
  `Q* = argmin_{E,G,Z} max_D E_x[L_VQ(E,G,Z) + λ L_GAN({E,G,Z}, D)]`.
- **Adaptive adversarial weight**: `λ = ∇_{G_L}[L_rec] / (∇_{G_L}[L_GAN] + δ)` with `δ = 1e-6`
  balances the two gradients at the last decoder layer; `λ = 0` during a warm-up of at least one
  epoch lets the reconstruction settle first.
- **Transformer over codes, in a sliding window**: a GPT-2 decoder models the code map
  autoregressively; for megapixel images it is trained on crops and samples in a sliding window,
  which bounds the sequence length. This works if the statistics of the images are approximately
  spatially invariant or spatial conditioning (a layout, else the coordinates) is given.
- **Conditioning by prepended codes**: conditioning information with spatial extent (segmentation
  maps, depth, edges, low-resolution images) is encoded with its own VQGAN and its codes are
  *prepended* to the image codes, a class label is prepended as a single token; the same
  decoder-only architecture covers all these tasks, with one trained transformer per task.

## Architecture

Reference variant: `vqgan_imagenet_f16_16384` of `taming-transformers`, an ImageNet model at 256x256
with compression `f = 16` and 16,384 codes of 256 dims. Channel multipliers `[1, 1, 2, 2, 4]` on a
base width of 128 give 128, 128, 256, 256 and 512 channels; every level has two residual blocks
(GroupNorm with 32 groups at `eps = 1e-6`, Swish, 3x3 convolution, twice, with a 1x1 shortcut if the
width changes) and all but the last one downsample with a 3x3 convolution of stride 2. Single-head
attention (non-local blocks) is used on the lowest resolution only: after each block of the last
level and once in the middle block. The encoder ends with GroupNorm, Swish and a 3x3 convolution to
256 channels; a 1x1 convolution maps to the 256-dim code space, the nearest code is looked up, and a
second 1x1 convolution maps back. The decoder mirrors this with three residual blocks per level,
nearest-neighbor upsampling and 3x3 convolutions.

The transformer has the GPT-2 architecture: pre-norm blocks of causal self-attention and a GELU MLP
of four times the width, learned position embeddings, a final LayerNorm and an untied output
projection. The class-conditional ImageNet model for the 16,384 codes has 48 blocks of width 1536
with 16 heads (1.4B parameters); most other models have 24 blocks of width 1024 (307M). The class
label is a token in front of the 256 codes in raster order and shares the embedding table with them.
Sampling takes one pass per code, with top-k or nucleus filtering.

| Stage | Operation | Output shape |
|---|---|---|
| Input | Image in `[−1, 1]` | `[N, 3, 256, 256]` |
| Encoder stem | Conv 3x3 to 128 | `[N, 128, 256, 256]` |
| Levels 1-2 | 2 residual blocks 128, downsample | `[N, 128, 64, 64]` |
| Levels 3-4 | 2 residual blocks 256, downsample | `[N, 256, 16, 16]` |
| Level 5 | 2 residual blocks 512, attention after each | `[N, 512, 16, 16]` |
| Middle | Residual, attention, residual, GroupNorm, Swish, conv 3x3 | `[N, 256, 16, 16]` |
| Quantizer | 1x1 conv, nearest of 16,384 codes, 1x1 conv | `[N, 256, 16, 16]`, codes `[N, 16, 16]` |
| Decoder stem and middle | Conv 3x3, residual, attention, residual | `[N, 512, 16, 16]` |
| Decoder levels | 3 residual blocks each (attention on the first level), 4 upsamplings | `[N, 128, 256, 256]` |
| Output | GroupNorm, Swish, conv 3x3 | `[N, 3, 256, 256]` |
| Transformer | Class token and the codes so far, 48 GPT-2 blocks | logits `[N, 256, 16384]` |

## Features

- Discrete code maps of 16x16 for 256x256 images (`f = 16`), or 32x32 (`f = 8`); codebooks of 1024
  to 16,384 entries, 256 dims in most models.
- Input images with sides that are multiples of 16; the autoencoder is fully convolutional.
- Conditioning by codes (semantic maps, depth, low-resolution images) or by a class token in front
  of the sequence; megapixel synthesis with sliding-window sampling.
- Released checkpoints: autoencoders for ImageNet (`f = 16` with 1024 and 16,384 codes, `f = 8` with
  8192 Gumbel-quantized codes) and transformers for ImageNet, FFHQ, CelebA-HQ, FacesHQ, ADE20K,
  COCO-Stuff, S-FLCKR and depth-to-image; the autoencoder serves as a frozen image tokenizer.

## Compute and data

- **Training data:** ImageNet at 256x256 for the reference model; FFHQ, CelebA-HQ, ADE20K,
  COCO-Stuff, S-FLCKR (landscape images from Flickr), LSUN and DeepFashion for the other models of
  the paper.
- **Training cost:** the class-conditional ImageNet transformer: 2.4M steps at a batch size of 16
  accumulated over 8 batches, 45.8 days on one A100.
- **Results:** reconstruction FID on ImageNet 4.98 (16,384 codes) and 7.94 (1024 codes) against the
  validation split, 7.41 and 10.54 against the training split. Class-conditional ImageNet 256x256:
  FID 15.78 and IS 74.3 without rejection, FID 5.20 and IS 280.3 when a classifier keeps the best 5%
  of the samples. FFHQ 256x256: FID 9.6, CelebA-HQ: 10.2; semantic synthesis: FID 35.5 on ADE20K and
  22.4 on COCO-Stuff (20.4 with the released model).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| VQ-VAE | 2017 | Plain `L2` reconstruction loss and a PixelCNN prior; blurry at high compression | [VQ-VAE](vq-vae.md) |
| VQGAN, `f = 8` | 2021 | 32x32 codes, Gumbel-softmax quantization with 8192 entries; reconstruction FID 1.49 | — |
| VQGAN-CLIP | 2021 | The codes of an image are optimized for a CLIP score instead of sampled from a prior | — |
| dVAE of DALL-E | 2021 | Gumbel-softmax quantization with 8192 codes, no adversarial loss | [DALL-E](dall-e.md) |
| ViT-VQGAN | 2021 | ViT encoder and decoder, low-dimensional L2-normalized codes, additional L2 and logit-Laplace losses | — |
| MaskGIT | 2022 | Bidirectional transformer with masked code modeling instead of autoregression | [MaskGIT](maskgit.md) |
| Latent diffusion / Stable Diffusion | 2021 | The autoencoder with continuous latents (or the quantizer moved into the decoder) and a diffusion model instead of the transformer | [Latent diffusion](latent-diffusion.md) |

## Lineage

- **Predecessors:** [VQ-VAE](vq-vae.md) (codes and straight-through quantization),
  [PixelCNN](pixelcnn.md) (autoregressive priors), [Pix2Pix](pix2pix.md) (patch discriminator),
  [GAN](gan.md) (adversarial training), perceptual losses (LPIPS), GPT-2.
- **Successors:** ViT-VQGAN, [MaskGIT](maskgit.md), [VAR](var.md),
  [Latent diffusion](latent-diffusion.md) (continuous latents), [Chameleon](chameleon.md) (images as
  tokens of a language model).

## Strengths and weaknesses

### Strengths

- High compression with sharp reconstructions: 256 tokens for a 256x256 image; at `f = 8` and 8192
  codes its textures are crisp where those of the DALL-E dVAE are blurry (reconstruction FID 1.49
  against 32.01).
- One autoencoder serves many conditional tasks; only the transformer changes.
- The convolutional encoder and decoder take one pass each and accept other image sizes.

### Weaknesses

- Adversarial training needs an adaptive weight and a warm-up without the discriminator.
- Many codes stay unused with large codebooks (the reason for the factorized codes of ViT-VQGAN);
  beyond a critical compression, `f = 16` for faces, reconstruction errors become severe.
- Two-stage training; the autoregressive transformer needs one pass per code, 256 for a 256x256
  image.
- Text-to-image models such as Stable Diffusion use continuous latents and diffusion instead.

## SiNND

```sinnd
import std.nn

# --- the convolutional autoencoder with the learned codebook ---

layer Downsample(x: [N, C, H, W]) -> (y: [N, C, H / 2, W / 2]) {
    """3x3 convolution with stride 2, the right and bottom border padded by one."""
    y = Conv(Pad(x, pads=(0, 0, 0, 0, 0, 0, 1, 1)), out=C, kernel=3, stride=2)
}

layer Upsample(x: [N, C, H, W]) -> (y: [N, C, 2H, 2W]) {
    """Nearest-neighbor 2x upsampling followed by a 3x3 convolution."""
    y = Conv(Resize(x, scale=(2, 2)), out=C, kernel=3, pad=:same)
}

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
    """Non-local block: one attention head over the spatial positions, added to the input."""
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
    Two residual blocks per level (width `multipliers[i] * ch`) and downsampling between the
    levels, attention after each block of the last level and in the middle block; ends with
    GroupNorm, Swish and a 3x3 convolution.
    """
    let last = len(multipliers) - 1
    let Hz = H / 2^last
    let Wz = W / 2^last
    h = Conv(x, out=ch, kernel=3, pad=:same)
    for i in 0:last {
        for j in 0:2 {
            h = ResidualBlock(h, out=multipliers[i] * ch)
        }
        h = Downsample(h)
    }
    for j in 0:2 {
        h = AttentionBlock(ResidualBlock(h, out=multipliers[last] * ch))
    }
    h = ResidualBlock(AttentionBlock(ResidualBlock(h)))
    z = Conv(SiLU(GroupNorm(h, groups=32, eps=1e-6)), out=z_channels, kernel=3, pad=:same)
}

layer Decoder(z: [N, Cz, Hz, Wz]; ch: int, multipliers: (int...)) -> (x: [N, 3, H, W]) {
    """
    The mirror of the encoder: a 3x3 convolution, the middle block with attention, three residual
    blocks per level (attention after each on the lowest resolution) and upsampling between the
    levels; ends with GroupNorm, Swish and a 3x3 convolution to RGB.
    """
    let last = len(multipliers) - 1
    let H = Hz * 2^last
    let W = Wz * 2^last
    h = Conv(z, out=multipliers[last] * ch, kernel=3, pad=:same)
    h = ResidualBlock(AttentionBlock(ResidualBlock(h)))
    for j in 0:3 {
        h = AttentionBlock(ResidualBlock(h))
    }
    for i in 0:last {
        h = Upsample(h)
        for j in 0:3 {
            h = ResidualBlock(h, out=multipliers[last - 1 - i] * ch)
        }
    }
    x = Conv(SiLU(GroupNorm(h, groups=32, eps=1e-6)), out=3, kernel=3, pad=:same)
}

layer VectorQuantize(z: [N, D, H, W]; codebook: int) -> (q: [N, D, H, W], ids: [N, H, W]) {
    """
    Replaces every D-dim vector by its nearest codebook entry (squared Euclidean distance); the
    straight-through gradient, codebook and commitment losses are training only.
    """
    param embed: [codebook, D]
    flat = Rearrange(z, [N, D, H, W], [N, H, W, D])
    distance = Sum(flat .* flat, axes=-1, keepdims=true) .+ Sum(embed .* embed, axes=-1) .-
        2.0 * (flat * embed')
    ids = ArgMin(distance, axis=-1)
    q = Rearrange(Gather(embed, ids), [N, H, W, D], [N, D, H, W])
}

model VQGAN(x: [N, 3, H, W]; ch: int = 128, multipliers: (int...) = (1, 1, 2, 2, 4),
            z_channels: int = 256, embed_dim: int = 256, codebook: int = 16384)
    -> (reconstruction: [N, 3, H, W], codes: [N, Hz, Wz]) {
    """
    The autoencoder `vqgan_imagenet_f16_16384`: maps an image in [-1, 1] to a map of codes with
    the compression `f = 16` (16x16 codes for 256x256 pixels) and back.
    """
    let Hz = H / 2^(len(multipliers) - 1)
    let Wz = W / 2^(len(multipliers) - 1)
    features = Encoder(x; ch, multipliers, z_channels)
    (quantized, codes) = VectorQuantize(Conv(features, out=embed_dim, kernel=1); codebook)
    reconstruction = Decoder(Conv(quantized, out=z_channels, kernel=1); ch, multipliers)
}

# --- the transformer that models the code sequence ---

layer GPTBlock(x: [N, T, D]; heads: int) -> (y: [N, T, D]) {
    """GPT-2 block: causal self-attention and a GELU MLP of width `4D`, both pre-norm."""
    h = x + MultiHeadAttention(LayerNorm(x); heads, causal=true)
    y = h + MLP(LayerNorm(h))
}

model VQGANTransformer(@dtype(:int64) label: [N], @dtype(:int64) codes: [N, T];
                       codebook: int = 16384, length: int = 256, dim: int = 1536,
                       heads: int = 16, layers: int = 48)
    -> (logits: [N, T + 1, codebook]) {
    """
    The class-conditional ImageNet transformer (c-IN big): the class label, a token of the same
    vocabulary, and the `T < length` codes known so far (raster order) give the logits of the
    next code at every position. Sampling draws from the last one, appends the code and repeats
    until all 256 codes are known, which the decoder of `VQGAN` turns into the image.
    """
    param positions: [length, dim]
    tokens = Concat(Unsqueeze(label, axis=1), codes, axis=1)
    h = Embedding(tokens, num=codebook; dim) .+ positions[0:T + 1]
    for i in 0:layers {
        h = GPTBlock(h; heads)
    }
    logits = Linear(LayerNorm(h), out=codebook, use_bias=false)
}
```

- **Fidelity:** faithful: `VQGAN` is the autoencoder `vqgan_imagenet_f16_16384` (encoder, quantizer,
  decoder), 76,073,859 parameters as in the released checkpoint. With the released weights (from
  their Flax port) the export gives the same codes as an own torch transcription of the official
  `Encoder`, `Decoder` and `VectorQuantizer2` for two 256x256 patterns and 128x192 noise, and the
  same reconstructions within 3.6e-5. The 1024-code variant differs only in `codebook` (72,141,699
  parameters). `VQGANTransformer` is the official `GPT` with the hyper-parameters of the paper for
  the class-conditional ImageNet model (*c-IN big*, Table 8), 1,410,640,896 parameters; at a reduced
  size with random weights it matches a transcription of `mingpt.py` within 1.8e-7. Left out: the
  perceptual loss, the discriminator and `λ` (training only), and the sampling loop with its top-k
  and nucleus filters. Compute counted with `FlopCounterMode` on the transcription: encoder 69.2,
  decoder 126.4 and the 16,384-way nearest-code search 1.1 GMACs at 256².
- **Std ops:** `Conv`, `Pad`, `Resize`, `SiLU`, `GroupNorm`, `Rearrange`,
  `ScaledDotProductAttention`, `Sum`, `ArgMin`, `Gather`, `MultiHeadAttention`, `LayerNorm`, `MLP`,
  `Concat`, `Unsqueeze`, `Embedding`, `Linear`.
- **Local layers:** `Downsample`, `Upsample`, `ResidualBlock`, `AttentionBlock`, `Encoder`,
  `Decoder`, `VectorQuantize`, `GPTBlock`.
- **ONNX:** both models export with `sinnd-onnx` (479 and 876 nodes); `VQGANTransformer` is larger
  than 2 GiB and needs `--external-data` or `--weights inputs`.

## References

- **Paper:** Patrick Esser, Robin Rombach, Björn Ommer, "Taming Transformers for High-Resolution
  Image Synthesis", CVPR 2021, <https://arxiv.org/abs/2012.09841>
- **Code:** <https://github.com/CompVis/taming-transformers> (MIT)
- **Reference implementation:** `VQModel`
  <https://github.com/CompVis/taming-transformers/blob/master/taming/models/vqgan.py>, `Encoder` and
  `Decoder`
  <https://github.com/CompVis/taming-transformers/blob/master/taming/modules/diffusionmodules/model.py>,
  `VectorQuantizer2`
  <https://github.com/CompVis/taming-transformers/blob/master/taming/modules/vqvae/quantize.py>,
  `GPT`
  <https://github.com/CompVis/taming-transformers/blob/master/taming/modules/transformer/mingpt.py>;
  Flax port of the weights <https://huggingface.co/dalle-mini/vqgan_imagenet_f16_16384>
- **Further reading:** Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, Björn Ommer,
  "High-Resolution Image Synthesis with Latent Diffusion Models", 2021,
  <https://arxiv.org/abs/2112.10752>; Jiahui Yu et al., "Vector-quantized Image Modeling with
  Improved VQGAN", 2021, <https://arxiv.org/abs/2110.04627>
