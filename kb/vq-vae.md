---
name: VQ-VAE
aliases: [Vector quantized variational autoencoder, VQ-VAE-2, Neural discrete representation learning]
authors: [Aaron van den Oord, Oriol Vinyals, Koray Kavukcuoglu]
organization: [DeepMind]
published: 2017-11-02
venue: NIPS 2017
field: generative/image
fields: [speech, generative/video]
tags: [autoencoder, vector-quantization, discrete-latents, codebook, hierarchical, autoregressive-prior, compression]
parameters:
  VQ-VAE-2 256 (rosinality, FFHQ checkpoint): 1.45M
compute:
  VQ-VAE-2 256 (encode + decode): 3.9 GMACs @ 256²
license: MIT (rosinality/vq-vae-2-pytorch)
sinnd: faithful
---

# VQ-VAE

An autoencoder with a discrete latent space: the encoder output is replaced by its nearest entry in
a learned codebook, the decoder reconstructs from the codes, and a separate autoregressive prior
(PixelCNN) models the code maps for generation. VQ-VAE (2017) avoids posterior collapse with
powerful decoders; VQ-VAE-2 (2019) adds a hierarchy of code maps and reaches BigGAN-like fidelity
with higher diversity. Discrete visual and audio tokens from vector quantization underlie DALL-E,
VQGAN, neural audio codecs and many multimodal models.

## Purpose and applications

Built to learn useful discrete representations without supervision: images, video and speech
(unsupervised phoneme discovery, speaker conversion). The code maps compress images by large
factors (128x128x3 to 32x32 codes of 9 bits) and turn generation into modelling short token
sequences with autoregressive priors. Used as the image tokenizer of two-stage generators, for
compression, representation learning, music generation and as a building block of neural audio
codecs and latent diffusion autoencoders.

## Key innovations

- **Vector quantization bottleneck**: `z_q(x) = e_k`, `k = argmin_j ‖z_e(x) − e_j‖₂`; the posterior
  is a deterministic one-hot over K codes, the KL term is constant (log K).
- **Straight-through gradients with codebook and commitment losses**: the decoder gradient is
  copied to the encoder; `‖sg[z_e] − e‖²` moves the codebook, `β ‖z_e − sg[e]‖²` keeps the encoder
  committed; alternatively the codebook follows exponential moving averages of the assigned encoder
  outputs.
- **Learned autoregressive prior**: a PixelCNN (images) or WaveNet (audio) over the code maps is
  trained after the autoencoder; samples are decoded in one pass.
- **Hierarchical latents** (VQ-VAE-2): a top code map (32x32 for 256x256 images) for global
  structure and a bottom map (64x64) conditioned on it for local detail, each with its own prior
  (PixelCNN with self-attention for the top), and classifier-based rejection sampling to trade
  diversity for quality.

## Architecture

Reference variant: the two-level VQ-VAE-2 for 256x256 images of `rosinality/vq-vae-2-pytorch`
(the paper's ImageNet setup scaled down: 128 channels, two residual blocks of 32 units, 512 codes
of 64 dims per level). The bottom encoder downsamples by 4 with two 4x4 stride-2 convolutions, a
3x3 convolution and two residual blocks (ReLU, 3x3 conv, ReLU, 1x1 conv); the top encoder halves
again. The top features are projected to 64 dims (1x1 convolution) and quantized against the top
codebook; a small decoder brings the top codes back to 64x64, where they are concatenated with the
bottom features, projected and quantized against the bottom codebook. The decoder upsamples the
top codes with a 4x4 transposed convolution, concatenates them with the bottom codes and
reconstructs the image with a 3x3 convolution, two residual blocks and two 4x4 transposed
convolutions.

| Stage | Operation | Output shape |
|---|---|---|
| Input | Image in `[−1, 1]` | `[N, 3, 256, 256]` |
| Bottom encoder | 2x conv 4x4 stride 2, conv 3x3, 2 residual blocks, ReLU | `[N, 128, 64, 64]` |
| Top encoder | Conv 4x4 stride 2, conv 3x3, 2 residual blocks, ReLU | `[N, 128, 32, 32]` |
| Top quantizer | 1x1 conv to 64, nearest of 512 codes | `[N, 64, 32, 32]`, codes `[N, 32, 32]` |
| Top decoder | Conv 3x3, 2 residual blocks, ReLU, transposed conv 4x4 stride 2 | `[N, 64, 64, 64]` |
| Bottom quantizer | Concat with bottom features, 1x1 conv to 64, nearest of 512 codes | `[N, 64, 64, 64]`, codes `[N, 64, 64]` |
| Decoder | Upsampled top codes + bottom codes, conv 3x3, 2 residual blocks, 2x transposed conv | `[N, 3, 256, 256]` |

## Features

- Discrete code maps of fixed size (32x32 and 64x64 for 256x256 images) with 512 codes each;
  any image whose sides are multiples of 8 can be encoded.
- Generation through priors over codes: class-conditional on ImageNet, unconditional on FFHQ
  (three levels at 1024x1024); rejection sampling with a classifier.
- Reconstruction is lossy but sharp (validation MSE 0.0050 on ImageNet 256x256 in VQ-VAE-2).
- Original VQ-VAE models images (CIFAR-10, ImageNet 128x128), DeepMind Lab frames, video and
  raw speech (VCTK).

## Compute and data

- **Training data:** VQ-VAE: CIFAR-10, ImageNet 128x128, DeepMind Lab and VCTK speech.
  VQ-VAE-2: ImageNet 256x256 and FFHQ 1024x1024 (70,000 portraits); the reference checkpoint was
  trained on FFHQ at 256x256.
- **Training cost:** VQ-VAE-2 priors: top prior 1.6M steps at batch 1024, bottom prior 754,000
  steps at batch 512 (ImageNet 256).
- **Results:** VQ-VAE: CIFAR-10 4.67 bits/dim (VAE 4.51, VIMCO 5.14). VQ-VAE-2 on ImageNet
  256x256: prior NLL 3.41 (top) and 3.45 (bottom) bits/dim on validation; FID from about 30 to
  about 10 with classifier-based rejection sampling; higher Classification Accuracy Score than
  BigGAN-deep.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| VQ-VAE | 2017 | One code map (e.g. 32x32 for ImageNet 128x128, K = 512), PixelCNN or WaveNet prior | — |
| VQ-VAE with EMA codebook | 2017 | Codebook updated by exponential moving averages instead of the codebook loss | — |
| VQ-VAE-2 | 2019 | Two (or three) levels of code maps, PixelCNN priors with self-attention, rejection sampling | — |
| dVAE of DALL-E | 2021 | Gumbel-softmax relaxation instead of nearest-neighbor quantization, 8192 codes | [DALL-E](dall-e.md) |
| VQGAN | 2020 | Perceptual and adversarial losses, transformer prior over codes | [VQGAN](vqgan.md) |
| Residual VQ (SoundStream, EnCodec) | 2021 | Several quantizers applied to successive residuals for audio codecs | [EnCodec](encodec.md) |

## Lineage

- **Predecessors:** [VAE](vae.md), [Autoencoder](autoencoder.md), [PixelCNN](pixelcnn.md) (the
  prior), [WaveNet](wavenet.md), vector quantization and k-means.
- **Successors:** VQ-VAE-2, [DALL-E](dall-e.md), [VQGAN](vqgan.md), [MaskGIT](maskgit.md),
  [EnCodec](encodec.md) and residual-VQ audio codecs, image tokenizers of multimodal
  models ([Chameleon](chameleon.md)).

## Strengths and weaknesses

### Strengths

- No posterior collapse: the decoder must use the codes, even when it is powerful.
- Compact discrete tokens: priors work on sequences 48 to 64 times shorter than the pixels.
- Simple, fast feed-forward encoder and decoder; sampling cost lies in the prior.

### Weaknesses

- Codebook collapse (unused codes) needs care: EMA updates, restarts, commitment weight.
- Blurry or lossy reconstructions with plain MSE; perceptual and adversarial losses (VQGAN) were
  added later.
- Two-stage training; autoregressive priors over large code maps are slow to sample.

## SiNND

```sinnd
import std.nn

layer ResBlock(x: [N, C, H, W]; hidden: int = 32) -> (y: [N, C, H, W]) {
    """Residual block: ReLU, 3x3 convolution to `hidden` channels, ReLU, 1x1 convolution back."""
    y = x + Conv(ReLU(Conv(ReLU(x), out=hidden, kernel=3, pad=:same)), out=C, kernel=1)
}

layer Encoder(x: [N, C, H, W]; channel: int = 128, stride: int = 4, blocks: int = 2)
    -> (y: [N, channel, Ho, Wo]) {
    """
    Strided 4x4 convolutions (two for stride 4, one for stride 2) with ReLU, a 3x3 convolution,
    residual blocks and a final ReLU.
    """
    let Ho = H / stride
    let Wo = W / stride
    h = ReLU(Conv(x, out=channel / 2, kernel=4, stride=2, pad=1))
    if stride == 4 {
        h = ReLU(Conv(h, out=channel, kernel=4, stride=2, pad=1))
    }
    h = Conv(h, out=channel, kernel=3, pad=:same)
    for i in 0:blocks {
        h = ResBlock(h)
    }
    y = ReLU(h)
}

layer Decoder(x: [N, C, H, W]; out: int, channel: int = 128, stride: int = 4, blocks: int = 2)
    -> (y: [N, out, Ho, Wo]) {
    """
    A 3x3 convolution, residual blocks, ReLU and 4x4 transposed convolutions with stride 2 (two
    with ReLU between for stride 4, one for stride 2).
    """
    let Ho = H * stride
    let Wo = W * stride
    h = Conv(x, out=channel, kernel=3, pad=:same)
    for i in 0:blocks {
        h = ResBlock(h)
    }
    h = ReLU(h)
    if stride == 4 {
        h = ReLU(ConvTranspose(h, out=channel / 2, kernel=4, stride=2, pad=1))
    }
    y = ConvTranspose(h; out, kernel=4, stride=2, pad=1)
}

layer Quantize(x: [N, D, H, W]; codes: int = 512) -> (q: [N, D, H, W], ids: [N, H, W]) {
    """
    Vector quantization: every D-dim vector is replaced by its nearest codebook entry (squared
    Euclidean distance); the codebook is learned by exponential moving averages of the assigned
    encoder outputs.
    """
    param embed: [D, codes]
    flat = Rearrange(x, [N, D, H, W], [N, H, W, D])
    distance = Reshape(Sum(flat .* flat, axes=(3,)), [N, H, W, 1]) .- 2.0 * (flat * embed) .+
        Sum(embed .* embed, axes=(0,))
    ids = ArgMin(distance, axis=-1)
    q = Rearrange(Gather(Transpose(embed), ids), [N, H, W, D], [N, D, H, W])
}

model VQVAE2(x: [N, 3, H, W]; channel: int = 128, embed_dim: int = 64, codes: int = 512)
    -> (reconstruction: [N, 3, H, W], top: [N, H / 8, W / 8], bottom: [N, H / 4, W / 4]) {
    """
    VQ-VAE-2 with a two-level hierarchy (rosinality/vq-vae-2-pytorch, 256x256 images in [-1, 1],
    sides multiples of 8): the bottom encoder downsamples by 4, the top encoder by 2 more; the top
    latents (32x32 for 256x256) are quantized, decoded to the bottom resolution and concatenated
    with the bottom features, whose quantized latents (64x64) condition on them; the decoder
    reconstructs the image from the upsampled top and the bottom latents. Also returns the code
    maps that the PixelCNN priors model.
    """
    bottom_features = Encoder(x; channel, stride=4)
    top_features = Encoder(bottom_features; channel, stride=2)
    (quant_top, top) = Quantize(Conv(top_features, out=embed_dim, kernel=1); codes)
    decoded_top = Decoder(quant_top; out=embed_dim, channel, stride=2)
    (quant_bottom, bottom) = Quantize(Conv(Concat(decoded_top, bottom_features, axis=1),
                                           out=embed_dim, kernel=1); codes)
    upsampled_top = ConvTranspose(quant_top, out=embed_dim, kernel=4, stride=2, pad=1)
    reconstruction = Decoder(Concat(upsampled_top, quant_bottom, axis=1); out=3, channel, stride=4)
}
```

- **Fidelity:** faithful: `VQVAE2` is the two-level VQ-VAE-2 of `rosinality/vq-vae-2-pytorch`
  (`VQVAE` defaults), encoder, both quantizers and decoder, 1,454,403 parameters (the checkpoint
  `vqvae_560.pt` without the EMA statistics `cluster_size` and `embed_avg`). The codebooks are
  parameters (`[64, 512]`, updated by EMA in training). With the released FFHQ checkpoint the
  export gives the same codes as an own torch transcription of `vqvae.py` on a smooth 256x256
  pattern and the same reconstruction within 8.4e-7; on uniform noise one of the 4,096 bottom codes
  differs, an exact near-tie (squared-distance gap 4e-6). The training losses, the EMA codebook
  update and the PixelSNAIL priors of the repository are left out. Compute counted with
  `FlopCounterMode` on the transcription.
- **Std ops:** `Conv`, `ConvTranspose`, `ReLU`, `Concat`, `Transpose`, `MatMul`, `Sum`, `ArgMin`,
  `Gather`, `Reshape`, `Rearrange`.
- **Local layers:** `ResBlock`, `Encoder`, `Decoder`, `Quantize`.
- **ONNX:** exports with `sinnd-onnx`.

## References

- **Paper:** Aaron van den Oord, Oriol Vinyals, Koray Kavukcuoglu, "Neural discrete representation
  learning", NIPS 2017, <https://arxiv.org/abs/1711.00937>
- **Code:** DeepMind Sonnet `VectorQuantizer` and `VectorQuantizerEMA`
  <https://github.com/google-deepmind/sonnet/blob/v2/sonnet/src/nets/vqvae.py>; VQ-VAE-2 has no
  official code
- **Reference implementation:** `VQVAE` in
  <https://github.com/rosinality/vq-vae-2-pytorch/blob/master/vqvae.py> (checkpoint `vqvae_560.pt`)
- **Further reading:** Ali Razavi, Aaron van den Oord, Oriol Vinyals, "Generating diverse
  high-fidelity images with VQ-VAE-2", 2019, <https://arxiv.org/abs/1906.00446>
