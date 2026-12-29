---
name: BigGAN
aliases: [Large scale GAN, BigGAN-deep]
authors: [Andrew Brock, Jeff Donahue, Karen Simonyan]
organization: [Heriot-Watt University, DeepMind]
published: 2018-09-28
venue: ICLR 2019
field: generative/image
tags: [gan, class-conditional, conditional-batch-normalization, spectral-normalization, self-attention, projection-discriminator, truncation, residual]
parameters:
  BigGAN 128 generator: 70.5M
  BigGAN 128 discriminator: 88.0M
  BigGAN-deep 128 generator / discriminator: 50.4M / 34.6M
compute:
  BigGAN 128 generator: 21.3 GMACs @ 128²
  BigGAN 128 discriminator: 11.1 GMACs @ 128²
license: MIT (BigGAN-PyTorch)
sinnd: faithful
---

# BigGAN

A class-conditional GAN scaled up for ImageNet: a SAGAN-style residual generator and projection
discriminator with spectral normalization, trained with batch size 2048, a shared class embedding,
hierarchical latents and orthogonal regularization. It raised the ImageNet 128x128 Inception Score
from 52.5 to 166.5 and introduced the truncation trick for trading variety against fidelity.

## Purpose and applications

Built to show that GANs scale: high-fidelity, diverse class-conditional synthesis on ImageNet
(1000 classes) at 128², 256² and 512², and on the 292M-image JFT-300M subset. The released
generators (TF Hub, BigGAN-PyTorch) became standard tools for latent-space interpretation, GAN
inversion, image editing and as baselines for class-conditional generation, until diffusion
models overtook them on ImageNet.

## Key innovations

- **Scale**: batch size 2048 (8x the baseline) and 50% wider layers (ch 96) improve the ImageNet
  IS by 46% and 21% respectively; no progressive growing needed even at 512².
- **Shared embedding and hierarchical latent (skip-z)**: one class embedding shared by all
  conditional BatchNorm layers (linear projections to per-block gains and biases instead of
  separate embeddings); `z` is split into 20-dimensional chunks, one for the input projection and
  one concatenated to the class embedding for each residual block.
- **Truncation trick**: sampling `z` from a truncated normal (resampling values above a
  threshold) at test time trades diversity for sample quality along a smooth curve.
- **Orthogonal regularization**: a penalty `β ‖WᵀW ⊙ (1 − I)‖²_F` on G makes 60% of the models
  amenable to truncation instead of 16%.
- **Analysis of collapse**: spectral behavior of G and D around training collapse, showing that
  stability can be enforced through D only at a large cost in quality; models are taken just before
  collapse.

## Architecture

Reference variant: BigGAN 128x128 for ImageNet as in the author's PyTorch code (`G_ch = D_ch = 96`,
`dim_z = 120`, shared embedding 128, hierarchical latent, attention at 64x64). The generator embeds
the class label (128 dims), splits `z` into six chunks of 20 and projects the first chunk to a 4x4
map with 1536 channels. Five residual up-blocks (1536, 768, 384, 192, 96 channels) each apply
class-conditional BatchNorm (gain `1 + G(c)`, bias `B(c)` from the embedding concatenated with the
block's `z` chunk), ReLU, nearest-neighbor 2x upsampling, a 3x3 convolution, conditional BN, ReLU
and a 3x3 convolution, with a 1x1 convolution on the upsampled shortcut. A SAGAN self-attention
layer follows the 64x64 block. BN, ReLU, a 3x3 convolution to RGB and tanh finish the image. All
convolutions and linear layers are spectrally normalized. The discriminator has six residual
blocks (96 to 1536 channels, the first five with 2x2 average pooling), self-attention at 64x64,
global sum pooling of the ReLU features and a projection output: `linear(h) + embed(y) · h`.

| Stage | Operation | Output shape |
|---|---|---|
| Input | `z ~ N(0, I)` (truncated at test time), class label | `[N, 120]`, `[N]` |
| Embedding | Shared class embedding; `z` split into 6 chunks of 20 | `[N, 128]`, 6x `[N, 20]` |
| Projection | Linear on chunk 0, reshape | `[N, 1536, 4, 4]` |
| GBlocks 1-3 | ccbn, ReLU, up 2x, conv 3x3, ccbn, ReLU, conv 3x3, 1x1 shortcut | `[N, 384, 32, 32]` |
| GBlock 4 + attention | Same, self-attention at 64x64 | `[N, 192, 64, 64]` |
| GBlock 5 | Same | `[N, 96, 128, 128]` |
| Output | BN, ReLU, conv 3x3, tanh | `[N, 3, 128, 128]` |
| Discriminator | 6 residual DBlocks, attention at 64², ReLU, sum pool, linear + projection | `[N, 1]` |

## Features

- Class-conditional synthesis of the 1000 ImageNet classes at 128², 256² or 512² (latent of 120,
  140 or 160 dims, one chunk per block).
- Truncation threshold as a test-time knob for fidelity versus variety; class interpolation
  through the shared embedding.
- Test-time BatchNorm uses stored running statistics (or "standing statistics" averaged over many
  forward passes), so outputs do not depend on the batch.
- Pre-trained generators on TF Hub; BigGAN-PyTorch releases a 128x128 checkpoint with G, D and the
  EMA generator.

## Compute and data

- **Training data:** ImageNet ILSVRC 2012 at 128², 256² and 512² (crop along the long edge, area
  resampling); JFT-300M subset with 8.5K labels (292M images) at 256².
- **Training cost:** Google TPU v3 Pod with 128 cores for 128x128 (256 and 512 cores for the larger
  resolutions), 24 to 48 hours for most models; batch 2048, two D steps per G step, hinge loss, EMA
  of G with decay 0.9999. BigGAN-PyTorch trains the 128x128 model on 4-8 GPUs with gradient
  accumulation (batch 256 x 8).
- **Results:** ImageNet 128x128 (Table 2): BigGAN FID 8.7 / IS 98.8 without truncation, best FID
  7.7 at IS 126.5; BigGAN-deep FID 7.4 at IS 166.5 (the abstract's headline numbers), up from
  SA-GAN's FID 18.65 / IS 52.52. The BigGAN-PyTorch checkpoint reaches TF IS 97.35 ± 1.79.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| SA-GAN baseline | 2018 | Self-attention GAN with hinge loss, spectral norm in G and D; BigGAN's starting point | — |
| BigGAN 256, 512 | 2018 | One more residual block per doubling (latent 140, 160) | — |
| BigGAN-deep | 2018 | Bottleneck residual blocks, two blocks per resolution (4x deeper), full `z` (128) concatenated to every block, channel-dropping and concatenating identity shortcuts, ch 128 | — |
| BigGAN on JFT-300M | 2018 | Same design trained on 292M images; ch 128 (355.7M parameters) works best | — |
| BigGAN-PyTorch | 2019 | Author's 4-8 GPU reimplementation with gradient accumulation (the block's source) | — |

## Lineage

- **Predecessors:** [GAN](gan.md), [DCGAN](dcgan.md), SA-GAN (self-attention), SN-GAN (spectral
  normalization, projection discriminator), conditional BatchNorm, [ResNet](resnet.md) blocks.
- **Successors:** BigGAN-deep; [StyleGAN](stylegan.md) took over unconditional synthesis;
  StyleGAN-XL for class-conditional ImageNet; diffusion models ([DDPM](ddpm.md),
  [DiT](diffusion-transformer.md)) surpassed it on ImageNet.

## Strengths and weaknesses

### Strengths

- High fidelity and diversity across 1000 classes in a single forward pass.
- Truncation offers a simple, monotone quality/variety control.
- Plain convolutional graph with stored statistics: deterministic, exports and runs everywhere.

### Weaknesses

- Training collapses eventually; models are picked before collapse, and stability measures cost
  quality.
- Very expensive training (TPU pods, batch 2048) and memory-hungry 1536-channel early layers.
- Lower diversity than likelihood or diffusion models at equal fidelity; truncation reduces
  variety further; structured classes (crowds, unaligned human faces) remain poor and class
  leakage occurs.

## SiNND

```sinnd
import std.nn

layer SpectralNorm(w: [O, K]; eps: float = 1e-6) -> (y: [O, K]) {
    """
    Spectral normalization at test time: one power iteration from the stored left singular
    vector estimate u (no update), σ = v Wᵀ uᵀ, weight divided by σ.
    """
    state u: [1, O]
    vu = u * w
    v = L2Normalize(vu; eps)
    uv = v * w'
    u_new = L2Normalize(uv; eps)
    sigma = Sum(uv .* u_new)
    y = w ./ sigma
}

layer SNConv(x: [N, C, H, W]; out: int, kernel: int = 3, use_bias: bool = true)
    -> (y: [N, out, H, W]) {
    """Spectrally normalized convolution with 'same' padding."""
    param weight: [out, C, kernel, kernel]
    normalized = Reshape(SpectralNorm(Reshape(weight, [out, C * kernel * kernel])),
                         [out, C, kernel, kernel])
    if use_bias {
        param bias: [out]
        y = Convolve(x, normalized, bias, pad=kernel ÷ 2)
    } else {
        y = Convolve(x, normalized, pad=kernel ÷ 2)
    }
}

layer SNLinear(x: [B, I]; out: int, use_bias: bool = true) -> (y: [B, out]) {
    """Spectrally normalized dense layer, weight [out, I]."""
    param weight: [out, I]
    h = x * SpectralNorm(weight)'
    if use_bias {
        param bias: [out]
        y = h .+ bias
    } else {
        y = h
    }
}

layer ConditionalBatchNorm(x: [N, C, H, W], condition: [N, E]; eps: float = 1e-5)
    -> (y: [N, C, H, W]) {
    """
    Class-conditional batch normalization (ccbn): normalization with the stored statistics, then
    a per-sample gain 1 + G(condition) and bias B(condition) from linear projections of the
    shared class embedding concatenated with a chunk of z.
    """
    state stored_mean: [C]
    state stored_var: [C]
    gain = Reshape(SNLinear(condition, out=C, use_bias=false) .+ 1.0, [N, C, 1, 1])
    bias = Reshape(SNLinear(condition, out=C, use_bias=false), [N, C, 1, 1])
    normalized = (x .- Reshape(stored_mean, [C, 1, 1])) ./
        Reshape(sqrt(stored_var .+ eps), [C, 1, 1])
    y = normalized .* gain .+ bias
}

layer GBlock(x: [N, C, H, W], condition: [N, E]; out: int) -> (y: [N, out, 2H, 2W]) {
    """
    Generator residual block: ccbn, ReLU, nearest 2x upsampling, 3x3 convolution, ccbn, ReLU,
    3x3 convolution; the shortcut upsamples and applies a 1x1 convolution.
    """
    h = Resize(ReLU(ConditionalBatchNorm(x, condition)), scale=2)
    h = SNConv(h; out)
    h = SNConv(ReLU(ConditionalBatchNorm(h, condition)); out)
    y = h + SNConv(Resize(x, scale=2); out, kernel=1)
}

layer SelfAttention(x: [N, C, H, W]) -> (y: [N, C, H, W]) {
    """
    SAGAN self-attention: queries θ (C/8), keys φ (C/8) and values g (C/2) from 1x1
    convolutions, keys and values max-pooled 2x2, output 1x1 convolution scaled by a learned γ
    (initialized to 0) and added to the input.
    """
    let P = H * W
    theta = Reshape(SNConv(x, out=C / 8, kernel=1, use_bias=false), [N, C / 8, P])
    phi = Reshape(MaxPool(SNConv(x, out=C / 8, kernel=1, use_bias=false), kernel=2),
                  [N, C / 8, P / 4])
    g = Reshape(MaxPool(SNConv(x, out=C / 2, kernel=1, use_bias=false), kernel=2),
                [N, C / 2, P / 4])
    beta = Softmax(Transpose(theta) * phi, axis=-1)                    # [N, P, P/4]
    o = SNConv(Reshape(g * Transpose(beta), [N, C / 2, H, W]), out=C, kernel=1, use_bias=false)
    param gamma: []
    y = o .* gamma + x
}

model BigGAN(z: [N, 120], @dtype(:int64) label: [N]; ch: int = 96, classes: int = 1000,
             shared_dim: int = 128) -> (img: [N, 3, 128, 128]) {
    """
    BigGAN generator for ImageNet 128x128 (BigGAN-PyTorch, G_ch 96): shared class embedding,
    hierarchical latent split into six chunks of 20 (one for the input projection, one per
    block), five residual up-blocks with class-conditional batch normalization, self-attention
    at 64x64, BN, ReLU, 3x3 convolution and tanh. Batch statistics are the stored ones.
    """
    shared = Embedding(label, num=classes, dim=shared_dim)
    chunks = Split(z, (20, 20, 20, 20, 20, 20), axis=1)
    h = Reshape(SNLinear(chunks[0], out=16 * ch * 16), [N, 16 * ch, 4, 4])
    for (i, width) in enumerate((16, 8, 4, 2, 1)) {
        h = GBlock(h, Concat(shared, chunks[i + 1], axis=1), out=width * ch)
        if width == 2 {
            h = SelfAttention(h)
        }
    }
    img = Tanh(SNConv(ReLU(BatchNorm(h)), out=3))
}

layer DBlock(x: [N, C, H, W]; out: int, down: bool = true, preactivation: bool = true)
    -> (y: [N, out, Ho, Wo]) {
    """
    Discriminator residual block (wide): optional pre-activation ReLU, two 3x3 convolutions with
    ReLU between, 2x2 average pooling; the shortcut is a 1x1 convolution (before the pooling in
    pre-activation blocks, after it in the first block) or the identity.
    """
    let Ho = ifelse(down, H ÷ 2, H)
    let Wo = ifelse(down, W ÷ 2, W)
    if preactivation {
        h = SNConv(ReLU(x); out)
    } else {
        h = SNConv(x; out)
    }
    h = SNConv(ReLU(h); out)
    if down && preactivation {
        y = AvgPool(h, kernel=2) + AvgPool(SNConv(x; out, kernel=1), kernel=2)
    } else if down {
        y = AvgPool(h, kernel=2) + SNConv(AvgPool(x, kernel=2); out, kernel=1)
    } else {
        y = h + x
    }
}

model BigGANDiscriminator(x: [N, 3, 128, 128], @dtype(:int64) label: [N]; ch: int = 96,
                          classes: int = 1000) -> (logits: [N, 1]) {
    """
    BigGAN projection discriminator for 128x128 (D_ch 96): six residual blocks (five
    downsampling) with self-attention at 64x64, ReLU, global sum pooling, a linear output plus the
    inner product of the pooled features with a class embedding.
    """
    h = DBlock(x, out=ch, preactivation=false)
    h = SelfAttention(h)
    for width in (2, 4, 8, 16) {
        h = DBlock(h, out=width * ch)
    }
    h = DBlock(h, out=16 * ch, down=false)
    features = Sum(ReLU(h), axes=(2, 3))                              # [N, 16 ch]
    param embed: [classes, 16 * ch]
    embedded = Gather(SpectralNorm(embed), label)
    logits = SNLinear(features, out=1) .+ Reshape(Sum(embedded .* features, axes=(1,)), [N, 1])
}
```

- **Fidelity:** faithful: generator `BigGAN` (70,433,988 parameters, including the 128,000 of the
  shared embedding; the paper reports 70.4M) and discriminator `BigGANDiscriminator` (87,982,370
  parameters, paper 88.0M) of BigGAN-PyTorch at 128x128 (`launch_BigGAN_bs256x8.sh`: ch 96,
  `--hier --dim_z 120 --shared_dim 128`, attention at 64, `SN_eps 1e-6`), in eval mode. Spectral
  normalization is written as at test time: one power iteration from the stored `u` (a state)
  without updating it, `σ = v Wᵀ uᵀ`. BatchNorm uses the stored statistics (`--G_eval_mode`). With
  random weights the export matches an own torch transcription of `BigGAN.py` and `layers.py` within
  4.9e-6 (G) and 2.5e-6 (D). The truncated normal sampling of `z`, the EMA weights and the training
  losses are left out (`z` is an input). Compute counted with `FlopCounterMode` on the
  transcription.
- **Std ops:** `Convolve`, `MatMul`, `Embedding`, `Gather`, `Split`, `Concat`, `Resize`,
  `MaxPool`, `AvgPool`, `Softmax`, `BatchNorm`, `L2Normalize`, `ReLU`, `Tanh`, `Sum`,
  `sqrt`, `Reshape`, `Transpose`.
- **Local layers:** `SpectralNorm`, `SNConv`, `SNLinear`, `ConditionalBatchNorm`, `GBlock`,
  `SelfAttention`, `DBlock`.
- **ONNX:** both models export with `sinnd-onnx`.

## References

- **Paper:** Andrew Brock, Jeff Donahue, Karen Simonyan, "Large scale GAN training for high
  fidelity natural image synthesis", ICLR 2019, <https://arxiv.org/abs/1809.11096>
- **Code:** <https://github.com/ajbrock/BigGAN-PyTorch> (author's PyTorch code); pre-trained TF Hub
  generators <https://tfhub.dev/s?q=biggan>
- **Reference implementation:** `Generator`, `Discriminator` in
  <https://github.com/ajbrock/BigGAN-PyTorch/blob/master/BigGAN.py> and `layers.py`
