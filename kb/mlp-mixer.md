---
name: MLP-Mixer
aliases: [Mixer, Mixer-B/16, Mixer-L/16, Mixer-H/14]
authors: [Ilya Tolstikhin, Neil Houlsby, Alexander Kolesnikov, Lucas Beyer, Xiaohua Zhai, et al.]
organization: [Google Research, Brain Team]
published: 2021-05-04
venue: NeurIPS 2021
field: vision/classification
tags: [mlp, token-mixing, channel-mixing, patch-embedding, attention-free, large-scale-pre-training]
parameters:
  Mixer-S/16: 18M
  Mixer-B/16: 59M
  Mixer-L/16: 207M
  Mixer-H/14: 431M
license: Apache-2.0
sinnd: faithful
---

# MLP-Mixer

An image classifier built only from multi-layer perceptrons: after a ViT-style patch embedding,
each Mixer layer applies one MLP across the patches (token mixing) and one across the channels
(channel mixing), with LayerNorm and skip connections. It uses neither convolutions nor
attention, yet with large-scale pre-training it comes close to ViT and big CNNs (87.94% ImageNet
top-1 for Mixer-H/14 pre-trained on JFT-300M) at a high throughput.

## Purpose and applications

The paper tests whether convolutions or attention are needed at all for strong image recognition
given enough data and a modern training setup. Mixer separates per-location operations (channel
mixing, like 1x1 convolutions) from cross-location operations (token mixing, a single
full-receptive-field kernel shared by all channels). It is used mainly as an image classification
and transfer-learning backbone and as a reference point for the "MLP-like" family (ResMLP, gMLP)
and attention-free token mixers.

## Key innovations

- **Token-mixing MLP**: an MLP applied to each column of the `S x C` token table (one channel
  across all `S` patches), shared by all channels; it mixes spatial information globally with a
  learned, input-independent kernel.
- **Channel-mixing MLP**: an MLP applied to each row (one patch across all channels), shared by
  all patches.
- **Linear cost in the image size**: the token-mixing width `DS` is chosen independently of the
  number of patches, so the cost grows linearly with the number of pixels, unlike ViT's quadratic
  attention.

## Architecture

A per-patch linear projection (a convolution with kernel and stride `P`) maps the image to `S`
tokens of `C` channels. `L` identical Mixer layers follow (Eq. 1):
`U = X + W2 σ(W1 LayerNorm(X)ᵀ)ᵀ` (token mixing, hidden width `DS`) and
`Y = U + W4 σ(W3 LayerNorm(U))` (channel mixing, hidden width `DC`), with `σ` = GELU. There are no
position embeddings: the token-mixing MLPs are sensitive to the order of the tokens. A final
LayerNorm, global average pooling over the tokens and a linear classifier end the network (the
classifier is zero-initialized in the reference). Reference variant: Mixer-B/16 at 224x224
(`L = 12`, `C = 768`, `S = 196`, `DS = 384`, `DC = 3072`).

| Stage | Operation | Output shape |
|---|---|---|
| Input | RGB image | `[N, 3, 224, 224]` |
| Patch embedding | conv 16x16/16, 768 | `[N, 196, 768]` |
| Mixer layers | 12 x (token-mixing MLP 196→384→196, channel-mixing MLP 768→3072→768) | `[N, 196, 768]` |
| Head | LayerNorm, average over tokens | `[N, 768]` |
| Output | linear | `[N, classes]` |

## Features

- RGB input at 224x224 for pre-training, fine-tuning at 448 (Table 2); a resolution change alters
  the number of patches and so the shape of the token-mixing MLPs, which the paper handles by
  widening `DS` and initializing the new weights block-diagonally.
- Only matrix multiplications, transposes, LayerNorm and GELU: high throughput on accelerators
  (Mixer-H/14 runs 2.5 times faster than ViT-H/14 in Table 2).
- Code and checkpoints (ImageNet, ImageNet-21k) in the official repository (JAX/Flax); timm
  (`mixer_b16_224`, `mixer_l16_224`).

## Compute and data

- **Training data:** ImageNet (1.3M images), ImageNet-21k (14M images, 21k classes) or JFT-300M
  (proprietary, 300M images, 18k classes) for pre-training; fine-tuning on ImageNet, CIFAR, Pets,
  Flowers and VTAB-1k.
- **Training cost:** pre-training at 224 with Adam (β = 0.9, 0.999), 10k warm-up steps and linear
  decay, batch 4,096, weight decay and gradient clipping at norm 1; RandAugment, mixup, dropout
  and stochastic depth on ImageNet and ImageNet-21k. Fine-tuning with momentum SGD, batch 512.
- **Results:** ImageNet top-1: Mixer-B/16 76.44% trained from scratch on ImageNet and 80.64%
  with ImageNet-21k pre-training (at 224); Mixer-L/16 84.15% with ImageNet-21k pre-training and
  Mixer-H/14 87.94% with JFT-300M pre-training (fine-tuned at 448), 0.5% below ViT-H/14.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Mixer-S/32, S/16, B/32, B/16, L/32, L/16, H/14 | 2021 | 8, 8, 12, 12, 24, 24, 32 layers; `C` = 512 to 1280; patch 32, 16 or 14 | — |
| ResMLP | 2021 | Single linear layer for token mixing, Affine (per-channel scale and shift) instead of LayerNorm, layer-scale-like post-normalization; trained on ImageNet only with the DeiT recipe | — |
| gMLP | 2021 | One MLP block per layer with a Spatial Gating Unit: half the channels gate a linear projection across tokens of the other half; gMLP-B 81.6% on ImageNet | — |

## Lineage

- **Predecessors:** [Vision Transformer](vision-transformer.md) (patch embedding, layer layout,
  pre-training setup), [Network in Network](network-in-network.md) (1x1 channel mixing),
  depthwise separable convolutions of [Xception](xception.md) and [MobileNet](mobilenet.md)
  (separate spatial and channel mixing).
- **Successors:** ResMLP, gMLP, all-MLP time-series models such as [TSMixer](tsmixer.md).

## Strengths and weaknesses

### Strengths

- Very simple: only MLPs, LayerNorm and transposes; no attention, no convolutions beyond the
  patch projection.
- Cost linear in the number of patches; high inference throughput.
- Scales well with pre-training data: the gap to ViT shrinks with dataset size.

### Weaknesses

- Overfits on small data: 3% behind ViT-B/16 when trained on ImageNet alone.
- Token-mixing weights depend on the number of patches, so the input resolution is fixed per
  model; a new resolution needs reshaped weights.
- The spatial kernel is static (input-independent), unlike attention.

## SiNND

```sinnd
import std.nn

layer MixerLayer(x: [N, S, C]; tokens_hidden: int, channels_hidden: int) -> (y: [N, S, C]) {
    """Token-mixing MLP over the columns of X, then channel-mixing MLP over its rows (Eq. 1)."""
    u = x + MLP(LayerNorm(x, eps=1e-6)', hidden=tokens_hidden)'
    y = u + MLP(LayerNorm(u, eps=1e-6), hidden=channels_hidden)
}

model MLPMixer(img: [N, 3, 224, 224]; classes: int = 1000, patch: int = 16, dim: int = 768,
               depth: int = 12, tokens_hidden: int = 384, channels_hidden: int = 3072)
    -> (logits: [N, classes]) {
    """Mixer-B/16: per-patch linear embedding, 12 Mixer layers, average pooling, classifier."""
    x = PatchEmbed(img; dim, patch)                          # [N, 196, 768]
    for i in 0:depth {
        x = MixerLayer(x; tokens_hidden, channels_hidden)
    }
    logits = Linear(Mean(LayerNorm(x, eps=1e-6), axes=(1,)), out=classes)
}
```

- **Fidelity:** faithful: Mixer-B/16 as the official Flax `MlpMixer` (59,880,472 parameters with
  the 1000-class head). Dropout and stochastic depth of training are left out.
- **Std ops:** `PatchEmbed`, `MLP` (GELU), `LayerNorm`, `Linear`, `Mean`.
- **Local layers:** `MixerLayer`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Ilya Tolstikhin, Neil Houlsby, Alexander Kolesnikov, Lucas Beyer, Xiaohua Zhai,
  Thomas Unterthiner, Jessica Yung, Andreas Steiner, Daniel Keysers, Jakob Uszkoreit, Mario
  Lucic, Alexey Dosovitskiy, "MLP-Mixer: an all-MLP architecture for vision", NeurIPS 2021.
  <https://arxiv.org/abs/2105.01601>
- **Code:** <https://github.com/google-research/vision_transformer>
- **Reference implementation:** timm `mixer_b16_224`
  <https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/mlp_mixer.py>
- **Further reading:** Hugo Touvron, Piotr Bojanowski, Mathilde Caron, Matthieu Cord, Alaaeldin
  El-Nouby et al., "ResMLP: feedforward networks for image classification with data-efficient
  training", 2021, <https://arxiv.org/abs/2105.03404>; Hanxiao Liu, Zihang Dai, David R. So,
  Quoc V. Le, "Pay attention to MLPs", NeurIPS 2021, <https://arxiv.org/abs/2105.08050>
