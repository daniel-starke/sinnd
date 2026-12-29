---
name: Vision Transformer
aliases: [ViT, ViT-B/16, ViT-L/16, ViT-H/14]
authors: [Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai, et al.]
organization: [Google Research, Brain Team]
published: 2020-10-22
venue: ICLR 2021
field: vision/classification
fields: [vision/self-supervised, vision/detection, vision/segmentation, multimodal]
tags: [transformer, attention, patch-embedding, class-token, layer-normalization, gelu, large-scale-pretraining]
parameters:
  ViT-B/16: 86M
  ViT-L/16: 307M
  ViT-H/14: 632M
compute:
  ViT-B/16: 55.4 GFLOPs @ 384²
  ViT-L/16: 190.7 GFLOPs @ 384²
license: Apache-2.0
sinnd: faithful
---

# Vision Transformer

A standard Transformer encoder applied to a sequence of image patches: the image is cut into
16x16 patches, each is linearly embedded, a class token and position embeddings are added, and
the class token's output classifies the image. Pre-trained on 14M to 300M images, it matched or
beat the best convolutional networks with less pre-training compute, and became the base
architecture of most later vision and multimodal models.

## Purpose and applications

Built to test how far a Transformer with almost no image-specific inductive bias goes when
trained at scale. Convolutions build in locality and translation equivariance; ViT has to learn
them, so it underperforms ResNets on ImageNet alone but wins with ImageNet-21k or JFT-300M
pre-training. Today ViTs are the backbone of image classifiers, self-supervised encoders (MAE,
DINO), detection and segmentation models, CLIP-style image encoders and the vision towers of
multimodal language models.

## Key innovations

- **Images as patch sequences**: an `H x W` image becomes `N = HW / P²` flattened `P x P`
  patches, projected to the model width `D` by one trainable linear map (Eq. 1); the Transformer
  is used almost unchanged from NLP.
- **Class token and learned 1-D position embeddings**: a learnable `[class]` embedding is
  prepended as in BERT, and its final state, after a LayerNorm, is the image representation
  (Eq. 4); 2-D-aware position embeddings brought no gain.
- **Scale over inductive bias**: with enough pre-training data, the weaker prior wins; position
  embeddings are interpolated in 2-D to fine-tune at a higher resolution.

## Architecture

The patch embedding is a convolution with kernel and stride 16. The `[class]` token is
prepended and learned position embeddings are added. Each of the `L` encoder layers applies
LayerNorm, multi-head self-attention and a residual connection, then LayerNorm, an MLP with one
GELU hidden layer of width `4D` and a residual connection (pre-norm, Eq. 2 and 3). The class
token's output passes a final LayerNorm and the classification head: an MLP with one hidden layer
for pre-training, a single linear layer for fine-tuning. Reference variant: ViT-B/16 at 224x224
(`L = 12`, `D = 768`, 12 heads, MLP 3072).

| Stage | Operation | Output shape |
|---|---|---|
| Input | RGB image | `[N, 3, 224, 224]` |
| Patch embedding | conv 16x16/16, 768 | `[N, 196, 768]` |
| Tokens | prepend class token, add position embeddings | `[N, 197, 768]` |
| Encoder | 12 layers: LN, MSA 12 heads, LN, MLP 3072 | `[N, 197, 768]` |
| Head | LN of the class token | `[N, 768]` |
| Output | linear | `[N, classes]` |

## Features

- RGB input at 224x224 for pre-training; fine-tuning at higher resolutions (384, 512, 518) keeps
  the patch size and interpolates the position embeddings.
- Patch sizes 14, 16 and 32; the sequence length and cost grow with `1 / P²`.
- A hybrid variant feeds the feature map of a ResNet stage instead of raw patches.
- Pre-trained checkpoints (ImageNet-21k, JFT-300M fine-tuned on ImageNet) in the official
  JAX repository; torchvision (`vit_b_16`, `vit_b_32`, `vit_l_16`, `vit_l_32`, `vit_h_14`).

## Compute and data

- **Training data:** ImageNet (1.3M images), ImageNet-21k (14M images, 21k classes) and JFT-300M
  (303M images, 18k classes), de-duplicated against the test sets.
- **Training cost:** Adam with `β1 = 0.9`, `β2 = 0.999`, batch 4096, weight decay 0.1, linear
  warm-up and decay; fine-tuning with SGD momentum at batch 512. Pre-training ViT-H/14 on JFT-300M
  took 2.5k TPUv3-core-days, ViT-L/16 0.68k (JFT) and 0.23k (ImageNet-21k).
- **Results:** ImageNet top-1 after fine-tuning: ViT-H/14 (JFT-300M) 88.55%; ViT-L/16 87.76%
  (JFT-300M) and 85.30% (ImageNet-21k). ViT-B/16: 77.91% trained on ImageNet only, 83.97% with
  ImageNet-21k and 84.15% with JFT-300M pre-training.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| ViT-B, ViT-L, ViT-H | 2020 | 12/24/32 layers, width 768/1024/1280, MLP 3072/4096/5120, 12/16/16 heads; patch 14, 16 or 32 | — |
| Hybrid (R50+ViT) | 2020 | Patches taken from a ResNet feature map | — |
| DeiT | 2020 | Same architecture trained on ImageNet only; distillation token | [DeiT](deit.md) |
| Swin Transformer | 2021 | Hierarchical stages with shifted-window attention | [Swin Transformer](swin-transformer.md) |
| MAE, BEiT, DINO | 2021 | Self-supervised pre-training of ViT encoders | [MAE](mae.md) |
| ViT with registers | 2023 | Extra input tokens remove high-norm artifact tokens and smooth attention maps | — |
| ViT-5 | 2026 | Modernized ViT (normalization, position embeddings, registers, activation scaling, biases); ViT-5-Base 84.2% on ImageNet-1k | — |

## Lineage

- **Predecessors:** [Transformer](transformer.md) (encoder), [BERT](bert.md) (`[class]` token),
  [ResNet](resnet.md) and BiT (the convolutional baselines).
- **Successors:** [DeiT](deit.md), [Swin Transformer](swin-transformer.md),
  [MLP-Mixer](mlp-mixer.md), [MAE](mae.md), [BEiT](beit.md), [DINO](dino.md), [CLIP](clip.md),
  [DPT](dpt.md), [Segment Anything](segment-anything.md),
  [Diffusion Transformer](diffusion-transformer.md).

## Strengths and weaknesses

### Strengths

- Scales well with data and model size; less pre-training compute than ResNet baselines of equal
  accuracy in the paper.
- Global self-attention from the first layer; one uniform, simple architecture shared with NLP.
- Strong transfer to many tasks; the standard image encoder of multimodal models.

### Weaknesses

- Needs large pre-training datasets; trained on ImageNet alone it falls behind ResNets.
- Attention cost grows quadratically with the number of patches, so high resolutions and small
  patches are expensive.
- Single-scale feature map, less suited to dense prediction without extra necks.

## SiNND

```sinnd
import std.nn

layer EncoderBlock(x: [N, T, D]; heads: int, hidden: int) -> (y: [N, T, D]) {
    """Pre-norm Transformer encoder layer: `z + MSA(LN(z))`, then `z + MLP(LN(z))` (Eq. 2, 3)."""
    x = x + MultiHeadAttention(LayerNorm(x, eps=1e-6); heads)
    y = x + MLP(LayerNorm(x, eps=1e-6); hidden)
}

model VisionTransformer(img: [N, 3, 224, 224]; classes: int = 1000, patch: int = 16,
                        dim: int = 768, depth: int = 12, heads: int = 12, hidden: int = 3072)
    -> (logits: [N, classes]) {
    """ViT-B/16: patch embedding, [class] token, learned 1-D position embeddings (Eq. 1)."""
    let T = (224 / patch)^2 + 1
    param class_token: [1, 1, dim]
    param position: [1, T, dim]
    patches = PatchEmbed(img; dim, patch)                    # [N, 196, 768]
    z = Concat(Expand(class_token, [N, 1, dim]), patches, axis=1) .+ position
    for i in 0:depth {
        z = EncoderBlock(z; heads, hidden)
    }
    y = LayerNorm(z[:, 0], eps=1e-6)                                    # Eq. 4
    logits = Linear(y, out=classes)
}
```

- **Fidelity:** faithful: ViT-B/16 with the fine-tuning head (one linear layer), 86,567,656
  parameters as torchvision `vit_b_16`. Dropout is left out (0 in the reference). The final
  LayerNorm is applied to the class token only, which equals normalizing every token and then
  selecting it.
- **Std ops:** `PatchEmbed`, `MultiHeadAttention`, `MLP` (GELU), `LayerNorm`, `Concat`, `Expand`,
  `Linear`.
- **Local layers:** `EncoderBlock`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua
  Zhai, Thomas Unterthiner, Mostafa Dehghani, Matthias Minderer, Georg Heigold, Sylvain Gelly,
  Jakob Uszkoreit, Neil Houlsby, "An image is worth 16x16 words: Transformers for image
  recognition at scale", ICLR 2021. <https://arxiv.org/abs/2010.11929>
- **Code:** <https://github.com/google-research/vision_transformer>
- **Reference implementation:** torchvision `vit_b_16`
  <https://github.com/pytorch/vision/blob/main/torchvision/models/vision_transformer.py>
- **Further reading:** Timothée Darcet, Maxime Oquab, Julien Mairal, Piotr Bojanowski, "Vision
  Transformers need registers", 2023, <https://arxiv.org/abs/2309.16588>; Feng Wang, Sucheng Ren,
  Alan Yuille et al., "ViT-5: Vision Transformers for the mid-2020s", 2026,
  <https://arxiv.org/abs/2602.08071>
