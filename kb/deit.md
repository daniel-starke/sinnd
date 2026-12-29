---
name: DeiT
aliases: [Data-efficient image Transformers, DeiT-Ti, DeiT-S, DeiT-B]
authors: [Hugo Touvron, Matthieu Cord, Matthijs Douze, Francisco Massa, Alexandre Sablayrolles, et al.]
organization: [Facebook AI, Sorbonne University]
published: 2020-12-23
venue: ICML 2021
field: vision/classification
tags: [transformer, attention, knowledge-distillation, distillation-token, patch-embedding, data-efficient-training]
parameters:
  DeiT-Ti: 5M
  DeiT-S: 22M
  DeiT-B: 86M
compute:
  DeiT-S: 4.6 GFLOPs @ 224²
  DeiT-B: 17.5 GFLOPs @ 224²
license: Apache-2.0
sinnd: faithful
---

# DeiT

Data-efficient image Transformers: the ViT architecture trained on ImageNet alone, on one 8-GPU
node in under three days, with a training recipe of strong augmentation and regularization and a
distillation token that learns from a convolutional teacher through attention. DeiT-B reached
83.1% top-1 without external data and up to 85.2% with distillation, which made vision
transformers practical without hundreds of millions of pre-training images.

## Purpose and applications

ViT needed JFT-300M or ImageNet-21k pre-training to beat convolutional networks. DeiT shows that
the same architecture, trained with the right recipe on ImageNet-1K only, is competitive with
convnets of similar size and throughput, and that a convnet teacher helps it further. Its recipe
became the default for supervised ViT training; DeiT checkpoints are common small and base ViT
backbones, and the distillation token is used to compress vision transformers.

## Key innovations

- **Distillation token**: a second learnable token next to the class token passes through all
  layers by self-attention; its output head is trained to reproduce the teacher, while the class
  head learns the true label. The two tokens converge to different vectors (cosine 0.06 at the
  input, 0.93 at the last layer), unlike two class tokens (0.999).
- **Hard-label distillation**: the teacher's argmax `y_t` is used as a label,
  `L = ½ CE(ψ(Z_s), y) + ½ CE(ψ(Z_s), y_t)`, which beats soft distillation for transformers; a
  convnet teacher (RegNetY-16GF) works better than a transformer teacher.
- **Data-efficient training recipe**: AdamW, RandAugment, Mixup, CutMix, random erasing, repeated
  augmentation, stochastic depth and label smoothing 0.1 for 300 epochs on ImageNet-1K.
- **Joint classifiers at test time**: the paper fuses the two heads by adding their softmax
  outputs; the official code averages the two logits.

## Architecture

The network is ViT without convolutions besides the patch projection: a 16x16 patch embedding,
then the class token and the distillation token are prepended and learned position embeddings
for all `196 + 2` tokens are added. Twelve pre-norm encoder layers follow (LayerNorm, multi-head
self-attention, LayerNorm, MLP with GELU of width `4D`), then a final LayerNorm. The class token
feeds the linear head, the distillation token the distillation head. The dimension per head is
fixed at 64; the variants differ only in width and head count. Reference variant: DeiT-S with
distillation (`D = 384`, 6 heads) at 224x224.

| Stage | Operation | Output shape |
|---|---|---|
| Input | RGB image | `[N, 3, 224, 224]` |
| Patch embedding | conv 16x16/16, 384 | `[N, 196, 384]` |
| Tokens | prepend class and distillation tokens, add position embeddings | `[N, 198, 384]` |
| Encoder | 12 layers: LN, MSA 6 heads, LN, MLP 1536; final LN | `[N, 198, 384]` |
| Heads | linear on the class token, linear on the distillation token | 2 x `[N, classes]` |
| Output | average of the two heads | `[N, classes]` |

## Features

- RGB input at 224x224; fine-tuning at 384x384 (DeiT-B↑384) interpolates the position
  embeddings.
- Throughput on one V100 GPU at 224x224: DeiT-Ti 2,536, DeiT-S 940, DeiT-B 292 images/s.
- Code and trained models in the official repository (PyTorch, built on timm).

## Compute and data

- **Training data:** ImageNet-1K only; transfer to CIFAR-10, CIFAR-100, Oxford Flowers,
  Stanford Cars and iNaturalist.
- **Training cost:** DeiT-B: 53 hours of pre-training (plus optionally 20 hours of fine-tuning
  at 384) on one node with 8 GPUs; 300 epochs by default, 1000 epochs for the longest runs. The
  teacher is a RegNetY-16GF (84M parameters, 82.9% top-1).
- **Results:** ImageNet top-1 at 224x224 without / with distillation (class + distillation
  heads): DeiT-Ti 72.2% / 74.5%, DeiT-S 79.8% / 81.2%, DeiT-B 81.8% / 83.4%; DeiT-B↑384 83.1% /
  84.5%, and 85.2% after 1000 epochs with distillation.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| DeiT-Ti, DeiT-S, DeiT-B | 2020 | Width 192/384/768 with 3/6/12 heads, 12 layers; DeiT-B is ViT-B | — |
| DeiT without distillation | 2020 | No distillation token, one head; ViT with the DeiT training recipe | [ViT](vision-transformer.md) |
| DeiT-B↑384 | 2020 | Fine-tuned at 384x384 with a teacher at the same resolution | — |
| CaiT | 2021 | Deeper image transformers with two architecture changes that let them improve with depth; 86.5% top-1 without external data | — |
| DeiT III | 2022 | Revised supervised ViT recipe built on a ResNet-50 recipe, with a simplified augmentation of 3 operations | — |

## Lineage

- **Predecessors:** [Vision Transformer](vision-transformer.md) (architecture), knowledge
  distillation, [RegNet](regnet.md) (teacher), timm training improvements.
- **Successors:** [Swin Transformer](swin-transformer.md) (follows its ImageNet-1K recipe),
  CaiT, DeiT III, [MAE](mae.md) and [DINO](dino.md) (ViT-S/B encoders), and the
  [Audio Spectrogram Transformer](audio-spectrogram-transformer.md), which starts from its weights.

## Strengths and weaknesses

### Strengths

- Competitive ViTs from ImageNet-1K alone with modest compute (one 8-GPU node).
- The distillation token transfers a convnet's inductive bias without changing inference cost
  beyond one token and one head.
- Simple: the ViT architecture is unchanged; the recipe carries over to other transformers.

### Weaknesses

- Needs a trained teacher for the best results and a long, augmentation-heavy recipe (repeated
  augmentation is crucial for stability).
- Inherits ViT's single-scale feature map and quadratic attention cost.

## SiNND

```sinnd
import std.nn

layer EncoderBlock(x: [N, T, D]; heads: int, hidden: int) -> (y: [N, T, D]) {
    """Pre-norm Transformer encoder layer of ViT."""
    x = x + MultiHeadAttention(LayerNorm(x, eps=1e-6); heads)
    y = x + MLP(LayerNorm(x, eps=1e-6); hidden)
}

model DeiT(img: [N, 3, 224, 224]; classes: int = 1000, dim: int = 384, depth: int = 12,
           heads: int = 6)
    -> (logits: [N, classes]) {
    """
    DeiT-S with distillation token: the class token learns from the labels, the distillation
    token from a teacher's hard labels; at inference the two heads are averaged.
    """
    param class_token: [1, 1, dim]
    param distillation_token: [1, 1, dim]
    param position: [1, 198, dim]
    patches = PatchEmbed(img; dim, patch=16)                       # [N, 196, 384]
    z = Concat(Expand(class_token, [N, 1, dim]), Expand(distillation_token, [N, 1, dim]),
               patches, axis=1) .+ position
    for i in 0:depth {
        z = EncoderBlock(z; heads, hidden=4dim)
    }
    z = LayerNorm(z, eps=1e-6)
    let head = Linear(; out=classes)
    let head_distillation = Linear(; out=classes)
    logits = (head(z[:, 0]) + head_distillation(z[:, 1])) / 2
}
```

- **Fidelity:** faithful: DeiT-S with distillation (`deit_small_distilled_patch16_224` of the
  official `models.py`), 22,436,432 parameters, in its inference form: the logits of the two heads
  averaged as in the official code. In training both heads are outputs and the teacher (a
  separate RegNetY-16GF) provides the distillation targets; the loss is not part of the model.
- **Std ops:** `PatchEmbed`, `MultiHeadAttention`, `MLP` (GELU), `LayerNorm`, `Concat`, `Expand`,
  `Linear`.
- **Local layers:** `EncoderBlock`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Hugo Touvron, Matthieu Cord, Matthijs Douze, Francisco Massa, Alexandre
  Sablayrolles, Hervé Jégou, "Training data-efficient image transformers & distillation through
  attention", ICML 2021. <https://arxiv.org/abs/2012.12877>
- **Code:** <https://github.com/facebookresearch/deit>
- **Reference implementation:** official `models.py`
  <https://github.com/facebookresearch/deit/blob/main/models.py>
- **Further reading:** Hugo Touvron, Matthieu Cord, Alexandre Sablayrolles, Gabriel Synnaeve,
  Hervé Jégou, "Going deeper with image transformers" (CaiT), 2021,
  <https://arxiv.org/abs/2103.17239>; Hugo Touvron, Matthieu Cord, Hervé Jégou, "DeiT III:
  revenge of the ViT", 2022, <https://arxiv.org/abs/2204.07118>
