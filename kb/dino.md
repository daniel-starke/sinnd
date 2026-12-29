---
name: DINO
aliases: [self-distillation with no labels, DINOv2, DINOv3]
authors: [Mathilde Caron, Hugo Touvron, Ishan Misra, Hervé Jégou, Julien Mairal, et al.]
organization: [Facebook AI Research, Inria, Sorbonne University]
published: 2021-04-29
venue: ICCV 2021
field: vision/self-supervised
fields: [vision/classification, vision/segmentation, vision/dense]
tags: [transformer, vit, self-supervised, self-distillation, momentum-encoder, multi-crop, pre-training]
parameters:
  ViT-S/16 backbone: 21.7M
  ViT-B/16 backbone: 85.8M
  DINO head (65536 prototypes): 22.4M
  DINOv2 ViT-g/14: 1.1B
  DINOv3 ViT-7B: 6.7B
license: Apache 2.0 (code and weights)
sinnd: faithful
---

# DINO

Self-distillation with no labels: a student network is trained to match the output distribution
of a momentum teacher (an exponential moving average of the student) on different crops of the
same image, with centering and sharpening of the teacher output to avoid collapse. With vision
transformers, DINO features reach 78.3% ImageNet k-NN accuracy with a small ViT and show object
segmentations in their attention maps; DINOv2 and DINOv3 scaled the recipe into general-purpose
frozen vision encoders.

## Purpose and applications

DINO studies whether self-supervised pre-training gives vision transformers properties that
supervised training does not. It is a simple, label-free method without negative pairs,
predictors or batch normalization. DINO and its successors provide frozen features for k-NN and
linear classification, retrieval, copy detection, unsupervised object discovery and video object
segmentation; DINOv2 and DINOv3 encoders are the backbones of depth estimators (Depth Anything),
segmentation and robotics models and teachers of agglomerative models (RADIO). Not to be confused
with the DINO detector (DETR with improved denoising anchor boxes, see
[Deformable DETR](deformable-detr.md)).

## Key innovations

- **Self-distillation without labels**: student and teacher have the same architecture; the
  student minimizes the cross-entropy `-P_t log P_s` between softmax outputs of the teacher on one
  view and its own on another view, over `K` = 65536 output dimensions.
- **Momentum teacher**: the teacher weights are an EMA of the student weights (`λ` from 0.996 to
  1 with a cosine schedule) and the teacher gets no gradients; it works as a model ensemble that
  performs better than the student during training.
- **Centering and sharpening**: subtracting an EMA center `c` of the teacher outputs prevents one
  dimension from dominating, a low teacher temperature (0.04 to 0.07 against 0.1 for the
  student) prevents the uniform collapse; together they replace contrastive or clustering
  constraints.
- **Emerging properties**: the self-attention of the [CLS] token in the last block segments
  objects without supervision, and features are strong k-NN classifiers, especially with small
  patches (8x8).

## Architecture

The network `g = h(f)` is a backbone `f` (a ViT as in DeiT, or a ResNet-50) and a projection
head `h`: a 3-layer MLP with hidden size 2048 and GELU to a 256-dim bottleneck, l2
normalization, and a weight-normalized linear layer without bias onto `K` = 65536 outputs. The
whole system has no batch normalization. Training uses multi-crop: two global views (224x224)
go to both networks, several local views (96x96) only to the student; the loss sums the
cross-entropies of all pairs of a teacher view and a different student view. After training, the
head is dropped and the backbone output (the [CLS] token) is the feature. Reference variant:
ViT-S/16 on two global views.

| Stage | Operation | Output shape |
|---|---|---|
| Input | two global views of the same images | `[N, 3, 224, 224]` each |
| Batching | views concatenated | `[2N, 3, 224, 224]` |
| Backbone | ViT-S/16: patch embedding, [CLS] token, 12 blocks, LayerNorm, [CLS] output | `[2N, 384]` |
| Head | MLP 2048-2048-256, l2 normalization, weight-normalized linear | `[2N, 65536]` |
| Student | log-softmax at temperature 0.1 | `[2N, 65536]` |
| Teacher | same network with EMA weights, centering, softmax at temperature 0.07 | `[2N, 65536]` |
| Output | cross-entropy between teacher and student of different views | `[]` |

## Features

- Images at 224x224 (global crops) and 96x96 (local crops); position embeddings are interpolated
  bicubically for other resolutions.
- Backbone checkpoints of ViT-S/16, ViT-S/8, ViT-B/16, ViT-B/8, ResNet-50 and XCiT in the
  official repository, with full training checkpoints (including heads and teacher) and ONNX
  exports; loadable through `torch.hub`, timm and Hugging Face.
- Features are used frozen: k-NN (20 neighbors) and linear evaluation, retrieval, copy
  detection, patch features for segmentation and tracking.

## Compute and data

- **Training data:** ImageNet-1K training set without labels (about 1.28M images).
- **Training cost:** AdamW, batch 1024 on 16 GPUs for ViT-S/16, learning rate 0.0005 x batch / 256
  with 10 warm-up epochs and cosine decay, weight decay 0.04 to 0.4; the released ViT-S/16 ran 800
  epochs with 10 local crops. 100 epochs of ViT-S/16 with 2x224² + 10x96² crops take 24.2 hours
  on two 8-GPU machines (Table 8); a ViT-S/16 reaches 76.1% linear accuracy with two 8-GPU servers
  in 3 days.
- **Results:** ImageNet linear / k-NN top-1 (Table 2): ViT-S/16 77.0% / 74.5%, ViT-S/8 79.7% /
  78.3%, ViT-B/16 78.2% / 76.1%, ViT-B/8 80.1% / 77.4%; ResNet-50 75.3% / 67.5%. Fine-tuned on
  ImageNet (Table 6): ViT-S/16 81.5%, ViT-B/16 82.8%. DINOv2 ViT-g/14: 86.5% linear at 224
  (DINOv2 Table 4).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| ViT-S/8, ViT-B/16, ViT-B/8 | 2021 | Smaller patches (785 tokens) or the base width; better features, slower | — |
| DINO ResNet-50 | 2021 | ResNet-50 backbone with the same head and loss | [ResNet](resnet.md) |
| iBOT | 2021 | Adds masked image modeling: the student predicts the teacher's patch tokens at masked positions | — |
| DINOv2 | 2023 | DINO and iBOT losses with untied heads, Sinkhorn-Knopp centering, KoLeo regularizer; ViT-g/14 (1.1B) on the curated LVD-142M set, distilled into ViT-S/B/L | — |
| DINOv2 with registers | 2023 | Extra register tokens remove high-norm artifact tokens in the attention maps | [Vision Transformer](vision-transformer.md) |
| DINOv3 | 2025 | ViT-7B with axial RoPE on LVD-1689M, Gram anchoring against degrading dense features, distilled family | — |

## Lineage

- **Predecessors:** BYOL and MoCo (momentum encoder), SwAV (multi-crop, head design,
  Sinkhorn-Knopp), knowledge distillation, [Vision Transformer](vision-transformer.md),
  [DeiT](deit.md).
- **Successors:** iBOT, DINOv2, DINOv3; [I-JEPA](jepa.md) (prediction in representation space
  without views), DINOv2 as backbone and teacher of [RADIO](radio.md) and
  [Depth Anything](depth-anything.md).

## Strengths and weaknesses

### Strengths

- Simple: one cross-entropy, no negatives, no predictor, no batch normalization; works across
  batch sizes thanks to the EMA center.
- Strong frozen features: ViT-S/16 k-NN 74.5% against 64.4% to 66.6% for MoCo v2, SwAV and BYOL
  with the same backbone (Table 2).
- Attention maps carry object segmentations, useful for unsupervised discovery and tracking.

### Weaknesses

- Relies on hand-crafted augmentations and multi-crop, which bias the features toward invariances
  of those augmentations.
- Training cost: two networks, many crops and a 65536-way head (22.4M parameters, as large as the
  ViT-S backbone).
- Sensitive to the teacher temperature, momentum and centering; unstable without them (collapse).

## SiNND

```sinnd
import std.nn

layer EncoderBlock(x: [N, T, D]; heads: int) -> (y: [N, T, D]) {
    """Pre-norm ViT block of DeiT with LayerNorm epsilon 1e-6 and MLP ratio 4."""
    x = x + MultiHeadAttention(LayerNorm(x, eps=1e-6); heads)
    y = x + MLP(LayerNorm(x, eps=1e-6), hidden=4D)
}

layer Backbone(img: [N, 3, 224, 224]) -> (y: [N, 384]) {
    """Backbone f: ViT-S/16 (DeiT-S); the feature is the [CLS] token after the final LayerNorm."""
    param class_token: [1, 1, 384]
    param position: [1, 197, 384]
    x = PatchEmbed(img, dim=384, patch=16)
    x = Concat(Expand(class_token, [N, 1, 384]), x, axis=1) .+ position
    for i in 0:12 {
        x = EncoderBlock(x, heads=6)
    }
    y = LayerNorm(x, eps=1e-6)[:, 0]
}

layer DINOHead(x: [N, D]; out: int, hidden: int = 2048, bottleneck: int = 256) -> (y: [N, out]) {
    """
    Projection head h: 3-layer MLP with GELU, l2-normalized bottleneck, then a weight-normalized
    linear layer `g * v / |v|` without bias onto the `out` prototypes.
    """
    param v: [out, bottleneck]
    param g: [out, 1]
    h = Linear(GELU(Linear(GELU(Linear(x, out=hidden)), out=hidden)), out=bottleneck)
    h = L2Normalize(h)
    w = g .* v ./ Unsqueeze(sqrt(Sum(v .* v, axes=(1,))), axis=1)       # weight normalization
    y = h * w'
}

layer Network(img: [N, 3, 224, 224]; out: int) -> (y: [N, out]) {
    """Network g = h(f) of student and teacher."""
    y = DINOHead(Backbone(img); out)
}

model DINO(x1: [N, 3, 224, 224], x2: [N, 3, 224, 224];
           out: int = 65536, student_temp: float = 0.1, teacher_temp: float = 0.07)
    -> (loss: []) {
    """
    DINO self-distillation with ViT-S/16 on two global views: student and teacher g = h(f) have
    the same architecture and different weights (the teacher is an EMA of the student). The
    teacher output is centered and sharpened; the loss is the cross-entropy between the teacher
    on one view and the student on the other.
    """
    state center: [1, out]
    "Center c of the teacher outputs, an EMA (momentum 0.9) of their batch mean."
    let student = Network(; out)
    let teacher = Network(; out)
    views = Concat(x1, x2, axis=0)                                     # [2N, 3, 224, 224]
    s = LogSoftmax(student(views) * (1 / student_temp))
    t = Softmax((teacher(views) .- center) * (1 / teacher_temp))      # centering, sharpening
    # cross-entropy between the teacher on one view and the student on the other
    a = Mean(Sum(t[0:N] .* s[N:end], axes=(1,)))
    b = Mean(Sum(t[N:end] .* s[0:N], axes=(1,)))
    loss = -(a + b) / 2
}
```

- **Fidelity:** faithful: the forward pass of DINO pre-training with `vit_small` (ViT-S/16) and
  `DINOHead` on the two global crops, as the official code with the released ViT-S/16 settings
  (out_dim 65536, `norm_last_layer` false, teacher temperature 0.07 after warm-up). Each of student
  and teacher has 44,017,792 parameters (backbone 21,665,664, head 22,352,128), 88,035,584 together;
  the center is a `state`. With the same weights, the ONNX export matches a transcription of the
  official forward pass and `DINOLoss` (difference 2e-6 on a loss of 11.09). Left out: the local
  crops (the student also sees eight to ten 96x96 views, with interpolated position embeddings), the
  EMA updates of teacher and center, the teacher temperature warm-up, and stochastic depth. The
  official code runs student and teacher on the concatenated views and chunks the outputs, as here.
- **Std ops:** `PatchEmbed`, `MultiHeadAttention`, `MLP`, `LayerNorm`, `Linear`, `GELU`,
  `L2Normalize`, `Softmax`, `LogSoftmax`, `Concat`, `Expand`, `Unsqueeze`, `Sum`, `Mean`, `sqrt`.
- **Local layers:** `EncoderBlock`, `Backbone`, `DINOHead` (l2 normalization and weight
  normalization), `Network`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Mathilde Caron, Hugo Touvron, Ishan Misra, Hervé Jégou, Julien Mairal, Piotr
  Bojanowski, Armand Joulin, "Emerging properties in self-supervised vision transformers", ICCV
  2021. <https://arxiv.org/abs/2104.14294>
- **Code:** <https://github.com/facebookresearch/dino>
- **Reference implementation:** timm `vit_small_patch16_224.dino`
  <https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/vision_transformer.py>
- **Further reading:** Maxime Oquab, Timothée Darcet, Théo Moutakanni et al., "DINOv2: learning
  robust visual features without supervision", TMLR 2024, <https://arxiv.org/abs/2304.07193>;
  Oriane Siméoni, Huy V. Vo, Maximilian Seitzer et al., "DINOv3", 2025,
  <https://arxiv.org/abs/2508.10104>; Jinghao Zhou et al., "iBOT: image BERT pre-training with
  online tokenizer", ICLR 2022, <https://arxiv.org/abs/2111.07832>
