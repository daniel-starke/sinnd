---
name: I-JEPA
aliases: [Image-based Joint-Embedding Predictive Architecture, JEPA, V-JEPA, V-JEPA 2]
authors: [Mahmoud Assran, Quentin Duval, Ishan Misra, Piotr Bojanowski, Pascal Vincent, et al.]
organization: [Meta AI (FAIR), McGill University, Mila, New York University]
published: 2023-01-19
venue: CVPR 2023
field: vision/self-supervised
fields: [vision/classification, vision/video, robotics]
tags: [transformer, vit, self-supervised, joint-embedding, predictive-architecture, masked-modeling, momentum-encoder, pre-training]
parameters:
  ViT-H/14 encoder: 630M
  I-JEPA ViT-H/14 predictor: 22.3M
  ViT-G/16 encoder: 1.0B
license: CC BY-NC 4.0 (code and weights)
sinnd: faithful
---

# I-JEPA

A joint-embedding predictive architecture for images: from the representation of one large
context block, a narrow predictor predicts the representations of several target blocks of the
same image, as given by a momentum target encoder. The loss lives in representation space, not
pixel space, and needs no hand-crafted view augmentations; a ViT-H/14 trained in under 72 hours
on 16 A100 GPUs reaches 79.3% ImageNet linear accuracy. V-JEPA and V-JEPA 2 carry the idea to
video and world models.

## Purpose and applications

Invariance-based methods (DINO, iBOT, SimCLR) learn semantic features from augmented views, but
the augmentations encode strong priors; generative methods (MAE, BEiT) need no views but predict
pixels or tokens, which gives less semantic features. I-JEPA, an instance of LeCun's
joint-embedding predictive architectures, predicts abstract representations of missing image
regions instead. It pre-trains ViT encoders for linear probing, low-shot classification and
low-level tasks such as object counting and depth prediction; V-JEPA trains video encoders and
V-JEPA 2 an action-conditioned world model for robot planning.

## Key innovations

- **Prediction in representation space**: the targets are the (layer-normalized) outputs of the
  target encoder at the target patches, so the model can ignore unpredictable pixel details; the
  loss is a smooth L1 (average L2 in the paper) between predicted and target patch
  representations.
- **Multi-block masking**: 4 target blocks of 15-20% of the image (aspect ratio 0.75 to 1.5) and
  one context block of 85-100% with the target regions removed; large targets and a large,
  spatially spread context make the representations semantic (Table 6).
- **Narrow predictor conditioned on positions**: a ViT of width 384 gets the context tokens and
  one mask token plus position embedding per target patch, once per target block.
- **Efficiency**: one view per image, the context encoder sees only the context patches; a
  ViT-H/14 needs less than 1200 GPU hours, over 2.5 times faster than a ViT-S/16 with iBOT.

## Architecture

Three networks: a context encoder `f_θ` and a target encoder `f_θ̄` (ViTs without class token,
fixed 2-D sin-cos position embedding, final LayerNorm) and a predictor `g_φ`. The target encoder
is an EMA of the context encoder (momentum 0.996 to 1) and gets no gradients. The target encoder
processes the whole image; its output is normalized over the feature dim and read at the 4 target
blocks. The context encoder processes only the patches of the context block. The predictor maps
the context tokens to width 384, adds its own sin-cos position embedding, appends a mask token
with the position of every target patch, runs 12 blocks, and projects the outputs at the target
positions back to the encoder width. Reference variant: ViT-H/14 at 224x224 (16x16 patches).

| Stage | Operation | Output shape |
|---|---|---|
| Input | image; context indices; indices of M = 4 target blocks | `[N, 3, 224, 224]`, `[N, K]`, `[M, N, P]` |
| Target encoder | ViT-H/14 on all patches, LayerNorm without affine | `[N, 256, 1280]` |
| Targets | patches of the target blocks, block-major | `[M * N, P, 1280]` |
| Context encoder | ViT-H/14 on the context patches only | `[N, K, 1280]` |
| Predictor | linear to 384, mask tokens per block, 12 blocks, linear to 1280 | `[M * N, P, 1280]` |
| Output | smooth L1 loss | `[]` |

## Features

- Pre-training on single 224x224 crops (448x448 for ViT-H/16-448) without color jitter, blur,
  flips or multi-crop; only random resized crops.
- Released full checkpoints (encoder, target encoder, predictor) of ViT-H/14 and ViT-H/16-448 on
  ImageNet-1K, ViT-H/14 and ViT-g/16 on ImageNet-22K, with configs and logs.
- The encoder (usually the target encoder) is used frozen with linear probes or attentive
  probes; the predictor can be probed to visualize what is predicted (Fig. 6).

## Compute and data

- **Training data:** ImageNet-1K (1.28M images, labels not used); ImageNet-22K for the larger
  models.
- **Training cost:** ViT-H/14 for 300 epochs at batch 2048 on 16 A100 80GB GPUs, under 72
  hours; AdamW, learning rate 2e-4 to 1e-3 over 40 warm-up epochs then cosine to 1e-6, weight
  decay 0.04 to 0.4, bfloat16 (official config).
- **Results:** ImageNet-1K linear top-1 (Table 1): ViT-H/14 79.3% (300 epochs), ViT-H/16 at 448
  81.1%, ViT-L/16 77.5%; MAE ViT-H/14 77.2% after 1600 epochs. With 1% of the labels (Table 2):
  ViT-H/14 73.3%, ViT-H/16 at 448 77.3%.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| ViT-H/16 at 448, ViT-G/16 | 2023 | Higher resolution or a larger encoder (ImageNet-22K); better semantic transfer | — |
| V-JEPA | 2024 | Video: 2x16x16 spatio-temporal patches, multi-block masking of tubes, ViT-L/H on 2M videos; frozen ViT-H/16 81.9% on Kinetics-400 | — |
| V-JEPA 2 | 2025 | Over 1M hours of video and images; action-conditioned predictor V-JEPA 2-AC for robot planning | — |
| data2vec | 2022 | Predicts averaged teacher layers at masked positions with mask tokens in the encoder | — |

## Lineage

- **Predecessors:** joint-embedding architectures with momentum encoders (BYOL,
  [DINO](dino.md)), masked image modeling ([MAE](mae.md), [BEiT](beit.md)), data2vec, LeCun's
  JEPA proposal (2022), [Vision Transformer](vision-transformer.md).
- **Successors:** V-JEPA, V-JEPA 2 and other JEPA-style world models.

## Strengths and weaknesses

### Strengths

- No hand-crafted augmentations or multiple views; one forward pass of the target encoder per
  image.
- More semantic off-the-shelf features than pixel-reconstruction methods: ViT-H/14 79.3% linear
  after 300 epochs against 77.2% for MAE after 1600 epochs (Table 1).
- Better than view-invariance methods on low-level tasks (object counting, depth; Table 4).

### Weaknesses

- Below the best augmentation-based methods on semantic linear probing at the same size (DINOv2
  and iBOT with large models).
- Depends on the masking strategy and the EMA target encoder to avoid collapse; target scale and
  context size need tuning (Table 6).
- Large models are needed for the best results; the official code and weights are
  non-commercial.

## SiNND

```sinnd
import std.nn

layer EncoderBlock(x: [N, T, D]; heads: int) -> (y: [N, T, D]) {
    """Pre-norm ViT block with LayerNorm epsilon 1e-6 and MLP ratio 4."""
    x = x + MultiHeadAttention(LayerNorm(x, eps=1e-6); heads)
    y = x + MLP(LayerNorm(x, eps=1e-6), hidden=4D)
}

layer SelectTokens(x: [N, L, D], indices: [N, K]) -> (y: [N, K, D]) {
    """Per-sample gather of the tokens at `indices` along the sequence, as a one-hot product."""
    picks = Where(Unsqueeze(indices, axis=-1) .== arange(L), 1.0, 0.0)    # [N, K, L]
    y = picks * x
}

layer Encoder(img: [N, 3, 224, 224], position: [1, 256, 1280], keep: [N, K] = nothing)
    -> (y) {
    """
    ViT-H/14 without class token: fixed 2-D sin-cos position embedding, only the patches at `keep`
    (all if `nothing`), 32 blocks, final LayerNorm.
    """
    x = PatchEmbed(img, dim=1280, patch=14) .+ position                # [N, 256, 1280]
    if !isnothing(keep) {
        x = SelectTokens(x, keep)                                      # [N, K, 1280]
    }
    for i in 0:32 {
        x = EncoderBlock(x, heads=16)
    }
    y = LayerNorm(x, eps=1e-6)
}

layer Predictor(z: [N, K, 1280], position: [1, 256, 384], context: [N, K], blocks: [B, P];
                depth: int = 12)
    -> (y: [B, P, 1280]) {
    """
    Narrow ViT predictor: the context tokens, repeated per target block, and a mask token with the
    position of every target patch go through 12 blocks; the outputs at the target positions are
    projected back to the encoder width.
    """
    param mask_token: [1, 1, 384]
    let M = B / N
    table = Expand(position, [N, 256, 384])
    x = Linear(z, out=384) + SelectTokens(table, context)               # [N, K, 384]
    x = Reshape(Expand(Unsqueeze(x, axis=0), [M, N, K, 384]), [B, K, 384])
    t = mask_token .+ SelectTokens(Reshape(Expand(Unsqueeze(table, axis=0), [M, N, 256, 384]),
                                           [B, 256, 384]), blocks)     # [B, P, 384]
    x = Concat(x, t, axis=1)
    for i in 0:depth {
        x = EncoderBlock(x, heads=16)
    }
    y = Linear(LayerNorm(x, eps=1e-6)[:, K:end], out=1280)
}

model IJEPA(img: [N, 3, 224, 224], @dtype(:int64) context: [N, K],
            @dtype(:int64) targets: [M, N, P])
    -> (loss: []) {
    """
    I-JEPA ViT-H/14 pre-training: the context encoder sees the patches of one context block, the
    predictor (width 384, 12 blocks) predicts the representations of M target blocks, and the
    target encoder (an EMA of the context encoder, no gradient) gives the targets from the full
    image. Indices are patch positions of the 16x16 grid.
    """
    state position: [1, 256, 1280]
    "Fixed 2-D sin-cos position embedding of the encoders."
    state predictor_position: [1, 256, 384]
    "Fixed 2-D sin-cos position embedding of the predictor."
    let target_encoder = Encoder
    let context_encoder = Encoder
    blocks = Reshape(targets, [M * N, P])                              # block-major, as the code
    # targets: target encoder output, layer-normalized without affine, at the target blocks
    h = target_encoder(img, position)                                  # [N, 256, 1280]
    h = LayerNorm(h, affine=false)
    h = SelectTokens(Reshape(Expand(Unsqueeze(h, axis=0), [M, N, 256, 1280]), [M * N, 256, 1280]),
                     blocks)                                           # [M * N, P, 1280]
    # prediction from the context block
    z = context_encoder(img, position, context)                        # [N, K, 1280]
    pred = Predictor(z, predictor_position, context, blocks)           # [M * N, P, 1280]
    d = pred - h
    loss = Mean(Where(abs(d) .< 1.0, 0.5 * d .* d, abs(d) - 0.5))      # smooth L1
}
```

- **Fidelity:** faithful: the pre-training forward pass of `in1k_vith14_ep300.yaml` (`vit_huge`,
  patch 14, predictor width 384 and depth 12 with 16 heads) as the official code: 630,434,560
  parameters per encoder and 22,279,424 for the predictor, 1,283,148,544 in total, plus the fixed
  sin-cos tables as `state`. The context and target blocks are inputs (`context` with K patch
  indices, `targets` with P indices per block), since the mask collator samples them outside the
  network; as in the code, all blocks of a batch have the same size. The per-sample `torch.gather`
  is a one-hot product (`SelectTokens`). A copy reduced to width 64 (predictor 32), 2 blocks each
  and 4 heads, exported with `sinnd-onnx`, matches a transcription of the official forward pass and
  loss (difference 2e-9). Left out: the EMA update, stochastic depth, the mask sampling.
- **Std ops:** `PatchEmbed`, `MultiHeadAttention`, `MLP`, `LayerNorm`, `Linear`, `Where`,
  `arange`, `Unsqueeze`, `Expand`, `Reshape`, `Concat`, `Mean`, `abs`.
- **Local layers:** `EncoderBlock`, `SelectTokens`, `Encoder`, `Predictor`.
- **ONNX:** exports with `sinnd-onnx`; with weights the file exceeds the 2 GB protobuf limit
  (1.28B parameters), so the full model exports only with `--weights inputs`.

## References

- **Paper:** Mahmoud Assran, Quentin Duval, Ishan Misra, Piotr Bojanowski, Pascal Vincent,
  Michael Rabbat, Yann LeCun, Nicolas Ballas, "Self-supervised learning from images with a
  joint-embedding predictive architecture", CVPR 2023. <https://arxiv.org/abs/2301.08243>
- **Code:** <https://github.com/facebookresearch/ijepa>
- **Reference implementation:** Hugging Face Transformers `IJepaModel`
  <https://huggingface.co/docs/transformers/model_doc/ijepa>
- **Further reading:** Adrien Bardes, Quentin Garrido, Jean Ponce et al., "Revisiting feature
  prediction for learning visual representations from video", 2024,
  <https://arxiv.org/abs/2404.08471>; Mido Assran, Adrien Bardes, David Fan et al., "V-JEPA 2:
  self-supervised video models enable understanding, prediction and planning", 2025,
  <https://arxiv.org/abs/2506.09985>
