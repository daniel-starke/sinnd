---
name: RADIO
aliases: [AM-RADIO, Agglomerative Vision Foundation Model, RADIOv2.5, C-RADIO, C-RADIOv3, C-RADIOv4, E-RADIO]
authors: [Mike Ranzinger, Greg Heinrich, Jan Kautz, Pavlo Molchanov]
organization: [NVIDIA]
published: 2023-12-10
venue: CVPR 2024
field: vision/self-supervised
fields: [vision/classification, vision/segmentation, multimodal]
tags: [transformer, vit, knowledge-distillation, multi-teacher, agglomerative, foundation-model, cpe]
parameters:
  AM-RADIO ViT-H/16: 653M
  C-RADIOv3-g backbone: 1.16B
  C-RADIOv3-g adaptors (4 teachers): 71.3M
  C-RADIOv3-H: 653M
  C-RADIOv4-SO400M: 412M
  C-RADIOv4-H: 631M
license: NVIDIA Open Model License (C-RADIO weights), NVIDIA Source Code License-NC (code, RADIO weights)
sinnd: faithful
---

# RADIO

Agglomerative vision foundation models: one ViT student is distilled, without labels, from
several frozen teachers at once (CLIP, DINOv2, SAM, later SigLIP2, DINOv3, SAM3), with a small
MLP adaptor per teacher on a teacher-specific summary token and on the patch tokens. The student
matches or beats each teacher in its own domain (zero-shot classification, k-NN, segmentation,
vision-language models), works at any resolution through cropped position embeddings, and
replaces the vision encoder of downstream models in one forward pass.

## Purpose and applications

Vision foundation models specialize: CLIP aligns images with text, DINOv2 gives semantic dense
features, SAM gives fine-grained segmentation features. AM-RADIO (Reduce All Domains Into One)
merges them into a single backbone, so a system needs one encoder instead of several. RADIO
models serve as the vision encoders of VLMs (e.g. Llama Nemotron Nano VL), as backbones for
segmentation, depth and 3-D probing, as drop-in replacements of the SAM or SAM3 image encoder, and
for zero-shot classification with the CLIP teacher's text tower on top of the CLIP adaptor.

## Key innovations

- **Multi-teacher distillation without labels**: each teacher's summary vector (CLS or pooled
  token) is matched with a cosine loss, its spatial features with cosine plus smooth L1 after
  bilinear interpolation to the teacher's grid; teachers run on their own resolutions.
- **One summary token per teacher and adaptor heads**: the student has a CLS token per teacher
  plus registers; a small MLP adaptor per teacher maps the summary token and the patch tokens
  into that teacher's space, so the backbone features stay shared.
- **Cropped position embedding (CPE)**: the position table is sized for the largest input (2048
  pixels); training samples random crops of it and inference resizes it to the patch grid, so
  one model supports any resolution and aspect ratio.
- **RADIOv2.5 fixes**: multi-resolution training against "mode switching" (low resolution gave
  DINO-like, high resolution SAM-like features), mosaic augmentation, PHI-S teacher distribution
  balancing, and token compression for VLMs.

## Architecture

The released C-RADIOv3-g is a ViT-g/16 (width 1536, 40 blocks, 24 heads, MLP ratio 4) with a
linear patch embedding without bias, a CPE table of 128x128 positions, and 8 prefix tokens: the
summary tokens of DFN CLIP, SigLIP2, DINOv2 and SAM, then 4 registers. There is no final
LayerNorm. The backbone output is the concatenation of the CLIP, SigLIP2 and DINOv2 summary
tokens (SAM has no summary loss) and the patch tokens. Each teacher has two MLP v2 adaptors (the
torchhub checkpoint ships them): linear to 1520, two residual LayerNorm-GELU-linear blocks, and a
LayerNorm-GELU-linear projection to the teacher's width. Reference variant: C-RADIOv3-g at its
preferred resolution 512x512.

| Stage | Operation | Output shape |
|---|---|---|
| Input | RGB image in [0, 1], CLIP normalization | `[N, 3, 512, 512]` |
| Patch embedding | 16x16 patches, linear 768 → 1536 without bias | `[N, 1024, 1536]` |
| CPE | 128x128 table resized bilinearly to 32x32 and added | `[N, 1024, 1536]` |
| Prefix tokens | 4 summary tokens, 4 registers | `[N, 1032, 1536]` |
| Encoder | 40 pre-norm blocks, 24 heads | `[N, 1032, 1536]` |
| Backbone output | 3 summary tokens, patch tokens | `[N, 4608]`, `[N, 1024, 1536]` |
| Adaptors | per teacher, summary and features | e.g. CLIP `[N, 1024]`, `[N, 1024, 1280]` |

## Features

- Any resolution in steps of 16 pixels up to 2048 (C-RADIOv3); the model card names 512x512 as
  preferred. Images are expected in [0, 1]; the model normalizes them itself.
- Outputs a summary vector and spatial features; with adaptors, features in the spaces of the
  teachers (CLIP zero-shot classification with the teacher's text encoder, SAM mask decoding).
- Checkpoints of RADIO v1 to v2.5 (non-commercial), E-RADIO (efficient hybrid), C-RADIO,
  C-RADIOv3 B/L/H/g and C-RADIOv4 SO400M/H (commercially permissive) through torchhub and
  Hugging Face.

## Compute and data

- **Training data:** AM-RADIO: DataComp-1B images (best trade-off in the dataset ablation, Table
  2); C-RADIOv3: about 700M commercially usable images (NV-CC-Img-Text-Dataset, model card).
- **Training cost:** AM-RADIO: batch 1024 with cosine annealing; C-RADIOv3 was trained for 1M
  steps on 256 GPUs (world size 256 in the released config) with bfloat16.
- **Results:** AM-RADIO ViT-H/16 (Table 1): ImageNet-1K zero-shot 82.93% (through the DFN CLIP
  adaptor) and k-NN 86.06%, ADE20K linear probe 51.34 mIoU, Pascal VOC 84.71 mIoU, against 83.90%
  zero-shot and 48.68 ADE20K for its DFN CLIP-H/14 teacher.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| AM-RADIO (RADIO v1, v2) | 2023 | ViT-H/16 student of DFN CLIP, OpenAI CLIP, DINOv2 and SAM teachers; E-RADIO as an efficient hybrid backbone | — |
| RADIOv2.5 | 2024 | Multi-resolution training, mosaic augmentation, PHI-S balancing, SigLIP teacher; B/L/H/g sizes | — |
| C-RADIO | 2024 | ViT-H/16 trained on commercially usable data, under the NVIDIA Open Model License | — |
| C-RADIOv3 | 2025 | 1M training steps, PHI standardization, teachers DFN CLIP, SigLIP2, DINOv2, SAM; B/L/H/g | — |
| C-RADIOv4 | 2026 | Teachers SigLIP2, DINOv3 and SAM3; SO400M and H sizes, better any-resolution behavior, ViTDet windowed mode | — |

## Lineage

- **Predecessors:** knowledge distillation, multi-teacher distillation, [CLIP](clip.md),
  [DINO](dino.md) (DINOv2), [Segment Anything](segment-anything.md),
  [Vision Transformer](vision-transformer.md) with registers.
- **Successors:** C-RADIOv4; RADIO encoders inside VLMs and SAM3 replacements.

## Strengths and weaknesses

### Strengths

- One forward pass gives CLIP-, DINOv2- and SAM-like features; the student beats its teachers on
  several benchmarks (k-NN, ADE20K, VOC in AM-RADIO Table 1).
- Any resolution and aspect ratio through CPE; strong dense features at high resolution.
- Commercially usable C-RADIO weights and sizes from 90M to 1.2B parameters.

### Weaknesses

- Inherits the teachers' biases and artifacts; balancing teachers and resolutions needs care
  (mode switching, PHI-S).
- Zero-shot classification still needs the CLIP teacher's text encoder, and the adaptors add
  parameters (71M for C-RADIOv3-g).
- Training needs all teachers in the loop at their own resolutions, a large compute budget.

## SiNND

```sinnd
import std.nn

layer EncoderBlock(x: [N, T, D]; heads: int) -> (y: [N, T, D]) {
    """Pre-norm ViT block (timm) with LayerNorm epsilon 1e-6 and MLP ratio 4."""
    x = x + MultiHeadAttention(LayerNorm(x, eps=1e-6); heads)
    y = x + MLP(LayerNorm(x, eps=1e-6), hidden=4D)
}

layer Adaptor(x: [S..., I]; out: int, hidden: int = 1520, inner: int = 2) -> (y: [S..., out]) {
    """MLP v2 head of a teacher: linear, residual LayerNorm-GELU-linear blocks, final projection."""
    h = Linear(x, out=hidden)
    for i in 0:inner {
        h = h + Linear(GELU(LayerNorm(h)), out=hidden)
    }
    y = Linear(GELU(LayerNorm(h)); out)
}

model RADIO(img: [N, 3, 512, 512])
    -> (summary: [N, 4608], features: [N, 1024, 1536],
        clip: [N, 1024], clip_features: [N, 1024, 1280],
        siglip2: [N, 1152], siglip2_features: [N, 1024, 1152],
        dino_v2: [N, 1536], dino_v2_features: [N, 1024, 1536],
        sam: [N, 1280], sam_features: [N, 1024, 1280]) {
    """
    C-RADIOv3-g at its preferred resolution 512: a ViT-g/16 student with cropped position
    embedding (CPE), one summary token per teacher plus registers, and an MLP adaptor per teacher
    (DFN CLIP, SigLIP2, DINOv2, SAM) on the teacher's summary token and on the patch tokens.
    """
    let (side, grid, D) = (32, 128, 1536)
    param pos_embed: [1, grid^2, D]
    "CPE: position embedding of the largest input (2048 / 16 = 128 patches per side)."
    param tokens: [8, D]
    "Summary tokens of the 4 teachers, then 4 registers."
    # input conditioner: CLIP mean and standard deviation
    mean = Reshape(const((0.48145467, 0.4578275, 0.40821072)), [1, 3, 1, 1])
    std = Reshape(const((0.26862955, 0.2613026, 0.2757771)), [1, 3, 1, 1])
    x = (img .- mean) ./ std
    # patches as in Im2Patches: (c, yy, xx) per patch, linear embedding without bias
    let (Py, Px) = (16, 16)
    p = Rearrange(x, [N, C, (Gy, Py), (Gx, Px)], [N, (Gy, Gx), (C, Py, Px)])
    patches = Linear(p, out=D, use_bias=false)
    # inference CPE: the 128x128 table resized bilinearly to the patch grid
    pos = Resize(Rearrange(pos_embed, [1, (grid, Tx), D], [1, D, grid, Tx]),
                 size=(side, side), mode=:linear)
    x = patches .+ Rearrange(pos, [1, D, Gy, Gx], [1, (Gy, Gx), D])
    x = Concat(Expand(Unsqueeze(tokens, axis=0), [N, 8, D]), x, axis=1)  # [N, 1032, 1536]
    for i in 0:40 {
        x = EncoderBlock(x, heads=24)
    }
    summary = Reshape(x[:, 0:3], [N, 3D])                              # CLIP, SigLIP2, DINOv2
    features = x[:, 8:end]
    clip = Adaptor(x[:, 0], out=1024)
    clip_features = Adaptor(features, out=1280)
    siglip2 = Adaptor(x[:, 1], out=1152)
    siglip2_features = Adaptor(features, out=1152)
    dino_v2 = Adaptor(x[:, 2], out=1536)
    dino_v2_features = Adaptor(features, out=1536)
    sam = Adaptor(x[:, 3], out=1280)
    sam_features = Adaptor(features, out=1280)
}
```

- **Fidelity:** faithful: the inference forward pass of `c-radio_v3-g` with all four adaptors at
  512x512, as the Hugging Face code (`radio_model.py`, `vit_patch_generator.py` in eval mode,
  `adaptor_mlp.MLP2`): the backbone has 1,159,618,560 parameters as the released
  `model.safetensors`, the adaptors 71,328,640 as `_heads` and `_feature_projections` of the
  torchhub checkpoint, 1,230,947,200 in total. The summary indices (0, 1, 2) and the CLIP
  normalization constants are those of the checkpoint. A copy reduced to width 48, 2 blocks, 4
  heads, adaptor width 40, exported with `sinnd-onnx`, matches a transcription of that code (all
  outputs within 1e-6). Left out: the training-time CPE (random crops of the table with
  `grid_sample`), the teachers and losses, the CLIP text tower of the zero-shot adaptor, ViTDet
  mode.
- **Std ops:** `MultiHeadAttention`, `MLP`, `LayerNorm`, `Linear`, `GELU`, `Resize` (bilinear,
  half-pixel), `Reshape`, `Rearrange`, `Concat`, `Expand`, `Unsqueeze`, `const`.
- **Local layers:** `EncoderBlock`, `Adaptor`.
- **ONNX:** exports with `sinnd-onnx`; with weights the file exceeds the 2 GB protobuf limit
  (1.23B parameters), so the full model exports only with `--weights inputs`.

## References

- **Paper:** Mike Ranzinger, Greg Heinrich, Jan Kautz, Pavlo Molchanov, "AM-RADIO: agglomerative
  vision foundation model -- reduce all domains into one", CVPR 2024.
  <https://arxiv.org/abs/2312.06709>
- **Code:** <https://github.com/NVlabs/RADIO>
- **Reference implementation:** Hugging Face model card and code of C-RADIOv3-g
  <https://huggingface.co/nvidia/C-RADIOv3-g>
- **Further reading:** Greg Heinrich, Mike Ranzinger et al., "RADIOv2.5: improved baselines for
  agglomerative vision foundation models", CVPR 2025, <https://arxiv.org/abs/2412.07679>; Mike
  Ranzinger, Greg Heinrich et al., "C-RADIOv4 (tech report)", 2026,
  <https://arxiv.org/abs/2601.17237>; Mike Ranzinger et al., "PHI-S: distribution balancing for
  label-free multi-teacher distillation", 2024, <https://arxiv.org/abs/2410.01680>
