---
name: Deformable DETR
aliases: [Deformable Transformers]
authors: [Xizhou Zhu, Weijie Su, Lewei Lu, Bin Li, Xiaogang Wang, et al.]
organization: [SenseTime Research, University of Science and Technology of China, The Chinese University of Hong Kong]
published: 2020-10-08
venue: ICLR 2021
field: vision/detection
tags: [transformer, deformable-attention, multi-scale, set-prediction, object-queries, nms-free]
parameters:
  Deformable DETR ResNet-50: 40.1M
  Deformable DETR ResNet-50 (single scale): 34M
compute:
  Deformable DETR ResNet-50: 173 GFLOPs @ COCO val (shorter side 800)
license: Apache-2.0
sinnd: faithful
---

# Deformable DETR

Deformable DETR replaces the dense attention of DETR by multi-scale deformable attention: every
query attends to a few sampling points around a reference point on each feature level, at
learned offsets. Attention cost becomes linear in the image size, so the transformer can use a
feature pyramid, and the detector trains 10x faster than DETR with better accuracy on small
objects.

## Purpose and applications

DETR needs 500 training epochs and is weak on small objects, because its attention starts almost
uniform over all pixels and its quadratic encoder cost rules out high-resolution features.
Deformable DETR keeps DETR's set prediction (object queries, bipartite matching, no NMS) and
fixes both problems with sparse, data-dependent sampling borrowed from deformable convolution. Its
deformable attention became the standard multi-scale component of query-based detectors and
segmenters (DINO-DETR, Mask2Former's pixel decoder, BEVFormer, Grounding DINO).

## Key innovations

- **Deformable attention**: a query with content feature `z_q` and reference point `p_q` attends
  per head to `K` points `p_q + Δp_mqk`; offsets `Δp` and weights `A` (softmax over the points) are
  linear projections of `z_q`, and the sampled values are bilinear interpolations of the projected
  feature map. Cost `O(N_q K C²)` instead of `O(N_q N_k C)`.
- **Multi-scale deformable attention**: the sampling spans `L` levels with normalized reference
  points, so one module fuses information across scales without an FPN (M = 8 heads, L = 4
  levels, K = 4 points).
- **Reference points as queries' anchors**: decoder queries predict their reference point
  (sigmoid of a linear projection of the query position), and the box head predicts the center
  relative to it; optional variants refine boxes layer by layer and generate queries from the
  encoder (two-stage).

## Architecture

ResNet-50 with frozen batch norm (reference variant) gives C3 to C5; each is projected to 256
channels by a 1x1 convolution with group norm, and a fourth level is a 3x3 stride-2 convolution
of C5 with group norm (strides 8 to 64). All levels are flattened into one memory of 20,197 tokens
for an 800x1216 image, with a sine position encoding plus a learned embedding per level. Six
post-norm encoder layers apply multi-scale deformable self-attention (every token's reference
point is its own center on all levels) and a feed-forward network of width 1024. 300 object
queries, each a learned position and a learned content vector, pass six decoder layers of
self-attention, deformable cross-attention from their reference points and a feed-forward
network. A linear layer gives 91 sigmoid class scores per query, a 3-layer MLP the box relative to
the reference point; the 100 best (query, class) pairs are the detections. Reference variant:
official `r50_deformable_detr` (single-stage, no box refinement).

| Stage | Operation | Output shape |
|---|---|---|
| Input | normalized RGB, shorter side 800 | `[1, 3, 800, 1216]` |
| C3 to C5 | ResNet-50 | `[1, 512, 100, 152]` ... `[1, 2048, 25, 38]` |
| Levels | 1x1 (or 3x3/2) convolution and GN | `[1, 256, 100, 152]` ... `[1, 256, 13, 19]` |
| Encoder | 6 deformable layers over all tokens | `[1, 20197, 256]` |
| Decoder | 6 layers over 300 queries | `[1, 300, 256]` |
| Heads | linear classes, MLP boxes | `[300, 91]`, `[300, 4]` |
| Output | top 100 (query, class) pairs | boxes `[100, 4]`, scores, labels `[100]` |

## Features

- End-to-end set prediction like DETR: no anchors, no NMS, at most 300 objects per image.
- Multi-scale features up to stride 8 at linear attention cost; strong on small objects.
- Variants: iterative bounding box refinement and two-stage query generation; official
  checkpoints for all of them, also in Hugging Face Transformers (`SenseTime/deformable-detr`)
  and MMDetection.

## Compute and data

- **Training data:** COCO 2017 train, augmentation as in DETR.
- **Training cost:** 50 epochs (learning rate decay at 40) with Adam, learning rate 2e-4 (0.1x for
  the reference point and offset projections), weight decay 1e-4, focal loss for classification;
  325 V100 GPU hours for the reference variant, against 2000 for DETR and 7000 for DETR-DC5 at
  500 epochs.
- **Results:** ResNet-50: 44.5 AP on COCO val (APS 27.1) at 173 GFLOPs and 15 FPS; with box
  refinement 46.2, two-stage 46.9; ResNeXt-101 with DCN and test-time augmentation: 52.3 AP on
  test-dev.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Single scale, single scale DC5 | 2020 | only C5 (or dilated C5): 39.4 and 41.5 AP | — |
| Iterative bounding box refinement | 2020 | every decoder layer refines the boxes of the previous one; box references `(x, y, w, h)` | — |
| Two-stage Deformable DETR | 2020 | encoder tokens propose the top 300 boxes as initial queries | — |
| DAB-DETR, DN-DETR | 2022 | queries as 4-D anchor boxes; denoising of noised ground-truth queries | — |
| DINO-DETR | 2022 | contrastive denoising, mixed query selection, look forward twice: 49.4 AP in 12 epochs (R50) | — |
| RT-DETR | 2023 | real-time hybrid encoder and IoU-aware query selection on deformable decoding | [RT-DETR](rt-detr.md) |

## Lineage

- **Predecessors:** [DETR](detr.md), deformable convolution (DCN, DCNv2), [FPN](fpn.md),
  [ResNet](resnet.md).
- **Successors:** DINO-DETR, [RT-DETR](rt-detr.md), [Grounding DINO](grounding-dino.md),
  [Mask2Former](mask2former.md) (deformable pixel decoder), [BEVFormer](bevformer.md) (spatial
  cross-attention), [Segment Anything](segment-anything.md).

## Strengths and weaknesses

### Strengths

- 10x fewer training epochs than DETR for higher accuracy (44.5 against 43.3 AP of DETR-DC5).
- Small objects: APS 27.1 against 22.5 of DETR-DC5, thanks to stride-8 features.
- A reusable attention module with linear cost in the number of pixels.

### Weaknesses

- Bilinear sampling at data-dependent locations is irregular memory access: 15 FPS despite fewer
  FLOPs than DETR-DC5, and it needs a custom CUDA kernel for speed.
- The encoder still processes all 20k tokens of four levels, which dominates the compute.
- One-to-one matching still converges slower than dense detectors; later variants add denoising
  and query selection.

## SiNND

```sinnd
import std.nn

layer Bottleneck(x: [N, C, H, W]; out: int, stride: int = 1) -> (y) {
    """
    torchvision ResNet bottleneck (stride in the 3x3 convolution) with frozen batch norm; the
    first block of a stage projects the shortcut.
    """
    b = ReLU(BatchNorm(Conv(x, out=out / 4, kernel=1, use_bias=false)))
    b = ReLU(BatchNorm(Conv(b; out=out / 4, kernel=3, stride, pad=:same, use_bias=false)))
    b = BatchNorm(Conv(b; out, kernel=1, use_bias=false))
    if stride != 1 || C != out {
        y = ReLU(b + BatchNorm(Conv(x; out, kernel=1, stride, use_bias=false)))
    } else {
        y = ReLU(b + x)
    }
}

layer ResNet50(img: [N, 3, H, W]) -> (c3, c4, c5) {
    """ResNet-50 features C3 to C5 (strides 8, 16, 32; 512, 1024, 2048 channels)."""
    x = ReLU(BatchNorm(Conv(img, out=64, kernel=7, stride=2, pad=:same, use_bias=false)))
    x = MaxPool(x, kernel=3, stride=2, pad=:same)
    # (blocks, channels, stride) of the stages
    feats = for stage in ((3, 256, 1), (4, 512, 2), (6, 1024, 2), (3, 2048, 2)) {
        for i in 0:stage[0] {
            x = Bottleneck(x, out=stage[1], stride=ifelse(i == 0, stage[2], 1))
        }
        yield x
    }
    (_, c3, c4, c5) = feats
}

layer SinePosition(; rows: int, cols: int, width: int) -> (pos: [rows * cols, width]) {
    """
    Fixed sine position encoding of one level without padding: pixel centers `i + 0.5` over the
    size, times 2π, each encoded by `sin` and `cos` at `width / 4` frequencies
    `10000^(2j / (width / 2))`; row features first, then column features.
    """
    let half = width / 2
    let frequencies = for j in 0:half / 2 {
        yield 10000.0^(2.0 * j / half)
    }
    let row_steps = for i in 0:rows {
        yield (i + 0.5) / (rows + 1e-6) * 6.283185307179586
    }
    let col_steps = for i in 0:cols {
        yield (i + 0.5) / (cols + 1e-6) * 6.283185307179586
    }
    f = Reshape(const(frequencies), [1, half / 2])
    y = Reshape(const(row_steps), [rows, 1]) ./ f
    x = Reshape(const(col_steps), [cols, 1]) ./ f
    py = Expand(Reshape(Stack(sin(y), cos(y), axis=-1), [rows, 1, half]), [rows, cols, half])
    px = Expand(Reshape(Stack(sin(x), cos(x), axis=-1), [1, cols, half]), [rows, cols, half])
    pos = Reshape(Concat(py, px, axis=-1), [rows * cols, width])
}

layer Centers(; rows: int, cols: int) -> (points: [rows * cols, 2]) {
    """The pixel centers `((j + 0.5) / cols, (i + 0.5) / rows)` of one level, row-major."""
    let xs = for j in 0:cols {
        yield (j + 0.5) / cols
    }
    let ys = for i in 0:rows {
        yield (i + 0.5) / rows
    }
    px = Expand(Reshape(const(xs), [1, cols, 1]), [rows, cols, 1])
    py = Expand(Reshape(const(ys), [rows, 1, 1]), [rows, cols, 1])
    points = Reshape(Concat(px, py, axis=-1), [rows * cols, 2])
}

layer EncoderLayer(x: [N, S, D], pos: [S, D], reference: [N, S, L, 2];
                   levels: ((int, int)...), heads: int, ffn: int)
    -> (y) {
    """
    Deformable encoder layer: every token attends to `points` sampling points per level around
    its own position, then a feed-forward network; post-norm.
    """
    a = MultiScaleDeformableAttention(x .+ pos, reference, x; levels, heads)
    y = LayerNorm(x + a)
    y = LayerNorm(y + Linear(ReLU(Linear(y, out=ffn)), out=D))
}

@repeat(heads)
layer SelfAttention(x: [N, Q, D], query_pos: [Q, D]; heads: int) -> (y: [N, Q, D]) {
    """`nn.MultiheadAttention` among the queries; positions are added to queries and keys."""
    qk = x .+ query_pos
    a = ScaledDotProductAttention(Linear(qk, out=D), Linear(qk, out=D), Linear(x, out=D); heads)
    y = Linear(a, out=D)
}

layer DecoderLayer(t: [N, Q, D], query_pos: [Q, D], reference: [N, Q, L, 2], memory: [N, S, D];
                   levels: ((int, int)...), heads: int, ffn: int)
    -> (y) {
    """
    Deformable decoder layer: self-attention among the object queries, deformable
    cross-attention from every query's reference point into all levels of the encoder memory,
    feed-forward network; post-norm.
    """
    y = LayerNorm(t + SelfAttention(t, query_pos; heads))
    a = MultiScaleDeformableAttention(y .+ query_pos, reference, memory; levels,
                                      heads)
    y = LayerNorm(y + a)
    y = LayerNorm(y + Linear(ReLU(Linear(y, out=ffn)), out=D))
}

model DeformableDETR(img: [1, 3, 800, 1216];
                     classes: int = 91, queries: int = 300, width: int = 256, heads: int = 8,
                     ffn: int = 1024, depth: int = 6, original: (int, int) = (400, 608))
    -> (boxes: [100, 4], scores: [100], labels: [100]) {
    """
    Deformable DETR ResNet-50 (official `r50_deformable_detr`, single-stage, without box
    refinement) for one normalized RGB image whose shorter side is resized to 800 (no padding),
    the original image being `original` = (height, width). The 100 best (query, class) pairs are
    the detections; there is no NMS.
    """
    (c3, c4, c5) = ResNet50(img)
    # input projections with group norm; the fourth level is a strided convolution of C5
    s3 = GroupNorm(Conv(c3, out=width, kernel=1), groups=32)
    s4 = GroupNorm(Conv(c4, out=width, kernel=1), groups=32)
    s5 = GroupNorm(Conv(c5, out=width, kernel=1), groups=32)
    s6 = GroupNorm(Conv(c5, out=width, kernel=3, stride=2, pad=:same), groups=32)
    let levels = ((size(s3, 2), size(s3, 3)), (size(s4, 2), size(s4, 3)),
                  (size(s5, 2), size(s5, 3)), (size(s6, 2), size(s6, 3)))
    param level_embed: [4, width]
    tokens = for s in (s3, s4, s5, s6) {
        yield Rearrange(s, [1, width, Hs, Ws], [1, (Hs, Ws), width])
    }
    memory = Concat(tokens..., axis=1)
    positions = for l in 0:4 {
        let (rows, cols) = levels[l]
        yield SinePosition(rows=rows, cols=cols, width=width) .+ level_embed[l:l + 1]
    }
    pos = Concat(positions..., axis=0)
    # every token's own center as its reference point on all levels
    centers = for level in levels {
        yield Centers(rows=level[0], cols=level[1])
    }
    own = Concat(centers..., axis=0)
    reference = Expand(Reshape(own, [1, size(own, 0), 1, 2]), [1, size(own, 0), 4, 2])
    for i in 0:depth {
        memory = EncoderLayer(memory, pos, reference; levels, heads, ffn)
    }
    # object queries: learned position and content halves, reference points from the positions
    param query_embed: [queries, 2 * width]
    query_pos = query_embed[:, 0:width]
    t = Unsqueeze(query_embed[:, width:2 * width], axis=0)
    anchors = sigmoid(Linear(query_pos, out=2))
    points = Expand(Reshape(anchors, [1, queries, 1, 2]), [1, queries, 4, 2])
    for i in 0:depth {
        t = DecoderLayer(t, query_pos, points, memory; levels, heads, ffn)
    }
    t = t[0]
    logits = Linear(t, out=classes)
    d = Linear(ReLU(Linear(ReLU(Linear(t, out=width)), out=width)), out=4)
    # box centers relative to the reference point (inverse sigmoid), sizes absolute
    shift = log(max(anchors, 1e-5) ./ max(1.0 - anchors, 1e-5))
    b = sigmoid(Concat(d[:, 0:2] + shift, d[:, 2:4], axis=-1))
    # the 100 best (query, class) pairs by sigmoid probability
    (scores, best) = TopK(Reshape(sigmoid(logits), [queries * classes]), k=100)
    owner = Reshape(Expand(Reshape(arange(queries), [queries, 1]), [queries, classes]), [_])
    labels = Gather(Reshape(Expand(Reshape(arange(classes), [1, classes]), [queries, classes]),
                            [_]), best)
    c = Gather(b, Gather(owner, best))
    corners = Concat(c[:, 0:2] - 0.5 * c[:, 2:4], c[:, 0:2] + 0.5 * c[:, 2:4], axis=-1)
    boxes = corners .* const((1.0 * original[1], 1.0 * original[0], 1.0 * original[1],
                              1.0 * original[0]))
}
```

- **Fidelity:** faithful: the evaluation path of the official `r50_deformable_detr` (`Backbone` with
  frozen batch norm, `input_proj` with group norm, `PositionEmbeddingSine` with the -0.5 offset and
  `level_embed`, `DeformableTransformer` with encoder reference points, 300 queries,
  `reference_points`, `inverse_sigmoid`, `PostProcess` with the top 100 sigmoid scores) for one
  image without padding: 40,069,665 parameters plus the 106,240 values of the frozen batch norms,
  which the official code keeps as buffers (40,122,785 with their scales and biases alone).
  Deformable attention is std `MultiScaleDeformableAttention`, written with `GridSample` like the
  official `ms_deform_attn_core_pytorch`; the `÷` and `%` of the flat top-k indices are gathers from
  expanded `arange` tables. The released weights (Hugging Face conversion of the official
  checkpoint) loaded into the ONNX export give the same 100 detections as a PyTorch transcription of
  the official model on a COCO val image (largest difference 1e-6 in the scores and 4e-4 pixels in
  the boxes). Left out: resizing and normalization, padding masks and valid ratios of batched images
  of different sizes, auxiliary outputs, and training.
- **Std ops:** `MultiScaleDeformableAttention`, `ScaledDotProductAttention`, `Conv`, `BatchNorm`,
  `GroupNorm`, `LayerNorm`, `Linear`, `ReLU`, `MaxPool`, `sigmoid`, `log`, `sin`, `cos`, `TopK`,
  `Gather`, `arange`, `const`, `Reshape`, `Rearrange`, `Expand`, `Unsqueeze`, `Stack`, `Concat`,
  `min`, `max`.
- **Local layers:** `Bottleneck`, `ResNet50`, `SinePosition`, `Centers`, `EncoderLayer`,
  `SelfAttention`, `DecoderLayer`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime; `GridSample`
  needs opset 20, lower opsets use its decomposition).

## References

- **Paper:** Xizhou Zhu, Weijie Su, Lewei Lu, Bin Li, Xiaogang Wang, Jifeng Dai, "Deformable
  DETR: deformable transformers for end-to-end object detection", ICLR 2021.
  <https://arxiv.org/abs/2010.04159>
- **Code:** <https://github.com/fundamentalvision/Deformable-DETR>
  (`models/deformable_detr.py`, `models/deformable_transformer.py`,
  `models/ops/functions/ms_deform_attn_func.py`)
- **Reference implementation:** Hugging Face Transformers `DeformableDetrForObjectDetection`
  <https://huggingface.co/SenseTime/deformable-detr>
- **Further reading:** Hao Zhang et al., "DINO: DETR with improved denoising anchor boxes for
  end-to-end object detection", ICLR 2023, <https://arxiv.org/abs/2203.03605>
