---
name: DETR
aliases: [DEtection TRansformer]
authors: [Nicolas Carion, Francisco Massa, Gabriel Synnaeve, Nicolas Usunier, Alexander Kirillov, et al.]
organization: [Facebook AI]
published: 2020-05-26
venue: ECCV 2020
field: vision/detection
fields: [vision/segmentation]
tags: [transformer, set-prediction, bipartite-matching, object-queries, end-to-end, nms-free]
parameters:
  DETR ResNet-50: 41.5M
  DETR ResNet-101: 60M
compute:
  DETR ResNet-50: 86 GFLOPs @ COCO val (shorter side 800)
  DETR-DC5 ResNet-50: 187 GFLOPs @ COCO val (shorter side 800)
license: Apache-2.0
sinnd: faithful
---

# DETR

DETR (DEtection TRansformer) treats object detection as direct set prediction: a transformer
encoder-decoder turns a fixed set of learned object queries into a set of boxes and classes in
parallel, trained with a bipartite matching loss. It removed anchors, proposals and non-maximum
suppression from the detection pipeline and matched a tuned Faster R-CNN with the same backbone.

## Purpose and applications

Earlier detectors predict boxes indirectly, as offsets to anchors, proposals or grid centers, and
need hand-designed assignment rules and NMS to turn many near-duplicate predictions into one
detection per object. DETR asks whether detection can be learned end to end like other set
prediction tasks. It is a COCO detector in its own right, extends to panoptic segmentation with a
mask head, and started the family of query-based detectors and segmenters (Deformable DETR,
DINO-DETR, RT-DETR, Mask2Former, SAM's decoder design).

## Key innovations

- **Set prediction with bipartite matching**: the Hungarian algorithm matches the N = 100
  predictions one-to-one to the ground-truth objects (padded with "no object"); the loss is a
  class cross entropy (no-object term down-weighted by 10) plus L1 and generalized IoU box losses
  on the matched pairs. Duplicates are penalized, so no NMS is needed.
- **Object queries**: 100 learned positional embeddings are the decoder inputs; every query
  attends to the whole image and to the other queries, and decodes into one box or "no object".
- **Transformer on CNN features**: the encoder's global self-attention over the C5 feature map
  separates instances; fixed sine positions are added to queries and keys in every attention
  layer, and auxiliary losses after every decoder layer help training.

## Architecture

ResNet-50 with frozen batch norm (reference variant) gives C5 (2048 channels, stride 32), which a
1x1 convolution projects to 256 channels and flattens into `H/32 · W/32` tokens. Six post-norm
encoder layers (8 heads, feed-forward width 2048) process the tokens with a 2-D sine position
encoding added to queries and keys. Six post-norm decoder layers start from zeros, with the 100
learned query positions added to the queries and keys of the self-attention and to the queries of
the cross-attention; a final layer norm follows. A linear layer gives 92 class logits (91 COCO
ids and "no object"), a 3-layer MLP with sigmoid the box `(cx, cy, w, h)` relative to the image.
For evaluation the class probabilities without "no object" give score and label of every query,
and the boxes are scaled to the original image. Reference variant: official `detr-r50` (500
epochs).

| Stage | Operation | Output shape |
|---|---|---|
| Input | normalized RGB, shorter side 800 | `[1, 3, 800, 1216]` |
| C5 | ResNet-50 | `[1, 2048, 25, 38]` |
| Tokens | 1x1 convolution, flatten; sine positions | `[1, 950, 256]`, `[950, 256]` |
| Encoder | 6 layers | `[1, 950, 256]` |
| Decoder | 6 layers over 100 queries | `[1, 100, 256]` |
| Heads | linear classes, MLP boxes | `[100, 92]`, `[100, 4]` |
| Output | softmax, best class, boxes in pixels | boxes `[100, 4]`, scores, labels `[100]` |

## Features

- No anchors, no NMS, no proposal stage; the output is a fixed set of 100 detections.
- Global reasoning: large objects benefit from the encoder's full attention (APL 61.1 against
  53.4 for Faster R-CNN-FPN+).
- Panoptic segmentation with a mask head on the decoder outputs (DETR-R101: 45.1 PQ).
- Official PyTorch code and checkpoints (R50, R101, DC5 variants) via `torch.hub`; also in
  Hugging Face Transformers and Detectron2 wrappers.

## Compute and data

- **Training data:** COCO 2017 train (118k images); scale augmentation (shorter side 480 to 800,
  longer side at most 1333) and random crops.
- **Training cost:** AdamW (learning rate 1e-4, backbone 1e-5, weight decay 1e-4); 300 epochs
  take 3 days on 16 V100 GPUs with 4 images per GPU; the reported models train 500 epochs.
- **Results:** DETR R50: 42.0 AP on COCO val at 86 GFLOPs and 28 FPS (Faster R-CNN-FPN+: 42.0 AP
  at 180 GFLOPs); DETR-DC5-R101: 44.9 AP.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| DETR-R101, DETR-DC5 | 2020 | deeper backbone; dilated C5 at stride 16 (better small objects, 2x compute) | — |
| DETR panoptic | 2020 | attention mask head on the decoder outputs, FPN-style upsampling | — |
| Deformable DETR | 2020 | multi-scale deformable attention, 10x faster convergence | [Deformable DETR](deformable-detr.md) |
| Conditional / Anchor / DAB-DETR | 2021 | queries as reference points or anchor boxes for faster convergence | — |
| DN-DETR, DINO-DETR | 2022 | denoising queries, contrastive denoising, mixed query selection | [Deformable DETR](deformable-detr.md) |
| RT-DETR | 2023 | real-time hybrid encoder and IoU-aware query selection | [RT-DETR](rt-detr.md) |

## Lineage

- **Predecessors:** [Transformer](transformer.md), [Faster R-CNN](faster-r-cnn.md) (the baseline
  it matches), set prediction with recurrent detectors, [ResNet](resnet.md).
- **Successors:** [Deformable DETR](deformable-detr.md), [RT-DETR](rt-detr.md),
  [Grounding DINO](grounding-dino.md), [OWL-ViT](owl-vit.md) (set prediction loss),
  [Mask2Former](mask2former.md), [Segment Anything](segment-anything.md) (query decoders),
  [ACT](act.md) (queries for the steps of a robot's plan).

## Strengths and weaknesses

### Strengths

- A simple pipeline: one network, one loss, no NMS or anchor tuning; easy to extend to new tasks.
- Strong on large objects thanks to global attention.
- Same parameter count as Faster R-CNN-FPN (41M against 42M) at half the FLOPs.

### Weaknesses

- Very slow convergence: 500 epochs against 109 for the improved Faster R-CNN baselines (9x
  schedule) it is compared with.
- Weak on small objects (APS 20.5 against 26.6 for Faster R-CNN-FPN+), because only the stride-32
  map is used and full attention over finer maps is too expensive.
- A fixed maximum of 100 detections per image.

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

layer ResNet50(img: [N, 3, H, W]) -> (c5) {
    """ResNet-50 up to C5 (stride 32, 2048 channels)."""
    x = ReLU(BatchNorm(Conv(img, out=64, kernel=7, stride=2, pad=:same, use_bias=false)))
    x = MaxPool(x, kernel=3, stride=2, pad=:same)
    # (blocks, channels, stride) of the stages
    for stage in ((3, 256, 1), (4, 512, 2), (6, 1024, 2), (3, 2048, 2)) {
        for i in 0:stage[0] {
            x = Bottleneck(x, out=stage[1], stride=ifelse(i == 0, stage[2], 1))
        }
    }
    c5 = x
}

layer SinePosition(; rows: int, cols: int, width: int) -> (pos: [rows * cols, width]) {
    """
    Fixed sine position encoding of the feature map without padding: row and column numbers
    from 1, normalized to `(0, 2π]`, each encoded by `sin` and `cos` at `width / 4` frequencies
    `10000^(2j / (width / 2))`; row features first, then column features.
    """
    let half = width / 2
    let frequencies = for j in 0:half / 2 {
        yield 10000.0^(2.0 * j / half)
    }
    let row_steps = for i in 0:rows {
        yield (i + 1) / (rows + 1e-6) * 6.283185307179586
    }
    let col_steps = for i in 0:cols {
        yield (i + 1) / (cols + 1e-6) * 6.283185307179586
    }
    f = Reshape(const(frequencies), [1, half / 2])
    y = Reshape(const(row_steps), [rows, 1]) ./ f
    x = Reshape(const(col_steps), [cols, 1]) ./ f
    py = Expand(Reshape(Stack(sin(y), cos(y), axis=-1), [rows, 1, half]), [rows, cols, half])
    px = Expand(Reshape(Stack(sin(x), cos(x), axis=-1), [1, cols, half]), [rows, cols, half])
    pos = Reshape(Concat(py, px, axis=-1), [rows * cols, width])
}

@repeat(heads)
layer Attention(q: [N, T, D], k: [N, S, D], v: [N, S, D]; heads: int) -> (y: [N, T, D]) {
    """Multi-head attention with separate query, key and value inputs (`nn.MultiheadAttention`)."""
    a = ScaledDotProductAttention(Linear(q, out=D), Linear(k, out=D), Linear(v, out=D);
                                  heads)
    y = Linear(a, out=D)
}

layer EncoderLayer(x: [N, S, D], pos: [S, D]; heads: int, ffn: int) -> (y) {
    """Post-norm encoder layer; the position encoding is added to queries and keys only."""
    qk = x .+ pos
    y = LayerNorm(x + Attention(qk, qk, x; heads))
    y = LayerNorm(y + Linear(ReLU(Linear(y, out=ffn)), out=D))
}

layer DecoderLayer(t: [N, Q, D], memory: [N, S, D], pos: [S, D], query_pos: [Q, D];
                   heads: int, ffn: int)
    -> (y) {
    """
    Post-norm decoder layer: self-attention among the object queries, cross-attention to the
    encoder memory, feed-forward network. Learned query positions are added to the queries and
    keys of the self-attention and to the queries of the cross-attention, the sine encoding to
    its keys.
    """
    q = t .+ query_pos
    y = LayerNorm(t + Attention(q, q, t; heads))
    y = LayerNorm(y + Attention(y .+ query_pos, memory .+ pos, memory; heads))
    y = LayerNorm(y + Linear(ReLU(Linear(y, out=ffn)), out=D))
}

model DETR(img: [1, 3, 800, 1216];
           classes: int = 91, queries: int = 100, width: int = 256, heads: int = 8,
           ffn: int = 2048, depth: int = 6, original: (int, int) = (400, 608))
    -> (boxes: [queries, 4], scores: [queries], labels: [queries]) {
    """
    DETR ResNet-50 (official `detr-r50`, 500 epochs) for one normalized RGB image whose shorter
    side is resized to 800 (no padding), the original image being `original` = (height, width). Every
    object query gives one detection; there is no NMS.
    """
    c5 = ResNet50(img)
    let (rows, cols) = (size(c5, 2), size(c5, 3))
    src = Conv(c5, out=width, kernel=1)
    memory = Rearrange(src, [1, width, rows, cols], [1, (rows, cols), width])
    pos = SinePosition(rows=rows, cols=cols, width=width)
    for i in 0:depth {
        memory = EncoderLayer(memory, pos; heads, ffn)
    }
    @init(:normal) param query_pos: [queries, width]
    t = zeros([1, queries, width])
    for i in 0:depth {
        t = DecoderLayer(t, memory, pos, query_pos; heads, ffn)
    }
    t = LayerNorm(t)[0]
    # class logits with a last "no object" class; boxes (cx, cy, w, h) relative to the image
    probs = Softmax(Linear(t, out=classes + 1), axis=-1)[:, 0:classes]
    b = sigmoid(Linear(ReLU(Linear(ReLU(Linear(t, out=width)), out=width)), out=4))
    scores = Max(probs, axes=-1)
    labels = ArgMax(probs, axis=-1)
    corners = Concat(b[:, 0:2] - 0.5 * b[:, 2:4], b[:, 0:2] + 0.5 * b[:, 2:4], axis=-1)
    boxes = corners .* const((1.0 * original[1], 1.0 * original[0], 1.0 * original[1], 1.0 * original[0]))
}
```

- **Fidelity:** faithful: the evaluation path of the official `detr-r50` (`Backbone` with
  torchvision ResNet-50 and `FrozenBatchNorm2d`, `PositionEmbeddingSine(128, normalize=True)`,
  `Transformer` with post-norm layers and the decoder norm, `class_embed`, `bbox_embed`,
  `PostProcess`) for one image without padding: 41,524,768 parameters as in the official code, which
  keeps all four tensors of the frozen batch norms as buffers (41,577,888 with their 53,120 scales
  and biases). The sine encoding of an unpadded image depends only on the feature map size, so its
  steps are static constants. The official `detr-r50-e632da11.pth` weights loaded into the ONNX
  export give the same 100 detections as a PyTorch transcription of the official model
  (`nn.MultiheadAttention`, torchvision's ResNet-50) on a COCO val image (cats, remotes and a couch
  above 0.99; largest difference 8e-7 in the scores and 0.1 pixels in the boxes). Left out: resizing
  and normalization, padding masks of batched images of different sizes, auxiliary outputs, and
  training (Hungarian matching and the set loss).
- **Std ops:** `Conv`, `BatchNorm`, `ReLU`, `MaxPool`, `Linear`, `LayerNorm`,
  `ScaledDotProductAttention`, `Softmax`, `sigmoid`, `sin`, `cos`, `const`, `zeros`, `Reshape`,
  `Rearrange`, `Expand`, `Stack`, `Concat`, `Max`, `ArgMax`.
- **Local layers:** `Bottleneck`, `ResNet50`, `SinePosition`, `Attention` (separate query, key
  and value inputs, since positions are added to queries and keys only), `EncoderLayer`,
  `DecoderLayer`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Nicolas Carion, Francisco Massa, Gabriel Synnaeve, Nicolas Usunier, Alexander
  Kirillov, Sergey Zagoruyko, "End-to-end object detection with transformers", ECCV 2020.
  <https://arxiv.org/abs/2005.12872>
- **Code:** <https://github.com/facebookresearch/detr> (`models/detr.py`,
  `models/transformer.py`, `models/position_encoding.py`, `models/backbone.py`)
- **Reference implementation:** Hugging Face Transformers `DetrForObjectDetection`
  <https://huggingface.co/facebook/detr-resnet-50>
- **Further reading:** Xizhou Zhu et al., "Deformable DETR: deformable transformers for
  end-to-end object detection", ICLR 2021, <https://arxiv.org/abs/2010.04159>
