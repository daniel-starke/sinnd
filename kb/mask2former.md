---
name: Mask2Former
aliases: [Masked-attention Mask Transformer]
authors: [Bowen Cheng, Ishan Misra, Alexander G. Schwing, Alexander Kirillov, Rohit Girdhar]
organization: [Facebook AI Research, University of Illinois at Urbana-Champaign]
published: 2021-12-02
venue: CVPR 2022
field: vision/segmentation
fields: [vision/detection]
tags: [transformer, mask-classification, masked-attention, deformable-attention, panoptic-segmentation, instance-segmentation, semantic-segmentation, set-prediction]
parameters:
  Mask2Former R50 (COCO panoptic): 44M
  Mask2Former Swin-L (COCO panoptic): 216M
compute:
  Mask2Former R50: 226 GFLOPs @ COCO (shorter side 800)
license: MIT
sinnd: faithful
---

# Mask2Former

Mask2Former is a universal segmentation architecture: one model predicts a set of masks with one
class each, and the same architecture handles panoptic, instance and semantic segmentation. Its
masked attention restricts each query's cross-attention to the foreground of the mask it
predicted in the previous layer; with multi-scale features and a deformable pixel decoder it
beat the specialized architectures of all three tasks in 2021.

## Purpose and applications

Semantic segmentation used per-pixel classifiers, instance and panoptic segmentation used
detectors with mask heads. MaskFormer showed that mask classification (a set of binary masks with
class labels, matched to the ground truth as in DETR) solves all of them; Mask2Former makes this
train faster and reach the state of the art. It is used for panoptic, instance and semantic
segmentation, video instance segmentation, and as the segmentation head of open-vocabulary and
universal models such as OneFormer.

## Key innovations

- **Masked attention**: cross-attention of a query attends only to pixels where its mask from the
  previous decoder layer (resized to the attended level) has a sigmoid above 0.5, which localizes
  the features and speeds up convergence.
- **Efficient multi-scale decoder**: successive decoder layers attend round-robin to the stride-32,
  16 and 8 maps of the pixel decoder (nine layers, three rounds), each with a level embedding and
  sine positions.
- **Optimizations**: cross-attention before self-attention, learnable query features in addition
  to query positions, no dropout; mask loss on 12,544 sampled points (3x less training memory).

## Architecture

Reference variant: R50 for COCO panoptic segmentation (`maskformer2_R50_bs16_50ep`). A ResNet-50
gives res2 to res5. The pixel decoder projects res3 to res5 to 256 channels with group norm and
refines them with six multi-scale deformable attention encoder layers; an FPN step adds res2 to the
upsampled stride-8 output and a 1x1 convolution gives the stride-4 per-pixel embeddings. The
Transformer decoder starts from 100 learned queries; each of the nine layers runs masked
cross-attention into one level, self-attention and a feed-forward network (2048), and a shared
head predicts mask embeddings (3-layer MLP, dot product with the per-pixel embeddings) and the
attention masks of the next layer. The final layer's 134-way class logits (133 classes and no
object) and masks go through panoptic inference: queries scoring above 0.8 compete for every
pixel by score times mask probability, segments that keep less than 80% of their mask are
dropped, and stuff segments of the same class are merged.

| Stage | Operation | Output shape |
|---|---|---|
| Input | RGB image, shorter side 800, normalized and padded to a multiple of 32 | `[1, 3, 800, 1088]` |
| Backbone | ResNet-50 res2 to res5 | `[1, 256, 200, 272]` ... `[1, 2048, 25, 34]` |
| Pixel decoder | 6 deformable encoder layers over strides 32/16/8; FPN to stride 4 | `[1, 256, 200, 272]` |
| Transformer decoder | 9 masked-attention layers, 100 queries | `[1, 100, 256]` |
| Heads | class logits; masks from mask embeddings x per-pixel embeddings | `[1, 100, 134]`, `[1, 100, 200, 272]` |
| Panoptic inference | resize to the image, keep, assign pixels, merge stuff | `[480, 640]` segment ids |

## Features

- One architecture and loss for panoptic, instance and semantic segmentation; the inference step
  decides the task (the released COCO model runs all three).
- Backbones R50, R101, Swin-T/S/B/L; released checkpoints for COCO, ADE20K, Cityscapes,
  Mapillary Vistas and YouTube-VIS (video).
- Set prediction without NMS or anchors; the number of segments is data dependent.

## Compute and data

- **Training data:** COCO panoptic train2017 (118K images, 80 thing and 53 stuff classes); ADE20K,
  Cityscapes and Mapillary Vistas for the other benchmarks; ImageNet pre-trained backbones.
- **Training cost:** 50 epochs with batch 16 on COCO, AdamW with learning rate 1e-4 (0.1 on the
  backbone) and weight decay 0.05, large-scale jittering with 1024x1024 crops.
- **Results:** R50 on COCO panoptic val2017: 51.9 PQ (MaskFormer R50: 46.5) at 44M parameters and
  226 GFLOPs; Swin-L: 57.8 PQ, COCO instance 50.1 AP, ADE20K semantic 57.7 mIoU (with FaPN).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| MaskFormer | 2021 | mask classification with a plain Transformer decoder on stride 32, no masked attention | — |
| Mask2Former Swin-L, 200 queries | 2021 | Swin backbone pre-trained on ImageNet-22k | [Swin Transformer](swin-transformer.md) |
| Mask2Former for video | 2021 | the same architecture predicts 3D segmentation volumes over the frames | — |
| OneFormer | 2022 | one model trained once for all tasks: task token conditioning, contrastive query loss | — |

## Lineage

- **Predecessors:** [DETR](detr.md) (set prediction), [Deformable DETR](deformable-detr.md) (pixel
  decoder), MaskFormer, [Mask R-CNN](mask-r-cnn.md), [FPN](fpn.md), [ResNet](resnet.md).
- **Successors:** OneFormer and later universal and open-vocabulary segmenters;
  [Segment Anything](segment-anything.md) (promptable masks).

## Strengths and weaknesses

### Strengths

- One architecture for all segmentation tasks, state of the art at its release on COCO, ADE20K,
  Cityscapes and Mapillary Vistas.
- Converges about 6x faster than MaskFormer thanks to masked attention.
- No NMS, anchors or per-pixel class heads; masks are global set predictions.

### Weaknesses

- Small objects lag behind specialized models (lower AP on small objects).
- The best results still need task-specific training per dataset (addressed by OneFormer).
- Heavy at high resolution: stride-4 per-pixel embeddings and deformable attention over 18K tokens.

## SiNND

```sinnd
import std.nn

layer Bottleneck(x: [N, C, H, W]; out: int, stride: int = 1) -> (y) {
    """
    ResNet bottleneck with the stride in the 3x3 convolution and frozen batch norm; a 1x1
    projection shortcut when the shape changes.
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

layer ResNet50(img: [N, 3, H, W]) -> (c2, c3, c4, c5) {
    """ResNet-50 features res2 to res5 (strides 4 to 32; 256 to 2048 channels)."""
    x = ReLU(BatchNorm(Conv(img, out=64, kernel=7, stride=2, pad=:same, use_bias=false)))
    x = MaxPool(x, kernel=3, stride=2, pad=:same)
    # (blocks, channels, stride) of the stages
    feats = for stage in ((3, 256, 1), (4, 512, 2), (6, 1024, 2), (3, 2048, 2)) {
        for i in 0:stage[0] {
            x = Bottleneck(x, out=stage[1], stride=ifelse(i == 0, stage[2], 1))
        }
        yield x
    }
    (c2, c3, c4, c5) = feats
}

layer SinePosition(; rows: int, cols: int, width: int) -> (pos: [rows * cols, width]) {
    """
    Normalized sine position encoding without padding: positions `i + 1` over the size (plus
    1e-6), times 2π, each encoded by `sin` and `cos` at `width / 4` frequencies
    `10000^(2j / (width / 2))`; row features first, then column features.
    """
    let half = width / 2
    let frequencies = for j in 0:half / 2 {
        yield 10000.0^(2.0 * j / half)
    }
    let row_steps = for i in 0:rows {
        yield (i + 1.0) / (rows + 1e-6) * 6.283185307179586
    }
    let col_steps = for i in 0:cols {
        yield (i + 1.0) / (cols + 1e-6) * 6.283185307179586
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

layer Tokens(x: [N, C, H, W]) -> (y: [N, H * W, C]) {
    """A feature map as a sequence of tokens, row-major."""
    y = Rearrange(x, [N, C, H, W], [N, (H, W), C])
}

layer EncoderLayer(x: [N, S, D], pos: [S, D], reference: [N, S, L, 2];
                   levels: ((int, int)...), heads: int, ffn: int)
    -> (y) {
    """
    Deformable encoder layer: every token attends to four sampling points per level around its
    own position, then a feed-forward network; post-norm.
    """
    a = MultiScaleDeformableAttention(x .+ pos, reference, x; levels, heads)
    y = LayerNorm(x + a)
    y = LayerNorm(y + Linear(ReLU(Linear(y, out=ffn)), out=D))
}

layer PixelDecoder(c2: [N, C2, H2, W2], c3, c4, c5;
                   levels: ((int, int), (int, int), (int, int)), width: int, heads: int, depth: int)
    -> (mask_features: [N, width, H2, W2], p5, p4, p3) {
    """
    Multi-scale deformable attention pixel decoder: res5, res4 and res3, projected to `width`
    with group norm, pass `depth` deformable encoder layers; the stride-8 output plus a lateral
    projection of res2 gives the stride-4 per-pixel embeddings. Returns them and the encoder
    outputs at strides 32, 16 and 8 (sizes `levels`).
    """
    s5 = GroupNorm(Conv(c5, out=width, kernel=1), groups=32)
    s4 = GroupNorm(Conv(c4, out=width, kernel=1), groups=32)
    s3 = GroupNorm(Conv(c3, out=width, kernel=1), groups=32)
    param level_embed: [3, width]
    memory = Concat(Tokens(s5), Tokens(s4), Tokens(s3), axis=1)
    positions = for l in 0:3 {
        let (rows, cols) = levels[l]
        yield SinePosition(rows=rows, cols=cols, width=width) .+ level_embed[l:l + 1]
    }
    pos = Concat(positions..., axis=0)
    centers = for level in levels {
        yield Centers(rows=level[0], cols=level[1])
    }
    own = Concat(centers..., axis=0)
    reference = Expand(Reshape(own, [1, size(own, 0), 1, 2]), [N, size(own, 0), 3, 2])
    for i in 0:depth {
        memory = EncoderLayer(memory, pos, reference; levels, heads, ffn=4 * width)
    }
    let sizes = for level in levels {
        yield level[0] * level[1]
    }
    (t5, t4, t3) = Split(memory, sizes, axis=1)
    maps = for (t, level) in zip((t5, t4, t3), levels) {
        yield Reshape(t', [N, width, level[0], level[1]])
    }
    (p5, p4, p3) = maps
    lateral = GroupNorm(Conv(c2, out=width, kernel=1, use_bias=false), groups=32)
    p2 = lateral + Resize(p3, size=(H2, W2), mode=:linear)
    p2 = ReLU(GroupNorm(Conv(p2, out=width, kernel=3, pad=:same, use_bias=false), groups=32))
    mask_features = Conv(p2, out=width, kernel=1)
}

@repeat(heads)
layer MaskedCrossAttention(t: [N, Q, D], query_pos: [Q, D], memory: [N, S, D], pos: [S, D],
                           mask: [N, 1, Q, S];
                           heads: int)
    -> (y: [N, Q, D]) {
    """
    Masked attention: `nn.MultiheadAttention` from the queries into one feature level, each query
    restricted to the foreground (sigmoid above 0.5) of its mask predicted by the previous layer;
    positions are added to queries and keys. Residual and post-norm.
    """
    q = Linear(t .+ query_pos, out=D)
    k = Linear(memory .+ pos, out=D)
    v = Linear(memory, out=D)
    a = ScaledDotProductAttention(q, k, v; mask, heads)
    y = LayerNorm(t + Linear(a, out=D))
}

@repeat(heads)
layer SelfAttention(t: [N, Q, D], query_pos: [Q, D]; heads: int) -> (y: [N, Q, D]) {
    """Self-attention among the queries; positions on queries and keys. Residual and post-norm."""
    qk = t .+ query_pos
    a = ScaledDotProductAttention(Linear(qk, out=D), Linear(qk, out=D), Linear(t, out=D); heads)
    y = LayerNorm(t + Linear(a, out=D))
}

layer MaskMLP(x: [N, Q, D]; out: int) -> (y: [N, Q, out]) {
    """Three-layer MLP from the query embeddings to the mask embeddings."""
    y = Linear(ReLU(Linear(ReLU(Linear(x, out=D)), out=D)); out)
}

layer AttentionMask(masks: [N, Q, H, W]; size: (int, int)) -> (mask: [N, 1, Q, S]) {
    """
    Additive attention mask from the mask logits: resized to the next level, `-inf` where the
    sigmoid is below 0.5, except for queries whose whole mask is background.
    """
    let S = size[0] * size[1]
    m = Reshape(Resize(masks; size, mode=:linear), [N, Q, S])
    background = Less(Sigmoid(m), 0.5)
    background = And(background, Not(All(background, axes=-1, keepdims=true)))
    mask = Unsqueeze(Where(background, -inf, 0.0), axis=1)
}

model Mask2Former(img: [1, 3, 800, 1067]; classes: int = 133, things: int = 80, queries: int = 100,
                  width: int = 256, heads: int = 8, layers: int = 9,
                  original: (int, int) = (480, 640))
    -> (panoptic: [original[0], original[1]], segment_ids: [queries], labels: [queries]) {
    """
    Mask2Former R50 for COCO panoptic segmentation (`maskformer2_R50_bs16_50ep`) on one RGB
    image resized to a shorter side of 800, the original image being `original`. The pixel
    decoder and nine masked-attention decoder layers (round robin over strides 32, 16 and 8)
    give 100 mask and class predictions; panoptic inference merges them. `panoptic` holds the
    segment id of every pixel (0 for none); query `k` opens segment `segment_ids[k]` (0 for none)
    with category `labels[k]` (classes from `things` on are stuff).
    """
    let (H, W) = (size(img, 2), size(img, 3))
    let Hp = cdiv(H, 32) * 32
    let Wp = cdiv(W, 32) * 32
    mean = Reshape(const((123.675, 116.28, 103.53)), [1, 3, 1, 1])
    std = Reshape(const((58.395, 57.12, 57.375)), [1, 3, 1, 1])
    x = Pad((img .- mean) ./ std, pads=(0, 0, 0, 0, 0, 0, Hp - H, Wp - W))
    (c2, c3, c4, c5) = ResNet50(x)
    let levels = ((Hp / 32, Wp / 32), (Hp / 16, Wp / 16), (Hp / 8, Wp / 8))
    (mask_features, p5, p4, p3) = PixelDecoder(c2, c3, c4, c5; levels, width, heads, depth=6)
    group "Transformer decoder" {
        param level_embed: [3, width]
        param query_feat: [queries, width]
        param query_embed: [queries, width]
        sources = for (l, p) in enumerate((p5, p4, p3)) {
            yield Tokens(p) .+ level_embed[l:l + 1]
        }
        positions = for level in levels {
            yield SinePosition(rows=level[0], cols=level[1], width=width)
        }
        let decoder_norm = LayerNorm(;)
        let mask_mlp = MaskMLP(; out=width)
        let (Hm, Wm) = (Hp / 4, Wp / 4)
        pixels = Reshape(mask_features, [1, width, Hm * Wm])
        t = Unsqueeze(query_feat, axis=0)
        masks = Reshape(mask_mlp(decoder_norm(t)) * pixels, [1, queries, Hm, Wm])
        for i in 0:layers {
            let level = i % 3
            mask = AttentionMask(masks, size=levels[level])
            t = MaskedCrossAttention(t, query_embed, sources[level], positions[level], mask; heads)
            t = SelfAttention(t, query_embed; heads)
            t = LayerNorm(t + Linear(ReLU(Linear(t, out=8 * width)), out=width))
            masks = Reshape(mask_mlp(decoder_norm(t)) * pixels, [1, queries, Hm, Wm])
        }
        logits = Linear(decoder_norm(t), out=classes + 1)                 # [1, Q, classes + 1]
    }
    group "Panoptic inference" {
        # masks to the padded input, cropped to the image, resized to the original
        m = Resize(masks, size=(Hp, Wp), mode=:linear)[:, :, 0:H, 0:W]
        m = Sigmoid(Resize(m, size=original, mode=:linear))[0]            # [Q, h, w]
        probs = Softmax(logits[0], axis=-1)
        scores = Max(probs, axes=-1)
        labels = ArgMax(probs, axis=-1)
        keep = And(NotEqual(labels, classes), Greater(scores, 0.8))
        # every pixel goes to the kept query of the highest score x mask probability
        weighted = Where(Reshape(keep, [queries, 1, 1]), Reshape(scores, [queries, 1, 1]) .* m,
                         -1.0)
        owner = ArgMax(weighted, axis=0)                                  # [h, w]
        owned = Equal(Unsqueeze(owner, axis=0), Reshape(arange(stop=queries), [queries, 1, 1]))
        foreground = GreaterEqual(m, 0.5)
        mask_area = Sum(Where(owned, 1.0, 0.0), axes=(1, 2))
        original_area = Sum(Where(foreground, 1.0, 0.0), axes=(1, 2))
        visible = And(owned, foreground)
        visible_area = Sum(Where(visible, 1.0, 0.0), axes=(1, 2))
        valid = And(And(keep, Greater(mask_area, 0.0)),
                    And(Greater(original_area, 0.0), Greater(visible_area, 0.0)))
        valid = And(valid, Not(Less(mask_area ./ original_area, 0.8)))
        # a stuff query joins the segment of the first valid query of its class
        stuff = GreaterEqual(labels, things)
        same = Equal(Reshape(labels, [queries, 1]), Reshape(labels, [1, queries]))
        earlier = Greater(Trilu(ones(shape=[queries, queries]), upper=false, k=-1), 0.5)
        joins = And(And(same, earlier),
                    And(And(Reshape(stuff, [queries, 1]), Reshape(stuff, [1, queries])),
                        Reshape(valid, [1, queries])))
        opens = And(valid, Not(Any(joins, axes=1)))
        count = Trilu(ones(shape=[queries, queries]), upper=false) * Where(opens, 1.0, 0.0)  # ids
        first = ArgMax(Where(Or(joins, Equal(Reshape(arange(stop=queries), [queries, 1]),
                                             Reshape(arange(stop=queries), [1, queries]))),
                             1.0, 0.0),
                       axis=1)
        ids = Where(valid, Gather(count, first), 0.0)
        segment_ids = Where(opens, count, 0.0)
        panoptic = Where(Any(visible, axes=0), Gather(ids, owner), 0.0)
    }
}
```

- **Fidelity:** faithful: `maskformer2_R50_bs16_50ep` of the official detectron2 code with the
  test path of `MaskFormer.forward` and `panoptic_inference` (thing classes are the first 80
  contiguous ids): 44,036,998 parameters (plus 53,120 frozen BN statistics), exactly the released
  `model_final_94dc52.pkl` (`static_query` is `query_feat`). The decoder's prediction head (final
  LayerNorm and mask MLP) is one shared instance, as in the official code; the unused class
  predictions of the intermediate layers are left out. Panoptic inference is written without
  data-dependent shapes: all 100 queries stay, `keep` masks them, the stuff merge picks the first
  earlier valid query of the same class and segment ids are a running count. With the released
  weights on COCO val2017 39769 (resized to 800x1067), the ONNX export gives the segments of an own
  PyTorch transcription of the official code (2 cats, couch, 2 remotes, same ids and categories)
  and the same id for all but one of the 307,200 pixels. Left out: image resizing, semantic and
  instance inference, training.
- **Std ops:** `Conv`, `BatchNorm`, `GroupNorm`, `LayerNorm`, `MaxPool`, `Pad`,
  `MultiScaleDeformableAttention`, `ScaledDotProductAttention`, `Linear`, `MatMul`, `Resize`,
  `Split`, `Softmax`, `Sigmoid`, `Max`, `ArgMax`, `Sum`, `All`, `Any`, `Trilu`, `Gather`, `Reshape`,
  `Rearrange`, `Unsqueeze`, `Where`, `ReLU`, `Concat`, `Stack`, `Expand`, `Equal`, `NotEqual`,
  `Less`, `Greater`, `GreaterEqual`, `And`, `Or`, `Not`.
- **Local layers:** `Bottleneck`, `ResNet50`, `SinePosition` (normalized positions `i + 1`),
  `Centers`, `Tokens`, `EncoderLayer`, `PixelDecoder`, `MaskedCrossAttention`, `SelfAttention`,
  `MaskMLP`, `AttentionMask`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Bowen Cheng, Ishan Misra, Alexander G. Schwing, Alexander Kirillov, Rohit Girdhar,
  "Masked-attention mask transformer for universal image segmentation", CVPR 2022.
  <https://arxiv.org/abs/2112.01527>
- **Code:** <https://github.com/facebookresearch/Mask2Former>
  (`mask2former/maskformer_model.py`, `modeling/pixel_decoder/msdeformattn.py`,
  `modeling/transformer_decoder/mask2former_transformer_decoder.py`)
- **Reference implementation:** Hugging Face Transformers `Mask2FormerForUniversalSegmentation`
  (<https://huggingface.co/docs/transformers/model_doc/mask2former>)
- **Further reading:** Bowen Cheng, Alexander G. Schwing, Alexander Kirillov, "Per-pixel
  classification is not all you need for semantic segmentation", NeurIPS 2021,
  <https://arxiv.org/abs/2107.06278>; Jitesh Jain et al., "OneFormer: one Transformer to rule
  universal image segmentation", 2022, <https://arxiv.org/abs/2211.06220>
