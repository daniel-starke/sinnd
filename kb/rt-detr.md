---
name: RT-DETR
aliases: [Real-Time DEtection TRansformer]
authors: [Yian Zhao, Wenyu Lv, Shangliang Xu, Jinman Wei, Guanzhong Wang, et al.]
organization: [Baidu, Peking University]
published: 2023-04-17
venue: CVPR 2024
field: vision/detection
tags: [transformer, detr, end-to-end-detector, deformable-attention, hybrid-encoder, query-selection, real-time]
parameters:
  RT-DETR-R18: 20M
  RT-DETR-R50: 42M
  RT-DETR-R101: 76M
license: Apache-2.0 (official code and weights)
sinnd: faithful
---

# RT-DETR

RT-DETR (Real-Time DEtection TRansformer) is the first DETR fast enough to compete with YOLO
detectors in real time: an efficient hybrid encoder that applies self-attention only to the
coarsest feature map and fuses scales with convolutions, plus a query selection that starts the
decoder from the encoder features with the best class and localization quality. Without NMS, its
R50 model reached 53.1 AP at 108 FPS on a T4.

## Purpose and applications

YOLO detectors pay for NMS at test time, with a latency that grows with the number of boxes and
thresholds that trade precision against recall; DETRs need no NMS but were far too slow, mostly
because their encoders run attention over all feature levels. RT-DETR makes end-to-end detection
practical for real-time use: video analytics, robotics and edge deployment with TensorRT. Its
decoder can be cut to fewer layers after training to trade accuracy for speed, and it is the base
of RT-DETRv2, D-FINE and the DETR models of the Ultralytics and PaddleDetection packages.

## Key innovations

- **Efficient hybrid encoder**: attention-based intra-scale feature interaction (AIFI), one
  transformer encoder layer on S5 only (400 tokens at 640), and CNN-based cross-scale feature
  fusion (CCFF), a PAN-like path of fusion blocks with RepVGG convolutions; the encoder is
  cheaper and more accurate than multi-scale deformable encoders.
- **Uncertainty-minimal query selection**: the 300 encoder tokens with the best class score
  become the object queries; training adds the disagreement between classification score and
  IoU to the loss (varifocal loss with IoU-aware targets), so that the selected features have
  both high confidence and good localization.
- **Adjustable speed**: decoder layers share the box and class head interface, so dropping the
  last decoder layers at test time trades accuracy for speed without retraining.

## Architecture

ResNet-50-vd (ResNet-D stem of three 3x3 convolutions, average-pooled projection shortcuts,
frozen batch norm) gives C3 to C5. The hybrid encoder projects them to 256 channels, runs AIFI
(post-norm, 8 heads, GELU feed-forward of 1024, 2-D sine-cosine positions) on S5 and fuses the
levels top-down (lateral 1x1, nearest 2x upsampling, concatenation, CSPRep block of three
RepVGG blocks with SiLU) and bottom-up (3x3/2 convolutions), giving P3 to P5. The decoder projects
them again and flattens them to 8400 tokens. Every token gets an anchor box (cell center, size
0.05 x 2^level, invalid near the border); a linear layer with layer norm, a class head and a box
head (offsets to the anchor in logit space) score them, and the 300 tokens with the best class
logit become queries with their boxes as reference. Six post-norm decoder layers (self-attention,
multi-scale deformable cross-attention with 4 points per level and head around the box, ReLU
feed-forward) refine the boxes iteratively; positions of the queries come from their boxes through
one shared two-layer perceptron. The 300 best (query, class) pairs by sigmoid probability are the
detections. Reference variant: official `rtdetr_r50vd_6x_coco`.

| Stage | Operation | Output shape |
|---|---|---|
| Input | RGB image in [0, 1] resized to 640x640 | `[1, 3, 640, 640]` |
| Backbone | ResNet-50-vd C3 to C5 | `[1, 512, 80, 80]`, `[1, 1024, 40, 40]`, `[1, 2048, 20, 20]` |
| AIFI | projection, transformer layer on S5 | `[1, 256, 20, 20]` |
| CCFF | top-down and bottom-up fusion | P3 `[1, 256, 80, 80]` ... P5 `[1, 256, 20, 20]` |
| Query selection | 8400 tokens scored, top 300 | queries `[1, 300, 256]`, boxes `[1, 300, 4]` |
| Decoder | 6 layers with box refinement | `[1, 300, 256]`, boxes `[1, 300, 4]` |
| Output | 300 best (query, class) pairs | boxes `[300, 4]`, scores, labels `[300]` |

## Features

- End-to-end: no NMS and no score threshold needed; fixed 300 outputs, so latency does not depend
  on the image content.
- Speed tuning without retraining by using fewer decoder layers: the fifth of six layers gives
  53.0 instead of 53.1 AP at 8.8 instead of 9.3 ms.
- Backbones ResNet-18/34/50/101-vd, scaled versions with smaller encoders (`r50vd_m`), COCO and
  Objects365+COCO checkpoints in PaddlePaddle and PyTorch.
- Export to ONNX and TensorRT; the grid sampling of deformable attention is the only non-standard
  operator (removed by RT-DETRv2's discrete sampling).

## Compute and data

- **Training data:** COCO train2017, ImageNet-pre-trained backbone; Objects365 pre-training for
  the stronger checkpoints.
- **Training cost:** 72 epochs (6x schedule of 12 epochs) with AdamW, batch size 16 on four V100
  GPUs, EMA with decay 0.9999.
- **Results:** AP on COCO val2017 at 640: RT-DETR-R18 46.4 (217 FPS), R34 48.9, R50 53.1 (108
  FPS on T4 with TensorRT FP16), R101 54.3 (74 FPS); with Objects365 pre-training R50 55.3 in the
  paper (the released checkpoint 55.2), R101 56.2.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| RT-DETR-R18/R34 | 2023 | BasicBlock backbones, 3 and 4 decoder layers, smaller encoder expansion | — |
| RT-DETRv2 | 2024 | different numbers of sampling points per level, optional discrete sampling instead of `grid_sample`, dynamic augmentation and per-size learning rates: 53.4 AP (R50) | — |
| D-FINE | 2024 | boxes as iteratively refined distributions over edge offsets (fine-grained distribution refinement) and self-distillation from the last layer (GO-LSD): D-FINE-L 54.0, X 55.8 AP | — |
| RF-DETR | 2025 | DINOv2 ViT backbone, weight-sharing neural architecture search that evaluates thousands of accuracy-latency configurations without retraining; the 2x-large model is the first real-time detector above 60 AP on COCO | — |
| Ultralytics RT-DETR | 2023 | RT-DETR models such as `rtdetr-l` in the ultralytics package | [Ultralytics YOLO](ultralytics-yolo.md) |

## Lineage

- **Predecessors:** [DETR](detr.md), [Deformable DETR](deformable-detr.md) (multi-scale
  deformable attention, two-stage query selection, box refinement), DINO-DETR (denoising
  training, mixed query selection), [Ultralytics YOLO](ultralytics-yolo.md) and PP-YOLOE (the
  real-time baselines), [RepVGG](repvgg.md) (fusion blocks), [ResNet](resnet.md) (ResNet-D).
- **Successors:** RT-DETRv2, D-FINE, DEIM, RF-DETR, [Grounding DINO](grounding-dino.md) shares
  the DINO-DETR lineage.

## Strengths and weaknesses

### Strengths

- No NMS: stable latency and no IoU or score threshold to tune; better than YOLOv8-L in speed and
  accuracy at the time (53.1 against 52.9 AP).
- The encoder is cheap: attention only over 400 tokens; the rest is convolution.
- Query selection gives the decoder good initial boxes, which speeds up convergence.

### Weaknesses

- Deformable attention needs `grid_sample`, which some accelerators and runtimes lack or run
  slowly.
- Fixed 300 queries cap the number of detections; dense scenes may need more.
- Training needs bipartite matching, denoising query groups and an ImageNet-pre-trained backbone
  (72 epochs on four V100s); YOLO detectors train with simpler dense assignment.

## SiNND

```sinnd
import std.nn

layer ConvNorm(x: [N, C, H, W]; out: int, kernel: int, stride: int = 1) -> (y) {
    """Convolution without bias and batch normalization (`ConvNormLayer`)."""
    y = BatchNorm(Conv(x; out, kernel, stride, pad=(kernel - 1) / 2, use_bias=false))
}

layer Bottleneck(x: [N, C, H, W]; width: int, stride: int, first: bool) -> (y) {
    """
    ResNet-vd bottleneck (`BottleNeck`, variant `d`): the stride sits in the 3x3 convolution; a
    strided projection shortcut averages 2x2 before its 1x1 convolution.
    """
    b = ReLU(ConvNorm(x, out=width, kernel=1))
    b = ReLU(ConvNorm(b; out=width, kernel=3, stride))
    b = ConvNorm(b, out=4 * width, kernel=1)
    if !first {
        y = ReLU(b + x)
    } else if stride == 2 {
        y = ReLU(b + ConvNorm(AvgPool(x, kernel=2, ceil=true), out=4 * width, kernel=1))
    } else {
        y = ReLU(b + ConvNorm(x, out=4 * width, kernel=1))
    }
}

layer PResNet50(img: [N, 3, H, W]) -> (c3, c4, c5) {
    """
    ResNet-50-vd (`PResNet`, depth 50, variant `d`, frozen batch norm): a stem of three 3x3
    convolutions, then the stages C2 to C5; returns C3 to C5 (strides 8, 16, 32).
    """
    x = ReLU(ConvNorm(img, out=32, kernel=3, stride=2))
    x = ReLU(ConvNorm(x, out=32, kernel=3))
    x = ReLU(ConvNorm(x, out=64, kernel=3))
    x = MaxPool(x, kernel=3, stride=2, pad=:same)
    # (blocks, width, stride) of the stages
    feats = for stage in ((3, 64, 1), (4, 128, 2), (6, 256, 2), (3, 512, 2)) {
        for i in 0:stage[0] {
            x = Bottleneck(x, width=stage[1], stride=ifelse(i == 0, stage[2], 1), first=i == 0)
        }
        yield x
    }
    (_, c3, c4, c5) = feats
}

layer SinCos2d(; rows: int, cols: int, width: int) -> (pos: [rows * cols, width]) {
    """
    2-D sine-cosine position embedding of the encoder: `sin` and `cos` of the row and of the
    column index at `width / 4` frequencies `1 / 10000^(j / (width / 4))`; row features first.
    """
    let quarter = width / 4
    let omega = for j in 0:quarter {
        yield 1.0 / 10000.0^(1.0 * j / quarter)
    }
    let row_steps = for i in 0:rows {
        yield 1.0 * i
    }
    let col_steps = for j in 0:cols {
        yield 1.0 * j
    }
    o = Reshape(const(omega), [1, quarter])
    h = Reshape(Expand(Reshape(const(row_steps), [rows, 1]), [rows, cols]), [rows * cols, 1]) .* o
    w = Reshape(Expand(Reshape(const(col_steps), [1, cols]), [rows, cols]), [rows * cols, 1]) .* o
    pos = Concat(sin(h), cos(h), sin(w), cos(w), axis=1)
}

@repeat(heads)
layer SelfAttention(x: [N, Q, D], pos: [Q, D]; heads: int) -> (y: [N, Q, D]) {
    """`nn.MultiheadAttention`; positions are added to queries and keys, not to values."""
    qk = x .+ pos
    a = ScaledDotProductAttention(Linear(qk, out=D), Linear(qk, out=D), Linear(x, out=D); heads)
    y = Linear(a, out=D)
}

layer AIFI(x: [N, D, H, W]; heads: int, ffn: int) -> (y: [N, D, H, W]) {
    """
    Attention-based intra-scale feature interaction: one post-norm transformer encoder layer
    (GELU feed-forward network) over the tokens of the top level only.
    """
    pos = SinCos2d(rows=H, cols=W, width=D)
    t = Rearrange(x, [N, D, H, W], [N, (H, W), D])
    t = LayerNorm(t + SelfAttention(t, pos; heads))
    t = LayerNorm(t + Linear(GELU(Linear(t, out=ffn)), out=D))
    y = Rearrange(t, [N, (H, W), D], [N, D, H, W])
}

layer CSPRep(x: [N, C, H, W]; out: int, blocks: int = 3) -> (y) {
    """
    CSP block with RepVGG bottlenecks (`CSPRepLayer`, expansion 1): a 1x1 branch through
    `blocks` RepVGG blocks (3x3 and 1x1 convolutions with batch norm, summed, SiLU) plus a second
    1x1 branch.
    """
    a = SiLU(ConvNorm(x; out, kernel=1))
    for i in 0:blocks {
        a = SiLU(ConvNorm(a; out, kernel=3) + ConvNorm(a; out, kernel=1))
    }
    y = a + SiLU(ConvNorm(x; out, kernel=1))
}

layer HybridEncoder(c3, c4, c5; width: int, heads: int, ffn: int) -> (p3, p4, p5) {
    """
    Efficient hybrid encoder: projections to `width`, AIFI on the top level, then the
    CNN-based cross-scale feature fusion (CCFM): top-down with lateral 1x1 convolutions and
    nearest upsampling, bottom-up with 3x3/2 convolutions, CSPRep blocks after each fusion.
    """
    s3 = BatchNorm(Conv(c3, out=width, kernel=1, use_bias=false))
    s4 = BatchNorm(Conv(c4, out=width, kernel=1, use_bias=false))
    s5 = BatchNorm(Conv(c5, out=width, kernel=1, use_bias=false))
    s5 = AIFI(s5; heads, ffn)
    l5 = SiLU(ConvNorm(s5, out=width, kernel=1))
    t4 = CSPRep(Concat(Resize(l5, scale=(2, 2)), s4, axis=1), out=width)
    l4 = SiLU(ConvNorm(t4, out=width, kernel=1))
    p3 = CSPRep(Concat(Resize(l4, scale=(2, 2)), s3, axis=1), out=width)
    p4 = CSPRep(Concat(SiLU(ConvNorm(p3, out=width, kernel=3, stride=2)), l4, axis=1), out=width)
    p5 = CSPRep(Concat(SiLU(ConvNorm(p4, out=width, kernel=3, stride=2)), l5, axis=1), out=width)
}

layer BoxHead(x: [N, Q, D]) -> (y: [N, Q, 4]) {
    """Three-layer perceptron to four box values (`MLP(hidden_dim, hidden_dim, 4, 3)`)."""
    y = Linear(ReLU(Linear(ReLU(Linear(x, out=D)), out=D)), out=4)
}

layer QueryPosHead(boxes: [N, Q, 4]; width: int) -> (y: [N, Q, width]) {
    """Query position embedding of the boxes: two-layer perceptron (`query_pos_head`)."""
    y = Linear(ReLU(Linear(boxes, out=2 * width)), out=width)
}

layer DecoderLayer(t: [N, Q, D], query_pos: [N, Q, D], boxes: [N, Q, 4], memory: [N, S, D];
                   levels: ((int, int)...), heads: int, ffn: int)
    -> (y) {
    """
    Decoder layer: self-attention among the queries, multi-scale deformable cross-attention with
    four points per level around each query's box, ReLU feed-forward network; post-norm.
    """
    let L = len(levels)
    qk = t + query_pos
    a = ScaledDotProductAttention(Linear(qk, out=D), Linear(qk, out=D), Linear(t, out=D); heads)
    y = LayerNorm(t + Linear(a, out=D))
    reference = Expand(Unsqueeze(boxes, axis=2), [N, Q, L, 4])
    y = LayerNorm(y + MultiScaleDeformableAttention(y + query_pos, reference, memory;
                                                    levels, heads))
    y = LayerNorm(y + Linear(ReLU(Linear(y, out=ffn)), out=D))
}

layer Anchors(; levels: ((int, int)...), eps: float = 0.01) -> (anchors) {
    """
    Anchor boxes `(x, y, w, h)` of all level cells in logit space (`_generate_anchors`): cell
    centers and a size of `0.05 * 2^level`; anchors with a value outside `(eps, 1 - eps)` are
    invalid and get `inf`.
    """
    parts = for l in 0:len(levels) {
        let (rows, cols) = levels[l]
        let xs = for j in 0:cols {
            yield (j + 0.5) / cols
        }
        let ys = for i in 0:rows {
            yield (i + 0.5) / rows
        }
        px = Reshape(Expand(Reshape(const(xs), [1, cols]), [rows, cols]), [rows * cols, 1])
        py = Reshape(Expand(Reshape(const(ys), [rows, 1]), [rows, cols]), [rows * cols, 1])
        yield Concat(px, py, full([rows * cols, 2], 0.05 * 2.0^l), axis=1)
    }
    a = Concat(parts..., axis=0)
    valid = All((a .> eps) .& (a .< 1.0 - eps), axes=(1,))
    anchors = Where(Unsqueeze(valid, axis=1), log(a ./ (1.0 - a)), inf)
}

model RTDETR(img: [1, 3, 640, 640];
             classes: int = 80, queries: int = 300, width: int = 256, heads: int = 8,
             ffn: int = 1024, depth: int = 6, original: (int, int) = (640, 480))
    -> (boxes: [300, 4], scores: [300], labels: [300]) {
    """
    RT-DETR R50 (official `rtdetr_r50vd_6x_coco`) for one RGB image in [0, 1] resized to 640x640,
    the original image being `original` = (width, height). The 300 best (query, class) pairs
    are the detections; there is no NMS.
    """
    (c3, c4, c5) = PResNet50(img)
    (p3, p4, p5) = HybridEncoder(c3, c4, c5; width, heads, ffn)
    # decoder input projections, flattened levels
    s3 = BatchNorm(Conv(p3, out=width, kernel=1, use_bias=false))
    s4 = BatchNorm(Conv(p4, out=width, kernel=1, use_bias=false))
    s5 = BatchNorm(Conv(p5, out=width, kernel=1, use_bias=false))
    let levels = ((80, 80), (40, 40), (20, 20))
    tokens = for s in (s3, s4, s5) {
        yield Rearrange(s, [1, width, Hs, Ws], [1, (Hs, Ws), width])
    }
    memory = Concat(tokens..., axis=1)                                 # [1, 8400, width]
    # uncertainty-minimal query selection: the `queries` tokens with the best class logit
    anchors = Anchors(levels=levels)
    valid = Where(anchors[:, 0:1] .== inf, 0.0, 1.0)
    selected = LayerNorm(Linear(memory .* valid, out=width))
    enc_logits = Linear(selected, out=classes)
    enc_boxes = BoxHead(selected) .+ anchors
    (_, picked) = TopK(Max(enc_logits, axes=(2,)), k=queries)
    t = Gather(selected, picked[0], axis=1)                            # [1, queries, width]
    ref = sigmoid(Gather(enc_boxes, picked[0], axis=1))
    # decoder with iterative box refinement; queries' positions from their boxes, one head for
    # all layers
    let pos_head = QueryPosHead(; width)
    for i in 0:depth {
        query_pos = pos_head(ref)
        t = DecoderLayer(t, query_pos, ref, memory; levels, heads, ffn)
        r = min(max(ref, 0.0), 1.0)
        shift = log(max(r, 1e-5) ./ max(1.0 - r, 1e-5))
        ref = sigmoid(BoxHead(t) + shift)
    }
    logits = Linear(t[0], out=classes)
    # the 300 best (query, class) pairs by sigmoid probability
    (scores, best) = TopK(Reshape(sigmoid(logits), [queries * classes]), k=300)
    owner = Reshape(Expand(Reshape(arange(queries), [queries, 1]), [queries, classes]), [_])
    labels = Gather(Reshape(Expand(Reshape(arange(classes), [1, classes]), [queries, classes]),
                            [_]), best)
    c = Gather(ref[0], Gather(owner, best))
    corners = Concat(c[:, 0:2] - 0.5 * c[:, 2:4], c[:, 0:2] + 0.5 * c[:, 2:4], axis=-1)
    boxes = corners .* const((1.0 * original[0], 1.0 * original[1], 1.0 * original[0],
                              1.0 * original[1]))
}
```

- **Fidelity:** faithful: the evaluation path of the official PyTorch `rtdetr_r50vd_6x_coco`
  (`PResNet` depth 50 variant `d` with frozen batch norm, `HybridEncoder` with one AIFI layer and
  CSPRep blocks of three RepVGG blocks, `RTDETRTransformer` with 300 queries and 6 decoder layers,
  `RTDETRPostProcessor` with focal-loss scores and 300 detections): 42,821,084 parameters, the
  42,944,620 tensors of the released checkpoint minus the denoising class embedding (training only)
  and the class heads of decoder layers 1 to 5 (unused at test time). The RepVGG blocks keep their
  train-time form (3x3 and 1x1 branches; `convert_to_deploy` merges them). The anchor validity
  mask zeroes the memory only for the query selection, as in the code; invalid anchors get `inf`.
  With the released weights the ONNX export gives the detections of an own transcription of the
  official code on COCO val2017 image 39769 (couch, two cats, two remotes at 0.92 to 0.97; the
  20 best pairs identical, all scores within 3e-6, lower ranks with equal scores may change
  places). The paper and README report 42M parameters. Left out: resizing, and training
  (denoising queries, varifocal and box losses, auxiliary heads).
- **Std ops:** `Conv`, `BatchNorm`, `ReLU`, `SiLU`, `GELU`, `MaxPool`, `AvgPool`, `Resize`
  (nearest), `Linear`, `LayerNorm`, `ScaledDotProductAttention`, `MultiScaleDeformableAttention`,
  `TopK`, `Max`, `All`, `Where`, `Gather`, `sigmoid`, `log`, `sin`, `cos`, `min`, `max`, `const`,
  `full`, `arange`, `Reshape`, `Rearrange`, `Expand`, `Unsqueeze`, `Concat`.
- **Local layers:** `ConvNorm`, `Bottleneck`, `PResNet50`, `SinCos2d`, `SelfAttention`, `AIFI`,
  `CSPRep`, `HybridEncoder`, `BoxHead`, `QueryPosHead` (one shared instance), `DecoderLayer`,
  `Anchors`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Yian Zhao, Wenyu Lv, Shangliang Xu, Jinman Wei, Guanzhong Wang, Qingqing Dang, Yi
  Liu, Jie Chen, "DETRs beat YOLOs on real-time object detection", CVPR 2024.
  <https://arxiv.org/abs/2304.08069>
- **Code:** <https://github.com/lyuwenyu/RT-DETR> (`rtdetr_pytorch/src/zoo/rtdetr/hybrid_encoder.py`,
  `rtdetr_decoder.py`, `rtdetr_postprocessor.py`, `src/nn/backbone/presnet.py`,
  `configs/rtdetr/include/rtdetr_r50vd.yml`)
- **Reference implementation:** PaddleDetection RT-DETR
  <https://github.com/PaddlePaddle/PaddleDetection/tree/develop/configs/rtdetr>
- **Further reading:** Wenyu Lv et al., "RT-DETRv2: improved baseline with bag-of-freebies for
  real-time detection transformer", 2024, <https://arxiv.org/abs/2407.17140>; Yansong Peng et al.,
  "D-FINE: redefine regression task in DETRs as fine-grained distribution refinement", 2024,
  <https://arxiv.org/abs/2410.13842>; Isaac Robinson et al., "RF-DETR: neural architecture search
  for real-time detection transformers", 2025, <https://arxiv.org/abs/2511.09554>
