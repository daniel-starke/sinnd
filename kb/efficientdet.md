---
name: EfficientDet
aliases: [BiFPN]
authors: [Mingxing Tan, Ruoming Pang, Quoc V. Le]
organization: [Google Research, Brain Team]
published: 2019-11-20
venue: CVPR 2020
field: vision/detection
tags: [cnn, one-stage-detector, bifpn, feature-pyramid, compound-scaling, anchors, soft-nms, depthwise-separable]
parameters:
  EfficientDet-D0: 3.9M
  EfficientDet-D1: 6.6M
  EfficientDet-D4: 20.7M
  EfficientDet-D7x: 77M
compute:
  EfficientDet-D0: 2.5 GFLOPs @ 512²
  EfficientDet-D4: 55 GFLOPs @ 1024²
  EfficientDet-D7x: 410 GFLOPs @ 1536²
license: Apache-2.0
sinnd: faithful
---

# EfficientDet

EfficientDet is a family of one-stage detectors built from an EfficientNet backbone, a weighted
bi-directional feature pyramid (BiFPN) and shared class and box networks, scaled together from
D0 to D7x by one compound coefficient. At every size it reached the accuracy of earlier detectors
with several times fewer parameters and FLOPs (D7x: 55.1 AP on COCO test-dev).

## Purpose and applications

Detectors before EfficientDet were scaled by picking a bigger backbone or a larger input alone,
and their feature pyramids (FPN, PANet, NAS-FPN) summed features of different resolutions with
equal weight. EfficientDet asks how to build a detector that is efficient across a wide range of
resource budgets, from mobile to data center, and answers with an efficient multi-scale fusion
and a joint scaling rule for all parts. Its models are used in on-device and edge detection
(EfficientDet-Lite in TensorFlow Lite Model Maker), as strong baselines, and the BiFPN is reused
as a neck in many later detectors and segmenters.

## Key innovations

- **BiFPN**: a feature pyramid with top-down and bottom-up paths, without nodes that have only
  one input, with an extra edge from each input to the output of its level, repeated as a layer
  `D_bifpn` times.
- **Fast normalized fusion**: every BiFPN node sums its resized inputs with learned weights
  `relu(w_i) / (ε + Σ relu(w_j))`, ε = 1e-4: nearly the accuracy of softmax weights and up to
  30% faster on GPU.
- **Compound scaling for detection**: one coefficient φ scales the backbone (B0 to B6), the BiFPN
  width `64 · 1.35^φ` and depth `3 + φ`, the depth of the class and box networks `3 + ⌊φ/3⌋` and
  the input size `512 + 128 φ`.

## Architecture

EfficientNet-B0 (reference variant D0) gives the features C3 to C5 (40, 112 and 320 channels at
strides 8, 16 and 32); P6 is a 1x1 convolution with batch norm of C5 followed by a 3x3 stride-2
max pooling, P7 another max pooling of P6. Three BiFPN layers of 64 channels follow: each node
resizes its inputs (nearest 2x upsampling, 3x3 stride-2 max pooling, 1x1 convolutions where the
channel count differs), fuses them with fast normalized fusion, and applies swish, a separable
3x3 convolution and batch norm. The class and box networks are three separable convolutions with
swish shared by P3 to P7, with a batch norm per level, and a separable prediction convolution: 9
anchors (3 octave scales, aspect ratios 1, 2, 1/2, size 4 times the stride) times 90 class logits
or 4 box deltas. The official inference keeps for every anchor its best class, decodes all 49,104
boxes and applies Gaussian soft-NMS (σ = 0.5) over all classes until 100 detections or no score
above 0.001; boxes are clipped to the 512x512 input and scaled back to the original image.
TensorFlow `SAME` padding is used throughout. Reference variant: official automl
`efficientdet-d0`.

| Stage | Operation | Output shape |
|---|---|---|
| Input | normalized RGB, resized to fit 512 and padded | `[1, 3, 512, 512]` |
| C3 to C5 | EfficientNet-B0 stages | `[1, 40, 64, 64]`, `[1, 112, 32, 32]`, `[1, 320, 16, 16]` |
| P6, P7 | 1x1 convolution, max pooling | `[1, 64, 8, 8]`, `[1, 64, 4, 4]` |
| BiFPN | 3 layers, 64 channels | `[1, 64, 64, 64]` ... `[1, 64, 4, 4]` |
| Heads | class and box networks per level | `[1, 810, H, W]`, `[1, 36, H, W]` |
| Candidates | best class per anchor, decoding | `[49104, 4]`, `[49104]` |
| Output | soft-NMS, at most 100 | boxes `[_, 4]`, scores, labels `[_]` |

## Features

- One family from 3.9M (D0, 512x512) to 77M parameters (D7x, 1536x1536).
- Separable convolutions everywhere after the backbone; depthwise-friendly and small, which made
  the Lite variants (ReLU6, plain sum fusion) quantize to int8 with little loss.
- Released by Google with TF1 and TF2/Keras code, COCO checkpoints for D0 to D7x and Lite0 to
  Lite4; widely ported (Ross Wightman's `effdet` for PyTorch, TensorRT samples).

## Compute and data

- **Training data:** COCO 2017 train; flipping and scale jittering [0.1, 2.0].
- **Training cost:** D0 to D6 for 300 epochs with batch size 128 on 32 TPUv3 cores (D7, D7x 600
  epochs on 128 cores); SGD with momentum 0.9, weight decay 4e-5, learning rate warmed up to 0.16
  and cosine-annealed, focal loss with α = 0.25 and γ = 1.5, exponential moving average 0.9998.
- **Results:** D0: 34.6 AP on COCO test-dev (34.3 val) with 3.9M parameters and 2.5 GFLOPs, 10.2
  ms on V100; D4: 49.7 AP; D7x: 55.1 AP with 77M parameters and 410 GFLOPs.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| EfficientDet-D1 to D6 | 2019 | compound scaling: B1 to B6 backbones, 88 to 384 BiFPN channels, 4 to 8 BiFPN layers, 640 to 1280 inputs | — |
| EfficientDet-D7, D7x | 2020 | 1536 input; D7x with a B7 backbone, an extra level P8 and unweighted sum fusion | — |
| EfficientDet-Lite0 to Lite4 | 2021 | EfficientNet-Lite backbones, ReLU6, plain sum fusion, smaller anchors, for int8 on mobile | — |
| Det-AdvProp | 2021 | adversarial data augmentation for training the same detectors | — |

## Lineage

- **Predecessors:** [RetinaNet](retinanet.md) (anchors, focal loss, shared heads),
  [FPN](fpn.md), PANet, NAS-FPN, [EfficientNet](efficientnet.md) (backbone and compound
  scaling), [MobileNet](mobilenet.md) (separable convolutions).
- **Successors:** EfficientDet-Lite; BiFPN necks in later detectors and segmenters; real-time
  detectors with top-down and bottom-up necks such as [Ultralytics YOLO](ultralytics-yolo.md).

## Strengths and weaknesses

### Strengths

- Best accuracy per FLOP and per parameter of its time: D0 matches YOLOv3 with 28x fewer FLOPs.
- One recipe scales from mobile to server models.
- Weighted fusion learns which resolution matters per node at negligible cost.

### Weaknesses

- FLOP-efficient but not always latency-efficient: depthwise convolutions and many small fusion
  nodes run slower on GPUs than their FLOPs suggest.
- Long training (300 to 600 epochs) and TPU-scale batches to reach the reported accuracy.
- Anchors and NMS remain; soft-NMS over all classes is sequential and slow on accelerators.

## SiNND

```sinnd
import std.nn

layer SameConv(x: [N, C, H, W]; out: int, kernel: int, stride: int = 1, groups: int = 1,
               use_bias: bool = false)
    -> (y) {
    """
    Convolution with TensorFlow `SAME` padding: the output has `cdiv(size, stride)` rows and
    columns; an odd padding total puts the extra row and column at the bottom and right.
    """
    let rows = max((cdiv(H, stride) - 1) * stride + kernel - H, 0)
    let cols = max((cdiv(W, stride) - 1) * stride + kernel - W, 0)
    padded = Pad(x, (0, 0, rows ÷ 2, cols ÷ 2, 0, 0, rows - rows ÷ 2, cols - cols ÷ 2))
    y = Conv(padded; out, kernel, stride, groups, use_bias)
}

layer MaxPoolSame(x: [N, C, H, W]) -> (y) {
    """3x3 max pooling with stride 2 and TensorFlow `SAME` padding (padded cells are ignored)."""
    let rows = max((cdiv(H, 2) - 1) * 2 + 3 - H, 0)
    let cols = max((cdiv(W, 2) - 1) * 2 + 3 - W, 0)
    padded = Pad(x, (0, 0, rows ÷ 2, cols ÷ 2, 0, 0, rows - rows ÷ 2, cols - cols ÷ 2),
                 value=-inf)
    y = MaxPool(padded, kernel=3, stride=2)
}

layer MBConv(x: [N, C, H, W]; out: int, kernel: int, stride: int, expand: int) -> (y) {
    """
    Mobile inverted bottleneck of EfficientNet: 1x1 expansion, depthwise convolution,
    squeeze-and-excitation (reduced to a quarter of the input channels, swish and sigmoid),
    linear 1x1 projection; identity shortcut when the shape stays. Batch norm epsilon 1e-3.
    """
    let hidden = C * expand
    h = x
    if expand != 1 {
        h = SiLU(BatchNorm(SameConv(h, out=hidden, kernel=1), eps=1e-3))
    }
    h = SiLU(BatchNorm(SameConv(h; out=hidden, kernel, stride, groups=hidden), eps=1e-3))
    squeezed = Reshape(GlobalAvgPool(h), [N, hidden, 1, 1])
    gate = sigmoid(Conv(SiLU(Conv(squeezed, out=max(1, C ÷ 4), kernel=1)), out=hidden,
                        kernel=1))
    y = BatchNorm(SameConv(h .* gate; out, kernel=1), eps=1e-3)
    if stride == 1 && C == out {
        y = y + x
    }
}

layer EfficientNetB0(img: [N, 3, H, W]) -> (c3, c4, c5) {
    """
    EfficientNet-B0 feature extractor: stem and seven MBConv stages; the outputs of the stages
    with 40, 112 and 320 channels are the features of strides 8, 16 and 32.
    """
    x = SiLU(BatchNorm(SameConv(img, out=32, kernel=3, stride=2), eps=1e-3))
    # (repeats, kernel, stride, expansion, channels) of each stage
    let stages = ((1, 3, 1, 1, 16), (2, 3, 2, 6, 24), (2, 5, 2, 6, 40), (3, 3, 2, 6, 80),
                  (3, 5, 1, 6, 112), (4, 5, 2, 6, 192), (1, 3, 1, 6, 320))
    feats = for stage in stages {
        for i in 0:stage[0] {
            x = MBConv(x, out=stage[4], kernel=stage[1], stride=ifelse(i == 0, stage[2], 1),
                       expand=stage[3])
        }
        yield x
    }
    (_, _, c3, _, c4, _, c5) = feats
}

layer SepConv(x: [N, C, H, W]; out: int) -> (y) {
    """Separable 3x3 convolution: depthwise without bias, then pointwise with bias."""
    y = Conv(Conv(x, out=C, kernel=3, pad=:same, groups=C, use_bias=false); out, kernel=1)
}

layer Resample(x: [N, C, H, W]; width: int) -> (y) {
    """1x1 convolution and batch norm to `width` channels if the input has another width."""
    if C != width {
        y = BatchNorm(Conv(x, out=width, kernel=1), eps=1e-3)
    } else {
        y = x
    }
}

layer FuseNode(xs...: [N, C, H, W]) -> (y) {
    """
    BiFPN node: fast normalized fusion `sum(relu(w_i) x_i) / (sum(relu(w_j)) + 1e-4)` of its
    resampled inputs, then swish, separable convolution and batch norm.
    """
    param weight: [len(xs)]
    w = ReLU(weight)
    total = Sum(w, axes=0) + 1e-4
    fused = xs[0] .* w[0:1] ./ total
    for i in 1:len(xs) {
        fused = fused + xs[i] .* w[i:i + 1] ./ total
    }
    y = BatchNorm(SepConv(SiLU(fused), out=C), eps=1e-3)
}

layer BiFPNCell(p3, p4, p5, p6, p7; width: int) -> (o3, o4, o5, o6, o7) {
    """
    One BiFPN layer: a top-down path P7 to P3 and a bottom-up path P3 to P7 with an extra edge
    from every input to its output node. Coarser inputs are upsampled 2x (nearest), finer ones
    max pooled; every input that is not `width` channels wide gets its own 1x1 projection.
    """
    t6 = FuseNode(Resample(p6; width), Resize(Resample(p7; width), scale=(2, 2)))
    t5 = FuseNode(Resample(p5; width), Resize(t6, scale=(2, 2)))
    t4 = FuseNode(Resample(p4; width), Resize(t5, scale=(2, 2)))
    o3 = FuseNode(Resample(p3; width), Resize(t4, scale=(2, 2)))
    o4 = FuseNode(Resample(p4; width), t4, MaxPoolSame(o3))
    o5 = FuseNode(Resample(p5; width), t5, MaxPoolSame(o4))
    o6 = FuseNode(Resample(p6; width), t6, MaxPoolSame(o5))
    o7 = FuseNode(Resample(p7; width), MaxPoolSame(o6))
}

layer HeadNet(p3, p4, p5, p6, p7; width: int, out: int) -> (y3, y4, y5, y6, y7) {
    """
    Class or box network: three separable convolutions shared by all levels, each followed by a
    batch norm of its own per level and swish, then a shared separable prediction convolution.
    """
    let convs = for i in 0:3 {
        yield SepConv(; out=width)
    }
    let predict = SepConv(; out)
    outs = for f in (p3, p4, p5, p6, p7) {
        x = f
        for i in 0:3 {
            x = SiLU(BatchNorm(convs[i](x), eps=1e-3))
        }
        yield predict(x)
    }
    (y3, y4, y5, y6, y7) = outs
}

layer Anchors(; size: int, level: int) -> (anchors) {
    """
    The anchors `(y1, x1, y2, x2)` of one level, location by location (row-major), each with 3
    octave scales times 3 aspect ratios: size `4 * stride * 2^(octave / 3)`, widths times
    `sqrt(ratio)` and heights over it, ratios 1, 2 and 1/2.
    """
    let stride = 2^level
    let cells = size / stride
    let ratios = (1.0, 2.0, 0.5)
    let half_widths = for a in 0:9 {
        yield 4.0 * stride * exp(log(2.0) * (a ÷ 3) / 3) * sqrt(ratios[a % 3]) / 2
    }
    let half_heights = for a in 0:9 {
        yield 4.0 * stride * exp(log(2.0) * (a ÷ 3) / 3) / sqrt(ratios[a % 3]) / 2
    }
    let centers = for i in 0:cells {
        yield stride / 2.0 + stride * i
    }
    cy = Reshape(Expand(Reshape(const(centers), [cells, 1, 1]), [cells, cells, 9]), [_, 1])
    cx = Reshape(Expand(Reshape(const(centers), [1, cells, 1]), [cells, cells, 9]), [_, 1])
    hw = Reshape(Expand(Reshape(const(half_widths), [1, 9]), [cells * cells, 9]), [_, 1])
    hh = Reshape(Expand(Reshape(const(half_heights), [1, 9]), [cells * cells, 9]), [_, 1])
    anchors = Concat(cy - hh, cx - hw, cy + hh, cx + hw, axis=-1)
}

layer Flat(x: [1, P, H, W]; last: int) -> (y) {
    """Per-location outputs `[1, A * last, H, W]` as rows `[H * W * A, last]`."""
    y = Rearrange(x, [1, (A, last), H, W], [(H, W, A), last])
}

model EfficientDet(img: [1, 3, 512, 512]; classes: int = 90, width: int = 64,
                   scale: float = 0.8)
    -> (boxes, scores, labels) {
    """
    EfficientDet-D0 (official automl, TF2 Keras) for one RGB image normalized with the ImageNet
    mean and standard deviation, resized by `scale` to fit 512x512 and zero-padded at the bottom
    and right. Detections are `(y1, x1, y2, x2)` in original image coordinates, labels from 1
    (COCO ids), scores after soft-NMS.
    """
    (c3, c4, c5) = EfficientNetB0(img)
    p6 = MaxPoolSame(Resample(c5; width))
    p7 = MaxPoolSame(p6)
    (p3, p4, p5) = (c3, c4, c5)
    for repeat in 0:3 {
        (p3, p4, p5, p6, p7) = BiFPNCell(p3, p4, p5, p6, p7; width)
    }
    (k3, k4, k5, k6, k7) = HeadNet(p3, p4, p5, p6, p7; width, out=9 * classes)
    (d3, d4, d5, d6, d7) = HeadNet(p3, p4, p5, p6, p7; width, out=36)
    logits = Concat(Flat(k3, last=classes), Flat(k4, last=classes), Flat(k5, last=classes),
                    Flat(k6, last=classes), Flat(k7, last=classes), axis=0)
    deltas = Concat(Flat(d3, last=4), Flat(d4, last=4), Flat(d5, last=4), Flat(d6, last=4),
                    Flat(d7, last=4), axis=0)
    anchors = Concat(Anchors(size=512, level=3), Anchors(size=512, level=4),
                     Anchors(size=512, level=5), Anchors(size=512, level=6),
                     Anchors(size=512, level=7), axis=0)
    # global post-processing: the best class per anchor, decoded boxes
    best = sigmoid(Max(logits, axes=1))
    owner = ArgMax(logits, axis=1)
    ya = (anchors[:, 0:1] + anchors[:, 2:3]) / 2.0
    xa = (anchors[:, 1:2] + anchors[:, 3:4]) / 2.0
    ha = anchors[:, 2:3] - anchors[:, 0:1]
    wa = anchors[:, 3:4] - anchors[:, 1:2]
    w = exp(deltas[:, 3:4]) .* wa
    h = exp(deltas[:, 2:3]) .* ha
    yc = deltas[:, 0:1] .* ha + ya
    xc = deltas[:, 1:2] .* wa + xa
    found = Concat(yc - h / 2.0, xc - w / 2.0, yc + h / 2.0, xc + w / 2.0, axis=-1)
    area = (found[:, 2] - found[:, 0]) .* (found[:, 3] - found[:, 1])
    # Gaussian soft-NMS (sigma 0.5) of TensorFlow's NonMaxSuppressionV5: take the best box,
    # decay all others by exp(-iou^2 / 0.5), until 100 boxes or no score above 0.001
    let K = size(anchors, 0)
    s = Where(best .> 0.001, best, 0.0)
    kept = zeros_like(best)
    picked = while Max(s) .> 0.001, max=100, axis=0 {
        i = ArgMax(s, axis=0)
        b = Gather(found, i)
        inter_h = max(min(found[:, 2], b[2]) - max(found[:, 0], b[0]), 0.0)
        inter_w = max(min(found[:, 3], b[3]) - max(found[:, 1], b[1]), 0.0)
        inter = inter_h .* inter_w
        iou = inter ./ (Gather(area, i) .+ area - inter)
        chosen = arange(K) .== i
        kept = Where(chosen, s, kept)
        s = Where(chosen, 0.0, s .* exp(-2.0 * iou .* iou))
        yield i
    }
    edges = const((512.0, 512.0, 512.0, 512.0))
    boxes = max(min(Gather(found, picked), edges), 0.0) / scale
    scores = Gather(kept, picked)
    labels = Gather(owner, picked) + 1
}
```

- **Fidelity:** faithful: the inference path of the official automl TF2 Keras model
  `efficientdet-d0` (`EfficientDetNet` with `efficientnet-b0`, `bifpn_config` with `fastattn`,
  `ClassNet` and `BoxNet` with per-level batch norm, `Anchors`, `postprocess_global` with
  `nms_configs` `gaussian`): 3,880,067 learnable parameters plus 47,136 batch norm statistics. TF
  `SAME` padding becomes an explicit `Pad` (bottom and right for odd totals, `-inf` before max
  pooling). Soft-NMS is the greedy algorithm of TensorFlow's `NonMaxSuppressionV5` written as a
  `while` loop: take the highest score, record it, decay every score by `exp(-2 iou²)`
  (`soft_nms_sigma` 0.25), stop after 100 detections or when no score exceeds 0.001. Boxes are
  `(y1, x1, y2, x2)` as in the official output. Compared with a TensorFlow transcription of the
  official path (the same layers with `tf.nn` `SAME` convolutions and pooling, the official
  anchor and decoding code, and TensorFlow's own soft-NMS kernel), the ONNX export with scaled
  random weights gives the same detections (largest difference 3e-7 in the scores and 1.2e-4 in
  boxes of hundreds of pixels), also when the loop stops early; with nearly equal scores the
  order of ties can differ. Left out: resizing, normalization and padding of the image, and
  training (anchor labeling, focal and Huber losses).
- **Std ops:** `Conv` (also depthwise), `BatchNorm`, `SiLU`, `ReLU`, `sigmoid`, `Pad`, `MaxPool`,
  `Resize` (nearest), `GlobalAvgPool`, `Reshape`, `Rearrange`, `Expand`, `Concat`, `const`, `Sum`,
  `Max`, `ArgMax`, `Gather`, `Where`, `arange`, `zeros_like`, `exp`, `min`, `max`.
- **Local layers:** `SameConv`, `MaxPoolSame`, `MBConv`, `EfficientNetB0`, `SepConv`, `Resample`,
  `FuseNode`, `BiFPNCell`, `HeadNet` (shared convolutions, batch norm per level), `Anchors`,
  `Flat`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime; soft-NMS becomes a
  `Loop`).

## References

- **Paper:** Mingxing Tan, Ruoming Pang, Quoc V. Le, "EfficientDet: scalable and efficient object
  detection", CVPR 2020. <https://arxiv.org/abs/1911.09070>
- **Code:** <https://github.com/google/automl/tree/master/efficientdet>
  (`tf2/efficientdet_keras.py`, `tf2/postprocess.py`, `tf2/anchors.py`, `hparams_config.py`)
- **Reference implementation:** Ross Wightman, `effdet` (PyTorch)
  <https://github.com/rwightman/efficientdet-pytorch>
- **Further reading:** Mingxing Tan, Quoc V. Le, "EfficientNet: rethinking model scaling for
  convolutional neural networks", ICML 2019, <https://arxiv.org/abs/1905.11946>; Navaneeth
  Bodla et al., "Soft-NMS: improving object detection with one line of code", ICCV 2017,
  <https://arxiv.org/abs/1704.04503>
