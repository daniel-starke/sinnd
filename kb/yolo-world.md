---
name: YOLO-World
authors: [Tianheng Cheng, Lin Song, Yixiao Ge, Wenyu Liu, Xinggang Wang, et al.]
organization: [Tencent AI Lab, ARC Lab (Tencent PCG), Huazhong University of Science and Technology]
published: 2024-01-30
venue: CVPR 2024
field: vision/detection
fields: [multimodal]
tags: [cnn, one-stage-detector, open-vocabulary, vision-language, clip, anchor-free, reparameterization, real-time]
parameters:
  YOLO-World v2-L (with CLIP ViT-B/32 text encoder): 110.3M
  YOLO-World v2-L (detector without text encoder): 46.8M
license: GPL-3.0 (official code and weights)
sinnd: faithful
---

# YOLO-World

YOLO-World turns a YOLOv8 detector into a real-time open-vocabulary detector: class names are
encoded by a frozen CLIP text encoder, injected into the feature pyramid by text-guided CSP layers
and matched with per-pixel object embeddings by a contrastive head. Since the vocabulary can be
encoded once and folded into the weights ("prompt-then-detect"), it runs at YOLO speed: 35.4 AP
zero-shot on LVIS at 52 FPS on a V100.

## Purpose and applications

Open-vocabulary detectors such as GLIP and [Grounding DINO](grounding-dino.md) detect arbitrary
named objects but are too heavy for real-time and edge use. YOLO-World brings open-vocabulary
detection to the YOLO speed range for video analytics, robotics and automatic labeling, where
the user fixes a custom vocabulary once; it is also fine-tuned as a strong closed-set detector
and is available in the Ultralytics package.

## Key innovations

- **Re-parameterizable vision-language PAN (RepVL-PAN)**: text-guided CSP layers (T-CSPLayer)
  add a max-sigmoid attention branch to the `C2f` block: per head, the largest similarity of a
  pixel embedding with any class embedding gates a 3x3 projection of the features, so the
  pyramid emphasizes the requested categories.
- **Region-text contrastive head**: the class branch predicts an object embedding per location,
  scored against the class text embeddings (L2 normalization in v1, batch normalization in v2)
  with a learned scale and bias, so any vocabulary works without retraining.
- **Prompt-then-detect with an offline vocabulary**: the text embeddings of a fixed vocabulary
  are computed once and re-parameterized into the weights of the neck (guide projections) and of
  the head (as 1x1 convolutions), leaving a plain YOLO network at inference.
- **Large-scale region-text pre-training**: detection (Objects365), grounding (GoldG) and
  pseudo-labeled image-text data (246k CC3M images) trained jointly with the region-text loss.

## Architecture

The image goes through the YOLOv8 backbone (here YOLOv8-L: `C2f` stages with 3, 6, 6, 3
bottlenecks, SPPF, 64 to 512 channels); the class texts go through the CLIP ViT-B/32 text
transformer, whose projected end-of-text output is L2-normalized (512 dims). The PAN neck fuses
C3 to C5 top-down and bottom-up with T-CSP layers (three bottlenecks each, max-sigmoid attention
with 4 or 8 heads guided by the text embeddings). Each level has a YOLOv8 box branch (DFL over 16
bins) and a class branch to a 512-dim embedding; the BN contrastive head normalizes it, takes dot
products with the text embeddings and applies `exp(logit_scale)` and a bias. At test time
(mmyolo `YOLOv8` config) every (box, text) pair with a sigmoid score above 0.001 is a candidate,
at most 30,000; class-wise NMS at IoU 0.7 and the best 300 follow, mapped back to the original
image. Reference variant: YOLO-World v2-L (`yolo_world_v2_l_vlpan_bn`, Objects365 + GoldG).

| Stage | Operation | Output shape |
|---|---|---|
| Input | letterboxed RGB image in [0, 1]; class texts as CLIP tokens | `[1, 3, 640, 640]`, `[Q, 77]` |
| Text encoder | CLIP ViT-B/32 text transformer, projection, L2 norm | `[Q, 512]` |
| Backbone | YOLOv8-L C3 to C5 | `[1, 256, 80, 80]`, `[1, 512, 40, 40]`, `[1, 512, 20, 20]` |
| RepVL-PAN | T-CSP layers guided by the texts | P3 `[1, 256, 80, 80]` ... P5 `[1, 512, 20, 20]` |
| Head | box distributions, object embeddings, contrastive scores | boxes `[8400, 4]`, scores `[Q, 8400]` |
| Output | pairs above 0.001, class-wise NMS 0.7, best 300 | boxes `[_, 4]`, scores, labels `[_]` |

## Features

- Any vocabulary given as a list of nouns or short phrases at test time; the offline-vocabulary
  form needs no text encoder at inference.
- Sizes S, M, L, X (v2, v2.1), 640 and 1280 input resolutions, CLIP-Large text encoder variants.
- Export to ONNX and TensorRT (v2 removed the image-pooling attention and the L2-normalized head
  for this reason); instance segmentation variant (YOLO-World-Seg); image prompts in v2.1.
- Part of the Ultralytics package (`yolov8s-worldv2.pt` to `yolov8x-worldv2.pt`).

## Compute and data

- **Training data:** Objects365 v1, GoldG (Flickr30k entities and GQA) and 246k pseudo-labeled
  CC3M images (821k boxes); the reference checkpoint uses Objects365 and GoldG only.
- **Training cost:** 100 epochs with AdamW (learning rate 0.002, weight decay 0.05) on 32 V100 GPUs
  with a total batch size of 512; the text encoder stays frozen.
- **Results:** zero-shot LVIS minival: YOLO-World-L (v1, with CC3M) 35.4 AP at 52.0 FPS on a V100;
  YOLO-World v2-L (Objects365 + GoldG, the reference) 33.0 AP (22.6 APr).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| YOLO-World v1 | 2024 | image-pooling attention (27 patch tokens from 3x3 max pooling of the three levels update the text embeddings) and an L2-normalized contrastive head | — |
| YOLO-World v2 S/M/X | 2024 | the YOLOv8 depth and width multipliers | — |
| YOLO-World v2.1 | 2025 | padding prompts masked in the classification loss, more data (CC-LiteV2), image prompts | — |
| Offline vocabulary | 2024 | text embeddings folded into the neck and head weights (`RepYOLOWorldHeadModule`), no text encoder at inference | — |
| YOLOE | 2025 | open-prompt YOLO with text, visual and prompt-free modes | — |

## Lineage

- **Predecessors:** [Ultralytics YOLO](ultralytics-yolo.md) (YOLOv8 detector and recipe),
  [CLIP](clip.md) (text encoder), GLIP and [Grounding DINO](grounding-dino.md) (grounded
  pre-training, region-text matching), [OWL-ViT](owl-vit.md), [RepVGG](repvgg.md)
  (re-parameterization).
- **Successors:** YOLO-World v2 and v2.1, YOLOE, open-vocabulary modes of later YOLO releases.

## Strengths and weaknesses

### Strengths

- Real-time open-vocabulary detection: about 20 times faster than earlier open-vocabulary
  detectors at similar LVIS zero-shot accuracy (the paper's speed-accuracy comparison on a V100).
- The offline vocabulary removes the text encoder at inference and leaves a plain convolutional
  detector that exports and quantizes like YOLOv8.
- Fine-tunes well to closed-set detection and segmentation.

### Weaknesses

- Accuracy depends on the vocabulary: few or very generic prompts can change scores of all
  classes, since the max-sigmoid gates use all texts (v2.1 recommends padding prompts).
- Short noun prompts only; no referring expressions or relations as in grounding models.
- GPL-3.0 license; NMS still needed at test time.

## SiNND

```sinnd
import std.nn

layer ConvBNSiLU(x: [N, C, H, W]; out: int, kernel: int = 1, stride: int = 1) -> (y) {
    """Convolution without bias, batch normalization (eps 1e-3) and SiLU (`ConvModule`)."""
    y = Conv(x; out, kernel, stride, pad=kernel ÷ 2, use_bias=false)
    y = SiLU(BatchNorm(y, eps=1e-3))
}

layer Bottleneck(x: [N, C, H, W]; shortcut: bool) -> (y: [N, C, H, W]) {
    """Two 3x3 convolutions (`DarknetBottleneck`), with a residual connection in the backbone."""
    y = ConvBNSiLU(ConvBNSiLU(x, out=C, kernel=3), out=C, kernel=3)
    if shortcut {
        y = x + y
    }
}

layer C2f(x: [N, C, H, W]; out: int, blocks: int, shortcut: bool) -> (y) {
    """CSP layer with two convolutions (`CSPLayerWithTwoConv`, YOLOv8's `C2f`)."""
    let c = out / 2
    (a, b) = Split(ConvBNSiLU(x, out=2 * c), (c, c), axis=1)
    t = b
    chain = for i in 0:blocks {
        t = Bottleneck(t; shortcut)
        yield t
    }
    y = ConvBNSiLU(Concat(a, b, chain..., axis=1); out)
}

layer SPPF(x: [N, C, H, W]; out: int) -> (y) {
    """Spatial pyramid pooling, fast: three chained 5x5 max poolings of a halved 1x1 convolution."""
    a = ConvBNSiLU(x, out=C / 2)
    b = MaxPool(a, kernel=5, stride=1, pad=:same)
    c = MaxPool(b, kernel=5, stride=1, pad=:same)
    d = MaxPool(c, kernel=5, stride=1, pad=:same)
    y = ConvBNSiLU(Concat(a, b, c, d, axis=1); out)
}

layer ResidualBlock(x: [N, T, D]; heads: int) -> (y) {
    """CLIP pre-norm causal transformer block: attention and a 4x MLP with quick GELU."""
    y = x + MultiHeadAttention(LayerNorm(x); heads, causal=true)
    y = y + Linear(QuickGELU(Linear(LayerNorm(y), out=4 * D)), out=D)
}

layer TextTower(@dtype(:int64) text: [Q, L]; vocab: int, width: int, depth: int, heads: int,
                out: int)
    -> (embeddings: [Q, out]) {
    """
    CLIP text transformer (`CLIPTextModelWithProjection`): token embeddings and learned
    positions, `depth` causal blocks, final LayerNorm; the output at the end-of-text token (the
    largest id) is projected without bias and L2-normalized.
    """
    param positions: [L, width]
    x = Embedding(text, num=vocab, dim=width) .+ positions
    for i in 0:depth {
        x = ResidualBlock(x; heads)
    }
    x = Reshape(LayerNorm(x), [Q * L, width])
    last = Gather(x, arange(Q) * L + ArgMax(text, axis=-1))
    e = Linear(last; out, use_bias=false)
    embeddings = L2Normalize(e; eps=0.0)
}

@repeat(heads)
layer MaxSigmoidAttention(x: [1, C, H, W], guide: [Q, G]; heads: int) -> (y: [1, C, H, W]) {
    """
    Text-to-image attention of the T-CSP layer (`MaxSigmoidAttnBlock`): per head, the largest
    similarity of a pixel embedding with any text embedding, scaled and biased, gates a 3x3
    projection of the features through a sigmoid.
    """
    let hc = C / heads
    param bias: [heads]
    g = Rearrange(Linear(guide, out=C), [Q, (heads, hc)], [heads, hc, Q])
    e = Rearrange(x, [1, (heads, hc), H, W], [heads, (H, W), hc])
    gate = sigmoid(Max(e * g, axes=(2,)) * (1 / sqrt(hc)) .+ Reshape(bias, [heads, 1]))
    p = BatchNorm(Conv(x, out=C, kernel=3, pad=:same, use_bias=false), eps=1e-3)
    y = Reshape(Reshape(p, [heads, hc, H * W]) .* Unsqueeze(gate, axis=1), [1, C, H, W])
}

layer TextGuidedC2f(x: [1, C, H, W], guide: [Q, G]; out: int, blocks: int, heads: int) -> (y) {
    """
    Text-guided CSP layer (`MaxSigmoidCSPLayerWithTwoConv`): `C2f` without residuals whose last
    bottleneck output also passes the max-sigmoid text attention; all parts are concatenated.
    """
    let c = out / 2
    (a, b) = Split(ConvBNSiLU(x, out=2 * c), (c, c), axis=1)
    t = b
    chain = for i in 0:blocks {
        t = Bottleneck(t, shortcut=false)
        yield t
    }
    attended = MaxSigmoidAttention(t, guide; heads)
    y = ConvBNSiLU(Concat(a, b, chain..., attended, axis=1); out)
}

layer DetectLevel(x: [1, C, H, W], text: [Q, E]; stride: int, bins: int = 16)
    -> (boxes: [L, 4], scores: [Q, L]) {
    """
    Head of one level (`YOLOWorldHeadModule`): a box branch as in YOLOv8 (distances from a
    softmax over `bins` per side, decoded around the cell center) and a class branch to `E`
    embedding channels scored against every text embedding by the BN contrastive head: batch
    normalization, dot product, learned scale `exp(logit_scale)` and bias.
    """
    let L = H * W
    box = Conv(ConvBNSiLU(ConvBNSiLU(x, out=4 * bins, kernel=3), out=4 * bins, kernel=3), out=4 * bins,
               kernel=1)
    embed = Conv(ConvBNSiLU(ConvBNSiLU(x, out=256, kernel=3), out=256, kernel=3), out=E, kernel=1)
    param logit_scale: [1]
    param bias: [1]
    normed = Reshape(BatchNorm(embed, eps=1e-3), [E, L])
    scores = sigmoid((text * normed) .* exp(logit_scale) .+ bias)
    let steps = for i in 0:bins {
        yield 1.0 * i
    }
    spread = Softmax(Reshape(box, [4, bins, L]), axis=1)
    dist = Sum(spread .* Reshape(const(steps), [bins, 1]), axes=1)            # [4, L]
    let xs = for i in 0:W {
        yield i + 0.5
    }
    let ys = for i in 0:H {
        yield i + 0.5
    }
    ax = Reshape(Expand(Reshape(const(xs), [1, W]), [H, W]), [1, L])
    ay = Reshape(Expand(Reshape(const(ys), [H, 1]), [H, W]), [1, L])
    anchors = Concat(ax, ay, axis=0)                                          # [2, L]
    corners = (Concat(anchors - dist[0:2], anchors + dist[2:4], axis=0)) * stride
    boxes = corners'
}

model YOLOWorld(img: [1, 3, 640, 640], @dtype(:int64) texts: [Q, 77];
                score_thr: float = 0.001, iou: float = 0.7, max_per_img: int = 300,
                scale: float = 1.0, pad: (float, float) = (0.0, 80.0),
                size: (float, float) = (640.0, 480.0))
    -> (boxes, scores, labels) {
    """
    YOLO-World v2-L (official `yolo_world_v2_l_vlpan_bn`) for one RGB image in [0, 1] letterboxed
    to 640x640 with gray padding and `Q` CLIP-tokenized class texts (77 tokens each, padded with
    the end-of-text token). `scale` and `pad` (left, top) undo the letterbox to the original image
    of `size` (width, height); labels index the texts.
    """
    text = TextTower(texts, vocab=49408, width=512, depth=12, heads=8, out=512)    # [Q, 512]
    # YOLOv8-L image backbone
    x = ConvBNSiLU(img, out=64, kernel=3, stride=2)
    x = ConvBNSiLU(x, out=128, kernel=3, stride=2)
    x = C2f(x, out=128, blocks=3, shortcut=true)
    x = ConvBNSiLU(x, out=256, kernel=3, stride=2)
    c3 = C2f(x, out=256, blocks=6, shortcut=true)
    x = ConvBNSiLU(c3, out=512, kernel=3, stride=2)
    c4 = C2f(x, out=512, blocks=6, shortcut=true)
    x = ConvBNSiLU(c4, out=512, kernel=3, stride=2)
    c5 = SPPF(C2f(x, out=512, blocks=3, shortcut=true), out=512)
    # vision-language PAN: text-guided CSP layers top-down, then bottom-up
    t4 = TextGuidedC2f(Concat(Resize(c5, scale=(2, 2)), c4, axis=1), text, out=512, blocks=3,
                       heads=8)
    p3 = TextGuidedC2f(Concat(Resize(t4, scale=(2, 2)), c3, axis=1), text, out=256, blocks=3,
                       heads=4)
    p4 = TextGuidedC2f(Concat(ConvBNSiLU(p3, out=256, kernel=3, stride=2), t4, axis=1), text, out=512,
                       blocks=3, heads=8)
    p5 = TextGuidedC2f(Concat(ConvBNSiLU(p4, out=512, kernel=3, stride=2), c5, axis=1), text, out=512,
                       blocks=3, heads=8)
    (b3, s3) = DetectLevel(p3, text, stride=8)
    (b4, s4) = DetectLevel(p4, text, stride=16)
    (b5, s5) = DetectLevel(p5, text, stride=32)
    found = Concat(b3, b4, b5, axis=0)                                        # [8400, 4]
    probs = Concat(s3, s4, s5, axis=1)                                        # [Q, 8400]
    # multi-label: every (box, text) pair above `score_thr`, class-wise NMS, the best ones
    kept = NonMaxSuppression(Unsqueeze(found, axis=0), Unsqueeze(probs, axis=0), max_boxes=8400,
                             iou_threshold=iou, score_threshold=score_thr)
    s = Gather(Reshape(probs, [Q * 8400]), kept[:, 1] * 8400 + kept[:, 2])
    top = NonMaxSuppression(Unsqueeze(Gather(found, kept[:, 2]), axis=0), Reshape(s, [1, 1, _]),
                            max_boxes=max_per_img, iou_threshold=1.0)
    picked = Gather(kept[:, 2], top[:, 2])
    shift = const((pad[0], pad[1], pad[0], pad[1]))
    limits = const((size[0], size[1], size[0], size[1]))
    boxes = max(min((Gather(found, picked) .- shift) / scale, limits), 0.0)
    scores = Gather(s, top[:, 2])
    labels = Gather(kept[:, 1], top[:, 2])
}
```

- **Fidelity:** faithful: the test path of the official YOLO-World v2-L
  (`yolo_world_v2_l_vlpan_bn_2e-3_100e_4x8gpus_obj365v1_goldg_train_lvis_minival.py`: mmyolo
  YOLOv8-L backbone, `HuggingCLIPLanguageBackbone` with `openai/clip-vit-base-patch32`,
  `YOLOWorldPAFPN` with `MaxSigmoidCSPLayerWithTwoConv`, `YOLOWorldHeadModule` with
  `BNContrastiveHead`, `predict_by_feat` with the mmyolo `YOLOv8` test config: multi-label,
  `score_thr` 0.001, IoU 0.7, 300 detections): 110,260,130 parameters, exactly the released
  checkpoint (63.4M of them in the CLIP text encoder). Texts are padded to 77 tokens with the
  end-of-text token, which gives the end-of-text output of the shorter padded batch of the
  tokenizer, since the text transformer is causal. The candidate cut of `nms_pre` (the best 30,000
  pairs) is left out: it changes nothing as long as 300 detections survive the NMS among the best
  30,000 pairs. With the released weights and the texts "cat", "remote control", "couch", "dog" on
  COCO val2017 image 39769, the ONNX export gives the same nine detections as an own transcription
  of the official code (two cats at 0.94 and 0.93, the couch at 0.86, two remotes at 0.94 and
  0.81; scores within 3e-6, boxes within 1.3e-4 pixels). Left out: letterboxing and
  tokenization, the offline-vocabulary re-parameterization, and training (region-text
  contrastive, IoU and DFL losses, task-aligned assignment).
- **Std ops:** `Conv`, `BatchNorm`, `SiLU`, `MaxPool`, `Resize` (nearest), `Split`, `Concat`,
  `Linear`, `LayerNorm`, `Embedding`, `MultiHeadAttention` (causal), `QuickGELU`, `L2Normalize`,
  `Softmax`, `Sum`, `Max`, `ArgMax`, `sigmoid`, `exp`, `sqrt`, `Reshape`, `Rearrange`, `Expand`,
  `Unsqueeze`, `const`, `arange`, `min`, `max`, `Gather`, `NonMaxSuppression`.
- **Local layers:** `ConvBNSiLU`, `Bottleneck`, `C2f`, `SPPF`, `ResidualBlock`, `TextTower`,
  `MaxSigmoidAttention`, `TextGuidedC2f`, `DetectLevel` (head, contrastive scores, DFL and
  decoding of one level).
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Tianheng Cheng, Lin Song, Yixiao Ge, Wenyu Liu, Xinggang Wang, Ying Shan,
  "YOLO-World: real-time open-vocabulary object detection", CVPR 2024.
  <https://arxiv.org/abs/2401.17270>
- **Code:** <https://github.com/AILab-CVC/YOLO-World>
  (`yolo_world/models/layers/yolo_bricks.py`, `necks/yolo_world_pafpn.py`,
  `dense_heads/yolo_world_head.py`, `backbones/mm_backbone.py`,
  `configs/pretrain/yolo_world_v2_l_vlpan_bn_2e-3_100e_4x8gpus_obj365v1_goldg_train_lvis_minival.py`)
- **Reference implementation:** Ultralytics YOLO-World <https://docs.ultralytics.com/models/yolo-world/>
- **Further reading:** YOLO-World v2 and v2.1 notes,
  <https://github.com/AILab-CVC/YOLO-World/blob/master/docs/updates.md>
