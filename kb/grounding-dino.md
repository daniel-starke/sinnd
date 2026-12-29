---
name: Grounding DINO
aliases: [GroundingDINO]
authors: [Shilong Liu, Zhaoyang Zeng, Tianhe Ren, Feng Li, Hao Zhang, et al.]
organization: [Tsinghua University, International Digital Economy Academy (IDEA), HKUST, CUHK (Shenzhen), Microsoft Research, South China University of Technology]
published: 2023-03-09
venue: ECCV 2024
field: vision/detection
fields: [multimodal]
tags: [transformer, detr, open-vocabulary, grounding, vision-language, deformable-attention, bert, swin]
parameters:
  Grounding DINO T (Swin-T, BERT-base): 172.2M
license: Apache-2.0 (official code and weights)
sinnd: faithful
---

# Grounding DINO

Grounding DINO is an open-set object detector: it finds the objects named in a free-form text
prompt (category names or a referring expression) by fusing a DINO-style detection transformer
with a BERT text encoder at three stages, the encoder, the query selection and the decoder. It
reached 52.5 AP on COCO without COCO training data and became the standard text-prompted
detector, often combined with SAM for text-prompted segmentation.

## Purpose and applications

Closed-set detectors know only their training classes. Grounding DINO detects arbitrary
concepts given at test time, and also referring expressions ("the left lion"). It is used for
zero-shot and few-shot detection, automatic labeling of data sets, and as the box prompter in
pipelines such as Grounded-SAM, image editing with diffusion models and robotics.

## Key innovations

- **Tight fusion in three phases**: a *feature enhancer* (image-to-text and text-to-image
  cross-attention with text and deformable image self-attention, six layers), a
  *language-guided query selection* (the 900 image tokens most similar to any text token give
  the queries' reference boxes) and a *cross-modality decoder* (each query attends to the image
  and to the text).
- **Sub-sentence level text features**: the caption of several category names is encoded in one
  pass, but attention between tokens of different phrases is masked and positions restart per
  phrase, so unrelated categories do not influence each other while the cost stays that of one
  sentence.
- **Grounded pre-training**: detection, grounding and caption data (Objects365, GoldG, Cap4M)
  trained jointly with a contrastive loss between queries and text tokens, so classes are
  scored by dot products with token features instead of a fixed classifier.

## Architecture

Swin-T gives three maps (strides 8, 16, 32); 1x1 projections with group normalization and a 3x3/2
convolution of the last map give four levels of 256 channels with sine positions and level
embeddings (17,821 tokens for 800x1066). BERT-base encodes the caption (sub-sentence mask and
position ids), a linear layer maps it to 256. Six feature enhancer layers update both: a
bi-directional cross-attention block (normalized inputs, 4 heads of 256 dims, layer-scaled
updates), text self-attention within phrases (4 heads, FFN 1024) and deformable self-attention
of the image tokens (8 heads, 4 points, FFN 2048). Every token gets a proposal box at its cell; the
900 tokens with the highest similarity to any text token give the reference boxes, the query
contents are learned. Six decoder layers apply self-attention, text cross-attention, deformable
cross-attention around the box and a FFN; one shared box head refines the boxes. The class score
of a query for each text token is the sigmoid of the dot product with the token feature; queries
whose best token probability exceeds 0.35 are detections, and the tokens above 0.25 name their
phrase. Reference variant: `groundingdino_swint_ogc`.

| Stage | Operation | Output shape |
|---|---|---|
| Input | normalized RGB, shorter side 800; caption tokens | `[1, 3, 800, 1066]`, `[1, T]` |
| Swin-T | three stages with output norms | `[1, 192, 100, 134]`, `[1, 384, 50, 67]`, `[1, 768, 25, 34]` |
| Levels | projections, extra level, positions | memory `[1, 17821, 256]` |
| BERT | 12 layers, sub-sentence mask, projection | text `[1, T, 256]` |
| Feature enhancer | 6 x (fusion, text layer, deformable image layer) | `[1, 17821, 256]`, `[1, T, 256]` |
| Query selection | proposals, top 900 by text similarity | boxes `[1, 900, 4]` |
| Decoder | 6 cross-modality layers, box refinement | `[1, 900, 256]` |
| Output | token probabilities above 0.35 | boxes `[_, 4]`, scores `[_]`, token scores `[_, T]` |

## Features

- Text prompts: category names separated by `.`, or a referring expression; up to 256 tokens.
- Any image size (shorter side 800, longer side at most 1333 in the official pipeline).
- Released Swin-T (O365, GoldG, Cap4M) and Swin-B checkpoints; the image features can be cached
  and reused for several prompts.
- Integrations: Grounded-SAM, Hugging Face Transformers, MMDetection (MM-Grounding-DINO).

## Compute and data

- **Training data:** Swin-T: Objects365, GoldG (Flickr30k entities and GQA) and Cap4M
  (pseudo-labeled image-text pairs); Swin-L adds OpenImages, COCO and RefCOCO for the strongest
  model.
- **Training cost:** Swin-T models on 16 V100 GPUs with a total batch size of 32; Swin-L models on
  64 A100 GPUs with a batch size of 64.
- **Results:** COCO zero-shot: Grounding DINO T 48.4 AP (O365, GoldG, Cap4M), 57.2 AP after COCO
  fine-tuning; Grounding DINO L 52.5 AP zero-shot; ODinW zero-shot mean 26.1 AP (L).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Grounding DINO B / L | 2023 | Swin-B and Swin-L backbones, more training data (Swin-L: 52.5 AP zero-shot on COCO) | — |
| Grounding DINO 1.5 Pro / Edge | 2024 | scaled-up model with an enhanced vision backbone and over 20M images with grounding annotations (Pro); reduced feature scales for edge devices (Edge) | — |
| MM-Grounding-DINO | 2024 | open re-implementation with training code in MMDetection, more pre-training data | — |
| Grounded-SAM | 2024 | Grounding DINO boxes as prompts of SAM for text-prompted segmentation | [Segment Anything](segment-anything.md) |
| GLIP | 2021 | the predecessor: detection as phrase grounding with DyHead fusion (no DETR) | — |

## Lineage

- **Predecessors:** DINO-DETR (contrastive denoising, mixed query selection, look forward twice),
  [Deformable DETR](deformable-detr.md), [DETR](detr.md), GLIP (grounded pre-training,
  image-text fusion), [BERT](bert.md), [Swin Transformer](swin-transformer.md),
  [OWL-ViT](owl-vit.md) (concurrent open-vocabulary detection).
- **Successors:** Grounding DINO 1.5, [YOLO-World](yolo-world.md) (real-time open-vocabulary
  detection), T-Rex2, Grounded-SAM, DINO-X.

## Strengths and weaknesses

### Strengths

- Detects arbitrary named concepts and referring expressions with boxes, zero-shot.
- Strong zero-shot transfer: 48.4 AP on COCO with a Swin-T backbone and no COCO data.
- Sub-sentence features let one forward pass handle many categories without cross-talk.

### Weaknesses

- Heavy: BERT-base and six fused encoder layers over all image tokens; far from real time
  (YOLO-World targets that gap).
- The prompt is limited to 256 tokens, so large vocabularies (LVIS) need several passes.
- Scores depend on prompt wording and token thresholds; phrases are recovered from token
  probabilities, which can merge or split category names.

## SiNND

```sinnd
import std.nn

@repeat(heads)
layer WindowAttention(x: [N, G, T, D], index: [T, T], mask = nothing; heads: int, window: int)
    -> (y: [N, G, T, D]) {
    """Swin multi-head self-attention inside each window with a relative position bias."""
    let d = D / heads
    param table: [(2 * window - 1)^2, heads]
    qkv = Rearrange(Linear(x, out=3 * D), [N, G, T, (K, heads, d)], [K, N, G, heads, T, d])
    scores = qkv[0] * (1 / sqrt(d)) * qkv[1]' .+ Rearrange(Gather(table, index), [T, Tk, heads],
                                                           [heads, T, Tk])
    if !isnothing(mask) {
        scores = scores .+ Unsqueeze(mask, axis=1)
    }
    a = Softmax(scores) * qkv[2]
    y = Linear(Rearrange(a, [N, G, heads, T, d], [N, G, T, (heads, d)]), out=D)
}

layer CyclicShift(x: [N, H, W, C]; shift: int) -> (y: [N, H, W, C]) {
    """Rolls the map by `shift` along height and width, like `torch.roll`."""
    let kh = ifelse(shift < 0, -shift, H - shift)
    let kw = ifelse(shift < 0, -shift, W - shift)
    y = Concat(x[:, kh:end], x[:, 0:kh], axis=1)
    y = Concat(y[:, :, kw:end], y[:, :, 0:kw], axis=2)
}

layer SwinBlock(x: [N, L, C], index: [T, T]; rows: int, cols: int, heads: int, shift: int,
                window: int = 7)
    -> (y: [N, L, C]) {
    """
    Swin block of the detection code: the normalized map is zero-padded at the bottom and right
    to whole windows (padded tokens take part in the attention), shifted on odd blocks with the
    region mask of the padded size, then cropped; MLP with GELU.
    """
    let Hp = (rows + window - 1) ÷ window * window
    let Wp = (cols + window - 1) ÷ window * window
    let (gh, gw) = (Hp / window, Wp / window)
    h = Pad(Reshape(LayerNorm(x), [N, rows, cols, C]),
            pads=(0, 0, 0, 0, 0, Hp - rows, Wp - cols, 0))
    if shift > 0 {
        h = CyclicShift(h, shift=-shift)
    }
    let (M1, M2) = (window, window)
    windows = Rearrange(h, [N, (gh, M1), (gw, M2), C], [N, (gh, gw), (M1, M2), C])
    if shift > 0 {
        let row_ids = for i in 0:Hp {
            yield ifelse(i < Hp - window, 0, ifelse(i < Hp - shift, 1, 2))
        }
        let col_ids = for j in 0:Wp {
            yield ifelse(j < Wp - window, 0, ifelse(j < Wp - shift, 1, 2))
        }
        region = Unsqueeze(const(row_ids), axis=1) * 3 .+ Unsqueeze(const(col_ids), axis=0)
        region = Rearrange(region, [(gh, M1), (gw, M2)], [(gh, gw), (M1, M2)])
        mask = Where(Equal(Unsqueeze(region, axis=2), Unsqueeze(region, axis=1)), 0.0, -100.0)
        a = WindowAttention(windows, index, mask; heads, window)
    } else {
        a = WindowAttention(windows, index; heads, window)
    }
    a = Rearrange(a, [N, (gh, gw), (M1, M2), C], [N, (gh, M1), (gw, M2), C])
    if shift > 0 {
        a = CyclicShift(a; shift)
    }
    x = x + Reshape(a[:, 0:rows, 0:cols], [N, L, C])
    y = x + MLP(LayerNorm(x), hidden=4 * C)
}

layer PatchMerging(x: [N, L, C]; rows: int, cols: int) -> (y) {
    """Pads odd sizes, concatenates each 2x2 group of tokens and projects 4C to 2C."""
    let (r, c) = ((rows + 1) ÷ 2, (cols + 1) ÷ 2)
    h = Pad(Reshape(x, [N, rows, cols, C]), pads=(0, 0, 0, 0, 0, 2 * r - rows, 2 * c - cols, 0))
    h = Concat(h[:, 0:2:end, 0:2:end], h[:, 1:2:end, 0:2:end], h[:, 0:2:end, 1:2:end],
               h[:, 1:2:end, 1:2:end], axis=3)
    y = Linear(LayerNorm(Reshape(h, [N, r * c, 4 * C])), out=2 * C, use_bias=false)
}

layer SwinT(img: [1, 3, H, W]; window: int = 7) -> (c3, c4, c5) {
    """
    Swin-T (C = 96, layers {2, 2, 6, 2}, heads {3, 6, 12, 24}) of the detection code: the image
    is zero-padded to a multiple of the patch size; the outputs of stages 2 to 4 are normalized by
    their own LayerNorm and returned as NCHW maps (strides 8, 16, 32).
    """
    let index = for i in 0:window^2 {
        let row = for j in 0:window^2 {
            let dy = i ÷ window - j ÷ window + window - 1
            let dx = i % window - j % window + window - 1
            yield dy * (2 * window - 1) + dx
        }
        yield row
    }
    relative = const(index)
    let (rows, cols) = ((H + 3) ÷ 4, (W + 3) ÷ 4)
    p = Pad(img, pads=(0, 0, 0, 0, 0, 0, 4 * rows - H, 4 * cols - W))
    p = Conv(p, out=96, kernel=4, stride=4)
    x = LayerNorm(Rearrange(p, [B, E, rows, cols], [B, (rows, cols), E]))
    for i in 0:2 {
        x = SwinBlock(x, relative; rows, cols, heads=3,
                      shift=ifelse(i % 2 == 1, window ÷ 2, 0), window)
    }
    # stages 2 to 4 start with patch merging and end with their output norm
    outs = for (stage, depth, heads) in ((1, 2, 6), (2, 6, 12), (3, 2, 24)) {
        let (pr, pc) = ((rows + 2^(stage - 1) - 1) ÷ 2^(stage - 1),
                        (cols + 2^(stage - 1) - 1) ÷ 2^(stage - 1))
        let (r, c) = ((pr + 1) ÷ 2, (pc + 1) ÷ 2)
        x = PatchMerging(x, rows=pr, cols=pc)
        for i in 0:depth {
            x = SwinBlock(x, relative; rows=r, cols=c, heads,
                          shift=ifelse(i % 2 == 1, window ÷ 2, 0), window)
        }
        yield Rearrange(LayerNorm(x), [B, (r, c), Es], [B, Es, r, c])
    }
    (c3, c4, c5) = outs
}

layer SineHW(; rows: int, cols: int, width: int, temperature: float = 20.0)
    -> (pos: [rows * cols, width]) {
    """
    Sine position embedding of one level (`PositionEmbeddingSineHW`, normalized): `(i + 1) / rows`
    and `(j + 1) / cols` times 2π over `temperature^(2⌊k/2⌋ / (width / 2))`, `sin` at even and
    `cos` at odd features; row features first.
    """
    let half = width / 2
    let scales = for k in 0:half {
        yield temperature^(2.0 * (k ÷ 2) / half)
    }
    let parity = for k in 0:half {
        yield k % 2 == 0
    }
    let ys = for i in 0:rows {
        yield (i + 1.0) / (rows + 1e-6) * 6.283185307179586
    }
    let xs = for j in 0:cols {
        yield (j + 1.0) / (cols + 1e-6) * 6.283185307179586
    }
    even = Reshape(const(parity), [1, half])
    y = Reshape(const(ys), [rows, 1]) ./ Reshape(const(scales), [1, half])
    x = Reshape(const(xs), [cols, 1]) ./ Reshape(const(scales), [1, half])
    py = Expand(Reshape(Where(even, sin(y), cos(y)), [rows, 1, half]), [rows, cols, half])
    px = Expand(Reshape(Where(even, sin(x), cos(x)), [1, cols, half]), [rows, cols, half])
    pos = Reshape(Concat(py, px, axis=-1), [rows * cols, width])
}

layer BertLayer(x: [N, T, D], mask: [N, 1, T, T]; heads: int, ffn: int) -> (y: [N, T, D]) {
    """BERT post-norm encoder layer (LayerNorm eps 1e-12, exact GELU)."""
    y = LayerNorm(x + MultiHeadAttention(x; mask, heads), eps=1e-12)
    y = LayerNorm(y + Linear(GELU(Linear(y, out=ffn)), out=D), eps=1e-12)
}

layer Bert(@dtype(:int64) ids: [1, T], @dtype(:int64) positions: [1, T],
           @dtype(:bool) allowed: [1, T, T];
           vocab: int = 30522, width: int = 768, depth: int = 12, heads: int = 12)
    -> (y: [1, T, width]) {
    """
    BERT-base (`bert-base-uncased`) with the sub-sentence attention mask and position ids of
    Grounding DINO: tokens attend only within their own phrase, positions restart per phrase;
    token type 0 for all tokens.
    """
    param token_types: [2, width]
    x = Embedding(ids, num=vocab, dim=width) + Embedding(positions, num=512, dim=width)
    x = LayerNorm(x .+ token_types[0:1], eps=1e-12)
    # masked pairs get the float minimum (HF `get_extended_attention_mask`)
    mask = Unsqueeze(Where(allowed, 0.0, -3.4028234663852886e38), axis=1)
    for i in 0:depth {
        x = BertLayer(x, mask; heads, ffn=4 * width)
    }
    y = x
}

layer TextPositions(@dtype(:int64) positions: [1, T]; width: int, length: int = 256)
    -> (pos: [1, T, width]) {
    """
    Sine embedding of the phrase position ids (`get_sine_pos_embed`): `p` times 2π over
    `10000^(2⌊k/2⌋ / width)`, `sin` at even and `cos` at odd features, looked up from a table.
    """
    let table = for p in 0:length {
        let row = for k in 0:width {
            let v = p * 6.283185307179586 / 10000.0^(2.0 * (k ÷ 2) / width)
            yield ifelse(k % 2 == 0, sin(v), cos(v))
        }
        yield row
    }
    pos = Gather(const(table), positions)
}

@repeat(heads)
layer BiAttention(v: [N, S, D], l: [N, T, D]; heads: int, inner: int) -> (dv, dl) {
    """
    Bi-directional image-text cross-attention (`BiMultiHeadAttention`): one score matrix of image
    queries and text keys, a softmax over the text for the image update and over the image for
    the text update.
    """
    q = Linear(v, out=inner)
    k = Linear(l, out=inner)
    values_v = Linear(v, out=inner)
    values_l = Linear(l, out=inner)
    dv = Linear(ScaledDotProductAttention(q, k, values_l; heads), out=D)
    dl = Linear(ScaledDotProductAttention(k, q, values_v; heads), out=D)
}

layer Fusion(v: [N, S, D], l: [N, T, D]; heads: int, inner: int) -> (v2, l2) {
    """Feature fusion (`BiAttentionBlock`): normalized inputs plus layer-scaled updates."""
    param gamma_v: [D]
    param gamma_l: [D]
    vn = LayerNorm(v)
    ln = LayerNorm(l)
    (dv, dl) = BiAttention(vn, ln; heads, inner)
    v2 = vn + dv .* gamma_v
    l2 = ln + dl .* gamma_l
}

@repeat(heads)
layer Attention(q: [N, T, D], k: [N, S, D], v: [N, S, D], mask = nothing; heads: int)
    -> (y: [N, T, D]) {
    """`nn.MultiheadAttention` with separate query, key and value inputs."""
    a = ScaledDotProductAttention(Linear(q, out=D), Linear(k, out=D), Linear(v, out=D), mask; heads)
    y = Linear(a, out=D)
}

layer TextEnhancer(l: [N, T, D], pos: [N, T, D], mask: [N, 1, T, T]; heads: int, ffn: int)
    -> (y) {
    """Text self-attention within phrases (positions on queries and keys), ReLU FFN; post-norm."""
    y = LayerNorm(l + Attention(l + pos, l + pos, l, mask; heads))
    y = LayerNorm(y + Linear(ReLU(Linear(y, out=ffn)), out=D))
}

layer ImageLayer(x: [N, S, D], pos: [N, S, D], reference: [N, S, L, 2];
                 levels: ((int, int)...), heads: int, ffn: int)
    -> (y) {
    """Deformable self-attention over all levels, ReLU FFN; post-norm."""
    y = LayerNorm(x + MultiScaleDeformableAttention(x + pos, reference, x; levels, heads))
    y = LayerNorm(y + Linear(ReLU(Linear(y, out=ffn)), out=D))
}

layer BoxHead(x: [N, Q, D]) -> (y: [N, Q, 4]) {
    """Three-layer perceptron to four box values."""
    y = Linear(ReLU(Linear(ReLU(Linear(x, out=D)), out=D)), out=4)
}

layer RefPointHead(sine: [N, Q, E]; width: int) -> (y: [N, Q, width]) {
    """Query positions from the sine embedding of the boxes (`ref_point_head`)."""
    y = Linear(ReLU(Linear(sine, out=width)), out=width)
}

layer BoxSine(boxes: [N, Q, 4]) -> (sine: [N, Q, 512]) {
    """
    Sine embedding of boxes (`gen_sineembed_for_position`): `y, x, w, h` times 2π over
    `10000^(2⌊k/2⌋ / 128)`, `sin` at even and `cos` at odd features, 128 features each.
    """
    let scales = for k in 0:128 {
        yield 10000.0^(2.0 * (k ÷ 2) / 128)
    }
    let parity = for k in 0:128 {
        yield k % 2 == 0
    }
    v = Unsqueeze(boxes * 6.283185307179586, axis=-1) ./ const(scales)    # [N, Q, 4, 128]
    s = Where(const(parity), sin(v), cos(v))
    sine = Concat(s[:, :, 1], s[:, :, 0], s[:, :, 2], s[:, :, 3], axis=-1)
}

layer DecoderLayer(t: [N, Q, D], query_pos: [N, Q, D], boxes: [N, Q, 4], text: [N, T, D],
                   memory: [N, S, D];
                   levels: ((int, int)...), heads: int, ffn: int)
    -> (y) {
    """
    Cross-modality decoder layer: self-attention, text cross-attention, deformable image
    cross-attention around each query's box, ReLU FFN; post-norm.
    """
    let L = len(levels)
    y = LayerNorm(t + Attention(t + query_pos, t + query_pos, t; heads))
    y = LayerNorm(y + Attention(y + query_pos, text, text; heads))
    reference = Expand(Unsqueeze(boxes, axis=2), [N, Q, L, 4])
    y = LayerNorm(y + MultiScaleDeformableAttention(y + query_pos, reference, memory;
                                                    levels, heads))
    y = LayerNorm(y + Linear(ReLU(Linear(y, out=ffn)), out=D))
}

layer InverseSigmoid(x: [S...]) -> (y: [S...]) {
    """`log(x / (1 - x))` with both clamped to at least 1e-3 (`inverse_sigmoid`)."""
    c = min(max(x, 0.0), 1.0)
    y = log(max(c, 1e-3) ./ max(1.0 - c, 1e-3))
}

model GroundingDINO(img: [1, 3, 800, 1066], @dtype(:int64) ids: [1, T],
                    @dtype(:int64) positions: [1, T], @dtype(:bool) allowed: [1, T, T];
                    queries: int = 900, width: int = 256, heads: int = 8, ffn: int = 2048,
                    depth: int = 6, box_threshold: float = 0.35)
    -> (boxes, scores, token_scores) {
    """
    Grounding DINO Swin-T (official `groundingdino_swint_ogc`) for one normalized RGB image whose
    shorter side is resized to 800 and the BERT tokens of its caption (`ids`), with the tokenizer's
    phrase position ids and sub-sentence mask `allowed`. Every query whose best token probability
    is above `box_threshold` is a detection: its box `(cx, cy, w, h)` relative to the image, that
    probability, and its probabilities of all tokens (for the phrases).
    """
    (c3, c4, c5) = SwinT(img)
    s3 = GroupNorm(Conv(c3, out=width, kernel=1), groups=32)
    s4 = GroupNorm(Conv(c4, out=width, kernel=1), groups=32)
    s5 = GroupNorm(Conv(c5, out=width, kernel=1), groups=32)
    s6 = GroupNorm(Conv(c5, out=width, kernel=3, stride=2, pad=:same), groups=32)
    let levels = ((size(s3, 2), size(s3, 3)), (size(s4, 2), size(s4, 3)),
                  (size(s5, 2), size(s5, 3)), (size(s6, 2), size(s6, 3)))
    param level_embed: [4, width]
    tokens = for s in (s3, s4, s5, s6) {
        yield Rearrange(s, [B, Cw, Hs, Ws], [B, (Hs, Ws), Cw])
    }
    memory = Concat(tokens..., axis=1)
    let S = size(memory, 1)
    placed = for l in 0:4 {
        let (rows, cols) = levels[l]
        yield SineHW(rows=rows, cols=cols, width=width) .+ level_embed[l:l + 1]
    }
    pos = Unsqueeze(Concat(placed..., axis=0), axis=0)
    # text: BERT, projection to the model width, phrase positions
    text = Linear(Bert(ids, positions, allowed), out=width)
    text_pos = TextPositions(positions; width)
    phrase_mask = Unsqueeze(Where(allowed, 0.0, -inf), axis=1)
    # feature enhancer: fusion, text self-attention, deformable image self-attention per layer
    centers = for level in levels {
        let (rows, cols) = level
        let xs = for j in 0:cols {
            yield (j + 0.5) / cols
        }
        let ys = for i in 0:rows {
            yield (i + 0.5) / rows
        }
        px = Expand(Reshape(const(xs), [1, cols, 1]), [rows, cols, 1])
        py = Expand(Reshape(const(ys), [rows, 1, 1]), [rows, cols, 1])
        yield Reshape(Concat(px, py, axis=-1), [rows * cols, 2])
    }
    own = Concat(centers..., axis=0)
    reference = Expand(Reshape(own, [1, S, 1, 2]), [1, S, 4, 2])
    for i in 0:depth {
        (memory, text) = Fusion(memory, text, heads=heads / 2, inner=ffn / 2)
        text = TextEnhancer(text, text_pos, phrase_mask, heads=heads / 2, ffn=ffn / 2)
        memory = ImageLayer(memory, pos, reference; levels, heads, ffn)
    }
    # language-guided query selection: proposals at every cell, the tokens with the best text
    # similarity give the reference boxes; the query contents are learned
    proposals = for l in 0:4 {
        yield Concat(centers[l], full([size(centers[l], 0), 2], 0.05 * 2.0^l), axis=1)
    }
    a = Concat(proposals..., axis=0)                                    # [S, 4]
    valid = All((a .> 0.01) .& (a .< 0.99), axes=(1,), keepdims=true)
    anchors = Where(valid, log(a ./ (1.0 - a)), inf)
    selected = LayerNorm(Linear(memory .* Where(valid, 1.0, 0.0), out=width))
    similarity = selected * text'                                       # [1, S, T]
    (_, picked) = TopK(Max(similarity, axes=(2,)), k=queries)
    enc_boxes = BoxHead(selected) .+ anchors
    ref = sigmoid(Gather(enc_boxes, picked[0], axis=1))
    param tgt_embed: [queries, width]
    t = Unsqueeze(tgt_embed, axis=0)
    # decoder with box refinement; one box head and one position head for all layers
    let box_head = BoxHead(;)
    let pos_head = RefPointHead(; width)
    before = ref
    for i in 0:depth {
        before = ref
        query_pos = pos_head(BoxSine(ref))
        t = DecoderLayer(t, query_pos, ref, text, memory; levels, heads, ffn)
        ref = sigmoid(box_head(t) + InverseSigmoid(ref))
    }
    # predictions from the normalized output of the last layer
    out = LayerNorm(t)
    found = sigmoid(box_head(out) + InverseSigmoid(before))[0]          # [queries, 4]
    probs = sigmoid(out * text')[0]                                     # [queries, T]
    best = Max(probs, axes=(1,))
    # the queries whose best token probability is above the threshold, by score
    kept = NonMaxSuppression(Unsqueeze(found, axis=0), Reshape(best, [1, 1, queries]),
                             max_boxes=queries, iou_threshold=1.0, score_threshold=box_threshold)
    boxes = Gather(found, kept[:, 2])
    scores = Gather(best, kept[:, 2])
    token_scores = Gather(probs, kept[:, 2])
}
```

- **Fidelity:** faithful: the inference path of the official `groundingdino_swint_ogc` with
  `GroundingDINO_SwinT_OGC.py` (Swin-T of the detection code with zero padding to whole patches
  and windows, BERT-base with the sub-sentence mask and position ids, six feature enhancer layers,
  language-guided query selection with learned query contents, six decoder layers with one shared
  box head) and the `predict` selection with `box_threshold` 0.35: 172,249,090 parameters, the
  released checkpoint without the denoising label embedding (training only) and the unused BERT
  pooler. Boxes are `(cx, cy, w, h)` relative to the image as `predict` returns them; detections
  are sorted by score (`predict` keeps the query order), and phrases (tokens above 0.25) are left
  to the tokenizer. The stability shifts and clamps of `BiMultiHeadAttention` (`attn - max`,
  ±50000) do not change the softmax for finite scores and are left out; the image is a single
  unpadded image, so no padding masks are needed. With the released weights and the caption
  "cat . remote control . couch ." on COCO val2017 image 39769, the ONNX export gives the same
  five detections as an own transcription of the official code (two cats at 0.84 and 0.82, the
  couch at 0.69, two remotes at 0.49 and 0.45); two near-tied queries of the 900 swap places, which
  moves scores by up to 6e-4, and with the same query order all scores agree within 1e-6 and boxes
  within 1e-7. Left out: resizing and normalization, tokenization, and training (contrastive
  denoising, matching, losses).
- **Std ops:** `Conv`, `GroupNorm`, `LayerNorm`, `Linear`, `GELU`, `ReLU`, `MLP`, `Pad`,
  `Embedding`, `MultiHeadAttention`, `ScaledDotProductAttention`, `MultiScaleDeformableAttention`,
  `Softmax`, `TopK`, `Max`, `All`, `Where`, `Equal`, `Gather`, `NonMaxSuppression`, `sigmoid`,
  `log`, `sin`, `cos`, `min`, `max`, `const`, `full`, `Reshape`, `Rearrange`, `Expand`, `Unsqueeze`,
  `Concat`.
- **Local layers:** `WindowAttention`, `CyclicShift`, `SwinBlock`, `PatchMerging`, `SwinT`,
  `SineHW`, `BertLayer`, `Bert`, `TextPositions`, `BiAttention`, `Fusion`, `Attention`,
  `TextEnhancer`, `ImageLayer`, `BoxHead` (one shared instance in the decoder, one for the
  proposals), `RefPointHead` (shared), `BoxSine`, `DecoderLayer`, `InverseSigmoid`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Shilong Liu, Zhaoyang Zeng, Tianhe Ren, Feng Li, Hao Zhang, Jie Yang, Qing Jiang,
  Chunyuan Li, Jianwei Yang, Hang Su, Jun Zhu, Lei Zhang, "Grounding DINO: marrying DINO with
  grounded pre-training for open-set object detection", ECCV 2024.
  <https://arxiv.org/abs/2303.05499>
- **Code:** <https://github.com/IDEA-Research/GroundingDINO>
  (`groundingdino/models/GroundingDINO/groundingdino.py`, `transformer.py`, `fuse_modules.py`,
  `backbone/swin_transformer.py`, `config/GroundingDINO_SwinT_OGC.py`, `util/inference.py`)
- **Reference implementation:** Hugging Face Transformers `GroundingDinoForObjectDetection`
  <https://huggingface.co/IDEA-Research/grounding-dino-tiny>
- **Further reading:** Tianhe Ren et al., "Grounding DINO 1.5: advance the "edge" of open-set
  object detection", 2024, <https://arxiv.org/abs/2405.10300>; Xiangyu Zhao et al., "An open and
  comprehensive pipeline for unified object grounding and detection" (MM-Grounding-DINO), 2024,
  <https://arxiv.org/abs/2401.02361>
