---
name: OWL-ViT
aliases: [Vision Transformer for Open-World Localization, OWLv1]
authors: [Matthias Minderer, Alexey Gritsenko, Austin Stone, Maxim Neumann, Dirk Weissenborn, et al.]
organization: [Google Research]
published: 2022-05-12
venue: ECCV 2022
field: vision/detection
fields: [multimodal]
tags: [transformer, vision-transformer, open-vocabulary, zero-shot, contrastive-pretraining, clip, set-prediction, nms-free]
parameters:
  OWL-ViT CLIP ViT-B/32: 152.8M
license: Apache-2.0
sinnd: faithful
---

# OWL-ViT

OWL-ViT (Vision Transformer for Open-World Localization) turns a contrastively pre-trained
image-text model into an open-vocabulary detector with minimal changes: every output token of
the ViT image encoder predicts one box, and its class embedding is compared with text (or image)
query embeddings from the text encoder. It detects objects described by free text, including
categories never seen in detection training, and objects shown by one example image.

## Purpose and applications

Detectors trained on fixed label sets cannot find categories outside them, and detection data
covers far fewer concepts than image-text data. OWL-ViT transfers the open vocabulary of CLIP- or
LiT-style pre-training to localization: pre-train both towers on billions of image-text pairs,
then fine-tune end to end on a few million boxes (Objects365, Visual Genome). It is used for
zero-shot and text-prompted detection, one-shot image-conditioned detection, auto-labeling, and
as the teacher that produced the pseudo-labels for OWLv2.

## Key innovations

- **Decoder-free detection head on a ViT**: the image encoder's token pooling and projection are
  removed; every patch token (576 for B/32 at 768) becomes a detection, with a linear class
  embedding and a 3-layer MLP for the box, trained with DETR's bipartite matching and a focal
  sigmoid loss.
- **Text queries as class weights**: category names (prompt-ensembled) pass the text encoder;
  their embeddings replace a fixed classifier, so the label space is chosen at test time. A
  learned per-token shift and scale calibrate the cosine-similarity logits.
- **Image-conditioned queries**: the class embedding of a box in an example image can serve as a
  query, giving one-shot detection without retraining (41.8 AP50 on unseen COCO classes).
- **Box bias and class-token merge**: each token's box is biased toward its own grid cell, and
  the class token output multiplies all patch tokens before a LayerNorm, which speeds up training
  and improves accuracy.

## Architecture

The CLIP ViT-B/32 image tower (reference variant) splits a 768x768 image into 576 patches of
32x32, adds a class token and learned positions and runs 12 pre-norm transformer blocks (width
768, 12 heads, quick GELU); all output tokens are layer-normed, the class token multiplies every
patch token, and another LayerNorm follows. The CLIP text tower embeds each query of 16 tokens,
runs 12 causal blocks (width 512, 8 heads) and projects the output at the end-of-text token to
512 dimensions. The class head projects each image token to 512, normalizes both sides and takes
their dot product, shifted and scaled per token (scale `elu(·) + 1`); padding queries get -1e6.
The box head is an MLP with two GELU layers whose output, plus the inverse sigmoid of the
token's grid corner and of the patch size, goes through a sigmoid to `(cx, cy, w, h)`. Each
token's score is the sigmoid of its best query logit; there is no NMS. Reference variant:
official `clip_vit_b32` checkpoint.

| Stage | Operation | Output shape |
|---|---|---|
| Image | normalized RGB, resized to fit 768 and padded | `[1, 3, 768, 768]` |
| Image tower | patches, 12 blocks, class-token merge | `[576, 768]` |
| Text tower | 16 tokens per query, 12 causal blocks, projection | `[Q, 512]` |
| Class head | normalized dot product, shift and scale | `[576, Q]` |
| Box head | MLP, grid bias, sigmoid | `[576, 4]` |
| Output | best query per token | boxes `[576, 4]`, scores, labels `[576]` |

## Features

- Open vocabulary: any text queries per image, chosen at inference time; image queries for
  one-shot detection.
- One prediction per patch token: 576 boxes for B/32 and 2304 for B/16 at 768; no anchors, no
  NMS.
- JAX/Scenic code and checkpoints (CLIP B/32, B/16, L/14 and later OWLv2), TF SavedModels, and a
  Hugging Face Transformers port (`OwlViTForObjectDetection`).

## Compute and data

- **Training data:** image-level pre-training on 3.6 billion image-text pairs (LiT) or CLIP's
  data; detection fine-tuning on about 2 million images of Objects365 and Visual Genome (80:20),
  with LVIS rare categories removed.
- **Training cost:** fine-tuning with batch size 256 for at most 140,000 steps.
- **Results:** CLIP ViT-B/32: 22.1 AP and 18.9 APrare on LVIS v1.0 val in the paper (released
  checkpoint: 19.3 AP, 16.9 APrare); ViT-L/14 (CLIP, 840): 34.6 AP and 31.2 APrare.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| OWL-ViT B/16, L/14, H/14 | 2022 | smaller patches and larger towers, LiT or CLIP pre-training, inputs 768 to 840 | — |
| OWLv2 | 2023 | self-training on a billion web images with OWL-ViT pseudo-boxes, objectness head, token dropping: 44.6 APrare (L/14) | — |
| Hugging Face OWL-ViT port | 2022 | the same checkpoints in PyTorch (merged LayerNorm epsilon 1e-5, exact GELU in the box head) | — |
| Grounding DINO | 2023 | text-image fusion in a DETR-style decoder for grounded detection | [Grounding DINO](grounding-dino.md) |
| YOLO-World | 2024 | real-time open-vocabulary detection with text embeddings in a YOLO head | [YOLO-World](yolo-world.md) |

## Lineage

- **Predecessors:** [CLIP](clip.md), LiT, [Vision Transformer](vision-transformer.md),
  [DETR](detr.md) (set prediction loss), ViLD, GLIP.
- **Successors:** OWLv2, [Grounding DINO](grounding-dino.md), [YOLO-World](yolo-world.md),
  open-vocabulary segmenters that classify mask or box embeddings with text.

## Strengths and weaknesses

### Strengths

- Very simple: a ViT and a text encoder, two small heads, no decoder, no proposals, no NMS.
- Strong zero-shot transfer from image-text pre-training; free-text and image queries.
- Scales with pre-training data and model size.

### Weaknesses

- One box per patch token: resolution and the number of detections are tied to the patch grid;
  small objects need small patches and large inputs.
- Rare categories stay weaker than frequent ones, since box supervision covers far fewer
  concepts than the image-text data (B/32: 18.9 APrare against 22.1 AP on LVIS).
- Scores depend on the query wording; prompt ensembling helps but needs care.

## SiNND

```sinnd
import std.nn

layer ResidualBlock(x: [N, T, D]; heads: int, causal: bool = false) -> (y) {
    """CLIP pre-norm transformer block: attention and a 4x MLP with quick GELU."""
    y = x + MultiHeadAttention(LayerNorm(x); heads, causal)
    y = y + Linear(QuickGELU(Linear(LayerNorm(y), out=4 * D)), out=D)
}

layer ImageTower(img: [1, 3, H, W]; patch: int, width: int, depth: int, heads: int)
    -> (tokens) {
    """
    CLIP ViT without pooling and projection: patch embedding without bias, class token and
    learned positions, pre-LayerNorm, `depth` blocks, LayerNorm of all tokens. The class token
    output multiplies every patch token, followed by a LayerNorm (epsilon 1e-6).
    """
    let P = (H / patch) * (W / patch)
    patches = Conv(img, out=width, kernel=patch, stride=patch, use_bias=false)
    patches = Rearrange(patches, [1, width, Gh, Gw], [1, (Gh, Gw), width])
    param class_token: [1, 1, width]
    param positions: [P + 1, width]
    x = LayerNorm(Concat(class_token, patches, axis=1) .+ positions)
    for i in 0:depth {
        x = ResidualBlock(x; heads)
    }
    x = LayerNorm(x)[0]
    tokens = LayerNorm(x[1:P + 1] .* x[0:1], eps=1e-6)
}

layer TextTower(@dtype(:int64) text: [Q, L]; vocab: int, width: int, depth: int, heads: int,
                out: int)
    -> (embeddings: [Q, out]) {
    """
    CLIP text transformer: token embeddings and learned positions, `depth` causal blocks, final
    LayerNorm; the output at the end-of-text token (the largest id) is projected without bias.
    """
    param positions: [L, width]
    x = Embedding(text, num=vocab, dim=width) .+ positions
    for i in 0:depth {
        x = ResidualBlock(x; heads, causal=true)
    }
    x = Reshape(LayerNorm(x), [Q * L, width])
    last = Gather(x, arange(Q) * L + ArgMax(text, axis=-1))
    embeddings = Linear(last; out, use_bias=false)
}

layer BoxBias(; grid: int) -> (bias: [grid * grid, 4]) {
    """
    Inverse sigmoid (epsilon 1e-4) of every patch's lower-right corner `((j + 1) / grid, (i + 1)
    / grid)` and of the patch size `1 / grid`: each token is biased to a box at its own place.
    """
    let corners = for i in 0:grid {
        yield (i + 1.0) / grid
    }
    let size = 1.0 / grid
    let size_bias = log(size + 1e-4) - log(1.0 - size + 1e-4)
    c = const(corners)
    logits = log(c + 1e-4) - log(1.0 - c + 1e-4)
    bx = Expand(Reshape(logits, [1, grid, 1]), [grid, grid, 1])
    by = Expand(Reshape(logits, [grid, 1, 1]), [grid, grid, 1])
    wh = full([grid, grid, 2], size_bias)
    bias = Reshape(Concat(bx, by, wh, axis=-1), [grid * grid, 4])
}

model OWLViT(img: [1, 3, 768, 768], @dtype(:int64) queries: [Q, 16]; side: float = 640.0)
    -> (boxes, scores, labels) {
    """
    OWL-ViT CLIP ViT-B/32 (official `clip_vit_b32`) for one image scaled to [0, 1], normalized
    with CLIP's mean and standard deviation, resized to fit 768x768 and padded at the bottom and
    right, and `Q` tokenized text queries (16 CLIP tokens each, all zeros for an unused query).
    Every one of the 576 patch tokens predicts one box; its score is the sigmoid of its best query
    logit. Boxes are in pixels of the original image, whose longer side is `side`.
    """
    tokens = ImageTower(img, patch=32, width=768, depth=12, heads=12)          # [576, 768]
    text = TextTower(queries, vocab=49408, width=512, depth=12, heads=8, out=512)
    # class head: cosine similarity with a learned shift and scale per token
    e = Linear(tokens, out=512)
    e = L2Normalize(e; eps=1e-6, guard=:add)
    t = L2Normalize(text; eps=1e-6, guard=:add)
    shift = Linear(tokens, out=1)
    s = Linear(tokens, out=1)
    scale = Where(s .> 0.0, s, exp(s) - 1.0) + 1.0                           # elu + 1
    logits = (e * t' .+ shift) .* scale                                     # [576, Q]
    logits = Where(Reshape(queries[:, 0], [1, Q]) .> 0, logits, -1e6)
    # box head: 3-layer MLP (tanh GELU), biased to the token's grid cell, (cx, cy, w, h)
    d = Linear(GELU(Linear(GELU(Linear(tokens, out=768), approximate=:tanh), out=768),
                    approximate=:tanh), out=4)
    b = sigmoid(d + BoxBias(grid=24))
    scores = sigmoid(Max(logits, axes=-1))
    labels = ArgMax(logits, axis=-1)
    boxes = Concat(b[:, 0:2] - 0.5 * b[:, 2:4], b[:, 0:2] + 0.5 * b[:, 2:4], axis=-1) * side
}
```

- **Fidelity:** faithful: the inference path of the official Scenic `TextZeroShotDetectionModule`
  with the `clip_b32` configuration (`ClipImageTextEmbedder` with `merge_class_token` `mul-ln`,
  `ClassPredictor` with `normalize`, `PredictorMLP` box head, `compute_box_bias` `both`), as
  used by the official inference examples: 152,838,662 parameters (the CLIP visual projection
  is unused and left out). It follows the JAX code where the Hugging Face port differs: the
  merged LayerNorm uses Flax's epsilon 1e-6 and the box MLP Flax's tanh GELU. The text tower uses
  only the causal mask: the official padding mask only removes keys after the end-of-text token,
  which the causal mask already hides from the output position. Released weights (Hugging Face
  conversion of the official checkpoint) loaded into the ONNX export give the same 576
  detections as a PyTorch transcription of the official model for a COCO val image with the
  queries "a photo of a cat", "a photo of a remote control", "a photo of a dog" and a padding
  query (two cats at 0.74 and 0.70; largest difference 3e-6 in the scores and 0.03 pixels in the
  boxes). Left out: tokenization (CLIP BPE), image resizing, padding and normalization, prompt
  ensembling, score thresholds, image-conditioned queries, and training.
- **Std ops:** `Conv`, `LayerNorm`, `MultiHeadAttention` (causal in the text tower), `Embedding`,
  `Linear`, `GELU` (tanh), `QuickGELU`, `L2Normalize`, `sigmoid`, `exp`, `log`, `Max`, `ArgMax`,
  `Gather`, `Where`, `full`, `const`, `arange`, `Reshape`, `Rearrange`, `Expand`, `Concat`.
- **Local layers:** `ResidualBlock`, `ImageTower`, `TextTower`, `BoxBias`.
- **ONNX:** exports with `sinnd-onnx` (`--dtype queries=int64`; `--weights random` runs in
  onnxruntime).

## References

- **Paper:** Matthias Minderer, Alexey Gritsenko, Austin Stone, Maxim Neumann, Dirk Weissenborn,
  Alexey Dosovitskiy, Aravindh Mahendran, Anurag Arnab, Mostafa Dehghani, Zhuoran Shen, Xiao
  Wang, Xiaohua Zhai, Thomas Kipf, Neil Houlsby, "Simple open-vocabulary object detection with
  vision transformers", ECCV 2022. <https://arxiv.org/abs/2205.06230>
- **Code:** <https://github.com/google-research/scenic/tree/main/scenic/projects/owl_vit>
  (`models.py`, `layers.py`, `clip/layers.py`, `utils.py`)
- **Reference implementation:** Hugging Face Transformers `OwlViTForObjectDetection`
  <https://huggingface.co/google/owlvit-base-patch32>
- **Further reading:** Matthias Minderer, Alexey Gritsenko, Neil Houlsby, "Scaling
  open-vocabulary object detection", NeurIPS 2023, <https://arxiv.org/abs/2306.09683>
