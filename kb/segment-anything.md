---
name: Segment Anything
aliases: [SAM, Segment Anything Model, SAM 2, SAM 3]
authors: [Alexander Kirillov, Eric Mintun, Nikhila Ravi, Hanzi Mao, Chloe Rolland, et al.]
organization: [Meta AI Research (FAIR)]
published: 2023-04-05
venue: ICCV 2023
field: vision/segmentation
fields: [vision/video]
tags: [transformer, vit, promptable-segmentation, foundation-model, zero-shot, two-way-attention, data-engine]
parameters:
  SAM ViT-B: 93.7M
  SAM ViT-L (image encoder, paper): 308M
  SAM ViT-H (image encoder, paper): 636M
license: Apache-2.0
sinnd: faithful
---

# Segment Anything

Segment Anything (SAM) is a promptable segmentation foundation model: a heavy ViT image encoder
runs once per image, and a light prompt encoder and mask decoder turn points, boxes or masks into
masks in about 50 ms. Trained on SA-1B (1.1B masks on 11M images, built with SAM in a data-engine
loop), it segments objects in unseen image domains zero-shot and became the standard tool for
interactive and automatic mask generation.

## Purpose and applications

Segmentation models were trained per dataset and per class list. SAM defines a promptable task:
for any prompt (foreground and background points, a box, a coarse mask) return a valid mask, even
when the prompt is ambiguous. This makes it a building block: interactive annotation, automatic
mask generation from a point grid, zero-shot edge and object proposals, and the mask stage of
detection, tracking, 3D and medical pipelines. SAM 2 extends it to video, SAM 3 to concept
prompts.

## Key innovations

- **Promptable segmentation**: one model maps any combination of sparse prompts (points, box
  corners) and dense prompts (a mask) to masks; prompts are positional encodings plus learned
  type embeddings.
- **Ambiguity-aware output**: three mask tokens predict whole, part and subpart masks for an
  ambiguous prompt, each with a predicted IoU; a fourth token gives the single-mask output.
- **Amortized design**: the image embedding (256 x 64 x 64) is computed once; the prompt encoder
  and two-layer two-way Transformer decoder run per prompt in a web browser.
- **Data engine and SA-1B**: model-assisted manual, semi-automatic and fully automatic annotation;
  SA-1B has 400x more masks than any earlier segmentation dataset.

## Architecture

Reference variant: SAM ViT-B (`sam_vit_b`), multimask output. The image, resized to a longer side
of 1024, normalized and zero-padded to 1024x1024, passes a ViT-B/16 (MAE pre-trained, 64x64
tokens, absolute positions) with 14x14 windowed attention in all blocks except four global ones
(2, 5, 8, 11), all with decomposed relative position biases; a neck (1x1 and 3x3 convolutions with
channel LayerNorm) gives the 256-channel image embedding. Prompts become random Fourier features of
their coordinates plus one of five learned embeddings (background, foreground, box corners,
padding). The mask decoder concatenates an IoU token, four mask tokens and the prompt tokens, and
runs two two-way blocks (token self-attention, token-to-image and image-to-token cross-attention)
and a final token-to-image attention; two transposed convolutions upsample the image tokens 4x,
and per-token hypernetwork MLPs turn the mask tokens into 256x256 mask logits; an MLP predicts the
IoUs. The masks are resized to the input frame, cropped and resized to the original image.

| Stage | Operation | Output shape |
|---|---|---|
| Input | RGB image, longer side 1024; prompts | `[1, 3, 768, 1024]`, `[1, P, 2]` |
| Image encoder | ViT-B/16, windowed and global attention, neck | `[1, 256, 64, 64]` |
| Prompt encoder | random Fourier features plus type embeddings | `[1, P, 256]` |
| Mask decoder | two two-way blocks, final attention; 4x upscaling | `[1, 32, 256, 256]` |
| Heads | hypernetwork masks, IoU MLP (multimask: tokens 1 to 3) | `[1, 3, 256, 256]`, `[1, 3]` |
| Output | resize to 1024, crop, resize to the image, threshold at 0 | `[1, 3, 480, 640]` |

## Features

- Prompts: foreground and background points, boxes, low-resolution masks of a previous step;
  free-form text prompts only as an exploratory experiment in the paper.
- Released ViT-B, ViT-L and ViT-H checkpoints; the official ONNX export of the prompt encoder and
  mask decoder runs in the browser demo.
- Automatic mask generation: a 32x32 point grid, confidence and stability filtering, NMS and
  zoomed-in crops.

## Compute and data

- **Training data:** SA-1B: 11M licensed, privacy-protecting images (released with the shorter
  side 1500) and 1.1B automatically generated masks; the image encoder starts from MAE.
- **Training cost:** ViT-H: 90k iterations (2 epochs of SA-1B), batch 256, AdamW at 8e-4, on 256
  A100 GPUs for 68 hours; ViT-B and ViT-L: 180k iterations at batch 128 on 128 GPUs.
- **Results:** single-point zero-shot segmentation on 23 datasets: higher mIoU than RITM on 16 of
  them (all 23 when the best of the three masks is chosen); ViT-H improves markedly over ViT-B and
  slightly over ViT-L.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| SAM ViT-L, ViT-H | 2023 | larger image encoders (24 and 32 blocks); ViT-H is the default | [ViT](vision-transformer.md) |
| SAM 2 | 2024 | Hiera image encoder, memory attention and memory bank for video, occlusion head; 6x faster on images | [Hiera](hiera.md) |
| SAM 3 | 2025 | concept prompts (noun phrases, exemplars): a detector and a memory-based tracker on one backbone | — |
| HQ-SAM, MobileSAM, EfficientSAM | 2023 | higher-quality masks or distilled small image encoders | — |

## Lineage

- **Predecessors:** [ViT](vision-transformer.md) and [MAE](mae.md) (encoder and pre-training),
  ViTDet (windowed plus global attention), MViTv2 (decomposed relative positions),
  [Mask2Former](mask2former.md) and [DETR](detr.md) (mask tokens and set heads), RITM
  (interactive segmentation).
- **Successors:** SAM 2, SAM 3; distilled and medical variants; [Grounding DINO](grounding-dino.md)
  plus SAM pipelines for text-prompted masks.

## Strengths and weaknesses

### Strengths

- Strong zero-shot masks in new domains from a single click or box.
- Ambiguity-aware: three ranked masks for one point.
- Cheap per-prompt decoding once the image embedding exists; easy to embed in tools.

### Weaknesses

- The image encoder is heavy (ViT-H: 636M parameters at 1024x1024); real-time use needs
  distilled encoders.
- Masks are class-agnostic: semantics come from other models.
- Fine structures and thin boundaries are coarse (256x256 logits), which HQ-SAM addresses.

## SiNND

```sinnd
import std.nn

layer RelativeIndex(; size: int) -> (index: [size, size]) {
    """Index `i - j + size - 1` of the relative position table for query `i` and key `j`."""
    let rows = for i in 0:size {
        let row = for j in 0:size {
            yield i - j + size - 1
        }
        yield row
    }
    index = const(rows)
}

layer DecomposedRelPos(q: [B, H, W, C]; size: (int, int)) -> (bias: [B, H, W, H, W]) {
    """
    Decomposed relative position bias of MViTv2: query `(h, w)` and key `(h', w')` get
    `q · Rh[h - h'] + q · Rw[w - w']` from learned tables of `2 size - 1` positions per axis.
    """
    param rel_pos_h: [2 * size[0] - 1, C]
    param rel_pos_w: [2 * size[1] - 1, C]
    Rh = Gather(rel_pos_h, RelativeIndex(size=size[0]))                 # [H, H, C]
    Rw = Gather(rel_pos_w, RelativeIndex(size=size[1]))                 # [W, W, C]
    rows = Rearrange(q, [B, H, W, C], [H, (B, W), C]) * Rh'
    rel_h = Rearrange(rows, [H, (B, W), Kh], [B, H, W, Kh])
    cols = Rearrange(q, [B, H, W, C], [W, (B, H), C]) * Rw'
    rel_w = Rearrange(cols, [W, (B, H), Kw], [B, H, W, Kw])
    bias = Unsqueeze(rel_h, axis=-1) .+ Unsqueeze(rel_w, axis=-2)
}

layer EncoderAttention(x: [B, H, W, D]; heads: int) -> (y: [B, H, W, D]) {
    """
    Multi-head self-attention over a window (or the whole map) with a fused qkv projection and
    the decomposed relative position bias added to the logits.
    """
    let T = H * W
    let Dh = D / heads
    qkv = Linear(Reshape(x, [B, T, D]), out=3 * D)
    q = Rearrange(qkv[:, :, 0:D], [B, T, (heads, Dh)], [B, heads, T, Dh])
    k = Rearrange(qkv[:, :, D:2 * D], [B, T, (heads, Dh)], [B, heads, T, Dh])
    v = Rearrange(qkv[:, :, 2 * D:3 * D], [B, T, (heads, Dh)], [B, heads, T, Dh])
    logits = q * Dh^-0.5 * k'                                    # [B, heads, T, T]
    bias = DecomposedRelPos(Reshape(q, [B * heads, H, W, Dh]), size=(H, W))
    logits = logits + Reshape(bias, [B, heads, T, T])
    a = Softmax(logits, axis=-1) * v
    y = Linear(Rearrange(a, [B, heads, (H, W), Dh], [B, H, W, (heads, Dh)]), out=D)
}

layer EncoderBlock(x: [B, H, W, D]; heads: int, window: int = 0) -> (y: [B, H, W, D]) {
    """
    ViT block: pre-norm attention (inside non-overlapping `window` x `window` windows, the map
    zero-padded to whole windows, or global when `window` is 0) and MLP, both residual.
    """
    h = LayerNorm(x, eps=1e-6)
    if window > 0 {
        let Hp = cdiv(H, window) * window
        let Wp = cdiv(W, window) * window
        p = Pad(h, pads=(0, 0, 0, 0, 0, Hp - H, Wp - W, 0))
        let (Mh, Mw) = (window, window)
        p = Rearrange(p, [B, (Gh, Mh), (Gw, Mw), D], [(B, Gh, Gw), Mh, Mw, D])
        a = EncoderAttention(p; heads)
        a = Rearrange(a, [(B, Gh, Gw), Mh, Mw, D], [B, (Gh, Mh), (Gw, Mw), D])[:, 0:H, 0:W]
    } else {
        a = EncoderAttention(h; heads)
    }
    y = x + a
    y = y + Linear(GELU(Linear(LayerNorm(y, eps=1e-6), out=4 * D)), out=D)
}

layer RandomFourier(coords: [S..., 2], gaussian: [2, F]) -> (y: [S..., 2 * F]) {
    """Random Fourier features of points in [0, 1]: `sin` and `cos` of `2π (2 p - 1) G`."""
    c = (coords * 2.0 - 1.0) * gaussian * 6.283185307179586
    y = Concat(sin(c), cos(c), axis=-1)
}

layer Centers(; rows: int, cols: int) -> (points: [rows * cols, 2]) {
    """The cell centers `((j + 0.5) / cols, (i + 0.5) / rows)` of a grid, row-major."""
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

@repeat(heads)
layer TokenAttention(q: [N, T, D], k: [N, S, D], v: [N, S, D]; heads: int = 8, inner: int = D)
    -> (y: [N, T, D]) {
    """Attention of the mask decoder: projections to `inner` channels, `heads` heads, back to D."""
    a = ScaledDotProductAttention(Linear(q, out=inner), Linear(k, out=inner),
                                  Linear(v, out=inner); heads)
    y = Linear(a, out=D)
}

layer TwoWayBlock(queries: [N, T, D], keys: [N, S, D], query_pe: [N, T, D], key_pe: [N, S, D];
                  skip_first_pe: bool = false)
    -> (queries_out, keys_out) {
    """
    Two-way attention block: token self-attention, token-to-image cross-attention, token MLP and
    image-to-token cross-attention, each followed by LayerNorm; the first block's
    self-attention has no positions and no residual.
    """
    if skip_first_pe {
        t = TokenAttention(queries, queries, queries)
    } else {
        q = queries + query_pe
        t = queries + TokenAttention(q, q, queries)
    }
    t = LayerNorm(t)
    t = LayerNorm(t + TokenAttention(t + query_pe, keys + key_pe, keys, inner=D / 2))
    t = LayerNorm(t + Linear(ReLU(Linear(t, out=2048)), out=D))
    queries_out = t
    keys_out = LayerNorm(keys + TokenAttention(keys + key_pe, t + query_pe, t, inner=D / 2))
}

layer MLP3(x: [N, D]; hidden: int, out: int) -> (y: [N, out]) {
    """Three-layer MLP with ReLU."""
    y = Linear(ReLU(Linear(ReLU(Linear(x, out=hidden)), out=hidden)); out)
}

model SegmentAnything(img: [1, 3, 768, 1024], points: [1, P, 2], point_labels: [1, P];
                      original: (int, int) = (480, 640), long_side: int = 1024)
    -> (masks: [1, 3, original[0], original[1]], iou: [1, 3], low_res: [1, 3, 256, 256]) {
    """
    Segment Anything with the ViT-B image encoder (`sam_vit_b`), multimask output. `img` is the
    RGB image resized to a longer side of `long_side`, the original image being `original`.
    `points` are prompt points in the coordinates of `img`; `point_labels` are 1 (foreground),
    0 (background), 2 and 3 (top-left and bottom-right box corners) or -1 (padding point, needed
    when there is no box). The three masks are thresholded at 0 at the original size.
    """
    let (H, W) = (size(img, 2), size(img, 3))
    mean = Reshape(const((123.675, 116.28, 103.53)), [1, 3, 1, 1])
    std = Reshape(const((58.395, 57.12, 57.375)), [1, 3, 1, 1])
    x = Pad((img .- mean) ./ std, pads=(0, 0, 0, 0, 0, 0, long_side - H, long_side - W))
    group "Image encoder" {
        param pos_embed: [1, 64, 64, 768]
        t = Rearrange(Conv(x, out=768, kernel=16, stride=16), [B, E, Ht, Wt], [B, Ht, Wt, E])
        t = t + pos_embed
        for i in 0:12 {
            t = EncoderBlock(t, heads=12, window=ifelse(i % 3 == 2, 0, 14))
        }
        e = Rearrange(t, [B, Ht, Wt, E], [B, E, Ht, Wt])
        e = LayerNorm(Conv(e, out=256, kernel=1, use_bias=false), axis=1, eps=1e-6)
        image_embedding = LayerNorm(Conv(e, out=256, kernel=3, pad=:same, use_bias=false), axis=1,
                                    eps=1e-6)
    }
    group "Prompt encoder" {
        state gaussian: [2, 128]
        param not_a_point: [1, 256]
        param point_embeddings: [4, 256]
        param no_mask_embed: [1, 256]
        pe = RandomFourier((points + 0.5) / long_side, gaussian)       # [1, P, 256]
        labels = Unsqueeze(point_labels, axis=-1)
        sparse = pe .* Where(Equal(labels, -1.0), 0.0, 1.0)
        sparse = sparse + not_a_point .* Where(Equal(labels, -1.0), 1.0, 0.0)
        for i in 0:4 {
            sparse = sparse + point_embeddings[i:i + 1] .* Where(Equal(labels, 1.0 * i), 1.0, 0.0)
        }
        image_pe = Unsqueeze(RandomFourier(Centers(rows=64, cols=64), gaussian), axis=0)
    }
    group "Mask decoder" {
        param iou_token: [1, 256]
        param mask_tokens: [4, 256]
        tokens = Concat(Unsqueeze(Concat(iou_token, mask_tokens, axis=0), axis=0), sparse, axis=1)
        src = Rearrange(image_embedding, [B, Ce, Ht, Wt], [B, (Ht, Wt), Ce]) .+ no_mask_embed
        (q, k) = TwoWayBlock(tokens, src, tokens, image_pe, skip_first_pe=true)
        (q, k) = TwoWayBlock(q, k, tokens, image_pe)
        q = LayerNorm(q + TokenAttention(q + tokens, k + image_pe, k, inner=128))
        u = Rearrange(k, [B, (Ht, Wt), Ce], [B, Ce, Ht, Wt])
        u = GELU(LayerNorm(ConvTranspose(u, out=64, kernel=2, stride=2), axis=1, eps=1e-6))
        u = GELU(ConvTranspose(u, out=32, kernel=2, stride=2))           # [1, 32, 256, 256]
        hyper = for i in 0:4 {
            yield MLP3(q[:, 1 + i], hidden=256, out=32)
        }
        all_masks = Reshape(Stack(hyper..., axis=1) * Reshape(u, [1, 32, 65536]),
                            [1, 4, 256, 256])
        all_iou = MLP3(q[:, 0], hidden=256, out=4)
    }
    low_res = all_masks[:, 1:4]
    iou = all_iou[:, 1:4]
    m = Resize(low_res, size=(long_side, long_side), mode=:linear)[:, :, 0:H, 0:W]
    masks = Greater(Resize(m, size=original, mode=:linear), 0.0)
}
```

- **Fidelity:** faithful: `sam_vit_b` of the official code with the `SamPredictor` path,
  multimask output and the official ONNX export's prompt labels (1, 0, box corners 2 and 3,
  padding -1): 93,730,788 parameters and the 256-value Gaussian matrix of the positional encoding
  (`state`), exactly the released `sam_vit_b_01ec64.pth` without the 4,684 parameters of the dense
  mask prompt encoder. Window attention pads the 64x64 map to 70x70 with zeros that take part in
  the attention, as in the official code; the decoder's first self-attention has no residual. With
  the released weights on COCO val2017 39769 (resized to 768x1024), the ONNX export gives the masks
  of an own PyTorch transcription of the official code for a point prompt and a box prompt (all
  921,600 pixels of the three masks equal, IoU predictions equal to 1e-4, low-resolution logits
  within 3.4e-4). Left out: the dense mask prompt (`no_mask_embed` is used), single-mask output,
  image resizing and coordinate transforms, automatic mask generation.
- **Std ops:** `Conv`, `ConvTranspose`, `LayerNorm`, `Linear`, `GELU`, `ReLU`, `MatMul`, `Softmax`,
  `ScaledDotProductAttention`, `Gather`, `Pad`, `Reshape`, `Rearrange`, `Resize`, `sin`, `cos`,
  `Where`, `Greater`, `Equal`, `Concat`, `Stack`, `Expand`, `Unsqueeze`.
- **Local layers:** `RelativeIndex`, `DecomposedRelPos`, `EncoderAttention`, `EncoderBlock`,
  `RandomFourier`, `Centers`, `TokenAttention`, `TwoWayBlock`, `MLP3`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime); the number of
  prompt points `P` stays a dynamic dimension.

## References

- **Paper:** Alexander Kirillov, Eric Mintun, Nikhila Ravi, Hanzi Mao, Chloe Rolland, et al.,
  "Segment anything", ICCV 2023. <https://arxiv.org/abs/2304.02643>
- **Code:** <https://github.com/facebookresearch/segment-anything>
  (`segment_anything/modeling/`, `utils/onnx.py`)
- **Reference implementation:** Hugging Face Transformers `SamModel`
  (<https://huggingface.co/facebook/sam-vit-base>)
- **Further reading:** Nikhila Ravi et al., "SAM 2: segment anything in images and videos", 2024,
  <https://arxiv.org/abs/2408.00714>; Nicolas Carion et al., "SAM 3: segment anything with
  concepts", 2025, <https://arxiv.org/abs/2511.16719>
