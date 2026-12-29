---
name: DUSt3R
aliases: [Dense Unconstrained Stereo 3D Reconstruction, MASt3R, DUSt3R_ViTLarge_BaseDecoder_512_dpt]
authors: [Shuzhe Wang, Vincent Leroy, Yohann Cabon, Boris Chidlovskii, Jerome Revaud]
organization: [Aalto University, Naver Labs Europe]
published: 2023-12-21
venue: CVPR 2024
field: vision/3d
fields: [vision/dense]
tags: [transformer, vision-transformer, siamese, cross-attention, rope, dpt, pointmap, 3d-reconstruction, stereo, multi-view, camera-pose, uncalibrated, croco]
parameters:
  DUSt3R 224 linear: 532.3M
  DUSt3R 512 linear: 532.3M
  DUSt3R 512 DPT: 571.2M
  MASt3R 512 catmlp+DPT: 688.6M
license: CC BY-NC-SA 4.0 (code and weights)
sinnd: faithful
---

# DUSt3R

DUSt3R regresses, from two uncalibrated images, a pointmap per image: one 3D point per pixel, both
in the camera frame of the first image. Camera intrinsics, relative pose, depth, correspondences
and a dense reconstruction all follow from these two maps, so a single network replaces the
calibration, matching, triangulation and bundle adjustment steps of classical multi-view stereo.

## Purpose and applications

Built for 3D reconstruction from arbitrary image collections without known cameras: no intrinsics,
no poses, possibly little overlap. For more than two images the pairwise predictions are fused by
a short global alignment optimization. It is used for uncalibrated reconstruction from a few
photos, relative and absolute pose estimation, monocular and multi-view depth, and as the
initialization or replacement of structure-from-motion (MASt3R-SfM). Its pointmap formulation started a family of feed-forward 3D models
(MASt3R, MonST3R, Spann3R, CUT3R, Fast3R, [VGGT](vggt.md)).

## Key innovations

- **Pointmap regression**: the network predicts for both images a dense map `[H, W, 3]` of 3D
  points in the frame of the first camera instead of depth, flow or matches. A pointmap implicitly
  holds the depth, the intrinsics (the focal length is the least-squares fit of the projection,
  solved with Weiszfeld iterations), the relative pose (Procrustes alignment or PnP between the two
  maps) and the pixel correspondences (nearest neighbors in 3D).
- **Two-view cross-attention transformer from CroCo**: a Siamese ViT encoder per image and two
  transformer decoders that exchange information through cross-attention in every block; the
  architecture and weights start from CroCo v2 cross-view completion pre-training.
- **Confidence-aware scale-invariant loss**: the 3D regression error, after normalizing prediction
  and ground truth by their mean distance to the origin, is weighted by a predicted per-pixel
  confidence `C = 1 + exp(c)` with a `-α log C` regularizer; the confidence learns to flag sky,
  reflections and occlusions without supervision.
- **Global alignment of pairwise pointmaps**: for N images, a graph of pairs is predicted and all
  pointmaps are brought into one world frame by optimizing per-image depth maps, poses and
  intrinsics against the confidence-weighted pairwise predictions (a few hundred gradient steps),
  rather than by bundle adjustment of 2D reprojection errors.

## Architecture

The reference variant is `DUSt3R_ViTLarge_BaseDecoder_512_dpt`. Both images (same size, longer side
512, both sides multiples of 16) are normalized to `[-1, 1]` and patchified by a 16x16 convolution
without position embeddings. The encoder is a ViT-L (`D = 1024`, 24 blocks, 16 heads, MLP 4096,
pre-norm LayerNorm with `eps = 1e-6`, exact GELU) shared by both images; attention uses CroCo's
RoPE2D with base 100 on queries and keys: in every 64-dim head the first 32 features are rotated
by the patch row and the last 32 by the patch column (rotate-half pairs). A linear layer maps the
encoded tokens to the decoder width 768. Two ViT-B decoders of 12 blocks (12 heads, MLP 3072), one
per view and with separate weights, run in lockstep: each block does RoPE2D self-attention,
cross-attention from its own tokens to the LayerNorm-ed tokens of the other decoder's previous
block (RoPE2D on both sides) and an MLP. One DPT head per view reads the encoder output and the
outputs of the decoder blocks 6, 9 and 12 (the last through the final LayerNorm), reassembles them
at 4, 2, 1 and 1/2 of the patch grid (widths 96, 192, 384, 768), fuses them in four RefineNet
blocks of width 256 and upsamples to the image size with four output channels. The first three
are a point `p` whose distance `d` to the origin is replaced by `exp(d) - 1` (`depth_mode exp`),
the fourth a confidence `1 + exp(c)`. Head 1 gives the pointmap of image 1, head 2 that of image 2,
both in the frame of camera 1. Inference runs the symmetrized pair, (I1, I2) and (I2, I1), as one
batch.

| Stage | Operation | Output shape |
|---|---|---|
| Input | two RGB images (0..1) as cropped by `load_images`, e.g. 512x384 | 2 x `[1, 3, 384, 512]` |
| Pair batch | stack, normalize to `[-1, 1]` | `[2, 3, 384, 512]` |
| Patch embedding | conv 16x16/16, flatten | `[2, 768, 1024]` |
| Encoder | 24 ViT-L blocks with RoPE2D, LayerNorm | `[2, 768, 1024]` |
| Decoder input | swap the batch for the second view, linear 1024 to 768 | 2 x `[2, 768, 768]` |
| Decoders | 2 x 12 blocks: self-attention, cross-attention to the other view, MLP | 2 x `[2, 768, 768]` |
| Reassemble | encoder, blocks 6, 9, 12 to grids; 1x1 conv, deconv x4, x2, none, conv 3x3/2 | `[2, 96, 96, 128]`, `[2, 192, 48, 64]`, `[2, 384, 24, 32]`, `[2, 768, 12, 16]` |
| Fusion | conv 3x3 to 256, 4 RefineNet blocks with 2x upsampling | `[2, 256, 192, 256]` |
| Head | conv 3x3 128, bilinear 2x, conv 3x3 128, ReLU, conv 1x1 4 | 2 x `[2, 4, 384, 512]` |
| Output | points `exp(d) - 1` along the direction, confidence `1 + exp(c)` | `pts3d`, `pts3d_in_other_view` `[2, 384, 512, 3]`, confidences `[2, 384, 512]` |

## Features

- Input: two RGB images, no intrinsics or poses; the 512 checkpoints were trained at 512x384,
  512x336, 512x288, 512x256 and 512x160 (and the portrait versions), the 224 checkpoint at
  224x224. `load_images` resizes the longer side to 512 (LANCZOS when shrinking, bicubic when
  enlarging) and center-crops each side to a multiple of 16 (a square image to 4:3).
- Output: two pointmaps in the first camera's frame with confidences; up to an unknown scale
  (DUSt3R normalizes scale in the loss, MASt3R predicts metric scale).
- Single images work as the pair (I, I) (monocular depth); N images through a pair graph
  (complete, sliding window, one reference) and global alignment, or through PnP for a single pair.
- Runs one pair in about 40 ms on an H100 (paper); the global alignment takes a few hundred
  optimization steps (seconds on a GPU).
- Checkpoints on Hugging Face (`naver/DUSt3R_ViTLarge_BaseDecoder_{224_linear,512_linear,512_dpt}`,
  `naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric`); CC BY-NC-SA 4.0, and the licenses of
  the training datasets apply.

## Compute and data

- **Training data:** 8.5M image pairs from eight datasets: Habitat, MegaDepth, ARKitScenes, Static
  Scenes 3D, BlendedMVS, ScanNet++, CO3D-v2 and Waymo (indoor, outdoor, synthetic, real,
  object-centric); an equal number of pairs per dataset in every epoch.
- **Training cost:** initialized from CroCo v2; three stages with AdamW (learning rate 1e-4, weight
  decay 0.05, cosine decay): linear head at 224x224 (batch 128, 50 epochs of 700K pairs), linear
  head at 512 with random aspect ratios (batch 64, 100 epochs of 70K pairs), DPT head at 512
  (batch 64, 90 epochs of 70K pairs).
- **Results:** DUSt3R 512 with global alignment, multi-view pose on CO3Dv2 (10 frames): RRA@15
  96.2, RTA@15 86.8, mAA(30) 76.7, ahead of PoseDiffusion (80.5, 79.8, 66.5). MASt3R improves the
  VCRE AUC on the Map-free localization benchmark by 30 % (absolute) over the best published method.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| DUSt3R 224 linear | 2023 | 224x224 input; a linear head per view maps each decoder token to a 16x16 patch of points and confidence (pixel shuffle) | — |
| DUSt3R 512 linear | 2023 | linear head at the 512 resolutions; intermediate stage before the DPT fine-tuning | — |
| MASt3R | 2024 | DUSt3R 512 DPT plus a local-feature head per view (MLP 1792 to 7168 to 6400 on the concatenated encoder and last decoder tokens, pixel shuffle) giving 24-dim L2-normalized descriptors and their confidence; metric pointmaps; fast reciprocal nearest-neighbor matching and coarse-to-fine matching; trained on 14 datasets with an InfoNCE matching loss | — |
| MASt3R-SfM | 2024 | low-memory global alignment of local MASt3R reconstructions from their matches, image retrieval with the encoder features; structure-from-motion for large collections | — |
| MonST3R | 2024 | fine-tuned for dynamic scenes: per-timestep pointmaps of video frames, camera poses and dynamic masks | — |
| Spann3R | 2024 | spatial memory to reconstruct image streams online in a global frame, one forward pass per image without global alignment | — |
| CUT3R | 2025 | recurrent persistent state updated per image, for video and photo collections, static and dynamic scenes | — |
| Fast3R | 2025 | all N views in one transformer forward pass (1000+ images) instead of pairs and global alignment | — |
| VGGT | 2025 | one feed-forward transformer over all views with alternating frame and global attention; predicts cameras, depth, pointmaps and tracks directly | [VGGT](vggt.md) |

## Lineage

- **Predecessors:** CroCo / CroCo v2 (cross-view completion pre-training and the encoder-decoder),
  [Vision Transformer](vision-transformer.md), [DPT](dpt.md) (dense head), [RAFT](raft.md) and
  learned matchers (correspondences without 3D).
- **Successors:** MASt3R, MASt3R-SfM, MonST3R, Spann3R, CUT3R, Fast3R, [VGGT](vggt.md).

## Strengths and weaknesses

### Strengths

- Needs neither intrinsics nor poses and works with little overlap or wide baselines, where
  COLMAP-style pipelines fail to register images.
- One output representation for many tasks: depth, focal length, relative pose, correspondences
  and dense geometry.
- Confidence maps flag unreliable regions (sky, reflections, moving objects) without supervision.

### Weaknesses

- Pairwise by design: N images need many pairs and an iterative global alignment, which grows
  quadratically with a complete graph (VGGT and Fast3R predict all views in one pass).
- Regression gives smooth but imprecise geometry and matches; MASt3R adds descriptors for
  pixel-accurate matching.
- Large (571M parameters) at a modest 512 resolution; non-commercial license of code and weights.
- Scale is unknown for DUSt3R; static scenes are assumed (MonST3R for dynamic ones).

## SiNND

```sinnd
import std.nn

layer Rope2d(x: [N, T, D], rope: [4, N, T, R]; heads: int) -> (y: [N, T, D]) {
    """
    CroCo RoPE2D: the first half of every head is rotated by the patch row, the second half by
    the patch column (rotate-half pairs); `rope` stacks cos and sin of the rows, then of the
    columns.
    """
    let half = D / (2 * heads)
    z = Reshape(x, [N, T, heads, 2, half])
    rows = RotaryEmbedding(Reshape(z[:, :, :, 0], [N, T, heads * half]), rope[0], rope[1]; heads)
    cols = RotaryEmbedding(Reshape(z[:, :, :, 1], [N, T, heads * half]), rope[2], rope[3]; heads)
    y = Reshape(Stack(Reshape(rows, [N, T, heads, half]), Reshape(cols, [N, T, heads, half]),
                      axis=3), [N, T, D])
}

layer SelfAttention(x: [N, T, D], rope: [4, N, T, R]; heads: int) -> (y: [N, T, D]) {
    """Multi-head self-attention with a fused qkv projection and RoPE2D on queries and keys."""
    qkv = Linear(x, out=3D)
    q = Rope2d(qkv[:, :, 0:D], rope; heads)
    k = Rope2d(qkv[:, :, D:2D], rope; heads)
    y = Linear(ScaledDotProductAttention(q, k, qkv[:, :, 2D:3D]; heads), out=D)
}

layer CrossAttention(x: [N, T, D], memory: [N, T, D], rope: [4, N, T, R]; heads: int)
    -> (y: [N, T, D]) {
    """Multi-head cross-attention to the tokens of the other view, RoPE2D on both sides."""
    q = Rope2d(Linear(x, out=D), rope; heads)
    k = Rope2d(Linear(memory, out=D), rope; heads)
    y = Linear(ScaledDotProductAttention(q, k, Linear(memory, out=D); heads), out=D)
}

layer EncoderBlock(x: [N, T, D], rope: [4, N, T, R]; heads: int) -> (y: [N, T, D]) {
    """Pre-norm ViT block of the Siamese encoder (weights shared by both views)."""
    x = x + SelfAttention(LayerNorm(x, eps=1e-6), rope; heads)
    y = x + MLP(LayerNorm(x, eps=1e-6))
}

layer DecoderBlock(x: [N, T, D], other: [N, T, D], rope: [4, N, T, R]; heads: int)
    -> (y: [N, T, D]) {
    """
    CroCo decoder block: self-attention, cross-attention to the normalized tokens of the other
    view's decoder, MLP.
    """
    x = x + SelfAttention(LayerNorm(x, eps=1e-6), rope; heads)
    memory = LayerNorm(other, eps=1e-6)
    x = x + CrossAttention(LayerNorm(x, eps=1e-6), memory, rope; heads)
    y = x + MLP(LayerNorm(x, eps=1e-6))
}

layer ResidualConvUnit(x: [N, C, H, W]) -> (y: [N, C, H, W]) {
    """Pre-activation residual unit: ReLU, 3x3 conv, ReLU, 3x3 conv, plus the input."""
    y = x + Conv(ReLU(Conv(ReLU(x), out=C, kernel=3, pad=:same)), out=C, kernel=3, pad=:same)
}

layer Fusion(x: [N, C, H, W], skip: [N, C, H, W] = nothing) -> (y: [N, C, 2H, 2W]) {
    """
    RefineNet fusion block: the refined skip features are added (not for the coarsest level), one
    more residual unit, bilinear 2x upsampling (aligned corners) and a 1x1 convolution.
    """
    if !isnothing(skip) {
        x = x + ResidualConvUnit(skip)
    }
    y = Conv(Resize(ResidualConvUnit(x), size=(2H, 2W), mode=:linear,
                    coordinates=:align_corners), out=C, kernel=1)
}

layer TokenGrid(x: [N, T, D]; rows: int, cols: int) -> (y: [N, D, rows, cols]) {
    """Tokens back on the patch grid."""
    y = Reshape(Transpose(x), [N, D, rows, cols])
}

layer DptHead(encoded: [N, T, E], tap6: [N, T, C], tap9: [N, T, C], tap12: [N, T, C];
              rows: int, cols: int) -> (out: [N, 4, 16rows, 16cols]) {
    """
    DPT head on the encoder output and the decoder blocks 6, 9 and 12 (the last normalized):
    reassembled to the scales 4, 2, 1 and 1/2 of the patch grid, fused coarse to fine, upsampled
    to the image size; 3 point coordinates and 1 confidence channel per pixel.
    """
    f1 = ConvTranspose(Conv(TokenGrid(encoded; rows, cols), out=96, kernel=1),
                       out=96, kernel=4, stride=4)
    f2 = ConvTranspose(Conv(TokenGrid(tap6; rows, cols), out=192, kernel=1),
                       out=192, kernel=2, stride=2)
    f3 = Conv(TokenGrid(tap9; rows, cols), out=384, kernel=1)
    f4 = Conv(Conv(TokenGrid(tap12; rows, cols), out=768, kernel=1), out=768,
              kernel=3, stride=2, pad=:same)
    r1 = Conv(f1, out=256, kernel=3, pad=:same, use_bias=false)
    r2 = Conv(f2, out=256, kernel=3, pad=:same, use_bias=false)
    r3 = Conv(f3, out=256, kernel=3, pad=:same, use_bias=false)
    r4 = Conv(f4, out=256, kernel=3, pad=:same, use_bias=false)
    p4 = Fusion(r4)[:, :, 0:rows, 0:cols]
    p1 = Fusion(Fusion(Fusion(p4, r3), r2), r1)
    h = Resize(Conv(p1, out=128, kernel=3, pad=:same), size=(16rows, 16cols), mode=:linear,
               coordinates=:align_corners)
    out = Conv(ReLU(Conv(h, out=128, kernel=3, pad=:same)), out=4, kernel=1)
}

layer PointsAndConfidence(out: [N, 4, H, W]) -> (pts3d: [N, H, W, 3], conf: [N, H, W]) {
    """
    Head post-processing (`exp` modes): the predicted point keeps its direction, its distance d
    to the origin becomes `exp(d) - 1`; the confidence is `1 + exp(c)`.
    """
    map = Rearrange(out, [N, F, H, W], [N, H, W, F])
    xyz = map[:, :, :, 0:3]
    distance = Reshape(sqrt(Sum(xyz .* xyz, axes=(3,))), [N, H, W, 1])
    pts3d = xyz ./ max(distance, 1e-8) .* (exp(distance) - 1.0)
    conf = 1.0 + exp(map[:, :, :, 3])
}

model DUSt3R(image1: [1, 3, height, width], image2: [1, 3, height, width];
             height: int = 384, width: int = 512)
    -> (pts3d: [2, height, width, 3], conf: [2, height, width],
        pts3d_in_other_view: [2, height, width, 3], conf_in_other_view: [2, height, width]) {
    """
    DUSt3R ViT-L/16 encoder, ViT-B decoders, DPT heads (512 checkpoint): two RGB images (0..1)
    of the same size, as `load_images` resized and cropped them, in; the symmetrized pair
    (image1, image2) and (image2, image1) is run as a batch of 2. Per pair: the pointmap of the
    first view and the pointmap of the second view, both in the first view's camera frame, with
    their confidences.
    """
    assert height % 16 == 0 && width % 16 == 0, "the image size must be a multiple of 16"
    let rows = height ÷ 16
    let cols = width ÷ 16
    let T = rows * cols
    let row_of_token = for t in 0:T {
        yield 1.0 * (t ÷ cols)
    }
    let col_of_token = for t in 0:T {
        yield 1.0 * (t % cols)
    }
    (cos_rows, sin_rows) = RotaryCache(Expand(Reshape(const(row_of_token), [1, T]), [2, T]),
                                       dim=32, theta=100.0)
    (cos_cols, sin_cols) = RotaryCache(Expand(Reshape(const(col_of_token), [1, T]), [2, T]),
                                       dim=32, theta=100.0)
    rope = Stack(cos_rows, sin_rows, cos_cols, sin_cols)
    images = Concat(image1, image2, axis=0) * 2.0 - 1.0
    z = Transpose(Reshape(Conv(images, out=1024, kernel=16, stride=16), [2, 1024, T]))
    for i in 0:24 {
        z = EncoderBlock(z, rope, heads=16)
    }
    encoded = LayerNorm(z, eps=1e-6)
    swapped = Concat(encoded[1:2], encoded[0:1], axis=0)
    let decoder_embed = Linear(; out=768)
    a = decoder_embed(encoded)
    b = decoder_embed(swapped)
    (taps1, taps2) = for stage in 0:3 {
        for i in 0:ifelse(stage == 0, 6, 3) {
            a_next = DecoderBlock(a, b, rope, heads=12)
            b = DecoderBlock(b, a, rope, heads=12)
            a = a_next
        }
        yield (a, b)
    }
    let decoder_norm = LayerNorm(; eps=1e-6)
    out1 = DptHead(encoded, taps1[0], taps1[1], decoder_norm(taps1[2]); rows, cols)
    out2 = DptHead(swapped, taps2[0], taps2[1], decoder_norm(taps2[2]); rows, cols)
    (pts3d, conf) = PointsAndConfidence(out1)
    (pts3d_in_other_view, conf_in_other_view) = PointsAndConfidence(out2)
}
```

- **Fidelity:** faithful: `DUSt3R_ViTLarge_BaseDecoder_512_dpt` on the network part of the demo's
  test path for one pair: the two images as `load_images` resized (PIL LANCZOS, not expressible
  in the graph) and cropped them, scaled to 0..1, in; normalization, the symmetrized pair (I1, I2) and
  (I2, I1) as one batch of 2 (the order of `make_pairs` with `symmetrize=True`), network and head
  post-processing; out the four outputs of `inference` per pair. The global alignment (PnP or the
  `PairViewer` for a single pair, the optimizer for more images) is iterative and left out. The
  image size is a pair of hyper-parameters (`height`, `width`, default 384x512): the RoPE2D
  positions are static constants and the export is for one size. 568,810,120 parameters = the
  released checkpoint (571,171,208) minus the unused `mask_token` (768) of CroCo's masked
  pre-training and the unused `refinenet4.resConfUnit1` of both heads (2 x 1,180,160). With the
  released weights fed to the export, all four outputs match the official code (`inference` on
  `make_pairs(..., symmetrize=True)`, PyTorch RoPE2D, CPU) on CroCo's Chateau pair at 384x512,
  336x512 (21 patch rows, where the head crops the upsampled coarsest level), 320x512 and 512x272
  (portrait) and on two crops of the dust3r demo image at 512x208: points within 3e-5 on a range of
  about 4, confidences within 3e-4 on a range of 1 to 47. Found on the way: the decoder hooks are
  the encoder output (not a decoder block) and the decoder blocks 6, 9, 12; the second decoder's
  cross-attention reads the other decoder's tokens of the previous block, so the two decoders run
  in lockstep; the released safetensors store `scratch.layer_rn` only under its aliases
  `layer1_rn`..`layer4_rn`.
- **Std ops:** `Conv`, `ConvTranspose`, `Linear`, `LayerNorm`, `MLP` (exact `GELU`), `ReLU`,
  `ScaledDotProductAttention`, `RotaryEmbedding`, `RotaryCache` (base 100), `Resize` (`:linear`,
  `:align_corners`), `Concat`, `Stack`, `Expand`, `Reshape`, `Rearrange`, `Transpose`, `Sum`,
  `sqrt`, `exp`, `max`, `const`.
- **Local layers:** `Rope2d`, `SelfAttention`, `CrossAttention`, `EncoderBlock`, `DecoderBlock`,
  `ResidualConvUnit`, `Fusion`, `TokenGrid`, `DptHead`, `PointsAndConfidence`.
- **ONNX:** exports with `sinnd-onnx` (4,662 nodes, runs in onnxruntime); initializers need
  `--external-data <file>`, since the 2.3 GB of weights exceed the 2 GiB protobuf limit (E0110).

## References

- **Paper:** Shuzhe Wang, Vincent Leroy, Yohann Cabon, Boris Chidlovskii, Jerome Revaud, "DUSt3R:
  Geometric 3D Vision Made Easy", CVPR 2024. <https://arxiv.org/abs/2312.14132>
- **Code:** <https://github.com/naver/dust3r>, <https://github.com/naver/croco>
- **Reference implementation:** checkpoint and model card
  <https://huggingface.co/naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt>
- **Further reading:** Vincent Leroy, Yohann Cabon, Jérôme Revaud, "Grounding Image Matching in 3D
  with MASt3R", ECCV 2024, <https://arxiv.org/abs/2406.09756>, code
  <https://github.com/naver/mast3r>
