---
name: Depth Anything
aliases: [Depth Anything V1, Depth Anything V2, DA-V2, Depth-Anything-V2-Large]
authors: [Lihe Yang, Bingyi Kang, Zilong Huang, Xiaogang Xu, Jiashi Feng, et al.]
organization: [HKU, TikTok, CUHK, ZJU]
published: 2024-01-19
venue: CVPR 2024
field: vision/dense
tags: [transformer, vision-transformer, depth-estimation, dense-prediction, encoder-decoder, refinenet, foundation-model, self-training, pseudo-labels, zero-shot, relative-depth, distillation]
parameters:
  Depth Anything V2 Small: 24.8M
  Depth Anything V2 Base: 97.5M
  Depth Anything V2 Large: 335.3M
  Depth Anything V2 Giant: 1.3B
license: Apache-2.0 (code, V2-Small weights); CC-BY-NC-4.0 (V2 Base, Large and Giant weights)
sinnd: faithful
---

# Depth Anything

Depth Anything is a foundation model for monocular relative depth: a DINOv2 encoder with a DPT
decoder, trained on a very large pool of images whose labels come from a teacher model instead of a
sensor. V1 scaled the data to 62M pseudo-labeled images, V2 replaced the noisy real labels by
synthetic ones and distilled a giant synthetic-trained teacher into the released students.

## Purpose and applications

Built to predict a robust, fine-grained depth map for any single RGB image under any circumstances
(low light, fog, drawings, remote distance) without per-domain fine-tuning. It is used as an
off-the-shelf depth prior (monocular depth for images and video frames, mobile and AR use through
the Core ML, TensorRT, ncnn and Android ports), as the pre-trained encoder of metric depth
estimators (V2 ships metric fine-tunes) and as the base of LiDAR-prompted metric depth (Prompt
Depth Anything). Hugging Face `transformers` ships both generations as
`DepthAnythingForDepthEstimation`.

## Key innovations

- **Unlabeled images as the main data source (V1)**: a teacher trained on 1.5M labeled images
  annotates 62M unlabeled images; the student is trained on both, with a ratio of 1:2 labeled to
  pseudo-labeled images in each batch. The student only gains from the extra data if it faces a
  harder target, which the next two items provide.
- **Strong perturbations on unlabeled images (V1)**: color jitter, Gaussian blur and CutMix of
  pairs of unlabeled images (the teacher sees the clean image) make the pseudo-labels a harder
  optimization target.
- **Feature alignment with a frozen DINOv2 (V1)**: a cosine loss `1 - cos(f, f')` between the
  depth model's encoder features and those of the frozen DINOv2 encoder, with a tolerance margin of
  0.85 so features may still specialize for depth, keeps the semantic prior of DINOv2.
- **Synthetic labels, giant teacher, pseudo-labeled students (V2)**: the label noise of real
  datasets (HRWSI, DIML: coarse, missing thin structures and transparent objects) is avoided by
  training the teacher (DINOv2-G) only on 595K precise synthetic images, then annotating 62M real
  images with it and training the students on those only. A gradient matching loss next to the
  scale- and shift-invariant loss sharpens the depth on synthetic data.
- **DA-2K benchmark (V2)**: 1K diverse images with 2K sparse relative-depth pixel pairs, annotated
  by three people, as a less noisy and more varied test than NYU-D or KITTI.

## Architecture

The model is the DPT of [DPT](dpt.md) with the ViT replaced by DINOv2 and without the readout
token. The reference variant is Depth Anything V2 Large: DINOv2 ViT-L/14 (`D = 1024`, 24 layers,
16 heads, MLP 4096, LayerScale in every block, no register tokens) at an input whose sides are
multiples of 14. The image is resized bicubically so that its shorter side is 518 and the longer
side is the nearest multiple of 14 (at least 518) and normalized with the ImageNet mean and std.
Patches are embedded by a 14x14 convolution, a class token is prepended and learned position
embeddings (trained on a 37x37 grid) are added after bicubic resizing of the grid (not for a
518x518 input). The outputs of the blocks 5, 12, 18 and 24 (one-based) are each passed through the
final LayerNorm, the class token is dropped and the patch tokens are folded to a 1/14 map. A 1x1
convolution sets the widths 256, 512, 1024 and 1024, (transposed) convolutions give the scales
4, 2, 1 and 1/2 of the patch grid, and a 3x3 convolution without bias maps each level to 256
channels. Four fusion blocks work from the coarse to the fine level: add the refined skip features
(not for the coarsest level), residual convolution unit, bilinear resize with aligned corners to
the size of the next level (twice the finest level at the end), 1x1 convolution. The head applies
a 3x3 convolution to 128 channels, resizes to the network input size, then 3x3 (32 channels),
ReLU, 1x1 (1 channel) and ReLU. This gives relative inverse depth; the prediction is resized
bilinearly (aligned corners) back to the image size.

| Stage | Operation | Output shape |
|---|---|---|
| Input | RGB image, e.g. 426x640 | `[1, 3, 426, 640]` |
| Resize | bicubic to shorter side 518, multiple of 14; normalize | `[1, 3, 518, 784]` |
| Patch embedding | conv 14x14/14, class token, position embeddings | `[1, 2073, 1024]` |
| Encoder | 24 blocks (LayerScale); taps after 5, 12, 18, 24, each with the final LayerNorm | 4 x `[1, 2073, 1024]` |
| Reassemble | drop class token, fold, 1x1 conv, deconv x4, x2, none, conv 3x3/2 | `[1, 256, 148, 224]`, `[1, 512, 74, 112]`, `[1, 1024, 37, 56]`, `[1, 1024, 19, 28]` |
| Decoder | conv 3x3 to 256, 4 fusion blocks resizing to the next level | `[1, 256, 296, 448]` |
| Head | conv 3x3 128, resize to input, conv 3x3 32, ReLU, conv 1x1, ReLU | `[1, 1, 518, 784]` |
| Output | bilinear back to the image size | `[426, 640]` |

## Features

- Predicts relative inverse depth (disparity), defined only up to scale and shift; the metric
  fine-tunes (V2, Hypersim indoor with a maximum of 20 m, Virtual KITTI 2 outdoor with 80 m) end
  in a sigmoid scaled by the maximum depth.
- Any input whose sides are multiples of 14; the release resizes to a shorter side of 518 by
  default (`--input-size`), position embeddings are interpolated for other grids.
- Four sizes (V2): Small 24.8M, Base 97.5M, Large 335.3M, Giant 1.3B (the checkpoint was listed
  as coming soon in the repository), with decoder widths 64, 128, 256 and 384; latency on a V100 of 213 ms (Large)
  and 60 ms (Small) in the paper's Figure 1.
- Finer detail and better handling of transparent and reflective surfaces than V1 and than
  Stable-Diffusion-based depth models (Marigold, GeoWizard), at a fraction of their latency.
- Checkpoints on Hugging Face (`depth-anything/Depth-Anything-V2-{Small,Base,Large}`, plus the
  `-hf` `transformers` conversions and the metric models); V2-Small is Apache-2.0, Base, Large and
  Giant are CC-BY-NC-4.0.

## Compute and data

- **Training data:** V1: 1.5M labeled images (six public datasets) and 62M unlabeled images
  pseudo-labeled by a ViT-L teacher. V2: 595K synthetic images (five datasets, e.g. Hypersim and
  Virtual KITTI) for the teacher and 62M real images (eight pseudo-labeled datasets) for the
  students.
- **Training cost:** V2: resolution 518x518 (shorter side resized to 518, random crop), teacher
  batch size 64 for 160K iterations on synthetic images, students batch size 192 for 480K
  iterations on pseudo-labeled images; Adam, learning rate 5e-6 (encoder) and 5e-5 (decoder);
  losses: scale- and shift-invariant, gradient matching, plus feature alignment; the 10 % largest
  loss regions of pseudo-labeled images are ignored.
- **Results:** zero-shot relative depth, V2 Large (AbsRel, lower is better): KITTI 0.074, NYU-D
  0.045, Sintel 0.487, ETH3D 0.131, DIODE 0.066, on par with V1 on these benchmarks (the paper
  argues they cannot reflect the finer details); DA-2K accuracy 97.1 % (V2 Large) against 88.5 %
  for V1 and 86.8 % for Marigold.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Depth Anything V1 | 2024 | same architecture; the decoder reads the last four DINOv2 blocks (21 to 24) instead of the intermediate blocks 5, 12, 18, 24 (unintended, as the V2 repository notes); ViT-S/B/L; trained on 1.5M labeled and 62M unlabeled images with strong perturbations and feature alignment | — |
| Depth Anything V2 Small, Base | 2024 | ViT-S/14 and ViT-B/14, taps after the blocks 3, 6, 9, 12, widths 48 to 384 and 96 to 768, fusion widths 64 and 128 | — |
| Depth Anything V2 Giant | 2024 | ViT-g/14 (SwiGLU feed-forward, 40 layers), taps after the blocks 10, 20, 30, 40, widths 1536, fusion width 384 | — |
| V2 metric depth | 2024 | fine-tune on Hypersim (indoor, 20 m) or Virtual KITTI 2 (outdoor, 80 m); the final ReLU becomes a sigmoid times the maximum depth | — |
| Prompt Depth Anything | 2024 | 4K metric depth from a Depth Anything model prompted with a low-resolution LiDAR depth | — |

## Lineage

- **Predecessors:** [DPT](dpt.md) (decoder and MiDaS recipe), [DINO](dino.md) (DINOv2 encoder),
  [Vision Transformer](vision-transformer.md), [FPN](fpn.md) (multi-scale decoding).
- **Successors:** Prompt Depth Anything.

## Strengths and weaknesses

### Strengths

- Strong zero-shot generalization and sharp, fine-grained depth from a plain encoder-decoder; much
  faster and smaller than diffusion-based depth models (Marigold) at higher DA-2K accuracy.
- Simple to reuse: any DINOv2 size fits the same DPT decoder, and the encoder transfers to metric
  depth and other dense tasks.
- The data recipe (teacher on precise labels, students on pseudo-labels) scales to arbitrary
  amounts of unlabeled images and keeps the student independent of label noise.

### Weaknesses

- Relative inverse depth only: scale and shift are unknown; metric depth needs a fine-tuned model.
- Per-frame prediction without temporal consistency (flicker on video).
- The non-commercial license of the V2 Base, Large and Giant weights; global attention over
  `H * W / 196` tokens grows quadratically with the resolution.
- The sharpness gain of V2 is not visible in the standard AbsRel benchmarks, which are noisy.

## SiNND

```sinnd
import std.nn

layer EncoderBlock(x: [N, T, D]; heads: int, hidden: int) -> (y: [N, T, D]) {
    """DINOv2 transformer layer: pre-norm attention and MLP, each scaled by a learned LayerScale."""
    param scale_attention: [D]
    param scale_mlp: [D]
    x = x + scale_attention .* MultiHeadAttention(LayerNorm(x, eps=1e-6); heads)
    y = x + scale_mlp .* MLP(LayerNorm(x, eps=1e-6); hidden)
}

layer Encoder(img: [N, 3, H, W]; dim: int, depth: int, heads: int, hidden: int)
    -> (f1: [N, dim / 4, 4 * (H ÷ 14), 4 * (W ÷ 14)], f2: [N, dim / 2, 2 * (H ÷ 14), 2 * (W ÷ 14)],
        f3: [N, dim, H ÷ 14, W ÷ 14], f4: [N, dim, cdiv(H ÷ 14, 2), cdiv(W ÷ 14, 2)]) {
    """
    DINOv2 ViT-L/14 as the Depth Anything encoder for any input that is a multiple of 14: patch
    embedding, class token, position embeddings resized bicubically from the 37x37 training grid
    (not at 518x518), and the outputs of the blocks 4, 11, 17 and 23, each passed through the final
    LayerNorm. The class token is dropped; a 1x1 convolution sets each width and (transposed)
    convolutions give the scales 4, 2, 1 and 1/2 relative to the patch grid.
    """
    let rows = H ÷ 14
    let cols = W ÷ 14
    let final_norm = LayerNorm(; eps=1e-6)
    param class_token: [1, 1, dim]
    param position: [1, 1370, dim]
    p = Conv(img, out=dim, kernel=14, stride=14)
    z = Transpose(Reshape(p, [N, dim, rows * cols]))
    grid = Reshape(Transpose(position[:, 1:end]), [1, dim, 37, 37])
    if rows != 37 || cols != 37 {
        grid = Resize(grid, scale=((rows + 0.1) / 37, (cols + 0.1) / 37), mode=:cubic)
    }
    z = Concat(Expand(class_token, [N, 1, dim]), z, axis=1)
    z = z .+ Concat(position[:, 0:1], Transpose(Reshape(grid, [1, dim, rows * cols])), axis=1)
    taps = for stage in 0:4 {
        for i in 0:ifelse(stage == 0, 5, ifelse(stage == 1, 7, 6)) {
            z = EncoderBlock(z; heads, hidden)
        }
        yield final_norm(z)
    }
    t1 = Conv(Reshape(Transpose(taps[0][:, 1:end]), [N, dim, rows, cols]), out=dim / 4, kernel=1)
    t2 = Conv(Reshape(Transpose(taps[1][:, 1:end]), [N, dim, rows, cols]), out=dim / 2, kernel=1)
    t3 = Conv(Reshape(Transpose(taps[2][:, 1:end]), [N, dim, rows, cols]), out=dim, kernel=1)
    t4 = Conv(Reshape(Transpose(taps[3][:, 1:end]), [N, dim, rows, cols]), out=dim, kernel=1)
    f1 = ConvTranspose(t1, out=dim / 4, kernel=4, stride=4)
    f2 = ConvTranspose(t2, out=dim / 2, kernel=2, stride=2)
    f3 = t3
    f4 = Conv(t4, out=dim, kernel=3, stride=2, pad=:same)
}

layer ResidualConvUnit(x: [N, C, H, W]) -> (y: [N, C, H, W]) {
    """Pre-activation residual unit: ReLU, 3x3 conv, ReLU, 3x3 conv, plus the input."""
    y = x + Conv(ReLU(Conv(ReLU(x), out=C, kernel=3, pad=:same)), out=C, kernel=3, pad=:same)
}

layer Fusion(x: [N, C, H, W], skip: [N, C, H, W] = nothing; rows: int, cols: int)
    -> (y: [N, C, rows, cols]) {
    """
    Fusion block of the RefineNet decoder: the refined skip features are added (not for the
    coarsest level), one more residual unit, bilinear resize (aligned corners) to the size of the
    next level and a 1x1 convolution.
    """
    if !isnothing(skip) {
        x = x + ResidualConvUnit(skip)
    }
    y = Conv(Resize(ResidualConvUnit(x), size=(rows, cols), mode=:linear,
                    coordinates=:align_corners), out=C, kernel=1)
}

model DepthAnythingV2Large(img: [1, 3, height, width]; height: int = 426, width: int = 640)
    -> (depth: [height, width]) {
    """
    Depth Anything V2 ViT-L monocular depth: an RGB image (0..255) in, relative inverse depth at
    the image size out. The image is resized bicubically so that its shorter side is 518 and the
    other side a multiple of 14 (lower bound), normalized with the ImageNet mean and std, run
    through the network and the prediction is resized back bilinearly (aligned corners). The
    sizes are evaluated for the given image size.
    """
    let longer = ifelse(width < height, 74 * height, 74 * width)
    let shorter = 2 * ifelse(width < height, width, height)
    let rest = 2 * (longer % shorter)
    let quotient = longer ÷ shorter
    let patches = ifelse(rest > shorter, quotient + 1, ifelse(rest == shorter, quotient + quotient % 2, quotient))
    let patch_rows = ifelse(width < height, patches, 37)
    let patch_cols = ifelse(width < height, 37, patches)
    mean = Reshape(const((0.485, 0.456, 0.406)), [1, 3, 1, 1])
    deviation = Reshape(const((0.229, 0.224, 0.225)), [1, 3, 1, 1])
    x = (Resize(img, size=(14 * patch_rows, 14 * patch_cols), mode=:cubic) / 255.0 .- mean) ./ deviation
    (f1, f2, f3, f4) = Encoder(x, dim=1024, depth=24, heads=16, hidden=4096)
    r1 = Conv(f1, out=256, kernel=3, pad=:same, use_bias=false)
    r2 = Conv(f2, out=256, kernel=3, pad=:same, use_bias=false)
    r3 = Conv(f3, out=256, kernel=3, pad=:same, use_bias=false)
    r4 = Conv(f4, out=256, kernel=3, pad=:same, use_bias=false)
    p4 = Fusion(r4, rows=patch_rows, cols=patch_cols)
    p3 = Fusion(p4, r3, rows=2 * patch_rows, cols=2 * patch_cols)
    p2 = Fusion(p3, r2, rows=4 * patch_rows, cols=4 * patch_cols)
    p1 = Fusion(p2, r1, rows=8 * patch_rows, cols=8 * patch_cols)
    h = Conv(p1, out=128, kernel=3, pad=:same)
    h = Resize(h, size=(14 * patch_rows, 14 * patch_cols), mode=:linear,
               coordinates=:align_corners)
    inverse = ReLU(Conv(ReLU(Conv(h, out=32, kernel=3, pad=:same)), out=1, kernel=1))
    depth = Reshape(Resize(inverse, size=(height, width), mode=:linear,
                           coordinates=:align_corners), [height, width])
}
```

- **Fidelity:** faithful: Depth Anything V2 Large (`DepthAnythingV2(encoder='vitl')`) with the test
  path of `infer_image` (`Resize` with `keep_aspect_ratio`, `ensure_multiple_of=14`,
  `resize_method='lower_bound'` at 518, OpenCV bicubic; ImageNet normalization; bilinear resize of
  the prediction back with aligned corners). 334,134,465 parameters = the official checkpoint
  (335,315,649 values in the Hugging Face conversion) minus the unused
  `refinenet4.resConfUnit1` (1,180,160) and `mask_token` (1,024). With the released
  `depth_anything_v2_vitl.pth` weights in the export, the depth matches the official code within
  0.06 on a depth range of 0 to 853 (7e-5 of the range) for COCO val2017 000000000139 (426x640,
  network input 518x784) and likewise for the same image resampled to 640x480 (686x518), 600x600
  (518x518, where DINOv2 skips the position embedding resize), 500x700 (518x728) and 1000x1500
  (518x784). The sizes are evaluated for the given `height` and `width` (hyper-parameters,
  `-D height=.. -D width=..`): the export is for one image size. The rounding to a multiple of 14
  is `round(37 * a / b)` computed with integer arithmetic that rounds exact ties to even like
  NumPy. Found on the way: the position embeddings are resized with a float scale
  `(patches + 0.1) / 37` (the offset avoids a rounding error of the output size), which the std op
  `Resize` expresses with its float `scale` (ONNX `scales`); the official `V2` decoder reads the
  blocks `4, 11, 17, 23` (zero-based) where V1 read the last four blocks; each tap passes the final
  LayerNorm; `LayerScale` is initialized to 1.0 in the wrapper and learned.
- **Std ops:** `Conv`, `ConvTranspose`, `ReLU`, `LayerNorm`, `MultiHeadAttention`, `MLP`, `Resize`
  (`:cubic`, `:linear`, float `scale`, `:align_corners`), `Concat`, `Expand`, `Reshape`,
  `Transpose`, `const`, the static functions `floor`, `ifelse`.
- **Local layers:** `EncoderBlock`, `Encoder`, `ResidualConvUnit`, `Fusion`.
- **ONNX:** exports with `sinnd-onnx` (601 nodes; runs in onnxruntime).

## References

- **Paper:** Lihe Yang, Bingyi Kang, Zilong Huang, Xiaogang Xu, Jiashi Feng, Hengshuang Zhao,
  "Depth Anything: Unleashing the Power of Large-Scale Unlabeled Data", CVPR 2024.
  <https://arxiv.org/abs/2401.10891>
- **Code:** <https://github.com/DepthAnything/Depth-Anything-V2>,
  <https://github.com/LiheYoung/Depth-Anything>
- **Reference implementation:** Hugging Face `transformers` `DepthAnythingForDepthEstimation`
  <https://github.com/huggingface/transformers/tree/main/src/transformers/models/depth_anything>,
  checkpoint <https://huggingface.co/depth-anything/Depth-Anything-V2-Large-hf>
- **Further reading:** Lihe Yang, Bingyi Kang, Zilong Huang, Zhen Zhao, Xiaogang Xu, Jiashi Feng,
  Hengshuang Zhao, "Depth Anything V2", NeurIPS 2024, <https://arxiv.org/abs/2406.09414>
