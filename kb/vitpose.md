---
name: ViTPose
aliases: [ViTPose-B, ViTPose-L, ViTPose-H, ViTPose-G, ViTPose++]
authors: [Yufei Xu, Jing Zhang, Qiming Zhang, Dacheng Tao]
organization: [The University of Sydney, JD Explore Academy]
published: 2022-04-26
venue: NeurIPS 2022
field: vision/dense
fields: [vision/video]
tags: [transformer, vision-transformer, pose-estimation, keypoints, top-down, heatmap, deconvolution, mae-pretraining, udp, dark, oks-nms]
parameters:
  ViTPose-B: 90.0M
  ViTPose-L: 308.5M
  ViTPose-H: 637.2M
  ViTPose-G: 1B
compute:
  ViTPose-B: 17.1 GFLOPs @ 256x192
license: Apache-2.0
sinnd: faithful
---

# ViTPose

A plain, non-hierarchical Vision Transformer with a lightweight deconvolution decoder for
top-down human pose estimation: each detected person is cropped, encoded by an MAE-pretrained ViT
at 1/16 resolution and decoded into one heatmap per keypoint. Without any pose-specific design it
set a new accuracy and throughput Pareto front on COCO and scaled from 86M to 1B backbone
parameters (80.9 AP on COCO test-dev with a single model).

## Purpose and applications

Built to show that a plain ViT, with no CNN stem, multi-resolution branches or pose-specific
transformer modules, is enough for human keypoint detection, and that it inherits the scalability
and pre-training flexibility of ViTs. It is a standard top-down pose estimator for people, whole
bodies and animals (ViTPose++), used in pose tracking, action recognition, motion capture and as
the pose stage of video and robotics pipelines; Hugging Face `transformers` ships it as
`VitPoseForPoseEstimation`.

## Key innovations

- **Plain ViT as the whole feature extractor**: the patch tokens of the last layer are folded
  back into a 1/16 feature map and decoded directly; no feature pyramid or high-resolution
  branch.
- **Simple decoders suffice**: besides the classic SimpleBaseline decoder (two deconvolutions),
  a bilinear x4 upsampling with one 3x3 convolution loses less than 0.3 AP with ViT backbones,
  but about 18 AP with ResNets (Table 2).
- **Scalability and flexibility**: the same recipe covers ViT-B to ViTAE-G (1B), MAE
  pre-training on the pose data itself (COCO + AI Challenger) matches ImageNet-1k, window
  attention and partial fine-tuning keep memory low at high resolutions.
- **Knowledge token**: a learnable token distilled from a large teacher's heatmaps transfers its
  knowledge to a smaller ViTPose at no inference cost.

## Architecture

Top-down: a person detector supplies boxes; each box is widened to the 3:4 input aspect ratio,
enlarged by 1.25 and cropped to 256x192 by an affine warp with unbiased data processing (UDP). The
patch embedding is a 16x16 convolution with stride 16 (padded by 2 in the release) giving 16x12
tokens; learned position embeddings are added (the unused class-token slot is added to every
token) and twelve pre-norm Transformer layers with a final LayerNorm follow. The tokens are folded
back to a 1/16 map and the classic decoder upsamples it twice by 4x4 deconvolutions with
BatchNorm and ReLU; a 1x1 convolution gives 17 heatmaps at 1/4 of the input. At test time the
mirrored crop is also evaluated and its heatmaps are flipped back (left and right joints swapped)
and averaged. Keypoints are decoded with DARK-UDP (argmax, then one Newton step on the log of the
blurred heatmap), mapped back to the image, the person score is rescored by the mean keypoint
confidence and duplicates are removed by OKS-NMS. Reference variant: ViTPose-B (`D = 768`, 12
layers, 12 heads, MLP 3072).

| Stage | Operation | Output shape |
|---|---|---|
| Input | RGB image, `P` person boxes `(x, y, w, h)` | `[1, 3, H, W]`, `[P, 4]` |
| Crop | box to 3:4 x1.25, UDP affine warp, normalize; with mirrored crops | `[2P, 3, 256, 192]` |
| Patch embedding | conv 16x16/16, pad 2, 768 | `[2P, 192, 768]` |
| Encoder | 12 layers: LN, MSA 12 heads, LN, MLP 3072; LN | `[2P, 768, 16, 12]` |
| Decoder | 2x (deconv 4x4/2 256, BN, ReLU), conv 1x1 | `[2P, 17, 64, 48]` |
| Flip test | flip back, average | `[P, 17, 64, 48]` |
| Decoding | DARK-UDP, back to image coordinates | `[P, 17, 3]` |
| Output | rescoring, OKS-NMS (0.9) | `[_, 17, 3]` |

## Features

- Top-down single-person heatmaps at 256x192 by default; 256x256 to 576x432 inputs improve
  accuracy (ViTPose-B 75.8 AP at 256x192, 77.8 AP at 576x432 on COCO val).
- Needs person boxes from a detector (the COCO evaluation uses the SimpleBaseline detections with
  56 AP); a bottom-up variant is described in the ViTPose++ paper.
- Checkpoints for COCO, multi-dataset training (COCO, AI Challenger, MPII), and ViTPose++ for
  six datasets including whole-body (133 keypoints) and animal pose (AP-10K, APT-36K); Hugging
  Face `usyd-community/vitpose-base` and others.
- High GPU throughput from the plain ViT: ViTPose-B runs at 944 fps on one A100 (batch 64), more
  than HRNet-W48 at 649 fps with higher accuracy.

## Compute and data

- **Training data:** MS COCO keypoints (17 keypoints, about 150K person instances); the
  multi-dataset setting adds AI Challenger and MPII (decoders per dataset). Backbones are MAE
  pre-trained on ImageNet-1k.
- **Training cost:** 8 A100 GPUs in mmpose; AdamW, learning rate 5e-4, batch 512, 210 epochs with
  the learning rate divided by 10 at epochs 170 and 200; layer-wise learning rate decay 0.75 and
  drop path 0.3 for ViTPose-B.
- **Results:** COCO val AP (AR) at 256x192 with detected boxes: ViTPose-B 75.8 (81.1), ViTPose-L
  78.3 (83.5), ViTPose-H 79.1 (84.1); multi-dataset training adds 0.4 to 1.3 AP. ViTPose-G
  (ViTAE-G, 576x432, COCO + AI Challenger): 80.9 AP on COCO test-dev, 81.1 AP with an ensemble of
  three models.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| ViTPose-L, ViTPose-H | 2022 | ViT-L (24 layers, 1024) and ViT-H (32 layers, 1280; patch 14 embedding zero-padded to 16) | — |
| ViTPose-G | 2022 | ViTAE-G backbone, 1B parameters, 576x432 input | — |
| Simple decoder | 2022 | ReLU, bilinear x4 upsampling, 3x3 conv instead of the deconvolutions; ViTPose-B 75.5 AP | — |
| Window attention | 2022 | window and shifted or pooled windows for 1/8 feature maps at high resolution | — |
| Knowledge token | 2022 | a learned token distilled from a larger ViTPose teacher | — |
| ViTPose++ | 2022 | ViTPose-S to H on six datasets: the second FFN linear layer split into a shared (task-agnostic) and task-specific experts, one decoder per dataset; ViTPose++-B 77.0 AP on COCO val | — |
| HRNet / SimpleBaseline | 2018 | the CNN top-down baselines (high-resolution streams, ResNet with deconvolutions) | [HRNet](hrnet.md) |
| OpenPose | 2016 | the bottom-up alternative with part affinity fields | [OpenPose](openpose.md) |

## Lineage

- **Predecessors:** [Vision Transformer](vision-transformer.md) (backbone), [MAE](mae.md)
  (pre-training), SimpleBaseline (classic decoder, top-down pipeline), [HRNet](hrnet.md), UDP and
  DARK (unbiased data processing and distribution-aware decoding), TokenPose, TransPose and
  HRFormer (transformer pose models with CNN or hierarchical parts).
- **Successors:** ViTPose++ (multi-task, whole-body and animal keypoints).

## Strengths and weaknesses

### Strengths

- Simple, uniform architecture; scales with the backbone and benefits from any pre-trained ViT.
- State-of-the-art accuracy with high GPU throughput; the decoder adds only 4.2M parameters.
- Flexible: pose-data MAE pre-training, partial fine-tuning and window attention work with
  little loss.

### Weaknesses

- Top-down: needs a separate person detector, and the runtime grows linearly with the number of
  people, unlike bottom-up methods such as [OpenPose](openpose.md).
- 1/16 features and 1/4 heatmaps limit precision for small people; quality depends on the boxes.
- Global attention over all tokens makes high input resolutions expensive (36 GB training memory
  in fp16 for ViTPose-B with 1/8 features without windows).

## SiNND

```sinnd
import std.nn

layer EncoderBlock(x: [N, T, D]; heads: int, hidden: int) -> (y: [N, T, D]) {
    """Pre-norm Transformer layer of the plain ViT encoder, LayerNorm eps 1e-6."""
    x = x + MultiHeadAttention(LayerNorm(x, eps=1e-6); heads)
    y = x + MLP(LayerNorm(x, eps=1e-6); hidden)
}

layer Backbone(img: [N, 3, 256, 192]; dim: int, depth: int, heads: int, hidden: int)
    -> (f: [N, dim, 16, 12]) {
    """
    Plain, non-hierarchical ViT encoder: 16x16 patches (the release pads the patch convolution
    by 2), learned position embeddings whose class-token slot is added to every patch, no class
    token, a final LayerNorm; the tokens are folded back to a 1/16 feature map.
    """
    param position: [1, 193, dim]
    p = Conv(img, out=dim, kernel=16, stride=16, pad=2)                 # [N, 768, 16, 12]
    z = Transpose(Reshape(p, [N, dim, 192]))
    z = z .+ position[:, 1:end] .+ position[:, 0:1]
    for i in 0:depth {
        z = EncoderBlock(z; heads, hidden)
    }
    z = LayerNorm(z, eps=1e-6)
    f = Reshape(Transpose(z), [N, dim, 16, 12])
}

layer ClassicDecoder(f: [N, C, H, W]; joints: int) -> (heatmaps: [N, joints, 4 * H, 4 * W]) {
    """Classic decoder: two 4x4 deconvolutions (stride 2) with BatchNorm and ReLU, a 1x1 conv."""
    for i in 0:2 {
        f = ReLU(BatchNorm(ConvTranspose(f, out=256, kernel=4, stride=2, pad=1,
                                         use_bias=false)))
    }
    heatmaps = Conv(f, out=joints, kernel=1)
}

layer CropPeople(img: [1, 3, H, W], boxes: [P, 4]) -> (crops: [P, 3, 256, 192], frame: [P, 4]) {
    """
    Top-down input: each person box `(x, y, w, h)` is widened to the 3:4 input aspect ratio and
    enlarged by 1.25 around its center; the box `frame = (cx, cy, sw, sh)` is cropped by the UDP
    affine warp (unbiased data processing: the box spans pixel centers 0 to 191 and 0 to 255,
    bilinear, zero outside) and normalized with the ImageNet mean and std of the 0..1 image.
    """
    cx = boxes[:, 0] + boxes[:, 2] * 0.5
    cy = boxes[:, 1] + boxes[:, 3] * 0.5
    sw = max(boxes[:, 2], boxes[:, 3] * 0.75) * 1.25
    sh = max(boxes[:, 3], boxes[:, 2] / 0.75) * 1.25
    frame = Stack(cx, cy, sw, sh, axis=1)
    let columns = for i in 0:192 {
        yield 1.0 * i
    }
    let rows = for i in 0:256 {
        yield 1.0 * i
    }
    u = Reshape(const(value=columns), [1, 1, 192])
    v = Reshape(const(value=rows), [1, 256, 1])
    x = u .* Reshape(sw / 191.0, [P, 1, 1]) .+ Reshape(cx - sw * 0.5, [P, 1, 1])
    y = v .* Reshape(sh / 255.0, [P, 1, 1]) .+ Reshape(cy - sh * 0.5, [P, 1, 1])
    gx = Expand(x * (2.0 / (W - 1)) .- 1.0, [P, 256, 192])
    gy = Expand(y * (2.0 / (H - 1)) .- 1.0, [P, 256, 192])
    crops = GridSample(Expand(img, [P, 3, H, W]), Stack(gx, gy, axis=3), align_corners=true)
    mean = Reshape(const((0.485, 0.456, 0.406)), [1, 3, 1, 1])
    std = Reshape(const((0.229, 0.224, 0.225)), [1, 3, 1, 1])
    crops = (crops / 255.0 .- mean) ./ std
}

layer GaussianBlur(x: [N, K, H, W]; kernel: int, sigma: float) -> (y: [N, K, H, W]) {
    """OpenCV `GaussianBlur`: separable normalized Gaussian, mirrored border (reflect 101)."""
    let r = (kernel - 1) / 2
    let taps = for i in 0:kernel {
        yield exp(-1.0 * (i - r) * (i - r) / (2 * sigma * sigma))
    }
    weights = const(value=taps) ./ Sum(const(value=taps))
    padded = Pad(x, pads=(0, 0, r, r, 0, 0, r, r), mode=:reflect)
    rows = Convolve(padded, Expand(Reshape(weights, [1, 1, 1, kernel]), [K, 1, 1, kernel]),
                    groups=K)
    y = Convolve(rows, Expand(Reshape(weights, [1, 1, kernel, 1]), [K, 1, kernel, 1]),
                 groups=K)
}

layer DecodeHeatmaps(heatmaps: [N, K, H, W]; kernel: int) -> (points: [N, K, 3]) {
    """
    DARK-UDP decoding (`keypoints_from_heatmaps` with `use_udp`): the argmax of each heatmap
    (0 where the maximum is not positive), refined by one Newton step on the log of the blurred
    heatmap (`post_dark_udp`: blur, clip to [0.001, 50], log, central differences with edge
    padding, `p - (∇²L + εI)⁻¹ ∇L`). A row holds `(x, y, score)` in heatmap pixels.
    """
    flat = Reshape(heatmaps, [N, K, H * W])
    index = ArgMax(flat, axis=2)                                         # first maximum
    score = Max(flat, axes=(2,))
    let xs = for i in 0:H * W {
        yield 1.0 * (i % W)
    }
    let ys = for i in 0:H * W {
        yield 1.0 * (i ÷ W)
    }
    positive = score .> 0.0
    x = Where(positive, Gather(const(value=xs), index), 0.0)
    y = Where(positive, Gather(const(value=ys), index), 0.0)
    at = Unsqueeze(Where(positive, index, 0), axis=2)
    logs = log(min(max(GaussianBlur(heatmaps; kernel, sigma=2.0), 0.001), 50.0))
    padded = Pad(logs, pads=(0, 0, 1, 1, 0, 0, 1, 1), mode=:edge)
    center = padded[:, :, 1:H + 1, 1:W + 1]
    right = padded[:, :, 1:H + 1, 2:W + 2]
    left = padded[:, :, 1:H + 1, 0:W]
    below = padded[:, :, 2:H + 2, 1:W + 1]
    above = padded[:, :, 0:H, 1:W + 1]
    diagonal = padded[:, :, 2:H + 2, 2:W + 2] + padded[:, :, 0:H, 0:W]
    fields = for field in (0.5 * (right - left), 0.5 * (below - above),
                           right - 2.0 * center + left, below - 2.0 * center + above,
                           0.5 * (diagonal - right - below + 2.0 * center - left - above)) {
        yield Squeeze(GatherElements(Reshape(field, [N, K, H * W]), at, axis=2), axis=2)
    }
    (dx, dy, dxx, dyy, dxy) = (fields[0], fields[1], fields[2], fields[3], fields[4])
    a = dxx .+ 1.1920929e-7                                              # float32 epsilon
    d = dyy .+ 1.1920929e-7
    det = a .* d - dxy .* dxy
    x = x - (d .* dx - dxy .* dy) ./ det
    y = y - (a .* dy - dxy .* dx) ./ det
    points = Stack(x, y, score, axis=2)
}

layer OksNms(points: [P, K, 3], scores: [P], areas: [P]; sigmas: (float...), threshold: float)
    -> (keep: [_]) {
    """
    Greedy OKS-NMS (`oks_nms`): take the highest scoring person, drop every other whose object
    keypoint similarity with it exceeds `threshold`, repeat. Ties go to the later person, as in
    the release's descending argsort.
    """
    let variances = for s in sigmas {
        yield (2 * s) * (2 * s)
    }
    dx = Unsqueeze(points[:, :, 0], axis=1) .- Unsqueeze(points[:, :, 0], axis=0)   # [P, P, K]
    dy = Unsqueeze(points[:, :, 1], axis=1) .- Unsqueeze(points[:, :, 1], axis=0)
    scale = (Unsqueeze(areas, axis=1) .+ Unsqueeze(areas, axis=0)) / 2.0
    e = (dx .* dx + dy .* dy) ./ Reshape(const(value=variances), [1, 1, K]) ./
        Unsqueeze(scale .+ 2.220446049250313e-16, axis=2) / 2.0
    oks = Mean(exp(-e), axes=(2,))                                                    # [P, P]
    reverse = (P - 1) - arange(P)
    rest = scores
    keep = while Max(rest) .>= 0.0, axis=0 {
        i = (P - 1) - ArgMax(Gather(rest, reverse), axis=0)
        chosen = arange(P) .== i
        rest = Where(chosen .| (Gather(oks, i) .> threshold), -1.0, rest)
        yield i
    }
}

model ViTPose(img: [1, 3, H, W], boxes: [P, 4], box_scores: [P];
              dim: int = 768, depth: int = 12, heads: int = 12, hidden: int = 3072,
              joints: int = 17)
    -> (keypoints: [_, joints, 3], scores: [_]) {
    """
    ViTPose-B with the classic decoder on COCO at 256x192, top-down: an RGB image (0..255) and
    the person boxes `(x, y, w, h)` of a detector in, the COCO keypoints `(x, y, score)` of the
    people that survive OKS-NMS out, best first.
    """
    (crops, frame) = CropPeople(img, boxes)
    # flip test: the mirrored crops go through the same network
    let mirror = for i in 0:192 {
        yield 191 - i
    }
    flipped = Gather(crops, const(value=mirror), axis=3)
    f = Backbone(Concat(crops, flipped, axis=0); dim, depth, heads,
                 hidden)
    maps = ClassicDecoder(f; joints)                               # [2P, 17, 64, 48]
    # flip back: swap left and right joints, mirror the width, average (no shift with UDP)
    let swap = (0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15)
    let back = for i in 0:48 {
        yield 47 - i
    }
    mirrored = Gather(Gather(maps[P:end], const(value=swap), axis=1), const(value=back), axis=3)
    heatmaps = (maps[0:P] + mirrored) * 0.5
    points = DecodeHeatmaps(heatmaps, kernel=11)
    # back to image coordinates (`transform_preds` with UDP)
    sw = Reshape(frame[:, 2], [P, 1])
    sh = Reshape(frame[:, 3], [P, 1])
    x = points[:, :, 0] .* (sw / 47.0) .+ (Reshape(frame[:, 0], [P, 1]) - sw * 0.5)
    y = points[:, :, 1] .* (sh / 63.0) .+ (Reshape(frame[:, 1], [P, 1]) - sh * 0.5)
    points = Stack(x, y, points[:, :, 2], axis=2)
    # rescoring: box score times the mean keypoint score above 0.2
    visible = points[:, :, 2] .> 0.2
    count = Sum(Where(visible, 1.0, 0.0), axes=(1,))
    mean = Sum(Where(visible, points[:, :, 2], 0.0), axes=(1,)) ./ max(count, 1.0)
    rescored = box_scores .* mean
    let sigmas = (0.026, 0.025, 0.025, 0.035, 0.035, 0.079, 0.079, 0.072, 0.072, 0.062, 0.062,
                  0.107, 0.107, 0.087, 0.087, 0.089, 0.089)
    keep = OksNms(points, rescored, frame[:, 2] .* frame[:, 3]; sigmas, threshold=0.9)
    keypoints = Gather(points, keep)
    scores = Gather(rescored, keep)
}
```

- **Fidelity:** faithful: the test path of the release config `ViTPose_base_coco_256x192`
  (mmpose `TopDown` with `flip_test`, `use_udp`, `post_process='default'`, `modulate_kernel=11`,
  then `TopDownCocoDataset.evaluate` rescoring and `oks_nms` at 0.9). 89,994,513 learnable
  parameters plus 1,024 BatchNorm statistics, as the Hugging Face `usyd-community/vitpose-base`
  checkpoint. With those weights in the export, the heatmaps match `transformers`
  `VitPoseForPoseEstimation` (two passes and `flip_back`) within 4.1e-5 and the keypoints match a
  literal port of the release's `_xywh2cs`, `post_dark_udp`, `transform_preds`, rescoring and
  `oks_nms` within 3.7e-4 px on COCO val2017 000000000139 with four boxes (one a duplicate that
  OKS-NMS removes) when the crop is warped in float. The release warps the uint8 image with
  OpenCV's fixed-point bilinear interpolation and rounds the crop to integers; against that the
  heatmaps differ by up to 0.01 and the keypoints by up to 1.3 px on the smallest person (21x36
  px box). OpenCV's Gaussian kernel is computed in double, here in float32. The person detector
  is not part of the block.
- **Std ops:** `Conv`, `MultiHeadAttention`, `MLP` (GELU), `LayerNorm`, `ConvTranspose`,
  `BatchNorm`, `ReLU`, `GridSample`, `Convolve`, `Pad` (reflect, edge), `ArgMax`, `Gather`,
  `GatherElements`, `Where`, `Max`, `Mean`, `Sum`, `Concat`, `Stack`, `Expand`, `Reshape`,
  `Squeeze`, `Unsqueeze`, `Transpose`.
- **Local layers:** `EncoderBlock`, `Backbone`, `ClassicDecoder`, `CropPeople`,
  `GaussianBlur`, `DecodeHeatmaps`, `OksNms` (`while` loop).
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Yufei Xu, Jing Zhang, Qiming Zhang, Dacheng Tao, "ViTPose: Simple Vision Transformer
  Baselines for Human Pose Estimation", NeurIPS 2022. <https://arxiv.org/abs/2204.12484>
- **Code:** <https://github.com/ViTAE-Transformer/ViTPose>
- **Reference implementation:** Hugging Face `transformers` `VitPoseForPoseEstimation`
  <https://github.com/huggingface/transformers/tree/main/src/transformers/models/vitpose>,
  checkpoint <https://huggingface.co/usyd-community/vitpose-base>
- **Further reading:** Yufei Xu, Jing Zhang, Qiming Zhang, Dacheng Tao, "ViTPose++: Vision
  Transformer for Generic Body Pose Estimation", TPAMI 2023, <https://arxiv.org/abs/2212.04246>;
  Bin Xiao, Haiping Wu, Yichen Wei, "Simple Baselines for Human Pose Estimation and Tracking",
  ECCV 2018, <https://arxiv.org/abs/1804.06208>; Junjie Huang, Zheng Zhu, Feng Guo, Guan Huang,
  Dalong Du, "The Devil is in the Details: Delving into Unbiased Data Processing for Human Pose
  Estimation", CVPR 2020, <https://arxiv.org/abs/1911.07524>; Feng Zhang, Xiatian Zhu, Hanbin
  Dai, Mao Ye, Ce Zhu, "Distribution-Aware Coordinate Representation for Human Pose Estimation",
  CVPR 2020, <https://arxiv.org/abs/1910.06278>
