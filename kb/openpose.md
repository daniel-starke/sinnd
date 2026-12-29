---
name: OpenPose
aliases: [Part Affinity Fields, PAF, Realtime Multi-Person Pose Estimation, BODY_25]
authors: [Zhe Cao, Tomas Simon, Shih-En Wei, Yaser Sheikh]
organization: [Carnegie Mellon University]
published: 2016-11-24
venue: CVPR 2017
field: vision/dense
fields: [vision/video]
tags: [cnn, pose-estimation, keypoints, bottom-up, part-affinity-fields, multi-stage, intermediate-supervision, prelu, vgg]
parameters:
  BODY_25: 26.2M
  COCO (CVPR 2017): 52.3M
  MPI: 51.5M
  MPI 4 stages: 34.2M
compute:
  BODY_25: 143.6 GMACs @ 656x368 (network)
  COCO (CVPR 2017): 242.3 GMACs @ 656x368 (network)
license: CMU academic or non-profit noncommercial research license
sinnd: faithful
---

# OpenPose

OpenPose estimates the 2D poses of all people in an image bottom-up: one CNN predicts confidence
maps of the body parts and part affinity fields (PAFs), 2D vector fields along the limbs, and a
greedy matching assembles the part candidates into people. It won the first COCO keypoints
challenge in 2016, runs in real time with a cost almost independent of the number of people, and
its open-source release became the standard pose extractor for research and applications.

## Purpose and applications

Multi-person pose estimation has to find an unknown number of people at any position and scale,
with contact, occlusion and limb articulation. Top-down methods run a person detector and a
single-person estimator per person, so their runtime grows with the number of people and they fail
when the detector does. OpenPose detects the parts of everybody at once and associates them by the
PAFs, which encode both position and orientation of every limb. The library adds foot, hand and
face keypoints (135 in total) and multi-camera 3D triangulation. It serves as the 2D
input of action recognition, motion capture, 3D pose and body mesh estimation, video retargeting,
human-computer interaction and as the pose condition of image generators
([ControlNet](controlnet.md)).

## Key innovations

- **Part affinity fields**: for every limb a 2D unit vector field that points from one part to the
  other on the pixels of the limb and is zero elsewhere (averaged where people overlap). The
  association score of two candidates is the line integral of the field along the segment between
  them, approximated by 5 to 25 samples. PAFs keep the orientation of the limb and its support
  region, unlike a single midpoint, and need no extra training step for the pairwise scores.
- **Greedy bipartite matching on a tree**: the part graph is relaxed to a spanning tree, so the
  NP-hard multi-person assignment splits into one bipartite matching per limb. All limb candidates
  are sorted by PAF score and taken greedily; connections that would merge two people are dropped.
  The parsing takes 0.58 ms for 9 people against 36 ms for the CNN.
- **Iterative refinement, PAFs first** (TPAMI 2019): the CVPR model refined confidence maps and
  PAFs in parallel over 6 stages. The journal model refines only the PAFs over 4 stages and then
  predicts the confidence maps in 2 stages on top of them; with 6 stages in total, predicting the
  PAFs first is about 4 AP better than predicting the confidence maps first (Table 5).
- **Blocks of three 3x3 convolutions** replace the 7x7 convolutions: the same receptive field at
  less computation, with three times the nonlinearities and the three outputs concatenated
  (DenseNet-like). With PReLU and Adam this gives the body+foot model, twice as fast on the GPU
  as the CVPR model and 6.9 AP better on COCO val.
- **Body and foot in one network** (BODY_25): 25 keypoints, adding six foot keypoints (big toe,
  small toe, heel per foot) and an interpolated mid-hip to the COCO parts, trained on a released
  foot annotation subset of COCO.

## Architecture

The image is resized so that its height is 368 (the width follows the aspect ratio, a multiple of
16; 656 for 16:9 video), scaled to `x / 256 - 0.5` (BGR). The first ten convolutions of VGG-19
and two 3x3 convolutions with PReLU give the feature map `F` with 128 channels at 1/8 resolution.
Four PAF stages follow; the first sees `F`, each later one `F` and the previous PAFs. Every stage
has five blocks of three chained 3x3 convolutions (96 channels in the first stage, 128 in the
others) whose outputs are concatenated, a 1x1 convolution (256 or 512 channels) and a 1x1 output
convolution to 52 channels (26 limbs x 2). Two confidence map stages of the same form predict 26
maps (25 parts and background), the first from `F` and the PAFs, the second also from the first
maps. The outputs are upsampled bicubically to the net input size. Peak finding keeps local maxima
above 0.05 and refines each to the centroid of its 7x7 window. For every limb the PAF line integral
scores every pair of candidates; the greedy matching and the assembly of people (at least 3 parts
and a mean score of 0.4) run on the CPU. Reference variant: BODY_25 at 656x368.

| Stage | Operation | Output shape |
|---|---|---|
| Input | BGR image resized to height 368, `x / 256 - 0.5` | `[N, 3, 368, 656]` |
| Backbone `F` | VGG-19 conv1_1 to conv4_2 (3 max pools), 2 convs with PReLU | `[N, 128, 46, 82]` |
| PAF stage 1 | 5 blocks (3x 3x3 conv, 96 channels, concatenated), 1x1 to 256, 1x1 to 52 | `[N, 52, 46, 82]` |
| PAF stages 2-4 | same on `[F, L]` (180 channels), blocks of 128, 1x1 to 512, 1x1 to 52 | `[N, 52, 46, 82]` |
| Confidence stage 1 | same on `[F, L]` with blocks of 96, 26 maps | `[N, 26, 46, 82]` |
| Confidence stage 2 | same on `[F, S, L]` (206 channels), blocks of 128 | `[N, 26, 46, 82]` |
| Upsampling | bicubic x8 of confidence maps and PAFs | `[N, 78, 368, 656]` |
| Peaks | 3x3 non-maximum suppression above 0.05, 7x7 centroid, up to 127 per part | `[N, 25, 127, 3]` |
| Pair scores | PAF line integral of every candidate pair of the 26 limbs | `[N, 26, 127, 127]` |
| Output | greedy matching and assembly (not in the network) | people x 25 x (x, y, score) |

## Features

- Input: any RGB image or video frame; the net resolution is a run-time option (`-1x368` by
  default; larger heights trade speed for accuracy), and several scales can be averaged.
- Output: 25 body+foot keypoints per person with confidences (BODY_25), or 18 (COCO) or 15
  (MPI); the library adds 2x21 hand and 70 face keypoints from separate networks on crops
  located by the body keypoints.
- Runtime is almost constant in the number of people: 36 ms for the BODY_25 network on a GTX
  1080 Ti (about 22 fps), but 10.4 s on a CPU, where the many layers cost more than the CVPR
  models (2.4 s).
- Released models: BODY_25 (default), COCO and MPI (CVPR 2017), an MPI 4-stage model, hand and
  face; Caffe prototxt and caffemodel. OpenCV's DNN module runs them.

## Compute and data

- **Training data:** COCO keypoints (and MPII for the MPI model); BODY_25 adds the authors' foot
  annotations of COCO (14K train, 545 val instances, 6 foot keypoints). Loss: L2 per stage
  (intermediate supervision), masked where people are not annotated. The backbone is initialized
  from VGG-19 on ImageNet.
- **Training cost:** not reported.
- **Results:** CVPR model: COCO 2016 keypoints challenge AP 60.5 on test-challenge (first place)
  and 61.8 on test-dev; MPII multi-person mAP 75.6 (3 scales). BODY_25: COCO val AP 65.3 and test-dev AP 64.2 (single
  network, no refinement); 22 fps on a GTX 1080 Ti.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| COCO model (CVPR 2017) | 2016 | 18 keypoints; 6 stages with parallel PAF (38) and confidence (19) branches, 7x7 convolutions, ReLU; 52.3M parameters | — |
| MPI model | 2016 | 15 keypoints (MPII), same structure; 51.5M, or 34.2M with 4 stages | — |
| CPM refinement | 2016 | single-person CPM on each parsed person; +2.6 AP on COCO val | — |
| Lightweight OpenPose | 2018 | MobileNet v1 backbone, one branch shared by confidence maps and PAFs, initial and one refinement stage; 4.1M parameters, 9 GFLOPs, 26 fps on a CPU | — |
| Single-network whole-body | 2019 | 135 body, foot, hand and face keypoints from one network with multi-dataset training | — |
| PifPaf | 2019 | composite fields: part intensity fields and part association fields with regression and Laplace loss | — |
| ViTPose / HRNet top-down | 2019 | the top-down alternative: person detector and a high-resolution single-person heatmap network | [ViTPose](vitpose.md), [HRNet](hrnet.md) |

## Lineage

- **Predecessors:** Convolutional Pose Machines (multi-stage refinement, intermediate
  supervision), [VGG](vgg.md) (backbone), DeepCut / DeeperCut (bottom-up part grouping by
  integer programming).
- **Successors:** Associative Embedding, PersonLab, PifPaf (bottom-up grouping);
  Lightweight OpenPose; whole-body OpenPose; [ViTPose](vitpose.md) (top-down).

## Strengths and weaknesses

### Strengths

- One network pass for all people: the runtime does not grow with the number of people, unlike
  Mask R-CNN or Alpha-Pose, whose runtimes grow linearly (Fig. 12 of the TPAMI paper).
- Robust association in crowds from the orientation information of the PAFs and redundant
  limbs (e.g. ear-shoulder).
- Complete open-source system with body, foot, hand and face keypoints and 3D triangulation;
  widely deployed.

### Weaknesses

- Lower accuracy than top-down methods on COCO (64.2 vs. 76.5 AP of MSRA, test-dev), especially
  for large people (APL), since one resolution serves all scales.
- Expensive on CPUs (10 s per frame for BODY_25) and heavy VGG features; lightweight variants
  lose accuracy.
- Greedy parsing fails for overlapping same-type limbs and rare poses; noncommercial license.

## SiNND

```sinnd
import std.nn

layer Backbone(x: [N, 3, H, W]) -> (f: [N, 128, H / 8, W / 8]) {
    """
    Feature extractor `F`: the first ten convolutions of VGG-19 (ImageNet initialized, the last
    one with PReLU) and two 3x3 convolutions with PReLU down to 128 channels at 1/8 resolution.
    """
    for (width, count) in zip((64, 128, 256), (2, 2, 4)) {
        for i in 0:count {
            x = ReLU(Conv(x, out=width, kernel=3, pad=:same))
        }
        x = MaxPool(x, kernel=2)
    }
    x = ReLU(Conv(x, out=512, kernel=3, pad=:same))
    x = PReLU(Conv(x, out=512, kernel=3, pad=:same))
    x = PReLU(Conv(x, out=256, kernel=3, pad=:same))
    f = PReLU(Conv(x, out=128, kernel=3, pad=:same))
}

layer ConvBlock(x: [N, C, H, W]; width: int) -> (y: [N, 3 * width, H, W]) {
    """
    Three chained 3x3 convolutions with PReLU whose outputs are concatenated: the receptive field
    of the 7x7 convolution of the CVPR 2017 model at less computation (DenseNet-like).
    """
    a = PReLU(Conv(x, out=width, kernel=3, pad=:same))
    b = PReLU(Conv(a, out=width, kernel=3, pad=:same))
    c = PReLU(Conv(b, out=width, kernel=3, pad=:same))
    y = Concat(a, b, c, axis=1)
}

layer Stage(x: [N, C, H, W]; width: int, hidden: int, out: int) -> (y: [N, out, H, W]) {
    """Prediction stage `φ` or `ρ`: five convolution blocks, then two 1x1 convolutions."""
    for i in 0:5 {
        x = ConvBlock(x; width)
    }
    y = Conv(PReLU(Conv(x, out=hidden, kernel=1)); out, kernel=1)
}

layer FindPeaks(maps: [N, P, H, W]; threshold: float, max_peaks: int, offset: float)
    -> (peaks: [N, P, max_peaks, 3], counts: [N, P]) {
    """
    Body part candidates (`nmsCpu`): pixels above `threshold` that exceed their 8 neighbors
    (in the second outermost ring at least equal them, missing neighbors count as `threshold`),
    the first `max_peaks` in raster order per part. Each peak is refined to the centroid of the
    positive scores in its 7x7 window and shifted by `offset`; a row holds `(x, y, score)`,
    rows past the count are zero.
    """
    let K = max_peaks
    padded = Pad(maps, pads=(0, 0, 1, 1, 0, 0, 1, 1), value=threshold)
    neighbors = padded[:, :, 0:H, 0:W]
    for (dy, dx) in ((0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2)) {
        neighbors = max(neighbors, padded[:, :, dy:dy + H, dx:dx + W])
    }
    let columns = for i in 0:W {
        yield 1.0 * i
    }
    let rows = for i in 0:H {
        yield 1.0 * i
    }
    xs = Reshape(const(value=columns), [1, 1, 1, W])
    ys = Reshape(const(value=rows), [1, 1, H, 1])
    inner = (xs .> 1) .& (xs .< W - 2) .& (ys .> 1) .& (ys .< H - 2)
    ring = (xs .== 1) .| (xs .== W - 2) .| (ys .== 1) .| (ys .== H - 2)
    strict = inner .& (maps .> neighbors)
    loose = ring .& (maps .>= neighbors)
    is_peak = (maps .> threshold) .& (strict .| loose)
    # the first K peaks in raster order: the earlier the pixel, the higher its rank
    rank = Where(Reshape(is_peak, [N, P, H * W]), H * W .- arange(H * W), 0)
    (order, index) = TopK(rank, k=K)
    valid = order .> 0
    # centroid of the positive scores in the 7x7 window around each peak
    positive = ReLU(maps)
    window = ones([P, 1, 7, 7])
    mass = Convolve(positive, window, pad=3, groups=P)
    moment_x = Convolve(positive .* xs, window, pad=3, groups=P)
    moment_y = Convolve(positive .* ys, window, pad=3, groups=P)
    fields = for field in (moment_x, moment_y, mass, maps) {
        yield GatherElements(Reshape(field, [N, P, H * W]), index, axis=2)
    }
    x = fields[0] ./ fields[2] .+ offset
    y = fields[1] ./ fields[2] .+ offset
    peaks = Where(Unsqueeze(valid, axis=3), Stack(x, y, fields[3], axis=3), 0.0)
    counts = Sum(Where(valid, 1.0, 0.0), axes=(2,))
}

layer ScorePairs(peaks: [N, P, K, 3], pafs: [N, F, H, W];
                 pairs: ((int, int)...), fields: ((int, int)...), inter_threshold: float,
                 inter_min_above: float, nms_threshold: float)
    -> (scores: [N, L, K, K]) {
    """
    PAF score of every candidate pair of every limb (`getScoreAB`): the PAF is sampled at 5 to
    25 points (`round(√(5 max(|dx|, |dy|)))`) on the segment from candidate A to B, rounded to
    pixels; the score is the mean projection on the unit vector from A to B over the points above
    `inter_threshold`, if more than `inter_min_above` of the points are; else candidates closer
    than `√(H W) / 150` get `nms_threshold + 10⁻⁶`, others 0. Coincident or missing candidates
    score 0. `scores[n, l, i, j]` pairs candidate `i` of part A with candidate `j` of part B of
    limb `l` (the `pairScores` of the GPU path).
    """
    let L = len(pairs)
    let samples = 25
    let part_a = for pair in pairs {
        yield pair[0]
    }
    let part_b = for pair in pairs {
        yield pair[1]
    }
    let channels = for k in 0:2 * L {
        yield fields[k ÷ 2][k % 2]
    }
    a = Gather(peaks, const(value=part_a), axis=1)                                     # [N, L, K, 3]
    b = Gather(peaks, const(value=part_b), axis=1)
    ax = Reshape(a[:, :, :, 0], [N, L, K, 1])
    ay = Reshape(a[:, :, :, 1], [N, L, K, 1])
    dx = Reshape(b[:, :, :, 0], [N, L, 1, K]) .- ax                                     # [N, L, K, K]
    dy = Reshape(b[:, :, :, 1], [N, L, 1, K]) .- ay
    points = min(max(floor(sqrt(5 * max(abs(dx), abs(dy))) + 0.5), 5.0), 25.0)
    norm = sqrt(dx .* dx + dy .* dy)
    let offsets = for i in 0:samples {
        yield 1.0 * i
    }
    steps = Reshape(const(value=offsets), [1, 1, 1, 1, samples])
    px = Unsqueeze(ax, axis=4) .+ steps .* Unsqueeze(dx ./ points, axis=4)              # [N, L, K, K, 25]
    py = Unsqueeze(ay, axis=4) .+ steps .* Unsqueeze(dy ./ points, axis=4)
    mx = min(max(floor(px + 0.5), 0.0), W - 1.0)
    my = min(max(floor(py + 0.5), 0.0), H - 1.0)
    # the PAF at the rounded pixels, x and y component of each limb's field
    field = Reshape(Gather(pafs, const(value=channels), axis=1), [N * L, 2, H, W])
    grid = Stack(mx * (2.0 / (W - 1)) .- 1.0, my * (2.0 / (H - 1)) .- 1.0, axis=5)
    sampled = GridSample(field, Reshape(grid, [N * L, K * K, samples, 2]), mode=:nearest,
                         align_corners=true)                                            # [N * L, 2, K * K, 25]
    sampled = Reshape(sampled, [N, L, 2, K, K, samples])
    projection = (Unsqueeze(dx ./ norm, axis=4) .* sampled[:, :, 0]
                  + Unsqueeze(dy ./ norm, axis=4) .* sampled[:, :, 1])
    above = (projection .> inter_threshold) .& (steps .< Unsqueeze(points, axis=4))
    total = Sum(Where(above, projection, 0.0), axes=(4,))
    count = Sum(Where(above, 1.0, 0.0), axes=(4,))
    close = Where(norm .< sqrt(1.0 * H * W) / 150, nms_threshold + 1e-6, 0.0)
    score = Where(count ./ points .> inter_min_above, total ./ count, close)
    # only existing candidates (their score is above the threshold), not coincident
    exists_a = Reshape(a[:, :, :, 2] .> 0.0, [N, L, K, 1])
    exists_b = Reshape(b[:, :, :, 2] .> 0.0, [N, L, 1, K])
    scores = Where(exists_a .& exists_b .& (norm .> 1e-6), score, 0.0)
}

model OpenPose(image: [N, 3, height, width]; height: int = 368, width: int = 656,
               threshold: float = 0.05, max_peaks: int = 127)
    -> (heatmaps: [N, 26, height, width], pafs: [N, 52, height, width],
        peaks: [N, 25, max_peaks, 3], counts: [N, 25], scores: [N, 26, max_peaks, max_peaks]) {
    """
    OpenPose BODY_25 (`pose_iter_584000.caffemodel`) at the default net resolution 656x368.
    `image` is the BGR input image resized to the net resolution, with values 0 to 255.
    `heatmaps` are the confidence maps of the 25 body parts plus background, `pafs` the 26 part
    affinity fields (x, y), both upsampled to the net resolution. `peaks` holds the part
    candidates `(x, y, score)` in net pixels, `counts` their number per part, and `scores` the PAF
    score of every candidate pair per limb, the input of the greedy matching and person assembly.
    """
    x = image / 256.0 .- 0.5
    f = Backbone(x)
    # 4 PAF stages, then 2 confidence map stages
    paf = Stage(f, width=96, hidden=256, out=52)
    for t in 1:4 {
        paf = Stage(Concat(f, paf, axis=1), width=128, hidden=512, out=52)
    }
    cmap = Stage(Concat(f, paf, axis=1), width=96, hidden=256, out=26)
    cmap = Stage(Concat(f, cmap, paf, axis=1), width=128, hidden=512, out=26)    # [N, 26, 46, 82]
    # resizeAndMerge: bicubic upsampling by 8 (OpenCV INTER_CUBIC)
    heatmaps = Resize(cmap, scale=(8, 8), mode=:cubic)
    pafs = Resize(paf, scale=(8, 8), mode=:cubic)
    (parts, background) = Split(heatmaps, (25, 1), axis=1)
    (peaks, counts) = FindPeaks(parts; threshold, max_peaks, offset=0.5)
    # limbs (part A, part B) and their PAF channels (x, y), POSE_BODY_PART_PAIRS and POSE_MAP_INDEX
    let pairs = ((1, 8), (1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (8, 9), (9, 10),
                 (10, 11), (8, 12), (12, 13), (13, 14), (1, 0), (0, 15), (15, 17), (0, 16),
                 (16, 18), (2, 17), (5, 18), (14, 19), (19, 20), (14, 21), (11, 22), (22, 23),
                 (11, 24))
    let fields = ((0, 1), (14, 15), (22, 23), (16, 17), (18, 19), (24, 25), (26, 27), (6, 7),
                  (2, 3), (4, 5), (8, 9), (10, 11), (12, 13), (30, 31), (32, 33), (36, 37),
                  (34, 35), (38, 39), (20, 21), (28, 29), (40, 41), (42, 43), (44, 45), (46, 47),
                  (48, 49), (50, 51))
    scores = ScorePairs(peaks, pafs; pairs, fields, inter_threshold=0.05,
                        inter_min_above=0.95, nms_threshold=threshold)
}
```

- **Fidelity:** faithful: the release's BODY_25 (`models/pose/body_25/pose_deploy.prototxt`,
  `pose_iter_584000.caffemodel`) with its single-scale test path up to the pair scores:
  normalization, network, `resizeAndMergeCpu` (OpenCV bicubic, the same kernel as ONNX `Resize`
  cubic with a = -0.75), `nmsCpu` (strict 3x3 maximum inside, non-strict on the second outermost
  ring, 7x7 centroid, offset 0.5 for an output of net size) and `getScoreAB` for all candidate
  pairs, the `pairScores` tensor of the GPU path. 26,166,084 parameters, equal to the caffemodel
  (213 blobs). The released caffemodel loaded into the export matches a transcription of the
  release (prototxt interpreter in PyTorch, OpenCV `resize`, literal ports of `nmsCpu` and
  `getScoreAB`) on the release's sample images `COCO_val2014_000000000192.jpg` and `...0328.jpg`
  (net input 496x368 and 480x368): maps within 2.7e-6, identical candidate counts, peaks within
  2.2e-4 px, the same 68 and 77 pairs with a score; one score differs by 1.1e-3 because a
  candidate lies 2e-4 px from a rounding boundary (centroid sums in another order). Left out: the
  fixed-aspect resize of the input (`resizeFixedAspectRatio`), multi-scale averaging, and the
  greedy matching and person assembly of `connectBodyPartsCpu` (data-dependent lists of people).
- **Std ops:** `Conv`, `ReLU`, `PReLU`, `MaxPool`, `Concat`, `Resize` (`:cubic`), `Split`,
  `Pad`, `max`, `min`, `abs`, `sqrt`, `floor`, `TopK`, `Gather`, `GatherElements`, `GridSample`
  (`:nearest`), `Convolve`, `ones`, `const`, `arange`, `Where`, `Sum`, `Stack`, `Reshape`,
  `Unsqueeze`.
- **Local layers:** `Backbone`, `ConvBlock`, `Stage`, `FindPeaks`, `ScorePairs`. `floor(x + 0.5)` is
  the `positiveIntRound` of the release. The pixel lookups of the line integral use `GridSample`
  with `:nearest` at integer pixel centers.
- **ONNX:** exports with `sinnd-onnx` and runs in onnxruntime with the released weights.
  `GridSample` needs opset 20 (lower opsets use its decomposition).

## References

- **Paper:** Zhe Cao, Tomas Simon, Shih-En Wei, Yaser Sheikh, "Realtime Multi-Person 2D Pose
  Estimation using Part Affinity Fields", CVPR 2017. <https://arxiv.org/abs/1611.08050>
- **Paper (journal, BODY_25):** Zhe Cao, Gines Hidalgo, Tomas Simon, Shih-En Wei, Yaser Sheikh,
  "OpenPose: Realtime Multi-Person 2D Pose Estimation using Part Affinity Fields", TPAMI 2019.
  <https://arxiv.org/abs/1812.08008>
- **Code:** <https://github.com/CMU-Perceptual-Computing-Lab/openpose> (`models/pose/body_25`,
  `src/openpose/net/nmsBase.cpp`, `src/openpose/net/bodyPartConnectorBase.cpp`); CVPR 2017
  training code: <https://github.com/ZheC/Realtime_Multi-Person_Pose_Estimation>
- **Reference implementation:** OpenCV DNN OpenPose sample
  (<https://github.com/opencv/opencv/blob/4.x/samples/dnn/openpose.cpp>); BODY_25 weights mirror:
  <https://huggingface.co/camenduru/openpose>
- **Further reading:** Shih-En Wei et al., "Convolutional Pose Machines", CVPR 2016,
  <https://arxiv.org/abs/1602.00134>; Daniil Osokin, "Real-time 2D Multi-Person Pose Estimation
  on CPU: Lightweight OpenPose", 2018, <https://arxiv.org/abs/1811.12004>; Gines Hidalgo et al.,
  "Single-Network Whole-Body Pose Estimation", ICCV 2019, <https://arxiv.org/abs/1909.13423>;
  Sven Kreiss, Lorenzo Bertoni, Alexandre Alahi, "PifPaf: Composite Fields for Human Pose
  Estimation", CVPR 2019, <https://arxiv.org/abs/1903.06593>
