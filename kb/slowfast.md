---
name: SlowFast
aliases: [SlowFast Networks, SlowFast R50]
authors: [Christoph Feichtenhofer, Haoqi Fan, Jitendra Malik, Kaiming He]
organization: [Facebook AI Research]
published: 2018-12-10
field: vision/video
fields: [vision/detection]
tags: [cnn, 3d-convolution, resnet, two-pathway, lateral-connections, action-recognition, kinetics, ava]
parameters:
  SlowFast 4x16 R50: 34.5M
compute:
  SlowFast 4x16 R50: 36.1 GFLOPs per view @ 32x256² (30 views)
  SlowFast 8x8 R50: 65.7 GFLOPs per view @ 32x256² (30 views)
license: Apache-2.0 (PySlowFast code and model zoo)
sinnd: faithful
---

# SlowFast

SlowFast is a two-pathway video network: a Slow pathway at a low frame rate with many channels
captures spatial semantics, a Fast pathway at a high frame rate with few channels captures
motion, and lateral connections feed the Fast features into the Slow pathway. Trained from
scratch, it set the state of the art on Kinetics, Charades and AVA at a fraction of the cost of
earlier 3-D networks.

## Purpose and applications

Built for video recognition with the observation that the categorical content of a scene changes
slowly while motion changes fast, so space and time need not be treated symmetrically. It is
used for action classification (Kinetics, Charades), spatio-temporal action detection (AVA, with
an RoI head on the res5 features) and as a backbone and baseline of the PySlowFast codebase.

## Key innovations

- **Two pathways at different frame rates**: the Slow pathway samples one frame out of `alpha`
  (`alpha = 8`) of the Fast pathway; the Fast pathway has `beta = 1/8` of the channels, so it
  costs about 20 % of the computation.
- **Temporal kernels only where they help**: the Slow pathway uses non-degenerate temporal
  kernels only in res4 and res5 (1x1x1 temporal extent before), the Fast pathway everywhere;
  neither pathway pools in time.
- **Lateral connections Fast to Slow**: after the stem and every residual stage of res2 to res4, a
  time-strided 5x1x1 convolution with stride `alpha` maps the Fast features to `2 beta C` channels
  at the Slow frame rate, concatenated to the Slow features (better than time-to-channel reshaping
  or time-strided sampling).
- **Training from scratch**: no ImageNet initialization; the SGD recipe trained from scratch
  matches or beats ImageNet-pretrained counterparts.

## Architecture

Reference variant: SlowFast 4x16 R50 (`SLOWFAST_4x16_R50`, Kinetics-400): 32 frames sampled with
stride 2 (a 64-frame window) for the Fast pathway, 4 of them for the Slow pathway. Both pathways
are 3-D ResNet-50s (3, 4, 6, 3 bottlenecks; the first block of res3 to res5 has spatial stride 2;
batch norm, ReLU); the bottleneck is `t x 1 x 1`, `1 x 3 x 3` (spatial stride), `1 x 1 x 1`. One
test view (256x256 crop) gives:

| Stage | Slow pathway | Fast pathway |
|---|---|---|
| Input | frames 0, 10, 20, 31 of 32, normalized: `[1, 3, 4, 256, 256]` | all frames: `[1, 3, 32, 256, 256]` |
| conv1 + pool | `1x7x7` 64 /2, max pool `1x3x3` /2: `[1, 64, 4, 64, 64]` | `5x7x7` 8 /2, max pool: `[1, 8, 32, 64, 64]` |
| lateral | + `5x1x1` conv stride 8 to 16: `[1, 80, 4, 64, 64]` | |
| res2 | 3 blocks, `t = 1`: `[1, 256, 4, 64, 64]`, + lateral 64 | `t = 3`: `[1, 32, 32, 64, 64]` |
| res3 | 4 blocks, `t = 1`: `[1, 512, 4, 32, 32]`, + lateral 128 | `[1, 64, 32, 32, 32]` |
| res4 | 6 blocks, `t = 3`: `[1, 1024, 4, 16, 16]`, + lateral 256 | `[1, 128, 32, 16, 16]` |
| res5 | 3 blocks, `t = 3`: `[1, 2048, 4, 8, 8]` | `[1, 256, 32, 8, 8]` |
| Head | average pooling `4x7x7` (stride 1): `[1, 2048, 1, 2, 2]` | `32x7x7`: `[1, 256, 1, 2, 2]` |
| Output | concatenated, linear to 400 per position, softmax, mean: `[1, 400]` | |

The head's pooling is sized for 224x224 training crops; on the 256x256 test crops it leaves a 2x2
grid whose softmax scores are averaged (fully convolutional testing). The final prediction
averages 30 views (10 clips in time x 3 spatial crops).

## Features

- Input: RGB video at 30 fps; training clips of 64 frames sampled as 32 (stride 2), random
  224x224 crops with the short side in [256, 320]; testing on 10 clips x 3 crops of 256x256
  (short side 256).
- Variants trade frames for accuracy (4x16, 8x8, 16x8: Slow frames x sampling stride); the Fast
  pathway always has `alpha` times more frames.
- Released checkpoints (PySlowFast model zoo, Caffe2 and PyTorch) for Kinetics-400/600, Charades
  and AVA; also in PyTorchVideo.

## Compute and data

- **Training data:** Kinetics-400 (240K training and 20K validation videos, 400 classes),
  Kinetics-600 (392K training videos, 600 classes), Charades (9.8K training videos, 157 classes,
  multi-label), AVA for action detection.
- **Training cost:** from scratch with synchronized SGD; the released 4x16 R50 config: batch 64,
  base learning rate 0.1, cosine schedule over 196 epochs with 34 warm-up epochs, weight decay
  1e-4, dropout 0.5.
- **Results:** Kinetics-400 top-1 (top-5), 30 views: SlowFast 4x16 R50 75.6 (92.1) at 36.1
  GFLOPs per view, 8x8 R50 77.0 (92.6) at 65.7 GFLOPs, 16x8 R101 + non-local 79.8 (93.9) at
  234 GFLOPs; Slow-only 4x16 R50 72.6. Charades: 42.1 mAP (Kinetics-400 pre-training), 45.2 mAP
  (Kinetics-600). AVA v2.2 (model zoo): SlowFast 8x8 R101, Kinetics-600 pre-training, 29.1 mAP.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| SlowFast 8x8 R50 | 2018 | 8 Slow and 32 Fast frames with stride 8 and 2 | — |
| SlowFast 16x8 R101 + NL | 2018 | ResNet-101 pathways, 16 Slow frames, non-local blocks | — |
| Slow-only | 2018 | Slow pathway alone (no Fast pathway, no laterals) | — |
| SlowFast AVA detector | 2018 | RoIAlign head on res5 for person boxes, multi-label actions | — |

## Lineage

- **Predecessors:** [I3D](i3d.md) (3-D CNNs pre-trained on Kinetics), [ResNet](resnet.md),
  two-stream networks (RGB and optical flow), non-local networks.
- **Successors:** video transformers trained on Kinetics such as [TimeSformer](timesformer.md)
  and [VideoMAE](videomae.md).

## Strengths and weaknesses

### Strengths

- Better accuracy per FLOP than single-pathway 3-D CNNs: the Fast pathway adds motion for about
  20 % of the cost.
- No optical flow and no ImageNet pre-training needed.
- Fully convolutional; the same backbone serves classification and detection.

### Weaknesses

- Fixed frame-rate ratio and channel split are design hyper-parameters per dataset.
- Short clips; long videos need many views (30 at test time).
- Video transformers with large-scale pre-training (VideoMAE) later reached higher accuracy.

## SiNND

```sinnd
import std.nn

layer Bottleneck(x: [N, C, T, H, W]; out: int, inner: int, temporal: int, stride: int = 1)
    -> (y) {
    """
    3-D ResNet bottleneck: `temporal`x1x1 convolution (1 in the early Slow stages, the
    non-degenerate temporal kernel elsewhere), 1x3x3 convolution with the spatial stride, 1x1x1
    convolution, each with batch norm; projection shortcut where the shape changes.
    """
    h = ReLU(BatchNorm(Conv(x, out=inner, kernel=(temporal, 1, 1), pad=(temporal ÷ 2, 0, 0),
                            use_bias=false)))
    h = ReLU(BatchNorm(Conv(h, out=inner, kernel=(1, 3, 3), stride=(1, stride, stride),
                            pad=:same, use_bias=false)))
    h = BatchNorm(Conv(h; out, kernel=1, use_bias=false))
    if C != out || stride != 1 {
        x = BatchNorm(Conv(x; out, kernel=1, stride=(1, stride, stride), use_bias=false))
    }
    y = ReLU(x + h)
}

layer Stage(x: [N, C, T, H, W]; out: int, inner: int, temporal: int, blocks: int,
            stride: int)
    -> (y) {
    """A residual stage of one pathway; the first block carries the spatial stride."""
    for i in 0:blocks {
        x = Bottleneck(x; out, inner, temporal, stride=ifelse(i == 0, stride, 1))
    }
    y = x
}

layer Fuse(slow: [N, Cs, Ts, H, W], fast: [N, Cf, Tf, H, W]; alpha: int) -> (y) {
    """
    Lateral connection Fast to Slow: a 5x1x1 convolution with temporal stride `alpha` (time-
    strided convolution) to twice the Fast channels, batch norm, ReLU, concatenated to the Slow
    features.
    """
    lateral = ReLU(BatchNorm(Conv(fast, out=2Cf, kernel=(5, 1, 1), stride=(alpha, 1, 1),
                                  pad=:same, use_bias=false)))
    y = Concat(slow, lateral, axis=1)
}

model SlowFast(frames: [1, 3, T, crop, crop]; T: int = 32, crop: int = 256, alpha: int = 8,
               classes: int = 400)
    -> (probabilities: [1, classes]) {
    """
    SlowFast R50 4x16 (Kinetics-400): one test view of T = 32 RGB frames (0..255, sampled with
    stride 2, short side resized to `crop` and center-cropped) in, class probabilities out (the
    softmax of every spatial position of the head, averaged). The Fast pathway sees all frames
    with 1/8 of the channels, the Slow pathway every `alpha`-th frame.
    """
    let slow_frames = T ÷ alpha
    let picks = for i in 0:slow_frames {
        yield floor(1.0 * i * (T - 1) / (slow_frames - 1))
    }
    fast = (frames / 255.0 - 0.45) / 0.225
    slow = Gather(fast, const(picks), axis=2)
    slow = ReLU(BatchNorm(Conv(slow, out=64, kernel=(1, 7, 7), stride=(1, 2, 2), pad=:same,
                               use_bias=false)))
    slow = MaxPool(slow, kernel=(1, 3, 3), stride=(1, 2, 2), pad=:same)
    fast = ReLU(BatchNorm(Conv(fast, out=8, kernel=(5, 7, 7), stride=(1, 2, 2), pad=:same,
                               use_bias=false)))
    fast = MaxPool(fast, kernel=(1, 3, 3), stride=(1, 2, 2), pad=:same)
    let blocks = (3, 4, 6, 3)
    let slow_temporal = (1, 1, 3, 3)
    for stage in 0:4 {
        slow = Fuse(slow, fast; alpha)
        let width = 64 * 2^stage
        slow = Stage(slow, out=4width, inner=width, temporal=slow_temporal[stage],
                     blocks=blocks[stage], stride=ifelse(stage == 0, 1, 2))
        fast = Stage(fast, out=width / 2, inner=width / 8, temporal=3, blocks=blocks[stage],
                     stride=ifelse(stage == 0, 1, 2))
    }
    pooled = Concat(AvgPool(slow, kernel=(slow_frames, 7, 7), stride=1),
                    AvgPool(fast, kernel=(T, 7, 7), stride=1), axis=1)
    scores = Softmax(Linear(Rearrange(pooled, [N, F, Tp, Hp, Wp], [N, Tp, Hp, Wp, F]), out=classes))
    probabilities = Mean(Reshape(scores, [1, _, classes]), axes=(1,))
}
```

- **Fidelity:** faithful: `SLOWFAST_4x16_R50` (Kinetics-400, Caffe2 checkpoint of the PySlowFast
  model zoo) on one test view: 32 RGB frames (0..255, as decoded, short side resized and cropped)
  in; normalization (mean 0.45, std 0.225), the `PackPathway` selection of the Slow frames
  (`linspace(0, 31, 4)` truncated: 0, 10, 20, 31), network and head (softmax per position,
  averaged) out. The 30-view averaging and the video decoding are left out; the identity
  `1x1x1` max poolings after res2 are omitted. 34,480,216 parameters = the official model built
  from the config. With the released weights, the export matches the official PySlowFast model
  (official files with stubs for unused imports, names converted by `c2_model_loading`) within
  2e-7 on random clips at 256x256 and 224x224.
- **Std ops:** `Conv` (3-D), `BatchNorm`, `ReLU`, `MaxPool` (3-D), `AvgPool` (3-D), `Linear`,
  `Softmax`, `Gather`, `Concat`, `Reshape`, `Rearrange`, `Mean`, `const`, `floor`.
- **Local layers:** `Bottleneck`, `Stage`, `Fuse`.
- **ONNX:** exports with `sinnd-onnx` (379 nodes, runs in onnxruntime).

## References

- **Paper:** Christoph Feichtenhofer, Haoqi Fan, Jitendra Malik, Kaiming He, "SlowFast Networks
  for Video Recognition", arXiv 2018. <https://arxiv.org/abs/1812.03982>
- **Code:** <https://github.com/facebookresearch/SlowFast>
- **Reference implementation:** PySlowFast model zoo
  <https://github.com/facebookresearch/SlowFast/blob/main/MODEL_ZOO.md>
