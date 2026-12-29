---
name: I3D
aliases: [Two-Stream Inflated 3D ConvNet, Inflated 3D ConvNet, C3D]
authors: [Joao Carreira, Andrew Zisserman]
organization: [DeepMind, University of Oxford]
published: 2017-05-22
venue: CVPR 2017
field: vision/video
fields: [vision/classification]
tags: [cnn, 3d-convolution, inception, inflation, two-stream, optical-flow, action-recognition, kinetics]
parameters:
  RGB I3D: 12.7M
  Two-Stream I3D: 25M
  C3D: 79M
license: Apache-2.0 (code and checkpoints)
sinnd: faithful
---

# I3D

I3D (Two-Stream Inflated 3D ConvNet) turns a successful 2-D image classifier into a video
classifier by inflating every filter and pooling kernel into 3-D, so the network and even its
ImageNet weights carry over to space-time. Together with the Kinetics dataset it introduced, it
became a standard backbone and pre-training recipe for action recognition.

## Purpose and applications

Built to answer whether video architectures benefit from large-scale pre-training as image models
do: I3D is pre-trained on Kinetics-400 and transfers to small action datasets (UCF-101,
HMDB-51). It is used for action recognition, as a frozen video feature extractor and as the
template of later 3-D CNNs such as [SlowFast](slowfast.md). C3D, its predecessor and a common
deviation, is a plain VGG-style 3-D ConvNet trained from scratch.

## Key innovations

- **Inflation of 2-D networks**: every `k x k` filter of Inception-v1 becomes a `k x k x k`
  filter (`7x7x7` for the stem), pooling becomes 3-D; the depth of the image design is kept, so
  the network is far deeper than earlier 3-D ConvNets such as C3D.
- **Bootstrapping 3-D filters from 2-D weights**: the ImageNet filters are repeated `k` times
  along time and divided by `k`, so a video of identical frames ("boring video") gives the same
  activations as the image network; the 3-D network starts from ImageNet weights.
- **Paced temporal receptive field**: the first two max-poolings are `1x3x3` with time stride 1,
  the later ones symmetric; the final average pooling is `2x7x7`, so time is pooled more slowly
  than space at 25 frames per second.
- **Two 3-D streams**: one I3D on RGB and one on TV-L1 optical flow, trained separately, their
  predictions averaged; flow still adds information to a 3-D RGB network.
- **Kinetics**: the paper introduces Kinetics-400 (400 human action classes, at least 400 clips
  each) and shows that pre-training on it lifts all video architectures.

## Architecture

Reference variant: RGB I3D Kinetics-400 (`rgb_imagenet` checkpoint: ImageNet-inflated, then
trained on Kinetics). Every convolution is a `Unit3D`: 3-D convolution without bias, TensorFlow
`SAME` padding (an odd padding puts the extra pixel at the end), Sonnet batch normalization (moving
statistics, eps `1e-3`, offset only) and ReLU. The input is a clip of RGB frames scaled to
`[-1, 1]`, channels last as in the official code; the shapes below are for the official 79-frame
sample at 224x224.

| Stage | Operation | Output shape |
|---|---|---|
| Input | RGB clip in `[-1, 1]`, channels last, to channels first | `[1, 3, 79, 224, 224]` |
| Conv3d_1a | `7x7x7` stride 2, 64 | `[1, 64, 40, 112, 112]` |
| MaxPool3d_2a | `1x3x3` stride `(1, 2, 2)` | `[1, 64, 40, 56, 56]` |
| Conv3d_2b, 2c | `1x1x1` 64, `3x3x3` 192 | `[1, 192, 40, 56, 56]` |
| MaxPool3d_3a | `1x3x3` stride `(1, 2, 2)` | `[1, 192, 40, 28, 28]` |
| Mixed_3b, 3c | 2 inflated Inception modules | `[1, 480, 40, 28, 28]` |
| MaxPool3d_4a | `3x3x3` stride 2 | `[1, 480, 20, 14, 14]` |
| Mixed_4b to 4f | 5 inflated Inception modules | `[1, 832, 20, 14, 14]` |
| MaxPool3d_5a | `2x2x2` stride 2 | `[1, 832, 10, 7, 7]` |
| Mixed_5b, 5c | 2 inflated Inception modules | `[1, 1024, 10, 7, 7]` |
| Logits | average pooling `2x7x7` (valid), `1x1x1` conv to 400 with bias | `[1, 400, 9, 1, 1]` |
| Output | mean over time, softmax | `[1, 400]` |

Each Inception module has four branches: `1x1x1`; `1x1x1` then `3x3x3`; `1x1x1` then `3x3x3`
(where Inception-v1 has a 5x5 kernel); `3x3x3` max pooling with
stride 1 then `1x1x1`. The flow stream is the same network on two flow channels.

## Features

- Input: RGB clips at 25 frames per second, 224x224 crops; trained on 64-frame snippets, tested
  on whole videos (up to 250 frames) by applying the network convolutionally in time and averaging
  the logits. Any length of at least 9 frames works.
- Flow stream: TV-L1 optical flow truncated to `[-20, 20]` and rescaled to `[-1, 1]` (two
  channels).
- Released TensorFlow/Sonnet checkpoints: RGB and flow, ImageNet-inflated or from scratch, and
  RGB from scratch on Kinetics-600; ports to PyTorch (pytorch-i3d) and in MMAction2.

## Compute and data

- **Training data:** Kinetics-400 (240K training videos, clips of about 10 s, 400 classes);
  ImageNet for the inflated initialization; fine-tuning on UCF-101 and HMDB-51.
- **Training cost:** SGD with momentum 0.9 on 64 GPUs for the 3-D networks (32 for the others),
  110K steps on Kinetics with a 10x learning-rate drop when the validation loss saturated.
- **Results:** Kinetics-400 top-1 (top-5), ImageNet then Kinetics: RGB I3D 71.1 (89.3), flow 63.4
  (84.9), two-stream 74.2 (91.3); from scratch 68.4, 61.5 and 71.6. Pre-trained on Kinetics,
  two-stream I3D reaches 80.9 % on HMDB-51 and 98.0 % on UCF-101.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| C3D | 2014 | VGG-style 3-D ConvNet from scratch: 8 `3x3x3` convolutions, 5 poolings (`1x2x2` first), two fc-4096 layers, 16x112x112 clips, Sports-1M | — |
| Flow I3D | 2017 | Same network on 2-channel TV-L1 flow | — |
| Two-Stream I3D | 2017 | RGB and flow networks, averaged predictions | — |
| I3D Kinetics-600 | 2018 | RGB I3D from scratch on 600 classes | — |

## Lineage

- **Predecessors:** [Inception](inception.md) (Inception-v1 with batch normalization), two-stream
  networks (Simonyan and Zisserman), C3D, 3-D ConvNets of Ji et al.
- **Successors:** [SlowFast](slowfast.md); video transformers ([TimeSformer](timesformer.md),
  [VideoMAE](videomae.md)).

## Strengths and weaknesses

### Strengths

- Reuses ImageNet architectures and weights; deep and accurate with only 12M parameters per stream.
- Fully convolutional in time: one network for clips of any length.
- Widely available pre-trained Kinetics features.

### Weaknesses

- 3-D convolutions are expensive in compute and memory compared with (2+1)-D or channel-separated
  networks; the full temporal kernel in every layer is redundant.
- The best accuracy needs a second stream on optical flow, which is costly to compute.
- Short temporal context per clip; long-range reasoning comes only from averaging.

## SiNND

```sinnd
import std.nn

layer BatchNormOffset(x: [N, C, S...]) -> (y: [N, C, S...]) {
    """
    Sonnet `BatchNorm` at test time: normalization with the moving statistics (eps 1e-3) and a
    learned offset `beta`, no scale.
    """
    param beta: [C]
    state mean: [C]
    state var: [C]
    let ones = for i in 0:len(S) {
        yield 1
    }
    y = (x .- Reshape(mean, [C, ones...])) ./ sqrt(Reshape(var, [C, ones...]) + 0.001) .+
        Reshape(beta, [C, ones...])
}

layer Unit3D(x: [N, C, T, H, W]; out: int, kernel: (int, int, int) = 1,
             stride: (int, int, int) = 1)
    -> (y) {
    """
    Unit3D: 3-D convolution without bias and TensorFlow `SAME` padding (the extra pixel at the
    end), batch normalization, ReLU.
    """
    let dims = (T, H, W)
    let totals = for i in 0:3 {
        yield max((cdiv(dims[i], stride[i]) - 1) * stride[i] + kernel[i] - dims[i], 0)
    }
    let pad = for i in 0:6 {
        yield ifelse(i < 3, totals[i % 3] ÷ 2, totals[i % 3] - totals[i % 3] ÷ 2)
    }
    y = ReLU(BatchNormOffset(Conv(x; out, kernel, stride, pad, use_bias=false)))
}

layer MaxPoolSame(x: [N, C, T, H, W]; kernel: (int, int, int), stride: (int, int, int))
    -> (y) {
    """3-D max pooling with TensorFlow `SAME` padding (padded positions never win)."""
    let dims = (T, H, W)
    let totals = for i in 0:3 {
        yield max((cdiv(dims[i], stride[i]) - 1) * stride[i] + kernel[i] - dims[i], 0)
    }
    let pad = for i in 0:6 {
        yield ifelse(i < 3, totals[i % 3] ÷ 2, totals[i % 3] - totals[i % 3] ÷ 2)
    }
    y = MaxPool(x; kernel, stride, pad)
}

layer Inception(x: [N, C, T, H, W]; widths: (int, int, int, int, int, int)) -> (y) {
    """
    Inflated Inception module: 1x1x1; 1x1x1 then 3x3x3; 1x1x1 then 3x3x3; 3x3x3 max pooling
    (stride 1) then 1x1x1; the four branches concatenated along the channels.
    """
    b0 = Unit3D(x, out=widths[0])
    b1 = Unit3D(Unit3D(x, out=widths[1]), out=widths[2], kernel=3)
    b2 = Unit3D(Unit3D(x, out=widths[3]), out=widths[4], kernel=3)
    b3 = Unit3D(MaxPoolSame(x, kernel=3, stride=1), out=widths[5])
    y = Concat(b0, b1, b2, b3, axis=1)
}

model I3D(video: [1, frames, 224, 224, 3]; frames: int = 79, classes: int = 400)
    -> (logits: [1, classes], predictions: [1, classes]) {
    """
    RGB I3D (Inception-v1 inflated to 3-D), Kinetics-400: a clip of RGB frames scaled to
    [-1, 1] (channels last, as the official sample) in, class logits averaged over time and
    their softmax out.
    """
    x = Rearrange(video, [1, frames, H, W, C], [1, C, frames, H, W])
    x = Unit3D(x, out=64, kernel=7, stride=2)
    x = MaxPoolSame(x, kernel=(1, 3, 3), stride=(1, 2, 2))
    x = Unit3D(x, out=64)
    x = Unit3D(x, out=192, kernel=3)
    x = MaxPoolSame(x, kernel=(1, 3, 3), stride=(1, 2, 2))
    for widths in ((64, 96, 128, 16, 32, 32), (128, 128, 192, 32, 96, 64)) {
        x = Inception(x; widths)
    }
    x = MaxPoolSame(x, kernel=3, stride=2)
    for widths in ((192, 96, 208, 16, 48, 64), (160, 112, 224, 24, 64, 64),
                   (128, 128, 256, 24, 64, 64), (112, 144, 288, 32, 64, 64),
                   (256, 160, 320, 32, 128, 128)) {
        x = Inception(x; widths)
    }
    x = MaxPoolSame(x, kernel=2, stride=2)
    for widths in ((256, 160, 320, 32, 128, 128), (384, 192, 384, 48, 128, 128)) {
        x = Inception(x; widths)
    }
    x = AvgPool(x, kernel=(2, 7, 7), stride=1)
    x = Conv(x, out=classes, kernel=1)
    logits = Mean(Reshape(x, [1, classes, _]), axes=(2,))
    predictions = Softmax(logits)
}
```

- **Fidelity:** faithful: the official RGB I3D (`rgb_imagenet` checkpoint) on the test path of
  `evaluate_sample.py`: a clip of RGB frames in `[-1, 1]`, channels last, in; logits averaged over
  time and their softmax out. The frame count is a hyper-parameter (`frames`, default 79 as the
  official sample): TensorFlow `SAME` padding is computed per layer from the input size and passed
  to `Conv` and `MaxPool` as begin and end pads. 12,689,984 parameters = the checkpoint without
  its moving statistics. With the released weights, the logits of the official CricketShot sample
  match the official printed output (`playing cricket` 25.856649 vs. 25.856646, norm 87.108871 in
  both) and a TF2 transcription of `i3d.py` on the same TF ops within 1.2e-5 (also on random clips
  of 64 and 16 frames). The flow stream and the two-stream average are left out.
- **Std ops:** `Conv` (3-D, asymmetric pads), `MaxPool` (3-D), `AvgPool` (3-D), `ReLU`, `Concat`,
  `Reshape`, `Rearrange`, `Mean`, `Softmax`, `sqrt`.
- **Local layers:** `BatchNormOffset` (Sonnet batch norm without scale), `Unit3D`, `MaxPoolSame`,
  `Inception`.
- **ONNX:** exports with `sinnd-onnx` (618 nodes, runs in onnxruntime).

## References

- **Paper:** Joao Carreira, Andrew Zisserman, "Quo Vadis, Action Recognition? A New Model and the
  Kinetics Dataset", CVPR 2017. <https://arxiv.org/abs/1705.07750>
- **Code:** <https://github.com/google-deepmind/kinetics-i3d>
- **Reference implementation:** PyTorch port with converted weights
  <https://github.com/piergiaj/pytorch-i3d>
- **Further reading:** Du Tran, Lubomir Bourdev, Rob Fergus, Lorenzo Torresani, Manohar Paluri,
  "Learning Spatiotemporal Features with 3D Convolutional Networks" (C3D), ICCV 2015,
  <https://arxiv.org/abs/1412.0767>
