---
name: RegNet
aliases: [RegNetX, RegNetY, Designing Network Design Spaces]
authors: [Ilija Radosavovic, Raj Prateek Kosaraju, Ross Girshick, Kaiming He, Piotr Dollár]
organization: [Facebook AI Research]
published: 2020-03-30
venue: CVPR 2020
field: vision/classification
fields: [vision/detection, vision/segmentation]
tags: [cnn, convolution, design-space, group-convolution, residual, squeeze-and-excitation, batch-normalization]
parameters:
  RegNetX-400MF: 5.2M
  RegNetY-400MF: 4.3M
  RegNetY-1.6GF: 11.2M
  RegNetY-8.0GF: 39.2M
  RegNetY-32GF: 145.0M
compute:
  RegNetX-400MF: 0.4 GFLOPs @ 224²
  RegNetY-400MF: 0.4 GFLOPs @ 224²
  RegNetY-1.6GF: 1.6 GFLOPs @ 224²
  RegNetY-8.0GF: 8.0 GFLOPs @ 224²
  RegNetY-32GF: 32.3 GFLOPs @ 224²
license: MIT
sinnd: faithful
---

# RegNet

A family of residual networks whose stage widths and depths follow a simple quantized linear
rule, found by designing a design space rather than a single network. Under comparable training
and FLOPs, RegNets outperform [EfficientNet](efficientnet.md) while being up to 5x faster on GPUs.

## Purpose and applications

Built to find general design principles of networks, as an alternative to manual design and to
neural architecture search, which finds single models. RegNets serve as fast GPU classifiers and
backbones, from the mobile regime (600 MFLOPs, where they compete with hand-designed and searched
mobile networks) to 32 GFLOPs.

## Key innovations

- **Design space design**: populations of models sampled from a design space are trained briefly,
  and their error distributions (EDFs) guide step-by-step constraints. The paper narrows the free
  AnyNet space (four stages of blocks with free widths, depths, bottleneck ratios and groups) to
  RegNet.
- **Quantized linear widths**: block widths follow `u_j = w0 + wa · j` for `0 ≤ j < d`, quantized
  to powers of `wm`: `w_j = w0 · wm^round(s_j)`. Blocks of equal width form a stage. A RegNet is
  fully given by `d`, `w0`, `wa`, `wm`, the bottleneck ratio `b` and the group width `g`.
- **Empirical findings**: good models have about 20 blocks, a bottleneck ratio `b = 1` (no
  bottleneck), a width multiplier `wm` of about 2.5 and group width `g > 1`. The inverted
  bottleneck degrades results, and depthwise convolutions are even worse.
- **RegNetY**: RegNetX plus a squeeze-and-excitation step after the group convolution, with a
  reduction ratio of 1/4 of the block input width.

## Architecture

RegNetY-400MF has a stem of one 3x3 convolution with stride 2 and 32 channels, four stages of
1, 3, 6 and 6 blocks with 48, 104, 208 and 440 channels, and a head of global average pooling and a
linear classifier. Each stage begins with a block of stride 2. A block (the Y block) applies a 1x1
convolution, a 3x3 group convolution with group width 8, squeeze-and-excitation and a 1x1
convolution, each convolution with batch normalization and all but the last with ReLU. Its output
is added to the shortcut, a 1x1 convolution with stride when the shape changes, before the final
ReLU. Reference variant: RegNetY-400MF (`d = 16`, `w0 = 48`, `wa = 27.89`, `wm = 2.09`, `g = 8`).

| Stage | Operation | Output shape |
|---|---|---|
| Input | RGB image | `[N, 3, 224, 224]` |
| Stem | conv 3x3/2, 32 | `[N, 32, 112, 112]` |
| Stage 1 | 1 Y block, 48 channels | `[N, 48, 56, 56]` |
| Stage 2 | 3 Y blocks, 104 channels | `[N, 104, 28, 28]` |
| Stage 3 | 6 Y blocks, 208 channels | `[N, 208, 14, 14]` |
| Stage 4 | 6 Y blocks, 440 channels | `[N, 440, 7, 7]` |
| Head | global average pooling | `[N, 440]` |
| Output | linear | `[N, classes]` |

## Features

- 224x224 RGB input in training, evaluated at 256x256 in pycls.
- RegNetX and RegNetY models from 200MF to 32GF in the pycls model zoo; torchvision ships
  `regnet_x_*` and `regnet_y_*` (up to `regnet_y_128gf` with SWAG weights), also timm.
- Only standard and group convolutions, squeeze-and-excitation and pooling. The paper tracks
  activations (the size of all convolution outputs), which drive GPU runtime more than FLOPs.

## Compute and data

- **Training data:** ImageNet-1K (1.28 million images).
- **Training cost:** design space exploration trains 500 sampled models in the 360-400 MFLOPs
  regime for 10 epochs each (SGD, momentum 0.9, batch 128 on 1 GPU, cosine schedule, learning
  rate 0.05, weight decay 5e-5). Final models train for 100 epochs with SGD, momentum 0.9,
  half-period cosine schedule, reference learning rate 0.1 scaled by batch size / 128, weight
  decay 5e-5 and 5 warm-up epochs on 8 V100 GPUs.
- **Results:** ImageNet top-1 error (pycls model zoo): RegNetX-400MF 27.4%, RegNetY-400MF 25.9%,
  RegNetY-1.6GF 22.1%, RegNetY-8.0GF 20.1%, RegNetY-32GF 19.1%; EfficientNet-B0 24.9% under the
  same training. torchvision's RegNetY-400MF reaches 74.046% top-1, 75.804% with its newer
  recipe.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| RegNetX | 2020 | Same design space without squeeze-and-excitation (X block) | — |
| RegNetX/Y 200MF-32GF | 2020 | Other `d`, `w0`, `wa`, `wm`, `g` for each FLOPs regime | — |
| AnyNetX | 2020 | Unconstrained widths, depths, bottleneck ratios and groups per stage; the starting design space | [ResNeXt](resnext.md) |

## Lineage

- **Predecessors:** [ResNet](resnet.md), [ResNeXt](resnext.md) (X block, group convolutions),
  [SENet](senet.md) (Y block), [EfficientNet](efficientnet.md) and neural architecture search
  (compared against).
- **Successors:** [ConvNeXt](convnext.md) (modernized ResNet design), [RepVGG](repvgg.md)
  (GPU-speed-oriented design).

## Strengths and weaknesses

### Strengths

- Fast on GPUs: up to 5x faster than EfficientNet at comparable FLOPs and accuracy.
- Simple and regular: a whole model follows from six numbers.
- The design-space method yields findings that hold across FLOPs regimes.

### Weaknesses

- No single scaling rule: each FLOPs regime has its own `d`, `w0`, `wa`, `wm` and `g`.
- The findings rest on short 10-epoch trainings of sampled models and a plain 100-epoch recipe;
  they need not hold for other recipes or tasks.
- Large RegNetY models grow in parameters quickly (145M for RegNetY-32GF).

## SiNND

```sinnd
import std.nn

layer SqueezeExcitation(x: [N, C, H, W]; hidden: int) -> (y: [N, C, H, W]) {
    """Squeeze-and-excitation with a ReLU bottleneck of `hidden` units and a sigmoid gate."""
    gate = Sigmoid(Linear(ReLU(Linear(GlobalAvgPool(x), out=hidden)), out=C))
    y = x .* Reshape(gate, [N, C, 1, 1])
}

layer YBlock(x: [N, C, H, W]; width: int, group_width: int, stride: int = 1)
    -> (y: [N, width, Ho, Wo]) {
    """
    RegNetY block: residual bottleneck with bottleneck ratio 1, group convolution and SE whose
    width is 1/4 of the block input width.
    """
    let Ho = cdiv(H, stride)
    let Wo = cdiv(W, stride)
    h = ReLU(BatchNorm(Conv(x, out=width, kernel=1, use_bias=false)))
    h = ReLU(BatchNorm(Conv(h; out=width, kernel=3, stride, pad=:same,
                            groups=width / group_width, use_bias=false)))
    h = SqueezeExcitation(h, hidden=C / 4)
    h = BatchNorm(Conv(h, out=width, kernel=1, use_bias=false))
    skip = x
    if stride != 1 || width != C {
        @label("projection")
        skip = BatchNorm(Conv(x; out=width, kernel=1, stride, use_bias=false))
    }
    y = ReLU(h + skip)
}

model RegNet(img: [N, 3, 224, 224]; widths: (int...) = (48, 104, 208, 440),
             depths: (int...) = (1, 3, 6, 6), group_width: int = 8, classes: int = 1000)
    -> (logits: [N, classes]) {
    """RegNetY-400MF (d = 16, w0 = 48, wa = 27.89, wm = 2.09, g = 8): stage widths and depths."""
    x = ReLU(BatchNorm(Conv(img, out=32, kernel=3, stride=2, pad=:same, use_bias=false)))
    for (width, depth) in zip(widths, depths) {
        group "Stage" {
            for i in 0:depth {
                x = YBlock(x; width, group_width, stride=ifelse(i == 0, 2, 1))
            }
        }
    }
    x = GlobalAvgPool(x)                                              # [N, 440]
    logits = Linear(x, out=classes)
}
```

- **Fidelity:** faithful: RegNetY-400MF with 4,344,144 parameters, as in torchvision (pycls
  reports 4.3M). The stage widths and depths are written out from the quantized linear rule; the
  SE width is 1/4 of the block input width (8, 12, 26, 52, 110). The fully connected layers of the
  SE step are `Linear` layers; the reference writes them as 1x1 convolutions with bias, which is
  equivalent.
- **Std ops:** `Conv` (grouped with `groups`), `BatchNorm`, `ReLU`, `Sigmoid`,
  `GlobalAvgPool`, `Linear`, `Reshape`.
- **Local layers:** `SqueezeExcitation`, `YBlock`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Ilija Radosavovic, Raj Prateek Kosaraju, Ross Girshick, Kaiming He, Piotr Dollár,
  "Designing network design spaces", CVPR 2020. <https://arxiv.org/abs/2003.13678>
- **Code:** pycls <https://github.com/facebookresearch/pycls>
- **Reference implementation:** torchvision `regnet_y_400mf`
  <https://github.com/pytorch/vision/blob/main/torchvision/models/regnet.py>
