---
name: RepVGG
aliases: [RepVGG-A0, RepVGG-B]
authors: [Xiaohan Ding, Xiangyu Zhang, Ningning Ma, Jungong Han, Guiguang Ding, et al.]
organization: [Tsinghua University, MEGVII Technology, Hong Kong University of Science and Technology, Aberystwyth University]
published: 2021-01-11
venue: CVPR 2021
field: vision/classification
fields: [vision/segmentation]
tags: [cnn, convolution, structural-reparameterization, plain-network, batch-normalization, relu]
parameters:
  RepVGG-A0: 8.30M
  RepVGG-A2: 25.49M
  RepVGG-B3: 110.96M
compute:
  RepVGG-A0: 1.4 GMACs @ 224²
  RepVGG-B3: 26.2 GMACs @ 224²
license: MIT
sinnd: faithful
---

# RepVGG

A VGG-style convolutional network whose inference body is only a stack of 3x3 convolutions and
ReLUs. During training every layer has extra 1x1 and identity branches, which structural
re-parameterization folds into a single 3x3 kernel afterwards. It was the first plain model the
authors know of to pass 80% ImageNet top-1, at a better accuracy-speed trade-off on GPUs than
ResNets.

## Purpose and applications

Built for fast inference on GPUs and specialized chips. Multi-branch designs (ResNet,
Inception), depthwise convolutions and channel shuffles have few FLOPs but high memory access
cost and low parallelism, so they run slower than their FLOPs suggest. RepVGG keeps one operator
type, the 3x3 convolution with Winograd support in cuDNN and MKL, without giving up the
trainability of residual networks. It is used as a fast classification backbone, in
semantic segmentation (PSPNet on Cityscapes in the paper) and as a template for re-parameterized
blocks in later detectors.

## Key innovations

- **Structural re-parameterization**: a training-time architecture is converted into a
  different inference-time architecture by transforming its parameters. Each BN is fused into
  its convolution (`W' = γ/σ · W`, `b' = β - μγ/σ`); the identity becomes a 1x1 convolution with
  an identity kernel, and the 1x1 kernels are zero-padded into the center of the 3x3 kernel; the
  three kernels and biases are summed.
- **Training-only multi-branch block**: `y = ReLU(BN(x * W3) + BN(x * W1) + BN(x))`, the
  identity branch only when shape is kept. With `n` blocks the model is an implicit ensemble of
  `3^n` paths during training (ResNet: `2^n`) and a plain stack at inference.
- **Plain design without search**: five stages of 3x3 layers (1, 2, 4, 14, 1 for RepVGG-A),
  stride-2 downsampling in the first layer of each stage, widths `[64a, 128a, 256a, 512b]` set by
  two multipliers, no pooling in the body.

## Architecture

Every layer is a RepVGG block: a 3x3 convolution with BN, a 1x1 convolution with BN (same
stride, padding 0) and, when input and output shapes agree, a BN of the input; the three are
added and passed through ReLU. The first layer of every stage has stride 2. The head is global
average pooling and a linear classifier. Reference variant: RepVGG-A0 (`a = 0.75`, `b = 2.5`;
stage 1 has `min(64, 64a) = 48` channels).

| Stage | Operation | Output shape |
|---|---|---|
| Input | RGB image | `[N, 3, 224, 224]` |
| Stage 1 | 1 block, 48, stride 2 | `[N, 48, 112, 112]` |
| Stage 2 | 2 blocks, 48, stride 2 | `[N, 48, 56, 56]` |
| Stage 3 | 4 blocks, 96, stride 2 | `[N, 96, 28, 28]` |
| Stage 4 | 14 blocks, 192, stride 2 | `[N, 192, 14, 14]` |
| Stage 5 | 1 block, 1280, stride 2 | `[N, 1280, 7, 7]` |
| Head | global average pooling | `[N, 1280]` |
| Output | linear | `[N, classes]` |

## Features

- RGB input at 224x224; the converted model is a single path of 3x3 convolutions with bias and
  ReLU, which saves memory (no branch outputs kept for an addition) and suits channel pruning.
- Optional groupwise 3x3 layers (`g2`, `g4` variants) on every second layer from the third on;
  the 1x1 branch uses the same groups.
- Code and trained models in the official PyTorch repository.

## Compute and data

- **Training data:** ImageNet-1K (1.28M images, 1,000 classes); Cityscapes for segmentation.
- **Training cost:** light and middle models: 120 epochs, batch 256 on 8 GPUs, SGD with
  momentum 0.9, learning rate 0.1 with cosine annealing, weight decay 1e-4, random crop and flip.
  Heavy models: 200 epochs with 5-epoch warm-up, label smoothing, mixup and AutoAugment.
- **Results:** ImageNet top-1 (120 epochs): RepVGG-A0 72.41% with 8.30M parameters and
  1.4B multiply-adds at 3,256 images/s on a 1080Ti (ResNet-18: 71.16% at 2,442 images/s);
  RepVGG-A2 76.48% with 25.49M parameters (ResNet-50: 76.31%). RepVGG-B3 (200 epochs) reaches
  80.52% with 110.96M parameters. Ablation on RepVGG-B0: 75.14% with both branches, 72.39% with
  neither.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| RepVGG-A0, A1, A2 | 2021 | Layers 1, 2, 4, 14, 1; `a` = 0.75, 1, 1.5, `b` = 2.5, 2.5, 2.75 | — |
| RepVGG-B0 to B3 | 2021 | Two more layers in stages 2, 3 and 4 (1, 4, 6, 16, 1), wider | — |
| RepVGG-B1g2, B1g4, ... | 2021 | Interleaved groupwise 3x3 layers with 2 or 4 groups | — |
| Inference form | 2021 | Each block converted into one 3x3 convolution with bias and ReLU | — |
| PSPNet with RepVGG | 2021 | Backbone for semantic segmentation, dilated 3x3 layers in the last stages | [PSPNet](pspnet.md) |

## Lineage

- **Predecessors:** [VGG](vgg.md) (plain stacks of 3x3 convolutions), [ResNet](resnet.md)
  (shortcut branches), DiracNet and asymmetric convolution blocks (kernel re-parameterization),
  [ShuffleNet](shufflenet.md) V2 (speed guidelines beyond FLOPs).
- **Successors:** [FastViT](fastvit.md) (RepMixer, structural re-parameterization in a hybrid
  transformer), [YOLO](yolo.md) v7 (RepConv without identity, planned re-parameterization).

## Strengths and weaknesses

### Strengths

- Fast on GPUs: one operator type, Winograd-friendly, high parallelism, low memory.
- Simple to implement, customize and prune; the conversion is exact algebra.
- Better accuracy-speed trade-off than ResNets of similar accuracy in the paper's tests.

### Weaknesses

- More parameters than mobile models (MobileNet, ShuffleNet); not aimed at low-power devices.
- Training-time and inference-time models differ; training behavior is not that of a plain
  network, and the conversion must be run before deployment.

## SiNND

```sinnd
import std.nn

layer RepVGGBlock(x: [N, C, H, W]; out: int, stride: int = 1) -> (y: [N, out, Ho, Wo]) {
    """
    Training-time block: 3x3 conv-BN, 1x1 conv-BN and (same shape only) a BN identity branch,
    summed, then ReLU. Re-parameterized into one 3x3 convolution with bias for inference.
    """
    let Ho = (H - 1) ÷ stride + 1
    let Wo = (W - 1) ÷ stride + 1
    dense = BatchNorm(Conv(x; out, kernel=3, stride, pad=:same, use_bias=false))
    pointwise = BatchNorm(Conv(x; out, kernel=1, stride, use_bias=false))
    y = dense + pointwise
    if stride == 1 && out == C {
        y = y + BatchNorm(x)
    }
    y = ReLU(y)
}

model RepVGG(img: [N, 3, 224, 224]; classes: int = 1000) -> (logits: [N, classes]) {
    """RepVGG-A0 (Table 2 and 3: a = 0.75, b = 2.5; 1, 2, 4, 14, 1 layers per stage)."""
    let stages = ((48, 1), (48, 2), (96, 4), (192, 14), (1280, 1))
    x = img
    for (channels, layers) in stages {
        group "Stage" {
            for i in 0:layers {
                x = RepVGGBlock(x, out=channels, stride=ifelse(i == 0, 2, 1))
            }
        }
    }
    logits = Linear(GlobalAvgPool(x), out=classes)                    # x: [N, 1280, 7, 7]
}
```

- **Fidelity:** faithful: RepVGG-A0 in its training-time form as in the official `repvgg.py`,
  9,108,968 parameters (BN statistics not counted). The converted inference form, one 3x3
  convolution with bias per block, has 8,309,384 parameters, the 8.30M of the paper; the
  conversion is a weight transformation and not shown.
- **Std ops:** `Conv`, `BatchNorm`, `ReLU`, `GlobalAvgPool`, `Linear`.
- **Local layers:** `RepVGGBlock`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Xiaohan Ding, Xiangyu Zhang, Ningning Ma, Jungong Han, Guiguang Ding, Jian Sun,
  "RepVGG: making VGG-style ConvNets great again", CVPR 2021. <https://arxiv.org/abs/2101.03697>
- **Code:** <https://github.com/DingXiaoH/RepVGG>
- **Reference implementation:** official `repvgg.py`
  <https://github.com/DingXiaoH/RepVGG/blob/main/repvgg.py>
