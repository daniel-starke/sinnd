---
name: ConvNeXt
aliases: [ConvNeXt-T, ConvNeXt-B, ConvNeXt V2]
authors: [Zhuang Liu, Hanzi Mao, Chao-Yuan Wu, Christoph Feichtenhofer, Trevor Darrell, et al.]
organization: [Facebook AI Research, UC Berkeley]
published: 2022-01-10
venue: CVPR 2022
field: vision/classification
fields: [vision/detection, vision/segmentation]
tags: [cnn, depthwise-convolution, inverted-bottleneck, layer-norm, layer-scale, patchify-stem, backbone]
parameters:
  ConvNeXt-T: 29M
  ConvNeXt-S: 50M
  ConvNeXt-B: 89M
  ConvNeXt-L: 198M
  ConvNeXt-XL: 350M
compute:
  ConvNeXt-T: 4.5 GFLOPs @ 224²
  ConvNeXt-B: 15.4 GFLOPs @ 224²
  ConvNeXt-XL: 179.0 GFLOPs @ 384²
license: MIT
sinnd: faithful
---

# ConvNeXt

A pure convolutional network built by "modernizing" ResNet-50 step by step toward the design of
the Swin Transformer: patchify stem, Swin's stage ratio, depthwise 7x7 convolutions in inverted
bottlenecks, GELU, LayerNorm and separate downsampling layers. Without any attention it matched or
beat Swin at the same cost on ImageNet, COCO and ADE20K, reaching 87.8% top-1 with ImageNet-22K
pre-training, and showed that much of the vision transformers' lead came from design and training
choices rather than from attention itself.

## Purpose and applications

The paper asks how far a standard ConvNet gets when it adopts the macro and micro design and the
training recipe of hierarchical vision transformers. The result is a general backbone with the
simplicity of a ConvNet (no shifted windows, no relative position bias, sliding-window friendly
for any resolution): image classification, detection (Mask R-CNN, Cascade Mask R-CNN),
segmentation (UperNet), and as a drop-in replacement for ResNet or Swin backbones.

## Key innovations

- **Modernization roadmap**: a controlled sequence of changes from ResNet-50 (78.8% with the new
  training recipe) to ConvNeXt-T (82.0%), each measured at roughly constant FLOPs: stage ratio
  (3, 3, 9, 3), 4x4 patchify stem, depthwise convolution with width 96, inverted bottleneck,
  depthwise convolution moved up, 7x7 kernel, GELU, one activation and one normalization per
  block, LayerNorm instead of BatchNorm, separate 2x2 downsampling layers.
- **ConvNeXt block**: depthwise 7x7 convolution, LayerNorm, pointwise expansion to `4C`, GELU,
  pointwise projection back to `C`, layer scale and identity shortcut; the order of a Transformer
  block with the depthwise convolution in place of self-attention.
- **Normalized downsampling**: a LayerNorm before each 2x2 stride-2 convolution (and after the
  stem and the global pooling); without it training with separate downsampling diverged.

## Architecture

A 4x4 stride-4 convolution with LayerNorm (the patchify stem) maps the image to `C` channels.
Four stages of ConvNeXt blocks follow at strides 4, 8, 16 and 32; stages 2 to 4 start with a
LayerNorm and a 2x2 stride-2 convolution that doubles the channels. Global average pooling, a
LayerNorm and a linear classifier end the network. LayerNorm normalizes over channels only (the
reference implementation permutes to channels-last around it), with `eps = 1e-6`. Layer scale is a
learned per-channel factor (initial value `1e-6`) on the residual branch. Reference variant:
ConvNeXt-T, `C = (96, 192, 384, 768)`, blocks `(3, 3, 9, 3)`.

| Stage | Operation | Output shape |
|---|---|---|
| Input | RGB image | `[N, 3, 224, 224]` |
| Stem | conv 4x4/4, 96, LayerNorm | `[N, 96, 56, 56]` |
| Stage 1 | 3 ConvNeXt blocks | `[N, 96, 56, 56]` |
| Stage 2 | LayerNorm, conv 2x2/2, 3 blocks | `[N, 192, 28, 28]` |
| Stage 3 | LayerNorm, conv 2x2/2, 9 blocks | `[N, 384, 14, 14]` |
| Stage 4 | LayerNorm, conv 2x2/2, 3 blocks | `[N, 768, 7, 7]` |
| Head | global average pooling, LayerNorm | `[N, 768]` |
| Output | linear | `[N, classes]` |

## Features

- RGB input at 224x224 or 384x384; fully convolutional, any input size divisible by 32; feature
  maps at strides 4, 8, 16 and 32 for FPN and UperNet heads.
- No attention, so no quadratic cost and no window-size constraints; plain convolutions,
  LayerNorm and linear layers that every runtime supports.
- Isotropic ConvNeXt (no downsampling, 14x14 maps, like ViT) reaches ViT-like accuracy.
- Code and ImageNet-1K and ImageNet-22K checkpoints (T, S, B, L, XL) in the official repository;
  torchvision (`convnext_tiny`, `convnext_small`, `convnext_base`, `convnext_large`) and timm.

## Compute and data

- **Training data:** ImageNet-1K (1.2M images); ImageNet-22K (21,841 classes, 14M images) for
  pre-training, then 30 epochs of fine-tuning on ImageNet-1K.
- **Training cost:** ImageNet-1K: AdamW for 300 epochs, batch 4096, learning rate 4e-3 with 20
  warm-up epochs and cosine decay, weight decay 0.05, Mixup, CutMix, RandAugment, Random Erasing,
  stochastic depth (0.1 for T), label smoothing 0.1, layer scale `1e-6`, EMA. ImageNet-22K: 90
  epochs with 5 warm-up epochs, no EMA.
- **Results:** ImageNet-1K top-1 at 224: ConvNeXt-T 82.1% (Swin-T 81.3%, 774.7 vs. 757.9 images/s
  on a V100), ConvNeXt-S 83.1%, ConvNeXt-B 83.8%, ConvNeXt-L 84.3%; with ImageNet-22K
  pre-training ConvNeXt-XL 87.8% at 384. COCO with Cascade Mask R-CNN: ConvNeXt-T 50.4 box AP and
  43.7 mask AP, ConvNeXt-XL (22K) 55.2 and 47.7. ADE20K with UperNet: ConvNeXt-XL (22K) 54.0 mIoU.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| ConvNeXt-T, S, B, L, XL | 2022 | `C` = 96, 96, 128, 192, 256 in stage 1; blocks `(3, 3, 9, 3)` for T, `(3, 3, 27, 3)` for the others | — |
| Isotropic ConvNeXt | 2022 | Patchify stem 16x16, no downsampling, 18 to 36 blocks at one width (ViT-style) | — |
| ConvNeXt V2 | 2023 | Global Response Normalization (GRN) after the GELU, layer scale removed; fully convolutional masked autoencoder (FCMAE) pre-training with sparse convolutions; Atto (3.7M, 76.7%) to Huge (659M, 88.9% at 512) | — |

## Lineage

- **Predecessors:** [ResNet](resnet.md) (starting point), [ResNeXt](resnext.md) (grouped
  convolution, width), [MobileNet](mobilenet.md) (inverted bottleneck, depthwise convolution),
  [Swin Transformer](swin-transformer.md) (stage ratio, stem, block layout), [DeiT](deit.md)
  (training recipe), layer scale of CaiT.
- **Successors:** ConvNeXt V2 (GRN, FCMAE pre-training).

## Strengths and weaknesses

### Strengths

- Simple: standard convolutions, LayerNorm and linear layers, no attention masks or position
  biases; easy to export, quantize and run at any resolution.
- Matches or beats Swin at equal FLOPs on classification, detection and segmentation, with
  higher throughput and lower training memory.
- Scales from ImageNet-1K to ImageNet-22K pre-training like hierarchical transformers.

### Weaknesses

- Local receptive field per layer; no input-dependent global mixing as in attention. The paper
  itself names multi-modal tasks, where cross-attention fits better, as a limit.
- Without ConvNeXt V2's GRN, masked image pre-training brings little gain (feature collapse
  between channels, reported in the V2 paper).

## SiNND

```sinnd
import std.nn

layer ConvNeXtBlock(x: [N, C, H, W]) -> (y: [N, C, H, W]) {
    """d7x7 conv, LN, 1x1 conv to 4C, GELU, 1x1 conv back to C, layer scale (Fig. 4)."""
    param gamma: [C, 1, 1]
    "Layer scale, initialized to 1e-6."
    h = Rearrange(Conv(x, out=C, kernel=7, pad=:same, groups=C), [N, C, H, W], [N, H, W, C])
    h = MLP(LayerNorm(h, eps=1e-6), hidden=4C)                         # pointwise convs as Linear
    y = x + gamma .* Rearrange(h, [N, H, W, C], [N, C, H, W])
}

model ConvNeXt(img: [N, 3, 224, 224]; classes: int = 1000) -> (logits: [N, classes]) {
    """ConvNeXt-T: C = (96, 192, 384, 768), B = (3, 3, 9, 3)."""
    let stages = ((3, 96), (3, 192), (9, 384), (3, 768))
    x = LayerNorm(Conv(img, out=96, kernel=4, stride=4), axis=1, eps=1e-6)   # patchify stem
    for (depth, width) in stages {
        group "Stage" {
            if width != 96 {
                x = Conv(LayerNorm(x, axis=1, eps=1e-6), out=width, kernel=2, stride=2)
            }
            for i in 0:depth {
                x = ConvNeXtBlock(x)
            }
        }
    }
    logits = Linear(LayerNorm(GlobalAvgPool(x), eps=1e-6), out=classes)    # x: [N, 768, 7, 7]
}
```

- **Fidelity:** faithful: ConvNeXt-T as torchvision `convnext_tiny` (28,589,128 parameters).
  Stochastic depth is left out (inactive at inference).
- **Std ops:** `Conv` (depthwise with `groups=C`), `LayerNorm`, `MLP` (GELU), `Linear`,
  `GlobalAvgPool`, `Rearrange`.
- **Local layers:** `ConvNeXtBlock`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Zhuang Liu, Hanzi Mao, Chao-Yuan Wu, Christoph Feichtenhofer, Trevor Darrell, Saining
  Xie, "A ConvNet for the 2020s", CVPR 2022. <https://arxiv.org/abs/2201.03545>
- **Code:** <https://github.com/facebookresearch/ConvNeXt>
- **Reference implementation:** torchvision `convnext_tiny`
  <https://github.com/pytorch/vision/blob/main/torchvision/models/convnext.py>
- **Further reading:** Sanghyun Woo, Shoubhik Debnath, Ronghang Hu, Xinlei Chen, Zhuang Liu, In
  So Kweon, Saining Xie, "ConvNeXt V2: co-designing and scaling ConvNets with masked
  autoencoders", CVPR 2023, <https://arxiv.org/abs/2301.00808>
