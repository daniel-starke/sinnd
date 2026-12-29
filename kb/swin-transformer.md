---
name: Swin Transformer
aliases: [Swin, Swin-T, Swin-B, Swin Transformer V2]
authors: [Ze Liu, Yutong Lin, Yue Cao, Han Hu, Yixuan Wei, et al.]
organization: [Microsoft Research Asia]
published: 2021-03-25
venue: ICCV 2021
field: vision/classification
fields: [vision/detection, vision/segmentation, vision/restoration, vision/video]
tags: [transformer, attention, shifted-window-attention, hierarchical, relative-position-bias, patch-merging, backbone]
parameters:
  Swin-T: 29M
  Swin-B: 88M
  Swin-L: 197M
compute:
  Swin-T: 4.5 GFLOPs @ 224²
  Swin-B: 15.4 GFLOPs @ 224²
  Swin-L: 103.9 GFLOPs @ 384²
license: MIT
sinnd: faithful
---

# Swin Transformer

A hierarchical vision transformer that computes self-attention inside non-overlapping local
windows and shifts the window grid between consecutive layers, so information crosses window
borders while the cost stays linear in the image size. Its four stages of shrinking resolution
give feature pyramids like a CNN, which made it a general backbone: it set the state of the art
on COCO detection and ADE20K segmentation at release and received the ICCV 2021 Marr Prize.

## Purpose and applications

ViT has one low-resolution feature map and attention cost quadratic in the number of tokens,
which does not suit dense prediction on large images. Swin was built as a general-purpose
backbone for classification, detection and segmentation: windows bound the cost, patch merging
builds a hierarchy usable by FPN or U-Net style heads. The paper evaluates it in Mask R-CNN,
Cascade Mask R-CNN and HTC++ detectors and UperNet segmentation; later work uses it for image
restoration and video.

## Key innovations

- **Window-based self-attention (W-MSA)**: attention within `M x M` windows (`M = 7`) costs
  `4hwC² + 2M²hwC` instead of `4hwC² + 2(hw)²C` for global attention, linear in the number of
  patches `hw`.
- **Shifted windows (SW-MSA)**: every second block displaces the window grid by `⌊M/2⌋` patches,
  connecting neighboring windows of the previous layer. A cyclic shift toward the top left plus an
  attention mask (`-100` between sub-windows) keeps the number of windows unchanged instead of
  padding extra windows.
- **Hierarchical feature maps**: patch merging concatenates each 2x2 group of tokens (`4C`) and
  projects to `2C`, halving the resolution per stage (strides 4, 8, 16, 32 like ResNet).
- **Relative position bias**: a learned bias `B` from a `(2M - 1)²` table per head is added to
  the attention logits, `SoftMax(QKᵀ/√d + B)V`; absolute position embeddings are dropped (adding
  them lowered accuracy slightly).

## Architecture

A 4x4 patch embedding (a convolution with kernel and stride 4) maps the image to `C`-dimensional
tokens, followed by LayerNorm. Four stages follow; stages 2 to 4 start with patch merging. Each
stage stacks pairs of Swin blocks: LayerNorm, W-MSA (or SW-MSA in the second block of a pair) and
a residual connection, then LayerNorm, an MLP with GELU of width `4C` and a residual connection.
The query dimension per head is 32. A final LayerNorm, global average pooling over the tokens and
a linear classifier end the network. When a stage's map is not larger than a window (7x7 in
stage 4 at 224x224) the window covers the whole map and is not shifted. Reference variant:
Swin-T (`C = 96`, layers `{2, 2, 6, 2}`, heads `{3, 6, 12, 24}`) at 224x224.

| Stage | Operation | Output shape |
|---|---|---|
| Input | RGB image | `[N, 3, 224, 224]` |
| Patch embedding | conv 4x4/4, 96, LayerNorm | `[N, 3136, 96]` (56x56) |
| Stage 1 | 2 Swin blocks, 3 heads | `[N, 3136, 96]` |
| Stage 2 | patch merging, 2 blocks, 6 heads | `[N, 784, 192]` (28x28) |
| Stage 3 | patch merging, 6 blocks, 12 heads | `[N, 196, 384]` (14x14) |
| Stage 4 | patch merging, 2 blocks, 24 heads | `[N, 49, 768]` (7x7) |
| Head | LayerNorm, average over tokens | `[N, 768]` |
| Output | linear | `[N, classes]` |

## Features

- RGB input at 224x224 or 384x384; feature maps at strides 4, 8, 16 and 32 for dense prediction
  heads.
- The relative position bias table can be resized by bi-cubic interpolation to fine-tune with
  another window size.
- Code and pre-trained models (ImageNet-1K, ImageNet-22K) in the official repository;
  torchvision (`swin_t`, `swin_s`, `swin_b`, `swin_v2_t`, `swin_v2_s`, `swin_v2_b`).

## Compute and data

- **Training data:** ImageNet-1K (1.28M images) or ImageNet-22K (14.2M images, 22K classes) for
  pre-training; COCO for detection, ADE20K for segmentation.
- **Training cost:** ImageNet-1K: AdamW for 300 epochs, batch 1024, learning rate 0.001 with
  cosine decay and 20 warm-up epochs, weight decay 0.05, the DeiT augmentations without repeated
  augmentation and EMA. ImageNet-22K: 90 epochs, batch 4096, then 30 epochs of fine-tuning on
  ImageNet-1K.
- **Results:** ImageNet-1K top-1: Swin-T 81.3% (29M parameters, 4.5G FLOPs, 755 images/s on a
  V100), Swin-S 83.0%, Swin-B 83.5% (84.5% at 384); with ImageNet-22K pre-training Swin-B 86.4%
  and Swin-L 87.3% at 384. COCO test-dev 58.7 box AP and 51.1 mask AP; ADE20K val 53.5 mIoU.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Swin-T, S, B, L | 2021 | `C` = 96, 96, 128, 192; layers `{2, 2, 6, 2}` for T, `{2, 2, 18, 2}` for the others | — |
| Swin Transformer V2 | 2021 | Residual post-norm with cosine attention, log-spaced continuous position bias, SimMIM pre-training; up to 3B parameters and 1,536x1,536 images | — |
| SwinIR | 2021 | Swin blocks for image restoration | [SwinIR](swinir.md) |

## Lineage

- **Predecessors:** [Vision Transformer](vision-transformer.md), [DeiT](deit.md) (training
  recipe), [ResNet](resnet.md) (hierarchical stages), relative position biases in attention.
- **Successors:** Swin Transformer V2, [SwinIR](swinir.md), [ConvNeXt](convnext.md),
  [Mask2Former](mask2former.md).

## Strengths and weaknesses

### Strengths

- Cost linear in image size; works at high resolution for detection and segmentation.
- Multi-scale features plug into FPN and UperNet heads like CNN backbones.
- Strong accuracy from ImageNet-1K training alone; higher accuracy than DeiT at similar
  complexity.

### Weaknesses

- Window partition, cyclic shift and masks make the implementation and export more involved
  than plain ViT (many reshapes and transposes).
- The feature map must be divisible by the window size; the reference pads it otherwise.
- Local attention limits the receptive field per layer; global context grows only through
  shifting, depth and merging.

## SiNND

```sinnd
import std.nn

layer WindowAttention(x: [N, G, T, D], index: [T, T], mask = nothing; heads: int, window: int)
    -> (y: [N, G, T, D]) {
    """
    Multi-head self-attention inside each of the `G` windows of `T` tokens with a relative
    position bias: `SoftMax(Q K' / √d + B) V` (Eq. 4); `mask` separates the shifted sub-windows.
    """
    let d = D / heads
    param table: [(2window - 1)^2, heads]
    "Relative position bias table B̂, indexed by the relative position of two tokens."
    qkv = Rearrange(Linear(x, out=3D), [N, G, T, (K, heads, d)], [K, N, G, heads, T, d])
    scores = qkv[0] * (1 / sqrt(d)) * qkv[1]' .+ Rearrange(Gather(table, index), [T, Tk, heads],
                                                           [heads, T, Tk])
    if !isnothing(mask) {
        scores = scores .+ Unsqueeze(mask, axis=1)                     # [G, 1, T, T]
    }
    a = Softmax(scores) * qkv[2]                                       # [N, G, heads, T, d]
    y = Linear(Rearrange(a, [N, G, heads, T, d], [N, G, T, (heads, d)]), out=D)
}

layer CyclicShift(x: [N, H, W, C]; shift: int) -> (y: [N, H, W, C]) {
    """Rolls the map by `shift` along height and width, like `torch.roll`."""
    let k = ifelse(shift < 0, -shift, H - shift)
    y = Concat(x[:, k:end], x[:, 0:k], axis=1)
    y = Concat(y[:, :, k:end], y[:, :, 0:k], axis=2)
}

layer SwinBlock(x: [N, L, C], index: [T, T]; size: int, heads: int, window: int = 7,
                shift: int = 0)
    -> (y: [N, L, C]) {
    """W-MSA (`shift` 0) or SW-MSA block on a `size` x `size` map, then the MLP (Eq. 3)."""
    let (M1, M2) = (window, window)
    h = Reshape(LayerNorm(x), [N, size, size, C])
    if shift > 0 {
        h = CyclicShift(h, shift=-shift)
    }
    windows = Rearrange(h, [N, (Gh, M1), (Gw, M2), C], [N, (Gh, Gw), (M1, M2), C])
    if shift > 0 {
        # regions of the shifted map: windows that wrap around attend only within a region
        let ids = for i in 0:size {
            yield ifelse(i < size - window, 0, ifelse(i < size - shift, 1, 2))
        }
        region = Unsqueeze(const(ids), axis=1) * 3 .+ Unsqueeze(const(ids), axis=0)
        region = Rearrange(region, [(Gh, M1), (Gw, M2)], [(Gh, Gw), (M1, M2)])
        mask = Where(Equal(Unsqueeze(region, axis=2), Unsqueeze(region, axis=1)), 0.0, -100.0)
        a = WindowAttention(windows, index, mask; heads, window)
    } else {
        a = WindowAttention(windows, index; heads, window)
    }
    a = Rearrange(a, [N, (Gh, Gw), (M1, M2), C], [N, (Gh, M1), (Gw, M2), C])
    if shift > 0 {
        a = CyclicShift(a; shift)
    }
    x = x + Reshape(a, [N, L, C])
    y = x + MLP(LayerNorm(x), hidden=4C)
}

layer PatchMerging(x: [N, L, C]; size: int) -> (y: [N, L / 4, 2C]) {
    """Concatenates each 2x2 group of neighboring tokens and projects 4C to 2C."""
    h = Reshape(x, [N, size, size, C])
    h = Concat(h[:, 0:2:end, 0:2:end], h[:, 1:2:end, 0:2:end], h[:, 0:2:end, 1:2:end],
               h[:, 1:2:end, 1:2:end], axis=3)
    y = Linear(LayerNorm(Reshape(h, [N, L / 4, 4C])), out=2C, use_bias=false)
}

model SwinTransformer(img: [N, 3, 224, 224]; classes: int = 1000, window: int = 7)
    -> (logits: [N, classes]) {
    """Swin-T: C = 96, layers {2, 2, 6, 2}, heads {3, 6, 12, 24}, window M = 7."""
    let stages = ((2, 3, 56), (2, 6, 28), (6, 12, 14), (2, 24, 7))
    # relative position of token i to token j inside a window, as an index into the bias table
    let index = for i in 0:window^2 {
        let row = for j in 0:window^2 {
            let dy = i ÷ window - j ÷ window + window - 1
            let dx = i % window - j % window + window - 1
            yield dy * (2window - 1) + dx
        }
        yield row
    }
    relative = const(index)                                            # [49, 49]
    x = LayerNorm(PatchEmbed(img, dim=96, patch=4))                    # [N, 3136, 96]
    for (depth, heads, size) in stages {
        group "Stage" {
            if size != 56 {
                x = PatchMerging(x, size=2size)
            }
            for i in 0:depth {
                # the last stage is one window, so it never shifts
                x = SwinBlock(x, relative; size, heads, window,
                              shift=ifelse(i % 2 == 1 && size > window, window ÷ 2, 0))
            }
        }
    }
    logits = Linear(Mean(LayerNorm(x), axes=(1,)), out=classes)        # x: [N, 49, 768]
}
```

- **Fidelity:** faithful: Swin-T as in the official `swin_transformer.py`, 28,288,354
  parameters as torchvision `swin_t`; with the same weights the ONNX export matches torchvision's
  output (max difference 8e-7). The relative position index is computed statically; the shift
  mask is built in the graph from the region ids of the shifted map. Stochastic depth is left out.
  The block is longer than usual because window partition, cyclic shift and mask are spelled out.
- **Std ops:** `PatchEmbed`, `LayerNorm`, `Linear`, `MLP` (GELU), `Softmax`, `Gather`, `Concat`,
  `Reshape`, `Rearrange`, `Unsqueeze`, `Where`, `Equal`, `Mean`, `const`.
- **Local layers:** `WindowAttention`, `CyclicShift`, `SwinBlock`, `PatchMerging`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Ze Liu, Yutong Lin, Yue Cao, Han Hu, Yixuan Wei, Zheng Zhang, Stephen Lin, Baining
  Guo, "Swin Transformer: hierarchical vision transformer using shifted windows", ICCV 2021.
  <https://arxiv.org/abs/2103.14030>
- **Code:** <https://github.com/microsoft/Swin-Transformer>
- **Reference implementation:** torchvision `swin_t`
  <https://github.com/pytorch/vision/blob/main/torchvision/models/swin_transformer.py>
- **Further reading:** Ze Liu, Han Hu, Yutong Lin, Zhuliang Yao, Zhenda Xie et al., "Swin
  Transformer V2: scaling up capacity and resolution", 2021, <https://arxiv.org/abs/2111.09883>
