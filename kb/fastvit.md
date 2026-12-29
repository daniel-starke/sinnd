---
name: FastViT
aliases: [FastViT-SA12, FastViT-T8, FastViT-MA36]
authors: [Pavan Kumar Anasosalu Vasu, James Gabriel, Jeff Zhu, Oncel Tuzel, Anurag Ranjan]
organization: [Apple]
published: 2023-03-24
venue: ICCV 2023
field: vision/classification
fields: [vision/detection, vision/segmentation, multimodal]
tags: [hybrid, transformer, cnn, reparameterization, repmixer, mobileone, large-kernel, conditional-position-encoding, mobile, backbone]
parameters:
  FastViT-T8: 3.6M
  FastViT-S12: 8.8M
  FastViT-SA12: 10.9M
  FastViT-SA24: 20.6M
  FastViT-SA36: 30.4M
  FastViT-MA36: 42.7M
compute:
  FastViT-T8: 0.7 GFLOPs @ 256²
  FastViT-SA12: 1.9 GFLOPs @ 256²
  FastViT-MA36: 7.9 GFLOPs @ 256²
license: Apple sample code license
sinnd: faithful
---

# FastViT

A hybrid vision transformer for mobile latency: convolutional stages mix tokens with RepMixer, a
depthwise convolution with a skip connection that is folded into a single convolution at
inference, and only the last stage uses self-attention. Every convolution is trained in
over-parameterized MobileOne form (parallel branches) and reparameterized for deployment.
FastViT-MA36 reaches 83.9% ImageNet top-1 at 4.5 ms on an iPhone 12 Pro, and the family is the
basis of the FastViTHD encoder of FastVLM.

## Purpose and applications

Hybrid transformers such as CMT or LITv2 reach good accuracy per FLOP but are slow on phones,
because skip connections and normalization layers cost memory traffic. FastViT targets the
latency-accuracy trade-off on mobile (Core ML on iPhone) and desktop GPUs (TensorRT): it removes
skip connections at inference by structural reparameterization and replaces early attention by
cheap depthwise convolutions. Uses: image classification, COCO detection and instance
segmentation, ADE20K segmentation, 3D hand mesh regression, and image encoders of
vision-language models (FastVLM).

## Key innovations

- **RepMixer**: token mixing as `Y = DWConv(BN(X)) + X` (Eq. 2), reparameterized at inference
  into one depthwise convolution `Y = DWConv(X)` (Eq. 3), so the token mixer has no skip
  connection at run time.
- **Train-time over-parameterization everywhere**: stem, patch embedding and head use MobileOne
  blocks (k x k conv-BN branch, 1x1 conv-BN scale branch, BN identity branch); the branches fold
  into one convolution after training. Table 3: +0.6% top-1 on FastViT-SA12 for 6.7% more
  training time.
- **Large kernels instead of early attention**: 7x7 depthwise convolutions in the FFN (ConvFFN)
  and in the patch embeddings enlarge the receptive field of the RepMixer stages; conditional
  position encoding (a 7x7 depthwise convolution, RepCPE) precedes the attention stage and is
  also folded at inference.

## Architecture

A MobileOne stem (3x3 stride 2, 3x3 depthwise stride 2, 1x1) reduces the image by 4. Four stages
follow at strides 4, 8, 16 and 32, separated by patch embeddings (7x7 and 3x3 grouped conv-BN
branches with stride 2, then a 1x1 MobileOne). The `T` and `S` variants use RepMixer blocks
everywhere; `SA` variants use attention blocks (pre-BatchNorm multi-head self-attention with heads
of 32 channels) in stage 4, `MA` variants additionally have wider stages. Every block ends with a
ConvFFN (7x7 depthwise conv-BN, 1x1 conv to 4C (3C for T8), GELU, 1x1 conv) and all residual
branches use layer scale. The head is a 3x3 depthwise MobileOne that doubles the channels with
squeeze-and-excitation, global average pooling and a linear classifier. Reference variant:
FastViT-SA12, widths `(64, 128, 256, 512)`, blocks `(2, 2, 6, 2)`, input 256x256.

| Stage | Operation | Output shape |
|---|---|---|
| Input | RGB image | `[N, 3, 256, 256]` |
| Stem | MobileOne 3x3/2, 3x3 depthwise/2, 1x1 | `[N, 64, 64, 64]` |
| Stage 1 | 2 RepMixer blocks | `[N, 64, 64, 64]` |
| Stage 2 | patch embedding, 2 RepMixer blocks | `[N, 128, 32, 32]` |
| Stage 3 | patch embedding, 6 RepMixer blocks | `[N, 256, 16, 16]` |
| Stage 4 | patch embedding, RepCPE, 2 attention blocks | `[N, 512, 8, 8]` |
| Head | MobileOne 3x3 depthwise to 1024 with SE, average pooling | `[N, 1024]` |
| Output | linear | `[N, classes]` |

## Features

- RGB input; classification models are evaluated at 256x256 (SA36 and MA36 also fine-tuned at
  384x384). RepMixer stages are fully convolutional, the attention stage is global.
- Two checkpoint forms per model: unfused (train-time branches, for fine-tuning and downstream
  training) and reparameterized (`reparameterize_model`), plus Core ML packages.
- BatchNorm only (no LayerNorm), so all normalization folds into convolutions at inference.
- Official PyTorch code and weights (ImageNet-1K, with and without distillation); timm
  (`fastvit_sa12`, ...).

## Compute and data

- **Training data:** ImageNet-1K (1.3M images); COCO, ADE20K and FreiHAND for downstream tasks.
- **Training cost:** 300 epochs, AdamW, weight decay 0.05, peak learning rate 1e-3, batch 1024,
  5 warm-up epochs, cosine schedule, 8 NVIDIA A100 GPUs (timm-based recipe of DeiT and
  PoolFormer); 384x384 models fine-tuned for 30 epochs.
- **Results:** ImageNet-1K top-1 at 256 (Table 5): FastViT-T8 75.6% (0.8 ms iPhone 12 Pro),
  S12 79.8%, SA12 80.6% (1.6 ms), SA24 82.6%, SA36 83.6%, MA36 83.9% (4.5 ms); MA36 at 384
  84.9%. With hard distillation (Table 6) SA12 81.9% and MA36 84.6%. The official model zoo lists
  80.9% for the released SA12 checkpoint.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| FastViT-T8, T12, S12 | 2023 | RepMixer in all four stages; T8 widths `(48, 96, 192, 384)` and FFN ratio 3 | — |
| FastViT-SA24, SA36 | 2023 | Blocks `(4, 4, 12, 4)` and `(6, 6, 18, 6)` | — |
| FastViT-MA36 | 2023 | Widths `(76, 152, 304, 608)`, blocks `(6, 6, 18, 6)` | — |
| FastViTHD | 2024 | Encoder of FastVLM: five stages (RepMixer in three, attention in two), depths `(2, 12, 24, 4, 2)`, 4x fewer tokens than FastViT | — |
| MobileOne | 2022 | Predecessor by the same authors: pure CNN of over-parameterized conv-BN branches | — |
| EfficientFormer | 2022 | Dimension-consistent pure transformer (pooling MetaBlocks, then MHSA in the last stage), latency-driven slimming | — |
| EfficientViT (MIT) | 2022 | Multi-scale ReLU linear attention for high-resolution dense prediction | — |
| EfficientViT (Microsoft) | 2023 | Sandwich blocks with one memory-bound attention between FFNs, cascaded group attention | — |

## Lineage

- **Predecessors:** MobileOne and [RepVGG](repvgg.md) (structural reparameterization),
  MetaFormer and PoolFormer (token mixer + FFN blocks), ConvMixer (depthwise mixing),
  [ConvNeXt](convnext.md) (7x7 depthwise FFN), conditional position encodings (CPVT),
  [MobileViT](mobilevit.md) and EfficientFormer (mobile hybrids).
- **Successors:** FastViTHD, the high-resolution image encoder of FastVLM.

## Strengths and weaknesses

### Strengths

- Fast on real hardware rather than in FLOPs: at inference RepMixer stages are plain
  convolutions without skip connections or LayerNorm reshapes.
- Over-parameterization adds accuracy for free at inference.
- Robust: the paper reports strong ImageNet-A/R/Sketch results compared with ConvNeXt of similar
  size (Table 7).

### Weaknesses

- Two model forms (train-time and fused) that must be kept apart; fine-tuning needs the unfused
  checkpoint.
- BatchNorm-based: depends on batch statistics during training, unlike LayerNorm transformers.
- Global attention only in the last stage; dense prediction at high resolution relies on the
  convolutional stages.
- License is Apple's own sample code license, not a standard open-source license.

## SiNND

```sinnd
import std.nn

layer ConvBN(x: [N, C, H, W]; out: int, kernel: int, stride: int = 1, groups: int = 1)
    -> (y: [N, out, Ho, Wo]) {
    """Convolution without bias and BatchNorm: one branch of a reparameterizable block."""
    let (Ho, Wo) = (cdiv(H, stride), cdiv(W, stride))
    y = BatchNorm(Conv(x; out, kernel, stride, pad=kernel ÷ 2, groups, use_bias=false))
}

layer MobileOne(x: [N, C, H, W]; out: int, kernel: int, stride: int = 1, groups: int = 1,
                branches: int = 1, scale: bool = true, se: bool = false, act: bool = true)
    -> (y: [N, out, Ho, Wo]) {
    """
    Train-time MobileOne block: `branches` k x k conv-BN branches, a 1x1 conv-BN scale branch and
    a BN skip branch (when the shape is kept), summed; optional SE and GELU. Inference fuses the
    branches into one convolution.
    """
    let (Ho, Wo) = (cdiv(H, stride), cdiv(W, stride))
    y = zeros([N, out, Ho, Wo])
    if C == out && stride == 1 {
        y = BatchNorm(x)
    }
    if kernel > 1 && scale {
        y = y + ConvBN(x; out, kernel=1, stride, groups)
    }
    for i in 0:branches {
        y = y + ConvBN(x; out, kernel, stride, groups)
    }
    if se {
        gate = Sigmoid(Linear(ReLU(Linear(GlobalAvgPool(y), out=out ÷ 16)); out))
        y = y .* Reshape(gate, [N, out, 1, 1])
    }
    if act {
        y = GELU(y)
    }
}

layer PatchEmbed7(x: [N, C, H, W]; out: int) -> (y: [N, out, Ho, Wo]) {
    """Downsampling: 7x7 and 3x3 grouped conv-BN branches with stride 2, then a 1x1 MobileOne."""
    let (Ho, Wo) = (cdiv(H, 2), cdiv(W, 2))
    h = ConvBN(x; out, kernel=7, stride=2, groups=C)
    h = h + ConvBN(x; out, kernel=3, stride=2, groups=C)
    y = MobileOne(h; out, kernel=1)
}

layer ConvFFN(x: [N, C, H, W]; ratio: int = 4) -> (y: [N, C, H, W]) {
    """7x7 depthwise conv-BN, then 1x1 conv to `ratio` C, GELU, 1x1 conv back (Fig. 2c)."""
    h = ConvBN(x, out=C, kernel=7, groups=C)
    y = Conv(GELU(Conv(h, out=ratio * C, kernel=1)), out=C, kernel=1)
}

layer RepMixerBlock(x: [N, C, H, W]) -> (y: [N, C, H, W]) {
    """RepMixer: `x + scale (MobileOne(x) - BN(x))`, the code form of Eq. 2; then ConvFFN."""
    param mixer_scale: [C, 1, 1]
    param ffn_scale: [C, 1, 1]
    mixed = MobileOne(x, out=C, kernel=3, groups=C, act=false)
    normed = MobileOne(x, out=C, kernel=3, groups=C, branches=0, scale=false, act=false)
    h = x + mixer_scale .* (mixed - normed)
    y = h + ffn_scale .* ConvFFN(h)
}

layer AttentionBlock(x: [N, C, H, W]; head_size: int = 32) -> (y: [N, C, H, W]) {
    """Pre-BatchNorm multi-head self-attention, then ConvFFN, both with layer scale."""
    param attention_scale: [C, 1, 1]
    param ffn_scale: [C, 1, 1]
    t = Rearrange(BatchNorm(x), [N, C, H, W], [N, (H, W), C])
    qkv = Linear(t, out=3C, use_bias=false)
    a = ScaledDotProductAttention(qkv[..., 0:C], qkv[..., C:2C], qkv[..., 2C:3C],
                                  heads=C / head_size)
    a = Rearrange(Linear(a, out=C), [N, (H, W), C], [N, C, H, W])
    h = x + attention_scale .* a
    y = h + ffn_scale .* ConvFFN(h)
}

model FastViT(img: [N, 3, 256, 256]; classes: int = 1000) -> (logits: [N, classes]) {
    """FastViT-SA12: widths (64, 128, 256, 512), blocks (2, 2, 6, 2), attention in stage 4."""
    let stages = ((2, 64), (2, 128), (6, 256), (2, 512))
    x = MobileOne(img, out=64, kernel=3, stride=2)                    # stem
    x = MobileOne(x, out=64, kernel=3, stride=2, groups=64)
    x = MobileOne(x, out=64, kernel=1)                                # [N, 64, 64, 64]
    for (depth, width) in stages {
        group "Stage" {
            if width != 64 {
                x = PatchEmbed7(x, out=width)
            }
            if width == 512 {
                x = x + Conv(x, out=width, kernel=7, pad=:same, groups=width)    # RepCPE
            }
            for i in 0:depth {
                if width == 512 {
                    x = AttentionBlock(x)
                } else {
                    x = RepMixerBlock(x)
                }
            }
        }
    }
    x = MobileOne(x, out=1024, kernel=3, groups=512, se=true)          # x: [N, 1024, 8, 8]
    logits = Linear(GlobalAvgPool(x), out=classes)
}
```

- **Fidelity:** faithful: FastViT-SA12 in train-time form as the official code (11,580,968
  parameters including BatchNorm scales and shifts, equal to timm `fastvit_sa12`; 10.9M after
  reparameterization). The large-kernel patch embedding computes an activation but discards it
  in the official code (timm keeps this behavior for the released weights), so no GELU follows
  it. Dropout and stochastic depth are left out. Reparameterization folds every BatchNorm into
  its convolution, the branches of `MobileOne` and `PatchEmbed7` into one convolution (the 1x1
  and 3x3 kernels padded to the large kernel, the identity BN as a centered kernel), RepMixer into
  one depthwise convolution and RepCPE into a depthwise convolution with the identity added.
- **Std ops:** `Conv` (depthwise and grouped with `groups`), `BatchNorm`, `GELU`, `ReLU`, `Sigmoid`,
  `Linear`, `GlobalAvgPool`, `ScaledDotProductAttention`, `Reshape`, `Rearrange`, `zeros`.
- **Local layers:** `ConvBN`, `MobileOne`, `PatchEmbed7`, `ConvFFN`, `RepMixerBlock`,
  `AttentionBlock`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Pavan Kumar Anasosalu Vasu, James Gabriel, Jeff Zhu, Oncel Tuzel, Anurag Ranjan,
  "FastViT: a fast hybrid vision transformer using structural reparameterization", ICCV 2023.
  <https://arxiv.org/abs/2303.14189>
- **Code:** <https://github.com/apple/ml-fastvit>
- **Reference implementation:** timm `fastvit_sa12`
  <https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/fastvit.py>
- **Further reading:** Pavan Kumar Anasosalu Vasu et al., "MobileOne: an improved one
  millisecond mobile backbone", <https://arxiv.org/abs/2206.04040>; Yanyu Li et al.,
  "EfficientFormer: vision transformers at MobileNet speed",
  <https://arxiv.org/abs/2206.01191>; Han Cai et al., "EfficientViT: multi-scale linear
  attention for high-resolution dense prediction", <https://arxiv.org/abs/2205.14756>;
  Xinyu Liu et al., "EfficientViT: memory efficient vision transformer with cascaded group
  attention", <https://arxiv.org/abs/2305.07027>; Pavan Kumar Anasosalu Vasu et al.,
  "FastVLM: efficient vision encoding for vision language models", CVPR 2025,
  <https://arxiv.org/abs/2412.13303>
