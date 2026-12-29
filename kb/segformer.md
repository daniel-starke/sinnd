---
name: SegFormer
aliases: [Mix Transformer, MiT]
authors: [Enze Xie, Wenhai Wang, Zhiding Yu, Anima Anandkumar, Jose M. Alvarez, et al.]
organization: [The University of Hong Kong, Nanjing University, NVIDIA, Caltech]
published: 2021-05-31
venue: NeurIPS 2021
field: vision/segmentation
tags: [transformer, hierarchical, efficient-attention, mix-ffn, all-mlp-decoder, semantic-segmentation]
parameters:
  SegFormer-B0 (ADE20K, 150 classes): 3.8M
  SegFormer-B4: 64.1M
  SegFormer-B5: 84.7M
compute:
  SegFormer-B0: 8.4 GFLOPs @ 512²
license: NVIDIA Source Code License (non-commercial)
sinnd: faithful
---

# SegFormer

SegFormer is a semantic segmentation network of a hierarchical Transformer encoder without
positional encodings (Mix Transformer, MiT-B0 to B5) and a decoder of only linear layers. It was
both more accurate and much smaller than earlier Transformer segmenters (SETR) and convolutional
ones, and robust to resolution changes and image corruptions.

## Purpose and applications

Transformers for segmentation (SETR) used a plain ViT with fixed-resolution positional
embeddings, a single low-resolution feature map and heavy decoders. SegFormer gives the encoder
four stages at strides 4 to 32 like a CNN, replaces positional embeddings by a depthwise
convolution in the feed-forward network, and lets four linear layers fuse the stages. It is used
for scene parsing, driving scenes (Cityscapes), real-time segmentation with B0 and as a common
segmentation baseline in Hugging Face Transformers and mmsegmentation.

## Key innovations

- **Mix-FFN**: a 3x3 depthwise convolution between the two linear layers of the feed-forward
  network leaks enough position information, so the encoder needs no positional encoding and
  handles any test resolution.
- **Overlapped patch merging**: strided convolutions with kernel 7 (stride 4) and 3 (stride 2)
  build a four-level feature hierarchy while keeping local continuity.
- **Efficient self-attention**: keys and values come from the map shrunk by a strided convolution
  (reduction ratio 8, 4, 2, 1), as in PVT.
- **All-MLP decoder**: one linear layer per stage to C channels, upsampling to 1/4, concatenation, a
  linear fusion and a classifier; the large effective receptive field of the Transformer encoder
  makes a heavy decoder unnecessary.

## Architecture

Reference variant: SegFormer-B0 on ADE20K (`segformer.b0.512x512.ade.160k`). The four MiT-B0 stages
have 32, 64, 160 and 256 channels, 1, 2, 5 and 8 heads and two blocks each (pre-norm LayerNorm,
efficient self-attention, Mix-FFN with expansion 4); each stage ends with a LayerNorm and is
reshaped back to a map. The decoder projects every stage to 256 channels, upsamples to stride 4,
concatenates (1024 channels), fuses with a 1x1 convolution, BN and ReLU, and classifies 150
classes; the scores are upsampled bilinearly to the input.

| Stage | Operation | Output shape |
|---|---|---|
| Input | normalized RGB image | `[N, 3, 512, 512]` |
| Stage 1 | 7x7/4 patch merging, 2 blocks (ratio 8) | `[N, 32, 128, 128]` |
| Stage 2 | 3x3/2 patch merging, 2 blocks (ratio 4) | `[N, 64, 64, 64]` |
| Stage 3 | 3x3/2 patch merging, 2 blocks (ratio 2) | `[N, 160, 32, 32]` |
| Stage 4 | 3x3/2 patch merging, 2 blocks (ratio 1) | `[N, 256, 16, 16]` |
| Decoder | linear per stage, upsampling, concat, fusion, classifier | `[N, 150, 128, 128]` |
| Output | 4x bilinear upsampling, softmax | `[N, 150, 512, 512]` |

## Features

- Any input resolution without interpolating positional codes; ADE20K evaluation rescales the
  short side to the crop size, Cityscapes uses 1024x1024 sliding windows.
- Six sizes: MiT-B0 (32 to 256 channels) and B1 to B5 (64 to 512 channels, stage-3 depth 2 to 40).
- Released ImageNet-1k encoders and ADE20K and Cityscapes models; ported to Hugging Face
  Transformers and mmsegmentation.

## Compute and data

- **Training data:** ImageNet-1k pre-training of the encoder; ADE20K (150 classes), Cityscapes,
  COCO-Stuff.
- **Training cost:** 8 Tesla V100; AdamW with learning rate 6e-5, poly schedule; 160K iterations
  on ADE20K (batch 16, 512x512 crops) and Cityscapes (batch 8, 1024x1024 crops).
- **Results:** SegFormer-B0 on ADE20K: 37.4 mIoU single scale (38.0 multi-scale) at 8.4 GFLOPs and
  50.5 FPS; Cityscapes val 76.2 (short side 1024). SegFormer-B5: ADE20K 51.0 (51.8 multi-scale),
  Cityscapes val 82.4 (84.0 multi-scale), Cityscapes test 82.2 (83.1 with Mapillary pre-training).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| SegFormer-B1 to B5 | 2021 | wider (64 to 512 channels) and deeper MiT encoders | — |
| SETR | 2020 | plain ViT encoder without resolution reduction, simple decoders | — |
| PVTv2 | 2021 | the same overlapping patches, reduced attention and convolutional FFN for classification | [PVT](pyramid-vision-transformer.md) |
| SegNeXt | 2022 | convolutional attention encoder instead of self-attention | — |

## Lineage

- **Predecessors:** [ViT](vision-transformer.md), [PVT](pyramid-vision-transformer.md) (spatial
  reduction attention), SETR, [FCN](fcn.md).
- **Successors:** [Mask2Former](mask2former.md) (mask classification on hierarchical backbones),
  SegNeXt, SegFormer-based real-time and 3D segmenters.

## Strengths and weaknesses

### Strengths

- Very small and fast at good accuracy: B0 has 3.8M parameters; B4 beats SETR with 5x fewer
  parameters.
- No positional encoding: robust to test resolutions; strong robustness on Cityscapes-C
  corruptions.
- Simple decoder that is easy to port and quantize.

### Weaknesses

- Attention cost at stride 4 is quadratic in the reduced key count: large inputs need sliding
  windows.
- Semantic segmentation only; instance and panoptic tasks need mask-classification heads.
- Non-commercial license of the official code and weights.

## SiNND

```sinnd
import std.nn

layer OverlapPatchEmbed(x: [N, C, H, W]; dim: int, patch: int, stride: int)
    -> (y: [N, dim, Ho, Wo]) {
    """
    Overlapped patch merging: a convolution with kernel `patch`, stride `stride` and padding
    `patch ÷ 2` (7/4/3 in the first stage, 3/2/1 after), then LayerNorm over the channels.
    """
    let Ho = cdiv(H, stride)
    let Wo = cdiv(W, stride)
    p = Conv(x; out=dim, kernel=patch, stride, pad=patch ÷ 2)
    t = LayerNorm(Rearrange(p, [N, dim, Ho, Wo], [N, (Ho, Wo), dim]))
    y = Rearrange(t, [N, (Ho, Wo), dim], [N, dim, Ho, Wo])
}

layer EfficientSelfAttention(x: [N, L, C]; size: (int, int), heads: int, ratio: int)
    -> (y: [N, L, C]) {
    """
    Efficient self-attention: keys and values come from the map reduced by a `ratio` x `ratio`
    convolution with stride `ratio` and LayerNorm, so the cost drops from L^2 to L^2 / ratio^2.
    """
    if ratio > 1 {
        let (Hs, Ws) = size
        m = Conv(Rearrange(x, [N, (Hs, Ws), C], [N, C, Hs, Ws]), out=C, kernel=ratio, stride=ratio)
        source = LayerNorm(Rearrange(m, [N, C, Hr, Wr], [N, (Hr, Wr), C]))
    } else {
        source = x
    }
    y = MultiHeadAttention(x; kv=source, heads)
}

layer MixFFN(x: [N, L, C]; size: (int, int), hidden: int) -> (y: [N, L, C]) {
    """Mix-FFN: linear, 3x3 depthwise convolution (positional information), GELU, linear."""
    let (Hs, Ws) = size
    h = Rearrange(Linear(x, out=hidden), [N, (Hs, Ws), hidden], [N, hidden, Hs, Ws])
    h = Conv(h, out=hidden, kernel=3, pad=:same, groups=hidden)
    y = Linear(GELU(Rearrange(h, [N, hidden, Hs, Ws], [N, (Hs, Ws), hidden])), out=C)
}

layer MixTransformerStage(x: [N, C, H, W]; dim: int, heads: int, ratio: int, depth: int,
                          patch: int, stride: int)
    -> (y) {
    """One encoder stage of the Mix Transformer: patch merging, `depth` blocks, LayerNorm."""
    p = OverlapPatchEmbed(x; dim, patch, stride)
    t = Rearrange(p, [N, dim, Hs, Ws], [N, (Hs, Ws), dim])
    let hw = (Hs, Ws)
    for i in 0:depth {
        t = t + EfficientSelfAttention(LayerNorm(t, eps=1e-6); size=hw, heads, ratio)
        t = t + MixFFN(LayerNorm(t, eps=1e-6), size=hw, hidden=4 * dim)
    }
    y = Rearrange(LayerNorm(t, eps=1e-6), [N, (Hs, Ws), dim], [N, dim, Hs, Ws])
}

layer TokenLinear(x: [N, C, H, W]; out: int) -> (y: [N, out, H, W]) {
    """A linear layer applied to every position of a feature map (the decoder's MLP)."""
    t = Linear(Rearrange(x, [N, C, H, W], [N, (H, W), C]); out)
    y = Rearrange(t, [N, (H, W), out], [N, out, H, W])
}

layer AllMLPDecoder(c1: [N, C1, H, W], c2, c3, c4; dim: int, classes: int)
    -> (y: [N, classes, H, W]) {
    """
    All-MLP decoder: a linear layer per stage to `dim` channels, bilinear upsampling to 1/4,
    concatenation (coarsest first), a 1x1 fusion with BN and ReLU, and a linear classifier.
    """
    feats = for c in (c4, c3, c2, c1) {
        yield Resize(TokenLinear(c, out=dim), size=(H, W), mode=:linear)
    }
    f = ReLU(BatchNorm(Conv(Concat(feats..., axis=1), out=dim, kernel=1, use_bias=false)))
    y = Conv(Dropout(f, p=0.1), out=classes, kernel=1)
}

model SegFormer(img: [N, 3, 512, 512]; classes: int = 150)
    -> (prob: [N, classes, 512, 512], labels: [N, 512, 512]) {
    """
    SegFormer-B0 on ADE20K (`segformer.b0.512x512.ade.160k`): the Mix Transformer MiT-B0
    (channels 32, 64, 160, 256; heads 1, 2, 5, 8; reduction ratios 8, 4, 2, 1; two blocks per
    stage) and the all-MLP decoder with 256 channels. `img` is a normalized RGB image.
    """
    group "Encoder" {
        c1 = MixTransformerStage(img, dim=32, heads=1, ratio=8, depth=2, patch=7, stride=4)
        c2 = MixTransformerStage(c1, dim=64, heads=2, ratio=4, depth=2, patch=3, stride=2)
        c3 = MixTransformerStage(c2, dim=160, heads=5, ratio=2, depth=2, patch=3, stride=2)
        c4 = MixTransformerStage(c3, dim=256, heads=8, ratio=1, depth=2, patch=3, stride=2)
    }
    score = AllMLPDecoder(c1, c2, c3, c4; dim=256, classes)    # [N, 150, 128, 128]
    score = Resize(score, size=(512, 512), mode=:linear)
    prob = Softmax(score, axis=1)
    labels = ArgMax(score, axis=1)
}
```

- **Fidelity:** faithful: `mit_b0` and `SegFormerHead` of the official code with the ADE20K config
  and whole-image inference: 3,752,694 parameters (plus 512 BN statistics), exactly the released
  `segformer-b0-finetuned-ade-512-512` weights of the Hugging Face conversion. The LayerNorms of the
  blocks and stage ends use eps 1e-6, those of patch merging and spatial reduction 1e-5; the
  fused key-value projection of the official code is split into two linear layers. With the
  released weights, the ONNX export gives the probabilities of an own PyTorch transcription of
  the official code within 4.2e-6 and the same label for every pixel on COCO val2017 39769
  (resized to 512x512). Dropout is identity at test time. Left out: input normalization, the
  aspect-preserving resize of the test pipeline, sliding-window inference, training.
- **Std ops:** `Conv` (depthwise with `groups`), `LayerNorm`, `MultiHeadAttention`, `Linear`,
  `GELU`, `BatchNorm`, `ReLU`, `Resize` (`:linear`), `Concat`, `Rearrange`, `Dropout`, `Softmax`,
  `ArgMax`.
- **Local layers:** `OverlapPatchEmbed`, `EfficientSelfAttention`, `MixFFN`,
  `MixTransformerStage`, `TokenLinear`, `AllMLPDecoder`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Enze Xie, Wenhai Wang, Zhiding Yu, Anima Anandkumar, Jose M. Alvarez, Ping Luo,
  "SegFormer: simple and efficient design for semantic segmentation with Transformers", NeurIPS
  2021. <https://arxiv.org/abs/2105.15203>
- **Code:** <https://github.com/NVlabs/SegFormer> (`mmseg/models/backbones/mix_transformer.py`,
  `mmseg/models/decode_heads/segformer_head.py`)
- **Reference implementation:** Hugging Face Transformers `SegformerForSemanticSegmentation`
  (<https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512>)
- **Further reading:** Sixiao Zheng et al., "Rethinking semantic segmentation from a
  sequence-to-sequence perspective with Transformers", CVPR 2021,
  <https://arxiv.org/abs/2012.15840>; Meng-Hao Guo et al., "SegNeXt: rethinking convolutional
  attention design for semantic segmentation", 2022, <https://arxiv.org/abs/2209.08575>
