---
name: DPT
aliases: [Dense Prediction Transformer, MiDaS v3.0, DPT-Large, DPT-Hybrid, DPT-Base]
authors: [René Ranftl, Alexey Bochkovskiy, Vladlen Koltun]
organization: [Intel Labs]
published: 2021-03-24
venue: ICCV 2021
field: vision/dense
fields: [vision/segmentation]
tags: [transformer, vision-transformer, depth-estimation, dense-prediction, encoder-decoder, refinenet, multi-scale, zero-shot, relative-depth]
parameters:
  DPT-Base: 112M
  DPT-Hybrid: 123M
  DPT-Large: 343M
license: MIT
sinnd: faithful
---

# DPT

The dense prediction transformer replaces the convolutional backbone of a dense prediction network
by a plain Vision Transformer: the tokens of four encoder layers are reassembled into image-like
feature maps at four scales and fused by a RefineNet-style convolutional decoder. As the backbone
of MiDaS v3.0 it improved zero-shot monocular depth estimation by up to 28 % over the best
convolutional network and set a new state of the art on ADE20K segmentation.

## Purpose and applications

Built to show that a transformer encoder, which keeps one resolution and a global receptive field
in every layer, gives finer and more globally coherent dense predictions than a downsampling
convolutional encoder. Its main use is robust monocular relative depth estimation from a single
RGB image (depth maps for image editing and 3D-photo effects, depth conditioning of image
generators, a depth prior in robotics and AR), and semantic segmentation. The DPT
backbone-plus-decoder design is also the layout of MiDaS v3.1 and of
[Depth Anything](depth-anything.md); Hugging Face `transformers` ships it as
`DPTForDepthEstimation` and `DPTForSemanticSegmentation`.

## Key innovations

- **ViT as a dense prediction backbone**: the encoder is a plain ViT without downsampling after
  the patch embedding; tokens of layers 6, 12, 18 and 24 (ViT-Large) are tapped for the decoder.
- **Reassemble**: the readout (class) token is concatenated to every patch token and projected
  back (`Linear` and GELU, the "project" readout, better than ignoring or adding it); the tokens
  are folded to a 1/16 map, a 1x1 convolution sets the width and (transposed) convolutions give
  the scales 1/4, 1/8, 1/16 and 1/32.
- **Single-resolution global features at every stage**: the 1/16 representation of every tapped
  layer reaches the decoder, so the decoder sees global context from the first fusion step, and
  the position embeddings are resized bilinearly so the network runs at any multiple of 32.
- **Large-scale mixed-dataset training for depth**: MIX 6, about 1.4 million images from ten
  datasets, with a scale- and shift-invariant loss on inverse depth, makes the zero-shot
  predictions robust (the MiDaS recipe, here with a transformer).

## Architecture

DPT-Large (`D = 1024`, 24 layers, 16 heads, MLP 4096, patch 16) is evaluated at a multiple of 32
that keeps the aspect ratio (the longer side is not forced to 384: the side whose scale is closer
to 1 is fitted to 384). The image is resized bicubically and normalized with mean and std 0.5.
Patches are embedded by a 16x16 convolution, a class token is prepended and learned position
embeddings (trained on a 24x24 grid) are added after bilinear resizing of the grid. After the
layers 6, 12, 18 and 24 (taken before the final LayerNorm, which the decoder does not use) the
Reassemble blocks produce 256, 512, 1024 and 1024 channels at 1/4, 1/8, 1/16 and 1/32. A 3x3
convolution without bias maps each to 256 channels and four fusion blocks work from the coarse to
the fine level: add the refined skip features (not for the coarsest), residual convolution unit,
bilinear upsampling by 2 with aligned corners, 1x1 convolution. The head halves the width with a
3x3 convolution, upsamples by 2 once more, applies 3x3 (32 channels), ReLU, 1x1 (1 channel) and
ReLU, which gives relative inverse depth at the network input size; the prediction is resized
bicubically back to the input image size.

| Stage | Operation | Output shape |
|---|---|---|
| Input | RGB image, e.g. 426x640 | `[1, 3, 426, 640]` |
| Resize | bicubic to a multiple of 32, normalize | `[1, 3, 384, 576]` |
| Patch embedding | conv 16x16/16, class token, position embeddings | `[1, 865, 1024]` |
| Encoder | 24 layers: LN, MSA 16 heads, LN, MLP 4096; taps after 6, 12, 18, 24 | 4 x `[1, 865, 1024]` |
| Reassemble | readout projection, fold, 1x1 conv, deconv x4, x2, none, conv 3x3/2 | `[1, 256, 96, 144]`, `[1, 512, 48, 72]`, `[1, 1024, 24, 36]`, `[1, 1024, 12, 18]` |
| Decoder | conv 3x3 to 256, 4 fusion blocks (each upsampling by 2) | `[1, 256, 192, 288]` |
| Head | conv 3x3 128, x2, conv 3x3 32, ReLU, conv 1x1, ReLU | `[1, 1, 384, 576]` |
| Output | bicubic back to the image size | `[426, 640]` |

## Features

- Predicts relative inverse depth (disparity), defined only up to scale and shift; the metric
  versions (KITTI, NYUv2) are DPT-Hybrid models fine-tuned with a fixed scale and shift.
- Any input size that is a multiple of 32 (the release rounds the aspect-preserving size to 32);
  the position embeddings are resized by bilinear interpolation. Quality degrades gracefully when
  the inference resolution grows beyond the 384 pixel training size (Figure 4 of the paper).
- Pre-trained checkpoints: DPT-Large and DPT-Hybrid (MiDaS v3.0, depth), KITTI and NYUv2 depth
  (DPT-Hybrid), ADE20K segmentation (DPT-Large, DPT-Hybrid); Hugging Face `Intel/dpt-large`,
  `Intel/dpt-hybrid-midas`.
- Latency on par with the convolutional MiDaS (Table 9: 35 ms for DPT-Large, 32 ms for MiDaS, at
  384 pixels width).

## Compute and data

- **Training data:** MIX 6, a meta-dataset of about 1.4 million images (the MIX 5 datasets of
  MiDaS plus five more) for depth; ADE20K for segmentation. The encoder starts from
  ImageNet-pretrained ViT weights, the decoder is random.
- **Training cost:** Adam with learning rate 1e-5 (backbone) and 1e-4 (decoder), multi-objective
  optimization over the datasets, 60 epochs of 72,000 steps with batch size 16 on random 384x384
  crops (longer side resized to 384, random horizontal flips); no batch normalization in the
  decoder.
- **Results:** zero-shot depth, DPT-Large (MIX 6; lower is better): DIW WHDR 10.82, ETH3D AbsRel
  0.089, Sintel AbsRel 0.270, KITTI δ>1.25 8.46 %, NYU δ>1.25 8.32 %, TUM δ>1.25 9.97 %, an average
  improvement of 28 % over MiDaS (MIX 5); ADE20K validation mIoU 47.63 (DPT-Large) and 49.02
  (DPT-Hybrid).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| DPT-Hybrid | 2021 | ViT-B/16 whose patch embedding is a ResNet-50 feature extractor; taps from the first two ResNet stages plus ViT layers 9 and 12; 123M parameters, the default model of the release | — |
| DPT-Base | 2021 | ViT-B/16 with 12 layers (taps 3, 6, 9, 12), 112M parameters | — |
| DPT segmentation | 2021 | same encoder and decoder with batch normalization in the fusion blocks, a 3x3 conv, BatchNorm, ReLU, dropout head with a 1x1 classifier, auxiliary head | — |
| DPT-Hybrid KITTI, NYUv2 | 2021 | metric depth: prediction `1 / (scale * x + shift)`, fine-tuned at 1216x352 and 640x480 | — |
| MiDaS v3.1 | 2022 | the same decoder on BEiT-L (512 or 384), BEiT-B, Swin, SwinV2, Next-ViT and LeViT encoders; best model BEiT-L/512 (345M) | — |
| MiDaS v2.1 | 2020 | ResNeXt-101 WSL encoder with a RefineNet decoder, 105M parameters | — |
| Depth Anything | 2024 | a DINOv2 encoder with the DPT decoder, trained on pseudo-labeled images | [Depth Anything](depth-anything.md) |

## Lineage

- **Predecessors:** [Vision Transformer](vision-transformer.md) (encoder), [DeiT](deit.md)
  (initialization variants), RefineNet (fusion blocks), MiDaS v2 (training recipe and loss), SETR
  (transformer encoder for dense prediction), [FPN](fpn.md) (multi-scale decoding idea).
- **Successors:** MiDaS v3.1, [Depth Anything](depth-anything.md).

## Strengths and weaknesses

### Strengths

- Finer detail and better global coherence than convolutional encoders such as the ResNeXt-101 of
  MiDaS v2.1, at similar latency (up to 28 % lower zero-shot error).
- Simple recipe: any ViT can be tapped at four layers; scales to larger backbones and datasets.
- Degrades more gracefully than convolutional networks at inference resolutions above the
  training resolution.

### Weaknesses

- Relative inverse depth only: scale and shift are unknown and need alignment for metric use.
- DPT-Large has 343M parameters, three times MiDaS v2.1, and global attention over `H*W / 256`
  tokens grows quadratically with the resolution.
- Square-ish 384 training crops; the aspect-preserving test path is a convention of the release,
  not part of the network (position embeddings are interpolated, not trained).

## SiNND

```sinnd
import std.nn

layer EncoderBlock(x: [N, T, D]; heads: int, hidden: int) -> (y: [N, T, D]) {
    """Pre-norm Transformer layer of the timm ViT, LayerNorm eps 1e-6."""
    x = x + MultiHeadAttention(LayerNorm(x, eps=1e-6); heads)
    y = x + MLP(LayerNorm(x, eps=1e-6); hidden)
}

layer ReadoutProject(z: [N, T, D]; rows: int, cols: int, out: int) -> (f: [N, out, rows, cols]) {
    """
    Reassemble, read and concatenate: the readout (class) token is appended to every patch token
    and projected back (Linear, GELU); the tokens are folded to a 1/16 map and a 1x1
    convolution sets the width.
    """
    readout = Expand(z[:, 0:1], [N, T - 1, D])
    f = GELU(Linear(Concat(z[:, 1:end], readout, axis=2), out=D))
    f = Conv(Reshape(Transpose(f), [N, D, rows, cols]); out, kernel=1)
}

layer Encoder(img: [N, 3, H, W]; dim: int, depth: int, heads: int, hidden: int)
    -> (f1: [N, dim / 4, H ÷ 4, W ÷ 4], f2: [N, dim / 2, H ÷ 8, W ÷ 8], f3: [N, dim, H ÷ 16, W ÷ 16],
        f4: [N, dim, H ÷ 32, W ÷ 32]) {
    """
    ViT-L/16 as the DPT encoder for any input that is a multiple of 32: patch embedding, readout
    token, position embeddings resized bilinearly from the 24x24 training grid, and Reassemble of
    the outputs of layers 6, 12, 18 and 24 (before the final LayerNorm) to the scales 1/4, 1/8,
    1/16 and 1/32.
    """
    let rows = H ÷ 16
    let cols = W ÷ 16
    param class_token: [1, 1, dim]
    param position: [1, 577, dim]
    p = Conv(img, out=dim, kernel=16, stride=16)
    z = Transpose(Reshape(p, [N, dim, rows * cols]))
    grid = Resize(Reshape(Transpose(position[:, 1:end]), [1, dim, 24, 24]), size=(rows, cols),
                  mode=:linear)
    z = Concat(Expand(class_token, [N, 1, dim]), z, axis=1)
    z = z .+ Concat(position[:, 0:1], Transpose(Reshape(grid, [1, dim, rows * cols])), axis=1)
    taps = for stage in 0:4 {
        for i in 0:depth ÷ 4 {
            z = EncoderBlock(z; heads, hidden)
        }
        yield z
    }
    f1 = ConvTranspose(ReadoutProject(taps[0]; rows, cols, out=dim / 4), out=dim / 4,
                       kernel=4, stride=4)
    f2 = ConvTranspose(ReadoutProject(taps[1]; rows, cols, out=dim / 2), out=dim / 2,
                       kernel=2, stride=2)
    f3 = ReadoutProject(taps[2]; rows, cols, out=dim)
    f4 = Conv(ReadoutProject(taps[3]; rows, cols, out=dim), out=dim, kernel=3, stride=2, pad=:same)
}

layer ResidualConvUnit(x: [N, C, H, W]) -> (y: [N, C, H, W]) {
    """Pre-activation residual unit: ReLU, 3x3 conv, ReLU, 3x3 conv, plus the input."""
    y = x + Conv(ReLU(Conv(ReLU(x), out=C, kernel=3, pad=:same)), out=C, kernel=3, pad=:same)
}

layer Fusion(x: [N, C, H, W], skip: [N, C, H, W] = nothing) -> (y: [N, C, 2 * H, 2 * W]) {
    """
    Fusion block of the RefineNet decoder: the refined skip features are added (not for the
    coarsest level), one more residual unit, bilinear x2 (aligned corners) and a 1x1 convolution.
    """
    if !isnothing(skip) {
        x = x + ResidualConvUnit(skip)
    }
    y = Conv(Resize(ResidualConvUnit(x), scale=(2, 2), mode=:linear, coordinates=:align_corners),
             out=C, kernel=1)
}

layer DepthHead(x: [N, C, H, W]) -> (y: [N, 1, 2 * H, 2 * W]) {
    """Depth head: 3x3 conv to C/2, bilinear x2, 3x3 conv to 32, ReLU, 1x1 conv, ReLU."""
    x = Conv(x, out=C / 2, kernel=3, pad=:same)
    x = Resize(x, scale=(2, 2), mode=:linear, coordinates=:align_corners)
    y = ReLU(Conv(ReLU(Conv(x, out=32, kernel=3, pad=:same)), out=1, kernel=1))
}

model DPTLarge(img: [1, 3, height, width]; height: int = 426, width: int = 640)
    -> (depth: [height, width]) {
    """
    DPT-Large monocular depth (MiDaS v3.0): an RGB image (0..255) in, relative inverse depth at
    the input size out. The release resizes the image with a bicubic filter to a multiple of 32
    that keeps the aspect ratio and changes the size the least (side fitted to 384 where the
    scale is closer to 1), normalizes with mean and std 0.5, runs the network and resizes the
    prediction back bicubically. The sizes are evaluated for the given image size.
    """
    let wider = ifelse(width > 384, width - 384, 384 - width) * height
    let taller = ifelse(height > 384, height - 384, 384 - height) * width
    let fit_width = wider < taller
    let longer = ifelse(fit_width, 24 * height, 24 * width)
    let shorter = 2 * ifelse(fit_width, width, height)
    let rest = 2 * (longer % shorter)
    let quotient = longer ÷ shorter
    let blocks = ifelse(rest > shorter, quotient + 1, ifelse(rest == shorter, quotient + quotient % 2, quotient))
    let rows = ifelse(fit_width, 32 * blocks, 384)
    let cols = ifelse(fit_width, 384, 32 * blocks)
    x = Resize(img, size=(rows, cols), mode=:cubic) / 127.5 .- 1.0
    (f1, f2, f3, f4) = Encoder(x, dim=1024, depth=24, heads=16, hidden=4096)
    r1 = Conv(f1, out=256, kernel=3, pad=:same, use_bias=false)
    r2 = Conv(f2, out=256, kernel=3, pad=:same, use_bias=false)
    r3 = Conv(f3, out=256, kernel=3, pad=:same, use_bias=false)
    r4 = Conv(f4, out=256, kernel=3, pad=:same, use_bias=false)
    p4 = Fusion(r4)
    p3 = Fusion(p4, r3)
    p2 = Fusion(p3, r2)
    p1 = Fusion(p2, r1)
    inverse = DepthHead(p1)
    depth = Reshape(Resize(inverse, size=(height, width), mode=:cubic), [height, width])
}
```

- **Fidelity:** faithful: DPT-Large (`vitl16_384`, readout `project`) with the test path of
  `run_monodepth.py` (`Resize` with `keep_aspect_ratio`, `ensure_multiple_of=32`, method
  `minimal`, OpenCV bicubic; normalization 0.5; bicubic resize of the prediction back to the image
  size). 341,848,257 parameters = the Hugging Face `Intel/dpt-large` checkpoint (341,850,305)
  minus its final LayerNorm, which the decoder does not use; the release has 1.18M more in the
  unused `refinenet4.resConfUnit1` and the ViT classifier head. With the released
  `dpt_large-midas-2f21e586.pt` weights in the export, the depth matches the official code
  (`DPTDepthModel` on timm 1.0.31) within 1.3e-3 on COCO val2017 000000000139 (426x640, network
  input 384x576; depth range 0.81 to 58.3, relative 2.3e-5) and likewise on the same image
  resampled to 700x500 (fit width, 544x384), 480x640 (512x384) and 1000x1500 (384x576). The sizes
  are evaluated for the given `height` and `width` (hyper-parameters, `-D height=.. -D width=..`):
  the export is for one image size. The rounding to a multiple of 32 is `round(12 * a / b)`
  computed with integer arithmetic that rounds exact ties to even like NumPy. Found on
  the way: the paper taps the layers `{5, 12, 18, 24}` of ViT-Large, the code the outputs of the
  blocks `5, 11, 17, 23` (zero-based), i.e. layers 6, 12, 18, 24; the intermediate taps are not
  normalized (the final LayerNorm only feeds the unused classifier); Hugging Face stores
  `layer_norm_eps` 1e-12 where the release (timm) uses 1e-6.
- **Std ops:** `Conv`, `ConvTranspose`, `Linear`, `GELU`, `ReLU`, `LayerNorm`,
  `MultiHeadAttention`, `MLP`, `Resize` (`:cubic`, `:linear`, `:align_corners`), `Concat`,
  `Expand`, `Reshape`, `Transpose`.
- **Local layers:** `EncoderBlock`, `ReadoutProject`, `Encoder`, `ResidualConvUnit`, `Fusion`,
  `DepthHead`.
- **ONNX:** exports with `sinnd-onnx` (564 nodes; runs in onnxruntime).

## References

- **Paper:** René Ranftl, Alexey Bochkovskiy, Vladlen Koltun, "Vision Transformers for Dense
  Prediction", ICCV 2021. <https://arxiv.org/abs/2103.13413>
- **Code:** <https://github.com/isl-org/DPT>
- **Reference implementation:** Hugging Face `transformers` `DPTForDepthEstimation`
  <https://github.com/huggingface/transformers/tree/main/src/transformers/models/dpt>,
  checkpoint <https://huggingface.co/Intel/dpt-large>
- **Further reading:** René Ranftl, Katrin Lasinger, David Hafner, Konrad Schindler, Vladlen
  Koltun, "Towards Robust Monocular Depth Estimation: Mixing Datasets for Zero-shot Cross-dataset
  Transfer", TPAMI 2020, <https://arxiv.org/abs/1907.01341>; Reiner Birkl, Diana Wofk, Matthias
  Müller, "MiDaS v3.1 – A Model Zoo for Robust Monocular Relative Depth Estimation", 2023,
  <https://arxiv.org/abs/2307.14460>
