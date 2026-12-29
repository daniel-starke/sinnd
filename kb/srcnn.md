---
name: SRCNN
aliases: [Super-Resolution Convolutional Neural Network]
authors: [Chao Dong, Chen Change Loy, Kaiming He, Xiaoou Tang]
organization: [The Chinese University of Hong Kong, Microsoft Research Asia]
published: 2014-08-14
venue: ECCV 2014
field: vision/restoration
tags: [cnn, convolution, super-resolution, end-to-end, image-to-image]
parameters:
  SRCNN 9-1-5: 8.1K
  SRCNN 9-3-5: 24.5K
  SRCNN 9-5-5: 57.3K
  VDSR: 0.67M
  EDSR baseline: 1.5M
  EDSR: 43M
compute:
  SRCNN 9-1-5: 0.53 GMACs @ 256²
  SRCNN 9-5-5: 3.7 GMACs @ 256²
license: academic use only (official Matlab code and models)
sinnd: faithful
---

# SRCNN

The first convolutional network for single-image super-resolution: three convolutions map a
bicubic-upscaled image to its high-resolution version, trained end to end. SRCNN beat the
sparse-coding and example-based methods of its time while being fully feed-forward, and started the
line of deep super-resolution networks (VDSR, EDSR, ESRGAN, SwinIR).

## Purpose and applications

Built to recover a high-resolution image from one low-resolution image (upscaling factors 2, 3
and 4), as a learned replacement for the hand-designed pipeline of sparse-coding super-resolution.
Today SRCNN is a baseline and teaching example. Its successors upscale photos, video and game frames,
restore old footage, and serve as the restoration stage of medical and satellite imaging pipelines.

## Key innovations

- **Super-resolution as one CNN**: the three steps of sparse-coding SR (patch extraction and
  representation, non-linear mapping between dictionaries, reconstruction by averaging) become
  three convolutional layers, optimized jointly with a mean squared error loss.
- **Sparse coding as a special case**: the paper shows that sparse-coding SR can be seen as a
  convolutional network, and that SRCNN learns all its steps instead of only the dictionaries.
- **Speed and quality trade-off by filter size**: the second layer's filter size (9-1-5, 9-3-5,
  9-5-5) and the widths trade running time for PSNR; more training data (ImageNet instead of 91
  images) helps slightly. Deeper versions (four or five layers) did not train well.

## Architecture

The low-resolution image is first upscaled to the target size by bicubic interpolation; the
network then works at full resolution on the luminance channel (Y of YCbCr, values in [0, 1]).
Layer 1 (9x9, 64 filters, ReLU) extracts patches as feature vectors, layer 2 (5x5 in 9-5-5, 32
filters, ReLU) maps them non-linearly to high-resolution patch representations, and layer 3 (5x5, one
filter) reconstructs the image. Training uses valid convolutions on 33x33 sub-images (the output
shrinks by 16 pixels); the official test code keeps the size by replicating the border. Each
upscaling factor has its own weights. Cb and Cr are upscaled by bicubic interpolation only.
Reference variant: 9-5-5 trained on ImageNet, x3.

| Stage | Operation | Output shape |
|---|---|---|
| Input | Bicubic-upscaled Y channel | `[N, 1, H, W]` |
| Patch extraction | Conv 9x9, 64, ReLU | `[N, 64, H, W]` |
| Non-linear mapping | Conv 5x5, 32, ReLU | `[N, 32, H, W]` |
| Reconstruction | Conv 5x5, 1 | `[N, 1, H, W]` |
| Output | Restored Y channel | `[N, 1, H, W]` |

## Features

- Fully convolutional: any image size; the cost is linear in the number of pixels.
- One network per upscaling factor; the input is already at the output size (pre-upsampling).
- Official Matlab test code with Y-channel models: 9-1-5 (91 images, x2, x3, x4), 9-1-5 and 9-3-5
  (ImageNet, x3), 9-5-5 (ImageNet, x2, x3, x4); Caffe training code. MMagic has an RGB 9-1-5 x4
  model trained on DIV2K.
- Color: the paper also trains on all three RGB channels (best result on color images), but the
  released models are Y only.

## Compute and data

- **Training data:** 91 images (24,800 sub-images of 33x33, stride 14) in the ECCV paper; 395,909
  images of the ILSVRC 2013 ImageNet detection training set (over 5 million sub-images, stride 33) in
  the TPAMI paper. Low-resolution inputs are made by Gaussian blur, subsampling and bicubic
  upscaling.
- **Training cost:** about 8 × 10⁸ backpropagations (SGD, learning rate 1e-4 for the first two layers
  and 1e-5 for the last, Gaussian initialization with standard deviation 0.001).
- **Results:** SRCNN 9-5-5 (ImageNet), Y-channel PSNR on Set5: 36.66 dB (x2), 32.75 dB (x3),
  30.49 dB (x4), bicubic 33.66, 30.39 and 28.42 dB; Set14 x3: 29.30 dB. VDSR, Set5 x3: 33.66 dB.
  EDSR, Set5 x3: 34.65 dB (EDSR+ with self-ensemble 34.76 dB).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| SRCNN 9-1-5 (ECCV) | 2014 | 1x1 mapping layer, 8,032 weights, trained on 91 images | — |
| SRCNN 9-3-5 | 2014 | 3x3 mapping layer | — |
| SRCNN color | 2014 | Three input and output channels (RGB) | — |
| FSRCNN | 2016 | Works on the low-resolution image, shrinking and expanding 1x1 layers, deconvolution at the end | — |
| ESPCN | 2016 | Low-resolution processing with a sub-pixel convolution (pixel shuffle) at the end | — |
| VDSR | 2015 | 20 3x3 layers of 64 channels, learns the residual to the bicubic input, adjustable gradient clipping, one model for several scales | — |
| SRResNet | 2016 | Residual blocks with batch normalization on the low-resolution image, pixel shuffle upsampling | [ESRGAN](esrgan.md) |
| EDSR | 2017 | SRResNet without batch normalization, 32 residual blocks of 256 channels with residual scaling 0.1, L1 loss, RGB, 43M parameters | — |
| MDSR | 2017 | Multi-scale EDSR: shared 80-block body, scale-specific pre-processing and upsampling heads, 8.0M parameters | — |

## Lineage

- **Predecessors:** sparse-coding super-resolution (Yang et al., 2010), anchored neighborhood
  regression (A+), convolutional denoising networks.
- **Successors:** FSRCNN, ESPCN, VDSR, EDSR and RCAN; [ESRGAN](esrgan.md) (perceptual and adversarial
  training), [SwinIR](swinir.md) and [Restormer](restormer.md) (transformers).

## Strengths and weaknesses

### Strengths

- Tiny (57K parameters for 9-5-5) and simple; easy to implement and to run on any hardware.
- Fully feed-forward: orders of magnitude faster than sparse-coding methods at higher PSNR.
- Established the end-to-end training recipe that all later super-resolution networks follow.

### Weaknesses

- Works at the output resolution after bicubic upscaling, so its cost grows with the square of the
  scale factor; FSRCNN and ESPCN work on the low-resolution image instead.
- Shallow with a small receptive field (17x17 for 9-5-5); VDSR (+0.9 dB on Set5 x3) and EDSR
  (+1.9 dB) are far more accurate.
- MSE training gives smooth, blurry textures; [ESRGAN](esrgan.md) adds perceptual and adversarial
  losses for sharper detail.
- One model per scale and only the luminance channel in the released models.

## SiNND

```sinnd
import std.nn

layer SameConv(x: [N, C, H, W]; out: int, kernel: int) -> (y: [N, out, H, W]) {
    """Convolution that keeps the size by replicating the border (`imfilter` 'same', 'replicate')."""
    let r = kernel ÷ 2
    y = Conv(Pad(x, pads=(0, 0, r, r, 0, 0, r, r), mode=:edge); out, kernel)
}

model SRCNN(upscaled: [N, 1, H, W]; kernels: (int, int, int) = (9, 5, 5),
            widths: (int, int) = (64, 32))
    -> (restored: [N, 1, H, W]) {
    """
    SRCNN 9-5-5 on the luminance (Y) channel in [0, 1], upscaled by bicubic interpolation first.

    The upscaling factor is not part of the network: x2, x3 and x4 have own weights.
    """
    features = ReLU(SameConv(upscaled, out=widths[0], kernel=kernels[0]))  # patch extraction
    mapped = ReLU(SameConv(features, out=widths[1], kernel=kernels[1]))    # non-linear mapping
    restored = SameConv(mapped, out=1, kernel=kernels[2])                  # reconstruction
}
```

- **Fidelity:** faithful: SRCNN 9-5-5 trained on ImageNet, as run by the official test code
  `SRCNN.m` (Matlab `imfilter` with 'same' and 'replicate'); 57,281 parameters. `kernels=(9, 1, 5)`
  gives 9-1-5 and `(9, 3, 5)` gives 9-3-5. The bicubic upscaling and the RGB to YCbCr conversion are
  preprocessing outside the model: Matlab's `imresize` uses a cubic kernel with coefficient -0.5 and
  antialiasing, which ONNX `Resize` cannot express. The official x2, x3 and x4 weights in the export
  match a numpy transcription of `SRCNN.m` within 1e-6 on Set5. Butterfly x3 gives 27.95 dB, as in
  the paper's Fig. 14.
- **Std ops:** `Pad` (`mode=:edge`), `Conv`, `ReLU`.
- **Local layers:** `SameConv` (replicate padding, then convolution).
- **ONNX:** exports with `sinnd-onnx`.

## References

- **Paper:** Chao Dong, Chen Change Loy, Kaiming He, Xiaoou Tang, "Learning a deep convolutional
  network for image super-resolution", ECCV 2014, <https://doi.org/10.1007/978-3-319-10593-2_13>;
  extended version "Image super-resolution using deep convolutional networks", TPAMI 2016,
  <https://arxiv.org/abs/1501.00092>
- **Code:** official Matlab test code and Caffe training code
  <https://mmlab.ie.cuhk.edu.hk/projects/SRCNN.html>
- **Reference implementation:** MMagic `SRCNNNet`
  <https://github.com/open-mmlab/mmagic/tree/main/configs/srcnn>
- **Further reading:** Kim et al., "Accurate image super-resolution using very deep convolutional
  networks" (VDSR), CVPR 2016, <https://arxiv.org/abs/1511.04587>; Lim et al., "Enhanced deep
  residual networks for single image super-resolution" (EDSR, MDSR), CVPR Workshops 2017,
  <https://arxiv.org/abs/1707.02921>, code <https://github.com/sanghyun-son/EDSR-PyTorch>
