---
name: U-Net
aliases: [UNet]
authors: [Olaf Ronneberger, Philipp Fischer, Thomas Brox]
organization: [University of Freiburg]
published: 2015-05-18
venue: MICCAI 2015
field: vision/segmentation
fields: [science, generative/image]
tags: [cnn, encoder-decoder, skip-connections, semantic-segmentation, biomedical]
parameters:
  U-Net (released phseg_v5, 1 input channel, 2 classes): 31.1M
sinnd: faithful
---

# U-Net

U-Net is a fully convolutional encoder-decoder whose expansive path mirrors the contracting path
and concatenates the feature maps of every level, giving a U-shaped network that localizes
precisely from very few annotated images. Built for biomedical image segmentation, it became the
standard dense-prediction backbone far beyond medicine, including the denoisers of diffusion
models.

## Purpose and applications

Biomedical segmentation has few labelled images, needs pixel-precise boundaries and often
separates touching objects of one class (cells). U-Net trains end to end from a few dozen images
with strong elastic augmentation and segments large images tile by tile. It is used for cell, organ
and tumour segmentation (2D and 3D), satellite and industrial imagery, image-to-image translation
(Pix2Pix generator) and as the denoising network of diffusion models (DDPM, Stable Diffusion).

## Key innovations

- **Symmetric expansive path with concatenated skips**: every up-convolution halves the channels
  and is followed by the concatenation with the (center-cropped) contracting feature map of the
  same resolution and two convolutions, so the decoder has many feature channels to propagate
  context to high resolution.
- **Valid convolutions and overlap-tile inference**: no padding, so every output pixel has its
  full context; large images are segmented in tiles whose missing border context is mirrored.
- **Weighted loss for touching objects**: a per-pixel weight map, `w0 = 10`, `σ ≈ 5` pixels,
  emphasizes the thin background gaps between neighbouring cells.
- **Elastic deformation augmentation**: random smooth deformations teach invariance from very few
  training images.

## Architecture

The contracting path repeats two unpadded 3x3 convolutions with ReLU and a 2x2 max pooling, with
64, 128, 256, 512 and 1024 channels; dropout follows the last two levels during training. The
expansive path repeats a 2x2 up-convolution, the concatenation with the cropped contracting map
and two 3x3 convolutions with ReLU; a 1x1 convolution gives the class scores. The released Caffe
model `phseg_v5` (ISBI cell tracking 2015) differs from the paper's figure in two places: a ReLU
follows every up-convolution, and the last up-convolution keeps 128 channels. Reference variant:
`phseg_v5` on a 572x572 tile.

| Stage | Operation | Output shape |
|---|---|---|
| Input | grey-value tile (scaled to [0, 1]) | `[N, 1, 572, 572]` |
| Contracting | 2 convolutions per level, 2x2 max pooling | `[N, 64, 568, 568]` ... `[N, 1024, 28, 28]` |
| Expansive | up-convolution, crop and concatenate, 2 convolutions | `[N, 512, 52, 52]` ... `[N, 64, 388, 388]` |
| Output | 1x1 convolution | `[N, 2, 388, 388]` |

## Features

- Inputs whose size passes all poolings exactly (572, then any 572 + 16k); the output is 184
  pixels smaller per side pair, and overlap-tile inference covers images of any size.
- A 512x512 image is segmented in less than a second on a GPU of 2015.
- 2D grey-value or multi-channel input; 3D U-Net, residual, attention and nnU-Net variants are
  standard in medical imaging.
- The released Caffe model and Matlab tiling code; most frameworks ship padded reimplementations.

## Compute and data

- **Training data:** ISBI 2012 EM segmentation (30 images of 512x512); ISBI cell tracking 2015
  PhC-U373 (35 partially annotated images) and DIC-HeLa (20).
- **Training cost:** 10 hours on an NVIDIA Titan GPU (6 GB), batch of one large tile with
  momentum 0.99.
- **Results:** ISBI 2012 EM: warping error 0.000353 (first place). ISBI cell tracking 2015: IoU
  92.03% on PhC-U373 and 77.56% on DIC-HeLa, well ahead of the second best (83% and 46%).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| 3D U-Net | 2016 | 3D convolutions and pooling for volumes, sparse annotation | — |
| Attention U-Net | 2018 | attention gates weight the skip connections | — |
| UNet++ | 2018 | nested, densely connected skip pathways | — |
| nnU-Net | 2018 | self-configuring U-Net pipeline (preprocessing, topology, training) | — |
| Diffusion U-Net | 2020 | residual blocks, attention, timestep embedding | [DDPM](ddpm.md) |

## Lineage

- **Predecessors:** [FCN](fcn.md) (skip architecture, in-network upsampling), Ciresan et al.
  (sliding-window EM segmentation).
- **Successors:** 3D U-Net, Attention U-Net, UNet++, nnU-Net, [Pix2Pix](pix2pix.md) generator,
  [DDPM](ddpm.md) and [latent diffusion](latent-diffusion.md) denoisers.

## Strengths and weaknesses

### Strengths

- Data-efficient: trained from 20 to 35 annotated images with elastic augmentation.
- Precise localization: the concatenated skips carry fine detail to every decoder level.
- Simple, symmetric and easy to adapt (depth, width, 2D or 3D, padding).

### Weaknesses

- Valid convolutions shrink the output and require tiling with mirrored context.
- Local receptive field: no explicit global context (later added with attention or transformers).
- Memory-heavy at high resolution: the full-resolution maps of both paths are kept for the skips.

## SiNND

```sinnd
import std.nn

layer DoubleConv(x: [N, C, H, W]; out: int) -> (y: [N, out, H - 4, W - 4]) {
    """Two unpadded 3x3 convolutions with ReLU; each loses a border pixel."""
    y = ReLU(Conv(x; out, kernel=3))
    y = ReLU(Conv(y; out, kernel=3))
}

layer UpStep(x: [N, C, H, W], skip: [N, S, Hs, Ws]; up: int, out: int)
    -> (y: [N, out, 2H - 4, 2W - 4]) {
    """
    Expansive step: 2x2 up-convolution with ReLU, concatenation with the center crop of the
    contracting feature map of the same level, two 3x3 convolutions.
    """
    u = ReLU(ConvTranspose(x, out=up, kernel=2, stride=2))
    let top = (Hs - 2 * H) ÷ 2
    let left = (Ws - 2 * W) ÷ 2
    y = DoubleConv(Concat(u, skip[:, :, top:top + 2 * H, left:left + 2 * W], axis=1); out)
}

model UNet(img: [N, 1, 572, 572]; classes: int = 2)
    -> (score: [N, classes, 388, 388], labels: [N, 388, 388]) {
    """
    U-Net as released for the ISBI cell tracking challenge 2015 (`phseg_v5`): a contracting path
    of four 2x2 max poolings and an expansive path of four up-convolutions with skip
    concatenations; unpadded convolutions shrink a 572x572 tile to a 388x388 segmentation.
    """
    d0 = DoubleConv(img, out=64)                                             # [N, 64, 568, 568]
    d1 = DoubleConv(MaxPool(d0, kernel=2), out=128)                        # [N, 128, 280, 280]
    d2 = DoubleConv(MaxPool(d1, kernel=2), out=256)                        # [N, 256, 136, 136]
    d3 = Dropout(DoubleConv(MaxPool(d2, kernel=2), out=512), p=0.5)        # [N, 512, 64, 64]
    d4 = Dropout(DoubleConv(MaxPool(d3, kernel=2), out=1024), p=0.5)       # [N, 1024, 28, 28]
    u3 = UpStep(d4, d3, up=512, out=512)                                     # [N, 512, 52, 52]
    u2 = UpStep(u3, d2, up=256, out=256)                                     # [N, 256, 100, 100]
    u1 = UpStep(u2, d1, up=128, out=128)                                     # [N, 128, 196, 196]
    u0 = UpStep(u1, d0, up=128, out=64)                                      # [N, 64, 388, 388]
    score = Conv(u0, out=classes, kernel=1)
    labels = ArgMax(score, axis=1)
}
```

- **Fidelity:** faithful: the released `phseg_v5` network (`phseg_v5-train.prototxt` without the
  training layers) for one 572x572 tile: 31,100,354 parameters, equal to the released
  `phseg_v5.caffemodel`. With its weights, the ONNX export gives the scores of a transcription of
  the prototxt on a tile of the bundled PhC-U373 image within 8e-5 and the same labels for every
  pixel. Dropout is identity at test time. Left out: overlap-tile inference with mirrored borders
  and flip averaging (the Matlab code), and training (weighted softmax loss, elastic deformation).
  For the paper's Figure 1, leave out the `ReLU` after the up-convolution and use `up=64` in the
  last step.
- **Std ops:** `Conv`, `ReLU`, `MaxPool`, `Dropout`, `ConvTranspose`, `Concat`, `ArgMax`.
- **Local layers:** `DoubleConv`, `UpStep` (up-convolution, center crop, concatenation, two
  convolutions).
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Olaf Ronneberger, Philipp Fischer, Thomas Brox, "U-Net: convolutional networks for
  biomedical image segmentation", MICCAI 2015. <https://arxiv.org/abs/1505.04597>
- **Code:** official Caffe release (`u-net-release-2015-10-02.tar.gz`)
  <https://lmb.informatik.uni-freiburg.de/people/ronneber/u-net/>
- **Reference implementation:** nnU-Net <https://github.com/MIC-DKFZ/nnUNet>
- **Further reading:** Özgün Çiçek et al., "3D U-Net: learning dense volumetric segmentation from
  sparse annotation", MICCAI 2016, <https://arxiv.org/abs/1606.06650>; Fabian Isensee et al.,
  "nnU-Net: self-adapting framework for U-Net-based medical image segmentation", 2018,
  <https://arxiv.org/abs/1809.10486>; Zongwei Zhou et al., "UNet++: a nested U-Net architecture
  for medical image segmentation", 2018, <https://arxiv.org/abs/1807.10165>
