---
name: DCGAN
aliases: [Deep convolutional generative adversarial network, WGAN, WGAN-GP]
authors: [Alec Radford, Luke Metz, Soumith Chintala]
organization: [indico Research, Facebook AI Research]
published: 2015-11-19
venue: ICLR 2016
field: generative/image
fields: [vision/self-supervised]
tags: [gan, cnn, transposed-convolution, batch-normalization, generative, adversarial, unsupervised]
parameters:
  Generator (64x64, ngf 64): 3.6M
  Discriminator (64x64, ndf 64): 2.8M
compute:
  Generator (64x64, ngf 64): 0.10 GMACs per image
  Discriminator (64x64, ndf 64): 0.10 GMACs per image
license: MIT (official Theano code), BSD-3-Clause (dcgan.torch)
sinnd: faithful
---

# DCGAN

A set of architecture rules that made convolutional GANs train stably: an all-convolutional
generator of fractionally-strided convolutions and a strided-convolution discriminator, both with
batch normalization, ReLU in the generator and LeakyReLU in the discriminator. DCGAN produced the
first convincing GAN samples of scenes and faces at 64x64, showed vector arithmetic in its latent
space and became the default GAN backbone and baseline for years.

## Purpose and applications

Built to scale GANs to convolutional networks for unsupervised representation learning: earlier
attempts with CNNs were unstable. The trained discriminator serves as a feature extractor for
supervised tasks, the generator as an image model with a smooth, semantically structured latent
space. Used as the reference GAN architecture, as the backbone of WGAN and many later GAN losses,
in tutorials (PyTorch, TensorFlow), and as a building block of conditional and image-to-image GANs.

## Key innovations

- **All-convolutional GAN**: pooling is replaced by strided convolutions in the discriminator and
  fractionally-strided (transposed) convolutions in the generator, so both learn their own up- and
  downsampling.
- **Batch normalization in both networks**: stabilizes training and keeps the generator from
  collapsing all samples to one point; it is left out at the generator output and the
  discriminator input, where it caused sample oscillation.
- **No fully connected hidden layers**: the noise is projected and reshaped to a 4x4 map with many
  channels, and the last discriminator convolution maps a 4x4 map to one output.
- **Activations**: ReLU in the generator except the tanh output, LeakyReLU (slope 0.2) in all
  discriminator layers.
- **Training recipe**: Adam with learning rate 2e-4 and `β1 = 0.5`, weights from `N(0, 0.02)`,
  minibatches of 128, images scaled to `[−1, 1]`.
- **Latent space analysis**: interpolations walk smoothly between scenes, and averaged `z` vectors
  support arithmetic such as *smiling woman − neutral woman + neutral man = smiling man*.

## Architecture

The generator maps a noise vector `z` (100 dims) through a 4x4 transposed convolution of the 1x1
input to a 4x4 map with `8 ngf` channels, then four 4x4 transposed convolutions with stride 2 each
double the size and halve the channels, up to a tanh RGB image of 64x64. The discriminator mirrors
it: four 4x4 convolutions with stride 2 from 64x64 down to 4x4 and `8 ndf` channels, a 4x4
convolution to one logit and a sigmoid. Convolutions have no bias (batch normalization follows),
and batch normalization uses its running statistics at inference. Reference variant: dcgan.torch
and the PyTorch example (`ngf = ndf = 64`, used for LSUN, CelebA and ImageNet).

| Stage | Operation | Output shape |
|---|---|---|
| Noise | `z ~ N(0, I)` | `[N, 100, 1, 1]` |
| Projection | ConvTranspose 4x4, BN, ReLU | `[N, 512, 4, 4]` |
| Up 1-3 | ConvTranspose 4x4 stride 2, BN, ReLU | `[N, 256, 8, 8]` … `[N, 64, 32, 32]` |
| Image | ConvTranspose 4x4 stride 2, tanh | `[N, 3, 64, 64]` |
| Discriminator input | Conv 4x4 stride 2, LeakyReLU | `[N, 64, 32, 32]` |
| Down 1-3 | Conv 4x4 stride 2, BN, LeakyReLU | `[N, 128, 16, 16]` … `[N, 512, 4, 4]` |
| Output | Conv 4x4, sigmoid, flatten | `[N]` |

## Features

- Unconditional 64x64 image generation (32x32 for CIFAR-10 and SVHN feature experiments).
- Fully convolutional generator: larger noise maps (`generate.lua` `imsize`) give larger images of
  repeated texture.
- Smooth latent space for interpolation and vector arithmetic; discriminator features for linear
  classifiers.
- Official Theano code for faces, ImageNet, MNIST and SVHN; dcgan.torch with released CelebA and
  LSUN bedroom generators (`celebA_25_net_G.t7`, `bedrooms_4_net_G.t7`); the PyTorch example of
  the same network.

## Compute and data

- **Training data:** LSUN bedrooms (a little over 3 million images), a scraped Faces dataset (3M
  images of 10K people, about 350,000 face boxes), ImageNet-1k (32x32 center crops); no data
  augmentation.
- **Training cost:** Adam, learning rate 2e-4, `β1 = 0.5`, batch 128; the paper shows LSUN
  bedroom samples after a single epoch and after convergence.
- **Results:** discriminator features of the ImageNet-1k model with an L2-SVM: 82.8% accuracy on
  CIFAR-10 (K-means baseline 80.6%), 22.48% error on SVHN with 1000 labels.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| DCGAN, official Theano code | 2015 | `ngf = ndf = 128`, 5x5 kernels, dense projection of uniform noise in `[−1, 1]` to `[1024, 4, 4]` and a dense discriminator output (Figure 1 of the paper) | — |
| DCGAN 32x32 | 2015 | One up- and downsampling stage less for CIFAR-10 and SVHN | — |
| WGAN | 2017 | Critic without sigmoid estimates the Wasserstein-1 distance; weights clipped to `[−0.01, 0.01]`, RMSProp with learning rate 5e-5, 5 critic steps per generator step; DCGAN networks | — |
| WGAN-GP | 2017 | Gradient penalty (`λ = 10`) on interpolates instead of weight clipping; no batch normalization in the critic (layer normalization instead), Adam | — |
| Spectral normalization GAN | 2018 | Spectrally normalized discriminator weights | — |
| LSGAN | 2016 | Least-squares loss with DCGAN-like networks | — |
| Pix2Pix | 2016 | DCGAN blocks in a U-Net generator and a PatchGAN discriminator | [Pix2Pix](pix2pix.md) |
| ProGAN, StyleGAN | 2017 | Progressive growing to 1024x1024, style-based generator | [StyleGAN](stylegan.md) |

## Lineage

- **Predecessors:** [GAN](gan.md), LAPGAN, all-convolutional networks (strided convolutions
  instead of pooling), batch normalization, deconvolution networks.
- **Successors:** WGAN and WGAN-GP, LSGAN, [Pix2Pix](pix2pix.md), [CycleGAN](cyclegan.md),
  spectral normalization GANs, [BigGAN](biggan.md), [StyleGAN](stylegan.md).

## Strengths and weaknesses

### Strengths

- Simple, small and fast: 3.6M generator parameters, 0.1 GMACs per 64x64 sample.
- Training rules that transfer to most later GANs; a standard baseline.
- Learns useful unsupervised features and a structured latent space.

### Weaknesses

- Limited to low resolution (64x64); larger images need progressive growing or other designs.
- Still unstable for long training: the paper reports mode collapse of some filters to an
  oscillating mode; WGAN and spectral normalization address this.
- Batch normalization couples the samples of a batch, which conflicts with per-sample penalties
  (WGAN-GP) and makes outputs depend on batch statistics in training.

## SiNND

```sinnd
import std.nn

layer UpBlock(x: [N, C, H, W]; out: int) -> (y: [N, out, 2 * H, 2 * W]) {
    """Fractionally-strided 4x4 convolution (x2), batch normalization and ReLU."""
    y = ReLU(BatchNorm(ConvTranspose(x; out, kernel=4, stride=2, pad=1, use_bias=false)))
}

layer DownBlock(x: [N, C, H, W]; out: int) -> (y: [N, out, H / 2, W / 2]) {
    """Strided 4x4 convolution (/2), batch normalization and LeakyReLU with slope 0.2."""
    y = LeakyReLU(BatchNorm(Conv(x; out, kernel=4, stride=2, pad=1, use_bias=false)),
                  slope=0.2)
}

model DCGAN(z: [N, nz, 1, 1]; nz: int = 100, ngf: int = 64, channels: int = 3)
    -> (img: [N, channels, 64, 64]) {
    """
    DCGAN generator for 64x64 images (dcgan.torch): the noise z ~ N(0, I) is projected to a 4x4
    map of 8 ngf channels, four fractionally-strided convolutions double the size and halve the
    channels, tanh gives pixels in [-1, 1]. No pooling, no fully connected hidden layers.
    """
    x = ReLU(BatchNorm(ConvTranspose(z, out=8 * ngf, kernel=4, use_bias=false)))
    x = UpBlock(x, out=4 * ngf)
    x = UpBlock(x, out=2 * ngf)
    x = UpBlock(x, out=ngf)
    img = Tanh(ConvTranspose(x, out=channels, kernel=4, stride=2, pad=1, use_bias=false))
}

model DCGANDiscriminator(img: [N, channels, 64, 64]; ndf: int = 64, channels: int = 3) -> (p: [N]) {
    """
    DCGAN discriminator: strided convolutions with LeakyReLU, batch normalization except on the
    first layer, a 4x4 convolution to one logit and the probability that the image is real.
    """
    x = LeakyReLU(Conv(img, out=ndf, kernel=4, stride=2, pad=1, use_bias=false), slope=0.2)
    x = DownBlock(x, out=2 * ndf)
    x = DownBlock(x, out=4 * ndf)
    x = DownBlock(x, out=8 * ndf)
    p = Reshape(Sigmoid(Conv(x, out=1, kernel=4, use_bias=false)), [N])
}
```

- **Fidelity:** faithful: generator `DCGAN` (3,576,704 parameters) and discriminator
  `DCGANDiscriminator` (2,765,568 parameters) of dcgan.torch and the PyTorch example with
  batch normalization in inference mode (running statistics, not counted). With random weights and
  statistics both exports match the PyTorch modules within 2e-7. dcgan.torch's `generate.lua`
  keeps the loaded generator in training mode, so its samples use the statistics of each batch.
  The noise is a model input; the losses are left out. WGAN uses the same networks, its critic without the final sigmoid.
- **Std ops:** `ConvTranspose`, `Conv`, `BatchNorm`, `ReLU`, `LeakyReLU`, `Tanh`, `Sigmoid`,
  `Reshape`.
- **Local layers:** `UpBlock`, `DownBlock`.
- **ONNX:** both models export with `sinnd-onnx`.

## References

- **Paper:** Alec Radford, Luke Metz, Soumith Chintala, "Unsupervised representation learning with
  deep convolutional generative adversarial networks", ICLR 2016,
  <https://arxiv.org/abs/1511.06434>
- **Code:** official Theano code <https://github.com/Newmu/dcgan_code>; dcgan.torch
  <https://github.com/soumith/dcgan.torch>
- **Reference implementation:** PyTorch example
  <https://github.com/pytorch/examples/blob/main/dcgan/main.py>
- **Further reading:** Martin Arjovsky, Soumith Chintala, Léon Bottou, "Wasserstein GAN",
  <https://arxiv.org/abs/1701.07875>; Ishaan Gulrajani, Faruk Ahmed, Martin Arjovsky, Vincent
  Dumoulin, Aaron Courville, "Improved training of Wasserstein GANs", NIPS 2017,
  <https://arxiv.org/abs/1704.00028>
