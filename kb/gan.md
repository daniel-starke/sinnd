---
name: Generative adversarial network
aliases: [GAN, Generative adversarial nets, adversarial nets]
authors: [Ian J. Goodfellow, Jean Pouget-Abadie, Mehdi Mirza, Bing Xu, David Warde-Farley, et al.]
organization: [Université de Montréal]
published: 2014-06-10
venue: NIPS 2014
field: generative/image
fields: [fundamental]
tags: [gan, adversarial, generative, mlp, maxout, dropout, minimax]
parameters:
  Generator (MNIST): 2.5M
  Discriminator (MNIST): 1.2M
compute:
  Generator (MNIST): 2.5 MMACs per sample
  Discriminator (MNIST): 1.2 MMACs per image
license: BSD-3-Clause (official code)
sinnd: faithful
---

# Generative adversarial network

A generator network that maps random noise to data is trained against a discriminator network that
tells real data from generated samples, in a two-player minimax game. GANs need neither Markov
chains nor approximate inference, only backpropagation, and started the line of adversarially
trained generators that dominated image synthesis until diffusion models.

## Purpose and applications

Built to train deep generative models without the intractable probabilistic computations of
maximum likelihood (partition functions, posterior inference, Markov chain sampling): the
discriminator acts as a learned loss for the generator. Used for image synthesis, super-resolution
([ESRGAN](esrgan.md)), image-to-image translation ([Pix2Pix](pix2pix.md),
[CycleGAN](cyclegan.md)), data augmentation, and as an adversarial loss in autoencoders
([VQGAN](vqgan.md)), vocoders and diffusion distillation.

## Key innovations

- **Adversarial training**: the generator `G(z)` and the discriminator `D(x)` play
  `min_G max_D E_x[log D(x)] + E_z[log(1 − D(G(z)))]`; training alternates `k` discriminator steps
  (the paper uses `k = 1`) and one generator step on minibatches.
- **Theory of the game**: for a fixed `G` the optimal discriminator is
  `D*(x) = p_data(x) / (p_data(x) + p_g(x))`; with it the generator minimizes the Jensen-Shannon
  divergence between data and model distribution, whose global optimum `p_g = p_data` is reached
  with `D = ½` everywhere.
- **Non-saturating generator loss**: early in training `log(1 − D(G(z)))` saturates, so `G` is
  trained to maximize `log D(G(z))` instead, which gives much stronger gradients with the same
  fixed point.
- **Sampling by one forward pass**: noise enters only the bottom layer of `G`; samples need no
  Markov chain and are uncorrelated.

## Architecture

Both networks of the MNIST experiment are multilayer perceptrons (official `mnist.yaml`). The
generator maps a 100-dimensional noise vector, uniform on `[−√3, √3]` (zero mean, unit variance),
through two rectified linear layers of 1200 units to 784 sigmoid pixel intensities. The
discriminator maps an image through two maxout layers of 240 units with 5 linear pieces each to a
sigmoid probability that the image is real. Dropout regularizes the discriminator in training
(keep probability 0.8 on the input, 0.5 on the hidden layers). Reference variant: MNIST.

| Stage | Operation | Output shape |
|---|---|---|
| Noise | Uniform on `[−√3, √3]` | `[N, 100]` |
| Generator h0, h1 | Linear 1200, ReLU (twice) | `[N, 1200]` |
| Generator output | Linear 784, sigmoid | `[N, 784]` |
| Discriminator h0 | Dropout, Linear 1200, max over 5 pieces | `[N, 240]` |
| Discriminator h1 | Dropout, Linear 1200, max over 5 pieces | `[N, 240]` |
| Discriminator output | Dropout, Linear 1, sigmoid | `[N, 1]` |

The paper also trained models on the Toronto Face Database and CIFAR-10, the latter fully connected
or with a convolutional discriminator and a "deconvolutional" generator.

## Features

- Unconditional generation of fixed-size data from noise; conditioning came with conditional GANs.
- Any differentiable networks for `G` and `D`; only `G` is needed at sampling time.
- No likelihood: the paper evaluates samples by a Gaussian Parzen window fitted to them.
- Official code in Theano and Pylearn2 with configurations for MNIST, TFD and CIFAR-10; no released
  weights.

## Compute and data

- **Training data:** MNIST (training images 0 to 49,999, the rest for validation), Toronto Face
  Database, CIFAR-10.
- **Training cost:** SGD with batch size 100, learning rate 0.1 decayed by a factor 1.000004 per
  step down to 1e-6, momentum growing from 0.5 to 0.7 over 250 epochs, `k = 1`.
- **Results:** Parzen window log-likelihood estimates of the test set: 225 ± 2 on MNIST and 2057 ±
  26 on TFD (deep GSN 214 ± 1.1 and 1890 ± 29, stacked CAE 121 ± 1.6 and 2110 ± 50).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Conditional GAN | 2014 | Generator and discriminator get a label or other condition as extra input | — |
| LAPGAN | 2015 | Laplacian pyramid of conditional GANs, coarse to fine | — |
| DCGAN | 2015 | All-convolutional generator and discriminator with batch normalization | [DCGAN](dcgan.md) |
| PyTorch-GAN MLP | 2018 | Common re-implementation: generator 128-256-512-1024 with batch normalization and LeakyReLU, tanh output; discriminator 512-256 with LeakyReLU | — |
| WGAN, WGAN-GP | 2017 | Critic without sigmoid estimates the Wasserstein distance; weight clipping or gradient penalty | [DCGAN](dcgan.md) |
| Least-squares GAN | 2016 | Least-squares instead of log loss | — |
| Pix2Pix, CycleGAN | 2016 | Conditional and unpaired image-to-image translation with PatchGAN discriminators | [Pix2Pix](pix2pix.md), [CycleGAN](cyclegan.md) |
| StyleGAN, BigGAN | 2018 | Large-scale high-resolution GANs | [StyleGAN](stylegan.md), [BigGAN](biggan.md) |

## Lineage

- **Predecessors:** [Multilayer perceptron](multilayer-perceptron.md), maxout networks, dropout,
  noise-contrastive estimation, generative stochastic networks, predictability minimization.
- **Successors:** conditional GAN, LAPGAN, [DCGAN](dcgan.md), WGAN, [Pix2Pix](pix2pix.md),
  [CycleGAN](cyclegan.md), [StyleGAN](stylegan.md), [BigGAN](biggan.md), adversarial losses in
  [ESRGAN](esrgan.md) and [VQGAN](vqgan.md).

## Strengths and weaknesses

### Strengths

- Sharp samples: no factorized likelihood that averages modes (unlike [VAEs](vae.md)).
- Sampling is one forward pass of the generator; no Markov chain or iterative denoising.
- Any differentiable generator; the discriminator is a learned, data-dependent loss.

### Weaknesses

- Unstable training: the two networks must stay balanced; the paper warns of the "Helvetica
  scenario" (mode collapse) when `G` is trained too much without updating `D`.
- No likelihood or explicit density, so evaluation needs proxies (Parzen windows, later FID).
- Vanishing generator gradients with the original loss when `D` wins; needs the non-saturating
  loss or later Wasserstein formulations.

## SiNND

```sinnd
import std.nn

layer Maxout(x: [N, D]; units: int, pieces: int) -> (y: [N, units]) {
    """Maxout layer: the maximum of `pieces` linear pieces per unit (Goodfellow et al. 2013)."""
    y = Max(Reshape(Linear(x, out=units * pieces), [N, units, pieces]), axes=2)
}

model GAN(z: [N, 100]; hidden: int = 1200) -> (x: [N, 784]) {
    """
    Generator G of the MNIST experiment: rectified linear hidden layers and sigmoid pixel
    intensities. Noise z is uniform on [-sqrt(3), sqrt(3)] (zero mean, unit variance) and enters
    only at the bottom layer.
    """
    h = ReLU(Linear(ReLU(Linear(z, out=hidden)), out=hidden))
    x = Sigmoid(Linear(h, out=784))
}

model GANDiscriminator(x: [N, 784]; units: int = 240, pieces: int = 5) -> (p: [N, 1]) {
    """
    Discriminator D of the MNIST experiment: two maxout layers and the probability that x came
    from the data rather than from G. Dropout (keep 0.8 on the input, 0.5 on the hidden layers)
    acts in training only.
    """
    h = Maxout(Dropout(x, p=0.2); units, pieces)
    h = Maxout(Dropout(h, p=0.5); units, pieces)
    p = Sigmoid(Linear(Dropout(h, p=0.5), out=1))
}
```

- **Fidelity:** faithful: generator `GAN` (2,503,984 parameters) and discriminator
  `GANDiscriminator` (1,231,441 parameters) of the official MNIST configuration. Maxout follows
  Pylearn2: unit `j` is the maximum of the linear outputs `5j` to `5j + 4`. The noise is a model
  input; the training loss, the Pylearn2 dropout input scales and the sigmoid bias initialization
  from the pixel marginals are left out. With random weights both exports match a numpy
  transcription of the Pylearn2 layers within 3e-7.
- **Std ops:** `Linear`, `ReLU`, `Sigmoid`, `Dropout`, `Reshape`, `Max`.
- **Local layers:** `Maxout`.
- **ONNX:** both models export with `sinnd-onnx`.

## References

- **Paper:** Ian J. Goodfellow, Jean Pouget-Abadie, Mehdi Mirza, Bing Xu, David Warde-Farley,
  Sherjil Ozair, Aaron Courville, Yoshua Bengio, "Generative adversarial nets", NIPS 2014,
  <https://arxiv.org/abs/1406.2661>
- **Code:** <https://github.com/goodfeli/adversarial> (`mnist.yaml`)
- **Reference implementation:** PyTorch-GAN
  <https://github.com/eriklindernoren/PyTorch-GAN/blob/master/implementations/gan/gan.py>
- **Further reading:** Mehdi Mirza, Simon Osindero, "Conditional generative adversarial nets",
  <https://arxiv.org/abs/1411.1784>; Ian Goodfellow, "NIPS 2016 tutorial: Generative adversarial
  networks", <https://arxiv.org/abs/1701.00160>
