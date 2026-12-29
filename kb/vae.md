---
name: Variational autoencoder
aliases: [VAE, Auto-Encoding Variational Bayes, AEVB, beta-VAE, NVAE]
authors: [Diederik P. Kingma, Max Welling]
organization: [University of Amsterdam]
published: 2013-12-20
venue: ICLR 2014
field: generative/image
fields: [fundamental]
tags: [vae, autoencoder, latent-variable-model, variational-inference, reparametrization, mlp, generative]
parameters:
  VAE (MNIST, 500 hidden, 20 latents): 816K
  pytorch/examples VAE (400 hidden, 20 latents): 653K
compute:
  VAE (MNIST, 500 hidden, 20 latents): 0.81 MMACs per image
sinnd: faithful
---

# Variational autoencoder

An autoencoder whose code is a probability distribution: an encoder network predicts a Gaussian
posterior over latent variables, a decoder network maps latent samples back to data, and both are
trained jointly by maximizing the evidence lower bound with the reparametrization trick. The VAE
made deep latent-variable models trainable with plain backpropagation and became a basic building
block of generative modeling, from disentangled representations to the latent space of diffusion
models.

## Purpose and applications

Built for efficient inference and learning in directed models with continuous latent variables
whose posterior is intractable, on large datasets with minibatch gradients: one recognition network
amortizes the posterior inference of all data points. Used to generate and interpolate data, to
learn compact or disentangled representations (beta-VAE), for anomaly detection by reconstruction
likelihood, in semi-supervised learning, for molecules and other structured data, and as the image
compressor of latent diffusion models (KL-regularized autoencoders) and
[World Models](world-models.md).

## Key innovations

- **Stochastic gradient variational Bayes (SGVB)**: a differentiable, low-variance estimator of the
  variational lower bound `log p(x) ≥ E_q[log p(x|z)] − KL(q(z|x) ‖ p(z))`, optimized with
  ordinary stochastic gradients.
- **Reparametrization trick**: a sample `z = μ + σ ⊙ ε` with `ε ~ N(0, I)` moves the randomness into
  an input, so gradients flow through the sampling step into the encoder.
- **Amortized inference (AEVB)**: an encoder network `q(z|x)` predicts the posterior parameters of
  every data point in one pass instead of an optimization per point; together with the decoder
  `p(x|z)` it forms the variational autoencoder.
- **Analytic KL term**: for a Gaussian posterior and a standard normal prior the KL divergence is
  closed form, `−½ Σ (1 + log σ² − μ² − σ²)`; only the reconstruction term needs a sample.

## Architecture

Both networks of the paper are MLPs with one tanh hidden layer (appendix C). The Gaussian encoder
maps the flattened image to a hidden layer and from there to the mean and the log-variance of a
diagonal Gaussian over the latents. A sample of it is decoded by the Bernoulli decoder, whose
sigmoid outputs are the pixel probabilities of binarized MNIST digits. For real-valued data (Frey
Face) the decoder is Gaussian like the encoder, with means squashed by a sigmoid. At generation
time the encoder is dropped and the decoder maps samples of the prior `N(0, I)` to images.
Reference variant: the MNIST model with 500 hidden units and 20 latent variables.

| Stage | Operation | Output shape |
|---|---|---|
| Input | Flattened 28x28 binarized MNIST image | `[N, 784]` |
| Encoder hidden | Linear 500, tanh | `[N, 500]` |
| Posterior | Linear heads: mean and log-variance | `[N, 20]` each |
| Sample | `z = mu + exp(0.5 logvar) .* eps`, `eps ~ N(0, I)` | `[N, 20]` |
| Decoder hidden | Linear 500, tanh | `[N, 500]` |
| Output | Linear 784, sigmoid: Bernoulli pixel probabilities | `[N, 784]` |

The training loss per image is the binary cross-entropy of the reconstruction plus the KL term,
with one sample per data point (`L = 1`) for minibatches of 100.

## Features

- Encoder and decoder of any type: MLPs in the paper, convolutional, residual, recurrent or
  transformer networks later; any likelihood (Bernoulli, Gaussian, discretized logistic,
  categorical).
- Smooth latent space: interpolation, arithmetic and 2-D manifold visualizations (figure 4 of the
  paper).
- Gives a lower bound of the log-likelihood and, with importance sampling, an estimate of it.
- One forward pass for encoding and one for sampling; no adversarial training.
- No official code or weights were released; the paper's models are small enough to train on a CPU
  (pytorch/examples trains a 784-400-20 VAE in minutes).

## Compute and data

- **Training data:** MNIST (binarized 28x28 digits) and Frey Face (continuous 20x28 faces); 500
  hidden units for MNIST and 200 for Frey Face; latent sizes 3 to 200.
- **Training cost:** Adagrad with global step sizes from {0.01, 0.02, 0.1}, minibatches of 100, a
  small weight decay (prior `N(0, I)` on the parameters), weights initialized from `N(0, 0.01)`; 20
  to 40 minutes per million training samples on an Intel Xeon CPU (about 40 GFLOPS).
- **Results:** reported as curves only: AEVB reaches higher variational lower bounds than
  wake-sleep on MNIST and Frey Face for every latent size, and a higher estimated marginal
  likelihood than wake-sleep and Monte Carlo EM (3 latents, 100 hidden units). NVAE: 78.01 nats
  negative log-likelihood on MNIST, 2.91 bits/dim on CIFAR-10.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Deep latent Gaussian model (Rezende et al.) | 2014 | Same idea published independently: stochastic backpropagation through deep generative models | — |
| Conditional VAE | 2015 | Encoder, prior and decoder conditioned on a label or input | — |
| IWAE | 2015 | Tighter importance-weighted bound from several samples per data point | — |
| beta-VAE | 2017 | KL term weighted by `β > 1` for disentangled latents; Burgess et al. add a growing KL capacity `C`; conv encoder of four 4x4 stride-2 convolutions with 32 channels, two 256-unit layers, 10 latents (32 for CelebA), ReLU | — |
| pytorch/examples VAE | 2017 | 784-400-20 MLP with ReLU, Adam | — |
| VQ-VAE | 2017 | Discrete latents from a learned codebook, learned autoregressive prior | [VQ-VAE](vq-vae.md) |
| NVAE | 2020 | Deep hierarchical VAE: many groups of latents, residual cells with depthwise convolutions, batch normalization and Swish, residual Normal posteriors, spectral regularization | — |
| KL autoencoder of latent diffusion | 2021 | Convolutional VAE with a small KL weight plus perceptual and adversarial losses as image compressor | [Latent diffusion](latent-diffusion.md) |

## Lineage

- **Predecessors:** [Autoencoder](autoencoder.md), Helmholtz machine and the wake-sleep algorithm,
  variational inference, denoising and contractive autoencoders.
- **Successors:** conditional VAE, IWAE, beta-VAE, [VQ-VAE](vq-vae.md), hierarchical VAEs (Ladder
  VAE, IAF-VAE, NVAE), [VQGAN](vqgan.md), [DALL-E](dall-e.md) (discrete VAE), the autoencoders of
  [latent diffusion](latent-diffusion.md); the reparametrization trick is used throughout
  generative modeling and reinforcement learning.

## Strengths and weaknesses

### Strengths

- Principled likelihood-based objective: stable training, no mode collapse, a bound to compare
  models with (unlike [GANs](gan.md)).
- Fast encoding and sampling in one pass each (unlike autoregressive models or diffusion).
- A structured, continuous latent space for interpolation, representation learning and
  compression.

### Weaknesses

- Samples and reconstructions are blurry with simple factorized likelihoods; GANs and diffusion
  give sharper images.
- Posterior collapse: powerful decoders learn to ignore the latents (KL term near zero).
- The Gaussian posterior and the lower bound leave a gap to the true likelihood; tighter bounds or
  flows cost compute.

## SiNND

```sinnd
import std.nn

layer GaussianEncoder(x: [N, D]; hidden: int, latent: int)
    -> (mu: [N, latent], logvar: [N, latent]) {
    """Gaussian MLP encoder q(z|x): one tanh hidden layer, mean and log-variance heads."""
    h = Tanh(Linear(x, out=hidden))
    mu = Linear(h, out=latent)
    logvar = Linear(h, out=latent)
}

layer BernoulliDecoder(z: [N, L]; hidden: int, out: int) -> (y: [N, out]) {
    """Bernoulli MLP decoder p(x|z): one tanh hidden layer, sigmoid pixel probabilities."""
    y = Sigmoid(Linear(Tanh(Linear(z, out=hidden)); out))
}

model VAE(x: [N, 784]; hidden: int = 500, latent: int = 20, sample: bool = true)
    -> (reconstruction: [N, 784], mu: [N, latent], logvar: [N, latent]) {
    """
    Variational autoencoder of the MNIST experiments (AEVB): 784-500-20 encoder, 20-500-784
    decoder with tanh hidden layers.

    Reparametrization trick: z = mu + sigma .* eps with eps ~ N(0, I); with `sample = false` the
    decoder gets the posterior mean.
    """
    (mu, logvar) = GaussianEncoder(x; hidden, latent)
    if sample {
        z = mu + exp(0.5 * logvar) .* random_normal_like(mu)
    } else {
        z = mu
    }
    reconstruction = BernoulliDecoder(z; hidden, out=784)
}
```

- **Fidelity:** faithful: the MNIST model of the paper (Bernoulli MLP decoder, Gaussian MLP
  encoder, appendix C) with 500 hidden units and 20 latents; 815,824 parameters. `sample = false`
  decodes the posterior mean. The loss (binary cross-entropy plus analytic KL) and the weight decay
  are training-only and left out. With random weights the export matches a torch transcription of
  appendix C within 4e-6 (`sample = false`; `mu` and `logvar` also with sampling).
- **Std ops:** `Linear`, `Tanh`, `Sigmoid`, `exp`, `random_normal_like`.
- **Local layers:** `GaussianEncoder`, `BernoulliDecoder`.
- **ONNX:** exports with `sinnd-onnx`; with `sample = true` onnxruntime runs it only with
  `--opset 21` or lower, since it lacks the opset 22 kernel of `RandomNormalLike` (interop §4.3).

## References

- **Paper:** Diederik P. Kingma, Max Welling, "Auto-encoding variational Bayes", ICLR 2014,
  <https://arxiv.org/abs/1312.6114>
- **Code:** none published with the paper.
- **Reference implementation:** pytorch/examples VAE
  <https://github.com/pytorch/examples/blob/main/vae/main.py>
- **Further reading:** Danilo J. Rezende, Shakir Mohamed, Daan Wierstra, "Stochastic
  backpropagation and approximate inference in deep generative models", ICML 2014,
  <https://arxiv.org/abs/1401.4082>; Irina Higgins et al., "beta-VAE: Learning basic visual
  concepts with a constrained variational framework", ICLR 2017; Christopher P. Burgess et al.,
  "Understanding disentangling in β-VAE", <https://arxiv.org/abs/1804.03599>; Arash Vahdat, Jan
  Kautz, "NVAE: A deep hierarchical variational autoencoder", NeurIPS 2020,
  <https://arxiv.org/abs/2007.03898>
