---
name: Autoencoder
aliases: [Deep autoencoder, Autoassociative network, Auto-encoder]
authors: [Geoffrey E. Hinton, Ruslan R. Salakhutdinov]
organization: [University of Toronto]
published: 2006-07-28
venue: Science 2006
field: fundamental
fields: [vision/self-supervised, generative/image]
tags: [autoencoder, unsupervised, dimensionality-reduction, rbm-pretraining, mlp]
parameters:
  MNIST 784-1000-500-250-30: 2.8M
sinnd: faithful
---

# Autoencoder

A network trained to reproduce its input through a narrow middle layer, the *code*: the encoder
compresses, the decoder reconstructs, and the code becomes a learned low-dimensional
representation. Hinton and Salakhutdinov (2006) showed that deep autoencoders, pre-trained layer
by layer, beat PCA by a wide margin, which helped start the deep learning revival.

## Purpose and applications

Built for nonlinear dimensionality reduction: a 30-dimensional code of MNIST digits or face
images that keeps far more of the structure than the 30 principal components. Autoencoders are used for
feature learning and pre-training, data compression, denoising, anomaly detection (high
reconstruction error), retrieval with short binary codes (semantic hashing), and as the
compression stage of generative models ([VAE](vae.md), [VQ-VAE](vq-vae.md), the latent space of
[latent diffusion](latent-diffusion.md)). Masked autoencoders ([MAE](mae.md)) pre-train vision
transformers, and sparse autoencoders are a main tool to interpret the activations of language
models.

## Key innovations

- **Deep autoencoders that train**: a stack of restricted Boltzmann machines is pre-trained greedily,
  one layer at a time; unrolled into encoder and decoder (the decoder starts from the transposed
  encoder weights), it is fine-tuned end to end by backpropagation of the reconstruction error.
  Before this, deep autoencoders started from random weights got stuck in poor local minima.
- **Nonlinear generalization of PCA at depth**: logistic layers on both sides of a linear code layer;
  a linear autoencoder with one hidden layer only finds the principal subspace (Baldi and Hornik
  1989).

## Architecture

An encoder of logistic layers narrows the input down to a linear code layer, and a mirrored
decoder of logistic layers widens it back to the input size, trained to minimize the
reconstruction error (cross-entropy for MNIST pixel intensities). Reference variant: the MNIST
autoencoder 784-1000-500-250-30.

| Stage | Operation | Output shape |
|---|---|---|
| Input | 28 × 28 image, intensities in [0, 1] | `[N, 784]` |
| Encoder | logistic layers 1000, 500, 250 | `[N, 250]` |
| Code | linear layer | `[N, 30]` |
| Decoder | logistic layers 250, 500, 1000 | `[N, 1000]` |
| Output | logistic reconstruction | `[N, 784]` |

## Features

- Unsupervised: needs only unlabeled data; the code can feed any downstream classifier or
  nearest-neighbor search.
- The encoder alone maps new data to codes in one pass, unlike t-SNE-style embeddings.
- Any encoder and decoder fit the scheme: fully connected, convolutional, recurrent or transformer.
- Binary codes (a logistic code layer with added noise) give semantic hashing: retrieval by
  looking up the address of the code.

## Compute and data

- **Training data:** MNIST, 60,000 training images; the paper also uses synthetic curves, Olivetti
  faces and document word counts (Reuters RCV1-v2, 20 Newsgroups).
- **Training cost:** RBM pre-training of each layer, then fine-tuning by conjugate gradients on
  mini-batches.
- **Results:** MNIST 784-1000-500-250-30: average squared reconstruction error 3.00 per test image,
  against 8.01 for logistic PCA and 13.87 for PCA with 30 components.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Autoassociative network | 1986 | Shallow encoder-decoder trained by backpropagation (8-3-8 encoder problem; Kramer's nonlinear PCA 1991) | [Multilayer perceptron](multilayer-perceptron.md) |
| Sparse autoencoder | 2006 | Sparsity penalty on the code instead of a narrow bottleneck; k-sparse autoencoders keep the k largest activations | — |
| Denoising autoencoder | 2008 | Reconstructs the clean input from a corrupted one; stacked denoising autoencoders for pre-training | — |
| Contractive autoencoder | 2011 | Penalizes the Frobenius norm of the encoder Jacobian | — |
| Convolutional autoencoder | 2011 | Convolutions and pooling in encoder, (transposed) convolutions in decoder | — |
| Variational autoencoder | 2013 | Probabilistic code with a prior, trained by the evidence lower bound | [VAE](vae.md) |
| Vector-quantized autoencoder | 2017 | Discrete codes from a learned codebook | [VQ-VAE](vq-vae.md) |
| Masked autoencoder | 2021 | Reconstructs masked image patches with a ViT encoder | [MAE](mae.md) |
| Sparse autoencoder for interpretability | 2023 | Wide, sparse dictionary trained on language model activations | — |

## Lineage

- **Predecessors:** [Multilayer perceptron](multilayer-perceptron.md) autoassociators, PCA,
  restricted Boltzmann machines and deep belief networks (Hinton, Osindero, Teh 2006).
- **Successors:** [VAE](vae.md), [VQ-VAE](vq-vae.md), [VQGAN](vqgan.md), [MAE](mae.md),
  [BEiT](beit.md), [U-Net](u-net.md) encoder-decoders; the encoder-decoder pattern of
  [Seq2seq](seq2seq.md).

## Strengths and weaknesses

### Strengths

- Learns nonlinear, low-dimensional codes from unlabeled data; much better reconstructions than
  PCA at the same code size.
- Simple objective and architecture; the encoder gives fast codes for new inputs.
- Flexible: the same scheme fits images, text, audio, graphs and tabular data.

### Weaknesses

- The code space has no prior, so sampling from it does not give realistic data, unlike a
  [VAE](vae.md) or [GAN](gan.md).
- Pixel-wise reconstruction losses favor blurry outputs and low-level detail over semantics.
- Greedy RBM pre-training is obsolete; with ReLU, normalization and Adam deep autoencoders train
  directly, so the method of the paper is mostly of historical interest.

## SiNND

```sinnd
import std.nn

layer Encoder(x: [N, I]; widths: (int...), code: int) -> (h: [N, code]) {
    """Recognition path: logistic layers that narrow down to a linear code layer."""
    for width in widths {
        x = Sigmoid(Linear(x, out=width))
    }
    h = Linear(x, out=code)
}

layer Decoder(h: [N, C]; widths: (int...), out: int) -> (y: [N, out]) {
    """Generative path: logistic layers that widen back to the input size."""
    for width in widths {
        h = Sigmoid(Linear(h, out=width))
    }
    y = Sigmoid(Linear(h; out))
}

model Autoencoder(x: [N, 784]; widths: (int...) = (1000, 500, 250), code: int = 30)
    -> (h: [N, code], reconstruction: [N, 784]) {
    """784-1000-500-250-30 deep autoencoder of the MNIST digits (Hinton and Salakhutdinov 2006)."""
    h = Encoder(x; widths, code)
    let reversed = for index in 0:len(widths) {
        yield widths[len(widths) - 1 - index]
    }
    reconstruction = Decoder(h, widths=reversed, out=784)
}
```

- **Fidelity:** faithful: the MNIST autoencoder after fine-tuning, with untied encoder and decoder
  weights and a linear code layer; 2,837,314 parameters. The RBM pre-training, which only
  initializes the weights, is left out.
- **Std ops:** `Linear`, `Sigmoid`.
- **Local layers:** `Encoder`, `Decoder`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Geoffrey E. Hinton, Ruslan R. Salakhutdinov, "Reducing the dimensionality of data
  with neural networks", Science 313(5786), 504-507, 2006. <https://doi.org/10.1126/science.1127647>
- **Code:** Matlab code of the paper <https://www.cs.toronto.edu/~hinton/MatlabForSciencePaper.html>
- **Reference implementation:** "Building autoencoders in Keras"
  <https://blog.keras.io/building-autoencoders-in-keras.html>
- **Further reading:** Baldi and Hornik, "Neural networks and principal component analysis:
  learning from examples without local minima", Neural Networks 1989,
  <https://doi.org/10.1016/0893-6080(89)90014-2>; Vincent et al., "Extracting and composing robust
  features with denoising autoencoders", ICML 2008, <https://doi.org/10.1145/1390156.1390294>;
  Rifai et al., "Contractive auto-encoders: explicit invariance during feature extraction", ICML
  2011; Makhzani and Frey, "k-sparse autoencoders", 2013, <https://arxiv.org/abs/1312.5663>
