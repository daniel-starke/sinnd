---
name: Multilayer perceptron
aliases: [MLP, Feedforward neural network, Fully connected network]
authors: [David E. Rumelhart, Geoffrey E. Hinton, Ronald J. Williams]
organization: [University of California San Diego, Carnegie Mellon University]
published: 1986-10-09
venue: Nature 1986
field: fundamental
fields: [tabular, vision/classification, recommendation, science]
tags: [mlp, fully-connected, backpropagation, sigmoid, feedforward]
parameters:
  Family trees network (1986): 630
  784-300-10 (MNIST): 238.5K
  784-300-100-10 (MNIST): 266.6K
sinnd: simplified
---

# Multilayer perceptron

A stack of fully connected layers with a nonlinear activation between them, trained end to end by
backpropagation of errors. Rumelhart, Hinton and Williams showed in 1986 that its hidden units
learn useful internal representations, which made it the starting point of modern deep learning.

## Purpose and applications

Built to learn mappings that a single-layer perceptron cannot represent (XOR, parity, symmetry)
by training hidden units with gradient descent instead of hand-designed features. Today the MLP is
the standard model for tabular data and small regression tasks, the classifier head of most
vision and language models, the feed-forward sublayer of every [Transformer](transformer.md)
block, the tower of recommender systems and the function approximator of physics-informed
networks, neural fields and reinforcement learning value and policy networks.

## Key innovations

- **Backpropagation through hidden layers**: the error derivative of the output is propagated
  backwards with the chain rule, so every weight, including those of hidden units, gets its
  gradient in one backward pass at the cost of about one forward pass.
- **Learned internal representations**: hidden units with a differentiable squashing function
  (the logistic sigmoid) discover task features themselves, such as the nationality and
  generation units of the family trees network.

## Architecture

Each layer computes `y = f(x W + b)`: an affine map followed by an elementwise nonlinearity. The
1986 networks used logistic units everywhere and a squared error; modern MLPs use ReLU or GELU in
the hidden layers and a linear output with a softmax cross-entropy loss. Reference variant:
784-300-100-10 MNIST classifier, the fully connected baseline of LeCun et al. (1998).

| Stage | Operation | Output shape |
|---|---|---|
| Input | flattened 28x28 image | `[N, 784]` |
| Hidden 1 | fully connected, sigmoid | `[N, 300]` |
| Hidden 2 | fully connected, sigmoid | `[N, 100]` |
| Output | fully connected | `[N, 10]` |

## Features

- Fixed-size vector input; no notion of spatial or temporal structure, so images and sequences
  must be flattened or summarized first.
- Universal approximator (Cybenko 1989, Hornik 1991): one hidden layer of enough units
  approximates any continuous function on a compact set.
- Plain matrix multiplications; the fastest model per parameter on every accelerator and easy to
  quantize.

## Compute and data

- **Training data:** the 1986 paper used small synthetic tasks: mirror symmetry of 6-bit inputs
  (6-2-1 network) and the family trees task (104 triples of two isomorphic families of 12
  people, 24-6-12-6-24 network with a 12-unit relation input).
- **Training cost:** full-batch gradient descent with momentum; the family trees network trained
  for 1500 sweeps.
- **Results:** 784-300-100-10: 3.05% test error on MNIST, 784-300-10: 4.7% (LeCun et al. 1998,
  without distortions).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Perceptron | 1958 | Single layer of threshold units, perceptron learning rule (Rosenblatt) | — |
| ReLU MLP | 2010 | Rectified linear hidden units, softmax cross-entropy, dropout (2012) | — |
| Residual MLP | 2015 | Identity shortcuts and normalization between blocks, as in ResNet | [ResNet](resnet.md) |
| Transformer feed-forward | 2017 | Two-layer MLP with 4x expansion applied per token | [Transformer](transformer.md) |
| SwiGLU / GeGLU MLP | 2020 | Gated hidden layer `(x W) ⊙ act(x V)` | — |
| MLP-Mixer | 2021 | MLPs applied alternately across tokens and channels | [MLP-Mixer](mlp-mixer.md) |
| KAN | 2024 | Learnable univariate functions on the edges instead of fixed activations | [KAN](kolmogorov-arnold-network.md) |

## Lineage

- **Predecessors:** Perceptron (Rosenblatt 1958), ADALINE / MADALINE (Widrow and Hoff 1960),
  reverse-mode differentiation (Linnainmaa 1970, Werbos 1974).
- **Successors:** [LeNet](lenet.md) (weight sharing), [Autoencoder](autoencoder.md),
  [Simple recurrent network](elman-rnn.md), the feed-forward sublayer of the
  [Transformer](transformer.md), [MLP-Mixer](mlp-mixer.md), [KAN](kolmogorov-arnold-network.md).

## Strengths and weaknesses

### Strengths

- Simplest trainable deep model; few hyper-parameters and works on any fixed-size vector.
- Dense matrix products run at peak throughput on CPUs, GPUs and NPUs.
- Strong baseline for tabular data, small regression problems and as a head on learned features.

### Weaknesses

- No inductive bias for images or sequences: far more parameters and data than
  [LeNet](lenet.md)-style CNNs or recurrent models need for the same accuracy.
- Deep sigmoid MLPs suffer from vanishing gradients; depth needs ReLU, normalization or
  residual connections.
- On tabular data often beaten by gradient-boosted trees without careful tuning.

## SiNND

```sinnd
import std.nn

layer HiddenLayer(x: [N, I]; units: int, act: layer = Sigmoid) -> (y: [N, units]) {
    """Fully connected layer: weighted sum of the inputs plus a bias, then a squashing function."""
    y = act(Linear(x, out=units))
}

model MultilayerPerceptron(x: [N, 784]; widths: (int...) = (300, 100), classes: int = 10)
    -> (logits: [N, classes]) {
    """784-300-100-10 network of logistic units, the MNIST baseline of LeCun et al. (1998)."""
    for width in widths {
        x = HiddenLayer(x, units=width)
    }
    logits = Linear(x, out=classes)
}
```

- **Fidelity:** simplified: a generic MLP of logistic hidden units at the size of the
  784-300-100-10 baseline (266,610 parameters); the output is left linear (logits) instead of
  logistic units with squared error. `widths` gives any depth, `act=ReLU` the modern form. The
  family trees network of the paper is the same layer stacked as 24-6-12-6-24 with a second
  12-6 input branch.
- **Std ops:** `Linear`, `Sigmoid`.
- **Local layers:** `HiddenLayer`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** David E. Rumelhart, Geoffrey E. Hinton, Ronald J. Williams, "Learning
  representations by back-propagating errors", Nature 323, 533-536, 1986.
  <https://doi.org/10.1038/323533a0>
- **Code:** none published with the paper.
- **Reference implementation:** scikit-learn `MLPClassifier`
  <https://scikit-learn.org/stable/modules/neural_networks_supervised.html>; PyTorch MNIST example
  <https://github.com/pytorch/examples/tree/main/mnist>
- **Further reading:** Rosenblatt, "The perceptron: a probabilistic model for information storage
  and organization in the brain", Psychological Review 1958, <https://doi.org/10.1037/h0042519>;
  Rumelhart, Hinton, Williams, "Learning internal representations by error propagation", in
  Parallel Distributed Processing, Vol. 1, MIT Press 1986; Cybenko, "Approximation by
  superpositions of a sigmoidal function", Mathematics of Control, Signals and Systems 1989,
  <https://doi.org/10.1007/BF02551274>; LeCun et al., "Gradient-based learning applied to
  document recognition", Proc. IEEE 1998, <https://doi.org/10.1109/5.726791>
