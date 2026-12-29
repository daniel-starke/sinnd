---
name: LeNet-5
aliases: [LeNet, LeNet-1, LeNet-4]
authors: [Yann LeCun, Léon Bottou, Yoshua Bengio, Patrick Haffner]
organization: [AT&T Labs-Research, Université de Montréal]
published: 1998-11
venue: Proceedings of the IEEE 1998
field: vision/classification
fields: [fundamental]
tags: [cnn, convolution, subsampling, weight-sharing, rbf, handwriting]
parameters:
  LeNet-5: 60K
compute:
  LeNet-5: 0.34 MMACs @ 32²
sinnd: faithful
---

# LeNet-5

A seven-layer convolutional network that alternates convolutions with shared weights and
subsampling layers, followed by fully connected layers. It read handwritten digits on bank checks
in production in the 1990s and set the conv-pool-fc template that every later CNN follows.

## Purpose and applications

Built to recognize isolated handwritten characters directly from pixels, without hand-designed
feature extraction, and to be trained end to end inside a larger document recognition system
(graph transformer networks for check reading). LeNet-5 and its predecessors processed a large
share of US checks around 2000. Today it is the classic teaching example of a CNN, a smoke test
for frameworks and compilers, and a small model for MNIST-style tasks on microcontrollers.

## Key innovations

- **Convolution with shared weights**: every unit of a feature map applies the same 5x5 kernel to
  its receptive field, so the layer detects a feature anywhere in the image with few parameters
  (C1: 156 parameters for 122,304 connections).
- **Subsampling layers**: averaging 2x2 neighbourhoods, with one trainable coefficient and bias per
  map, halves the resolution and makes the features tolerant to small shifts and distortions.
- **Hierarchy of local features**: alternating convolution and subsampling grows the receptive
  field layer by layer; C5 already sees the whole 32x32 input.
- **Sparse connection table in C3**: each of the 16 C3 maps sees only 3, 4 or 6 of the 6 S2 maps,
  which breaks the symmetry between maps and keeps the connection count low.

## Architecture

The 32x32 input (a 28x28 digit centered in a larger field) passes C1 (6 maps of 5x5
convolutions), S2 (subsampling), C3 (16 maps with the connection table), S4 (subsampling),
C5 (120 maps of 5x5 convolutions, which reduce to 1x1) and the fully connected F6 (84 units).
All of these use the squashing function `f(a) = 1.7159 tanh(2/3 a)`. The output layer has one
Euclidean radial basis function unit per class: `y_i = Σ_j (x_j - w_ij)²`, whose weights are fixed
+1/-1 7x12 bitmaps of the characters; the smallest penalty wins. Reference variant: LeNet-5.

| Stage | Operation | Output shape |
|---|---|---|
| Input | grayscale image, background -0.1, ink 1.175 | `[N, 1, 32, 32]` |
| C1 | conv 5x5, 6 maps, squashing | `[N, 6, 28, 28]` |
| S2 | 2x2 subsampling, coefficient and bias per map, squashing | `[N, 6, 14, 14]` |
| C3 | conv 5x5, 16 maps with connection table, squashing | `[N, 16, 10, 10]` |
| S4 | 2x2 subsampling, squashing | `[N, 16, 5, 5]` |
| C5 | conv 5x5, 120 maps, squashing | `[N, 120]` |
| F6 | fully connected, 84 units, squashing | `[N, 84]` |
| Output | Euclidean RBF units | `[N, 10]` |

## Features

- Grayscale 32x32 input; robust to translation, scaling, squeezing and moderate noise.
- The RBF output with the 7x12 bitmap code lets the network reject non-characters (large
  penalties for every class), which the check reader needs for segmentation.
- 60,000 trainable parameters; tiny by today's standards, runs on any CPU or microcontroller.

## Compute and data

- **Training data:** MNIST, 60,000 training and 10,000 test images of 28x28 digits, built for the
  paper from NIST SD-1 and SD-3; a second run added 540,000 distorted copies.
- **Training cost:** 20 passes over the training set with a stochastic diagonal Levenberg-Marquardt
  method; 340,908 connections, about 0.34 million multiply-adds per image.
- **Results:** LeNet-5: 0.95% test error on MNIST, 0.8% with distorted training images; LeNet-1:
  1.7%; LeNet-4: 1.1%; boosted LeNet-4: 0.7%.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| LeNet (zip codes) | 1989 | Three hidden layers of shared-weight convolutions on 16x16 inputs, trained by backpropagation | — |
| LeNet-1 | 1990 | 28x28 input, two convolution and subsampling stages of 4 and 12 maps | — |
| LeNet-4 | 1995 | 32x32 input, 4, 16 and 120 maps, about 17,000 parameters | — |
| Boosted LeNet-4 | 1998 | Three LeNet-4 networks combined by boosting | — |
| Modern LeNet-5 | — | Max pooling, ReLU, full C3 connectivity, softmax output (common in tutorials) | — |
| AlexNet | 2012 | Much deeper and wider CNN with ReLU, dropout and GPU training on ImageNet | [AlexNet](alexnet.md) |

## Lineage

- **Predecessors:** Neocognitron (Fukushima 1980, local features and pooling without
  backpropagation), [Multilayer perceptron](multilayer-perceptron.md) (backpropagation), time-delay
  neural networks (Waibel 1989, shared weights over time).
- **Successors:** [AlexNet](alexnet.md), [VGG](vgg.md), [Network in Network](network-in-network.md),
  [ResNet](resnet.md) and every later CNN.

## Strengths and weaknesses

### Strengths

- Very few parameters thanks to weight sharing; far better than a fully connected
  [MLP](multilayer-perceptron.md) of similar size on digits (0.95% versus 3.05% error).
- Built-in tolerance to translation and small distortions through convolution and subsampling.
- Trivial to run anywhere; still a useful sanity check model.

### Weaknesses

- Too shallow and narrow for natural images; scaled-up successors such as [AlexNet](alexnet.md)
  needed ReLU, dropout and GPUs to train.
- Saturating tanh units and the hand-crafted RBF output and C3 table are outdated; max pooling and
  softmax train faster.
- Small grayscale input only; no batch normalization or residual connections.

## SiNND

```sinnd
import std.nn

@collapsed
layer Squash(x: [S...]) -> (y: [S...]) {
    """Scaled hyperbolic tangent `A tanh(S a)` with A = 1.7159 and S = 2/3."""
    y = 1.7159 * tanh(x / 1.5)
}

layer Subsampling(x: [N, C, H, W]) -> (y: [N, C, H / 2, W / 2]) {
    """Sum of each 2x2 neighbourhood times a trainable coefficient plus a trainable bias."""
    param coefficient: [C, 1, 1]
    param bias: [C, 1, 1]
    y = Squash(AvgPool(x, kernel=2, stride=2) * 4 .* coefficient .+ bias)
}

layer SparseConvolution(x: [N, 6, H, W]) -> (y: [N, 16, H - 4, W - 4]) {
    """C3: each of the 16 maps sees only the S2 maps of its column of Table I."""
    let table = ((0, 1, 2), (1, 2, 3), (2, 3, 4), (3, 4, 5), (4, 5, 0), (5, 0, 1),
                 (0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5), (3, 4, 5, 0), (4, 5, 0, 1),
                 (5, 0, 1, 2), (0, 1, 3, 4), (1, 2, 4, 5), (0, 2, 3, 5), (0, 1, 2, 3, 4, 5))
    maps = for inputs in table {
        yield Conv(Gather(x, const(inputs), axis=1), out=1, kernel=5)
    }
    y = Squash(Concat(maps..., axis=1))
}

model LeNet(img: [N, 1, 32, 32]; classes: int = 10) -> (penalties: [N, classes]) {
    """LeNet-5 digit recognizer with Euclidean RBF output units."""
    x = Squash(Conv(img, out=6, kernel=5))           # C1: [N, 6, 28, 28]
    x = Subsampling(x)                                 # S2: [N, 6, 14, 14]
    x = SparseConvolution(x)                           # C3: [N, 16, 10, 10]
    x = Subsampling(x)                                 # S4: [N, 16, 5, 5]
    x = Flatten(Squash(Conv(x, out=120, kernel=5)))  # C5: [N, 120]
    x = Squash(Linear(x, out=84))                      # F6: [N, 84]
    state prototypes: [classes, 84]
    """Fixed +1/-1 7x12 bitmaps of the characters, one row per class."""
    penalties = Sum((Unsqueeze(x, axis=1) .- prototypes).^2, axes=-1)
}
```

- **Fidelity:** faithful: LeNet-5 of the paper with the C3 connection table of Table I, trainable
  subsampling coefficients and the Euclidean RBF output; 60,000 trainable parameters
  (C1 156, S2 12, C3 1,516, S4 32, C5 48,120, F6 10,164) and the 840 fixed RBF weights as
  `state`. The RBF bitmaps themselves are not spelled out.
- **Std ops:** `Conv`, `AvgPool`, `Gather`, `Concat`, `Flatten`, `Linear`, `Unsqueeze`, `Sum`,
  `tanh`.
- **Local layers:** `Squash`, `Subsampling`, `SparseConvolution` (a grouped convolution cannot
  express the overlapping input sets of C3).
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Yann LeCun, Léon Bottou, Yoshua Bengio, Patrick Haffner, "Gradient-based learning
  applied to document recognition", Proceedings of the IEEE 86(11), 2278-2324, 1998.
  <https://doi.org/10.1109/5.726791>
- **Code:** none published; the MNIST database of the paper:
  <https://yann.lecun.com/exdb/mnist/>
- **Reference implementation:** Dive into Deep Learning, "Convolutional Neural Networks (LeNet)"
  (modernized LeNet-5) <https://d2l.ai/chapter_convolutional-neural-networks/lenet.html>
- **Further reading:** LeCun et al., "Backpropagation applied to handwritten zip code
  recognition", Neural Computation 1989, <https://doi.org/10.1162/neco.1989.1.4.541>; Fukushima,
  "Neocognitron", Biological Cybernetics 1980, <https://doi.org/10.1007/BF00344251>
