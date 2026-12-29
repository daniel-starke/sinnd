---
name: CapsNet
aliases: [Capsule network, Dynamic routing between capsules]
authors: [Sara Sabour, Nicholas Frosst, Geoffrey E. Hinton]
organization: [Google Brain]
published: 2017-10-26
venue: NeurIPS 2017
field: fundamental
fields: [vision/classification]
tags: [capsules, routing-by-agreement, cnn, equivariance, reconstruction]
parameters:
  CapsNet MNIST: 8.2M
  CapsNet MNIST, without decoder: 6.8M
license: Apache-2.0
sinnd: faithful
---

# CapsNet

A network whose units are capsules, vectors whose length is the probability that an entity is
present and whose orientation encodes its pose. Sabour, Frosst and Hinton (2017) connect two
capsule layers by routing by agreement: every lower capsule predicts each upper capsule through a
learned matrix and sends its output to the upper capsules whose predictions agree. A three-layer
CapsNet reached 0.25% test error on MNIST and separated heavily overlapping digits.

## Purpose and applications

Built to keep the spatial relationships between parts and wholes that max pooling throws away, so
that a network recognizes objects from new viewpoints and segments overlapping objects. Used on
MNIST, MultiMNIST, smallNORB and affNIST, in medical imaging with small data sets, and as the
starting point of later part-whole models (matrix capsules, stacked capsule autoencoders, GLOM).
It never displaced CNNs on large-scale benchmarks.

## Key innovations

- **Vector capsules with squashing**: a capsule outputs a vector `v = |s|² / (1 + |s|²) · s / |s|`
  whose length lies in `[0, 1)`; the length is the presence, the orientation the instantiation
  parameters.
- **Routing by agreement**: predictions `û_j|i = W_ij u_i`, coupling coefficients `c_ij =
  softmax_j(b_ij)` and logits `b_ij` raised by the agreement `û_j|i · v_j`, iterated three times
  per input; it replaces pooling as the way information flows to higher layers.
- **Margin loss on capsule lengths and reconstruction regularizer**: one margin loss per class
  (`m⁺ = 0.9`, `m⁻ = 0.1`, `λ = 0.5`, so several digits can be present) plus a decoder that
  reconstructs the input from the correct capsule, weighted 0.0005.

## Architecture

A convolution produces local features, a second strided convolution groups its channels into
8-dimensional primary capsules, and dynamic routing maps them to one 16-dimensional capsule per
class; the class with the longest capsule wins. Reference variant: the MNIST CapsNet of the paper.

| Stage | Operation | Output shape |
|---|---|---|
| Input | grayscale digit | `[N, 1, 28, 28]` |
| Conv1 | 256 kernels 9x9, stride 1, ReLU | `[N, 256, 20, 20]` |
| PrimaryCaps | 32 channels of 8-D capsules, 9x9, stride 2, squash | `[N, 1152, 8]` |
| DigitCaps | routing by agreement, 3 iterations | `[N, 10, 16]` |
| Output | capsule lengths | `[N, 10]` |
| Decoder | masked capsules, FC 512, 1024, 784 sigmoid | `[N, 784]` |

## Features

- Small grayscale images; shifts of up to 2 pixels as the only augmentation.
- Equivariant pose vectors: perturbing one dimension of a digit capsule changes stroke width,
  skew or scale of the reconstruction.
- Several classes can be active at once (margin loss), which allows recognizing and
  reconstructing overlapping digits.
- Routing is iterative and memory hungry: the predictions `û` have `1152 · 10 · 16` entries per
  image.

## Compute and data

- **Training data:** MNIST (60K training images) shifted by up to 2 pixels; MultiMNIST built from
  overlapping MNIST pairs.
- **Training cost:** Adam with TensorFlow defaults and an exponentially decaying learning rate.
- **Results:** MNIST test error 0.25% (3 routing iterations, with reconstruction) against 0.39%
  of a 35.4M-parameter CNN baseline; MultiMNIST 5.2% error; CIFAR-10 10.6% error (ensemble of 7).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Transforming autoencoders | 2011 | First learned capsules with explicit pose outputs | — |
| CapsNet with 1 routing iteration | 2017 | Uniform couplings; 0.29% MNIST error | — |
| Matrix capsules with EM routing | 2018 | 4x4 pose matrices, activation scalar, EM clustering as routing | — |
| Stacked capsule autoencoders | 2019 | Unsupervised part and object capsules with set-based inference | — |
| Self-routing capsules | 2019 | Routing by a per-capsule gating network instead of agreement | — |
| Efficient-CapsNet | 2021 | Depthwise primary capsules and self-attention routing, 160K parameters | — |
| GLOM | 2021 | Columns of embeddings that agree on islands; an idea paper | — |

## Lineage

- **Predecessors:** [LeNet](lenet.md)-style CNNs, transforming autoencoders, Hinton's ideas on
  part-whole hierarchies.
- **Successors:** matrix capsules with EM routing, stacked capsule autoencoders, GLOM, slot
  attention.

## Strengths and weaknesses

### Strengths

- Pose-aware representations and better generalization to affine transformations (79% on
  affNIST against 66% of a CNN, trained without affine data).
- Handles overlapping objects through several active output capsules.
- Few parameters for its MNIST accuracy (6.8M against 35.4M for the CNN baseline).

### Weaknesses

- Routing iterations are slow and memory-heavy; it scales poorly to large images and many classes.
- Results on complex data (CIFAR-10, ImageNet) trail ordinary [ResNets](resnet.md).
- Later analyses found the benefit of the routing procedure itself small compared with uniform
  couplings.

## SiNND

```sinnd
import std.nn

layer Squash(s: [S..., D]) -> (v: [S..., D]) {
    """Squashing: keeps the orientation, maps the length into [0, 1)."""
    norm2 = Sum(s.^2, axes=-1, keepdims=true)
    v = norm2 ./ (norm2 + 1.0) .* s ./ sqrt(norm2 + 1e-9)
}

layer DynamicRouting(u: [N, I, P]; capsules: int, dim: int, iterations: int = 3)
    -> (v: [N, capsules, dim]) {
    """Routing by agreement from I capsules of dim P to `capsules` capsules of `dim`."""
    param weight: [I, capsules, dim, P]
    """Transformation matrices W_ij of every pair of lower and upper capsule."""
    prediction = Sum(weight .* Unsqueeze(Unsqueeze(u, axis=2), axis=2), axes=-1)  # û_j|i
    logits = zeros([N, I, capsules])                                              # b_ij
    v = zeros([N, capsules, dim])
    for iteration in 0:iterations {
        coupling = Softmax(logits, axis=2)                                        # c_ij
        v = Squash(Sum(Unsqueeze(coupling, axis=-1) .* prediction, axes=1))       # v_j
        if iteration < iterations - 1 {
            logits = logits + Sum(prediction .* Unsqueeze(v, axis=1), axes=-1)    # agreement
        }
    }
}

model CapsuleNetwork(image: [N, 1, 28, 28]; classes: int = 10)
    -> (lengths: [N, classes], reconstruction: [N, 784]) {
    """CapsNet for MNIST: Conv1, PrimaryCaps, DigitCaps with 3 routing iterations, decoder."""
    x = ReLU(Conv(image, out=256, kernel=9))                     # Conv1: [N, 256, 20, 20]
    x = Conv(x, out=256, kernel=9, stride=2)                     # [N, 32 * 8, 6, 6]
    let pose = 8
    primary = Squash(Rearrange(x, [N, (M, pose), H, W], [N, (M, H, W), pose]))   # PrimaryCaps
    digits = DynamicRouting(primary, capsules=classes, dim=16)     # DigitCaps: [N, 10, 16]
    lengths = sqrt(Sum(digits.^2, axes=-1))
    mask = Where(lengths .>= Max(lengths, axes=1, keepdims=true), 1.0, 0.0)
    masked = Flatten(digits .* Unsqueeze(mask, axis=-1))           # longest capsule only
    h = ReLU(Linear(ReLU(Linear(masked, out=512)), out=1024))
    reconstruction = Sigmoid(Linear(h, out=784))
}
```

- **Fidelity:** faithful: the MNIST CapsNet with 3 routing iterations and the reconstruction
  decoder, 8,215,568 parameters (6,804,224 without the decoder). The decoder masks by the longest
  capsule, as at test time; training masks by the label. The order in which the 256 PrimaryCaps
  channels are grouped into 32 capsules of 8 is a convention of the implementation. The margin and
  reconstruction losses are not part of the network.
- **Std ops:** `Conv`, `ReLU`, `Softmax`, `Rearrange`, `Sum`, `Max`, `Unsqueeze`, `Where`,
  `Flatten`, `Linear`, `Sigmoid`, `zeros`, `sqrt`.
- **Local layers:** `Squash`, `DynamicRouting`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Sara Sabour, Nicholas Frosst, Geoffrey E. Hinton, "Dynamic routing between capsules",
  NeurIPS 2017. <https://arxiv.org/abs/1710.09829>
- **Code:** <https://github.com/Sarasra/models/tree/master/research/capsules>
- **Reference implementation:** PyTorch CapsNet of Gram.AI
  <https://github.com/gram-ai/capsule-networks>
- **Further reading:** Hinton, Sabour, Frosst, "Matrix capsules with EM routing", ICLR 2018,
  <https://openreview.net/forum?id=HJWLfGWRb>; Kosiorek et al., "Stacked capsule autoencoders",
  NeurIPS 2019, <https://arxiv.org/abs/1906.06818>; Mazzia et al., "Efficient-CapsNet: capsule
  network with self-attention routing", Scientific Reports 2021,
  <https://arxiv.org/abs/2101.12491>
