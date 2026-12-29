---
name: Deep Sets
aliases: [DeepSets, Permutation-invariant network, Sum decomposition]
authors: [Manzil Zaheer, Satwik Kottur, Siamak Ravanbakhsh, Barnabás Póczos, Ruslan Salakhutdinov, et al.]
organization: [Carnegie Mellon University, Amazon Web Services]
published: 2017-03-10
venue: NeurIPS 2017
field: fundamental
fields: [vision/3d, graph]
tags: [sets, permutation-invariance, permutation-equivariance, pooling, point-cloud]
parameters:
  ModelNet40, 256 channels: 209K
  ModelNet40, 512 channels: 811K
sinnd: faithful
---

# Deep Sets

A network for inputs that are sets: every element is encoded by the same network `φ`, the codes
are pooled by a symmetric operation (sum, mean or max), and a second network `ρ` maps the pooled
code to the output, `f(X) = ρ(Σ_x φ(x))`. Zaheer et al. (2017) proved that this form represents
every permutation-invariant function and characterized the permutation-equivariant layers, giving
the template for point clouds, multiple instance learning and graph pooling.

## Purpose and applications

Built for tasks whose input is an unordered collection of variable size: point cloud
classification, estimating statistics of a sample, set expansion (which words belong with a given
set), anomaly detection in sets of images, and sums of handwritten digits. The sum-decomposition
is the readout of most [graph neural networks](gin.md), the backbone of permutation-invariant
models in physics (particle jets, energy flow networks), and the baseline that the Set
Transformer, [PointNet](pointnet.md) and attention-based set models are compared with.

## Key innovations

- **Sum decomposition theorem**: a function on sets from a countable universe is
  permutation-invariant if and only if it can be written as `ρ(Σ_x φ(x))`; for uncountable inputs
  the paper proves it for sets of fixed size.
- **Permutation-equivariant layer**: a linear layer is equivariant exactly when it has the form
  `λ I + γ 1 1ᵀ`, so every element is updated from itself and a pooled summary of the set, `y =
  σ(x Λ - pool(x) Γ)`; stacking such layers gives deep equivariant feature extractors.

## Architecture

`φ` is a stack of permutation-equivariant layers applied to all elements, a symmetric pooling
removes the set axis, and `ρ` is a small fully connected network. Reference variant: the ModelNet40
point cloud classifier of the official code (`DTanh` with `pool='max1'`): three equivariant layers
of 256 channels, each `Linear(x - max_set(x))` with tanh, max pooling over the points, and two
fully connected layers with dropout 0.5; 1000 points sampled from each object.

| Stage | Operation | Output shape |
|---|---|---|
| Input | 1000 points, standardized coordinates | `[N, 1000, 3]` |
| φ | 3 equivariant layers, 256 channels, tanh | `[N, 1000, 256]` |
| Pooling | max over the points | `[N, 256]` |
| ρ | dropout, fully connected 256, tanh | `[N, 256]` |
| Output | dropout, fully connected over the classes | `[N, 40]` |

## Features

- Input sets of any size, in any order; the output is exactly invariant (or, without the pooling,
  equivariant) under permutations.
- Elements can be points, words (embeddings), images (CNN features) or nodes; `φ` can be any
  network.
- Light: the cost is linear in the set size, unlike attention between elements.

## Compute and data

- **Training data:** ModelNet40 (9,843 training and 2,468 test CAD models of 40 classes), point
  clouds sampled from the meshes and normalized to zero mean and unit variance.
- **Training cost:** official code: 1000 epochs of Adam (learning rate 1e-3, reduced at epochs 400
  and 800), batch 64, gradient clipping at norm 5.
- **Results:** ModelNet40 accuracy 82 ± 2% with 100 points and 90 ± 0.3% with 5000 points (512
  channels).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Neural statistician | 2016 | VAE over datasets with a mean-pooled set encoder | — |
| PointNet | 2016 | Shared MLP per point, max pooling, input and feature transforms (concurrent work) | [PointNet](pointnet.md) |
| Equivariant layer with subtraction (`PermEqui1`) | 2017 | `Γ(x - pool(x))` with one weight matrix; the reference variant | — |
| Mean or sum pooling | 2017 | Mean instead of max (the default of the official code) or the sum of the theorem | — |
| Graph readout | 2018 | Sum pooling of node features as the graph-level output | [GIN](gin.md) |
| Set Transformer | 2019 | Self-attention between elements (ISAB) and pooling by multi-head attention (PMA) | — |
| Janossy pooling | 2019 | Averages a permutation-sensitive function over (sampled) orderings | — |
| Energy flow networks | 2019 | Deep sets over particles weighted by their energy, for jet physics | — |

## Lineage

- **Predecessors:** [Multilayer perceptron](multilayer-perceptron.md), pooling of
  [LeNet](lenet.md)-style CNNs, the neural statistician, Kolmogorov-Arnold representation
  arguments.
- **Successors:** Set Transformer, [PointNet](pointnet.md)++ and
  [Point Transformer](point-transformer.md), [GIN](gin.md) and
  [MPNN](mpnn.md) readouts, [Perceiver](perceiver.md) latent pooling, [TabPFN](tabpfn.md)
  set-style inputs.

## Strengths and weaknesses

### Strengths

- Exact permutation invariance by construction, for sets of any size, with a universality
  guarantee.
- Simple, fast (linear in the set size) and easy to combine with any element encoder.
- Strong baseline for point clouds, multiple instance learning and set statistics.

### Weaknesses

- Interactions between elements pass only through the pooled summary; tasks that depend on pairs
  of elements need attention (Set Transformer) or many equivariant layers.
- Universality may need a latent size at least the set size and very complex `φ` and `ρ`
  (Wagstaff et al. 2019).
- On point clouds it trails models with local neighborhoods ([PointNet](pointnet.md)++, graph
  and point transformers).

## SiNND

```sinnd
import std.nn

layer PermutationEquivariant(x: [N, M, I]; out: int) -> (y: [N, M, out]) {
    """Equivariant layer: every element minus the set maximum, then a shared affine map."""
    y = Linear(x .- Max(x, axes=1, keepdims=true); out)
}

model DeepSets(points: [N, 1000, 3]; dim: int = 256, classes: int = 40, dropout: float = 0.5)
    -> (logits: [N, classes]) {
    """ModelNet40 point cloud classifier of the official code: φ, max pooling, ρ."""
    x = points
    for layer_index in 0:3 {
        x = Tanh(PermutationEquivariant(x, out=dim))          # φ, per element: [N, 1000, dim]
    }
    pooled = Max(x, axes=1)                                   # permutation invariant: [N, dim]
    h = Tanh(Linear(Dropout(pooled, p=dropout), out=dim))     # ρ
    logits = Linear(Dropout(h, p=dropout), out=classes)
}
```

- **Fidelity:** faithful: `DTanh(256, pool='max1')` of the official PointClouds code, as run by
  its `run.py` with 1000 points; 208,680 parameters. `dim=512` with 5000 points gives the
  5000-point model (810,536). The two-matrix layer `Γ(x) - Λ(max(x))` (`PermEqui2`) is not
  shown.
- **Std ops:** `Linear`, `Max`, `Tanh`, `Dropout`.
- **Local layers:** `PermutationEquivariant`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Manzil Zaheer, Satwik Kottur, Siamak Ravanbakhsh, Barnabás Póczos, Ruslan
  Salakhutdinov, Alexander J. Smola, "Deep sets", NeurIPS 2017. <https://arxiv.org/abs/1703.06114>
- **Code:** <https://github.com/manzilzaheer/DeepSets>
- **Reference implementation:** Set Transformer repository with a Deep Sets baseline
  <https://github.com/juho-lee/set_transformer>
- **Further reading:** Lee et al., "Set transformer: a framework for attention-based
  permutation-invariant neural networks", ICML 2019, <https://arxiv.org/abs/1810.00825>; Qi et al.,
  "PointNet: deep learning on point sets for 3D classification and segmentation", CVPR 2017,
  <https://arxiv.org/abs/1612.00593>; Wagstaff et al., "On the limitations of representing functions
  on sets", ICML 2019, <https://arxiv.org/abs/1901.09006>; Murphy et al., "Janossy pooling: learning
  deep permutation-invariant functions for variable-size inputs", ICLR 2019,
  <https://arxiv.org/abs/1811.01900>
