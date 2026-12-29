---
name: KAN
aliases: [Kolmogorov-Arnold network, Kolmogorov-Arnold networks]
authors: [Ziming Liu, Yixuan Wang, Sachin Vaidya, Fabian Ruehle, James Halverson, et al.]
organization: [MIT, Caltech, Northeastern University, NSF Institute for AI and Fundamental Interactions]
published: 2024-04-30
venue: ICLR 2025
field: fundamental
fields: [science]
tags: [spline, learnable-activation, interpretability, symbolic-regression, mlp-alternative]
parameters:
  KAN [784, 64, 10], grid 5: 508K
license: MIT
sinnd: faithful
---

# KAN

A network with learnable activation functions on the edges instead of fixed activations on the
nodes: every edge applies its own univariate function, a B-spline plus a SiLU base, and every node
only sums. Liu et al. (2024) derived it from the Kolmogorov-Arnold representation theorem and
showed that small KANs fit scientific functions more accurately than larger MLPs and can be
simplified into symbolic formulas.

## Purpose and applications

Built as an interpretable and parameter-efficient alternative to the
[multilayer perceptron](multilayer-perceptron.md) for AI-for-science: function fitting, solving
PDEs, rediscovering laws in knot theory and Anderson localization, and symbolic regression where
the learned edge functions are snapped to known functions. Later work puts KAN layers into
convolutional networks, transformers (KAT) and time-series and graph models.

## Key innovations

- **Learnable edge activations**: a layer from `I` to `O` nodes has `I · O` functions
  `φ(x) = w_b SiLU(x) + w_s Σ c_i B_i(x)` on a grid of `G` intervals with splines of order `k`;
  nodes add their incoming edges. Stacking such layers generalizes the two-layer
  Kolmogorov-Arnold representation to arbitrary depth and width.
- **Grid extension**: the spline grid is refined during training (fine-graining), which raises
  accuracy without retraining from scratch and gives scaling laws in the grid size.
- **Interpretability tools**: sparsity regularization, pruning of weak edges and symbolic snapping
  of edge functions turn a trained KAN into a closed-form expression.

## Architecture

Each KAN layer evaluates the B-spline bases of every input on its knot grid (Cox-de Boor
recursion), multiplies them with per-edge coefficients and adds a SiLU branch; there are no
biases. Reference variant: the MNIST example of efficient-kan, `KAN([784, 64, 10])` with grid
size 5 and cubic splines.

| Stage | Operation | Output shape |
|---|---|---|
| Input | flattened digit | `[N, 784]` |
| B-spline bases | 8 cubic bases per input on 12 knots | `[N, 784, 8]` |
| KAN layer 1 | SiLU branch plus spline branch, 784 x 64 edges | `[N, 64]` |
| KAN layer 2 | 64 x 10 edges | `[N, 10]` |
| Output | class logits | `[N, 10]` |

## Features

- Small inputs of a few to a few hundred features; each edge function can be plotted.
- Accuracy is tuned by the grid size `G` and refined by grid extension after training starts.
- Parameters per edge `G + k + 2` (efficient-kan), so a KAN of the same shape has about 10x the
  parameters of an MLP; the paper's point is that much smaller shapes suffice.
- Inputs should be scaled to the grid range (`[-1, 1]`); grid updates adapt the knots to the data.

## Compute and data

- **Training data:** synthetic special functions and Feynman equations, PDE solutions, knot
  invariants; MNIST in the efficient-kan example.
- **Training cost:** small; the paper trains its models with LBFGS.
- **Results:** on a 2-D Poisson equation a 2-layer width-10 KAN is about 100 times more accurate
  (MSE 1e-7 against 1e-5) than a 4-layer width-100 MLP with about 100 times fewer parameters
  (paper, Section 3.4).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| efficient-kan | 2024 | B-spline bases computed for all edges as one matrix product; the reference variant | — |
| FastKAN | 2024 | Gaussian radial basis functions instead of B-splines | — |
| ChebyKAN, FourierKAN | 2024 | Chebyshev polynomials or Fourier series as edge functions | — |
| KAN 2.0 (MultKAN) | 2024 | Multiplication nodes, science-oriented tooling | — |
| Convolutional KAN | 2024 | Kernels made of KAN edge functions | — |
| Kolmogorov-Arnold Transformer (KAT) | 2024 | Group-rational KAN layers replace the transformer MLP | — |

## Lineage

- **Predecessors:** [multilayer perceptron](multilayer-perceptron.md), Kolmogorov-Arnold
  representation theorem (1957), spline networks and learnable activations (adaptive
  piecewise-linear units).
- **Successors:** KAN 2.0, KAT, KAN layers in convolutional, time-series and graph models.

## Strengths and weaknesses

### Strengths

- Interpretable: edge functions can be visualized, pruned and replaced by symbolic formulas.
- Accurate on smooth, compositional scientific functions with few parameters.
- Grid extension allows continual refinement of a trained model.

### Weaknesses

- Slow: spline evaluation is far less hardware-friendly than a matrix product; training is about
  10x slower than an MLP of the same parameter count.
- On standard machine learning tasks (vision, language) KANs show no clear advantage over MLPs at
  equal parameters or compute.
- Sensitive to the input range and grid choice; spline coefficients outside the grid are unused.

## SiNND

```sinnd
import std.nn

layer KANLinear(x: [N, I]; out: int, grid_size: int = 5, order: int = 3) -> (y: [N, out]) {
    """KAN layer: a learnable function φ(x) = w_b SiLU(x) + w_s spline(x) on every edge."""
    state grid: [I, grid_size + 2order + 1]
    """Knots per input, uniform on [-1, 1] and extended by `order` knots on each side."""
    param base_weight: [I, out]
    param spline_weight: [I, grid_size + order, out]
    """B-spline coefficients c_i of every edge."""
    param spline_scaler: [I, 1, out]
    v = Unsqueeze(x, axis=-1)
    bases = Where((v .>= grid[:, 0:-1]) .& (v .< grid[:, 1:end]), 1.0, 0.0)
    for k in 1:order + 1 {                                       # Cox-de Boor recursion
        left = (v .- grid[:, 0:-(k + 1)]) ./ (grid[:, k:-1] .- grid[:, 0:-(k + 1)])
        right = (grid[:, k + 1:end] .- v) ./ (grid[:, k + 1:end] .- grid[:, 1:-k])
        bases = left .* bases[:, :, 0:-1] .+ right .* bases[:, :, 1:end]
    }
    let B = I * (grid_size + order)
    spline = Reshape(bases, [N, B]) * Reshape(spline_weight .* spline_scaler, [B, out])
    y = SiLU(x) * base_weight + spline
}

model KolmogorovArnoldNetwork(image: [N, 1, 28, 28]; widths: (int...) = (784, 64, 10))
    -> (logits: [N, widths[-1]]) {
    """KAN [784, 64, 10] for MNIST of efficient-kan, grid 5, cubic splines."""
    x = Flatten(image)
    for width in widths[1:end] {
        x = KANLinear(x, out=width)
    }
    logits = x
}
```

- **Fidelity:** faithful: `KAN([784, 64, 10])` of efficient-kan with its defaults (grid 5, order 3,
  SiLU base, standalone spline scaler), 508,160 parameters plus the knot grids as state (10,176
  values). Weights are stored as `[in, out]`, transposed against PyTorch. Grid updates and
  regularization are training procedures and not part of the graph.
- **Std ops:** `Where`, `Reshape`, `SiLU`, `Flatten`, `Unsqueeze`.
- **Local layers:** `KANLinear`.
- **ONNX:** exports with `sinnd-onnx`; with `--weights random` the knot grid is random as well, so
  onnxruntime gives finite outputs only after setting the grid to the uniform knots.

## References

- **Paper:** Ziming Liu, Yixuan Wang, Sachin Vaidya, Fabian Ruehle, James Halverson, Marin
  Soljačić, Thomas Y. Hou, Max Tegmark, "KAN: Kolmogorov-Arnold networks", ICLR 2025.
  <https://arxiv.org/abs/2404.19756>
- **Code:** <https://github.com/KindXiaoming/pykan>
- **Reference implementation:** efficient-kan <https://github.com/Blealtan/efficient-kan>
- **Further reading:** Liu et al., "KAN 2.0: Kolmogorov-Arnold networks meet science", 2024,
  <https://arxiv.org/abs/2408.10205>; Yang and Wang, "Kolmogorov-Arnold transformer", ICLR 2025,
  <https://arxiv.org/abs/2409.10594>
