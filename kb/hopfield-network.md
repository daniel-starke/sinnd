---
name: Hopfield network
aliases: [Hopfield net, Associative memory, Modern Hopfield network, Dense associative memory]
authors: [John J. Hopfield]
organization: [California Institute of Technology, Bell Laboratories]
published: 1982-04
venue: PNAS 1982
field: fundamental
fields: [sequence]
tags: [associative-memory, recurrent, energy-based, hebbian, attention]
parameters:
  Classical, 100 units: 4.95K
sinnd: simplified
---

# Hopfield network

A recurrent network of binary units with symmetric weights whose dynamics descend an energy
function, so that stored patterns become attractors: started from a partial or noisy pattern, the
network settles on the closest stored memory. Modern Hopfield networks (2020) replace the quadratic
energy by an exponential one, store exponentially many patterns, and their update rule is the
attention of the [Transformer](transformer.md).

## Purpose and applications

Hopfield's 1982 paper modeled content-addressable memory and showed how collective computation
emerges from many simple units, bringing the methods of statistical physics (spin glasses) to
neural networks. The classical network was used for associative recall, pattern completion and
combinatorial optimization (the 1985 traveling salesman network with graded units). Modern
Hopfield layers serve as differentiable memories and pooling layers, for example for multiple
instance learning on immune repertoires (DeepRC), and they explain attention as one step of
associative retrieval. Hopfield shared the 2024 Nobel Prize in Physics with Geoffrey Hinton for
this line of work.

## Key innovations

- **Energy function**: with symmetric weights `T_ij = T_ji` and no self-connections, every
  asynchronous update lowers `E = -½ Σ T_ij V_i V_j`, so the dynamics always converge to a fixed
  point.
- **Memories as attractors**: Hebbian weights `T_ij = Σ_s ξ_i^s ξ_j^s` make the stored patterns
  local minima of the energy; recall works from corrupted inputs, with a capacity of about
  `0.14 N` patterns for `N` units.
- **Modern Hopfield networks** (Krotov and Hopfield 2016; Ramsauer et al. 2020): a log-sum-exp
  energy over continuous states gives the update `ξ ← X softmax(β Xᵀ ξ)`, which retrieves a
  pattern in one step, has exponential capacity in the dimension, and equals transformer attention
  when the stored patterns are keys and values.

## Architecture

`N` fully connected units with states `±1` (Hopfield used `0, 1`, which is equivalent). The
weights store `P` patterns `ξ^s` by the Hebbian rule. A unit flips to the sign of its local field
`Σ_j T_ij s_j`; Hopfield updated units one at a time in random order. The modern network keeps the
stored patterns `X` as a matrix and computes the new state as a softmax-weighted average of them.
Reference variant: 100 units, 10 stored patterns (below the capacity of 14).

| Stage | Operation | Output shape |
|---|---|---|
| Input | probe pattern, ±1 | `[N, 100]` |
| Memory | stored patterns ξ | `[10, 100]` |
| Weights | Hebbian `Xᵀ X / D`, zero diagonal | `[100, 100]` |
| Recall, classical | repeated sign updates | `[N, 100]` |
| Recall, modern | `softmax(β ξ Xᵀ) X`, one step | `[N, 100]` |

## Features

- Content-addressable: recall by any sufficiently large part of a pattern, robust to noise.
- No training by gradient descent in the classical form: storing a pattern is one Hebbian update.
- The modern form is differentiable and works on continuous vectors; the `hopfield-layers` library
  provides `Hopfield`, `HopfieldPooling` and `HopfieldLayer` modules for PyTorch.

## Compute and data

- **Training data:** none; the patterns are written into the weights (classical) or kept as a
  matrix (modern).
- **Training cost:** one outer product per stored pattern; recall costs `O(N²)` per sweep.
- **Results:** Hopfield's simulations recalled about `0.15 N` random patterns before errors became
  severe; Amit, Gutfreund and Sompolinsky (1985) derived the capacity `0.138 N`. Modern Hopfield
  networks store a number of patterns exponential in the dimension.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Continuous (graded response) Hopfield network | 1984 | Sigmoid units with continuous-time dynamics; used for optimization | — |
| Boltzmann machine | 1985 | Stochastic units and hidden units, learned by maximum likelihood | — |
| Synchronous updates (Little model) | 1974 | All units update at once; may oscillate between two states; used in the SiNND block | — |
| Dense associative memory | 2016 | Polynomial interaction energy, capacity grows as `N^(n-1)` | — |
| Exponential associative memory | 2017 | Exponential energy, exponential capacity for binary patterns (Demircigil et al.) | — |
| Modern Hopfield network | 2020 | Continuous states, log-sum-exp energy, update = attention (Ramsauer et al.) | — |
| Transformer attention | 2017 | One modern Hopfield step with learned projections of queries, keys and values | [Transformer](transformer.md) |

## Lineage

- **Predecessors:** Hebbian learning, the associative memories of Kohonen and Anderson (1972),
  Little's model (1974), Ising spin glasses.
- **Successors:** Boltzmann machines and restricted Boltzmann machines (pre-training of the
  [autoencoder](autoencoder.md)), [Neural Turing Machine](neural-turing-machine.md) and
  [memory networks](memory-network.md) as differentiable memories, [Transformer](transformer.md)
  attention, [Titans](titans.md) and other associative-memory views of sequence models.

## Strengths and weaknesses

### Strengths

- Guaranteed convergence through the energy function, with a clear physical interpretation.
- Robust pattern completion from partial or noisy cues, with no gradient training.
- The modern form retrieves in one step, stores exponentially many patterns and drops into deep
  networks as a layer.

### Weaknesses

- Classical capacity is low (about `0.14 N`) and correlated patterns interfere; spurious mixture
  states become attractors.
- `N²` weights for `N` units and slow iterative recall.
- Binary and symmetric by construction; the classical network has no hidden units and cannot
  learn features, unlike a Boltzmann machine or a [multilayer perceptron](multilayer-perceptron.md).

## SiNND

```sinnd
import std.nn

layer HebbianRecall(probe: [N, D], patterns: [P, D]; steps: int) -> (s: [N, D]) {
    """Classical network: Hebbian weights from the stored patterns, then sign updates."""
    weight = patterns' * patterns / D
    s = probe
    for step in 0:steps {
        field = s * weight - s * P / D              # without self-connections, T_ii = 0
        s = Where(field .>= 0.0, 1.0, -1.0)         # synchronous update of all units
    }
}

layer HopfieldRetrieval(probe: [N, D], patterns: [P, D]; beta: float, steps: int = 1)
    -> (s: [N, D]) {
    """Modern continuous network: softmax over the pattern similarities, one step converges."""
    s = probe
    for step in 0:steps {
        s = Softmax(beta * s * patterns', axis=-1) * patterns
    }
}

model HopfieldNetwork(probe: [N, 100]; patterns: int = 10, steps: int = 5)
    -> (classical: [N, 100], modern: [N, 100]) {
    """Recall of a probe from 10 stored patterns of 100 bipolar units, classical and modern."""
    state memory: [patterns, 100]
    """The stored patterns ξ as rows, entries ±1."""
    classical = HebbianRecall(probe, memory; steps)
    modern = HopfieldRetrieval(probe, memory, beta=0.1)
}
```

- **Fidelity:** simplified: the classical network updates all units at once (Little's synchronous
  rule) for a fixed number of steps, instead of Hopfield's asynchronous updates until a fixed
  point; the self-connections are removed by subtracting `P / D` per unit, which is the diagonal
  for bipolar patterns. The weights are computed from the stored patterns (a `state`), so the
  block has no learned parameters; the 4,950 free weights of the parameter count are the upper
  triangle of the symmetric matrix. The modern retrieval is the `Hopfield` update of Ramsauer et
  al. without the learned projections.
- **Std ops:** `Where`, `Softmax`.
- **Local layers:** `HebbianRecall`, `HopfieldRetrieval`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime); the stored patterns
  become an initializer.

## References

- **Paper:** John J. Hopfield, "Neural networks and physical systems with emergent collective
  computational abilities", PNAS 79(8), 2554-2558, 1982. <https://doi.org/10.1073/pnas.79.8.2554>
- **Code:** modern Hopfield layers of Ramsauer et al. <https://github.com/ml-jku/hopfield-layers>
- **Reference implementation:** Neuronal Dynamics exercises, Hopfield network
  <https://neuronaldynamics-exercises.readthedocs.io/en/latest/exercises/hopfield-network.html>
- **Further reading:** Hopfield, "Neurons with graded response have collective computational
  properties like those of two-state neurons", PNAS 1984, <https://doi.org/10.1073/pnas.81.10.3088>;
  Amit, Gutfreund, Sompolinsky, "Storing infinite numbers of patterns in a spin-glass model of
  neural networks", Physical Review Letters 1985, <https://doi.org/10.1103/PhysRevLett.55.1530>;
  Krotov and Hopfield, "Dense associative memory for pattern recognition", NeurIPS 2016,
  <https://arxiv.org/abs/1606.01164>; Ramsauer et al., "Hopfield networks is all you need", ICLR
  2021, <https://arxiv.org/abs/2008.02217>
