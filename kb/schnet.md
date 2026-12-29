---
name: SchNet
authors: [Kristof T. Schütt, Pieter-Jan Kindermans, Huziel E. Sauceda, Stefan Chmiela, Alexandre Tkatchenko, et al.]
organization: [Technische Universität Berlin, Fritz-Haber-Institut, University of Luxembourg, Max-Planck-Institut für Informatik, Korea University]
published: 2017-06-26
venue: NeurIPS 2017
field: science
fields: [graph]
tags: [graph, message-passing, molecules, force-field, continuous-convolution, radial-basis]
parameters:
  SchNet (QM9): 185K
  SchNet (MD17): 97K
  SchNet (C20): 571K
  SchNetPack (QM9): 456K
license: MIT
sinnd: faithful
---

# SchNet

SchNet predicts the energy of molecules and crystals from the elements and positions of the atoms.
Its convolution works at any distance, since a small network computes the filter from it, and all
steps are smooth, so forces follow from the energy by differentiation.

## Purpose and applications

Atoms do not lie on a grid, so ordinary convolutions would have to round their positions, and the
energy would jump when an atom moves from one cell to the next. SchNet computes filters for the
exact distances.

It replaces quantum-chemical calculations, which are slow: for properties of molecules at rest, and
as a force field that moves atoms in a simulation. It has become a standard baseline for networks on
atoms.

## Key innovations

- **Continuous-filter convolution** (§3): the features of a neighbor are multiplied by a filter that
  two dense layers compute from the distance.
- **Radial basis** (§4.1): the distance is first spread over a row of Gaussians. With the plain
  distance the filters start out nearly alike, and training stalls.
- **Forces from the energy** (§4.2): the forces are the negative derivative of the energy with
  respect to the positions, so the energy is conserved. Errors of both enter the loss.
- **Shifted softplus**: `ln(0.5 exp(x) + 0.5)` in place of ReLU, since the loss of the forces needs
  second derivatives.

## Architecture

Reference variant: the network for QM9 in the released code, for `G` molecules with `V` atoms in
total and `E` ordered pairs of neighbors.

| Stage | Operation | Output shape |
|---|---|---|
| Atoms | embedding of the element | `[V, 64]` |
| Distances | 200 Gaussians with centers from 0 to 20 Å | `[E, 200]` |
| 6 interactions: filter | two dense layers with shifted softplus | `[E, 64]` |
| 6 interactions: convolution | linear, times the filter, sum over the neighbors | `[V, 64]` |
| 6 interactions: update | dense with shifted softplus, linear, added to the atoms | `[V, 64]` |
| Energy per atom | dense with 32 units, linear; scaled and shifted, plus a value per element | `[V, 1]` |
| Output | sum over the atoms of a molecule | `[G]` |

Weights are shared by all atoms but not between the interactions. Properties that do not grow with
the molecule, such as the HOMO energy, use the mean over the atoms.

The values per element, the mean and the deviation take out the large part of the energy that
depends only on which atoms there are.

## Features

- **Input:** atomic numbers, positions in Å and the pairs of neighbors; for crystals the offsets of
  neighbors in other cells.
- **Output:** energy or another property, as a sum or mean of contributions of the atoms.
- **Symmetry:** the result does not change with rotation, shift or order of the atoms.
- **Checkpoints:** two models for the fullerene C20 from the authors; SchNetPack has models for the
  properties of QM9.

## Compute and data

- **QM9:** 131,000 small molecules at rest. Mean absolute error for the energy U0 0.31 kcal/mol with
  110,462 training examples, against 0.45 for enn-s2s ([MPNN](mpnn.md)) and 0.33 for five of them
  together; 0.59 with 50,000.
- **MD17:** simulations of 8 molecules, one model each. With 50,000 examples of energies and forces
  the errors are at most 0.12 kcal/mol and 0.33 kcal/mol/Å. With 1,000 examples the kernel method
  GDML has lower force errors for 6 of the 8 molecules.
- **ISO17:** simulations of 129 molecules with the same atoms. 0.36 kcal/mol and 1.00 kcal/mol/Å for
  known molecules, 2.40 and 2.18 for new ones.
- **Training:** Adam with 32 molecules per batch; the learning rate starts at 1e-3 and falls by 4%
  every 100,000 steps; averaged weights for the test. The later journal version trains for up to 10
  million steps.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| DTNN | 2016 | predecessor; combines neighbor and distance by a tensor product with shared weights | — |
| SchNet for MD17 | 2017 | 3 interactions; `layers=3` | — |
| SchNet for C20 | 2017 | 128 features; `dim=128, filters=128` | — |
| SchNetPack | 2018 | library in PyTorch; its models for QM9 have 128 features, 50 Gaussians up to 10 Å, a cosine cutoff and no activation after the filter | — |
| DimeNet | 2020 | messages between pairs, with the angle to the next pair | — |
| PaiNN | 2021 | vectors as additional features, which carry directions | — |
| EGNN | 2021 | moves the positions of the atoms along | [EGNN](egnn.md) |
| MACE | 2022 | products of several neighbors in one message | [MACE](mace.md) |

## Lineage

- **Predecessors:** DTNN, [Message Passing Neural Network](mpnn.md).
- **Successors:** DimeNet, PaiNN, [EGNN](egnn.md), [MACE](mace.md).

## Strengths and weaknesses

### Strengths

- Smooth energy and exact conservation of energy in simulations.
- Small and simple, and one design for molecules and crystals.
- Training on forces too makes 1,000 examples worth more than 50,000 with energies alone (MD17).

### Weaknesses

- Sees distances only; angles have to be inferred over several interactions.
- Without a cutoff the cost grows with the square of the number of atoms.
- Trained on energies alone, forces are poor: 6.6 to 25.4 kcal/mol/Å with 1,000 examples.
- The dipole moment and the polarizability fit a sum over atoms badly; enn-s2s is better there.

## SiNND

```sinnd
import std.nn

layer ShiftedSoftplus(x: [S...]) -> (y: [S...]) {
    """`ln(0.5 exp(x) + 0.5)`: a softplus through the origin, smooth in all derivatives."""
    y = Softplus(x) - log(2.0)
}

layer RadialBasis(distance: [E]; count: int, reach: float, gamma: float) -> (y: [E, count]) {
    """Gaussians of the distance around `count` centers from 0 to `reach`."""
    gap = Unsqueeze(distance, axis=1) .- arange(count, step=1.0) * (reach / (count - 1))
    y = exp(-gamma * (gap .* gap))
}

layer ContinuousConvolution(x: [V, D], @dtype(:int64) src: [E], @dtype(:int64) dst: [E], filter: [E, F])
    -> (y: [V, D]) {
    """Every atom sums the features of the others, each times the filter at their distance."""
    sent = Gather(Linear(x, out=F, use_bias=false), src)
    y = Linear(SegmentReduce(sent .* filter, dst; size=V), out=D)
}

layer Interaction(x: [V, D], @dtype(:int64) src: [E], @dtype(:int64) dst: [E], radial: [E, R], envelope: [E];
                  filters: int, filter_act: layer) -> (y: [V, D]) {
    """Two dense layers turn the distances into filters; the result of the convolution is added to the atoms."""
    filter = filter_act(Linear(ShiftedSoftplus(Linear(radial, out=filters)), out=filters))
    h = ContinuousConvolution(x, src, dst, filter .* Unsqueeze(envelope, axis=1))
    y = x + Linear(ShiftedSoftplus(h), out=D)
}

layer GraphOfNode(@dtype(:int64) nodes: [G]; size: int) -> (graph: [size]) {
    """The number of the graph of every node, for `G` graphs with `nodes` nodes that follow each other."""
    ends = CumSum(nodes, axis=0)
    graph = Sum(Where(Unsqueeze(arange(size), axis=1) .>= Unsqueeze(ends, axis=0), 1, 0), axes=1)
}

model SchNet(@dtype(:int64) numbers: [V], positions: [V, 3], @dtype(:int64) src: [E], @dtype(:int64) dst: [E],
             shift: [E, 3], @dtype(:int64) nodes: [G];
             dim: int = 64, filters: int = 64, layers: int = 6, elements: int = 100, gaussians: int = 200,
             reach: float = 20.0, gamma: float = 10.0, filter_act: layer = ShiftedSoftplus,
             smooth_cutoff: bool = false, pooling: enum(:add, :mean) = :add) -> (y: [G]) {
    """
    Property of molecules or crystals, by default the energy. `numbers` are the atomic numbers, `src` and `dst` list the ordered pairs of
    neighbors, `shift` is the offset of the source in a periodic cell (else 0), `nodes` counts the atoms of each
    molecule. SchNetPack uses `gaussians=50, reach=10.0, gamma=12.005, filter_act=Identity, smooth_cutoff=true`.
    """
    state mean: [1]
    state deviation: [1]
    """Mean and standard deviation of the property per atom in the training data."""
    step = Gather(positions, dst) - Gather(positions, src) - shift
    distance = sqrt(Sum(step .* step, axes=1))
    radial = RadialBasis(distance; count=gaussians, reach, gamma)
    envelope = ones([E])
    if smooth_cutoff {
        envelope = 0.5 * cos(distance * (3.141592653589793 / reach)) + 0.5
    }
    x = Embedding(numbers; num=elements, dim)
    for i in 0:layers {
        x = Interaction(x, src, dst, radial, envelope; filters, filter_act)
    }
    part = Linear(ShiftedSoftplus(Linear(x, out=dim ÷ 2)), out=1) .* deviation .+ mean
    part = part + Embedding(numbers, num=elements, dim=1)
    y = SegmentReduce(part[:, 0], GraphOfNode(nodes; size=V); size=G, reduction=pooling)
}
```

- **Fidelity:** faithful to the released TensorFlow code, from atomic numbers and positions to the
  energy, for molecules and crystals. Options cover the models of SchNetPack for QM9 that sum or
  average over the atoms. Left out: training, the search for neighbors, the mean over copies of a
  neighbor in a crystal (an option that is off by default), and the forces, since SiNND has no
  derivatives.
- **Checked:** with the released weights for C20 against a transcription of the official code: the
  energy relative to the mean (43.5 for the released geometry) agrees within 2e-4; the mean itself
  is -477,120, where 32-bit numbers are 0.03 apart. The released SchNetPack models for U0 and HOMO
  agree with PyTorch Geometric within 1e-6 eV on methane, water, ethanol and benzene for HOMO and
  exactly for U0. A batch with a molecule and two crystals agrees within 1.2e-6 with random weights.
- **Centers:** the paper describes centers up to 30 Å every 0.1 Å. The released code has 200 centers
  from 0 to 20 Å, and the journal version states 20 Å too.
- **Interactions:** the first paper shows 3; the released code and the journal version use 6 for
  QM9.
- **Parameters:** 185,253, of which 29,440 are in each interaction. `mean` and `deviation` come from
  the training data and are not counted.
- **Std ops:** `Softplus`, `log`, `Unsqueeze`, `arange`, `exp`, `Gather`, `Linear`, `SegmentReduce`,
  `CumSum`, `Sum`, `Where`, `sqrt`, `ones`, `cos`, `Embedding`.
- **Local layers:** `ShiftedSoftplus`, `RadialBasis`, `ContinuousConvolution`, `Interaction`,
  `GraphOfNode`.
- **ONNX:** exports with `sinnd-onnx`, 195 nodes. Run the export with one thread in onnxruntime,
  which adds up messages wrongly on several.

## References

- **Paper:** Kristof T. Schütt, Pieter-Jan Kindermans, Huziel E. Sauceda, Stefan Chmiela, Alexandre
  Tkatchenko, Klaus-Robert Müller, "SchNet: A continuous-filter convolutional neural network for
  modeling quantum interactions", NeurIPS 2017. <https://arxiv.org/abs/1706.08566>
- **Code:** <https://github.com/atomistic-machine-learning/SchNet>, successor
  <https://github.com/atomistic-machine-learning/schnetpack>
- **Reference implementation:** PyTorch Geometric `SchNet`,
  <https://github.com/pyg-team/pytorch_geometric>
- **Further reading:** Kristof T. Schütt et al., "SchNet - a deep learning architecture for
  molecules and materials", Journal of Chemical Physics 148, 2018,
  <https://arxiv.org/abs/1712.06113>; K. T. Schütt et al., "SchNetPack: A Deep Learning Toolbox For
  Atomistic Systems", 2018, <https://arxiv.org/abs/1809.01072>; Kristof T. Schütt et al.,
  "Quantum-Chemical Insights from Deep Tensor Neural Networks", Nature Communications 8, 2017,
  <https://arxiv.org/abs/1609.08259>; Johannes Gasteiger, Janek Groß, Stephan Günnemann,
  "Directional Message Passing for Molecular Graphs", ICLR 2020, <https://arxiv.org/abs/2003.03123>
