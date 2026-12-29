---
name: E(n) Equivariant Graph Neural Network
aliases: [EGNN]
authors: [Victor Garcia Satorras, Emiel Hoogeboom, Max Welling]
organization: [University of Amsterdam]
published: 2021-02-19
venue: ICML 2021
field: graph
fields: [science]
tags: [graph, equivariant, message-passing, molecules, dynamical-systems, autoencoder]
parameters:
  EGNN (QM9): 745K
  EGNN (particles): 134K
  EGNN (autoencoder): 105K
license: MIT
sinnd: faithful
---

# E(n) Equivariant Graph Neural Network

EGNN is a graph network for nodes with positions in space. When the input is turned, mirrored or
shifted, the positions it computes turn, mirror and shift along. It needs nothing but distances and
differences of positions for that.

## Purpose and applications

A molecule has the same energy however it is turned, and the forces on its atoms turn with it.
Earlier networks with this property used spherical harmonics, which are expensive and exist for
three dimensions only. EGNN uses ordinary dense layers and works in any number of dimensions.

The paper predicts the motion of charged particles, properties of molecules, and the links of
graphs. The layer is also used in generative models: the authors built a normalizing flow for
molecules on it.

## Key innovations

- **Messages from distances** (Eq. 3): a message depends on the features of two nodes and their
  squared distance, which no rotation changes.
- **Moving nodes** (Eq. 4): each node moves along the differences to the others, weighted by a
  number computed from the message. A sum of differences turns with the input, so the network is
  equivariant by construction.
- **Velocity** (Eq. 7): an initial velocity, scaled by a learned number, is added in every layer.
- **Inferred links** (Eq. 8): if the links are unknown, all nodes are linked, and a learned number
  between 0 and 1 weighs each message.

## Architecture

Reference variant: the network for QM9, for `G` molecules with `V` atoms in total and `E` ordered
pairs of atoms.

| Stage | Operation | Output shape |
|---|---|---|
| Atoms | element as one of 5, times powers 0 to 2 of the nuclear charge; linear | `[V, 128]` |
| 7 layers: message | features of both atoms and squared distance; two dense layers with SiLU, times the inferred link | `[E, 128]` |
| 7 layers: atoms | sum of the messages; two dense layers, added to the old features | `[V, 128]` |
| Readout | two dense layers, sum over the atoms of a molecule | `[G, 128]` |
| Output | two dense layers | `[G]` |

The property must not depend on the orientation, so the atoms do not move here.

For the **particles** there are 4 layers with 64 numbers. A node starts with its speed, a link has
the product of the charges and the initial squared distance, and every layer moves the particles.

The **autoencoder** gives each node of a graph a random point in 8 dimensions and moves the points
in 4 layers. The probability of a link is a sigmoid of the squared distance of two points. Without
the random points, nodes that look alike could not be told apart.

## Features

- **Input:** features, positions and, if known, links and velocities of nodes.
- **Output:** features that do not change with a rotation and positions that turn along.
- **Dimensions:** any number; the autoencoder uses 8.
- **Checkpoints:** none released.

## Compute and data

- **Particles:** 3,000 simulated paths of 5 charged particles; positions 1,000 steps ahead. Mean
  squared error 0.0071, against 0.0104 for the next best method, 0.0107 for a graph network without
  equivariance and 0.0244 for the SE(3)-Transformer.
- **Molecules:** QM9 with 100,000 molecules for training. Mean absolute error 11 meV for the energy
  U0, 29 meV for HOMO, 25 meV for LUMO and 0.029 D for the dipole moment. [SchNet](schnet.md) has
  14, 41 and 34 meV and 0.033 D. DimeNet++ is better for 10 of the 12 properties, on a slightly
  different split.
- **Graphs:** 5,000 random graphs with 7 to 20 nodes. 0.06% wrong links for graphs of communities
  and 0.11% for Erdős-Rényi graphs; a graph network with random features has 0.44 and 1.25%.
- **Training:** Adam; 10,000 epochs for the particles, 1,000 for each property of QM9, 100 for the
  graphs.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| SchNet | 2017 | filters of the distance; positions stay fixed | [SchNet](schnet.md) |
| Radial Field | 2019 | moves nodes by functions of the distance, has no features | — |
| SE(3)-Transformer | 2020 | spherical harmonics and attention, three dimensions | — |
| E(n) normalizing flow | 2021 | EGNN as the dynamics of a generative model for molecules | — |
| PaiNN | 2021 | vectors as additional features, which carry directions | — |
| SEGNN | 2021 | messages with spherical harmonics and products of them | — |
| MACE | 2022 | products of several neighbors in one message | [MACE](mace.md) |

## Lineage

- **Predecessors:** [Message Passing Neural Network](mpnn.md), [SchNet](schnet.md), Radial Field,
  Tensor Field Networks, SE(3)-Transformer.
- **Successors:** E(n) normalizing flows, SEGNN.

## Strengths and weaknesses

### Strengths

- Exact equivariance with a few dense layers; easy to add to a graph network.
- Works in any number of dimensions.
- Cheaper than networks with spherical harmonics: 6 ms against 135 ms for the SE(3)-Transformer on
  100 systems of particles.

### Weaknesses

- A message contains one distance and no angle between neighbors, unlike in [MACE](mace.md).
- With all pairs linked, the cost grows with the square of the number of nodes.
- Also equivariant to mirroring, so mirror images of a molecule get the same features.
- Moving nodes can become unstable; the released code limits each step and offers normalized
  differences and a tanh.

## SiNND

```sinnd
import std.nn

layer EquivariantLayer(h: [V, D], x: [V, K], @dtype(:int64) src: [E], @dtype(:int64) dst: [E],
                       edge: [E, F] = nothing, velocity: [V, K] = nothing;
                       out: int, residual: bool = true, infer_edges: bool = false, move: bool = true)
    -> (h_new: [V, out], x_new: [V, K]) {
    """
    Equivariant graph convolution (Eq. 3 to 8). A message depends on the features of both nodes and their squared distance;
    `infer_edges` weighs it by an estimate of whether the edge exists. Nodes add up their messages and
    move along the differences to the others, by a mean with learned weights.
    """
    difference = Gather(x, dst) - Gather(x, src)
    inputs = Concat(Gather(h, dst), Gather(h, src), Sum(difference .* difference, axes=1, keepdims=true), axis=1)
    if !isnothing(edge) {
        inputs = Concat(inputs, edge, axis=1)
    }
    message = SiLU(Linear(SiLU(Linear(inputs; out)); out))
    if infer_edges {
        message = message .* sigmoid(Linear(message, out=1))
    }
    x_new = x
    if move {
        push = difference .* Linear(SiLU(Linear(message; out)), out=1, use_bias=false)
        x_new = x + SegmentReduce(min(max(push, -100.0), 100.0), dst; size=V, reduction=:mean)
    }
    if !isnothing(velocity) {
        x_new = x_new + Linear(SiLU(Linear(h; out)), out=1) .* velocity
    }
    h_new = Linear(SiLU(Linear(Concat(h, SegmentReduce(message, dst; size=V), axis=1); out)); out)
    if residual {
        h_new = h + h_new
    }
}

layer AllPairs(; nodes: int, graphs: int = 1) -> (src: [P], dst: [P]) {
    """All ordered pairs of different nodes, for `graphs` graphs of `nodes` nodes that follow each other."""
    let P = graphs * nodes * (nodes - 1)
    pair = arange(P)
    dst = FloorDiv(pair, max(nodes - 1, 1))
    place = pair - dst * (nodes - 1)
    local = dst - FloorDiv(dst, nodes) * nodes
    src = dst - local + Where(place .>= local, place + 1, place)
}

layer GraphOfNode(@dtype(:int64) nodes: [G]; size: int) -> (graph: [size]) {
    """The number of the graph of every node, for `G` graphs with `nodes` nodes that follow each other."""
    ends = CumSum(nodes, axis=0)
    graph = Sum(Where(Unsqueeze(arange(size), axis=1) .>= Unsqueeze(ends, axis=0), 1, 0), axes=1)
}

model EGNN(@dtype(:int64) kind: [V], x: [V, 3], @dtype(:int64) src: [E], @dtype(:int64) dst: [E],
           @dtype(:int64) nodes: [G];
           dim: int = 128, layers: int = 7) -> (y: [G]) {
    """
    Predicts a property of molecules from QM9. `kind` numbers the elements H, C, N, O and F, `src` and `dst` list
    all ordered pairs of different atoms of a molecule, `nodes` counts the atoms of each molecule. The
    atoms do not move, since the property must not depend on the orientation.
    """
    state mean: [1]
    state deviation: [1]
    """Mean and mean absolute deviation of the property in the training data."""
    charge = Gather(const((1.0, 6.0, 7.0, 8.0, 9.0)), kind) / 9.0
    powers = Stack(ones([V]), charge, charge .* charge, axis=1)
    is_kind = Where(Unsqueeze(kind, axis=1) .== arange(5), 1.0, 0.0)
    h = Linear(Reshape(Unsqueeze(is_kind, axis=2) .* Unsqueeze(powers, axis=1), shape=[V, 15]), out=dim)
    for i in 0:layers {
        (h, _) = EquivariantLayer(h, x, src, dst; out=dim, infer_edges=true, move=false)
    }
    h = Linear(SiLU(Linear(h, out=dim)), out=dim)
    total = SegmentReduce(h, GraphOfNode(nodes; size=V); size=G)
    y = Linear(SiLU(Linear(total, out=dim)), out=1)[:, 0] .* deviation + mean
}

model EGNNDynamics(x: [N, M, 3], velocity: [N, M, 3], charge: [N, M];
                   dim: int = 64, layers: int = 4) -> (future: [N, M, 3]) {
    """Predicts where `M` charged particles are 1,000 time steps later. Every layer adds a multiple of the initial velocity."""
    (src, dst) = AllPairs(; nodes=M, graphs=N)()
    place = Rearrange(x, [N, M, K], [(N, M), K])
    speed = Rearrange(velocity, [N, M, K], [(N, M), K])
    charges = Reshape(charge, shape=[N * M])
    difference = Gather(place, dst) - Gather(place, src)
    edge = Stack(Gather(charges, dst) .* Gather(charges, src), Sum(difference .* difference, axes=1), axis=1)
    h = Linear(sqrt(Sum(speed .* speed, axes=1, keepdims=true)), out=dim)
    for i in 0:layers {
        (h, place) = EquivariantLayer(h, place, src, dst, edge, speed; out=dim)
    }
    future = Rearrange(place, [(N, M), K], [N, M, K])
}

model EGNNAutoencoder(adjacency: [V, V]; dim: int = 64, space: int = 8, layers: int = 4, decay: float = 1e-3)
    -> (links: [V, V], z: [V, space]) {
    """
    Graph autoencoder: moves random points in `space` dimensions until linked nodes are close, then reads the
    links back from the distances. The noise tells nodes apart that the graph alone does not.
    """
    param slope: [1]
    param offset: [1]
    (src, dst) = AllPairs(; nodes=V)()
    edge = Unsqueeze(Gather(Reshape(adjacency, shape=[V * V]), dst * V + src), axis=1)
    h = ones([V, 1])
    z = random_normal_like(zeros([V, space]))
    for i in 0:layers {
        (h, z) = EquivariantLayer(h, z, src, dst, edge; out=dim, residual=i > 0)
        z = z * (1.0 - decay)
    }
    difference = Unsqueeze(z, axis=0) .- Unsqueeze(z, axis=1)
    closeness = sigmoid(slope .* Sum(difference .* difference, axes=2) .+ offset)
    links = Where(Unsqueeze(arange(V), axis=0) .== Unsqueeze(arange(V), axis=1), 0.0, closeness)
}
```

- **Fidelity:** faithful to the three models of the released code with its default options, from
  elements, charges and links to the results. `mean` and `deviation` undo the normalization of the
  property. Left out: training, and the options for normalized differences, tanh, and features of
  the nodes in every layer, which are off by default.
- **Checked:** against transcriptions of the official code with random weights: properties of three
  molecules (one of them a single atom) within 9e-4 at values up to 1,160, positions of 5 and 8
  particles within 1e-5 at values up to 29, points of the autoencoder within 6e-7. Turning,
  mirroring and shifting the input turns the result with a deviation of 1.3e-5.
- **Inferred links:** the option `attention` of the released code, on by default for QM9, is the
  weight of Equation 8.
- **Mean:** Equation 4 divides by the number of other nodes. As in the released code, the block
  divides by the number of links that enter a node, which is the same when all nodes are linked.
- **Parameters:** 745,224 for `EGNN`, 134,020 for `EGNNDynamics` and 104,642 for `EGNNAutoencoder`.
- **Std ops:** `Gather`, `Concat`, `Sum`, `SiLU`, `Linear`, `sigmoid`, `SegmentReduce`, `min`,
  `max`, `arange`, `FloorDiv`, `Where`, `CumSum`, `Unsqueeze`, `const`, `Stack`, `ones`, `Reshape`,
  `Rearrange`, `sqrt`, `random_normal_like`, `zeros`.
- **Local layers:** `EquivariantLayer`, `AllPairs`, `GraphOfNode`.
- **ONNX:** exports with `sinnd-onnx`, 281 nodes for `EGNN`, 285 for `EGNNDynamics` and 261 for
  `EGNNAutoencoder`. Run the export with one thread in onnxruntime, which adds up messages wrongly
  on several.

## References

- **Paper:** Victor Garcia Satorras, Emiel Hoogeboom, Max Welling, "E(n) Equivariant Graph Neural
  Networks", ICML 2021. <https://arxiv.org/abs/2102.09844>
- **Code:** <https://github.com/vgsatorras/egnn>
- **Reference implementation:** `models/egnn_clean/egnn_clean.py` in the same repository
- **Further reading:** Victor Garcia Satorras et al., "E(n) Equivariant Normalizing Flows", NeurIPS
  2021, <https://arxiv.org/abs/2105.09016>; Johannes Brandstetter et al., "Geometric and Physical
  Quantities Improve E(3) Equivariant Message Passing", ICLR 2022,
  <https://arxiv.org/abs/2110.02905>; Kristof T. Schütt, Oliver T. Unke, Michael Gastegger,
  "Equivariant message passing for the prediction of tensorial properties and molecular spectra",
  ICML 2021, <https://arxiv.org/abs/2102.03150>
