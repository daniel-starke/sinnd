---
name: Message Passing Neural Network
aliases: [MPNN, enn-s2s]
authors: [Justin Gilmer, Samuel S. Schoenholz, Patrick F. Riley, Oriol Vinyals, George E. Dahl]
organization: [Google Brain, Google, Google DeepMind]
published: 2017-04-04
venue: ICML 2017
field: graph
fields: [science]
tags: [graph, message-passing, molecules, quantum-chemistry, edge-network, set2set, gated-recurrent-unit]
parameters:
  enn-s2s (width 50): 359K
  GG-NN baseline (width 50): 68.6K
license: Apache-2.0
sinnd: faithful
---

# Message Passing Neural Network

The paper describes at least eight earlier graph networks with one scheme: nodes send messages along
the links, update their states, and a readout combines all states. Its best variant, enn-s2s,
computes the messages with matrices that a network makes from bond and distance, and predicts
properties of small molecules.

## Purpose and applications

Properties of molecules are computed with density functional theory (DFT), which takes about an hour
for a small molecule. A network that learns from such results is about 300,000 times faster. The
question was which of the many similar graph networks fits, so the authors first wrote them in a
common form.

The scheme of message, update and readout has become the usual way to describe graph networks and
the interface of libraries such as PyTorch Geometric.

## Key innovations

- **A common scheme** (§2): message, update and readout are three functions. GG-NN, interaction
  networks, spectral networks and others differ only in them.
- **Edge network** (§5.1): a small network turns the features of a link into a matrix, which
  multiplies the state of the neighbor. Distances can be used directly.
- **Set2Set readout** (§5.3): an LSTM asks the set of nodes several times by attention instead of
  adding them up.
- **Shortcuts for far atoms** (§5.2): links for all pairs or a node connected to all others.
- **Towers** (§5.4): the state is split into parts with messages of their own, which are mixed after
  each step.

## Architecture

Reference variant: enn-s2s with states of 50 numbers for `G` molecules with `V` atoms in total. `E`
counts all ordered pairs of atoms within a molecule.

| Stage | Operation | Output shape |
|---|---|---|
| Atoms | 13 features (element, hybridization, number of hydrogens and others) filled up with zeros | `[V, 50]` |
| Pairs | distance and type of the bond, if there is one | `[E, 5]` |
| Edge networks | 4 hidden layers with 50 units; a matrix per pair and direction | 2 times `[E, 50, 50]` |
| 6 steps | matrix times state of the neighbor, added up for both directions; GRU | `[V, 50]` |
| Set2Set | 12 rounds over states and features of the atoms | `[G, 126]` |
| Output | linear with 200 units, ReLU, linear | `[G, 1]` |

The matrices are computed once and used in every step.

In a round of **Set2Set** the LSTM reads its last question and answer. The new question is compared
with every atom of the molecule, and the answer is the mean of the atoms weighted by the softmax.

The **baseline** has one learned matrix per type of bond and the readout of
[GG-NN](gated-graph-neural-network.md).

## Features

- **Input:** features of the atoms, features of pairs, number of atoms per molecule.
- **Output:** a number per molecule. A network per property works better than one for all.
- **Order:** the result does not depend on the order of the atoms.
- **Rotation:** distances do not change when the molecule turns, so the result does not either.
- **Checkpoints:** none released.

## Compute and data

- **Training data:** QM9, 130,462 molecules with up to 9 heavy atoms and 13 properties; 10,000 each
  for validation and test.
- **Training:** Adam with batches of 20 for 3 million steps; 50 random settings for every property.
- **Results:** the error divided by the accuracy that chemists need, averaged over 13 properties, is
  0.68 for enn-s2s and 0.52 for five networks together. A GG-NN with distances has 1.36, the best
  method with hand-made features 1.35. The ensemble reaches chemical accuracy on 11 of 13
  properties.
- **Without positions of the atoms:** the mean is 3.47 for GG-NN and 2.57 with Set2Set.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| GG-NN | 2015 | one matrix per type of link, gated sum as readout; the starting point | [Gated Graph Neural Network](gated-graph-neural-network.md) |
| GG-NN with towers | 2017 | 8 parts of the state with messages of their own; 1.37 instead of 1.53 | — |
| SchNet | 2017 | continuous filters of the distance, energies and forces | [SchNet](schnet.md) |
| EGNN | 2021 | moves the positions of the atoms along | [EGNN](egnn.md) |

## Lineage

- **Predecessors:** [Gated Graph Neural Network](gated-graph-neural-network.md), interaction
  networks, molecular fingerprints by networks (Duvenaud et al., 2015), Set2Set (Vinyals et al.,
  2015), [GRU](gru.md), [LSTM](lstm.md).
- **Successors:** [SchNet](schnet.md), [GIN](gin.md), [EGNN](egnn.md).

## Strengths and weaknesses

### Strengths

- One scheme for most graph networks, which makes them comparable.
- Uses numbers as features of links, such as distances.
- Set2Set lets far atoms act together without a link between them.

### Weaknesses

- A full matrix for every pair: memory grows with the square of the width and of the number of
  atoms.
- Distances alone leave out directions; [EGNN](egnn.md) and [MACE](mace.md) keep them.
- Needs positions of the atoms, which come from an expensive computation themselves.
- Tested on molecules with at most 29 atoms.

## SiNND

```sinnd
import std.nn

# --- messages: a matrix for every edge ---

layer EdgeNetwork(edge: [E, K]; dim: int, hidden: int = 50, layers: int = 4) -> (A: [E, dim, dim]) {
    """Computes the matrix of an edge from its features: `layers` hidden layers and a linear one."""
    h = edge
    for i in 0:layers {
        h = ReLU(Linear(h, out=hidden))
    }
    A = Rearrange(Linear(h, out=dim * dim), [E, (dim, dim2)], [E, dim, dim2])
}

layer EdgeMatrices(@dtype(:int64) kind: [E]; dim: int, kinds: int) -> (A: [E, dim, dim]) {
    """A learned matrix for every type of edge, as in GG-NN."""
    param weight: [kinds, dim, dim]
    A = Gather(weight, kind)
}

# --- phase 1: message passing ---

layer MessagePassing(x: [V, F], @dtype(:int64) src: [E], @dtype(:int64) dst: [E],
                     forwards: [E, D, D], backwards: [E, D, D]; steps: int = 6) -> (h: [V, D]) {
    """
    `steps` rounds with the same weights. Every edge sends the state of its source forwards and that of its
    target backwards, times its matrices; the sums of both directions update the state of a node in a GRU
    without biases. A state starts with the features of the node and zeros.
    """
    param bias: [2D]
    let update_in = Linear(; out=D, use_bias=false)
    let update_state = Linear(; out=D, use_bias=false)
    let reset_in = Linear(; out=D, use_bias=false)
    let reset_state = Linear(; out=D, use_bias=false)
    let new_in = Linear(; out=D, use_bias=false)
    let new_state = Linear(; out=D, use_bias=false)
    h = Concat(x, zeros([V, D - F]), axis=1)
    for i in 0:steps {
        incoming = SegmentReduce((forwards * Unsqueeze(Gather(h, src), axis=2))[:, :, 0], dst; size=V)
        outgoing = SegmentReduce((backwards * Unsqueeze(Gather(h, dst), axis=2))[:, :, 0], src; size=V)
        m = Concat(incoming, outgoing, axis=1) .+ bias
        update = sigmoid(update_in(m) + update_state(h))
        reset = sigmoid(reset_in(m) + reset_state(h))
        h = (1.0 - update) .* h + update .* tanh(new_in(m) + new_state(reset .* h))
    }
}

# --- phase 2: readout ---

layer GraphOfNode(@dtype(:int64) nodes: [G]; size: int) -> (graph: [size]) {
    """The number of the graph of every node, for `G` graphs with `nodes` nodes that follow each other."""
    ends = CumSum(nodes, axis=0)
    graph = Sum(Where(Unsqueeze(arange(size), axis=1) .>= Unsqueeze(ends, axis=0), 1, 0), axes=1)
}

layer Set2Set(x: [V, D], @dtype(:int64) graph: [V]; graphs: int, steps: int = 12) -> (y: [graphs, 2D]) {
    """
    Reads a set `steps` times: an LSTM without input asks, the nodes of the graph answer by attention, and the
    answer goes back into the LSTM. The cell squeezes its candidate through sigmoid and tanh, as in the released code.
    """
    x = Linear(x, out=D, use_bias=false)
    let input_gate = Linear(; out=D)
    let forget_gate = Linear(; out=D)
    let candidate = Linear(; out=D)
    let output_gate = Linear(; out=D)
    let query = Linear(; out=D, use_bias=false)
    param v: [D]
    y = zeros([graphs, 2D])
    cell = zeros([graphs, D])
    for i in 0:steps {
        cell = sigmoid(forget_gate(y)) .* cell + sigmoid(input_gate(y)) .* tanh(sigmoid(candidate(y)))
        m = sigmoid(output_gate(y)) .* tanh(cell)
        energy = Sum(tanh(Gather(query(m), graph) + x) .* v, axes=1)
        share = SegmentSoftmax(energy, graph; size=graphs)
        y = Concat(m, SegmentReduce(Unsqueeze(share, axis=1) .* x, graph; size=graphs), axis=1)
    }
}

model MPNN(x: [V, features], @dtype(:int64) src: [E], @dtype(:int64) dst: [E], edge: [E, edge_features],
           @dtype(:int64) nodes: [G];
           features: int = 13, edge_features: int = 5, dim: int = 50, steps: int = 6, edge_hidden: int = 50,
           edge_layers: int = 4, readout_steps: int = 12, hidden: int = 200, targets: int = 1)
    -> (y: [G, targets]) {
    """
    enn-s2s: predicts a property of molecules from QM9. `x` holds the features of the atoms (Table 1), `edge` the
    distance and the type of the bond for every ordered pair of atoms of a molecule, bonded or not, with
    itself too. `nodes` counts the atoms of each molecule.
    """
    forwards = EdgeNetwork(edge; dim, hidden=edge_hidden, layers=edge_layers)
    backwards = EdgeNetwork(edge; dim, hidden=edge_hidden, layers=edge_layers)
    h = MessagePassing(x, src, dst, forwards, backwards; steps)
    set = Set2Set(Concat(h, x, axis=1), GraphOfNode(nodes; size=V); graphs=G, steps=readout_steps)
    y = Linear(ReLU(Linear(set, out=hidden)), out=targets)
}

model MatrixMPNN(x: [V, features], @dtype(:int64) src: [E], @dtype(:int64) dst: [E],
                 @dtype(:int64) kind: [E], @dtype(:int64) nodes: [G];
                 features: int = 13, kinds: int = 4, dim: int = 50, steps: int = 6, hidden: int = 200,
                 targets: int = 1) -> (y: [G, targets]) {
    """
    The starting point of the paper and the default of the released code: a matrix for each type of bond and the
    gated sum of GG-NN (Eq. 4) as readout. The edges are the bonds only.
    """
    forwards = EdgeMatrices(kind; dim, kinds)
    backwards = EdgeMatrices(kind; dim, kinds)
    h = Concat(MessagePassing(x, src, dst, forwards, backwards; steps), x, axis=1)
    gate = sigmoid(Linear(ReLU(Linear(h, out=hidden)), out=targets))
    value = Linear(ReLU(Linear(h, out=hidden)), out=targets)
    y = SegmentReduce(gate .* value, GraphOfNode(nodes; size=V); size=G)
}
```

- **Fidelity:** faithful to the released code: `MPNN` with its options `edge_network` and `set2vec`,
  `MatrixMPNN` with its defaults. The width of 50 is the default of the code; the settings behind
  the results of the paper are not published. Left out: towers, the node connected to all others,
  and the features of the atoms from a chemistry library.
- **Checked:** against a transcription of the official code with random weights and three molecules
  in a batch; the reference computes them one by one with dense matrices. Results agree within 4e-5
  for `MPNN` (values up to 0.6) and 3e-7 for `MatrixMPNN`.
- **Pairs:** as in the official code, every atom also sends a message to itself, so `src` and `dst`
  must hold the pairs of an atom with itself, with distance 0.
- **LSTM of Set2Set:** the released code sends the candidate through a sigmoid before the tanh,
  unlike other LSTMs, and the block does the same.
- **Parameters:** 359,106 for `MPNN`, of which 270,900 are in the two edge networks; 68,602 for
  `MatrixMPNN`.
- **Std ops:** `ReLU`, `Linear`, `Rearrange`, `Gather`, `Concat`, `zeros`, `SegmentReduce`,
  `Unsqueeze`, `sigmoid`, `tanh`, `CumSum`, `Sum`, `Where`, `arange`, `SegmentSoftmax`.
- **Local layers:** `EdgeNetwork`, `EdgeMatrices`, `MessagePassing`, `GraphOfNode`, `Set2Set`.
- **ONNX:** exports with `sinnd-onnx`, 799 nodes for `MPNN` and 253 for `MatrixMPNN`. Run the export
  with one thread in onnxruntime, which adds up messages wrongly on several.

## References

- **Paper:** Justin Gilmer, Samuel S. Schoenholz, Patrick F. Riley, Oriol Vinyals, George E. Dahl,
  "Neural Message Passing for Quantum Chemistry", ICML 2017. <https://arxiv.org/abs/1704.01212>
- **Code:** <https://github.com/brain-research/mpnn>
- **Reference implementation:** PyTorch Geometric `NNConv` and `Set2Set`,
  <https://github.com/pyg-team/pytorch_geometric>
- **Further reading:** Oriol Vinyals, Samy Bengio, Manjunath Kudlur, "Order Matters: Sequence to
  sequence for sets", ICLR 2016, <https://arxiv.org/abs/1511.06391>
