---
name: Gated Graph Neural Network
aliases: [GG-NN, GGNN, GGS-NN, Gated Graph Sequence Neural Network]
authors: [Yujia Li, Daniel Tarlow, Marc Brockschmidt, Richard Zemel]
organization: [University of Toronto, Microsoft Research]
published: 2015-11-17
venue: ICLR 2016
field: graph
fields: [science]
tags: [graph, message-passing, gated-recurrent-unit, sequence-output, program-verification]
parameters:
  GG-NN (bAbI task 4): 271
  GGS-NN (bAbI task 19): 956
  GG-NN for molecules (Microsoft): 101K
license: MIT
sinnd: faithful
---

# Gated Graph Neural Network

A GG-NN keeps a state for every node of a graph and updates it a fixed number of times from the
states of its neighbors, with the gates of a GRU. As GGS-NN it writes a sequence of answers and
changes its marks on the nodes after each one.

## Purpose and applications

The first graph neural networks repeated an update until the states no longer changed. This needs
weights that guarantee convergence, forgets the start values and makes long paths hard to learn.

The motivating task was program verification: describing data structures such as lists and trees
from a snapshot of the memory. The paper also answers questions of the bAbI set and finds paths in
graphs. Later versions predict properties of molecules and read program code.

## Key innovations

- **A fixed number of steps** (§3): the update is unrolled and trained like a recurrent network,
  with gates against forgetting.
- **Marks on the nodes** (§3.1): the start states tell the network what the question is about, for
  example which two nodes to connect.
- **Weights per type and direction of a link** (§3.2): a link carries information forwards and
  backwards.
- **Sequences** (GGS-NN, §4): after each output a second network predicts new marks, which remember
  what has been said.

## Architecture

Reference variant: the GG-NN for task 4 of bAbI with `V` places in `G` graphs, two types of
relations and states of 4 numbers.

| Stage | Operation | Output shape |
|---|---|---|
| Input | mark of the place in the question; relations with a type | `[V, 1]`, `[E]` |
| Start | marks filled up with zeros | `[V, 4]` |
| 5 steps | messages along and against every link, added up per node; gated update | `[V, 4]` |
| Score | small network on state and mark, times a gate | `[V]` |
| Output | softmax within each graph; the best node | `[G]` |

One step with state `h`: every link sends a linear map of the state of its source to its target and
another one back. The sums and `h` give two gates, `update` and `reset`. The new state is
`h + update · (tanh(...) - h)`, where `tanh(...)` reads the sums and `reset · h`.

**For a whole graph** each node offers a vector and a gate between 0 and 1. Their products are added
up, and a small network turns the sum into classes.

**GGS-NN** for task 19 finds a way between two places. In every round it runs the 5 steps, writes a
direction, and computes the marks for the next round from states and old marks. The last class ends
the sequence.

**For molecules** Microsoft's version has states of 100 numbers and 4 steps. Both directions of a
bond share their weights.

## Features

- **Input:** graphs of any size with types of links, and marks on the nodes.
- **Output:** a node, a class or number per graph, or a sequence of them.
- **Range:** information moves one link per step.
- **Checkpoints:** none released.

## Compute and data

- **Training data:** 50 to 250 examples per task are enough for bAbI and the graph tasks; 327
  formulas with 498 graphs each for the memory snapshots.
- **Training:** Adam; 5 steps for bAbI and the graph tasks, 10 for the snapshots.
- **Results, one answer:** 100% on bAbI tasks 4, 15, 16 and 18 with 50 examples. An LSTM on the same
  facts as text has 50.3%, 37.5% and 88.9% on tasks 15, 16 and 18 with 950 examples.
- **Results, sequences:** 99.0% on task 19 with 250 examples (LSTM 28.2% with 950), 100% on shortest
  paths and Eulerian circuits with 50.
- **Results, programs:** 89.96% of the formulas exactly right, against 89.11% for an earlier method
  with hand-made features.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| GGS-NN with two propagations | 2015 | separate networks for the output and the marks, for the memory snapshots | — |
| MPNN | 2017 | GG-NN with a network for features of links and another readout | [MPNN](mpnn.md) |
| GG-NN for program code | 2017 | finds misused variables; syntax and data flow as links | — |
| Microsoft's samples | 2018 | for molecules, dense or with lists of links | — |

## Lineage

- **Predecessors:** the graph neural network of Gori et al. (2005) and Scarselli et al. (2009),
  [GRU](gru.md).
- **Successors:** [MPNN](mpnn.md), [GCN](gcn.md) and [R-GCN](r-gcn.md) (no gates, few layers).

## Strengths and weaknesses

### Strengths

- Tiny networks learn rules on graphs from 50 examples.
- Same weights in all steps, so more steps cost no parameters.
- Types and directions of links are part of the model.
- The gates let it take many steps.

### Weaknesses

- A full matrix for every type of link: many types or wide states are expensive.
- No features of links beyond the type; see [MPNN](mpnn.md).
- Nodes farther apart than the number of steps do not know of each other.
- Someone must turn the task into a graph.

## SiNND

```sinnd
import std.nn

layer TypedLinear(h: [E, D], @dtype(:int64) kind: [E]; kinds: int) -> (y: [E, D]) {
    """A linear layer with weights and bias of its own for every type of edge."""
    param weight: [kinds, D, D]
    param bias: [kinds, D]
    y = (Unsqueeze(h, axis=1) * Gather(weight, kind))[:, 0] + Gather(bias, kind)
}

layer GraphOfNode(@dtype(:int64) nodes: [G]; size: int) -> (graph: [size]) {
    """The number of the graph of every node, for `G` graphs with `nodes` nodes that follow each other."""
    ends = CumSum(nodes, axis=0)
    graph = Sum(Where(Unsqueeze(arange(size), axis=1) .>= Unsqueeze(ends, axis=0), 1, 0), axes=1)
}

layer Propagation(x: [V, A], @dtype(:int64) src: [E], @dtype(:int64) dst: [E], @dtype(:int64) kind: [E];
                  dim: int, kinds: int, steps: int = 5) -> (h: [V, dim]) {
    """
    The propagation model (Eq. 1 to 6). A state starts with the annotation of the node and zeros. In every step
    each edge carries the state of its source forwards and that of its target backwards, with different weights.
    Two gates decide how much of the old state stays.
    """
    let forwards = TypedLinear(; kinds)
    let backwards = TypedLinear(; kinds)
    let gates = Linear(; out=2dim)
    let candidate = Linear(; out=dim)
    h = Concat(x, zeros([V, dim - A]), axis=1)
    for i in 0:steps {
        incoming = SegmentReduce(forwards(Gather(h, src), kind), dst; size=V)
        outgoing = SegmentReduce(backwards(Gather(h, dst), kind), src; size=V)
        (update, reset) = Split(sigmoid(gates(Concat(incoming, outgoing, h, axis=1))), (dim, dim), axis=1)
        new = tanh(candidate(Concat(incoming, outgoing, reset .* h, axis=1)))
        h = h + update .* (new - h)
    }
}

model GatedGraphNeuralNetwork(x: [V, annotations], @dtype(:int64) src: [E], @dtype(:int64) dst: [E],
                              @dtype(:int64) kind: [E], @dtype(:int64) nodes: [G];
                              annotations: int = 1, dim: int = 4, kinds: int = 2, steps: int = 5)
    -> (probability: [V], choice: [G]) {
    """
    Selects a node of each graph, here the answer to a question of bAbI task 4 ("What is north of the kitchen?").
    Places are nodes, relations edges, and `x` marks the place in the question. `choice` numbers the
    nodes of all graphs together.
    """
    graph = GraphOfNode(nodes; size=V)
    h = Concat(Propagation(x, src, dst, kind; dim, kinds, steps), x, axis=1)
    score = Linear(tanh(Linear(h, out=dim)), out=1) .* sigmoid(Linear(h, out=1))
    score = score[:, 0]
    probability = SegmentSoftmax(score, graph; size=G)
    best = Gather(SegmentReduce(score, graph; size=G, reduction=:max), graph)
    @dtype(:int64)
    choice = SegmentReduce(Where(score .== best, arange(V, step=1.0), inf), graph; size=G, reduction=:min)
}

model GatedGraphSequenceNetwork(x: [V, annotations], @dtype(:int64) src: [E], @dtype(:int64) dst: [E],
                                @dtype(:int64) kind: [E], @dtype(:int64) nodes: [G];
                                annotations: int = 3, dim: int = 6, kinds: int = 4, classes: int = 5,
                                steps: int = 5, max_out: int = 8) -> (output: [G, max_out]) {
    """
    GGS-NN with a shared propagation: writes one class after the other for each graph, here the directions of the
    way between two places (bAbI task 19). After each output the network marks the nodes anew. The last class
    ends a sequence and fills up shorter ones.
    """
    let propagate = Propagation(; dim, kinds, steps)
    let gate_and_value = Linear(; out=2dim)
    let hidden = Linear(; out=dim)
    let classify = Linear(; out=classes)
    let mark_hidden = Linear(; out=dim)
    let mark = Linear(; out=annotations)
    graph = GraphOfNode(nodes; size=V)
    marks = x
    let last = classes - 1
    output = Expand(arange(classes, start=last), [G, max_out])
    ended = Expand(arange(1) .> 0, [G])
    step = arange(1)
    while !All(ended), max=max_out {
        h = Concat(propagate(marks, src, dst, kind), marks, axis=1)
        (gate, value) = Split(gate_and_value(h), (dim, dim), axis=1)
        whole = tanh(SegmentReduce(sigmoid(gate) .* tanh(value), graph; size=G))      # Eq. 7
        token = Where(ended, last, ArgMax(classify(tanh(hidden(whole))), axis=1))
        output = Where(arange(max_out) .== step, Unsqueeze(token, axis=1), output)
        ended = ended .| (token .== last)
        marks = sigmoid(mark(tanh(mark_hidden(h))))                                   # Eq. 8
        step = step + 1
    }
}

model MoleculeGGNN(x: [V, annotations], @dtype(:int64) src: [E], @dtype(:int64) dst: [E],
                   @dtype(:int64) kind: [E], @dtype(:int64) nodes: [G];
                   annotations: int = 5, dim: int = 100, kinds: int = 4, steps: int = 4) -> (y: [G]) {
    """
    The variant of Microsoft for properties of molecules (QM9). `x` marks the element of every atom (H, C, N, O, F),
    `kind` is a single, double, triple or aromatic bond. Both directions of a bond have the same weights
    and one sum; the gated readout has no tanh.
    """
    let send = TypedLinear(; kinds)
    let gates = Linear(; out=2dim)
    let candidate = Linear(; out=dim)
    from = Concat(src, dst, axis=0)
    to = Concat(dst, src, axis=0)
    bond = Concat(kind, kind, axis=0)
    start = Concat(x, zeros([V, dim - annotations]), axis=1)
    h = start
    for i in 0:steps {
        sum = SegmentReduce(send(Gather(h, from), bond), to; size=V)
        (reset, keep) = Split(sigmoid(gates(Concat(sum, h, axis=1))), (dim, dim), axis=1)
        h = keep .* h + (1.0 - keep) .* tanh(candidate(Concat(sum, reset .* h, axis=1)))
    }
    part = sigmoid(Linear(Concat(h, start, axis=1), out=1)) .* Linear(h, out=1)
    y = SegmentReduce(part[:, 0], GraphOfNode(nodes; size=V); size=G)
}
```

- **Fidelity:** faithful to the authors' Torch code for the tasks 4 and 19 of bAbI and to the dense
  version of Microsoft for molecules. Left out: the variant with separate propagations, whose layers
  are the same, and the conversion of texts and molecules to graphs.
- **Checked:** against transcriptions of the official code with random weights on batches of three
  graphs. Probabilities of the GG-NN agree within 6e-8, results of the network for molecules within
  5e-7. The sequences of 40 random GGS-NNs are all equal. With weights twice as large a few differ,
  but there the reference in 32 bits also differs from itself in 64 bits.
- **Sizes:** the paper states 271 parameters for task 4, which fits two types of links. The four
  types and five classes for task 19 follow from the four directions and the end.
- **Parameters:** 271, 956 and, for the molecules, 101,002.
- **End of a sequence:** the paper lets the network run until it predicts the end; the official test
  script reads as many outputs as the answer has.
- **Std ops:** `Unsqueeze`, `Gather`, `CumSum`, `Sum`, `Where`, `arange`, `Linear`, `Concat`,
  `zeros`, `SegmentReduce`, `Split`, `sigmoid`, `tanh`, `SegmentSoftmax`, `Expand`, `All`, `ArgMax`.
- **Local layers:** `TypedLinear`, `GraphOfNode`, `Propagation`.
- **ONNX:** exports with `sinnd-onnx`, 243 nodes for `GatedGraphNeuralNetwork`, 32 and a `Loop` for
  `GatedGraphSequenceNetwork`, 139 for `MoleculeGGNN`. Run the export with one thread in
  onnxruntime, which adds up messages wrongly on several.

## References

- **Paper:** Yujia Li, Daniel Tarlow, Marc Brockschmidt, Richard Zemel, "Gated Graph Sequence Neural
  Networks", ICLR 2016. <https://arxiv.org/abs/1511.05493>
- **Code:** <https://github.com/yujiali/ggnn>, for molecules
  <https://github.com/microsoft/gated-graph-neural-network-samples>
- **Reference implementation:** PyTorch Geometric `GatedGraphConv`,
  <https://github.com/pyg-team/pytorch_geometric>
- **Further reading:** Miltiadis Allamanis, Marc Brockschmidt, Mahmoud Khademi, "Learning to
  Represent Programs with Graphs", ICLR 2018, <https://arxiv.org/abs/1711.00740>
