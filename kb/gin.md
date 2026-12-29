---
name: Graph Isomorphism Network
aliases: [GIN, GIN-0, GIN-ε]
authors: [Keyulu Xu, Weihua Hu, Jure Leskovec, Stefanie Jegelka]
organization: [Massachusetts Institute of Technology, Stanford University]
published: 2018-10-01
venue: ICLR 2019
field: graph
fields: [science]
tags: [graph, message-passing, graph-classification, weisfeiler-lehman, sum-aggregation, expressive-power]
parameters:
  GIN-0 (MUTAG, width 16): 2.44K
  GIN-ε (MUTAG, width 16): 2.44K
license: MIT
sinnd: faithful
---

# Graph Isomorphism Network

GIN adds up the neighbors of a node and sends the sum through an MLP. The paper proves that this
simple layer tells apart as many graphs as any network that passes messages between neighbors can,
and that the usual mean and maximum cannot.

## Purpose and applications

Graph networks were designed by intuition. The paper asks which graphs they can distinguish at all
and compares them with the Weisfeiler-Lehman (WL) test, an old procedure that tells most
non-isomorphic graphs apart by refining the colors of the nodes step by step.

GIN was built for the classification of whole graphs, such as molecules, proteins and social
networks. With features of bonds added it is also used for pre-training on molecules.

## Key innovations

- **A limit** (Lemma 2, Theorem 3): networks that read neighborhoods are at most as strong as the WL
  test. They reach it if different sets of neighbors, with repetitions, always give different
  results.
- **Sum instead of mean or maximum** (§4.1, §5.2): a mean sees only proportions and a maximum only
  which neighbors exist. A sum keeps the counts.
- **MLP instead of one linear map** (§5.1): a single layer with ReLU confuses some neighborhoods.
- **Readout of all layers** (§4.2): the sums over the nodes after every layer count, not only the
  last one.

## Architecture

Reference variant: GIN-0 for MUTAG, `G` molecules with `V` atoms of 7 kinds in total.

| Stage | Operation | Output shape |
|---|---|---|
| Input | kind of every atom, one-hot | `[V, 7]` |
| Layers 1 to 4 | sum over the node and its neighbors; twice linear, BatchNorm, ReLU | `[V, 16]` |
| Readout | sum over the atoms of every molecule, for the input and each layer | 5 times `[G, 7]` or `[G, 16]` |
| Output | linear and dropout for each readout, added | `[G, 2]` |

The authors count the input as a layer, so this is a network with 5 layers.

**GIN-ε** counts the node itself `1 + ε` times with a learned `ε`, which tells it apart from its
neighbors. **GIN-0** fixes `ε = 0` and was slightly better on the test data.

For social networks the width is 64, the readout is a mean, and the features are the degrees of the
nodes or, for Reddit, the same number for all.

## Features

- **Input:** features of the nodes, links without features and direction, and the number of nodes
  per graph.
- **Output:** scores per graph.
- **Size:** any number of nodes and graphs in a batch.
- **Checkpoints:** none released.

## Compute and data

- **Training data:** nine sets with 188 to 5,000 graphs: MUTAG, PTC, NCI1 and PROTEINS from biology
  and chemistry, five from social networks.
- **Training:** Adam with a rate of 0.01, halved every 50 epochs; width 16 or 32 for molecules and
  proteins.
- **Results, GIN-0:** MUTAG 89.4%, PROTEINS 76.2%, PTC 64.6%, NCI1 82.7%, IMDB-B 75.1%, IMDB-M
  52.3%, REDDIT-B 92.4%, REDDIT-5K 57.5%, COLLAB 80.2%.
- **Comparison:** the WL subtree kernel is better on MUTAG (90.4%) and NCI1 (86.0%) and worse on
  REDDIT-B (81.0%). With a mean instead of the sum, both Reddit sets are at chance level, 50.0% and
  20.0%.
- **Caution:** these are averages over 10 folds at the epoch that is best on the same folds, without
  a separate test set.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| GIN-ε | 2018 | learned weight of the node itself | — |
| Sum with one linear layer | 2018 | comparison in the paper, close to GIN on the test data | — |
| Mean | 2018 | comparison in the paper that stands for GCN | [GCN](gcn.md) |
| Maximum | 2018 | comparison in the paper that stands for GraphSAGE | [GraphSAGE](graphsage.md) |
| GIN with features of links | 2019 | adds the vector of a bond to that of the neighbor; pre-trained on molecules | — |
| PNA | 2020 | mean, maximum, minimum and deviation side by side, scaled by the degree | — |

## Lineage

- **Predecessors:** the WL test and its graph kernels, [Deep Sets](deep-sets.md) (sums as functions
  of sets), [GCN](gcn.md), [GraphSAGE](graphsage.md), [MPNN](mpnn.md).
- **Successors:** PNA, pre-trained networks for molecules, [Graphormer](graphormer.md).

## Strengths and weaknesses

### Strengths

- As strong as a network that passes messages between neighbors can be, with a proof.
- Simple: a sum and an MLP.
- Fits its training data almost perfectly, where weaker variants fail.

### Weaknesses

- Shares the limits of the WL test, which for example cannot tell apart some regular graphs.
- More strength does not always mean better results: on several sets the weaker variants are as good
  within the spread of the folds.
- Sums grow with the number of neighbors and depend on BatchNorm.
- The original layer has no features of links.

## SiNND

```sinnd
import std.nn

layer GINConvolution(x: [V, D], @dtype(:int64) src: [E], @dtype(:int64) dst: [E];
                     hidden: int, learn_eps: bool = false, pooling: enum(:add, :mean, :max) = :add)
    -> (y: [V, hidden]) {
    """
    The GIN layer (Eq. 4.1): the sum of a node and its neighbors goes through an MLP. GIN-0 treats the node
    like a neighbor; with `learn_eps` it counts 1 + eps (GIN-eps). `:mean` and `:max` are the weaker
    variants of the comparison.
    """
    if learn_eps {
        param eps: []
        pooled = SegmentReduce(Gather(x, src), dst; size=V, reduction=pooling) + (1.0 + eps) .* x
    } else {
        messages = Concat(Gather(x, src), x, axis=0)
        pooled = SegmentReduce(messages, Concat(dst, arange(V), axis=0); size=V, reduction=pooling)
    }
    h = ReLU(BatchNorm(Linear(pooled, out=hidden)))
    y = ReLU(BatchNorm(Linear(h, out=hidden)))
}

layer GraphOfNode(@dtype(:int64) nodes: [G]; size: int) -> (graph: [size]) {
    """The number of the graph of every node, for `G` graphs with `nodes` nodes that follow each other."""
    ends = CumSum(nodes, axis=0)
    graph = Sum(Where(Unsqueeze(arange(size), axis=1) .>= Unsqueeze(ends, axis=0), 1, 0), axes=1)
}

model GraphIsomorphismNetwork(x: [V, features], @dtype(:int64) src: [E], @dtype(:int64) dst: [E],
                              @dtype(:int64) nodes: [G];
                              features: int = 7, hidden: int = 16, classes: int = 2, layers: int = 5,
                              dropout: float = 0.5, learn_eps: bool = false,
                              pooling: enum(:add, :mean, :max) = :add, readout: enum(:add, :mean) = :add)
    -> (scores: [G, classes]) {
    """
    Scores the classes of `G` graphs, here the molecules of MUTAG. `x` marks the kind of every atom, the edges
    hold both directions of every bond. The readouts of all layers, with the input as the first one, are
    scored alone and added (Eq. 4.2). Social networks take the mean as `readout`.
    """
    graph = GraphOfNode(nodes; size=V)
    h = x
    scores = Dropout(Linear(SegmentReduce(h, graph; size=G, reduction=readout), out=classes), p=dropout)
    for i in 1:layers {
        h = GINConvolution(h, src, dst; hidden, learn_eps, pooling)
        pooled = SegmentReduce(h, graph; size=G, reduction=readout)
        scores = scores + Dropout(Linear(pooled, out=classes), p=dropout)
    }
}
```

- **Fidelity:** faithful to the official code with all of its options: `learn_eps`, sum, mean or
  maximum over the neighbors (`pooling`), sum or mean over the graph (`readout`). Left out:
  one-layer variants. The width of 16 is one of the two values that the paper tried for molecules;
  the official script has 64.
- **Checked:** against a transcription of the official `GraphCNN` with random weights and statistics
  on a batch of three graphs, for GIN-0, GIN-ε, mean and maximum over the neighbors, and the mean as
  readout: scores agree within 4e-6 (values up to 17).
- **Nodes without neighbors:** with `learn_eps` the official code divides by zero for the mean over
  no neighbors; here it is 0.
- **Parameters:** 2,440 for GIN-0 and 2,444 for GIN-ε. The official code creates the four numbers
  for GIN-0 too, but does not use them.
- **Std ops:** `SegmentReduce`, `Gather`, `Concat`, `arange`, `ReLU`, `BatchNorm`, `Linear`,
  `CumSum`, `Sum`, `Where`, `Unsqueeze`, `Dropout`.
- **Local layers:** `GINConvolution`, `GraphOfNode`.
- **ONNX:** exports with `sinnd-onnx`, 121 nodes. Run the export with one thread in onnxruntime,
  which adds up messages wrongly on several.

## References

- **Paper:** Keyulu Xu, Weihua Hu, Jure Leskovec, Stefanie Jegelka, "How Powerful are Graph Neural
  Networks?", ICLR 2019. <https://arxiv.org/abs/1810.00826>
- **Code:** <https://github.com/weihua916/powerful-gnns>
- **Reference implementation:** PyTorch Geometric `GINConv` and `GINEConv`,
  <https://github.com/pyg-team/pytorch_geometric>
- **Further reading:** Weihua Hu et al., "Strategies for Pre-training Graph Neural Networks", ICLR
  2020, <https://arxiv.org/abs/1905.12265>; Gabriele Corso et al., "Principal Neighbourhood
  Aggregation for Graph Nets", NeurIPS 2020, <https://arxiv.org/abs/2004.05718>
