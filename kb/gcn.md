---
name: Graph Convolutional Network
aliases: [GCN, ChebNet]
authors: [Thomas N. Kipf, Max Welling]
organization: [University of Amsterdam, Canadian Institute for Advanced Research]
published: 2016-09-09
venue: ICLR 2017
field: graph
fields: [vision/classification, recommendation]
tags: [graph, message-passing, spectral, chebyshev-polynomials, semi-supervised, node-classification]
parameters:
  GCN (Cora): 23.0K
  ChebNet (MNIST): 2.06M
license: MIT
sinnd: faithful
---

# Graph Convolutional Network

A GCN layer replaces the features of every node by a weighted mean over the node and its neighbors,
followed by a linear map. Two such layers classify the papers of a citation network from 20 labeled
examples per class. ChebNet, its direct predecessor, filters over several steps at once.

## Purpose and applications

Convolutions need a grid. Citations, social networks and molecules are graphs, in which nodes have
different numbers of neighbors and no order. Earlier spectral methods needed the eigenvectors of the
whole graph. ChebNet avoids them with polynomials, and GCN simplifies ChebNet to a layer with a
single matrix.

The original task is semi-supervised: all nodes and links are known, but only a few nodes have a
label. The layer is also used for whole graphs and, without weights, for recommendations (LightGCN).

## Key innovations

- **Polynomial filters** (ChebNet): a polynomial of degree `K - 1` in the Laplacian of the graph
  reaches exactly `K - 1` steps. Chebyshev polynomials are computed by a recurrence of sparse
  products, without eigenvectors.
- **Pooling along a tree** (ChebNet): the nodes are sorted once so that nodes to be merged follow
  each other. Pooling is then as simple as for a signal.
- **First-order filters** (GCN, §2.2): each layer looks one step far and has one matrix. Depth gives
  the reach.
- **Renormalization trick** (GCN, §2.2): every node becomes a neighbor of itself before the degrees
  are counted, which keeps repeated layers stable.

## Architecture

Reference variant: the GCN for Cora with `V` = 2,708 papers, `E` = 10,556 entries of the adjacency
matrix (both directions of every link) and 1,433 words.

| Stage | Operation | Output shape |
|---|---|---|
| Input | words of every paper, scaled to sum 1 | `[V, 1433]` |
| Layer 1 | dropout, linear, mean over the neighbors, ReLU | `[V, 16]` |
| Layer 2 | dropout, linear, mean over the neighbors | `[V, 7]` |
| Output | softmax | `[V, 7]` |

The mean is not a plain one. With `d` as the number of neighbors including the node itself, the link
between `i` and `j` counts `1 / sqrt(d_i d_j)`, and the node itself `1 / d_i`.

**ChebNet for MNIST** treats the 784 pixels as nodes, each linked to its 8 nearest ones. The
coarsening merges pairs of nodes four times and fills up with nodes without links, which gives 976
nodes.

| Stage | Operation | Output shape |
|---|---|---|
| Input | pixels in the order of the coarsening | `[N, 976, 1]` |
| Filter 1 | 25 polynomials, ReLU | `[N, 976, 32]` |
| Pooling | maximum of 4 nodes | `[N, 244, 32]` |
| Filter 2 | 25 polynomials on the coarser graph, ReLU | `[N, 244, 64]` |
| Pooling | maximum of 4 nodes | `[N, 61, 64]` |
| Output | linear, ReLU, dropout, linear | `[N, 10]` |

## Features

- **Input:** features of the nodes and the links, with weights if there are any. Links have no
  direction.
- **Output:** a class per node (GCN) or per signal on a fixed graph (ChebNet).
- **Size:** the weights do not depend on the number of nodes. The filters of ChebNet do not either,
  but its dense layers do.
- **Cost:** grows linearly with the number of links.
- **Checkpoints:** none released; GCN trains in seconds.

## Compute and data

- **Training data:** Cora, Citeseer and Pubmed with 20 labels per class, NELL with one per class;
  for ChebNet MNIST and 20NEWS.
- **Training, GCN:** all nodes at once, at most 200 steps of Adam with a rate of 0.01, dropout 0.5
  and weight decay on the first layer. It stops when the validation loss no longer falls. This took
  4 s for Cora and 38 s for Pubmed on a GPU.
- **Results, GCN:** Cora 81.5%, Citeseer 70.3%, Pubmed 79.0%, NELL 66.0%. A network that ignores the
  links has 55.1% on Cora, the filter of ChebNet with three polynomials 81.2%.
- **Results, ChebNet:** MNIST 99.14%, where a classical CNN of the same form has 99.33%; 20NEWS
  68.26%, slightly below naive Bayes with 68.51%.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| ChebNet | 2016 | several steps per layer, pooling by coarsening the graph; predecessor | — |
| GraphSAGE | 2017 | samples neighbors and keeps the node apart from them, for graphs not seen in training | [GraphSAGE](graphsage.md) |
| R-GCN | 2017 | a matrix for every type of link | [R-GCN](r-gcn.md) |
| GAT | 2017 | learned weights of the neighbors | [GAT](gat.md) |
| GIN | 2018 | sum and an MLP instead of the mean | [GIN](gin.md) |
| SGC | 2019 | no activation between the layers, so all steps are computed once in advance; Cora 81.0% | — |
| LightGCN | 2020 | for recommendations, without matrices and activations | — |
| GCNII | 2020 | links to the first layer and near-identity matrices allow 64 layers; Cora 85.5% | — |

## Lineage

- **Predecessors:** ChebNet (Defferrard et al., 2016), spectral networks (Bruna et al., 2013), the
  graph neural network of Scarselli et al. (2009),
  [Gated Graph Neural Network](gated-graph-neural-network.md).
- **Successors:** [GraphSAGE](graphsage.md), [GAT](gat.md), [R-GCN](r-gcn.md), [GIN](gin.md);
  [STGCN](stgcn.md) and [DCRNN](dcrnn.md) for values on a graph that change over time.

## Strengths and weaknesses

### Strengths

- Small and fast: 23,040 weights and seconds of training for Cora.
- Learns from few labels, because each one also reaches the neighbors.
- Works on any graph without preprocessing beyond the degrees.

### Weaknesses

- Many layers make all nodes alike; the paper finds the best results with two or three layers.
- The weights of the neighbors come from the degrees only. [GAT](gat.md) learns them.
- No features or directions of links.
- Training uses the whole graph at once, which must fit into memory.
- A mean cannot count: some different graphs look the same to it, see [GIN](gin.md).

## SiNND

```sinnd
import std.nn

layer GraphConvolution(x: [V, C], @dtype(:int64) src: [E], @dtype(:int64) dst: [E], weight: [E];
                       out: int, dropout: float = 0.5, act: layer = ReLU) -> (y: [V, out]) {
    """
    The GCN layer (Eq. 2) with the renormalization trick: every node adds itself to its neighbors, and an
    edge counts 1 / sqrt(d_i d_j), where d is the number of neighbors including the node itself.
    """
    degree = SegmentReduce(weight, dst; size=V) + 1.0
    scale = weight ./ sqrt(Gather(degree, src) .* Gather(degree, dst))
    h = Linear(Dropout(x, p=dropout); out, use_bias=false)
    near = SegmentReduce(Gather(h, src) .* Unsqueeze(scale, axis=1), dst; size=V)
    y = act(near + h ./ Unsqueeze(degree, axis=1))
}

model GraphConvolutionalNetwork(x: [V, features], @dtype(:int64) src: [E], @dtype(:int64) dst: [E],
                                weight: [E];
                                features: int = 1433, hidden: int = 16, classes: int = 7)
    -> (y: [V, classes]) {
    """
    Classifies all nodes of a graph (Eq. 9), here the papers of Cora by their words. The words of every
    paper sum to 1. The edges hold both directions of every link and no loops; `weight` is 1 for a plain graph.
    """
    h = GraphConvolution(x, src, dst, weight; out=hidden)
    y = Softmax(GraphConvolution(h, src, dst, weight; out=classes, act=Identity), axis=1)
}

# --- ChebNet ---

layer Laplace(x: [N, V, C], @dtype(:int64) src: [E], @dtype(:int64) dst: [E], scale: [E])
    -> (y: [N, V, C]) {
    """Product with the scaled Laplacian L - I = -D^-1/2 A D^-1/2 (largest eigenvalue taken as 2)."""
    y = -SegmentReduce(Gather(x, src, axis=1) .* Reshape(scale, [E, 1]), dst; size=V, axis=1)
}

layer ChebyshevConvolution(x: [N, V, C], @dtype(:int64) src: [E], @dtype(:int64) dst: [E], weight: [E];
                           out: int, order: int = 25) -> (y: [N, V, out]) {
    """
    A filter that reaches `order - 1` steps: the sum of T_k(L) x W_k with the Chebyshev polynomials
    T_0 = 1, T_1 = L and T_k = 2 L T_(k-1) - T_(k-2).
    """
    assert order >= 2, "`order` must be at least 2"
    degree = SegmentReduce(weight, dst; size=V)
    scale = weight ./ sqrt(Gather(degree, src) .* Gather(degree, dst))
    before = x
    now = Laplace(x, src, dst, scale)
    y = Linear(before; out) + Linear(now; out, use_bias=false)
    for k in 2:order {
        next = 2.0 * Laplace(now, src, dst, scale) - before
        y = y + Linear(next; out, use_bias=false)
        before = now
        now = next
    }
}

layer GraphPool(x: [N, V, C]; size: int = 4) -> (y: [N, V / size, C]) {
    """Maximum of `size` nodes that follow each other: they are the ones merged by the coarsening."""
    y = Max(Rearrange(x, [N, (G, size), C], [N, G, size, C]), axes=2)
}

model ChebNet(img: [N, pixels], @dtype(:int64) pixel: [nodes],
              @dtype(:int64) src1: [E1], @dtype(:int64) dst1: [E1], weight1: [E1],
              @dtype(:int64) src2: [E2], @dtype(:int64) dst2: [E2], weight2: [E2];
              pixels: int = 784, nodes: int = 976, order: int = 25, pool: int = 4, widths: (int, int) = (32, 64),
              hidden: int = 512, classes: int = 10) -> (y: [N, classes]) {
    """
    GC32-P4-GC64-P4-FC512 for MNIST: the pixels are the nodes of a graph with 8 neighbors each. `pixel` gives
    the pixel of every node in the order of the coarsening, or `pixels` for a node that was filled in. The second
    graph is the first one after two coarsenings, with a quarter of the nodes. The scores have no softmax.
    """
    x = Gather(Concat(img, zeros([N, 1]), axis=1), pixel, axis=1)
    h = ReLU(ChebyshevConvolution(Unsqueeze(x, axis=2), src1, dst1, weight1; out=widths[0], order))
    h = GraphPool(h; size=pool)
    h = ReLU(ChebyshevConvolution(h, src2, dst2, weight2; out=widths[1], order))
    h = Rearrange(GraphPool(h; size=pool), [N, V, C], [N, (V, C)])
    y = Linear(Dropout(ReLU(Linear(h, out=hidden)), p=0.5), out=classes)
}
```

- **Fidelity:** faithful to the official GCN for Cora and to ChebNet for MNIST. Left out: scaling of
  the words, the 8-neighbor graph and its coarsening, which are computed once before the training.
- **Checked:** the GCN was trained five times in PyTorch after the official code and reached 80.4%
  to 81.7% on the test papers of Cora. With such weights the export gives the same probabilities
  within 3e-7. ChebNet was compared at full size with a transcription of the official code, with
  random weights, graphs and nodes without links: scores agree within 6e-7.
- **Laplacian:** ChebNet takes 2 as the largest eigenvalue, as the official code does, so the scaled
  Laplacian is the negative normalized adjacency matrix.
- **Parameters:** GCN 23,040 (1,433 x 16 + 16 x 7, no biases), ChebNet 2,056,586, almost all of them
  in the first dense layer.
- **Std ops:** `ReLU`, `SegmentReduce`, `sqrt`, `Gather`, `Linear`, `Dropout`, `Unsqueeze`,
  `Softmax`, `Identity`, `Reshape`, `Max`, `Rearrange`, `Concat`, `zeros`.
- **Local layers:** `GraphConvolution`, `Laplace`, `ChebyshevConvolution`, `GraphPool`.
- **ONNX:** exports with `sinnd-onnx`, 53 nodes for the GCN and 682 for ChebNet. Run the export with
  one thread in onnxruntime, which adds up messages wrongly on several.

## References

- **Paper:** Thomas N. Kipf, Max Welling, "Semi-Supervised Classification with Graph Convolutional
  Networks", ICLR 2017. <https://arxiv.org/abs/1609.02907>
- **Paper (ChebNet):** Michaël Defferrard, Xavier Bresson, Pierre Vandergheynst, "Convolutional
  Neural Networks on Graphs with Fast Localized Spectral Filtering", NIPS 2016.
  <https://arxiv.org/abs/1606.09375>
- **Code:** <https://github.com/tkipf/gcn>, ChebNet <https://github.com/mdeff/cnn_graph>
- **Reference implementation:** PyTorch Geometric `GCNConv` and `ChebConv`,
  <https://github.com/pyg-team/pytorch_geometric>
- **Further reading:** Joan Bruna et al., "Spectral Networks and Locally Connected Networks on
  Graphs", ICLR 2014, <https://arxiv.org/abs/1312.6203>; Felix Wu et al., "Simplifying Graph
  Convolutional Networks", ICML 2019, <https://arxiv.org/abs/1902.07153>; Xiangnan He et al.,
  "LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation", SIGIR 2020,
  <https://arxiv.org/abs/2002.02126>; Ming Chen et al., "Simple and Deep Graph Convolutional
  Networks", ICML 2020, <https://arxiv.org/abs/2007.02133>
