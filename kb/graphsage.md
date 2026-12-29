---
name: GraphSAGE
aliases: [SAGE, PinSAGE]
authors: [William L. Hamilton, Rex Ying, Jure Leskovec]
organization: [Stanford University]
published: 2017-06-07
venue: NIPS 2017
field: graph
fields: [recommendation]
tags: [graph, message-passing, inductive, neighbor-sampling, lstm, node-classification, embeddings]
parameters:
  GraphSAGE-mean (PPI): 109K
  GraphSAGE-GCN (PPI): 109K
  GraphSAGE-pool (PPI): 359K
  GraphSAGE-LSTM (PPI): 393K
license: MIT
sinnd: faithful
---

# GraphSAGE

GraphSAGE computes the vector of a node from its own features and a random sample of its neighbors.
It learns a function instead of a vector per node, so it works for new nodes and for graphs it has
never seen. PinSAGE applied the idea to the three billion nodes of Pinterest.

## Purpose and applications

Methods such as DeepWalk learn one vector per node and must train again when a node is added.
[GCN](gcn.md) was presented for one fixed graph, all of it in memory. In social networks and shops,
new nodes appear all the time.

GraphSAGE is used for node classification, for vectors that other systems search or rank, and as a
way to train on graphs that do not fit into memory.

## Key innovations

- **Functions instead of vectors:** the network depends on the features of a node and its
  neighborhood only.
- **Sampling** (§3.1): each node reads a fixed number of random neighbors, 25 and 10 in the two
  layers, so the cost per node does not depend on its degree.
- **Aggregators** (§3.3): mean, LSTM over a random order, or maximum after a dense layer. The node
  itself is joined to the result instead of averaged with it.
- **Importance pooling** (PinSAGE, §3.2): the neighbors of a node are those that short random walks
  visit most, weighted by the number of visits.

## Architecture

Reference variant: GraphSAGE-mean for PPI, classifying `N` proteins with 50 features into 121
classes. A protein can have several classes.

| Stage | Operation | Output shape |
|---|---|---|
| Sampling | 10 neighbors of every node, 25 neighbors of each of them | `[10N]`, `[250N]` |
| Layer 1 | mean over the neighbors; linear for the node and for the mean, joined; ReLU | `[N, 256]`, `[10N, 256]` |
| Layer 2 | the same without ReLU, for the `N` nodes | `[N, 256]` |
| Embedding | scaled to length 1 | `[N, 256]` |
| Output | linear, sigmoid | `[N, 121]` |

The nodes to classify are also read through layer 1, with the same 10 neighbors that layer 2 uses.

**Aggregators:** `:gcn` averages the node with its neighbors and has one matrix of width 256.
`:pool` sends each neighbor through a dense layer of 512 units and takes the maximum. `:lstm` reads
the neighbors with 128 units.

**PinSAGE** has two layers without random sampling. A dense layer of 2,048 units reads the
neighbors, their weighted sum is joined with the node, and a dense layer with 1,024 units and
scaling to length 1 follows. Two more dense layers give the final vector.

## Features

- **Input:** features of the nodes and lists of neighbors. Nodes without features can get a learned
  vector each, which gives up on new nodes.
- **Output:** a vector of length 1 per node, and classes.
- **Cost per node:** fixed by the sample sizes, but it multiplies with every layer: 260 nodes are
  read for one result.
- **Randomness:** two runs differ, since the neighbors are drawn anew.
- **Checkpoints:** none released.

## Compute and data

- **Training data:** a citation graph with 302,424 papers, Reddit with 232,965 posts, and PPI with
  24 graphs of proteins, of which 20 are for training.
- **Training:** with labels, or without them by pulling nodes together that occur on the same random
  walk. Adam, batches of 512, 10 epochs with labels.
- **Results (micro F1 with labels; GCN / mean / LSTM / pool):** citations 0.772 / 0.820 / 0.832 /
  0.839, Reddit 0.930 / 0.950 / 0.954 / 0.948, PPI 0.500 / 0.598 / 0.612 / 0.600. The features alone
  give 0.575, 0.585 and 0.422.
- **PinSAGE:** trained on 1.2 billion pairs of pins with 16 K80 GPUs. 67% hit rate for related pins,
  against 27% for features of image and text; users saved 10 to 30% more of the recommended pins.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| GraphSAGE without labels | 2017 | the same network, trained with random walks; Reddit 0.907 with the LSTM | — |
| GraphSAGE-GCN | 2017 | averages the node with its neighbors, close to a GCN | [GCN](gcn.md) |
| PinSAGE | 2018 | neighbors by random walks, harder negative examples over time, 3 billion nodes | — |
| GAT | 2017 | reads all neighbors with learned weights; 0.973 on PPI, where the best GraphSAGE of its authors has 0.768 | [GAT](gat.md) |

## Lineage

- **Predecessors:** [GCN](gcn.md) (mean over the neighbors), DeepWalk (random walks as training
  signal), PointNet (maximum over a set; [PointNet](pointnet.md)), [LSTM](lstm.md).
- **Successors:** PinSAGE, [GAT](gat.md), [GIN](gin.md).

## Strengths and weaknesses

### Strengths

- Handles new nodes and new graphs without further training.
- Memory and time per batch are known in advance, also for graphs with billions of links.
- Keeping the node apart from its neighbors helps clearly compared with the GCN form.

### Weaknesses

- Sampling adds noise, and rare but important neighbors can be missed.
- The number of nodes read grows exponentially with the layers, so two are usual.
- The LSTM depends on the order of the neighbors and is about twice as slow as pooling.
- All neighbors count alike. [GAT](gat.md) weights them.
- Mean and maximum lose how often a neighbor occurs, see [GIN](gin.md).

## SiNND

```sinnd
import std.nn

# --- aggregators: a node x and its S sampled neighbors ---

layer MeanAggregator(x: [N, D], near: [N, S, D]; out: int, act: layer = ReLU) -> (y: [N, 2out]) {
    """The mean of the neighbors; the node itself keeps its own weights and its own half of the output."""
    y = act(Concat(Linear(x; out, use_bias=false), Linear(Mean(near, axes=1); out, use_bias=false), axis=1))
}

layer GCNAggregator(x: [N, D], near: [N, S, D]; out: int, act: layer = ReLU) -> (y: [N, 2out]) {
    """The mean over the node and its neighbors with one weight matrix, as in GCN (Eq. 2)."""
    y = act(Linear(Mean(Concat(Unsqueeze(x, axis=1), near, axis=1), axes=1), out=2out, use_bias=false))
}

layer PoolAggregator(x: [N, D], near: [N, S, D]; out: int, hidden: int = 512, act: layer = ReLU)
    -> (y: [N, 2out]) {
    """The maximum over the neighbors after a dense layer (Eq. 3)."""
    pooled = Max(ReLU(Linear(near, out=hidden)), axes=1)
    y = act(Concat(Linear(x; out, use_bias=false), Linear(pooled; out, use_bias=false), axis=1))
}

layer LSTMAggregator(x: [N, D], near: [N, S, D]; out: int, hidden: int = 128, act: layer = ReLU)
    -> (y: [N, 2out]) {
    """An LSTM reads the neighbors in their random order. It stops after as many steps as rows are not zero."""
    (steps, _, _) = LSTM(near; hidden)
    used = Where(Max(abs(near), axes=2) .> 0.0, 1, 0)
    last = arange(N) * S + max(Sum(used, axes=1), 1) - 1
    read = Gather(Rearrange(steps, [N, S, H], [(N, S), H]), last)
    y = act(Concat(Linear(x; out, use_bias=false), Linear(read; out, use_bias=false), axis=1))
}

layer Aggregator(x: [N, D], near: [N, S, D];
                 kind: enum(:mean, :gcn, :pool, :lstm), out: int, act: layer) -> (y: [N, 2out]) {
    """One of the four aggregators."""
    if kind == :mean {
        y = MeanAggregator(x, near; out, act)
    } else if kind == :gcn {
        y = GCNAggregator(x, near; out, act)
    } else if kind == :pool {
        y = PoolAggregator(x, near; out, act)
    } else {
        y = LSTMAggregator(x, near; out, act)
    }
}

# --- models ---

layer SampleNeighbors(@dtype(:int64) nodes: [N], @dtype(:int64) table: [R, M]; samples: int)
    -> (near: [N * samples]) {
    """Draws `samples` columns of the table, the same ones for all nodes, and reads the neighbors there."""
    (_, column) = TopK(random_uniform_like(zeros([M])), k=samples)
    near = Rearrange(Gather(Gather(table, nodes), column, axis=1), [N, S], [(N, S)])
}

model GraphSAGE(@dtype(:int64) nodes: [N], x: [R, features], @dtype(:int64) table: [R, M];
                features: int = 50, classes: int = 121, dim: int = 128, samples: (int, int) = (25, 10),
                aggregator: enum(:mean, :gcn, :pool, :lstm) = :mean)
    -> (y: [N, classes], embedding: [N, 2dim]) {
    """
    Classifies `nodes` from two rounds of sampled neighbors, here the proteins of PPI with several labels each.
    `table` lists M neighbors of every node, drawn with repetition where a node has fewer. The last row of
    `x` and `table` stands for a missing neighbor: zeros, and its own number.
    """
    let (far, close) = samples
    near = SampleNeighbors(nodes, table; samples=close)
    beyond = SampleNeighbors(near, table; samples=far)
    let first = Aggregator(; kind=aggregator, out=dim, act=ReLU)
    let second = Aggregator(; kind=aggregator, out=dim, act=Identity)
    around = Gather(x, near)
    h = first(Gather(x, nodes), Rearrange(around, [(N, close), D], [N, close, D]))
    around = first(around, Rearrange(Gather(x, beyond), [(B, far), D], [B, far, D]))
    embedding = L2Normalize(second(h, Rearrange(around, [(N, close), W], [N, close, W])), axis=1, eps=1e-6)
    y = sigmoid(Linear(embedding, out=classes))
}

layer PinSAGEConvolution(x: [V, D], @dtype(:int64) near: [V, T], visits: [V, T]; hidden: int, out: int)
    -> (y: [V, out]) {
    """Algorithm 1 of PinSAGE: neighbors count as much as random walks visit them."""
    pooled = Sum(Gather(ReLU(Linear(x, out=hidden)), near) .* Unsqueeze(visits, axis=2), axes=1)
    y = L2Normalize(ReLU(Linear(Concat(x, pooled, axis=1); out)), axis=1)
}

model PinSAGE(x: [V, features], @dtype(:int64) near: [V, T], visits: [V, T];
              features: int = 4353, hidden: int = 2048, dim: int = 1024, layers: int = 2) -> (z: [V, dim]) {
    """
    Embeds the pins of Pinterest: `x` holds 4,096 features of the image, 256 of the text and the logarithm of the
    degree. `near` lists the T nodes that random walks from a node visit most, `visits` their shares, which sum to 1.
    """
    h = x
    for i in 0:layers {
        h = PinSAGEConvolution(h, near, visits; hidden, out=dim)
    }
    z = Linear(ReLU(Linear(h, out=dim)), out=dim, use_bias=false)
}
```

- **Fidelity:** faithful to the official code with labels, with all four aggregators and the
  sampling. PinSAGE has no official code and follows Algorithms 1 and 2 of its paper, with 1,024 as
  the width of the first of the last two layers, which the paper does not state. Left out: the loss
  on random walks, identity features, and the random walks of PinSAGE.
- **Checked:** against transcriptions of the official TensorFlow layers with random weights and the
  same draws, for every aggregator, with a node without neighbors: probabilities agree within 6e-8.
  PinSAGE agrees at full size with a direct transcription of the paper within 8e-7 (values up to
  1.3).
- **Sampling:** as in the official code, one random draw picks the columns of the table for all
  nodes together. Where a node has fewer than `M` neighbors, the table repeats them.
- **LSTM:** the official cell adds 1 to its forget gate; here this is part of the bias.
- **Parameters:** 109,433 for `:mean` and `:gcn`, 359,033 for `:pool` and 392,825 for `:lstm`, which
  has two bias vectors per LSTM where the official cell has one. `PinSAGE` has 22,816,768 for the
  4,353 features of the paper.
- **Std ops:** `ReLU`, `Concat`, `Linear`, `Mean`, `Unsqueeze`, `Max`, `LSTM`, `Where`, `abs`,
  `arange`, `max`, `Sum`, `Gather`, `Rearrange`, `TopK`, `random_uniform_like`, `zeros`, `Identity`,
  `L2Normalize`, `sigmoid`.
- **Local layers:** `MeanAggregator`, `GCNAggregator`, `PoolAggregator`, `LSTMAggregator`,
  `Aggregator`, `SampleNeighbors`, `PinSAGEConvolution`.
- **ONNX:** exports with `sinnd-onnx`, 59 nodes for `GraphSAGE` and 39 for `PinSAGE`. onnxruntime
  1.32 draws random numbers only up to opset 21.

## References

- **Paper:** William L. Hamilton, Rex Ying, Jure Leskovec, "Inductive Representation Learning on
  Large Graphs", NIPS 2017. <https://arxiv.org/abs/1706.02216>
- **Paper (PinSAGE):** Rex Ying, Ruining He, Kaifeng Chen, Pong Eksombatchai, William L. Hamilton,
  Jure Leskovec, "Graph Convolutional Neural Networks for Web-Scale Recommender Systems", KDD 2018.
  <https://arxiv.org/abs/1806.01973>
- **Code:** <https://github.com/williamleif/GraphSAGE>
- **Reference implementation:** PyTorch Geometric `SAGEConv`,
  <https://github.com/pyg-team/pytorch_geometric>
