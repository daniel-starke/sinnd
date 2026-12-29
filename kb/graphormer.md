---
name: Graphormer
authors: [Chengxuan Ying, Tianle Cai, Shengjie Luo, Shuxin Zheng, Guolin Ke, et al.]
organization: [Dalian University of Technology, Princeton University, Peking University, Microsoft Research Asia]
published: 2021-06-09
venue: NeurIPS 2021
field: graph
fields: [science]
tags: [graph, transformer, attention-bias, shortest-path, molecules, self-attention]
parameters:
  Graphormer Slim: 489K
  Graphormer Small: 12.5M
  Graphormer Base: 47.7M
  Graphormer Large: 159.3M
license: MIT
sinnd: faithful
---

# Graphormer

Graphormer is a plain Transformer for graphs. All nodes attend to each other, and the graph enters
only as numbers added to the attention scores, computed from the shortest paths. It won the graph
track of the OGB Large-Scale Challenge 2021.

## Purpose and applications

A Transformer sees a set and knows nothing about links. Limiting attention to neighbors, as in
[GAT](gat.md), brings back the limits of message passing: information needs many layers to travel
far. Graphormer lets every node see all others and tells the attention how they are connected.

It was built to predict properties of molecules from their bonds, without positions of the atoms. A
later version for positions in space won the Open Catalyst Challenge 2021.

## Key innovations

- **Centrality encoding** (Eq. 5): learned vectors for the number of links of a node are added to
  its features.
- **Spatial encoding** (Eq. 6): each head has a learned number for every length of the shortest path
  between two nodes and adds it to the score of the pair.
- **Edge encoding** (Eq. 7): the features of the links along the shortest path are averaged with
  weights per position and added to the score too.
- **Virtual node** (§3.2): an extra node connected to all others collects the answer, like the class
  token of [BERT](bert.md). Its distance has a number of its own.
- **Expressive power** (§3.3): with suitable weights a layer can do the steps of [GIN](gin.md),
  [GCN](gcn.md) and [GraphSAGE](graphsage.md), and shortest paths tell apart graphs that the
  Weisfeiler-Lehman test cannot.

## Architecture

Reference variant: the released base model for a molecule with `V` atoms and `E` directed bonds.

| Stage | Operation | Output shape |
|---|---|---|
| Atoms | sum of 9 embeddings, one per feature, and of two for the number of bonds | `[V, 768]` |
| Paths | shortest paths between all pairs by Floyd-Warshall | `[V, V]` |
| Input | virtual node in front, layer norm | `[V + 1, 768]` |
| Bias | embedding of the length, mean over the first 5 bonds of the path | `[32, V + 1, V + 1]` |
| 12 layers | attention with 32 heads and the bias; two dense layers with GELU | `[V + 1, 768]` |
| Output | virtual node: linear, GELU, layer norm, linear | `[1]` |

The bias is computed once and used by all layers.

For the **edge encoding** each bond has 3 features with a learned number per head. The numbers of
the bond at position `k` of the path go through a matrix of its own, and the sum is divided by the
length of the path, at most 5.

The hidden width of the dense layers equals the width of the model, not 4 times as much. This saves
weights and hardly changes the results.

## Features

- **Input:** the integer features of atoms and bonds as defined by the Open Graph Benchmark.
- **Output:** numbers for the whole graph.
- **Size:** distances up to 510 are known; pairs without a path get a value of their own.
- **Checkpoints:** base models for PCQM4M in both versions and one prepared for MolHIV.

## Compute and data

- **Training data:** PCQM4M-LSC, 3.8 million molecules with the gap between the highest occupied and
  lowest free orbital (HOMO-LUMO), computed by density functional theory.
- **Training:** AdamW for 1 million steps with batches of 1,024, about 2 days on 8 V100 GPUs.
- **PCQM4M-LSC**, mean absolute error in eV for validation: 0.1234, and 0.1264 for the small model;
  the best graph network has 0.1395. Together with ExpC networks 0.1200 on the test set.
- **PCQM4Mv2:** 0.0864 for the later base model with the norms after the sums, 0.0889 with the norms
  before.
- **ZINC:** 0.122 for the slim model, against 0.139 for SAN.
- **After pre-training on PCQM4M:** 80.51% area under the ROC curve on MolHIV (47.0M weights) and
  31.39% average precision on MolPCBA (119.5M).
- **Parts:** without any encoding of the distances the error is 0.2276 at 100,000 steps, with all
  three encodings 0.1304.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Graphormer Small | 2021 | 6 layers with 512 numbers; `layers=6, dim=512, hidden=512` | — |
| Graphormer Slim | 2021 | 12 layers with 80 numbers, 8 heads and up to 20 bonds of a path, for ZINC | — |
| Graphormer v1 | 2021 | norms before attention and dense layers, a single linear layer as output | — |
| Graphormer v2 | 2021 | norms after the sums, as in the block; better for new molecules | — |
| Graphormer Large | 2022 | 24 layers with 1,024 numbers; no better than the base model | — |
| Graphormer-3D | 2022 | Euclidean distances instead of paths, for catalysts | — |
| GT | 2020 | attention among linked nodes only, eigenvectors of the Laplacian as positions | — |
| SAN | 2021 | the whole spectrum of the Laplacian as positions | — |
| GraphGPS | 2022 | message passing next to attention in every layer | — |

## Lineage

- **Predecessors:** [Transformer](transformer.md), [BERT](bert.md), [GAT](gat.md), GT.
- **Successors:** Graphormer-3D, GraphGPS.

## Strengths and weaknesses

### Strengths

- Every node sees every other one in each layer.
- The Transformer itself is unchanged; only the scores get an extra term.
- Learns well from millions of molecules and transfers to small data sets.

### Weaknesses

- Memory and time grow with the square of the number of nodes, those of the paths with the cube. The
  authors name large graphs as an open problem.
- Among several shortest paths of the same length one is chosen by the numbering of the nodes, so
  the edge encoding can change with the order.
- On small data sets it needs pre-training or strong augmentation.

## SiNND

```sinnd
import std.nn

# --- the graph as distances and paths ---

layer ShortestPaths(adjacent: [V, V]) -> (distance: [V, V], next: [V, V]) {
    """
    Floyd-Warshall: round `k` allows paths through node `k` and keeps the shorter one. `next` is the node that follows on the
    path from row to column. Unreachable pairs get 510.
    """
    same = Unsqueeze(arange(V), axis=1) .== arange(V)
    distance = Where(same, 0.0, Where(adjacent .> 0.0, 1.0, 510.0))
    next = Expand(Unsqueeze(arange(V), axis=0), shape=[V, V])
    scan k in arange(V) {
        to_k = Gather(distance, Unsqueeze(k, axis=0), axis=1)
        from_k = Gather(distance, Unsqueeze(k, axis=0), axis=0)
        shorter = to_k .+ from_k .< distance
        next = Where(shorter, Gather(next, Unsqueeze(k, axis=0), axis=1), next)
        distance = Where(shorter, to_k .+ from_k, distance)
    }
    distance = min(distance, 510.0)
}

# --- encodings ---

layer FeatureEmbedding(@dtype(:int64) x: [S..., F]; dim: int, per_feature: int = 512, first: int) -> (y: [S..., F, dim]) {
    """Embeds several integer features with one table, `per_feature` rows for each. Row 0 stands for nothing."""
    y = Embedding(x .+ arange(F) * per_feature .+ first, num=F * per_feature + 1; dim)
}

layer AttentionBias(distance: [V, V], next: [V, V], bond: [V, V], rows: [R, K]; heads: int, hops: int, edge_hops: int = 128)
    -> (bias: [heads, V + 1, V + 1]) {
    """
    Spatial encoding (Eq. 6): a number per head for every distance. Edge encoding (Eq. 7): the features of the first `hops` edges on
    the path, each through its own matrix, divided by the length. `bond` numbers the edges between two nodes from 1, `rows` lists the
    features of each. The virtual node, in front, has a distance of its own.
    """
    param hop_weight: [edge_hops, heads, heads]
    param virtual_distance: [heads]
    param edge_table: [512K + 1, heads]
    """One row for every feature of an edge; row 0 stands for no edge."""
    spatial = Embedding(round(distance) + 1, num=512, dim=heads)
    total = zeros([V, V, heads])
    target = Unsqueeze(arange(V), axis=0)
    node = Expand(Unsqueeze(arange(V), axis=1), shape=[V, V])
    for hop in 0:hops {
        after = Gather(Reshape(next, shape=[V * V]), node * V .+ target)
        crossed = Gather(Reshape(bond, shape=[V * V]), node * V + after)
        features = Gather(rows, Where((node .!= after) .& (distance .< 510.0), crossed, 0))
        total = total + Mean(Gather(edge_table, features), axes=2) * hop_weight[hop]
        node = after
    }
    length = min(max(distance, 1.0), hops)
    inner = Rearrange(spatial + total ./ Unsqueeze(length, axis=2), [V, W, H], [H, V, W])
    side = Unsqueeze(Unsqueeze(virtual_distance, axis=1), axis=2)
    lower = Concat(Expand(side, shape=[heads, V, 1]), inner, axis=2)
    bias = Concat(Expand(side, shape=[heads, 1, V + 1]), lower, axis=1)
}

# --- Transformer ---

layer Layer(x: [N, T, D], bias: [N, heads, T, T]; heads: int, hidden: int, pre_norm: bool) -> (y: [N, T, D]) {
    """Transformer encoder layer whose attention scores get the bias. The norms come before (Eq. 8 and 9) or after the sums."""
    if pre_norm {
        h = x + MultiHeadAttention(LayerNorm(x), mask=bias; heads)
        y = h + Linear(GELU(Linear(LayerNorm(h), out=hidden)), out=D)
    } else {
        h = LayerNorm(x + MultiHeadAttention(x, mask=bias; heads))
        y = LayerNorm(h + Linear(GELU(Linear(h, out=hidden)), out=D))
    }
}

model Graphormer(@dtype(:int64) x: [V, atom_features], @dtype(:int64) src: [E], @dtype(:int64) dst: [E],
                 @dtype(:int64) edge: [E, edge_features];
                 atom_features: int = 9, edge_features: int = 3, dim: int = 768, layers: int = 12, heads: int = 32,
                 hidden: int = 768, hops: int = 5, pre_norm: bool = false, targets: int = 1) -> (y: [targets]) {
    """
    Predicts properties of a molecule, by default the HOMO-LUMO gap in eV. `x` and `edge` are the integer features of atoms and bonds as in the Open Graph Benchmark; every
    bond is listed in both directions.
    """
    param virtual_node: [dim]
    param output_bias: [1]
    at = Unsqueeze(src * V + dst, axis=1)
    adjacent = Reshape(ScatterND(zeros([V * V]), at, ones([E])), shape=[V, V])
    bond = Reshape(ScatterND(zeros([V * V]), at, arange(E, step=1.0) + 1.0), shape=[V, V])
    rows = Pad(edge .+ arange(edge_features) * 512 .+ 3, pads=(1, 0, 0, 0))
    (distance, next) = ShortestPaths(adjacent)
    degree = round(Sum(adjacent, axes=1)) + 1
    atoms = Sum(FeatureEmbedding(x; dim, first=2), axes=1)
    centrality = Embedding(degree, num=512; dim) + Embedding(degree, num=512; dim)
    h = LayerNorm(Concat(Unsqueeze(virtual_node, axis=0), atoms + centrality, axis=0))
    bias = Unsqueeze(AttentionBias(distance, next, round(bond), rows; heads, hops), axis=0)
    h = Unsqueeze(h, axis=0)
    for i in 0:layers {
        h = Layer(h, bias; heads, hidden, pre_norm)
    }
    y = Linear(LayerNorm(GELU(Linear(h[0, 0, :], out=dim))), out=targets, use_bias=false) .+ output_bias
}
```

- **Fidelity:** faithful to the base model of the released code (v2), from the integer features to
  the result, with the search for the shortest paths. `pre_norm=true` puts the norms before
  attention and dense layers. Left out: padding, since the block takes one molecule at a time, and
  dropout. The slim model for ZINC has smaller tables, which the block does not offer.
- **Checked:** with the released weights for both versions of PCQM4M (converted for Hugging Face)
  against a transcription of the official code: 12 molecules and one of two separate parts agree
  within 6e-6. With the weights for PCQM4Mv2 the mean absolute error of the exported model on 1,000
  random validation molecules is 0.0856 eV; the authors state 0.0865 for all 73,545. The variant
  with norms before agrees with random weights within 1.2e-6.
- **Norms:** the paper (Eq. 8 and 9) has the norms before attention and dense layers. The released
  models for PCQM4M have them after the sums, and so does the block by default.
- **Paths:** the released code finds the bonds of a path by recursion. The block keeps the next node
  for every pair, which gives the same path.
- **Parameters:** 47,677,505 as in the released files. The paper states 47.1M for the first version,
  whose output is smaller. The tables have room for 512 values per feature, far more than are used.
- **Std ops:** `Unsqueeze`, `arange`, `Where`, `Expand`, `Gather`, `min`, `Embedding`, `round`,
  `zeros`, `Reshape`, `Mean`, `max`, `Rearrange`, `Concat`, `MultiHeadAttention`, `LayerNorm`,
  `Linear`, `GELU`, `ScatterND`, `ones`, `Pad`, `Sum`.
- **Local layers:** `ShortestPaths`, `FeatureEmbedding`, `AttentionBias`, `Layer`.
- **ONNX:** exports with `sinnd-onnx`, 453 nodes.

## References

- **Paper:** Chengxuan Ying, Tianle Cai, Shengjie Luo, Shuxin Zheng, Guolin Ke, Di He, Yanming Shen,
  Tie-Yan Liu, "Do Transformers Really Perform Bad for Graph Representation?", NeurIPS 2021.
  <https://arxiv.org/abs/2106.05234>
- **Code:** <https://github.com/microsoft/Graphormer>
- **Reference implementation:** weights for Hugging Face,
  <https://huggingface.co/clefourrier/graphormer-base-pcqm4mv2>
- **Further reading:** Yu Shi et al., "Benchmarking Graphormer on Large-Scale Molecular Modeling
  Datasets", 2022, <https://arxiv.org/abs/2203.04810>; Vijay Prakash Dwivedi, Xavier Bresson, "A
  Generalization of Transformer Networks to Graphs", 2020, <https://arxiv.org/abs/2012.09699>; Devin
  Kreuzer et al., "Rethinking Graph Transformers with Spectral Attention", NeurIPS 2021,
  <https://arxiv.org/abs/2106.03893>; Ladislav Rampášek et al., "Recipe for a General, Powerful,
  Scalable Graph Transformer", NeurIPS 2022, <https://arxiv.org/abs/2205.12454>
