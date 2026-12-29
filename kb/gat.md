---
name: Graph Attention Network
aliases: [GAT, GATv2]
authors: [Petar Veličković, Guillem Cucurull, Arantxa Casanova, Adriana Romero, Pietro Liò, et al.]
organization: [University of Cambridge, Universitat Autònoma de Barcelona, Montreal Institute for Learning Algorithms]
published: 2017-10-30
venue: ICLR 2018
field: graph
tags: [graph, message-passing, attention, multi-head, node-classification, inductive]
parameters:
  GAT (Cora): 92.4K
  GAT (PPI): 2.90M
  GATv2 (dictionary lookup): 20.6K
license: MIT
sinnd: faithful
---

# Graph Attention Network

In a GAT every node decides by attention how much each of its neighbors counts. GCN takes these
weights from the numbers of neighbors instead. GATv2 changes the order of two steps, after which
different nodes can really prefer different neighbors.

## Purpose and applications

[GCN](gcn.md) weights neighbors by their degrees and [GraphSAGE](graphsage.md) treats a random
sample alike. Often some neighbors matter more than others, and which ones should follow from their
features.

The networks classify nodes, either in a graph known during training or in new ones. The learned
weights can also be looked at.

## Key innovations

- **Attention over the neighbors** (§2.1): a small network scores each link from the features of
  both ends; a softmax over the links of a node turns the scores into weights.
- **Several heads** (§2.1): independent sets of weights, joined in the hidden layers and averaged in
  the last one.
- **Dynamic attention** (GATv2, §3.3): in GAT the order of the neighbors is the same for every node
  that asks, since the score is a sum of a part for each end. With the activation inside the sum,
  the order can depend on the asking node.

## Architecture

Reference variant: the GAT for Cora with `V` = 2,708 papers and 1,433 words.

| Stage | Operation | Output shape |
|---|---|---|
| Input | words of every paper, scaled to sum 1; links and a loop at every node | `[V, 1433]` |
| Layer 1 | 8 heads with 8 features, joined, ELU | `[V, 64]` |
| Layer 2 | 1 head | `[V, 7]` |
| Output | scores of the classes | `[V, 7]` |

A **head** multiplies all nodes by a matrix `W`. The score of the link from `j` to `i` is
`LeakyReLU(a · [W h_i, W h_j])` with a slope of 0.2. Since `a` meets both halves separately, the
score is a number for `i` plus one for `j`, each computed once per node.

**PPI** takes three layers: two with 4 heads of 256 features and a last one with 6 averaged heads
for 121 classes. The second layer adds its input to the output. **Pubmed** averages 8 heads in the
last layer.

**GATv2** scores with `a · LeakyReLU(W [h_i, h_j])`. In the **dictionary lookup** ten nodes hold a
key and a value each, ten others only a key, and every node of the second kind must find the value
for its key. One layer with one head suffices.

## Features

- **Input:** features of the nodes and the links, which may have a direction. Links have no
  features.
- **Output:** scores per node.
- **New graphs:** possible, since nothing depends on the number of nodes.
- **Cost:** linear in the numbers of nodes and links; all heads run in parallel.
- **Checkpoints:** the GAT for Cora and the two networks for the dictionary lookup with ten keys.

## Compute and data

- **Training data:** Cora, Citeseer and Pubmed with 20 labels per class; PPI with 20 graphs for
  training and 2 for the test.
- **Training:** Adam; for the citations strong regularization with dropout 0.6 on features and on
  the attention weights, so every node sees a random part of its neighbors. Training stops after 100
  epochs without progress.
- **Results, GAT:** Cora 83.0%, Citeseer 72.5%, Pubmed 79.0%; GCN has 81.5%, 70.3% and 79.0%. PPI
  0.973 micro F1; the same network with equal weights has 0.934.
- **Results, GATv2:** 100% on the dictionary lookup, where a GAT with one head cannot even fit the
  training data. ogbn-arxiv 71.87% (GAT 71.54%), ogbn-products 80.63% with one head (GAT 79.04%).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| GAT for PPI | 2017 | three layers, wider heads, a shortcut around the second layer | — |
| Const-GAT | 2017 | all neighbors count the same; comparison in the paper | — |
| GATv2 | 2021 | activation before the scoring vector: the ranking of neighbors depends on the node | — |
| Transformer | 2017 | attention by scalar products among all tokens | [Transformer](transformer.md) |
| Graphormer | 2021 | attention among all nodes, with the graph as a bias | [Graphormer](graphormer.md) |

## Lineage

- **Predecessors:** [GCN](gcn.md), [GraphSAGE](graphsage.md), attention for translation
  ([Bahdanau attention](bahdanau-attention.md)), [Transformer](transformer.md) (several heads).
- **Successors:** GATv2, [Graphormer](graphormer.md).

## Strengths and weaknesses

### Strengths

- Neighbors get different weights, also in graphs not seen in training.
- Uses all neighbors, without sampling.
- GATv2 costs no more than GAT and was better on all 12 benchmarks of its paper.

### Weaknesses

- GAT ranks the neighbors alike for all nodes. GATv2 repairs this.
- Without strong dropout it overfits on small citation graphs.
- One link reaches one step; far nodes need many layers.
- Attention does not always help: on some properties of molecules GCN and GIN are better than both.

## SiNND

```sinnd
import std.nn

layer GraphAttention(x: [V, D], @dtype(:int64) src: [E], @dtype(:int64) dst: [E];
                     out: int, heads: int = 1, dropout: float = 0.6, residual: bool = false)
    -> (y: [V, heads, out]) {
    """
    The GAT layer (Eq. 3 and 4): the score of an edge is LeakyReLU(a [W h_i || W h_j]), written as a part for
    the target `dst` and one for the source `src`. Every node takes the softmax over its incoming edges.
    """
    x = Dropout(x, p=dropout)
    h = Rearrange(Linear(x, out=heads * out, use_bias=false), [V, (heads, out)], [V, heads, out])
    param target: [heads, out]
    param target_bias: [heads]
    param source: [heads, out]
    param source_bias: [heads]
    param bias: [heads, out]
    score = Gather(Sum(h .* target, axes=2) .+ target_bias, dst) +
        Gather(Sum(h .* source, axes=2) .+ source_bias, src)
    share = Dropout(SegmentSoftmax(LeakyReLU(score, slope=0.2), dst; size=V), p=dropout)
    message = Gather(Dropout(h, p=dropout), src) .* Unsqueeze(share, axis=2)
    y = SegmentReduce(message, dst; size=V) .+ bias
    if residual {
        if D == out {
            y = y + Unsqueeze(x, axis=1)
        } else {
            y = y + Rearrange(Linear(x, out=heads * out), [V, (heads, out)], [V, heads, out])
        }
    }
}

model GraphAttentionNetwork(x: [V, features], @dtype(:int64) src: [E], @dtype(:int64) dst: [E];
                            features: int = 1433, hidden: int = 8, heads: int = 8, layers: int = 2,
                            classes: int = 7, out_heads: int = 1, residual: bool = false)
    -> (scores: [V, classes]) {
    """
    Scores the classes of all nodes, here of the papers of Cora by their words, which sum to 1 for every paper.
    The heads of the hidden layers are joined (Eq. 5), those of the last one averaged (Eq. 6). The edges hold both
    directions of every link; loops are added here. PPI: `features=50, hidden=256, heads=4, layers=3,
    classes=121, out_heads=6, residual=true`.
    """
    from = Concat(src, arange(V), axis=0)
    to = Concat(dst, arange(V), axis=0)
    h = x
    for i in 0:layers - 1 {
        h = GraphAttention(h, from, to; out=hidden, heads, residual=residual && i > 0)
        h = ELU(Rearrange(h, [V, H, F], [V, (H, F)]))
    }
    scores = Mean(GraphAttention(h, from, to; out=classes, heads=out_heads), axes=1)
}

# --- GATv2 ---

layer DynamicAttention(x: [V, D], @dtype(:int64) src: [E], @dtype(:int64) dst: [E];
                       out: int, heads: int = 1, share: bool = true) -> (y: [V, heads, out]) {
    """
    The layer of GATv2: LeakyReLU comes before the vector a, so the ranking of the sources depends on the
    target. With `share` targets and sources have the same weights.
    """
    value = Rearrange(Linear(x, out=heads * out, use_bias=false), [V, (heads, out)], [V, heads, out])
    query = value
    if !share {
        query = Rearrange(Linear(x, out=heads * out, use_bias=false), [V, (heads, out)], [V, heads, out])
    }
    param attention: [heads, out]
    score = Sum(LeakyReLU(Gather(query, dst) + Gather(value, src), slope=0.2) .* attention, axes=2)
    share_of = SegmentSoftmax(score, dst; size=V)
    y = SegmentReduce(Gather(value, src) .* Unsqueeze(share_of, axis=2), dst; size=V)
}

model GATv2DictionaryLookup(@dtype(:int64) key: [V], @dtype(:int64) value: [V],
                            @dtype(:int64) src: [E], @dtype(:int64) dst: [E], @dtype(:int64) asked: [Q];
                            entries: int = 10, dim: int = 128) -> (scores: [Q, entries]) {
    """
    The test on which GAT fails: every node `asked` has a key and must find the value of the source node with
    the same key. An unknown value is `entries`. Every source is connected to every node that asks.
    """
    x = ReLU(Embedding(key, num=entries + 1; dim) + Embedding(value, num=entries + 1; dim))
    h = DynamicAttention(x, src, dst; out=dim)
    scores = Linear(Gather(h[:, 0], asked), out=entries, use_bias=false)
}
```

- **Fidelity:** faithful to the released GAT for Cora, to the PPI network of the paper and to the
  released GATv2 for the dictionary lookup. Left out: scaling of the words. The classes follow from
  the scores by a softmax (Cora) or a sigmoid (PPI).
- **Checked:** with the released weights for Cora the export agrees with a transcription of the
  official dense code within 8e-7 (scores up to 4.1) and classifies 84.4% of the test papers
  correctly. The PPI network agrees with random weights within 4e-6. With the released weights of
  GATv2 all 2,000 values of 200 random dictionaries are found, and the scores agree with `GATv2Conv`
  of PyTorch Geometric within 4e-6.
- **Biases:** the paper has none in the scores, the official code has two numbers per head. They act
  before LeakyReLU, so they change the result: without them scores of the released network move by
  up to 0.07.
- **Loops:** `GraphAttentionNetwork` adds a loop to every node, so the links must not contain any.
  In the dictionary lookup there are none.
- **Dropout:** the official model for the dictionary lookup applies dropout to the result of the
  layer even when it is tested; the block does not.
- **Parameters:** 92,391 as in the released file; 2,901,150 for PPI; 20,608 for the dictionary
  lookup, as in the released file, which stores the shared matrix twice.
- **Std ops:** `Dropout`, `Rearrange`, `Linear`, `Gather`, `Sum`, `SegmentSoftmax`, `LeakyReLU`,
  `Unsqueeze`, `SegmentReduce`, `Concat`, `arange`, `ELU`, `Mean`, `ReLU`, `Embedding`.
- **Local layers:** `GraphAttention`, `DynamicAttention`.
- **ONNX:** exports with `sinnd-onnx`, 98 nodes for `GraphAttentionNetwork` and 45 for
  `GATv2DictionaryLookup`. Run the export with one thread in onnxruntime, which adds up messages
  wrongly on several.

## References

- **Paper:** Petar Veličković, Guillem Cucurull, Arantxa Casanova, Adriana Romero, Pietro Liò,
  Yoshua Bengio, "Graph Attention Networks", ICLR 2018. <https://arxiv.org/abs/1710.10903>
- **Paper (GATv2):** Shaked Brody, Uri Alon, Eran Yahav, "How Attentive are Graph Attention
  Networks?", ICLR 2022. <https://arxiv.org/abs/2105.14491>
- **Code:** <https://github.com/PetarV-/GAT>, GATv2
  <https://github.com/tech-srl/how_attentive_are_gats>
- **Reference implementation:** PyTorch Geometric `GATConv` and `GATv2Conv`,
  <https://github.com/pyg-team/pytorch_geometric>
