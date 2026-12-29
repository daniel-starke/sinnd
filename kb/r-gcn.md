---
name: Relational Graph Convolutional Network
aliases: [R-GCN]
authors: [Michael Schlichtkrull, Thomas N. Kipf, Peter Bloem, Rianne van den Berg, Ivan Titov, et al.]
organization: [University of Amsterdam, VU Amsterdam, Canadian Institute for Advanced Research]
published: 2017-03-17
venue: ESWC 2018
field: graph
fields: [language]
tags: [graph, message-passing, knowledge-graph, link-prediction, entity-classification, distmult]
parameters:
  R-GCN (MUTAG): 11.4M
  R-GCN with DistMult (FB15k-237): 10.3M
license: MIT
sinnd: faithful
---

# Relational Graph Convolutional Network

R-GCN is a graph convolution for knowledge graphs, where links have a type and a direction. Every
type has a matrix of its own, built from shared parts so that rare types do not overfit. The network
classifies entities and, with a simple scoring function, finds missing facts.

## Purpose and applications

Knowledge bases store facts as triples such as (Mikhail Baryshnikov, educated at, Vaganova Academy).
Many facts are missing, but often follow from others. [GCN](gcn.md) treats all links alike and
cannot use their meaning. Methods that learn one vector per entity, such as DistMult, do not look at
the neighbors.

The network is used to complete knowledge graphs, to sort their entities into classes, and as a
layer wherever links have types.

## Key innovations

- **A matrix per type and direction** (§2.1): "educated at" and its reverse are two relations.
- **Basis decomposition** (Eq. 3): all matrices are mixtures of a few shared ones; a type owns only
  its coefficients.
- **Block decomposition** (Eq. 4): matrices are zero except for small blocks along the diagonal.
- **Encoder and decoder** (§4): the network computes vectors of the entities from their
  neighborhood, DistMult scores triples with them.

## Architecture

**Entity classification**, reference variant MUTAG with 23,644 entities, 23 relations and `T`
triples:

| Stage | Operation | Output shape |
|---|---|---|
| Input | triples; read in both directions and with a loop at every entity, 47 relations | `[T]` three times |
| Layer 1 | 30 shared matrices; every entity is a feature of its own, so their rows are looked up; ReLU | `[23644, 16]` |
| Layer 2 | 30 shared matrices | `[23644, 2]` |
| Output | softmax | `[23644, 2]` |

A node takes the mean over its neighbors for each relation, and the means are added.

**Link prediction**, reference variant FB15k-237 with 14,541 entities, 237 relations and `Q`
questions:

| Stage | Operation | Output shape |
|---|---|---|
| Entities | learned vector and bias, ReLU | `[14541, 500]` |
| Layer 1 | 100 blocks of 5 x 5 per relation and direction, plus a full matrix for the entity itself; ReLU | `[14541, 500]` |
| Layer 2 | the same without ReLU | `[14541, 500]` |
| Output | DistMult: subject · relation · object, sigmoid | `[Q, 14541]` twice |

Here the mean runs over all triples with the entity as object, whatever their relation, and another
one over those with it as subject.

## Features

- **Input:** triples only. Features of the entities are possible but not used in the paper.
- **Output:** a class per entity, or the probability of every entity as the missing end of a triple.
- **New entities:** not possible in these variants, since every entity has weights of its own.
- **Checkpoints:** none released.

## Compute and data

- **Training data:** for classes AIFB, MUTAG, BGS and AM with 8,285 to 1,666,764 entities, of which
  only 146 to 1,000 have a label. For links FB15k-237 with 272,115 training triples, FB15k and WN18.
- **Training:** Adam with a rate of 0.01; 50 epochs for classes. For links, corrupted triples serve
  as wrong examples, and links are dropped at random.
- **Results, classes:** AIFB 95.83%, AM 89.29%, both best at the time. MUTAG 73.23% and BGS 83.10%
  are below older methods with up to 80.88% and 87.24%.
- **Results, links:** on FB15k-237 a filtered mean reciprocal rank of 0.248 and the right entity
  among the first ten in 41.4% of the cases; DistMult alone has 0.191 and 37.6%.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| R-GCN for FB15k and WN18 | 2017 | one layer with 200 numbers and two shared matrices | — |
| R-GCN+ | 2017 | adds the scores of a DistMult trained alone; helps on FB15k and WN18 | — |
| CompGCN | 2019 | learned vectors of relations are combined with those of the neighbors instead of matrices | — |
| GCN | 2016 | one type of link | [GCN](gcn.md) |

## Lineage

- **Predecessors:** [GCN](gcn.md), [Gated Graph Neural Network](gated-graph-neural-network.md)
  (weights per type and direction), DistMult (Yang et al., 2014).
- **Successors:** CompGCN.

## Strengths and weaknesses

### Strengths

- Uses type and direction of links.
- Shared parts keep the number of weights small even with hundreds of relations.
- Entities with many links gain most from their neighborhood.

### Weaknesses

- Weights per entity: the model grows with the graph and does not know new entities.
- DistMult gives the same score when subject and object change places, which is wrong for most
  relations.
- All neighbors of a relation count alike. The authors blame this for the weak results on MUTAG and
  BGS.
- On FB15k and WN18 a simple method that looks for reversed links is better.

## SiNND

```sinnd
import std.nn

layer BasisConvolution(@dtype(:int64) src: [E], @dtype(:int64) dst: [E], @dtype(:int64) kind: [E],
                       x: [V, D] = nothing;
                       entities: int, kinds: int, out: int, bases: int) -> (y: [entities, out]) {
    """
    The R-GCN layer (Eq. 2) with a basis decomposition (Eq. 3): the matrix of a relation is a sum of `bases`
    shared matrices, weighted by its own coefficients. A node takes the mean over the neighbors of each relation
    and adds these means. Without `x` every node has a feature of its own (one-hot): its rows are looked up.
    """
    if isnothing(x) {
        param basis: [bases, entities, out]
        h = basis
    } else {
        param basis: [bases, D, out]
        h = Unsqueeze(x, axis=0) * basis
    }
    param coefficients: [kinds, bases]
    slot = dst * kinds + kind
    count = SegmentReduce(ones([E]), slot; size=entities * kinds)
    scale = Gather(coefficients, kind) ./ Unsqueeze(Gather(count, slot), axis=1)
    y = SegmentReduce(Sum(Gather(h, src, axis=1) .* Unsqueeze(scale', axis=2), axes=0), dst; size=entities)
}

model RelationalGraphConvolutionalNetwork(@dtype(:int64) subject: [T], @dtype(:int64) relation: [T],
                                          @dtype(:int64) object: [T];
                                          entities: int = 23644, relations: int = 23, hidden: int = 16,
                                          bases: int = 30, classes: int = 2)
    -> (y: [entities, classes]) {
    """
    Classifies the entities of a knowledge graph, here MUTAG, from its triples alone. Every triple is an edge in both
    directions, with a relation of its own for the way back; one more relation joins every entity to itself.
    """
    let kinds = 2relations + 1
    src = Concat(object, subject, arange(entities), axis=0)
    dst = Concat(subject, object, arange(entities), axis=0)
    loop = Expand(arange(kinds, start=kinds - 1), [entities])
    kind = Concat(relation, relation + relations, loop, axis=0)
    h = ReLU(BasisConvolution(src, dst, kind; entities, kinds, out=hidden, bases))
    y = Softmax(BasisConvolution(src, dst, kind, h; entities, kinds, out=classes, bases), axis=1)
}

# --- link prediction ---

layer BlockLinear(h: [E, D], @dtype(:int64) kind: [E]; kinds: int, blocks: int) -> (y: [E, D]) {
    """Block-diagonal decomposition (Eq. 4): every relation has `blocks` small matrices along the diagonal."""
    let size = D / blocks
    param weight: [kinds, blocks, size, size]
    parts = Rearrange(h, [E, (blocks, size)], [E, blocks, 1, size]) * Gather(weight, kind)
    y = Rearrange(parts, [E, blocks, 1, size], [E, (blocks, size)])
}

layer BlockConvolution(x: [V, D], @dtype(:int64) subject: [T], @dtype(:int64) relation: [T],
                       @dtype(:int64) object: [T]; relations: int, blocks: int) -> (y: [V, D]) {
    """The mean over all triples in which a node is the object, the one over those in which it is the subject, and itself."""
    into = BlockLinear(Gather(x, subject), relation; kinds=relations, blocks)
    back = BlockLinear(Gather(x, object), relation; kinds=relations, blocks)
    y = SegmentReduce(into, object; size=V, reduction=:mean) +
        SegmentReduce(back, subject; size=V, reduction=:mean) +
        Linear(x, out=D, use_bias=false)
}

model RGCNLinkPrediction(@dtype(:int64) subject: [T], @dtype(:int64) relation: [T], @dtype(:int64) object: [T],
                         @dtype(:int64) asked_subject: [Q], @dtype(:int64) asked_relation: [Q],
                         @dtype(:int64) asked_object: [Q];
                         entities: int = 14541, relations: int = 237, dim: int = 500, blocks: int = 100,
                         layers: int = 2)
    -> (as_object: [Q, entities], as_subject: [Q, entities]) {
    """
    Finds missing triples of a knowledge graph, here FB15k-237. For each question it gives the probability of every
    entity as the object of (asked_subject, asked_relation, ?) and as the subject of (?, asked_relation,
    asked_object), computed by DistMult (Eq. 6). The first three inputs are the known triples.
    """
    param entity: [entities, dim]
    param bias: [dim]
    param diagonal: [relations, dim]
    h = ReLU(entity .+ bias)
    for i in 0:layers {
        h = BlockConvolution(h, subject, relation, object; relations, blocks)
        if i < layers - 1 {
            h = ReLU(h)
        }
    }
    r = Gather(diagonal, asked_relation)
    as_object = sigmoid((Gather(h, asked_subject) .* r) * h')
    as_subject = sigmoid((Gather(h, asked_object) .* r) * h')
}
```

- **Fidelity:** faithful to the official code of both tasks, MUTAG with 30 shared matrices and
  FB15k-237 with blocks. Left out: training, dropout of links, and removing known triples before the
  ranking.
- **Checked:** against transcriptions of the official code with random weights and random triples,
  on small graphs and at full size (74,227 and 30,000 triples): probabilities agree within 4e-7 for
  classes and 6e-7 for links.
- **Loops:** Equation 2 gives the entity itself a matrix `W_0` of its own. The official code for
  classes treats the loop as one more relation of the basis decomposition, the one for links has the
  separate matrix.
- **Normalization:** for links the paper divides by the number of all links of a node. The official
  code computes one mean for each direction and adds them, as the block does.
- **Parameters:** 11,352,900 for MUTAG and 10,259,500 for FB15k-237. The official code for links
  stores a bias per layer that it never uses, and vectors for as many relations as there are
  entities.
- **Std ops:** `Unsqueeze`, `SegmentReduce`, `ones`, `Gather`, `Sum`, `Concat`, `arange`, `Expand`,
  `ReLU`, `Softmax`, `Rearrange`, `Linear`, `sigmoid`.
- **Local layers:** `BasisConvolution`, `BlockLinear`, `BlockConvolution`.
- **ONNX:** exports with `sinnd-onnx`, 65 nodes for `RelationalGraphConvolutionalNetwork` and 88 for
  `RGCNLinkPrediction`. Run the export with one thread in onnxruntime, which adds up messages
  wrongly on several.

## References

- **Paper:** Michael Schlichtkrull, Thomas N. Kipf, Peter Bloem, Rianne van den Berg, Ivan Titov,
  Max Welling, "Modeling Relational Data with Graph Convolutional Networks", ESWC 2018.
  <https://arxiv.org/abs/1703.06103>
- **Code:** classes <https://github.com/tkipf/relational-gcn>, links
  <https://github.com/MichSchli/RelationPrediction>
- **Reference implementation:** PyTorch Geometric `RGCNConv`,
  <https://github.com/pyg-team/pytorch_geometric>
- **Further reading:** Bishan Yang et al., "Embedding Entities and Relations for Learning and
  Inference in Knowledge Bases", ICLR 2015, <https://arxiv.org/abs/1412.6575>; Shikhar Vashishth et
  al., "Composition-based Multi-Relational Graph Convolutional Networks", ICLR 2020,
  <https://arxiv.org/abs/1911.03082>
