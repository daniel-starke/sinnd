---
name: Deep & Cross Network
aliases: [DCN, DCN-V2, DCN-Mix, CrossNet]
authors: [Ruoxi Wang, Bin Fu, Gang Fu, Mingliang Wang]
organization: [Stanford University, Google]
published: 2017-08-17
venue: ADKDD 2017
field: recommendation
fields: [tabular]
tags: [ctr-prediction, cross-network, feature-interactions, embeddings, mlp, low-rank, mixture-of-experts, recommender-system, ranking]
parameters:
  DCN (Criteo, without embeddings): 2.1M
  DCN-V2 (Criteo, without embeddings): 3.5M
  DCN-Mix (Criteo, without embeddings): 2.4M
license: Apache-2.0 (TensorFlow Recommenders)
sinnd: faithful
---

# Deep & Cross Network

The Deep & Cross Network (DCN) learns products of features with layers made for it. Each cross layer
multiplies the input with a map of the layer before, so the degree of the combinations grows by one
per layer. Its second version, DCN-V2, uses whole matrices and is in wide use at Google.

## Purpose and applications

Whether someone clicks depends on combinations of features more than on single ones. Such
combinations used to be found by hand or by trying out many. Deep networks can learn them in
principle, but ReLU layers are bad at multiplying: the authors show that they need many weights to
imitate even simple products.

A cross network multiplies directly. It covers all products of features up to a set degree with few
weights and works next to a deep network that takes care of the rest. DCN was built for advertising,
but is not limited to it; the paper also tests it on tables from forestry and physics. DCN-V2
improves the ranking in many large systems at Google.

## Key innovations

- **Cross layers**: `x[l+1] = x0 · (x[l] · w) + b + x[l]`. The input `x0` is multiplied with a
  single number, a weighted sum of the layer before. With `l` layers, all products of up to `l + 1`
  features occur. A layer has only two weights per input value.
- **Whole matrices** (DCN-V2): `x[l+1] = x0 ⊙ (W x[l] + b) + x[l]`, value by value. In the first
  version the products of a degree could not be weighted freely. The matrix also shows which pairs
  of features matter.
- **Low rank**: learned matrices have few large singular values. A product of two narrow matrices is
  almost as good; the quality hardly changes down to a quarter of the width.
- **Mixture of small experts** (DCN-Mix): several narrow products per layer, each with a gate that
  depends on the example, and a nonlinear function in between.
- **Stacked or parallel**: the deep network can follow the cross layers or run next to them.

## Architecture

Reference variant: DCN-V2 for Criteo with 13 numbers and 26 categories, stacked.

| Stage | Operation | Output shape |
|---|---|---|
| Input | categories, numbers | `[N, 26]`, `[N, 13]` |
| Input layer | embeddings with 39 values each, next to the numbers | `[N, 1027]` |
| Cross layers | 2 layers with a matrix of 1,027 x 1,027 | `[N, 1027]` |
| Deep network | ReLU layers with 768 and 768 units | `[N, 768]` |
| Output | linear unit, sigmoid | `[N]` |

**DCN** of 2017 has six cross layers and, next to them, two ReLU layers with 1,024 units and batch
normalization. The results of both are joined before the output unit.

**DCN-Mix** has three cross layers with four experts each and ReLU layers with 512 and 512 units. On
Criteo its best version has no gates and clips the values inside the experts to -1..1.

## Features

- **Input:** categories and numbers. Embeddings may have different lengths; lists of categories are
  averaged.
- **Output:** the probability of a click, or any other target.
- **Cost:** the first version adds almost nothing to a deep network. The matrices of the second grow
  with the square of the input width, unless their rank is limited.
- **Use** (authors' advice): one or two cross layers between the input and the deep network. More
  layers bring little.
- **Software:** the `Cross` layer of TensorFlow Recommenders by the same company, with full or low
  rank. There are no published weights.

## Compute and data

- **Training data:** Criteo, 41 million records of seven days. DCN-V2 also uses MovieLens-1M and
  hundreds of billions of examples from Google.
- **Training:** Adam with batches of 512, stopped after about 150,000 steps.
- **DCN, Criteo**, log loss: 0.4419, deep network 0.4428, factorization machine 0.4464, logistic
  regression 0.4474. For a loss of 0.4430 it needs 0.79M weights and a deep network 3.2M.
- **DCN-V2, Criteo**, log loss and area under the ROC curve, all models tuned alike: DCN-V2 0.4406
  and 0.8115, DCN-Mix 0.4408 and 0.8112, DCN 0.4420 and 0.8099, DeepFM 0.4420 and 0.8099, deep
  network 0.4421 and 0.8098, DLRM 0.4427 and 0.8092.
- **At Google:** the error, 1 minus the area, falls by 0.6% against the model in use; 0.1% counts as
  much.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| DCN | 2017 | one weighted sum per cross layer | — |
| DCN-V2 | 2020 | a matrix per cross layer, stacked or parallel | — |
| DCN-Mix | 2020 | several narrow matrices with gates | — |
| CrossNet | 2020 | cross layers without a deep network; 0.4413 log loss on Criteo | — |
| DeepFM | 2017 | a factorization machine for pairs instead of cross layers | [DeepFM](deepfm.md) |
| xDeepFM | 2018 | crosses whole embeddings instead of single values | — |
| DLRM | 2019 | dot products between embeddings | [DLRM](dlrm.md) |

## Lineage

- **Predecessors:** factorization machines (2010), [Wide & Deep](wide-and-deep.md), Deep Crossing
  (2016), the shortcuts of [ResNet](resnet.md); for DCN-Mix the
  [mixture of experts](sparse-mixture-of-experts.md).
- **Successors:** DCN-V2 (2020) and the many click models that use its cross layer.

## Strengths and weaknesses

### Strengths

- Products of features without manual work, with a known highest degree.
- Few weights: at the same quality, DCN needs a quarter to a half of those of a deep network.
- A simple formula that is easy to add to an existing network.
- The matrices of DCN-V2 can be read: large blocks mark important pairs.

### Weaknesses

- The first version is limited, since each layer has only one number per example to multiply with.
- Whole matrices are expensive for wide inputs.
- Crosses single values, although the values of one embedding belong together.
- The gains on public data are small, in the third decimal place, and depend on careful tuning.

## SiNND

```sinnd
import std.nn

layer InputLayer(ids: [N, F], numbers: [N, K]; vocabulary: int, dim: int) -> (x0: [N, F * dim + K]) {
    """The embeddings of all categories and the numbers, side by side."""
    x0 = Concat(Rearrange(Embedding(ids; num=vocabulary, dim), [N, F, D], [N, (F, D)]), numbers, axis=1)
}

layer DeepNetwork(x: [N, I]; widths: (int...), normalize: bool = false) -> (h: [N, _]) {
    """ReLU layers, in the network of 2017 with batch normalization."""
    h = x
    for width in widths {
        h = Linear(h; out=width)
        if normalize {
            h = BatchNorm(h; eps=1e-3)
        }
        h = ReLU(h)
    }
}

layer Click(x: [N, I]) -> (probability: [N]) {
    """The probability of a click."""
    probability = Rearrange(sigmoid(Linear(x; out=1)), [N, 1], [N])
}

# --- 2017 ---

layer VectorCross(x0: [N, D], x: [N, D]) -> (y: [N, D]) {
    """The input times one number per row, a weighted sum of `x` (Eq. 3 of 2017)."""
    param bias: [D]
    y = x0 .* Linear(x; out=1, use_bias=false) .+ bias + x
}

model DCN(@dtype(:int64) ids: [N, categories], numbers: [N, count];
          categories: int = 26, count: int = 13, vocabulary: int = 1000000, dim: int = 39, layers: int = 6,
          widths: (int...) = (1024, 1024)) -> (probability: [N]) {
    """Deep & Cross Network: six cross layers next to two ReLU layers, for the click data of Criteo."""
    x0 = InputLayer(ids, numbers; vocabulary, dim)
    x = x0
    for l in 0:layers {
        x = VectorCross(x0, x)
    }
    probability = Click(Concat(x, DeepNetwork(x0; widths, normalize=true), axis=1))
}

# --- 2020 ---

layer MatrixCross(x0: [N, D], x: [N, D]; rank: int = 0) -> (y: [N, D]) {
    """The input times a linear map of `x`, value by value (Eq. 1); with a rank, the matrix is a product of two (Eq. 2)."""
    if rank > 0 {
        y = x0 .* Linear(Linear(x; out=rank, use_bias=false); out=D) + x
    } else {
        y = x0 .* Linear(x; out=D) + x
    }
}

model DCNv2(@dtype(:int64) ids: [N, categories], numbers: [N, count];
            categories: int = 26, count: int = 13, vocabulary: int = 1000000, dim: int = 39, layers: int = 2,
            rank: int = 0, widths: (int...) = (768, 768), order: enum(:stacked, :parallel) = :stacked)
    -> (probability: [N]) {
    """The second version: a whole matrix per cross layer, followed by the ReLU layers or next to them."""
    x0 = InputLayer(ids, numbers; vocabulary, dim)
    x = x0
    for l in 0:layers {
        x = MatrixCross(x0, x; rank)
    }
    if order == :stacked {
        probability = Click(DeepNetwork(x; widths))
    } else {
        probability = Click(Concat(x, DeepNetwork(x0; widths), axis=1))
    }
}

layer Bend(x: [S...]; kind: enum(:none, :hard_tanh)) -> (y: [S...]) {
    """The function inside an expert."""
    if kind == :hard_tanh {
        y = min(max(x, -1.0), 1.0)
    } else {
        y = x
    }
}

layer MixtureCross(x0: [N, D], x: [N, D]; experts: int, rank: int, gate: enum(:constant, :sigmoid, :softmax),
                   act: enum(:none, :hard_tanh)) -> (y: [N, D]) {
    """Several matrices of low rank, each with its own weight for the example (Eq. 3 and 4)."""
    param bias: [D]
    if gate == :softmax {
        share = Softmax(Linear(x; out=experts), axis=1)
    } else if gate == :sigmoid {
        share = sigmoid(Linear(x; out=experts))
    } else {
        share = ones([N, experts])
    }
    y = x
    for e in 0:experts {
        inside = Bend(Linear(x; out=rank, use_bias=false); kind=act)
        inside = Bend(Linear(inside; out=rank, use_bias=false); kind=act)
        y = y + share[:, e:e + 1] .* x0 .* (Linear(inside; out=D, use_bias=false) .+ bias)
    }
}

model DCNMix(@dtype(:int64) ids: [N, categories], numbers: [N, count];
             categories: int = 26, count: int = 13, vocabulary: int = 1000000, dim: int = 39, layers: int = 3,
             experts: int = 4, rank: int = 64, gate: enum(:constant, :sigmoid, :softmax) = :constant,
             act: enum(:none, :hard_tanh) = :hard_tanh, widths: (int...) = (512, 512)) -> (probability: [N]) {
    """DCN-V2 with a mixture of small experts, which is almost as good with a third less weights."""
    x0 = InputLayer(ids, numbers; vocabulary, dim)
    x = x0
    for l in 0:layers {
        x = MixtureCross(x0, x; experts, rank, gate, act)
    }
    probability = Click(DeepNetwork(x; widths))
}
```

- **Fidelity:** faithful, with the sizes that the papers name as the best for Criteo. Without
  embeddings, `DCNv2` has 3,492,377 parameters and `DCNMix` 2,419,210, which are the 3.5M and 2.4M
  of the paper. No weights were published. With random weights at a reduced size, all models agree
  with references after the papers and the `Cross` layer of TensorFlow Recommenders within 2e-7, for
  full and low rank, stacked and parallel, and all gates.
- **Own choices:** the vocabulary has a million entries in one table, since the papers do not give
  its size. In the first paper the length of an embedding depends on the vocabulary, 6 times its
  fourth root, and the input has 1,026 values. The block gives each category 39 values, the average
  that the second paper uses, so that the input has 1,027. The experts of `DCNMix` have rank 64; the
  paper states a total of 258.
- **Left out:** the scaling of the numbers, which the first paper replaces by their logarithm.
- **Std ops:** `Concat`, `Rearrange`, `Embedding`, `Linear`, `BatchNorm`, `ReLU`, `sigmoid`, `min`,
  `max`, `Softmax`, `ones`.
- **Local layers:** `InputLayer`, `DeepNetwork`, `Click`, the cross layers `VectorCross`,
  `MatrixCross` and `MixtureCross`, and `Bend` (the function inside an expert).
- **ONNX:** all models export with `sinnd-onnx`. With the table of 39 million values, `DCN` has
  41,120,744 parameters and 45 nodes, `DCNv2` 42,492,377 and 26, `DCNMix` 41,419,210 and 172.

## References

- **Paper:** Ruoxi Wang, Bin Fu, Gang Fu, Mingliang Wang, "Deep & Cross Network for Ad Click
  Predictions", ADKDD 2017, <https://arxiv.org/abs/1708.05123>
- **Paper (DCN-V2):** Ruoxi Wang, Rakesh Shivanna, Derek Z. Cheng, Sagar Jain, Dong Lin, Lichan
  Hong, Ed H. Chi, "DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale
  Learning to Rank Systems", WWW 2021, <https://arxiv.org/abs/2008.13535>
- **Code:** `Cross` layer,
  <https://github.com/tensorflow/recommenders/blob/main/tensorflow_recommenders/layers/feature_interaction/dcn.py>;
  tutorial, <https://www.tensorflow.org/recommenders/examples/dcn>
