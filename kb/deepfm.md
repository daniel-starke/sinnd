---
name: DeepFM
aliases: [DeepFM-D]
authors: [Huifeng Guo, Ruiming Tang, Yunming Ye, Zhenguo Li, Xiuqiang He]
organization: [Harbin Institute of Technology, Huawei Noah's Ark Lab]
published: 2017-03-13
venue: IJCAI 2017
field: recommendation
fields: [tabular]
tags: [ctr-prediction, factorization-machine, feature-interactions, embeddings, mlp, recommender-system, ranking, joint-training]
parameters:
  Criteo, without embeddings: 0.48M
sinnd: faithful
---

# DeepFM

DeepFM predicts whether a user clicks. It adds a factorization machine, which covers all pairs of
features, and a deep network, which covers larger combinations. Both use the same embeddings, so
nobody has to design crossed features and nothing has to be trained beforehand.

## Purpose and applications

App stores and advertising rank items by the predicted probability of a click. What matters are
combinations of features. For example, people often download apps for food delivery at meal times, a
pair of category and time. Male teenagers like shooting and role-playing games, a combination of
three. Many such patterns are not obvious and have to be learned.

Linear models need these combinations as input. Factorization machines learn all pairs, but in
practice no larger ones. Deep networks favor large combinations and had to be started from a trained
factorization machine or lost the small ones. [Wide & Deep](wide-and-deep.md) has both, but needs
crossed features made by hand. DeepFM replaces them by a factorization machine.

It was developed for the app store of Huawei. Today it is a common baseline for the prediction of
clicks and part of many libraries.

## Key innovations

- **A factorization machine as the wide part**: every feature has a weight and a vector. A pair
  counts with the dot product of its two vectors, so pairs that hardly occur in the data still get a
  sensible value.
- **Shared embeddings**: the vectors of the factorization machine are also the input of the deep
  network. They learn from both sides, no second table is needed, and the input stays small.
- **No preparation**: there are no crossed features and no pre-training; all parts learn together.

## Architecture

Reference variant: the network for the Criteo data, with 13 numbers and 26 categories.

| Stage | Operation | Output shape |
|---|---|---|
| Input | the feature of each field and its value | `[N, 39]`, `[N, 39]` |
| Embeddings | 10 values per feature, times its value | `[N, 39, 10]` |
| Single features | one weight per feature, times its value, summed | `[N]` |
| Pairs | dot products of the vectors of all 741 pairs, summed | `[N]` |
| Deep network | ReLU layers with 400, 400 and 400 units, linear unit | `[N]` |
| Output | sum of all three, sigmoid | `[N]` |

All fields have vectors of the same length, whatever the size of their vocabulary. The sum over all
pairs is computed as half the difference between the squared sum of the vectors and the sum of their
squares, so the cost grows with the number of fields and not with that of the pairs.

## Features

- **Input:** fields with one feature each; a category has the value 1, a number is its own value.
- **Output:** the probability of a click.
- **Speed:** training is about as fast as that of the quickest deep models compared, on CPU and GPU.
- **Checkpoints and code:** none by the authors. DeepCTR, FuxiCTR and other libraries implement it.

## Compute and data

- **Training data:** Criteo with 45 million records, 90% of them for training, and a billion records
  from the game center of the app store, seven days for training and one for the test.
- **Training:** Adam and dropout 0.5 for Criteo, as in the work on product-based networks that it is
  compared with.
- **Criteo**, area under the ROC curve and log loss: 0.8007 and 0.4508. Logistic regression 0.7686
  and 0.4776, factorization machine 0.7892 and 0.4608, best product-based network 0.7987 and 0.4521,
  Wide & Deep 0.7981 and 0.4677.
- **App store:** 0.8715, the best other model 0.8683.
- **With users** (second paper, 2018): more than 10% more clicks than logistic regression in the app
  store.
- **Later comparison** (DCN-V2, 2020, Criteo, all models tuned alike): 0.8099, a plain deep network
  0.8098, DCN-V2 0.8115.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Factorization machine | 2010 | only single features and pairs | — |
| FNN | 2016 | a deep network that starts from the vectors of a trained factorization machine | — |
| Product-based network (PNN) | 2016 | products between embeddings as input of the deep network | — |
| Wide & Deep | 2016 | crossed features made by hand instead of the factorization machine | [Wide & Deep](wide-and-deep.md) |
| DeepFM-P | 2018 | a product-based network as the deep part | — |
| xDeepFM | 2018 | explicit combinations of more than two features, vector by vector | — |
| Deep & Cross Network | 2017 | cross layers instead of the factorization machine | [DCN](deep-cross-network.md) |

## Lineage

- **Predecessors:** factorization machines (Rendle, 2010), [Wide & Deep](wide-and-deep.md), FNN and
  PNN (both 2016).
- **Successors:** DeepFM-P and xDeepFM (2018), [DLRM](dlrm.md) (2019), which also builds on dot
  products between embeddings.

## Strengths and weaknesses

### Strengths

- Learns pairs and larger combinations without crossed features.
- One table of embeddings for both parts.
- Little more work than a plain deep network.
- Generalizes to pairs that are rare in the data.

### Weaknesses

- Only pairs are explicit; larger combinations are left to the deep network.
- All fields need vectors of the same length, whether they have two values or millions.
- Every pair counts the same; variants weight them.
- With all models tuned alike, the lead over a plain deep network nearly vanishes on Criteo.

## SiNND

```sinnd
import std.nn

layer FactorizationMachine(vectors: [N, F, D], weights: [N, F]) -> (y: [N]) {
    """
    Single features and all pairs (Eq. 2). The dot products of all pairs are half the difference between the
    square of the sum and the sum of the squares.
    """
    total = Sum(vectors, axes=1)
    pairs = 0.5 * Sum(total .* total - Sum(vectors .* vectors, axes=1), axes=1)
    y = Sum(weights, axes=1) + pairs
}

layer DeepNetwork(x: [N, I]; widths: (int...)) -> (y: [N]) {
    """ReLU layers and a linear output unit (Eq. 4)."""
    h = x
    for width in widths {
        h = ReLU(Linear(h; out=width))
    }
    y = Rearrange(Linear(h; out=1), [N, 1], [N])
}

model DeepFM(@dtype(:int64) ids: [N, fields], values: [N, fields];
             fields: int = 39, features: int = 1000000, dim: int = 10, widths: (int...) = (400, 400, 400))
    -> (probability: [N], logit: [N]) {
    """
    Predicts a click, here with the 39 fields of Criteo. `ids` names the feature of each field in one common
    vocabulary, `values` its value: 1 for a category, else the number.
    """
    vectors = Embedding(ids; num=features, dim) .* Unsqueeze(values, axis=2)
    weights = Rearrange(Embedding(ids; num=features, dim=1), [N, F, 1], [N, F]) .* values
    deep = DeepNetwork(Rearrange(vectors, [N, F, D], [N, (F, D)]); widths)
    logit = FactorizationMachine(vectors, weights) + deep
    probability = sigmoid(logit)
}
```

- **Fidelity:** faithful, with the sizes the paper uses for Criteo. No weights were published. With
  random weights at a reduced size the export agrees with a reference that adds the dot products
  pair by pair, within 2e-6.
- **Own choices:** the paper does not say how many features it keeps; the block has a million. It
  then has 11,477,601 parameters, 477,601 of them in the deep network. The paper leaves the constant
  of the sum out; here it is the bias of the last unit.
- **Left out:** dropout, which only acts in training.
- **Other code:** a much used TensorFlow version learns weights for all parts of the sum instead of
  adding them. The block follows the paper.
- **Std ops:** `Sum`, `ReLU`, `Linear`, `Rearrange`, `Embedding`, `Unsqueeze`, `sigmoid`.
- **Local layers:** `FactorizationMachine` and `DeepNetwork`.
- **ONNX:** exports with `sinnd-onnx` to 40 nodes.

## References

- **Paper:** Huifeng Guo, Ruiming Tang, Yunming Ye, Zhenguo Li, Xiuqiang He, "DeepFM: A
  Factorization-Machine based Neural Network for CTR Prediction", IJCAI 2017,
  <https://arxiv.org/abs/1703.04247>
- **Second paper:** Huifeng Guo, Ruiming Tang, Yunming Ye, Zhenguo Li, Xiuqiang He, Zhenhua Dong,
  "DeepFM: An End-to-End Wide & Deep Learning Framework for CTR Prediction", arXiv, 2018,
  <https://arxiv.org/abs/1804.04950>
- **Reference implementation:** DeepCTR-Torch,
  <https://github.com/shenweichen/DeepCTR-Torch/blob/master/deepctr_torch/models/deepfm.py>; the
  TensorFlow version named above, <https://github.com/ChenglongChen/tensorflow-DeepFM>
- **Further reading:** Jianxun Lian et al., "xDeepFM: Combining Explicit and Implicit Feature
  Interactions for Recommender Systems", KDD 2018, <https://arxiv.org/abs/1803.05170>
