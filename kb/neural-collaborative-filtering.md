---
name: Neural Collaborative Filtering
aliases: [NCF, NeuMF, Neural Matrix Factorization, GMF]
authors: [Xiangnan He, Lizi Liao, Hanwang Zhang, Liqiang Nie, Xia Hu, et al.]
organization: [National University of Singapore, Columbia University, Shandong University, Texas A&M University]
published: 2017-04-03
venue: WWW 2017
field: recommendation
tags: [recommender-system, collaborative-filtering, matrix-factorization, embeddings, mlp, implicit-feedback, negative-sampling]
parameters:
  GMF (MovieLens-1M, 8 factors): 78.0K
  MLP (MovieLens-1M, 8 factors): 315K
  NeuMF (MovieLens-1M, 8 factors): 393K
license: Apache-2.0
sinnd: faithful
---

# Neural Collaborative Filtering

Neural Collaborative Filtering (NCF) replaces the dot product of matrix factorization by a small
network that learns how a user vector and an item vector fit together. Its best known model, NeuMF,
combines a weighted product with a perceptron. Later work found that a well tuned dot product is at
least as good.

## Purpose and applications

Collaborative filtering recommends items from the interactions between users and items alone. Matrix
factorization gives every user and every item a vector and scores a pair by the dot product. This is
a fixed and linear way to combine the two. The paper shows with an example that it can misjudge
which users are alike, unless the vectors get longer, which invites overfitting.

NCF asks whether the combination can be learned instead. It works on implicit feedback: a pair is 1
if the user has watched, bought or rated the item, whatever the rating, and 0 otherwise. A 0 does
not mean dislike; most often the user has never seen the item.

NeuMF became a standard example for recommenders in teaching and in libraries and a standard
baseline in papers. For large catalogs a dot product is still preferred, because it can be searched
quickly ([two-tower retrieval](two-tower.md)).

## Key innovations

- **A learned interaction**: user and item vectors go through a network whose output is the
  probability of an interaction. Matrix factorization is the special case of a product with fixed
  weights.
- **Three models**: GMF multiplies both vectors value by value and learns a weight per factor. The
  perceptron (MLP) puts them side by side and applies ReLU layers. NeuMF joins the last layers of
  both, each with vectors of its own, so both can choose their own length.
- **Classification instead of regression**: the model learns with a binary cross-entropy. For each
  observed pair, four others are drawn as wrong answers by default; three to six work best.
- **Pre-training**: NeuMF starts from a trained GMF and a trained perceptron. Their output weights
  are halved and joined.

## Architecture

Reference variant: NeuMF with 8 factors for MovieLens-1M, the default of the official code.

| Stage | Operation | Output shape |
|---|---|---|
| Input | numbers of the user and the item | `[N]`, `[N]` |
| Product | two vectors with 8 values each, multiplied | `[N, 8]` |
| Perceptron input | two other vectors with 32 values each, side by side | `[N, 64]` |
| Perceptron | ReLU layers with 32, 16 and 8 units | `[N, 8]` |
| Output | both results side by side, linear unit, sigmoid | `[N]` |

The size of the last layer is called the number of predictive factors; the layers before it halve
towards it. The paper describes vectors of 16 values for 8 factors, the official code and its
weights use 32.

To recommend, every item is scored for a user and the best ones are shown.

## Features

- **Input:** only the numbers of user and item. The framework also allows features of both.
- **Output:** a probability per pair, used to rank items.
- **Checkpoints:** the official repository holds GMF and the perceptron for MovieLens-1M, with the
  data split and the test lists.
- **New users and items:** they have no vector until the model is trained again.

## Compute and data

- **Training data:** MovieLens-1M (6,040 users, 3,706 movies, 1 million ratings) and Pinterest
  (55,187 users, 9,916 pins, 1.5 million pins), each user with at least 20 interactions.
- **Training:** Adam with batches of 256; after pre-training, plain gradient descent.
- **Test:** for each user the last item is ranked among 100 items. The hit ratio is the share of
  users for whom it is among the first 10.
- **NeuMF with pre-training:** 0.684 with 8 factors and 0.730 with 64 on MovieLens, 0.878 and 0.877
  on Pinterest. Without pre-training 0.688 and 0.705, 0.869 and 0.872.
- **Perceptron, 8 factors, MovieLens:** 0.452 without hidden layers, 0.671 with three, 0.678 with
  four.
- **Later comparison** (Rendle et al., 2020): matrix factorization with tuned settings reaches 0.729
  on MovieLens and 0.890 on Pinterest, more than 0.709 and 0.878 for NeuMF.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| GMF | 2017 | only the weighted product | — |
| MLP | 2017 | only the perceptron; with three layers slightly weaker than GMF | — |
| NeuMF | 2017 | both, with separate vectors | — |
| Matrix factorization, tuned | 2020 | a plain dot product with bias; better than NeuMF in the same test | — |

## Lineage

- **Predecessors:** matrix factorization, also for implicit feedback (Hu et al., 2008), Bayesian
  Personalized Ranking (2009), the [perceptron](multilayer-perceptron.md) and the joined parts of
  [Wide & Deep](wide-and-deep.md).
- **Successors:** many recommenders that learn the interaction. With features instead of numbers:
  [DeepFM](deepfm.md), [DLRM](dlrm.md).

## Strengths and weaknesses

### Strengths

- Small, simple and quick to train.
- One framework from matrix factorization to deep networks.
- Needs only who interacted with what.

### Weaknesses

- A tuned dot product beats it, and a perceptron needs many weights to learn a dot product at all.
- Each pair has to be computed, so it cannot search millions of items quickly.
- New users and items are not covered.
- The test with 100 items per user is easier than ranking all items, and the results are not
  comparable to those.

## SiNND

```sinnd
import std.nn

layer Product(user: [N], item: [N]; users: int, items: int, dim: int) -> (y: [N, dim]) {
    """Generalized matrix factorization: the product of both vectors, value by value (Eq. 9)."""
    y = Embedding(user; num=users, dim) .* Embedding(item; num=items, dim)
}

layer Perceptron(user: [N], item: [N]; users: int, items: int, widths: (int...)) -> (y: [N, _]) {
    """Both vectors side by side and ReLU layers over them (Eq. 10)."""
    let half = widths[0] ÷ 2
    y = Concat(Embedding(user; num=users, dim=half), Embedding(item; num=items, dim=half), axis=1)
    for width in widths[1:end] {
        y = ReLU(Linear(y; out=width))
    }
}

layer Prediction(x: [N, D]) -> (y: [N]) {
    """The probability that the user takes the item."""
    y = Rearrange(sigmoid(Linear(x; out=1)), [N, 1], [N])
}

model GMF(@dtype(:int64) user: [N], @dtype(:int64) item: [N]; users: int = 6040, items: int = 3706, dim: int = 8)
    -> (probability: [N]) {
    """Matrix factorization with a learned weight for each factor."""
    probability = Prediction(Product(user, item; users, items, dim))
}

model MLPRecommender(@dtype(:int64) user: [N], @dtype(:int64) item: [N];
                     users: int = 6040, items: int = 3706, widths: (int...) = (64, 32, 16, 8))
    -> (probability: [N]) {
    """A perceptron learns how users and items fit together."""
    probability = Prediction(Perceptron(user, item; users, items, widths))
}

model NeuMF(@dtype(:int64) user: [N], @dtype(:int64) item: [N];
            users: int = 6040, items: int = 3706, dim: int = 8, widths: (int...) = (64, 32, 16, 8))
    -> (probability: [N]) {
    """Neural matrix factorization (Figure 3): both of them, each with its own embeddings, and one common output."""
    product = Product(user, item; users, items, dim)
    learned = Perceptron(user, item; users, items, widths)
    probability = Prediction(Concat(product, learned, axis=1))
}
```

- **Fidelity:** faithful, all three models with the sizes of the official code. With the authors'
  weights for MovieLens-1M, all 604,000 test pairs agree with our transcription of the Keras code
  within 2e-6. In our run the hit ratio at 10 is 0.637 for GMF and 0.671 for the perceptron, which
  is the value of the paper, and the NDCG at 10 is 0.369 and 0.396. NeuMF put together from both,
  before any further training, reaches 0.671 and 0.397. The authors published no trained NeuMF.
- **Left out:** the training with drawn wrong answers.
- **Std ops:** `Embedding`, `Concat`, `ReLU`, `Linear`, `Rearrange`, `sigmoid`.
- **Local layers:** `Product`, `Perceptron` and `Prediction`.
- **ONNX:** all models export with `sinnd-onnx`: `GMF` has 77,977 parameters and 10 nodes,
  `MLPRecommender` 314,625 and 19, `NeuMF` 392,601 and 23.

## References

- **Paper:** Xiangnan He, Lizi Liao, Hanwang Zhang, Liqiang Nie, Xia Hu, Tat-Seng Chua, "Neural
  Collaborative Filtering", WWW 2017, <https://arxiv.org/abs/1708.05031>
- **Code and weights:** <https://github.com/hexiangnan/neural_collaborative_filtering>
- **Further reading:** Steffen Rendle, Walid Krichene, Li Zhang, John Anderson, "Neural
  Collaborative Filtering vs. Matrix Factorization Revisited", RecSys 2020,
  <https://arxiv.org/abs/2005.09683>
