---
name: Wide & Deep
aliases: [Wide and Deep, WDL, DNNLinearCombined]
authors: [Heng-Tze Cheng, Levent Koc, Jeremiah Harmsen, Tal Shaked, Tushar Chandra, et al.]
organization: [Google]
published: 2016-06-24
venue: DLRS 2016
field: recommendation
fields: [tabular]
tags: [linear-model, cross-product, feature-interactions, embeddings, mlp, recommender-system, ranking, joint-training]
parameters:
  Census example: 28.9K
license: Apache-2.0 (TensorFlow implementation)
sinnd: faithful
---

# Wide & Deep

Wide & Deep trains a linear model with crossed features and a deep network with embeddings as one
model. The wide part memorizes which features occur together, the deep part generalizes to
combinations it has never seen. In Google Play it raised app installs by 3.9% over the linear model
that was used before.

## Purpose and applications

A recommender ranks items for a user from sparse features such as the country, the device, the
installed apps and the shown app. It needs two abilities. **Memorization** uses what often occurred
together in the past, including exceptions. **Generalization** tries combinations that are new or
rare, which makes recommendations more diverse.

Linear models on crossed features memorize well, are simple and can be interpreted. But a pair of
features that never occurred in training gets no weight, and crossed features have to be designed by
hand. Models with embeddings, such as factorization machines and deep networks, generalize with less
manual work. When users have special tastes or items appeal to few, however, their dense embeddings
still give every pair a score, and they recommend items that do not fit.

Wide & Deep joins both in one model. It was built for the ranking stage of Google Play, where a
first stage has already reduced over a million apps to a short list. The scheme of a linear part
next to a deep part became a common starting point for models that predict clicks, such as
[DeepFM](deepfm.md) and [DCN](deep-cross-network.md).

## Key innovations

- **Joint training**: both parts add their log odds, and one logistic loss trains them together. In
  an ensemble each model is trained alone and has to be good alone. Here the wide part only has to
  make up for the weaknesses of the deep part, so a few crossed features are enough.
- **Crossed features next to embeddings**: a crossed feature such as AND(user_installed_app=netflix,
  impression_app=pandora) is 1 if both are true. Each has one weight. Such exceptions take far fewer
  parameters in the linear part than in a deep network.
- **Two optimizers**: FTRL with L1 regularization for the wide part, AdaGrad for the deep part, on
  the same gradients.
- **Warm start**: new data arrive all the time. A new model starts from the embeddings and linear
  weights of the previous one instead of from scratch.

## Architecture

Reference variant: the ranking model of Google Play (Figure 4 of the paper).

| Stage | Operation | Output shape |
|---|---|---|
| Input | installed apps, shown app, other categorical features, numbers | `[N, M]`, `[N]`, `[N, 34]`, `[N, 48]` |
| Wide | one weight per pair of installed app and shown app, summed | `[N]` |
| Embeddings | 32 values per categorical feature | `[N, 32]` each |
| Concatenation | all embeddings and numbers, about 1,200 values | `[N, 1200]` |
| Deep | ReLU layers with 1,024, 512 and 256 units | `[N, 256]` |
| Output | linear unit, plus the wide sum, sigmoid | `[N]` |

In general the prediction is `P(Y = 1 | x) = σ(w_wide · [x, φ(x)] + w_deep · a + b)`, where `x` are
the raw features, `φ(x)` the crossed ones and `a` the last hidden layer. In Google Play the wide
part consists only of the cross of installed and shown apps. The numbers, such as the age and the
number of installs, are replaced by their quantile, scaled to 0..1.

**The authors' example** in TensorFlow predicts from census data whether a person earns more than
50,000 dollars a year. Its wide part has six plain features and two crosses: education x occupation,
and age group x education x occupation. Its deep part gets five numbers, four features as one-hot
vectors and the occupation as an embedding of 8 values, and has layers with 100, 75, 50 and 25
units.

## Features

- **Input:** categorical features as ids, also lists of ids, and numbers.
- **Output:** the probability of an action such as an install. The items are ranked by it.
- **Interpretable part:** every weight of the wide part belongs to one feature or cross.
- **Speed:** the servers score over 10 million apps per second at peak. For one request they take 14
  ms with four threads and batches of 50, and 31 ms with one thread and a batch of 200.
- **Software:** TensorFlow had it as `DNNLinearCombinedClassifier`, Keras as `WideDeepModel`, which
  averages the two outputs instead of adding them.
- **Checkpoints:** none by the authors.

## Compute and data

- **Training data:** more than 500 billion shown apps from Google Play, each with the label
  installed or not. The census example has 32,561 people for training and 16,281 for the test.
- **Training cost:** not reported.
- **Online**, three weeks, each group 1% of the users: +3.9% installs over the linear model in use
  before, and +1% over the deep part alone.
- **Offline**, area under the ROC curve: 0.728, wide part alone 0.726, deep part alone 0.722. The
  authors note that the gain online is larger than these numbers suggest.
- **Census example:** above 83% accuracy according to its authors. Always answering no gives 76.4%.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Wide part alone | 2016 | logistic regression with many crossed features; the model that Google Play used before | — |
| Deep part alone | 2016 | the same features and layers without crosses; +2.9% installs | — |
| DeepFM | 2017 | a factorization machine replaces the crosses made by hand and shares its embeddings with the deep part | [DeepFM](deepfm.md) |
| Deep & Cross Network | 2017 | layers that learn crossed features of growing degree | [DCN](deep-cross-network.md) |
| DLRM | 2019 | dot products between embeddings, then a second network | [DLRM](dlrm.md) |

## Lineage

- **Predecessors:** logistic regression with crossed features, factorization machines (Rendle, 2010
  and 2012), and language models that train a recurrent network together with n-gram features
  (Mikolov et al., 2011). The authors also name the shortcuts of [ResNet](resnet.md) as a related
  idea.
- **Successors:** [DeepFM](deepfm.md), [DCN](deep-cross-network.md), [DLRM](dlrm.md).

## Strengths and weaknesses

### Strengths

- Combines exact memory for frequent pairs with generalization to new ones.
- Small and fast; most parameters are tables that are only looked up.
- Takes ids, lists of ids and numbers side by side.
- Showed its gain with real users, not only on recorded data.

### Weaknesses

- Someone still has to choose the crossed features, which later models learn.
- Crosses of features with many values are huge and have to be hashed or cut.
- Two parts with two optimizers mean more settings than one network.
- The deep part sees crosses only implicitly, through its ReLU layers.

## SiNND

```sinnd
import std.nn

layer DeepNetwork(x: [N, I]; widths: (int...)) -> (y: [N]) {
    """ReLU layers and a linear output unit."""
    h = x
    for width in widths {
        h = ReLU(Linear(h; out=width))
    }
    y = Rearrange(Linear(h; out=1), [N, 1], [N])
}

model WideAndDeep(@dtype(:int64) installed: [N, M], @dtype(:int64) shown: [N],
                  @dtype(:int64) categorical: [N, features], continuous: [N, numbers];
                  features: int = 34, numbers: int = 48, apps: int = 1000000, vocabulary: int = 100000,
                  buckets: int = 10000000, dim: int = 32, widths: (int...) = (1024, 512, 256))
    -> (probability: [N], logit: [N]) {
    """
    Ranking of apps in Google Play (Figure 4): the probability that the user installs the shown app.
    `installed` lists the M apps the user has, 0 fills up shorter lists. `categorical` holds the ids of the
    other categorical features in one common vocabulary, `continuous` the numbers, scaled to 0..1.
    """
    present = Where(installed .> 0, 1.0, 0.0)

    # wide: one weight per pair AND(installed app, shown app), found by hashing the pair
    pair = Mod(installed * apps + Unsqueeze(shown, axis=1), buckets)
    wide = Sum(Rearrange(Embedding(pair; num=buckets, dim=1), [N, M, 1], [N, M]) .* present, axes=1)

    # deep: embeddings and numbers side by side; the bias of the output unit is that of the whole model
    let app = Embedding(; num=apps, dim)
    count = max(Sum(present, axes=1, keepdims=true), 1.0)
    owned = Sum(app(installed) .* Unsqueeze(present, axis=2), axes=1) ./ count
    others = Rearrange(Embedding(categorical; num=vocabulary, dim), [N, F, D], [N, (F, D)])
    deep = DeepNetwork(Concat(owned, app(shown), others, continuous, axis=1); widths)

    logit = wide + deep
    probability = sigmoid(logit)
}

layer OneHot(@dtype(:int64) id: [N]; size: int) -> (y: [N, size]) {
    """1 at the place of the id, else 0."""
    y = Where(Unsqueeze(id, axis=1) .== arange(size), 1.0, 0.0)
}

model WideAndDeepCensus(numbers: [N, 5], @dtype(:int64) workclass: [N], @dtype(:int64) education: [N],
                        @dtype(:int64) marital: [N], @dtype(:int64) relationship: [N],
                        @dtype(:int64) occupation: [N], @dtype(:int64) crossed: [N, 2];
                        buckets: int = 1000, widths: (int...) = (100, 75, 50, 25))
    -> (probability: [N], logit: [N]) {
    """
    The authors' example in TensorFlow: does a person earn more than 50,000 dollars a year? `numbers` are age,
    years of education, capital gain, capital loss and hours per week. `occupation` and the crosses education x
    occupation and age group x education x occupation are hashed into buckets before.
    """
    age = numbers[:, 0]
    borders = const((18.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 55.0, 60.0, 65.0))
    ages = Sum(Where(Unsqueeze(age, axis=1) .>= borders, 1, 0), axes=1)

    param bias: [1]
    wide = (Embedding(education; num=16, dim=1) + Embedding(marital; num=7, dim=1)
            + Embedding(relationship; num=6, dim=1) + Embedding(workclass; num=9, dim=1)
            + Embedding(occupation; num=buckets, dim=1) + Embedding(ages; num=11, dim=1)
            + Embedding(crossed[:, 0]; num=buckets, dim=1) + Embedding(crossed[:, 1]; num=buckets, dim=1))

    x = Concat(numbers, OneHot(workclass, size=9), OneHot(education, size=16), OneHot(marital, size=7),
               OneHot(relationship, size=6), Embedding(occupation; num=buckets, dim=8), axis=1)
    logit = Rearrange(wide, [N, 1], [N]) + bias + DeepNetwork(x; widths)
    probability = sigmoid(logit)
}
```

- **Fidelity:** faithful. `WideAndDeep` is the network of Figure 4, `WideAndDeepCensus` the example
  that the authors published in TensorFlow. We trained our own transcription of that example for
  four epochs on the census data. It has 28,926 parameters and gets 84.7% of the 16,281 test people
  right, and the export gives the same log odds for each of them up to 3e-6. The model for Google
  Play agrees with a reference written after the paper, with random weights and lists of different
  lengths.
- **Own choices:** the paper gives the layers, the 32 values per embedding and the total of about
  1,200, but not the number of features, the vocabularies or how pairs are hashed. The block takes
  36 embeddings and 48 numbers, which makes 1,200, a million apps, and the pair number modulo the
  number of buckets. TensorFlow hashes the texts instead. The embeddings of several installed apps
  are averaged, as TensorFlow does by default. With these sizes `WideAndDeep` has 47,086,209
  parameters, 1,886,209 of them in the deep layers.
- **Left out:** the quantiles of the numbers, which the model expects as input (see `Quantiles` in
  [two-tower](two-tower.md)), and the hashing of texts in the census example.
- **Std ops:** `ReLU`, `Linear`, `Rearrange`, `Where`, `Mod`, `Unsqueeze`, `Sum`, `Embedding`,
  `max`, `Concat`, `sigmoid`, `arange`, `const`.
- **Local layers:** `DeepNetwork` (ReLU layers and an output unit) and `OneHot`.
- **ONNX:** both models export with `sinnd-onnx`: `WideAndDeep` has 49 nodes, `WideAndDeepCensus`
  76.

## References

- **Paper:** Heng-Tze Cheng, Levent Koc, Jeremiah Harmsen, Tal Shaked, Tushar Chandra, Hrishi
  Aradhye, Glen Anderson, Greg Corrado, Wei Chai, Mustafa Ispir, Rohan Anil, Zakaria Haque, Lichan
  Hong, Vihan Jain, Xiaobing Liu, Hemal Shah, "Wide & Deep Learning for Recommender Systems", DLRS
  2016, <https://arxiv.org/abs/1606.07792>
- **Code:** census example, <https://github.com/tensorflow/models/tree/v1.13.0/official/wide_deep>;
  estimator,
  <https://github.com/tensorflow/estimator/blob/v2.15.0/tensorflow_estimator/python/estimator/canned/dnn_linear_combined.py>
- **Reference implementation:** Keras `WideDeepModel`,
  <https://github.com/keras-team/keras/blob/v2.15.0/keras/premade_models/wide_deep.py>
- **Further reading:** "Wide & Deep Learning: Better Together with TensorFlow", Google Research
  blog, 2016,
  <https://research.google/blog/wide-amp-deep-learning-better-together-with-tensorflow/>; census
  data, <https://archive.ics.uci.edu/dataset/2/adult>
