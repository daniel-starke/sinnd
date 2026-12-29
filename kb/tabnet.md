---
name: TabNet
authors: [Sercan O. Arik, Tomas Pfister]
organization: [Google]
published: 2019-08-20
venue: AAAI 2021
field: tabular
tags: [tabular, sequential-attention, feature-selection, sparsemax, glu, ghost-batch-normalization, interpretability, self-supervised]
parameters:
  TabNet (Forest Cover Type): 470K
  TabNet-S (Sarcos): 6.3K
  TabNet-M (Sarcos): 0.59M
  TabNet-L (Sarcos): 1.75M
  TabNet-M (Higgs): 0.66M
license: Apache-2.0
sinnd: faithful
---

# TabNet

TabNet is a network for tables that decides in several steps. In each step it chooses a few columns
for the row at hand and works only with these. The choices can be read, so the model shows which
columns led to a prediction.

## Purpose and applications

Trees with boosting, such as XGBoost, are the usual choice for tables. They pick single columns, are
fast to train and can be interpreted. Plain networks have many more weights than they need for such
data and often do worse. But networks can learn from a stream of data, can be combined with networks
for images or texts, and can learn from rows without labels.

TabNet takes over what makes trees strong. It selects columns separately for each row and adds up
the results of several steps, similar to an ensemble. The paper tests it on kinds of forest, poker
hands, sales of stores, the forces of a robot arm and data about customers.

## Key innovations

- **Selection per row**: a mask with one weight per column is multiplied with the row. Sparsemax
  computes it, which unlike softmax gives most columns a weight of exactly 0. The weights add up to
  1.
- **Sequential attention**: what one step has learned chooses the columns of the next one. A prior
  lowers the chance of columns that were used already: `P[i] = P[i-1] · (γ - M[i])`. With `γ = 1`
  every column can be used up only once.
- **Shared and own layers**: each step has layers with gated linear units. The matrices of the first
  ones are shared by all steps, the others belong to the step.
- **Reading the model**: the masks show the choice of every step. Added up, weighted by how much
  each step contributed, they give the importance of each column.
- **Learning without labels**: a decoder fills in hidden cells from the others. This helps when only
  a few rows have labels.

## Architecture

Reference variant: the example that the authors released, for the Forest Cover Type data with 10
numbers and 44 yes/no columns.

| Stage | Operation | Output shape |
|---|---|---|
| Input | numbers, yes/no columns with one learned number per value | `[N, 10]`, `[N, 44]` |
| Normalization | batch normalization of all columns | `[N, 54]` |
| Before the first step | feature transformer; only the attention half is used | `[N, 128]` |
| Mask, 5 times | linear layer, batch normalization, times the prior, sparsemax | `[N, 54]` |
| Feature transformer, 5 times | the masked columns through two shared and two own layers | `[N, 128]` |
| Split | 64 values for the decision with ReLU, 64 for the next mask | `[N, 64]`, `[N, 64]` |
| Output | sum of the five decisions, linear layer, softmax | `[N, 7]` |

Each layer of a feature transformer doubles the width, normalizes, and lets one half gate the other.
From the second layer on there is a shortcut, and the sum is multiplied by √0.5, which keeps the
variance. The matrices are shared between steps, the normalizations never are.

**The decoder** for learning without labels has steps with feature transformers as well. All of them
read the same encoded row; their outputs go through a linear layer each and are added.

## Features

- **Input:** raw numbers without scaling, and categories, for which one learned number per value is
  usually enough.
- **Output:** classes, one or several numbers, the masks and the importance of each column.
- **Training:** large batches, up to a tenth of the data, with batch normalization over small parts
  of the batch ("ghost" batch normalization). A penalty on the entropy of the masks makes them
  sparser.
- **Settings:** the authors advise 3 to 10 steps, equal widths for decision and attention, and a
  larger `γ` for more steps.
- **Checkpoints:** none. Besides the authors' example there is a widely used PyTorch library.

## Compute and data

- **Training data:** public tables from 10,000 to 10.5 million rows.
- **Training cost:** 130,000 steps with batches of 16,384 rows for Forest Cover Type; time and
  hardware are not reported.
- **Forest Cover Type**, accuracy: 96.99%, XGBoost 89.34%, LightGBM 89.28%, CatBoost 85.14%, AutoML
  Tables 94.95%.
- **Poker Hand**, accuracy: 99.2%, XGBoost 71.1%, fixed rules 100%.
- **Sarcos** (forces of a robot arm), squared error: 1.25 with 6.3K parameters, 0.28 with 0.59M,
  0.14 with 1.75M; the best other model has 1.23 with 0.60M.
- **Higgs**, accuracy: 78.84% with 0.66M parameters, a plain network 78.44% with 2.04M.
- **Learning without labels first**, accuracy on Higgs with 1,000 labeled rows: 61.37% instead of
  57.47%; with 100,000 rows 73.19% instead of 72.92%.
- **Later comparison:** in the tests of the [FT-Transformer](ft-transformer.md) paper on 11 tables,
  where all networks were tuned alike, TabNet has the worst average rank.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| TabNet-S, -M, -L | 2019 | 3 to 8 steps, widths from 8 to 128; the smallest has one shared layer instead of two | — |
| Pre-training | 2019 | the encoder learns to fill in hidden cells before it sees labels | — |
| PyTorch library | 2019 | entmax as an alternative to sparsemax, embeddings of any width, columns in groups; its decoder reads the output of one encoder step per step | — |
| TabTransformer | 2020 | attention among the categories of a row | [FT-Transformer](ft-transformer.md) |

## Lineage

- **Predecessors:** decision trees and boosting; selection of features per example (L2X, INVASE);
  sparsemax (2016); gated linear units, also with √0.5 at the shortcuts, from [ConvS2S](convs2s.md).
- **Successors:** later networks for tables compare themselves with it, such as the
  [FT-Transformer](ft-transformer.md) and [TabPFN](tabpfn.md).

## Strengths and weaknesses

### Strengths

- Shows which columns it used for each row and overall.
- Small models: the steps share a large part of their weights.
- Works on raw columns and in one piece with other networks.
- Can use rows without labels.

### Weaknesses

- Many settings that matter: steps, widths, `γ`, the penalty, the sizes of the batches. In the
  authors' own test single changes cost up to 3 points.
- Needs large batches and long training.
- Later tests with equal tuning place it behind simple networks and boosted trees.
- The steps run one after the other.

## SiNND

```sinnd
import std.nn

# --- blocks ---

layer Sparsemax(x: [N, F]) -> (y: [N, F]) {
    """The closest point to `x` with values of at least 0 that add up to 1. Small values become exactly 0."""
    (sorted, _) = TopK(x; k=F)
    threshold = Max((CumSum(sorted; axis=1) .- 1.0) ./ (arange(F, step=1.0) .+ 1.0); axes=1, keepdims=true)
    y = ReLU(x .- threshold)
}

layer GatedUnit(x: [N, I]; out: int, eps: float, matrix: layer = nothing) -> (y: [N, out]) {
    """FC, BN and GLU: one half of the values gates the other. A passed matrix is shared, the normalization never is."""
    if isnothing(matrix) {
        h = Linear(x; out=2 * out, use_bias=false)
    } else {
        h = matrix(x)
    }
    (value, gate) = Split(BatchNorm(h; eps), (out, out), axis=1)
    y = value .* sigmoid(gate)
}

layer FeatureTransformer(x: [N, I]; out: int, own: int, shared: int, first: layer, second: layer, eps: float)
    -> (y: [N, out]) {
    """Figure 4c: one or two units with shared matrices, then units of this step, with shortcuts."""
    y = GatedUnit(x; out, eps, matrix=first)
    if shared > 1 {
        y = (y + GatedUnit(y; out, eps, matrix=second)) * sqrt(0.5)
    }
    for i in 0:own {
        y = (y + GatedUnit(y; out, eps)) * sqrt(0.5)
    }
}

layer AttentiveTransformer(a: [N, A], prior: [N, F]; eps: float) -> (mask: [N, F]) {
    """Figure 4d: how much each feature counts in the next step. The prior lowers features that were used before."""
    mask = Sparsemax(BatchNorm(Linear(a; out=F, use_bias=false); eps) .* prior)
}

layer Encoder(x: [N, F], known: [N, F]; steps: int, decision: int, attention: int, shared: int, own: int,
              relaxation: float, eps: float)
    -> (decided: [N, decision], importance: [N, F], masks: [N, steps, F]) {
    """Figure 4a. `known` is the first prior: 0 hides a feature."""
    let first = Linear(; out=2 * (decision + attention), use_bias=false)
    let second = Linear(; out=2 * (decision + attention), use_bias=false)
    features = BatchNorm(x; eps)
    h = FeatureTransformer(features; out=decision + attention, own, shared, first, second, eps)
    prior = known
    decided = zeros([N, decision])
    weighted = zeros([N, F])
    masks = for step in 0:steps {
        mask = AttentiveTransformer(h[:, decision:end], prior; eps)
        prior = prior .* (relaxation .- mask)
        h = FeatureTransformer(mask .* features; out=decision + attention, own, shared, first, second, eps)
        d = ReLU(h[:, 0:decision])
        decided = decided + d
        weighted = weighted + mask .* Sum(d; axes=1, keepdims=true)
        yield mask
    }
    masks = Stack(masks..., axis=1)
    importance = weighted ./ max(Sum(weighted; axes=1, keepdims=true), 1e-12)
}

# --- classification, regression ---

model TabNet(numbers: [N, count], @dtype(:int64) categories: [N, columns];
             count: int = 10, columns: int = 44, values: int = 3, steps: int = 5, decision: int = 64,
             attention: int = 64, shared: int = 2, own: int = 2, relaxation: float = 1.5, classes: int = 7,
             eps: float = 1e-3)
    -> (probabilities: [N, classes], importance: [N, count + columns], masks: [N, steps, count + columns]) {
    """The released example: kinds of forest from 10 numbers and 44 yes/no columns, one number per category."""
    embedded = Embedding(categories .+ values * arange(columns); num=columns * values, dim=1)
    x = Concat(numbers, Rearrange(embedded, [N, C, 1], [N, C]), axis=1)
    (decided, importance, masks) = Encoder(x, ones([N, count + columns]); steps, decision, attention, shared, own,
                                           relaxation, eps)
    probabilities = Softmax(Linear(decided; out=classes, use_bias=false), axis=1)
}

model TabNetRegression(numbers: [N, count];
                       count: int = 21, steps: int = 3, decision: int = 8, attention: int = 8, shared: int = 1,
                       own: int = 2, relaxation: float = 1.2, targets: int = 7, eps: float = 1e-3)
    -> (y: [N, targets], importance: [N, count]) {
    """TabNet-S for the forces of a robot arm (Sarcos) with 6,264 weights."""
    (decided, importance, _) = Encoder(numbers, ones([N, count]); steps, decision, attention, shared, own, relaxation,
                                       eps)
    y = Linear(decided; out=targets, use_bias=false)
}

# --- learning without labels ---

layer Decoder(encoded: [N, D]; steps: int, features: int, shared: int, own: int, eps: float) -> (x: [N, features]) {
    """Figure 4b: every step reads the same representation; the results are added."""
    let first = Linear(; out=2 * D, use_bias=false)
    let second = Linear(; out=2 * D, use_bias=false)
    x = zeros([N, features])
    for step in 0:steps {
        x = x + Linear(FeatureTransformer(encoded; out=D, own, shared, first, second, eps); out=features, use_bias=false)
    }
}

model TabNetPretraining(x: [N, features], hidden: [N, features];
                        features: int = 54, steps: int = 5, decision: int = 64, attention: int = 64, shared: int = 2,
                        own: int = 2, relaxation: float = 1.5, decoder_steps: int = 10, eps: float = 1e-3)
    -> (reconstructed: [N, features], loss: []) {
    """Fills in the values that `hidden` marks with 1 from the others."""
    (decided, _, _) = Encoder(x .* (1.0 .- hidden), 1.0 .- hidden; steps, decision, attention, shared, own, relaxation,
                              eps)
    reconstructed = Decoder(decided; steps=decoder_steps, features, shared, own, eps) .* hidden
    spread = sqrt(Sum((x .- Mean(x; axes=0, keepdims=true)).^2; axes=0, keepdims=true))
    loss = Sum(((reconstructed - x .* hidden) ./ spread).^2)
}
```

- **Fidelity:** faithful. `TabNet` is the released example, with 470,604 parameters (paper: 470K).
  We trained our own transcription of it on the authors' split of Forest Cover Type for 40,000
  steps, a third of the paper's. It gets 96.3% of the 116,203 test rows right (paper: 96.99%). The
  export gives the same probabilities within 7e-5 for all of these rows; 95% of the values in the
  masks are exactly 0. `TabNetRegression` is TabNet-S with 6,264 parameters; with the sizes of
  TabNet-M and -L it has 589,008 and 1,753,852, as in the paper. With random weights it agrees with
  the PyTorch library within 3e-7.
- **Pre-training:** the authors did not release code for it. `TabNetPretraining` follows Figure 4b
  and the loss of the paper, with 10 decoder steps as reported for this data. It has 695,048
  parameters and agrees with a reference made of the library's parts.
- **Threshold:** sparsemax subtracts a threshold, which is usually found by counting how many values
  stay above 0. It equals the largest of the means `(sum of the k largest - 1) / k`, which is what
  the block computes.
- **Batch normalization** has the `eps` of the released code, 1e-3. The PyTorch library uses 1e-5.
  In use, the normalization over parts of the batch is an ordinary one.
- **Left out:** the penalty on the masks and the hashing of the yes/no values, which the released
  code applies to texts.
- **Std ops:** `TopK`, `Max`, `CumSum`, `arange`, `ReLU`, `Linear`, `Split`, `BatchNorm`, `sigmoid`,
  `sqrt`, `zeros`, `Sum`, `Stack`, `max`, `Embedding`, `Concat`, `Rearrange`, `ones`, `Softmax`,
  `Mean`.
- **Local layers:** `Sparsemax`, `GatedUnit`, `FeatureTransformer`, `AttentiveTransformer`,
  `Encoder` and `Decoder`.
- **ONNX:** all models export with `sinnd-onnx`: `TabNet` has 309 nodes, `TabNetRegression` 170,
  `TabNetPretraining` 591.

## References

- **Paper:** Sercan O. Arik, Tomas Pfister, "TabNet: Attentive Interpretable Tabular Learning", AAAI
  2021, <https://arxiv.org/abs/1908.07442>
- **Code:** <https://github.com/google-research/google-research/tree/master/tabnet>
- **Reference implementation:** PyTorch library, <https://github.com/dreamquark-ai/tabnet>
- **Further reading:** André F. T. Martins, Ramón Fernandez Astudillo, "From Softmax to Sparsemax: A
  Sparse Model of Attention and Multi-Label Classification", ICML 2016,
  <https://arxiv.org/abs/1602.02068>; Forest Cover Type data,
  <https://archive.ics.uci.edu/dataset/31/covertype>
