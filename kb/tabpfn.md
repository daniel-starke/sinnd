---
name: TabPFN
aliases: [Tabular Prior-data Fitted Network, TabPFN v2]
authors: [Noah Hollmann, Samuel Müller, Katharina Eggensperger, Frank Hutter]
organization: [University of Freiburg, Charité University Medicine Berlin, Bosch Center for Artificial Intelligence]
published: 2022-07-05
venue: ICLR 2023
field: tabular
tags: [tabular, transformer, in-context-learning, prior-data-fitted-network, synthetic-data, foundation-model, bayesian]
parameters:
  TabPFN v1: 25.8M
  TabPFN v2 classifier: 7.2M
  TabPFN v2 regressor: 11.1M
license: Apache-2.0 (v1), Prior Labs License (v2, Apache-2.0 with an attribution clause)
sinnd: faithful
---

# TabPFN

TabPFN classifies the rows of a small table without being trained on it. The known rows and the new
rows go into a Transformer together, and one pass returns the classes. The network has learned to do
this on millions of artificial tables. Version 2 also predicts numbers and copes with up to 10,000
rows and 500 columns.

## Purpose and applications

Most real tables are small. Of the tables on openml.org, 76% have fewer than 10,000 rows. For each
one, someone trains and tunes several models, usually boosted trees. Networks had little success
here, since a few hundred rows are not enough to train them.

TabPFN moves the training elsewhere. It is trained once on artificial tables that come from simple
random mechanisms of cause and effect. After that it treats a new table as a language model treats a
prompt: it reads the examples and continues. In theory the result approximates what a Bayesian would
predict who takes these mechanisms as the prior.

It serves for quick and good predictions on small tables, for example in medicine, chemistry or
business. The first version is limited to 1,000 known rows, 100 columns of numbers and 10 classes.
The second takes missing values, categories and targets that are numbers.

## Key innovations

- **A table as context**: known rows look at each other, new rows only at the known ones. New rows
  do not influence each other, so it does not matter whether they come one by one or together.
- **Artificial training data**: random causal graphs with random functions between the nodes. A few
  nodes become columns, one the target. Simple graphs are more likely than complicated ones.
- **Averaging over rotations** (v1): the order of columns and classes should not matter, but the
  network notices it. Predictions for several rotations are averaged.
- **A token for every cell** (v2): the network alternates between attention along a row and
  attention along a column. The order of rows does not matter by construction, and that of columns
  hardly.
- **Distribution instead of a number** (v2): for regression the output is a probability for each of
  5,000 intervals.

## Architecture

Reference variants: the released classifier of version 1, and the classifier of version 2.

**Version 1** has a token per row.

| Stage | Operation | Output shape |
|---|---|---|
| Input | known rows and classes, new rows | `[T, F]`, `[T]`, `[Q, F]` |
| Preparation | normalize by the known rows, tame outliers, multiply by 100 / F, fill up to 100 columns | `[T + Q, 100]` |
| Tokens | a linear layer for the row; known rows add their class times a vector | `[M, T + Q, 512]` |
| 12 blocks | attention to the known rows with 4 heads, network with 1,024 values | `[M, T + Q, 512]` |
| Output | two linear layers for the new rows | `[M, Q, 10]` |
| Average | undo the rotation, mean over the M rotations, softmax | `[Q, classes]` |

**Version 2** has a token per pair of columns and one for the target.

| Stage | Operation | Output shape |
|---|---|---|
| Cells | two neighboring columns and two marks for missing values, linear layer, plus a random name per pair | `[T + Q, F / 2, 192]` |
| Target | known class, or for new rows the mean class with a mark | `[T + Q, 1, 192]` |
| 12 blocks | attention within the row, attention within the column to the known rows, network with 768 values | `[T + Q, F / 2 + 1, 192]` |
| Output | the target cell of the new rows through two linear layers, softmax | `[Q, classes]` |

Its layers have no biases, and its normalizations no weights. In the attention within a column, new
rows see the known rows through one head only. This saves memory when the keys and values are kept
for later rows.

## Features

- **No training and no tuning** for a new table. More examples simply mean a longer input.
- **Input:** v1 numbers; v2 also categories and missing values.
- **Output:** probabilities of classes; in v2 also a whole distribution for a number, with mean and
  quantiles.
- **Limits:** v1 up to 1,000 known rows, 100 columns and 10 classes; v2 up to 10,000 rows, 500
  columns and 10 classes.
- **More uses** (v2): fine-tuning, drawing new rows, estimating how likely a row is, vectors for
  other models.
- **Checkpoints:** one network for v1; several classifiers and regressors for v2.

## Compute and data

- **Training data:** v1 9.2 million artificial tables with 1,024 rows each. v2 around 130 million
  tables with up to 2,048 known rows and up to 160 columns.
- **Training cost:** v1 20 hours on eight RTX 2080 Ti; v2 about two weeks on the same hardware.
- **v1 on 18 tables**, area under the ROC curve: 0.934 with 32 rotations, 0.932 without; AutoGluon
  with an hour per table 0.930, CatBoost 0.924. It takes 0.62 s per table on a GPU.
- **v2 on 29 tables with classes**, normalized area under the ROC curve: 0.939 by default and 0.952
  tuned; CatBoost 0.752 and 0.822.
- **v2 on 28 tables with numbers**, normalized error (higher is better): 0.923 and 0.968; CatBoost
  0.872 and 0.875.
- **Time of v2:** for tables with classes 2.8 s for training and prediction, after which it beats an
  ensemble that had 4 hours.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Prior-data fitted networks | 2021 | the general idea: learn Bayesian prediction from random examples of a prior | — |
| TabPFN v2 | 2025 | a token per pair of cells, attention along rows and columns, regression, missing values | — |
| TabPFN for time series | 2025 | v2 applied to forecasting, with features of the time as columns | — |
| TabPFN-2.5 | 2025 | up to 50,000 rows and 2,000 columns; can be turned into a small network or trees | — |
| SAINT | 2021 | attention between columns and between rows, but trained for each table | — |

## Lineage

- **Predecessors:** the [Transformer](transformer.md), learning from examples in the prompt as in
  [GPT](gpt.md), prior-data fitted networks (2021). The [Set Transformer](deep-sets.md) also reads
  its input as a set.
- **Successors:** TabPFN-2.5 and other networks that are trained once for all tables. Networks
  trained per table, such as [TabNet](tabnet.md) and the [FT-Transformer](ft-transformer.md), are
  the alternative.

## Strengths and weaknesses

### Strengths

- Very good on small tables, within seconds and without tuning.
- Gives useful probabilities, not only the most likely class.
- One network for many kinds of tables.
- New rows do not influence each other.

### Weaknesses

- The cost grows with the square of the number of known rows, and every prediction reads the table
  again unless its keys and values are kept.
- Limited sizes; for large tables boosted trees remain better.
- Predicting a single row is far slower than with trees: 0.2 s against 0.0002 s for 10,000 known
  rows.
- v1 is weaker with categories and missing values.
- What the network can learn is set by the artificial tables; data of other kinds suffer.

## SiNND

```sinnd
import std.nn

# --- statistics of the known rows ---

layer Moments(x: [T, F], counted: [T, F]) -> (mean: [1, F], std: [1, F]) {
    """Mean and standard deviation of every column over the values where `counted` is 1."""
    count = Sum(counted; axes=0, keepdims=true)
    mean = Sum(x .* counted; axes=0, keepdims=true) ./ max(count, 1.0)
    std = sqrt(Sum((x .- mean).^2 .* counted; axes=0, keepdims=true) ./ (count .- 1.0))
}

layer Limits(x: [T, F], counted: [T, F]; sigma: float) -> (lower: [1, F], upper: [1, F]) {
    """Mean plus and minus `sigma` deviations."""
    (mean, std) = Moments(x, counted)
    lower = mean - sigma * std
    upper = mean + sigma * std
}

layer SoftClip(x: [R, F], known: [T, F], counted: [T, F]; sigma: float) -> (y: [R, F]) {
    """Values far outside grow only with their logarithm. The limits ignore such values themselves."""
    (lower, upper) = Limits(known, counted; sigma)
    inside = Where(known .>= lower, 1.0, 0.0) .* Where(known .<= upper, 1.0, 0.0) .* counted
    (lower, upper) = Limits(known, inside; sigma)
    y = max(x, lower .- log(1.0 .+ abs(x)))
    y = min(y, upper .+ log(1.0 .+ abs(y)))
}

# --- version 1: a token per row ---

layer AnswerEncoder(@dtype(:float32) answers: [M, T]; dim: int) -> (tokens: [M, T, dim]) {
    """The number of the class times one vector plus another."""
    tokens = Linear(Unsqueeze(answers; axis=2); out=dim)
}

layer RowBlock(x: [N, R, D]; known: int, heads: int, hidden: int) -> (y: [N, R, D]) {
    """All rows look at the known rows only. The normalizations follow the shortcuts."""
    h = LayerNorm(x + MultiHeadAttention(x, x[:, 0:known]; heads))
    y = LayerNorm(h + MLP(h; hidden))
}

model TabPFN(train: [T, F], @dtype(:int64) labels: [T], test: [Q, F],
             @dtype(:int64) feature_shift: [M], @dtype(:int64) class_shift: [M];
             classes: int = 2, columns: int = 100, max_classes: int = 10, dim: int = 512, heads: int = 4,
             hidden: int = 1024, layers: int = 12, temperature: float = 0.8)
    -> (probabilities: [Q, classes]) {
    """Reads a table of known rows and returns the classes of new rows, averaged over `M` rotations of the columns."""
    everything = Concat(train, test, axis=0)
    counted = Where(train .== train, 1.0, 0.0)
    (mean, std) = Moments(Where(train .== train, train, 0.0), counted)
    x = min(max((Where(everything .== everything, everything, mean) .- mean) ./ (std .+ 1e-6), -100.0), 100.0)
    x = SoftClip(x, x[0:T], counted; sigma=4.0) * (1.0 * columns / F)
    rotated = Gather(x, Mod(Unsqueeze(arange(F); axis=0) .+ Unsqueeze(feature_shift; axis=1), F); axis=1)
    tokens = Linear(Pad(Rearrange(rotated, [R, M, F], [M, R, F]), pads=(0, 0, 0, 0, 0, columns - F)); out=dim)
    shifted = Mod(Unsqueeze(labels; axis=0) .+ Unsqueeze(class_shift; axis=1), classes)
    answers = AnswerEncoder(shifted; dim)
    h = Concat(tokens[:, 0:T] + answers, tokens[:, T:end], axis=1)
    for l in 0:layers {
        h = RowBlock(h; known=T, heads, hidden)
    }
    scores = Linear(GELU(Linear(h[:, T:end]; out=hidden)); out=max_classes)[:, :, 0:classes] / temperature
    back = Mod(Unsqueeze(arange(classes); axis=0) .+ Unsqueeze(class_shift; axis=1), classes)
    aligned = GatherElements(scores, Expand(Unsqueeze(back; axis=1), [M, Q, classes]); axis=2)
    probabilities = Softmax(Mean(aligned; axes=0), axis=1)
}

# --- version 2: a token per pair of cells ---

layer Pairs(x: [R, F]) -> (y: [R, (F + 1) ÷ 2, 2]) {
    """Neighboring columns in pairs. An odd number gets a column of zeros."""
    y = Stack(x[:, 0:2:end], Pad(x, pads=(0, 0, 0, 1))[:, 1:2:end]; axis=2)
}

layer CellEncoder(train: [T, F], test: [Q, F]; dim: int, sigma: float) -> (cells: [T + Q, (F + 1) ÷ 2, dim]) {
    """Normalizes every column by the known rows and turns each pair of values into a vector. Missing values are marked."""
    everything = Concat(train, test, axis=0)
    present = Where(everything .== everything, 1.0, 0.0)
    (mean, _) = Moments(Where(train .== train, train, 0.0), present[0:T])
    x = Where(everything .== everything, everything, mean)
    all = ones([T, F])
    if sigma > 0.0 {
        x = SoftClip(x, x[0:T], all; sigma)
    }
    (mean, std) = Moments(x[0:T], all)
    x = min(max((x .- mean) ./ (std .+ 1e-20), -100.0), 100.0)
    varies = Where(Max(x; axes=0, keepdims=true) .> Min(x; axes=0, keepdims=true), 1.0, 0.0)
    scale = sqrt(2.0 ./ max(Sum(Pairs(varies); axes=2, keepdims=true), 1.0))
    values = Linear(Concat(Pairs(x) .* scale, Pairs(2.0 * present .- 2.0), axis=2); out=dim, use_bias=false)
    name = Linear(random_normal_like(zeros([(F + 1) ÷ 2, dim ÷ 4])); out=dim)
    cells = values .+ name
}

layer CellBlock(x: [R, C, D]; known: int, heads: int, hidden: int) -> (y: [R, C, D]) {
    """Attention among the cells of a row, then among those of a column, then an MLP. New rows use one head of the known rows."""
    h = LayerNorm(x + MultiHeadAttention(x; heads, use_bias=false); affine=false)
    h = Rearrange(h, [R, C, D], [C, R, D])
    q = Linear(h; out=D, use_bias=false)
    k = Linear(h[:, 0:known]; out=D, use_bias=false)
    v = Linear(h[:, 0:known]; out=D, use_bias=false)
    old = ScaledDotProductAttention(q[:, 0:known], k, v; heads)
    new = ScaledDotProductAttention(q[:, known:end], k[:, :, 0:D ÷ heads], v[:, :, 0:D ÷ heads]; heads, kv_heads=1)
    h = LayerNorm(h + Linear(Concat(old, new, axis=1); out=D, use_bias=false); affine=false)
    h = LayerNorm(h + Linear(GELU(Linear(h; out=hidden, use_bias=false)); out=D, use_bias=false); affine=false)
    y = Rearrange(h, [C, R, D], [R, C, D])
}

layer CellTransformer(train: [T, F], answers: [T], guess: [], test: [Q, F];
                      dim: int, heads: int, hidden: int, layers: int, outputs: int, sigma: float)
    -> (scores: [Q, outputs]) {
    """The answers are one more column. New rows get `guess` there, marked as missing."""
    column = Concat(answers, Expand(guess, [Q]), axis=0)
    missing = Concat(zeros([T]), full(shape=[Q], value=-2.0), axis=0)
    target = Linear(Stack(column, missing; axis=1); out=dim)
    h = Concat(CellEncoder(train, test; dim, sigma), Unsqueeze(target; axis=1), axis=1)
    for l in 0:layers {
        h = CellBlock(h; known=T, heads, hidden)
    }
    scores = Linear(GELU(Linear(h[T:end, -1]; out=hidden)); out=outputs)
}

model TabPFNv2(train: [T, F], labels: [T], test: [Q, F];
               classes: int = 2, max_classes: int = 10, dim: int = 192, heads: int = 6, hidden: int = 768,
               layers: int = 12, sigma: float = 12.0, temperature: float = 0.9)
    -> (probabilities: [Q, classes]) {
    """The released classifier of version 2 for one prepared table with the classes 0, 1, ..."""
    guess = Sum(Where(Mean(labels) .> arange(classes, step=1.0), 1.0, 0.0))
    scores = CellTransformer(train, labels, guess, test; dim, heads, hidden, layers, outputs=max_classes, sigma)
    probabilities = Softmax(scores[:, 0:classes] / temperature, axis=1)
}

model TabPFNv2Regressor(train: [T, F], targets: [T], test: [Q, F];
                        buckets: int = 5000, dim: int = 192, heads: int = 6, hidden: int = 768, layers: int = 12,
                        temperature: float = 0.9)
    -> (mean: [Q], quantiles: [Q, 9]) {
    """The released regressor: a distribution over 5,000 intervals. The outermost two are halves of a normal distribution."""
    state borders: [buckets + 1]
    """Limits of the intervals for targets with mean 0 and deviation 1."""
    center = Mean(targets)
    spread = sqrt(Mean((targets .- center).^2)) .+ 1e-20
    y = (targets .- center) ./ spread
    scores = CellTransformer(train, y, Mean(y), test; dim, heads, hidden, layers, outputs=buckets, sigma=0.0)
    p = Softmax(scores / temperature, axis=1)
    edges = borders .* spread .+ center
    left = edges[0:buckets]
    width = edges[1:end] - left
    let tail = 0.7978845608028654 / 0.6744897501960817
    first = edges[1:2] - tail * width[0:1]
    last = edges[buckets - 1:buckets] + tail * width[buckets - 1:buckets]
    mean = p * Concat(first, (left + width / 2.0)[1:buckets - 1], last, axis=0)
    total = CumSum(p; axis=1)
    found = for i in 1:10 {
        at = min(Sum(Where(total .< i / 10.0, 1, 0); axes=1, keepdims=true), buckets - 1)
        inside = GatherElements(p, at; axis=1)
        rest = i / 10.0 .- (GatherElements(total, at; axis=1) - inside)
        yield Gather(left, at) + Gather(width, at) .* rest ./ inside
    }
    quantiles = Concat(found..., axis=1)
}
```

- **Fidelity:** faithful, checked with the released weights. `TabPFN` has 25,821,706 parameters
  (paper: 25.82M). On breast cancer, wine and iris data, partly with missing values, it agrees with
  our transcription of the authors' code within 6e-6. With 32 rotations it gets 97.9% of the breast
  cancer rows right. `TabPFNv2` has 7,244,554 parameters and agrees with the authors' package within
  5e-6 on the same data. `TabPFNv2Regressor` has 11,081,864 and agrees within 5e-4 on the diabetes
  data, where the targets go up to 346. 83% of the true values lie between its 10% and 90%
  quantiles.
- **Class of the new rows:** version 2 starts new rows with the mean of the known classes, counted
  from 0. The released code then replaces it by the number of classes below that mean. The block
  does the same (`guess`).
- **Left out:** in version 1 the power transform, which the authors apply to every second rotation,
  and the removal of columns with a single value. In version 2 the preparation outside the network:
  it averages 4 (classes) or 8 (numbers) versions of the table with quantiles, principal components
  and shuffled categories. The models expect one prepared table. Missing values are given as NaN.
- **Random names:** version 2 draws the names of the column pairs anew from a fixed seed. The block
  draws them too, but ONNX runtimes produce other random numbers than PyTorch, so results differ
  slightly. In our check they had the same values.
- **Std ops:** `Sum`, `max`, `sqrt`, `Where`, `log`, `abs`, `min`, `Linear`, `Unsqueeze`,
  `LayerNorm`, `MultiHeadAttention`, `MLP`, `Concat`, `Gather`, `Mod`, `arange`, `Pad`, `Rearrange`,
  `GELU`, `GatherElements`, `Expand`, `Softmax`, `Mean`, `Stack`, `ones`, `Max`, `Min`,
  `random_normal_like`, `zeros`, `ScaledDotProductAttention`, `full`, `CumSum`.
- **Local layers:** `Moments`, `Limits`, `SoftClip` (preparation), `AnswerEncoder`, `RowBlock`
  (version 1), `Pairs`, `CellEncoder`, `CellBlock` and `CellTransformer` (version 2).
- **ONNX:** all models export with `sinnd-onnx`, for any number of rows and columns: `TabPFN` has
  376 nodes, `TabPFNv2` 746, `TabPFNv2Regressor` 850.

## References

- **Paper:** Noah Hollmann, Samuel Müller, Katharina Eggensperger, Frank Hutter, "TabPFN: A
  Transformer That Solves Small Tabular Classification Problems in a Second", ICLR 2023,
  <https://arxiv.org/abs/2207.01848>
- **Paper (v2):** Noah Hollmann, Samuel Müller, Lennart Purucker, Arjun Krishnakumar, Max Körfer,
  Shi Bin Hoo, Robin Tibor Schirrmeister, Frank Hutter, "Accurate predictions on small data with a
  tabular foundation model", Nature 637, 2025, <https://doi.org/10.1038/s41586-024-08328-6>
- **Code:** v1, <https://github.com/PriorLabs/TabPFN/tree/v1.0.0>; v2,
  <https://github.com/PriorLabs/TabPFN/tree/v2.0.9_>
- **Model cards:** <https://huggingface.co/Prior-Labs/TabPFN-v2-clf>,
  <https://huggingface.co/Prior-Labs/TabPFN-v2-reg>
- **Further reading:** Samuel Müller et al., "Transformers Can Do Bayesian Inference", ICLR 2022,
  <https://arxiv.org/abs/2112.10510>; Léo Grinsztajn et al., "TabPFN-2.5: Advancing the State of the
  Art in Tabular Foundation Models", 2025, <https://arxiv.org/abs/2511.08667>
