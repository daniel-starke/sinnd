---
name: iTransformer
aliases: [Inverted Transformer, TimeXer]
authors: [Yong Liu, Tengge Hu, Haoran Zhang, Haixu Wu, Shiyu Wang, et al.]
organization: [Tsinghua University, Ant Group]
published: 2023-10-10
venue: ICLR 2024 (spotlight)
field: time-series
tags: [forecasting, multivariate, transformer, attention, variate-tokens, exogenous-variables, long-horizon]
parameters:
  iTransformer (ETTh1, 96 steps ahead): 842K
  iTransformer (electricity, 321 customers): 4.83M
  iTransformer (traffic, 862 sensors): 6.41M
  TimeXer (ETTh1, 96 steps ahead): 1.78M
compute:
  iTransformer (7 variables): 9.3 MMACs @ 96 back, 96 ahead
  iTransformer (862 variables): 8.6 GMACs @ 96 back, 96 ahead
license: MIT
sinnd: faithful
---

# iTransformer

iTransformer turns the Transformer for time series around: a token is no longer one step of all
variables but the whole past of one variable. Attention then compares variables, and the
feed-forward network works on the course over time. Not a single part of the Transformer had to be
changed.

## Purpose and applications

Earlier Transformers for forecasting put all variables of one hour into one token. Load, temperature
and oil level are then mixed before anything is learned about them, and events that reach the
variables at different times do not fit together. Linear models without attention were better.

The authors asked whether the Transformer is unsuited for the task or just used the wrong way. With
the roles exchanged it was the best model in the paper for data with many variables, such as power
grids, solar plants, road networks and the load of the servers of Alipay.

TimeXer by the same group deals with a common practical case: one series is to be forecast, and
others only help, for example the price of electricity given expected load and wind power.

## Key innovations

- **Tokens for variables**: one linear layer turns the whole past of a variable into a token. No
  positions are needed, as the order of the steps lies in the weights.
- **Attention between variables**: its weights show which variables belong together. In the first
  layer they resemble the correlations of the past, in the last those of the future.
- **Feed-forward network over time**: the same for all variables, so it learns patterns common to
  all series.
- **Any number of variables**: the network can be trained with a part of the variables and used for
  all of them.
- **Two kinds of tokens** (TimeXer): the series to forecast is cut into patches, every helper is one
  token. A global token per series reads from the helpers and passes this on to the patches.

## Architecture

Reference variant: iTransformer for ETTh1, 7 variables, 96 hours back, 96 hours ahead, 256 features,
8 heads, 2 layers.

| Stage | Operation | Output shape |
|---|---|---|
| Input | scaled values and 4 calendar numbers per hour | `[N, 96, 7]`, `[N, 96, 4]` |
| Normalization | mean 0 and deviation 1 for each window and variable | `[N, 96, 7]` |
| Embedding | linear layer over time; the calendar numbers are series, too | `[N, 11, 256]` |
| Encoder layer, twice | attention between the 11 tokens; feed-forward network with 256 units; layer normalization behind each sum | `[N, 11, 256]` |
| Output | layer normalization, linear layer, the 7 tokens of the variables | `[N, 7, 96]` |
| Scaled back | mean and deviation of the window | `[N, 96, 7]` |

**TimeXer** for the same data has one layer:

1. Each variable gives 6 patches of 16 hours with positions, and a learned global token.
2. The 7 tokens attend to each other.
3. The global token attends to all variables and calendar numbers, one token each.
4. A feed-forward network with 2,048 units follows. A linear layer reads all 7 tokens of a variable
   and writes 96 hours.

## Features

- **Input and output:** many variables to many. TimeXer also forecasts a single one from many
  (`only_last`).
- **Calendar:** extra tokens, no change of the network. For traffic flow (PEMS) and solar power the
  code leaves them out.
- **Other kinds of attention** fit in as well. The paper inverts Reformer, Informer and Flowformer,
  too, and all get better.
- **Long past:** unlike in the usual Transformer, the error falls as the past gets longer.
- **Checkpoints:** none from the authors. The model is in GluonTS, NeuralForecast and the
  Time-Series-Library.

## Compute and data

- **Data:** electricity, traffic, weather, solar power, exchange rates, ETT (4 sets), PEMS traffic
  flow (4 sets) and server load of Alipay (6 sets).
- **Training:** squared error, Adam with a rate between 1e-4 and 1e-3, 32 windows per batch, 10
  epochs with early stopping, one P100 with 16 GB.
- **Averages** over four horizons with 96 steps of the past: electricity 0.178 (PatchTST 0.205),
  traffic 0.428 (0.481), solar power 0.233 (0.270), PEMS 0.119 (0.217).
- **ETTh1**, squared error for 96, 192, 336 and 720 hours: 0.386, 0.441, 0.487 and 0.503; PatchTST
  0.414 to 0.500, FEDformer 0.376 to 0.506.
- **Turning around helps others:** the error falls by 38.9% on average for the Transformer, 36.1%
  for Reformer and 28.5% for Informer.
- **TimeXer:** average of ETTh1 0.437, of weather 0.241 (iTransformer 0.258), of traffic 0.466
  (0.428). For the electricity prices of five markets 0.307 (0.335).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Inverted Reformer, Informer, Flowformer | 2023 | cheaper attention between the variables | — |
| TimeXer | 2024 | patches for the target, one token for each helper (in the block) | — |
| PatchTST | 2022 | tokens are pieces of one variable, no exchange between variables | [PatchTST](patchtst.md) |
| Crossformer | 2022 | attention along time and between variables, on pieces of all variables | [Crossformer](crossformer.md) |
| SOFTS | 2024 | the same tokens; exchange over a common center in place of attention | [SOFTS](softs.md) |

## Lineage

- **Predecessors:** the [Transformer](transformer.md); [Autoformer](autoformer.md),
  [Informer](informer.md) and [TimesNet](timesnet.md) for data and tests, partly by the same group;
  [DLinear](dlinear.md) and [PatchTST](patchtst.md), which showed that a linear layer over time is
  strong.
- **Compared with:** [PatchTST](patchtst.md), [Crossformer](crossformer.md), [TiDE](tide.md),
  [DLinear](dlinear.md), [SCINet](scinet.md), [TimesNet](timesnet.md), [FEDformer](fedformer.md),
  [Autoformer](autoformer.md).
- **Successors:** TimeXer; [SOFTS](softs.md); [Timer](timer.md) by the same group, a pre-trained
  model for time series.

## Strengths and weaknesses

### Strengths

- Strong for data with many variables that belong together.
- Simple, and every trick for faster attention can be used.
- Attention weights between variables can be read.
- Works with variables it has not seen in training.
- TimeXer takes helpers with gaps, another resolution or another length of the past.

### Weaknesses

- The cost of attention grows with the square of the number of variables: traffic needs 862 tokens,
  one per step would be 96.
- With few variables there is little gain: on ETT it is about as good as the linear model RLinear
  (0.383 against 0.380 on average).
- Only one linear layer reads the order of the steps; short patterns that move in time are not
  modeled. The authors of TimeXer name this as a limit.
- Window and horizon are fixed.
- The calendar numbers are treated like series of the past; the calendar of the future is not used.

## SiNND

```sinnd
import std.nn

layer EncoderLayer(x: [N, V, D]; heads: int, hidden: int) -> (y: [N, V, D]) {
    """Attention between the variables, then a feed-forward network for the course of each variable."""
    h = LayerNorm(x + MultiHeadAttention(x; heads))
    y = LayerNorm(h + MLP(h; hidden))
}

model ITransformer(past: [N, window, features], past_time: [N, window, marks];
                   window: int = 96, horizon: int = 96, features: int = 7, marks: int = 4, dim: int = 256,
                   hidden: int = 256, heads: int = 8, layers: int = 2)
    -> (forecast: [N, horizon, features]) {
    """
    iTransformer for the hourly data of a transformer (ETTh1), four days ahead. The whole past of a variable is one
    token; the calendar numbers are tokens, too. The tokens of the variables give the forecast.
    """
    (x, mean, std) = SeriesNorm(past)
    h = Linear(Concat(x, past_time, axis=2)'; out=dim)
    for _ in 0:layers {
        h = EncoderLayer(h; heads, hidden)
    }
    y = Linear(LayerNorm(h); out=horizon)
    forecast = y[:, 0:features]' .* std .+ mean
}

layer TimeXerLayer(x: [B, P, D], others: [N, K, D]; heads: int, hidden: int, targets: int) -> (y: [B, P, D]) {
    """
    Attention between the patches of a series and its global token, the last one. Then only the global token attends to
    the other series, each of which is one token, and carries what it finds into the next layer.
    """
    h = LayerNorm(x + MultiHeadAttention(x; heads))
    summary = Rearrange(h[:, P - 1:P], [(N, targets), 1, D], [N, targets, D])
    summary = LayerNorm(summary + MultiHeadAttention(summary, others; heads))
    h = Concat(h[:, 0:P - 1], Rearrange(summary, [N, targets, D], [(N, targets), 1, D]), axis=1)
    y = LayerNorm(h + MLP(h; hidden))
}

model TimeXer(past: [N, window, features], past_time: [N, window, marks];
              window: int = 96, horizon: int = 96, features: int = 7, marks: int = 4, only_last: bool = false,
              patch: int = 16, dim: int = 256, hidden: int = 2048, heads: int = 8, layers: int = 1)
    -> (forecast: [N, horizon, targets]) {
    """
    TimeXer for the same task. The series to forecast is cut into patches, all others are one token each. With
    `only_last` only the last variable is forecast and the others are pure helpers, else each one takes both parts.
    """
    let targets = ifelse(only_last, 1, features)
    let P = window ÷ patch
    param summary: [targets, 1, dim]
    (x, mean, std) = SeriesNorm(past)
    own = Rearrange(x[:, :, features - targets:features], [N, (P, patch), targets], [N, targets, P, patch])
    tokens = Linear(own; out=dim, use_bias=false) .+ SinusoidalPositions(arange(P, step=1.0); dim)
    h = Concat(tokens, Expand(summary, [N, targets, 1, dim]), axis=2)
    h = Rearrange(h, [N, targets, T, dim], [(N, targets), T, dim])
    others = x
    if only_last {
        others = x[:, :, 0:features - 1]
    }
    others = Linear(Concat(others, past_time, axis=2)'; out=dim)
    for _ in 0:layers {
        h = TimeXerLayer(h, others; heads, hidden, targets)
    }
    h = Rearrange(LayerNorm(h), [(N, targets), T, dim], [N, targets, (dim, T)])
    y = Linear(h; out=horizon)'
    forecast = y .* std[:, :, features - targets:features] .+ mean[:, :, features - targets:features]
}
```

- **Fidelity:** faithful to the authors' code. We trained transcriptions with the settings of their
  scripts. ETTh1, 96 hours, three random starts: iTransformer 0.389, 0.389 and 0.386 (paper: 0.386),
  TimeXer 0.385, 0.385 and 0.387 (paper: 0.382). The exports give the same numbers.
- **Export against transcription:** within 2e-6 for random weights, for both models, several sizes
  and TimeXer with only one target.
- **Helpers in TimeXer:** if every variable is forecast, the global token of a variable also reads
  the token of the variable itself, as in the code.
- **Left out:** dropout and the switch that turns off the normalization per window.
- **Std ops:** `LayerNorm`, `MultiHeadAttention`, `MLP`, `SeriesNorm`, `Linear`, `Concat`,
  `Rearrange`, `SinusoidalPositions`, `arange`, `Expand`.
- **Local layers:** `EncoderLayer` and `TimeXerLayer`.
- **ONNX:** exports with `sinnd-onnx`: `ITransformer` with 58 nodes and 841,568 parameters,
  `TimeXer` with 98 nodes and 1,782,112, as many as in the code.

## References

- **Paper:** Yong Liu, Tengge Hu, Haoran Zhang, Haixu Wu, Shiyu Wang, Lintao Ma, Mingsheng Long,
  "iTransformer: Inverted Transformers Are Effective for Time Series Forecasting", ICLR 2024,
  <https://arxiv.org/abs/2310.06625>
- **Code:** <https://github.com/thuml/iTransformer>
- **TimeXer:** Yuxuan Wang et al., "TimeXer: Empowering Transformers for Time Series Forecasting
  with Exogenous Variables", NeurIPS 2024, <https://arxiv.org/abs/2402.19072>, code
  <https://github.com/thuml/TimeXer>
- **Reference implementation:** Time-Series-Library,
  <https://github.com/thuml/Time-Series-Library/blob/main/models/iTransformer.py>
