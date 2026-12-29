---
name: Crossformer
aliases: [Transformer Utilizing Cross-Dimension Dependency]
authors: [Yunhao Zhang, Junchi Yan]
organization: [Shanghai Jiao Tong University, Shanghai AI Lab]
published: 2022-09
venue: ICLR 2023
field: time-series
tags: [forecasting, multivariate, transformer, segments, router-attention, multi-resolution, encoder-decoder, long-horizon]
parameters:
  Crossformer (ETTh1, 168 steps back, 24 ahead): 11.3M
  Crossformer (ETTh1, 720 steps back, 168 ahead): 11.4M
  Crossformer (electricity, 336 steps back, 48 ahead): 2.10M
compute:
  Crossformer (7 variables): 777 MMACs @ 168 back, 24 ahead
license: Apache-2.0
sinnd: faithful
---

# Crossformer

Crossformer cuts the past of each variable into segments and lets attention run in two directions:
along time within a variable, and between the variables at the same time. A few learned routers keep
the second step cheap. The decoder forecasts from every scale of the encoder and adds up the
results.

## Purpose and applications

Earlier Transformers for time series pay attention to time and mix all variables of a step into one
vector at the start. How the variables influence each other is then hard to learn, although it
matters: past wind speeds help to forecast the temperature. Crossformer keeps the variables apart as
a second axis and models both kinds of relations on purpose.

A single hour also says little. The authors saw that attention scores of a plain Transformer are
nearly equal for neighboring steps, so they make segments the unit.

The paper tests it on the load and temperatures of a transformer, weather data, electricity
customers, road sensors and flu cases.

## Key innovations

- **Segments of each variable** as tokens (dimension-segment-wise embedding): 6 to 24 steps of one
  variable form a vector. The input becomes a grid of variables and segments.
- **Two-stage attention**: first along the segments of each variable, then between the variables of
  each segment.
- **Routers**: 10 learned vectors per segment collect information from all variables, and each
  variable reads from them. The cost grows with the number of variables, not with its square. For
  long horizons this is also slightly more accurate than direct attention.
- **Coarser and coarser scales**: between the encoder layers two neighboring segments are merged
  into one.
- **A forecast per scale**: each decoder layer reads one scale of the encoder and gives a forecast.
  The sum is the result.

## Architecture

Reference variant: the script of the authors for ETTh1, 168 hours back, 24 hours ahead: 7 variables,
segments of 6 hours, 256 features, 4 heads, 3 encoder layers and 4 decoder layers.

| Stage | Operation | Output shape |
|---|---|---|
| Input | scaled values | `[N, 168, 7]` |
| Embedding | 28 segments of 6 hours, linear layer, a learned position for each variable and segment, layer normalization | `[N, 7, 28, 256]` |
| Encoder layer 1 | two-stage attention | `[N, 7, 28, 256]` |
| Encoder layer 2 | two segments merged to one, two-stage attention | `[N, 7, 14, 256]` |
| Encoder layer 3 | the same | `[N, 7, 7, 256]` |
| Decoder input | learned vectors for 4 future segments | `[N, 7, 4, 256]` |
| Decoder layers | two-stage attention, attention to one scale, linear layer to 6 hours; the first layer reads the embedding, the others one encoder layer each | `[N, 7, 4, 6]` each |
| Output | sum of the four forecasts | `[N, 24, 7]` |

**Two-stage attention** with segments `S`, variables `C` and `c = 10` routers:

- Stage 1: attention over the `S` segments of each variable, feed-forward network with 512 units.
- Stage 2: the routers of a segment attend to its `C` variables, then the variables attend to the
  result; feed-forward network.
- Layer normalization stands behind each of the four sums.

The weights of a layer serve all variables and segments. Only the positions and the routers belong
to certain ones.

**Larger data** (electricity, traffic) use 64 features and 2 heads. The length of the segments is 6,
12 or 24 steps: short for short horizons, long for long ones, and 24 fits the days in hourly data.

## Features

- **Input and output:** several variables to the same variables. Window, horizon and number of
  variables are fixed.
- **Any length:** if the window is no multiple of the segment, its first value is repeated in front;
  surplus future steps are cut off.
- **Center:** with `center` the mean of the window is added to the forecast. This is an option of
  the code.
- **Calendar:** the paper tried it as an addition to the segments. It brought nothing (0.308 against
  0.305), and the code does not have it.
- **Other data:** the repository shows how to train it on air quality data with 13 columns.
- **Checkpoints:** none from the authors. The Time-Series-Library also uses the encoder to fill
  gaps, find anomalies and classify.

## Compute and data

- **Data:** ETTh1, ETTm1, weather (12 variables), electricity (321 customers), flu cases and traffic
  (862 sensors).
- **Training:** squared error, Adam with 32 windows per batch, at most 20 epochs with early
  stopping, one Quadro RTX 8000 with 48 GB, average of five runs. Rate, window and length of the
  segments were searched. The scripts for ETTh1 use 1e-4 for short and 1e-5 for long horizons,
  halved every second epoch.
- **ETTh1**, squared error for 24, 48, 168, 336 and 720 hours: 0.305, 0.352, 0.410, 0.440 and 0.519;
  FEDformer 0.318, 0.342, 0.412, 0.456 and 0.521, MTGNN 0.336 to 0.916.
- **All results counted:** first of 9 models in 36 of 58 columns, first or second in 51. On flu
  cases, the smallest set, FEDformer is better, and mostly Autoformer, too.
- **DLinear**, which came out at the same time: on a par on ETTh1, worse on weather, better on
  electricity, traffic and long horizons of ETTm1 (672 steps: 0.416 against 0.569).
- **What helps** (ETTh1, 24 and 720 hours): plain Transformer 0.620 and 1.241, with segments 0.373
  and 1.086, with two-stage attention 0.322 and 0.636, with scales 0.305 and 0.519. Without routers
  0.311 and 0.540.
- **Memory and time:** the lowest of five Transformers for windows of ETTh1 up to 5,760 hours. 300
  variables fit on a card with 11 GB.
- **Tests by others** with a window of 96 steps, average of four horizons (iTransformer paper):
  electricity 0.244, traffic 0.550, weather 0.259, ETTh1 0.529. PatchTST has 0.205, 0.481, 0.259 and
  0.469.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Attention without routers | 2022 | direct attention between all variables, cost grows with the square | — |
| STformer | 2021 | all values of all variables in one long sequence; runs out of memory with hundreds of variables | — |
| PatchTST | 2022 | segments, too, but no exchange between variables | [PatchTST](patchtst.md) |
| iTransformer | 2023 | only attention between variables, the whole past as one token | [iTransformer](itransformer.md) |
| SOFTS | 2024 | one computed core in place of the learned routers | [SOFTS](softs.md) |
| STAR in Crossformer | 2024 | both kinds of attention replaced by the core of SOFTS | [SOFTS](softs.md) |

## Lineage

- **Predecessors:** the [Transformer](transformer.md); [Vision Transformer](vision-transformer.md)
  for the segments and [Swin Transformer](swin-transformer.md) for the merging; [LSTNet](lstnet.md)
  and graph networks such as MTGNN for relations between variables; [Informer](informer.md) for data
  and tests.
- **Compared with:** [LSTNet](lstnet.md), MTGNN, [Informer](informer.md),
  [Autoformer](autoformer.md), [Pyraformer](pyraformer.md), [FEDformer](fedformer.md), STformer,
  [DLinear](dlinear.md) and an LSTM with attention.
- **Successors:** [iTransformer](itransformer.md) and [SOFTS](softs.md) go on with exchange between
  the variables.
- **Not to be confused** with CrossFormer (2021), a Transformer for images.

## Strengths and weaknesses

### Strengths

- Models relations along time and between variables separately, with attention for each.
- Cost linear in the number of variables, and little memory for long windows.
- Good where variables depend on each other at the same time: on road traffic (PEMS03) it has the
  second smallest absolute error after TimeMixer in the test of the TimeMixer authors.

### Weaknesses

- Worse than simpler models in later tests with a window of 96 steps. The authors of iTransformer
  suspect that segments of different variables that do not fit in time add noise.
- Overfits on small data: in our runs the third to sixth epoch was the best.
- Large for its task: 11 million weights for 7 variables.
- Positions belong to certain variables, so their number cannot change.
- Every variable is linked with every other. The authors see this as a source of noise if there are
  many variables of which only a few belong together.
- The simple DLinear beats it on three of the six data sets of the paper.
- No use of calendar data.

## SiNND

```sinnd
import std.nn

layer FeedForward(x: [B, T, D]; hidden: int) -> (y: [B, T, D]) {
    """Two linear layers with a residual, normalized behind it."""
    y = LayerNorm(x + MLP(x; hidden))
}

layer TwoStageAttention(x: [N, C, S, D]; heads: int, hidden: int, routers: int) -> (y: [N, C, S, D]) {
    """
    First every variable attends over its own segments. Then the variables of one segment exchange information: a few
    learned routers collect it from all variables, and every variable reads it from the routers (section 3.2).
    """
    param router: [S, routers, D]
    h = Rearrange(x, [N, C, S, D], [(N, C), S, D])
    h = LayerNorm(h + MultiHeadAttention(h; heads))
    h = Rearrange(FeedForward(h; hidden), [(N, C), S, D], [(N, S), C, D])
    collector = Rearrange(Expand(router, [N, S, routers, D]), [N, S, routers, D], [(N, S), routers, D])
    message = MultiHeadAttention(collector, h; heads)
    h = LayerNorm(h + MultiHeadAttention(h, message; heads))
    y = Rearrange(FeedForward(h; hidden), [(N, S), C, D], [N, C, S, D])
}

layer Merge(x: [N, C, S, D]; count: int) -> (y: [N, C, cdiv(S, count), D]) {
    """Joins `count` neighboring segments to one. If the last group is not full, the last segments are repeated."""
    let M = cdiv(S, count)
    let missing = M * count - S
    if missing > 0 {
        x = Concat(x, x[:, :, S - missing:S], axis=2)
    }
    y = Linear(LayerNorm(Rearrange(x, [N, C, (M, count), D], [N, C, M, (count, D)])); out=D)
}

layer DecoderLayer(x: [N, C, Q, D], memory: [N, C, S, D]; heads: int, hidden: int, routers: int, segment: int)
    -> (y: [N, C, Q, D], forecast: [N, C, Q, segment]) {
    """Two-stage attention over the future segments, then attention to one scale of the encoder. Gives a forecast."""
    h = Rearrange(TwoStageAttention(x; heads, hidden, routers), [N, C, Q, D], [(N, C), Q, D])
    h = LayerNorm(h + MultiHeadAttention(h, Rearrange(memory, [N, C, S, D], [(N, C), S, D]); heads))
    y = Rearrange(FeedForward(h; hidden=D), [(N, C), Q, D], [N, C, Q, D])
    forecast = Linear(y; out=segment)
}

model Crossformer(past: [N, window, features];
                  window: int = 168, horizon: int = 24, features: int = 7, segment: int = 6, dim: int = 256,
                  hidden: int = 512, heads: int = 4, layers: int = 3, merge: int = 2, routers: int = 10,
                  center: bool = false)
    -> (forecast: [N, horizon, features]) {
    """
    Crossformer for the hourly data of a transformer (ETTh1): one week of the past in segments of 6 hours gives the
    next day. Encoder layer `i` works on segments of `6 * 2^i` hours. The decoder reads one scale after the other,
    beginning with the embedded input, and the sum of its forecasts is the result. With `center` the mean of the window
    is added.
    """
    let S = cdiv(window, segment)
    let Q = cdiv(horizon, segment)
    let missing = S * segment - window
    param position: [features, S, dim]
    param future: [features, Q, dim]
    x = past
    if missing > 0 {
        x = Concat(Expand(x[:, 0:1], [N, missing, features]), x, axis=1)
    }
    segments = Rearrange(x, [N, (S, segment), features], [N, features, S, segment])
    h = LayerNorm(Linear(segments; out=dim) .+ position)
    (y, total) = DecoderLayer(Expand(future, [N, features, Q, dim]), h; heads, hidden, routers, segment)
    for i in 0:layers {
        if i > 0 {
            h = Merge(h; count=merge)
        }
        h = TwoStageAttention(h; heads, hidden, routers)
        (y, more) = DecoderLayer(y, h; heads, hidden, routers, segment)
        total = total + more
    }
    forecast = Rearrange(total, [N, features, Q, segment], [N, (Q, segment), features])[:, 0:horizon]
    if center {
        forecast = forecast .+ Mean(past; axes=1, keepdims=true)
    }
}
```

- **Fidelity:** faithful to the authors' code. We trained a transcription with the settings of their
  script. ETTh1, 24 hours, three random starts: squared error 0.299, 0.295 and 0.309, absolute error
  0.355, 0.353 and 0.364 (paper: 0.305 and 0.367). The exports give the same numbers.
- **Export against transcription:** within 1e-6 for random weights, for the size of the script, for
  a window and a horizon that are no multiples of the segment, for merging by three, and for two
  layers.
- **Merging:** if the number of segments does not divide evenly, the last ones are repeated, as in
  the code.
- **Paper and code differ:** the code normalizes the joined segments before they are merged, which
  the paper does not show. The feed-forward network behind the attention to the encoder has as many
  units as features.
- **Left out:** dropout.
- **Std ops:** `LayerNorm`, `MLP`, `Rearrange`, `MultiHeadAttention`, `Expand`, `Concat`, `Linear`,
  `Mean`.
- **Local layers:** `FeedForward`, `TwoStageAttention`, `Merge` and `DecoderLayer`.
- **ONNX:** exports with `sinnd-onnx`: 543 nodes and 11,301,656 parameters, as many as in the code.

## References

- **Paper:** Yunhao Zhang, Junchi Yan, "Crossformer: Transformer Utilizing Cross-Dimension
  Dependency for Multivariate Time Series Forecasting", ICLR 2023,
  <https://openreview.net/forum?id=vSVLM2j9eie>
- **Code:** <https://github.com/Thinklab-SJTU/Crossformer>
- **Reference implementation:** Time-Series-Library,
  <https://github.com/thuml/Time-Series-Library/blob/main/models/Crossformer.py>
- **Further reading:** test with a window of 96 steps: Yong Liu et al., "iTransformer: Inverted
  Transformers Are Effective for Time Series Forecasting", <https://arxiv.org/abs/2310.06625>
