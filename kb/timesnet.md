---
name: TimesNet
authors: [Haixu Wu, Tengge Hu, Yong Liu, Hang Zhou, Jianmin Wang, et al.]
organization: [Tsinghua University]
published: 2022-10-05
venue: ICLR 2023
field: time-series
tags: [forecasting, imputation, classification, anomaly-detection, multivariate, cnn, inception, fft, periodicity]
parameters:
  Forecast (ETTh1, 96 hours ahead): 605K
  Imputation (ETTh1): 587K
  Anomaly detection (PSM): 4.69M
  Classification (EthanolConcentration): 699K
  Forecast (M4, monthly): 1.17M
license: MIT
sinnd: faithful
---

# TimesNet

TimesNet turns a time series into images. It finds the strongest periods, writes the series in rows
of that length and runs convolutions for images over them. One backbone serves forecasts, gaps,
anomalies and classes.

## Purpose and applications

A value in a series depends on the hours before it and on the same hour of the days before. In a row
of numbers these two neighborhoods lie far apart. If the series is written like a calendar, one day
per row, both lie next to each other: the hours to the left and right, the days above and below.

A two-dimensional convolution then sees both at once, and the well studied networks for images can
be used.

The authors call TimesNet a foundation model, meaning one architecture for many tasks: long and
short forecasts, filling gaps, classes of whole series and the search for anomalies. Each task and
data set still has its own training.

## Key innovations

- **From one to two dimensions**: a series with several periods becomes several images, one for each
  period.
- **Periods from the data**: the Fourier transform shows the strongest frequencies. They are chosen
  again in every block, from its own input.
- **Convolutions for images**: an inception block averages filters of 1x1 to 11x11 steps. All
  periods share the same weights, so the size does not depend on their number.
- **Weights by strength**: the images are folded back and added, weighted by a softmax over the
  strength of their frequencies.
- **Open to other networks**: with ResNeXt or ConvNeXt blocks in place of inception it finds
  anomalies still better.

## Architecture

Reference variant: ETTh1, 7 variables, a window of 96 hours, 96 hours ahead, 16 channels, 2 blocks,
5 periods.

| Stage | Operation | Output shape |
|---|---|---|
| Input | the window without its mean and spread, 4 calendar numbers per hour | `[N, 96, 7]`, `[N, 96, 4]` |
| Embedding | convolution over 3 steps, plus calendar, plus position waves | `[N, 96, 16]` |
| Extension | linear layer over time to past and future | `[N, 192, 16]` |
| TimesBlock, twice | 5 periods, images, two inception blocks (16 to 32 to 16 channels) with GELU, sum, residual; layer normalization | `[N, 192, 16]` |
| Output | linear layer, last 96 steps, mean and spread put back | `[N, 96, 7]` |

**TimesBlock** for `T` steps:

1. Strength of each frequency: size of the Fourier coefficients, averaged over the channels, and for
   the choice also over the batch.
2. The `k` strongest frequencies `f` give the periods `p = ⌊T / f⌋`.
3. For each period the series is filled up with zeros and written in rows of `p` steps.
4. Both inception blocks run over the image. Then it is unrolled and cut to `T` steps.
5. The results are added with the softmax of the strengths in the sample as weights.

## Features

- **Tasks:** they differ only in the last layer and the preparation. Gaps are left out of mean and
  spread; anomalies are steps that are rebuilt badly.
- **Settings:** `k` is 5 for forecasts and 3 for the other tasks. The number of channels grows with
  that of the variables, from 16 to 512.
- **Any length:** apart from the extension and the head for classes no weight depends on the length.
- **Checkpoints:** none; scripts for all tasks.

## Compute and data

- **Data:** ETT, electricity, traffic, weather, exchange rates and flu cases for long forecasts, M4
  for short ones, 10 sets of the UEA archive for classes, and SMD, MSL, SMAP, SWaT and PSM for
  anomalies.
- **Training:** Adam, 10 epochs with 32 windows per batch and a rate of 1e-4 for long forecasts, 30
  epochs for classes. One Titan RTX with 24 GB; three runs each.
- **ETTh1**, squared error for 96, 192, 336 and 720 hours: 0.384, 0.436, 0.491 and 0.521. DLinear
  has 0.386 to 0.519, FEDformer 0.376 to 0.506.
- **ETTm1**, average of four horizons: 0.400, DLinear 0.403, FEDformer 0.448.
- **M4:** 0.851 (OWA), N-BEATS 0.855, N-HiTS 0.861.
- **Gaps in ETTh1**, average of four shares: 0.078, next best 0.094.
- **Classes:** 73.6% on average, Rocket 72.5%.
- **Anomalies:** F1 of 85.49% on average, 86.34% with ResNeXt blocks. FEDformer has 84.97%.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| ResNeXt, Swin or ConvNeXt blocks | 2022 | other networks for images in place of inception | [ResNeXt](resnext.md) |
| Weights per period | 2022 | no sharing; hardly better, and larger | — |
| Autoformer | 2021 | finds periods in the autocorrelation and adds up shifted copies | [Autoformer](autoformer.md) |
| SCINet | 2021 | splits the series into even and odd steps | [SCINet](scinet.md) |

## Lineage

- **Predecessors:** [Autoformer](autoformer.md) by the same group for the use of periods and the
  weights by strength; [Inception](inception.md) for the block; the Non-stationary Transformer for
  removing mean and spread.
- **Compared with:** [FEDformer](fedformer.md), [Autoformer](autoformer.md),
  [Pyraformer](pyraformer.md), [Informer](informer.md), [DLinear](dlinear.md), [N-BEATS](n-beats.md)
  and, for anomalies, the [Anomaly Transformer](anomaly-transformer.md).

## Strengths and weaknesses

### Strengths

- One architecture for five tasks, best on average in each at its time.
- Small: 605K weights for ETT, against more than 10 million in Informer, Autoformer and FEDformer.
- Finds the periods by itself.
- Memory grows slowly with the length: 2.4 GB for 3,072 steps, where FEDformer did not fit into 24
  GB.

### Weaknesses

- The periods are chosen for the whole batch. The result for one series thus depends on the others
  next to it.
- Slow for its size: every period needs a pass through all convolutions.
- For long forecasts hardly better than DLinear, which has one or two linear layers.
- Periods are whole steps, and several frequencies may give the same one.
- A series without a period gains little from the images.

## SiNND

```sinnd
import std.nn

layer DataEmbedding(x: [N, T, C], time = nothing; dim: int) -> (y: [N, T, dim]) {
    """
    Values, position and, if given, the calendar as one vector per step. The convolution also sees the steps before
    and after; the first and the last step are neighbors.
    """
    h = Conv(Pad(x'; pads=(0, 0, 1, 0, 0, 1), mode=:wrap); out=dim, kernel=3, use_bias=false)'
    y = h .+ SinusoidalPositions(arange(T); dim)
    if !isnothing(time) {
        y = y + Linear(time; out=dim, use_bias=false)
    }
}

layer Tiles(x: [N, C, L], period: [], length: []; reach: int) -> (tiles: [N, C, L, 2reach + 1, 2reach + 1]) {
    """
    Folds the series into rows of `period` steps, so that a column holds the same phase of all periods (equation 3),
    and gives for every step the square around it. Only the first `length` steps are part of the image; around it are
    zeros.
    """
    let side = 2reach + 1
    step = Reshape(arange(L), [L, 1, 1])
    across = arange(side) .- reach
    phase = Mod(step, period) .+ across
    place = step .+ Unsqueeze(across; axis=1) .* period .+ across
    inside = (phase .>= 0) .& (phase .< period) .& (place .>= 0) .& (place .< length)
    tiles = Gather(Pad(x; pads=(0, 0, 0, 0, 0, 1)), Where(inside, place, L); axis=2)
}

layer Inception(tiles: [N, C, L, S, S]; out: int, kernels: int) -> (y: [N, out, L]) {
    """The mean of convolutions over 1x1, 3x3, 5x5 steps and so on. With one tile per step the stride is the kernel."""
    parts = for i in 0:kernels {
        let edge = S ÷ 2 - i
        image = Rearrange(tiles[:, :, :, edge:S - edge, edge:S - edge], [N, C, L, a, b], [N, C, (L, a), b])
        yield Conv(image; out, kernel=2i + 1, stride=2i + 1)
    }
    y = Mean(Stack(parts..., axis=0); axes=0)[:, :, :, 0]
}

layer Folded(x: [N, T, D], period: []; hidden: int, kernels: int) -> (y: [N, T, D]) {
    """Two inception blocks over the image of one period. Zeros fill its last row."""
    let longest = T + T ÷ 2
    length = FloorDiv(T - 1 .+ period, period) .* period
    h = Pad(x'; pads=(0, 0, 0, 0, 0, longest - T))
    h = GELU(Inception(Tiles(h, period, length; reach=kernels - 1); out=hidden, kernels))
    h = Inception(Tiles(h, period, length; reach=kernels - 1); out=D, kernels)
    y = h[:, :, 0:T]'
}

layer TimesBlock(x: [N, T, D]; periods: int, hidden: int, kernels: int) -> (y: [N, T, D]) {
    """
    Finds the strongest frequencies of the batch (equation 1), works on one image per period with the same weights
    and adds the results, weighted by the strength of the frequency in the sample (equations 4 to 6).
    """
    let network = Folded(; hidden, kernels)
    (re, im) = RFFT(x; axis=1)
    strength = Mean(sqrt(re.^2 + im.^2); axes=2)
    (_, best) = TopK(Concat(zeros([1]), Mean(strength; axes=0)[1:end], axis=0); k=periods)
    period = FloorDiv(T, best)
    share = Softmax(Gather(strength, best; axis=1))
    y = x
    for i in 0:periods {
        y = y + network(x, period[i]) .* Reshape(share[:, i], [N, 1, 1])
    }
}

layer Backbone(x: [N, T, D]; layers: int, periods: int, hidden: int, kernels: int) -> (y: [N, T, D]) {
    """Blocks with one layer normalization for all of them."""
    let norm = LayerNorm(; eps=1e-5)
    y = x
    for _ in 0:layers {
        y = norm(TimesBlock(y; periods, hidden, kernels))
    }
}

model TimesNet(past: [N, window, features], time: [N, window, marks];
               window: int = 96, horizon: int = 96, features: int = 7, marks: int = 4, dim: int = 16, hidden: int = 32,
               layers: int = 2, periods: int = 5, kernels: int = 6)
    -> (forecast: [N, horizon, features]) {
    """
    TimesNet for the hourly data of a transformer (ETTh1), four days ahead. A linear layer over time first extends the
    window to the future.
    """
    (x, mean, std) = SeriesNorm(past)
    h = Linear(DataEmbedding(x, time; dim)'; out=window + horizon)'
    h = Backbone(h; layers, periods, hidden, kernels)
    forecast = Linear(h; out=features)[:, window:end] .* std .+ mean
}

model TimesNetImputation(values: [N, window, features], known: [N, window, features], time: [N, window, marks];
                         window: int = 96, features: int = 7, marks: int = 4, dim: int = 16, hidden: int = 32,
                         layers: int = 2, periods: int = 3, kernels: int = 6)
    -> (filled: [N, window, features]) {
    """Fills gaps. `known` is 1 for a known value and 0 for a gap, where `values` must be 0."""
    count = Sum(known; axes=1, keepdims=true)
    mean = Sum(values; axes=1, keepdims=true) ./ count
    x = (values .- mean) .* known
    std = sqrt(Sum(x.^2; axes=1, keepdims=true) ./ count .+ 1e-5)
    h = Backbone(DataEmbedding(x ./ std, time; dim); layers, periods, hidden, kernels)
    filled = Linear(h; out=features) .* std .+ mean
}

model TimesNetAnomaly(x: [N, window, features];
                      window: int = 100, features: int = 25, dim: int = 64, hidden: int = 64, layers: int = 2,
                      periods: int = 3, kernels: int = 6)
    -> (score: [N, window], rebuilt: [N, window, features]) {
    """Rebuilds windows of normal operation (server data PSM). Steps with a large error are suspicious."""
    (h, mean, std) = SeriesNorm(x)
    h = Backbone(DataEmbedding(h; dim); layers, periods, hidden, kernels)
    rebuilt = Linear(h; out=features) .* std .+ mean
    score = Mean((x - rebuilt).^2; axes=2)
}

model TimesNetClassifier(x: [N, window, features], valid: [N, window];
                         window: int = 1751, features: int = 3, classes: int = 4, dim: int = 16, hidden: int = 32,
                         layers: int = 2, periods: int = 3, kernels: int = 6)
    -> (logits: [N, classes]) {
    """The class of a whole series (spectra of spirits, EthanolConcentration). `valid` is 0 for steps behind its end."""
    h = Backbone(DataEmbedding(x; dim); layers, periods, hidden, kernels)
    h = GELU(h) .* Unsqueeze(valid; axis=2)
    logits = Linear(Rearrange(h, [N, T, D], [N, (T, D)]); out=classes)
}
```

- **Fidelity:** faithful to the authors' library, with periods that depend on the data. We trained a
  transcription with the settings of the script for ETTh1. 96 hours, three random starts: squared
  error 0.395, 0.417 and 0.434 (paper: 0.384); 336 hours: 0.496 (0.491). The results thus depend
  much on the start. The exports give the same numbers on a part of the test data.
- **All four tasks** agree with a transcription for random weights within 3e-5 of the values (2e-6
  for all but the first), for periods between 2 steps and the whole length and other numbers of
  blocks, periods and filters.
- **Images without reshaping:** the size of an image depends on the data, which a fixed graph cannot
  express by reshaping. `Tiles` therefore looks up the 11x11 neighbors of every step in the row of
  numbers, with zeros outside of the image. A convolution whose stride equals its width runs over
  these tiles. Weights and results are those of the original.
- **Paper and code differ:** the paper rounds the period up, the code rounds it down.
- **Batch:** as in the code, the periods are chosen for the whole batch.
- **Left out:** dropout and the tables for the calendar.
- **Std ops:** `Conv`, `Pad`, `SinusoidalPositions`, `arange`, `Linear`, `Reshape`, `Mod`,
  `Unsqueeze`, `Gather`, `Where`, `Rearrange`, `Mean`, `Stack`, `FloorDiv`, `GELU`, `RFFT`, `sqrt`,
  `TopK`, `Concat`, `zeros`, `Softmax`, `LayerNorm`, `SeriesNorm`, `Sum`.
- **Local layers:** `DataEmbedding`, `Tiles`, `Inception`, `Folded`, `TimesBlock` and `Backbone`.
- **ONNX:** all models export with `sinnd-onnx`: `TimesNet` with 1,274 nodes and 605,479 parameters,
  `TimesNetImputation` with 817 and 586,855, `TimesNetAnomaly` with 802 and 4,693,913,
  `TimesNetClassifier` with 807 and 698,548, as many as in the code.

## References

- **Paper:** Haixu Wu, Tengge Hu, Yong Liu, Hang Zhou, Jianmin Wang, Mingsheng Long, "TimesNet:
  Temporal 2D-Variation Modeling for General Time Series Analysis", ICLR 2023,
  <https://arxiv.org/abs/2210.02186>
- **Code:** <https://github.com/thuml/TimesNet>
- **Reference implementation:** Time-Series-Library,
  <https://github.com/thuml/Time-Series-Library/blob/main/models/TimesNet.py>
