---
name: TimeMixer
aliases: [Decomposable Multiscale Mixing]
authors: [Shiyu Wang, Haixu Wu, Xiaoming Shi, Tengge Hu, Huakun Luo, et al.]
organization: [Ant Group, Tsinghua University]
published: 2024-05-23
venue: ICLR 2024
field: time-series
tags: [forecasting, multivariate, mlp, multi-resolution, decomposition, mixing, long-horizon, short-horizon]
parameters:
  TimeMixer (ETTh1, 96 steps ahead): 75.4K
  TimeMixer (electricity, 96 steps ahead): 77.9K
  TimeMixer for 358 road sensors (12 steps ahead): 634K
compute:
  TimeMixer (7 variables): 10.8 MMACs @ 96 back, 96 ahead
  TimeMixer (321 customers): 495 MMACs @ 96 back, 96 ahead
license: Apache-2.0
sinnd: faithful
---

# TimeMixer

TimeMixer forecasts a series from several versions of its past, each half as fine as the one before.
It splits each into season and trend, passes seasons from fine to coarse and trends from coarse to
fine, and adds up one forecast per scale. It consists of linear layers alone and is very small.

## Purpose and applications

Traffic by the hour shows the rush hours, traffic by the day shows weekends and holidays. A series
looks different at each resolution. Models that work with one resolution have to pull these patterns
apart themselves.

TimeMixer offers them side by side. The authors tested it with long horizons (energy, traffic,
weather, solar power) and short ones (road sensors every 5 minutes, the 100,000 series of the M4
competition) and report the best results in all of them.

## Key innovations

- **Several scales**: average pooling halves the past again and again, here to steps of 1, 2, 4 and
  8 hours.
- **Seasons from fine to coarse**: long periods are made of short ones, as a week is made of seven
  days. So the fine scale informs the coarse one.
- **Trends from coarse to fine**: the coarse scale shows the overall course with less noise. So it
  guides the fine one.
- **One forecast per scale**: a linear layer for each scale writes the whole future, and the sum is
  the result. Fine scales add details, coarse ones the course.
- **Only linear layers and GELU**, most of them over time.

## Architecture

Reference variant: ETTh1, 7 variables, 96 hours back, 96 hours ahead, 4 scales, 16 features, 2
layers. Each variable passes through the network alone.

| Stage | Operation | Output shape |
|---|---|---|
| Input | scaled values and 4 calendar numbers per hour | `[N, 96, 7]`, `[N, 96, 4]` |
| Scales | average pooling by 2, three times | 96, 48, 24 and 12 steps |
| Normalization | per window, scale and variable, with a learned scale and shift | the same |
| Embedding | convolution over 3 steps, plus calendar | `[N · 7, L, 16]` for each length `L` |
| Mixing layer, twice | season and trend by a moving average over 25 steps; both passed on between the scales; sum, two layers with 32 units, residual | the same |
| Forecast | for each scale a linear layer over time, then one from 16 features to 1 that all share | `[N, 96, 7]` each |
| Output | sum of the four, scaled back | `[N, 96, 7]` |

From one scale to the next lead two linear layers over time with GELU, for example from 96 to 48
steps for seasons and from 48 to 96 for trends. The result is added to the season or trend of that
scale.

**Version for road sensors and solar power** (`TimeMixerJoint`): all variables of a step share 128
features. Season and trend of the input part ways before the embedding: the season runs through 5
mixing layers, the trend through two linear layers per scale. There are 2 scales, no calendar and no
normalization.

## Features

- **Input and output:** one or many variables. Window, horizon and scales are fixed.
- **Parts can be read:** each scale has its own forecast.
- **Other tasks:** the released code also fills gaps, finds anomalies and classifies, with the same
  mixing layers.
- **Options:** season and trend from a Fourier transform; the calendar of the future as an extra
  input.
- **Checkpoints:** none from the authors. The model is part of the Time-Series-Library,
  NeuralForecast and PyPOTS.

## Compute and data

- **Data:** ETT (4 sets), weather, solar power, electricity, traffic; PEMS (4 sets, 5 minutes); M4.
- **Training:** squared error (SMAPE for M4), Adam with a rate of 0.01 for most sets that rises and
  falls once, 128 windows per batch, 10 epochs for ETT. One A100 with 80 GB, average of three runs.
- **ETTh1**, squared error for 96, 192, 336 and 720 hours: 0.375, 0.429, 0.484 and 0.498; DLinear
  0.397 to 0.513, PatchTST 0.460 to 0.544 with the same settings.
- **Averages** over four horizons: weather 0.240 (PatchTST 0.265), solar power 0.216 (0.287),
  traffic 0.484 (0.529).
- **PEMS03**, 12 steps ahead, absolute error: 14.63, Crossformer 15.64, SCINet 15.97. **M4** (OWA):
  0.840, TimesNet 0.851, N-BEATS 0.855 without its ensemble.
- **Which direction:** all other combinations of directions for seasons and trends raise the error
  (ETTm1: 0.392 to 0.412 in place of 0.390).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Joint variables | 2024 | all variables share the features, no normalization (`TimeMixerJoint` in the block) | — |
| Fourier split | 2024 | season from the strongest frequencies; slightly better in the authors' test | — |
| Autoformer | 2021 | the same split into season and trend, one scale, Transformer | [Autoformer](autoformer.md) |
| Pyraformer | 2021 | attention between finer and coarser steps | [Pyraformer](pyraformer.md) |
| N-HiTS | 2022 | blocks with different resolutions, one after the other | [N-BEATS](n-beats.md) |

## Lineage

- **Predecessors:** [Autoformer](autoformer.md) for the split by a moving average;
  [DLinear](dlinear.md) for linear layers over time; [SCINet](scinet.md),
  [Pyraformer](pyraformer.md) and N-HiTS (in [N-BEATS](n-beats.md)) for several resolutions;
  [TimesNet](timesnet.md), partly by the same authors.
- **Compared with:** [PatchTST](patchtst.md), [TimesNet](timesnet.md),
  [Crossformer](crossformer.md), [SCINet](scinet.md), [DLinear](dlinear.md),
  [FEDformer](fedformer.md), [Informer](informer.md), [N-BEATS](n-beats.md).
- **Successors:** TimeMixer++ (2024) by partly the same authors, one model for forecasts, gaps,
  anomalies and classes.

## Strengths and weaknesses

### Strengths

- Good at long and short horizons.
- Few weights, little memory, fast even with a past of 3,072 steps.
- The forecast of each scale can be looked at.

### Weaknesses

- In our runs the result depends strongly on the random start, and the second or third epoch was the
  best.
- Two different networks hide behind one name, for few and for many variables.
- On traffic with 862 sensors, iTransformer reports a smaller error (0.428 against 0.484). In this
  version no sensor sees another.
- The window must be divisible by 2 for each scale; window and horizon are fixed.

## SiNND

```sinnd
import std.nn

layer TimeMLP(x: [B, D, L]; out: int) -> (y: [B, D, out]) {
    """Two linear layers over time that lead from one scale to the next."""
    y = Linear(GELU(Linear(x; out)); out)
}

layer PastMixing(x: [B, L, D]; lengths: (int...), hidden: int, average: int, joint: bool = false) -> (y: [B, L, D]) {
    """
    Past-Decomposable-Mixing (section 3.2). `x` holds all scales one behind the other, the finest first. Each scale is
    split into season and trend. Seasons are passed on from fine to coarse, trends from coarse to fine.
    """
    let scales = len(lengths)
    let blend = MLP(; hidden)
    parts = Split(x, lengths; axis=1)
    trends = for part in parts {
        (_, trend) = SeriesDecomposition(part; window=average)
        yield trend
    }
    seasons = for i in 0:scales {
        yield parts[i] - trends[i]
    }
    if joint {
        seasons = for season in seasons {
            yield blend(season)
        }
        trends = for trend in trends {
            yield blend(trend)
        }
    }
    fine = seasons[0]'
    down = for i in 0:scales {
        if i > 0 {
            fine = seasons[i]' + TimeMLP(fine; out=lengths[i])
        }
        yield fine
    }
    coarse = trends[scales - 1]'
    up = for i in 0:scales {
        if i > 0 {
            coarse = trends[scales - 1 - i]' + TimeMLP(coarse; out=lengths[scales - 1 - i])
        }
        yield coarse
    }
    mixed = for i in 0:scales {
        yield (down[i] + up[scales - 1 - i])'
    }
    y = Concat(mixed..., axis=1)
    if !joint {
        y = x + blend(y)
    }
}

layer Neighbors(x: [B, L, C]) -> (y: [B, C, L + 2]) {
    """Adds the last step in front of the first one and the first behind the last, for a convolution over 3 steps."""
    y = Pad(x'; pads=(0, 0, 1, 0, 0, 1), mode=:wrap)
}

model TimeMixer(past: [N, window, features], past_time: [N, window, marks];
                window: int = 96, horizon: int = 96, features: int = 7, marks: int = 4, scales: int = 4, dim: int = 16,
                hidden: int = 32, layers: int = 2, average: int = 25)
    -> (forecast: [N, horizon, features]) {
    """
    TimeMixer for the hourly data of a transformer (ETTh1), four days ahead: the past in steps of 1, 2, 4 and 8 hours.
    Every scale gives a forecast, and their sum is the result. Every variable is forecast on its own.
    """
    let lengths = for i in 0:scales {
        yield window ÷ 2^i
    }
    let values = Conv(; out=dim, kernel=3, use_bias=false)
    let calendar = Linear(; out=dim, use_bias=false)
    let project = Linear(; out=1)
    param gain: [scales, features]
    param shift: [scales, features]
    x = past
    parts = for i in 0:scales {
        if i > 0 {
            x = AvgPool(x'; kernel=2)'
        }
        (z, _, _) = SeriesNorm(x)
        single = Rearrange(z .* gain[i] .+ shift[i], [N, L, features], [(N, features), L, 1])
        h = Rearrange(values(Neighbors(single)), [(N, features), dim, L], [N, features, L, dim])
        h = h .+ Unsqueeze(calendar(past_time[:, 0:2^i:end]); axis=1)
        yield Rearrange(h, [N, features, L, dim], [(N, features), L, dim])
    }
    h = Concat(parts..., axis=1)
    for _ in 0:layers {
        h = PastMixing(h; lengths, hidden, average)
    }
    forecasts = for part in Split(h, lengths; axis=1) {
        yield project(Linear(part'; out=horizon)')
    }
    y = Sum(Concat(forecasts..., axis=2); axes=2)
    y = Rearrange(y, [(N, features), horizon], [N, horizon, features])
    (_, mean, std) = SeriesNorm(past)
    forecast = (y .- shift[0]) ./ (gain[0] .+ 1e-10) .* std .+ mean
}

model TimeMixerJoint(past: [N, window, features];
                     window: int = 96, horizon: int = 12, features: int = 358, scales: int = 2, dim: int = 128,
                     hidden: int = 256, layers: int = 5, average: int = 25)
    -> (forecast: [N, horizon, features]) {
    """
    The version for traffic and solar power, here for 358 road sensors (PEMS03) and the next hour: all sensors share
    the features of a step. Only the seasons run through the mixing layers, the trends get linear layers of their own.
    There is no calendar and no scaling of single windows.
    """
    let lengths = for i in 0:scales {
        yield window ÷ 2^i
    }
    let values = Conv(; out=dim, kernel=3, use_bias=false)
    let project = Linear(; out=features)
    x = past
    levels = for i in 0:scales {
        if i > 0 {
            x = AvgPool(x'; kernel=2)'
        }
        yield x
    }
    trends = for level in levels {
        (_, trend) = SeriesDecomposition(level; window=average)
        yield trend
    }
    parts = for i in 0:scales {
        yield values(Neighbors(levels[i] - trends[i]))'
    }
    h = Concat(parts..., axis=1)
    for _ in 0:layers {
        h = PastMixing(h; lengths, hidden, average, joint=true)
    }
    parts = Split(h, lengths; axis=1)
    forecast = zeros([N, horizon, features])
    for i in 0:scales {
        season = project(Linear(parts[i]'; out=horizon)')
        forecast = forecast + season + Linear(Linear(trends[i]'; out=lengths[i]); out=horizon)'
    }
}
```

- **Fidelity:** faithful to the authors' code but for the calendar (next point). We trained a
  transcription with the settings of their script. ETTh1, 96 hours, three random starts: 0.389,
  0.387 and 0.395 (paper: 0.375). The export gives the same numbers.
- **Calendar of the wrong window:** the released code repeats the calendar numbers in another order
  than the series of the variables. In a batch most series get the calendar of another window. A
  network trained this way learns to ignore the calendar: without it our three models have 0.388,
  0.387 and 0.395. The block gives each window its own calendar, which changes the results of these
  models by less than 0.001. If the calendar is right in training, too, the model overfits and gets
  worse: 0.433, 0.390 and 0.401.
- **Export against transcription:** within 6e-6 for random weights whose results reach 24, for both
  models, 2 to 4 scales and other sizes.
- **Joint version:** a layer that is created in the code but never used is left out (330,000 of
  965,000 weights for PEMS03, together with the unused scale and shift).
- **Left out:** dropout, the Fourier split, pooling by convolution or maximum, the calendar of the
  future and the other tasks.
- **Std ops:** `Linear`, `GELU`, `MLP`, `Split`, `SeriesDecomposition`, `Concat`, `Pad`, `Conv`,
  `AvgPool`, `SeriesNorm`, `Rearrange`, `Unsqueeze`, `Sum`, `zeros`.
- **Local layers:** `TimeMLP` (two layers over time), `PastMixing` (Past-Decomposable-Mixing) and
  `Neighbors` (padding for a closed ring of steps).
- **ONNX:** exports with `sinnd-onnx`: `TimeMixer` with 366 nodes and 75,433 parameters, as many as
  in the code, `TimeMixerJoint` with 333 nodes and 633,542.

## References

- **Paper:** Shiyu Wang, Haixu Wu, Xiaoming Shi, Tengge Hu, Huakun Luo, Lintao Ma, James Y. Zhang,
  Jun Zhou, "TimeMixer: Decomposable Multiscale Mixing for Time Series Forecasting", ICLR 2024,
  <https://arxiv.org/abs/2405.14616>
- **Code:** <https://github.com/kwuking/TimeMixer>
- **Reference implementation:** Time-Series-Library,
  <https://github.com/thuml/Time-Series-Library/blob/main/models/TimeMixer.py>
- **Further reading:** Shiyu Wang et al., "TimeMixer++: A General Time Series Pattern Machine for
  Universal Predictive Analysis", <https://arxiv.org/abs/2410.16032>
