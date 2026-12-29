---
name: NeuralProphet
aliases: [Neural Prophet]
authors: [Oskar Triebe, Hansika Hewamalage, Polina Pilyugina, Nikolay Laptev, Christoph Bergmeir, et al.]
organization: [Stanford University, Facebook, Monash University, Skoltech]
published: 2021-11-29
field: time-series
tags: [forecasting, decomposition, interpretable, trend, fourier-seasonality, autoregression, ar-net, quantiles, library]
parameters:
  Hourly load of a hospital (24 lags, 24 steps, 3 quantiles): 3.6K
  Daily data, trend and seasons only: 31
license: MIT
sinnd: faithful
---

# NeuralProphet

NeuralProphet is a forecasting library in the tradition of Facebook Prophet. A forecast is a sum of
parts that can be read one by one: trend, seasons, events, known influences and, new against
Prophet, the effect of the last values.

## Purpose and applications

Whoever plans staff, energy or stock wants to know why a forecast is high: because of growth, the
time of year or a holiday? Prophet became popular because it answers this and needs little
expertise. But it only looks at the calendar. Yesterday's value has no influence, so its forecasts
for the next steps are poor.

NeuralProphet adds the last values, of the series itself and of others. It is written in PyTorch, so
each part can be a small network. It is meant for single series or groups of them with at least a
hundred values, from minutes to months: energy, sales, traffic, environment.

## Key innovations

- **The last values as a further part** (AR-Net): a linear layer from the last `p` values to all `h`
  steps to come. Each weight belongs to one lag and one step and can be read. With hidden layers it
  becomes a network.
- **Other series as a further part** in the same way, such as the temperature for the load.
- **Settings that find themselves**: learning rate, batch size and number of epochs follow from the
  length of the data.
- **Regularization that thins out** lags, bends of the trend and seasons, so that only the important
  ones remain.

## Architecture

Reference variant: hourly load of a hospital, one day back and one day ahead, with three quantiles.
All values are scaled beforehand.

| Part | Computation | Output shape |
|---|---|---|
| Trend | a line with up to 10 bends in the first 80% of the training time | `[N, 48, 3]` |
| Seasons | 3 waves per week and 6 per day, sine and cosine, with learned weights | `[N, 48, 3]` |
| Events | one weight for each of 11 holidays | `[N, 48, 3]` |
| Known influences | one weight each | `[N, 48, 3]` |
| Last values | minus the sum of the parts above, then a linear layer from 24 to 24 · 3 | `[N, 24, 3]` |
| Other series | linear layer from 24 to 24 · 3 | `[N, 24, 3]` |
| Output | sum of all parts; the quantiles are the median plus or minus a distance | `[N, 24, 3]` |

By default only trend and seasons are active. Daily data get 6 waves per year and 3 per week.
Seasons, events and influences can also be multiplied by the trend instead of added.

**Paper and library differ** in one point. In the paper the last values enter as they are. In
versions 0.8 and 1.0 of the library, trend, seasons and events are subtracted from them first, so
that the linear layer only sees what the calendar does not explain.

## Features

- **Input:** a table with time and value; events, countries whose holidays count, influences known
  in advance and other series if wanted.
- **Output:** forecasts and all their parts, with quantiles if wanted.
- **Horizon:** any if only the calendar is used; fixed if the last values are.
- **Gaps** of up to 30 steps are filled by interpolation and moving averages.
- **Several series** can share trend and seasons or have their own.
- **Checkpoints:** none, a model is fitted to each data set in seconds to minutes.

## Compute and data

- **Data of the paper:** 16 public series on energy, environment, economy and human activity, from
  144 values per month to 493,149 per minute.
- **Time:** 20.5 seconds of training and 0.16 seconds for the forecasts on a laptop, Prophet 5.1 and
  2.2 seconds.
- **One step ahead**, scaled error (MASE, 1 is the naive forecast): 0.83 with one lag, 0.69 with 12,
  0.62 with 30. Without lags 8.49, and Prophet 8.54.
- **60 steps ahead:** 3.77 with 120 lags, 3.03 with four hidden layers.
- **Hidden layers** hardly help for one step; they do for 15 steps and more.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Prophet | 2017 | trend, seasons and holidays, fitted with Stan; no last values | — |
| AR-Net | 2019 | the part for the last values alone, for very long lags | — |
| Hidden layers | 2021 | for the last values and other series | — |
| Version 1.0 | 2023 | subtracts the regular parts from the last values; still a release candidate | — |
| N-BEATS | 2019 | also splits into trend and season, but without calendar and in a large network | [N-BEATS](n-beats.md) |

## Lineage

- **Predecessors:** Prophet with its parts; AR-Net; linear autoregression.
- **Related:** [Temporal Fusion Transformer](temporal-fusion-transformer.md), which also explains
  its forecasts, by weights for variables and hours.

## Strengths and weaknesses

### Strengths

- Every part of the forecast can be read, shown and discussed.
- Very few numbers; fits short series.
- Works without knowledge of machine learning.
- Much better than Prophet for the next steps.

### Weaknesses

- Seasons have a fixed shape, and parts do not influence each other, except by a common factor.
- Without lags no better than Prophet, and far worse than the naive forecast for the next step.
- With lags the horizon is fixed.
- Slower to train than Prophet.
- The library is still a release candidate, and versions differ in their results.

## SiNND

```sinnd
import std.nn

layer Trend(time: [N, T]; quantiles: int, bends: int, reach: float) -> (y: [N, T, quantiles]) {
    """
    A line whose slope may change at `bends` points, spread evenly over the first part `reach` of the training time,
    which runs from 0 to 1 (section 2.1.1). After the last bend the line goes on.
    """
    param offset: [quantiles]
    param first: [quantiles, 1]
    param slopes: [quantiles, bends + 1]
    let points = for j in 0:bends {
        yield reach * (j + 1) / (bends + 1)
    }
    past = max(Unsqueeze(time; axis=2) .- const(points), 0.0)
    changes = slopes[:, 1:end] - slopes[:, 0:bends]
    y = offset .+ Unsqueeze(time; axis=2) .* (first + slopes[:, 0:1])[:, 0] + past * changes'
}

layer Season(days: [N, T]; quantiles: int, period: float, order: int) -> (y: [N, T, quantiles]) {
    """Waves that fit into a `period` 1, 2, ... `order` times (section 2.1.2)."""
    param weights: [quantiles, 2order]
    angles = Unsqueeze(days .- floor(days / period) * period; axis=2) .* (arange(order, step=1.0) .+ 1.0) * (6.283185307179586 / period)
    waves = Rearrange(Stack(sin(angles), cos(angles), axis=3), [N, T, K, two], [N, T, (K, two)])
    y = waves * weights'
}

layer Effects(x: [N, T, F]; quantiles: int) -> (y: [N, T, quantiles]) {
    """One number per event or other influence that is known in advance (sections 2.1.5 and 2.1.6)."""
    param weights: [quantiles, F]
    y = x * weights'
}

layer ARNet(lags: [N, P]; horizon: int, quantiles: int, widths: (int...)) -> (y: [N, horizon, quantiles]) {
    """
    From the last values to all steps to come (section 2.1.3). Without hidden layers every weight belongs to one lag and
    one step.
    """
    for width in widths {
        lags = ReLU(Linear(lags; out=width))
    }
    y = Rearrange(Linear(lags; out=horizon * quantiles, use_bias=false), [N, (horizon, quantiles)], [N, horizon, quantiles])
}

layer Ordered(y: [N, H, Q]; lower: int) -> (z: [N, H, Q]) {
    """
    The first number is the median, the next `lower` ones say how far the lower quantiles lie below it, from the lowest
    up, and the others how far the upper ones lie above it. No quantile can cross another.
    """
    median = y[..., 0:1]
    below = zeros([N, H, 1])
    lows = for k in 0:lower {
        below = max(below, y[..., lower - k:lower - k + 1])
        yield median - below
    }
    above = zeros([N, H, 1])
    highs = for k in lower + 1:Q {
        above = max(above, y[..., k:k + 1])
        yield median + above
    }
    turned = for k in 0:lower {
        yield lows[lower - 1 - k]
    }
    z = Concat(median, turned..., highs..., axis=2)
}

model NeuralProphet(past: [N, P], time: [N, P + H], days: [N, P + H], events: [N, P + H, E],
                    known: [N, P + H, F], others: [N, L];
                    P: int = 24, H: int = 24, E: int = 11, F: int = 1, L: int = 24, bends: int = 10, reach: float = 0.8,
                    periods: (float...) = (7.0, 1.0), orders: (int...) = (3, 6), widths: (int...) = (),
                    quantiles: int = 3, lower: int = 1, multiplicative: bool = false, clean: bool = true)
    -> (forecast: [N, H, quantiles], trend: [N, H, quantiles], season: [N, H, quantiles],
        event: [N, H, quantiles], influence: [N, H, quantiles], memory: [N, H, quantiles], lagged: [N, H, quantiles]) {
    """
    All parts of the model (equation 1), here for the hourly load of a hospital. `time` is 0 to 1 in training, `days` counts
    from 1970, `events` are 0 or 1, `known` holds influences known in advance and `others` the last values of series whose future is unknown.
    With `clean`, the past is freed from trend, season and events before it is used, as in version 1.0.
    """
    trend = Trend(time; quantiles, bends, reach)
    season = zeros([N, P + H, quantiles])
    for (period, order) in zip(periods, orders) {
        season = season + Season(days; quantiles, period, order)
    }
    if multiplicative {
        season = season .* trend
    }
    event = Effects(events; quantiles)
    influence = Effects(known; quantiles)
    regular = trend + season + event + influence
    if clean {
        past = past - regular[:, 0:P, 0]
    }
    memory = ARNet(past; horizon=H, quantiles, widths)
    lagged = ARNet(others; horizon=H, quantiles, widths)
    forecast = Ordered(regular[:, P:end] + memory + lagged; lower)
    trend = trend[:, P:end]
    season = season[:, P:end]
    event = event[:, P:end]
    influence = influence[:, P:end]
}
```

- **Fidelity:** faithful to version 1.0.0rc9 of the library. We fitted the library to the hourly
  load of a hospital in San Francisco in 2015, a series of the paper, with holidays, a known
  influence, a second series and three quantiles. The export with the same weights gives the same
  forecasts within 1e-6 of the scaled values, also with hidden layers, multiplied seasons and five
  quantiles. On the last fifth of the year the mean error is 30 for the next hour and 68 a day
  ahead; the value of the day before has 77, at a mean of 1,022.
- **Rounding in the library:** it computes the waves from days since 1970 with 32 bits, which is off
  by up to 0.07 for the shortest ones. The comparison uses exact waves, and so does the block. For
  library weights with the best match, the waves would have to be rounded alike.
- **Version of the paper:** `clean=false`. There each of the other series has a network of its own;
  in the library they share one.
- **Left out:** scaling, filling of gaps, regularization, training, trends with jumps, and parts per
  series.
- **Std ops:** `max`, `Unsqueeze`, `const`, `floor`, `arange`, `Rearrange`, `Stack`, `sin`, `cos`,
  `ReLU`, `Linear`, `zeros`, `Concat`.
- **Local layers:** `Trend`, `Season`, `Effects`, `ARNet` and `Ordered` (quantiles that never
  cross).
- **ONNX:** exports with `sinnd-onnx`: 114 nodes and 3,585 parameters, as in the library.

## References

- **Paper:** Oskar Triebe, Hansika Hewamalage, Polina Pilyugina, Nikolay Laptev, Christoph Bergmeir,
  Ram Rajagopal, "NeuralProphet: Explainable Forecasting at Scale", 2021,
  <https://arxiv.org/abs/2111.15397>
- **Code:** <https://github.com/ourownstory/neural_prophet>
- **Documentation:** <https://neuralprophet.com>
- **Further reading:** Oskar Triebe, Nikolay Laptev, Ram Rajagopal, "AR-Net: A simple
  Auto-Regressive Neural Network for time-series", 2019, <https://arxiv.org/abs/1911.12436>; Sean J.
  Taylor, Benjamin Letham, "Forecasting at Scale", The American Statistician 72(1), 2018,
  <https://doi.org/10.1080/00031305.2017.1380080>
