---
name: Deep State Space Models
aliases: [DeepState, DSSM]
authors: [Syama Sundar Rangapuram, Matthias Seeger, Jan Gasthaus, Lorenzo Stella, Yuyang Wang, et al.]
organization: [Amazon]
published: 2018-12
venue: NeurIPS 2018
field: time-series
tags: [forecasting, probabilistic-forecasting, state-space-model, kalman-filter, lstm, global-model, seasonality, interpretability]
parameters:
  Electricity (370 series): 49.8K
  Traffic (963 series): 79.5K
license: Apache-2.0 (GluonTS)
sinnd: faithful
---

# Deep State Space Models

A deep state space model, or DeepState, joins a classical forecasting model with a network. Each
series has a small linear model with parts such as "this hour of the day". An LSTM that has learned
from all series sets the parameters of this model.

## Purpose and applications

Classical state space models describe a series by a level, a trend and seasons. They need little
data and can be understood, but each series gets its own model and learns nothing from the others.
Recurrent networks such as [DeepAR](deepar.md) learn from all series but need much data, and nobody
can say what their states mean.

DeepState lies in between. The structure, such as 24 hours and 7 weekdays, is given. How noisy a
series is and how fast its seasons change, the network derives from the features of the series and
the time. This works well when only a few weeks of data exist. It is used for forecasts of related
series, such as the consumption of many customers or the demand for many products.

## Key innovations

- **A network sets the parameters**: at every step the LSTM returns the noise, the speed of change
  and an extra term for the linear model, and at the first step the distribution of the start.
- **Exact likelihood**: since the model is linear with normal noise, the Kalman filter computes the
  probability of the data exactly. The network is trained through the filter.
- **Values are not an input**: the LSTM sees only features of time and series. The values enter
  through the filter, which knows about noise. Missing values are simply skipped.
- **Cheap paths**: the LSTM runs once over the future. Any number of possible futures then comes
  from the linear model alone.

## Architecture

Reference variant: hourly data with 24 hours of the day and 7 weekdays, two weeks of past and one
day of forecast.

| Stage | Operation | Output shape |
|---|---|---|
| Input | past, marks of known values, number of the series, 5 time features, hour and weekday | `[N, T]`, `[N, T]`, `[N]`, `[N, T + 24, 5]`, `[N, T + 24, 2]` |
| Scale | the past divided by its mean size | `[N, T]` |
| LSTM | two layers with 40 units over past and future, shortcut around the second | `[N, T + 24, 40]` |
| Start | mean and variance of the 31 parts | `[N, 31]` twice |
| Parameters | noise, speed of change, extra term per step | `[N, T + 24]` three times |
| Kalman filter | runs over the past; gives likelihood and final state | `[N, T]`, `[N, 31]`, `[N, 31, 31]` |
| Forecast | exact mean and deviation, and 100 paths | `[N, 24]` twice, `[N, 100, 24]` |

**The linear model:** the state `l` has a value for each hour of the day and each weekday. The
vector `a` picks the two that apply now. The value is `z = a · l + b + σ ε`, and after it the state
changes by `γ a` times a random number. The transition `F` leaves all parts as they are. With a
trend, the state also has a level and a slope, and `F` adds the slope to the level.

## Features

- **Input:** a series with gaps, its number, features known in advance.
- **Output:** a normal distribution for each future step, which can be computed exactly, or paths
  for the uncertainty of sums.
- **Structure to choose:** seasons (hour, weekday, month, ...), with or without level and trend.
- **Open to inspection:** the parameters of each series can be read and even changed.
- **Limits for the parameters:** noise and speed of change are kept in an interval by a sigmoid,
  which keeps training stable.
- **Checkpoints:** none.

## Compute and data

- **Training data:** public sets of 366 to 1,046 related series; for electricity and traffic only 2
  to 4 weeks of hourly data.
- **Training cost:** not reported.
- **Electricity, next 7 days**, loss of the 50% and 90% quantiles after two weeks of data: 0.087 and
  0.050; DeepAR 0.153 and 0.147, exponential smoothing 0.121 and 0.101.
- **Traffic**, the same: 0.168 and 0.117; DeepAR 0.177 and 0.153, but after three weeks of data
  0.126 and 0.096 against 0.170 and 0.113.
- **Seven single days in a row** with all data: electricity 0.083 and 0.056, traffic 0.167 and
  0.113. DeepAR is slightly better here with 0.075 and 0.040, 0.161 and 0.099.
- **Other sets:** best on hourly series of the M4 competition (0.044 and 0.027) and quarterly
  tourism (0.098 and 0.047), but worst on monthly tourism (0.138 and 0.067).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| With level and trend | 2018 | two more parts of the state, used for monthly and quarterly tourism | — |
| DeepState in GluonTS | 2019 | always has a level, optionally a trend | — |
| Other distributions | 2018 | a sketch in the appendix: a second network approximates the state for counts | — |
| Deep Factors | 2019 | a few global patterns from networks plus a small random model per series | — |
| DeepAR | 2017 | reads the values themselves and draws step by step | [DeepAR](deepar.md) |
| S4, Mamba | 2021 | also called state space models, but layers of large networks without noise and filter | [S4](s4.md), [Mamba](mamba.md) |

## Lineage

- **Predecessors:** exponential smoothing and state space models, the Kalman filter, the
  [LSTM](lstm.md), [DeepAR](deepar.md).
- **Successors:** Deep Factors by the same group. [ES-RNN](es-rnn.md) of the same year joins
  exponential smoothing and a recurrent network in another way.

## Strengths and weaknesses

### Strengths

- Needs little data, because the structure is given.
- Exact distributions without drawing.
- Deals with gaps and noise in a principled way.
- Its parts have a meaning.

### Weaknesses

- Only linear changes and normal noise; counts and sudden jumps fit badly.
- Seasons must be chosen beforehand.
- The filter works with matrices of the size of the state squared; many seasons make it slow.
- With enough data, DeepAR is as good or better for short forecasts.

## SiNND

```sinnd
import std.nn

layer MeanScale(z: [N, T], observed: [N, T]) -> (scale: [N, 1]) {
    """The mean size of the known values of each series; for a series without any, the mean of all series."""
    count = Sum(observed; axes=1, keepdims=true)
    total = Sum(abs(z) .* observed; axes=1, keepdims=true)
    scale = Where(total .> 0.0, total ./ max(count, 1.0), Sum(total) ./ max(Sum(count), 1.0))
    scale = max(scale, 1e-10)
}

layer Components(phases: [N, T, S]; seasons: (int...), base: enum(:none, :level, :trend)) -> (a: [N, T, _]) {
    """
    Which parts of the state count at a time (appendix A.1): the current hour, the current weekday, and with a base
    also the level and the trend.
    """
    active = for s in 0:S {
        yield Where(phases[:, :, s:s + 1] .== arange(seasons[s]), 1.0, 0.0)
    }
    a = Concat(active..., axis=2)
    if base == :level {
        a = Concat(ones([N, T, 1]), a, axis=2)
    } else if base == :trend {
        a = Concat(ones([N, T, 2]), a, axis=2)
    }
}

layer Transition(; size: int, base: enum(:none, :level, :trend)) -> (F: [size, size]) {
    """Every part stays as it is; a trend is added to the level."""
    row = Unsqueeze(arange(size); axis=1)
    F = Where(row .== arange(size), 1.0, 0.0)
    if base == :trend {
        F = F .+ Where(row .+ size * arange(size) .== size, 1.0, 0.0)
    }
}

layer Bounded(y: [B..., H]; out: int, low: float, high: float) -> (v: [B..., out]) {
    """A linear map squeezed into an interval (appendix A.2)."""
    v = low + (high - low) * sigmoid(Linear(y; out))
}

layer KalmanFilter(z: [N, T], observed: [N, T], a: [N, T, L], b: [N, T], strength: [N, T], noise: [N, T],
                   F: [L, L], mean: [N, L], cov: [N, L, L])
    -> (expected: [N, T], variance: [N, T], last_mean: [N, L], last_cov: [N, L, L]) {
    """
    Predicts each value from the state (Eq. 3), corrects the state by the error if the value is known, and moves on
    (Eq. 2). Without any known values this is the exact forecast.
    """
    (expected, variance) = scan (zt, known, at, bt, gt, st) in (z, observed, a, b, strength, noise), axis=1 {
        shared = (cov * Unsqueeze(at; axis=2))[:, :, 0]
        guess = Sum(at .* mean; axes=1) + bt
        spread = Sum(at .* shared; axes=1) + st .* st
        gain = shared ./ Unsqueeze(spread; axis=1) .* Unsqueeze(known; axis=1)
        mean = (mean + gain .* Unsqueeze(zt - guess; axis=1)) * F'
        cov = cov - Unsqueeze(gain; axis=2) .* Unsqueeze(shared; axis=1)
        move = Unsqueeze(gt; axis=1) .* at
        cov = F * cov * F' + Unsqueeze(move; axis=2) .* Unsqueeze(move; axis=1)
        yield (guess, spread)
    }
    last_mean = mean
    last_cov = cov
}

layer Cholesky(x: [N, L, L]) -> (y: [N, L, L]) {
    """The triangular matrix with `y * y' = x`, column by column."""
    rest = x
    y = scan e in Transition(; size=L, base=:none)(), axis=0 {
        column = Sum(rest .* e; axes=2)
        column = column ./ sqrt(max(Sum(column .* e; axes=1, keepdims=true), 1e-12))
        rest = rest - Unsqueeze(column; axis=2) .* Unsqueeze(column; axis=1)
        yield column
    }
    y = Rearrange(y, [L, N, K], [N, K, L])
}

layer Paths(a: [N, H, L], b: [N, H], strength: [N, H], noise: [N, H], F: [L, L], mean: [N, L], cov: [N, L, L];
            samples: int)
    -> (z: [N, samples, H]) {
    """Draws a state and lets it run with random moves and errors (Eq. 8)."""
    latent = Unsqueeze(mean; axis=1) .+ random_normal_like(zeros([N, samples, L])) * Cholesky(cov)'
    errors = random_normal_like(zeros([H, N, samples]))
    moves = random_normal_like(zeros([H, N, samples]))
    z = scan (at, bt, gt, st, error, move) in (Rearrange(a, [N, H, L], [H, N, L]), b', strength', noise', errors,
                                               moves), axis=0 {
        value = (latent * Unsqueeze(at; axis=2))[:, :, 0] .+ Unsqueeze(bt; axis=1) + Unsqueeze(st; axis=1) .* error
        latent = latent * F' + Unsqueeze(Unsqueeze(gt; axis=1) .* move; axis=2) .* Unsqueeze(at; axis=1)
        yield value
    }
    z = Rearrange(z, [H, N, S], [N, S, H])
}

model DeepState(past: [N, T], observed: [N, T], @dtype(:int64) item: [N], features: [N, T + H, count],
                @dtype(:int64) phases: [N, T + H, len(seasons)];
                H: int = 24, count: int = 5, seasons: (int...) = (24, 7), base: enum(:none, :level, :trend) = :none,
                items: int = 370, embedding: int = 50, hidden: int = 40, layers: int = 2, samples: int = 100)
    -> (mean: [N, H], deviation: [N, H], paths: [N, samples, H], log_likelihood: [N, T]) {
    """
    An LSTM reads what is known about the time and the series and sets up a state space model for hourly values. The
    values themselves only enter the Kalman filter. Training maximizes `log_likelihood`.
    """
    let size = sum(seasons) + ifelse(base == :none, 0, ifelse(base == :level, 1, 2))
    scale = MeanScale(past, observed)
    name = Expand(Unsqueeze(Embedding(item; num=items, dim=embedding); axis=1), [N, T + H, embedding])
    (y, _, _) = LSTM(Concat(features, name, axis=2); hidden)
    for l in 1:layers {
        y = y + LSTM(y; hidden).ys
    }
    start = Linear(y[:, 0]; out=size)
    start_variance = Bounded(y[:, 0]; out=size, low=1e-6, high=1.0)
    noise = Bounded(y; out=1, low=1e-6, high=1.0)[:, :, 0]
    strength = Bounded(y; out=1, low=1e-6, high=0.01)[:, :, 0]
    b = Linear(y; out=1)[:, :, 0]
    a = Components(phases; seasons, base)
    F = Transition(; size, base)()
    start_cov = Unsqueeze(start_variance; axis=2) .* Transition(; size, base=:none)()
    z = past ./ scale
    (expected, variance, latent, cov) = KalmanFilter(z, observed, a[:, 0:T], b[:, 0:T], strength[:, 0:T],
                                                     noise[:, 0:T], F, start, start_cov)
    log_likelihood = -0.5 * ((z - expected).^2 ./ variance + log(variance) .+ 1.8378770664093453) .- log(scale)
    (ahead, ahead_variance, _, _) = KalmanFilter(zeros([N, H]), zeros([N, H]), a[:, T:end], b[:, T:end],
                                                 strength[:, T:end], noise[:, T:end], F, latent, cov)
    mean = ahead .* scale
    deviation = sqrt(ahead_variance) .* scale
    paths = Paths(a[:, T:end], b[:, T:end], strength[:, T:end], noise[:, T:end], F, latent, cov; samples)
    paths = paths .* Unsqueeze(scale; axis=2)
}
```

- **Fidelity:** faithful to the paper and to its version in GluonTS 0.16.2, from which the time
  features, the scaling, the limits, the shortcut in the LSTM and the sizes are taken. We trained a
  transcription on two weeks of electricity consumption of 370 customers. The export forecasts the
  next 7 days with losses of 0.107 and 0.079 for the 50% and 90% quantiles (paper: 0.087 and 0.050),
  and seven single days with 0.091 and 0.060 (paper: 0.083 and 0.056). It agrees with a reference in
  64 bits that treats one series after the other within 1e-6 relative to the largest value. The same
  holds for random weights with a level, a trend, gaps and a series without any values.
- **31 or 32 parts:** the paper has 24 + 7 parts for hourly data, and so has the block. GluonTS
  always adds a level; `base=:level` and `base=:trend` give its two variants. In the paper level and
  slope change at different speeds, in GluonTS and the block at the same.
- **Filter:** the values are single numbers, so no matrix has to be inverted. GluonTS writes the
  update of the covariance in a longer form that is equal but rounds differently.
- **Forecast:** the exact distribution comes from the same filter without known values. For the
  paths the first state is drawn with a Cholesky factor, computed in a loop.
- **Left out:** the features themselves (hour, weekday, day of the month and of the year between
  -0.5 and 0.5, logarithm of the age), and the random holding of LSTM states in training (zoneout).
- **Std ops:** `Sum`, `abs`, `Where`, `max`, `arange`, `Concat`, `ones`, `Unsqueeze`, `sigmoid`,
  `Linear`, `sqrt`, `Rearrange`, `random_normal_like`, `zeros`, `Expand`, `Embedding`, `LSTM`,
  `log`.
- **Local layers:** `MeanScale`, `Components`, `Transition`, `Bounded`, `KalmanFilter`, `Cholesky`
  and `Paths`.
- **ONNX:** exports with `sinnd-onnx`: 49,805 parameters, 193 nodes, among them 4 loops.

## References

- **Paper:** Syama Sundar Rangapuram, Matthias Seeger, Jan Gasthaus, Lorenzo Stella, Yuyang Wang,
  Tim Januschowski, "Deep State Space Models for Time Series Forecasting", NeurIPS 2018,
  <https://proceedings.neurips.cc/paper_files/paper/2018/hash/5cf68969fb67aa6082363a6d4e6468e2-Abstract.html>;
  the long version with the appendix is the supplement on the same page
- **Code:** GluonTS,
  <https://github.com/awslabs/gluonts/tree/v0.16.2/src/gluonts/mx/model/deepstate>
- **Further reading:** Yuyang Wang et al., "Deep Factors for Forecasting", ICML 2019,
  <https://arxiv.org/abs/1905.12417>; electricity data,
  <https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014>
