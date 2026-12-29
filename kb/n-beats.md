---
name: N-BEATS
aliases: [Neural Basis Expansion Analysis for Interpretable Time Series Forecasting, NBEATS]
authors: [Boris N. Oreshkin, Dmitri Carpov, Nicolas Chapados, Yoshua Bengio]
organization: [Element AI, Mila]
published: 2019-05-24
venue: ICLR 2020
field: time-series
tags: [forecasting, univariate, mlp, residual, basis-expansion, interpretable, ensemble, m4-competition]
parameters:
  N-BEATS-I (8 steps ahead, 16 back): 12.86M
  N-BEATS-G (8 steps ahead, 16 back): 24.27M
  N-HiTS (96 steps ahead, 480 back): 1.92M
license: CC BY-NC 4.0
sinnd: faithful
---

# N-BEATS

N-BEATS forecasts a single series with nothing but fully connected layers and two kinds of residual
connections. It beat the winner of the M4 competition without any knowledge about time series, and a
second version splits its forecast into trend and season.

## Purpose and applications

After the M4 competition of 2018 its organizers concluded that networks alone are not good at
forecasting and that hybrids are the way forward: the winner, ES-RNN, mixed a network with
exponential smoothing. N-BEATS was built to test this. It has no recurrence, no convolution, no
scaling and no features for the calendar.

It serves for demand, energy, traffic and business figures, and is a common baseline in forecasting
libraries. Its successor N-HiTS forecasts hundreds of steps ahead.

## Key innovations

- **Two residual paths**: each block explains a part of the past, which is subtracted from the input
  of the next block, and adds its share to the forecast. What one block has explained, the others
  need not look at.
- **Forecasts from basis functions**: a block does not write the forecast itself but the weights of
  some curves. The generic version learns these curves.
- **Trend and season that one can read**: in the interpretable version the curves of the first stack
  are polynomials of degree 2, those of the second waves. Each stack thus gives a part of the
  forecast with a clear meaning.
- **Shared weights** for the three blocks of a stack in the interpretable version.
- **Ensemble of 180 networks** that differ in the length of the past, the loss and the random start.
  Their median is the forecast.

## Architecture

Reference variant: N-BEATS-I for quarterly series, 8 steps ahead from 16 steps back (Table 18).

| Stage | Operation | Output shape |
|---|---|---|
| Input | the last 16 values, unscaled, the latest first | `[N, 16]` |
| Trend block, 3 times | 4 layers with 256 units, ReLU; weights of `1, t, t²` for past and future | `[N, 16]`, `[N, 8]` |
| Season block, 3 times | 4 layers with 2,048 units, ReLU; weights of 4 cosines and 4 sines for each | `[N, 16]`, `[N, 8]` |
| After each block | its past is subtracted from the input, its future added to the forecast | `[N, 16]`, `[N, 8]` |
| Output | last known value + trend + season | `[N, 8]` |

**N-BEATS-G** has 30 different blocks of 4 layers with 512 units. The last layer of each writes past
and future directly.

**N-HiTS** has 3 blocks of 2 layers with 512 units, each for its own time scale. A block first takes
the maximum of every 8 (4, 1) values, and then predicts only every 24th (12th, every) value of the
future. Straight lines fill the gaps.

## Features

- **Input:** the last values of one series, 2 to 7 times as many as steps to forecast. Shorter
  series are filled with zeros and masked.
- **Output:** all steps at once, one number each. No uncertainty.
- **One network for all series** of a data set; each horizon needs its own network.
- **No scaling:** values enter as they are, and the last one is added to the forecast.
- **Checkpoints:** none by the authors, whose code may not be used commercially. NeuralForecast
  (Apache 2.0) has N-BEATS, NBEATSx and N-HiTS.

## Compute and data

- **Training data:** M4 with 100,000 series, M3 with 3,003, and tourism with 1,311. In a further
  test also electricity and traffic.
- **Training cost:** 30 minutes to 2 hours on a GPU for one network of the ensemble on all of M4;
  15,000 steps with 1,024 windows each for the large groups of series.
- **M4**, symmetric error (sMAPE): N-BEATS-I 11.174, N-BEATS-G 11.168, both together 11.135. ES-RNN,
  the winner, has 11.374.
- **M3:** both together 12.37, best earlier method 12.71. **Tourism** (MAPE): 18.52 against 19.35.
- **Fewer networks:** with 18 instead of 180 the combined score of M4 (OWA) is less than 0.5% worse.
- **N-HiTS**, 720 steps ahead, squared error: electricity 0.243 against 0.266 for N-BEATS, weather
  0.351 against 0.368. It needs 54% of the parameters and trains 1.26 times faster.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| N-BEATS-G | 2019 | learned curves, 30 blocks with weights of their own | — |
| NBEATSx | 2021 | also reads known influences such as calendar or expected demand; for electricity prices | — |
| N-HiTS | 2022 | blocks for different time scales; for long horizons | — |
| ES-RNN | 2018 | the opposite approach: exponential smoothing with a recurrent network | [ES-RNN](es-rnn.md) |
| DLinear | 2022 | a single linear layer each for trend and rest | [DLinear](dlinear.md) |

## Lineage

- **Predecessors:** [ResNet](resnet.md) and [DenseNet](densenet.md) for the residual connections;
  decomposition into trend and season from statistics; [ES-RNN](es-rnn.md) as the method to beat.
- **Successors:** NBEATSx and N-HiTS; later forecasters from linear layers such as
  [DLinear](dlinear.md) and [TiDE](tide.md).

## Strengths and weaknesses

### Strengths

- Simple: linear layers and ReLU.
- The same settings work for very different data.
- The interpretable version shows trend and season without loss of accuracy.
- All steps in one pass.

### Weaknesses

- A single network is much weaker than the ensemble; the published results need 18 to 180 networks.
- Large for what it does: 12.9M to 24.3M parameters for 16 values in and 8 out.
- Only one series at a time, no other inputs, no uncertainty.
- Fixed lengths of past and future.

## SiNND

```sinnd
import std.nn

layer Trunk(x: [N, I]; width: int, layers: int, out: int) -> (theta: [N, out]) {
    """The fully connected layers of a block and the linear layer for the coefficients (equation 1)."""
    h = x
    for _ in 0:layers {
        h = ReLU(Linear(h; out=width))
    }
    theta = Linear(h; out)
}

layer TrendBlock(x: [N, L]; horizon: int, width: int, layers: int, degree: int)
    -> (backcast: [N, L], forecast: [N, horizon]) {
    """The coefficients of two polynomials, one for the past and one for the future (equation 2)."""
    let past = for power in 0:degree + 1 {
        let row = for t in 0:L {
            yield (1.0 * t / L)^power
        }
        yield row
    }
    let future = for power in 0:degree + 1 {
        let row = for t in 0:horizon {
            yield (1.0 * t / horizon)^power
        }
        yield row
    }
    theta = Trunk(x; width, layers, out=2 * (degree + 1))
    forecast = theta[:, 0:degree + 1] * const(future)
    backcast = theta[:, degree + 1:end] * const(past)
}

layer SeasonBlock(x: [N, L]; horizon: int, width: int, layers: int)
    -> (backcast: [N, L], forecast: [N, horizon]) {
    """The coefficients of waves that fit into the horizon 0, 1, 2, ... times (equation 3). The past runs backwards."""
    let F = cdiv(horizon, 2)
    let past = for k in 0:2 * F {
        let row = for t in 0:L {
            let angle = -6.283185307179586 * (k % F) * t / horizon
            yield ifelse(k < F, cos(angle), sin(angle))
        }
        yield row
    }
    let future = for k in 0:2 * F {
        let row = for t in 0:horizon {
            let angle = 6.283185307179586 * (k % F) * t / horizon
            yield ifelse(k < F, cos(angle), sin(angle))
        }
        yield row
    }
    theta = Trunk(x; width, layers, out=4 * F)
    forecast = theta[:, 0:2 * F] * const(future)
    backcast = theta[:, 2 * F:end] * const(past)
}

layer Backwards(x: [N, L]) -> (y: [N, L]) {
    """The latest value first."""
    y = Gather(x, L - 1 .- arange(L); axis=1)
}

model NBEATS(history: [N, lookback], known: [N, lookback];
             horizon: int = 8, lookback: int = 16, trend_width: int = 256, season_width: int = 2048,
             layers: int = 4, blocks: int = 3, degree: int = 2)
    -> (forecast: [N, horizon], trend: [N, horizon], season: [N, horizon]) {
    """
    The interpretable network (N-BEATS-I, table 18) for quarterly series, which also returns the two parts of its
    forecast. `known` is 0 where a series is too short; `history` is then 0 as well.
    """
    x = Backwards(history)
    mask = Backwards(known)
    let trend_block = TrendBlock(; horizon, width=trend_width, layers, degree)
    let season_block = SeasonBlock(; horizon, width=season_width, layers)
    trend = zeros([N, horizon])
    season = trend
    for _ in 0:blocks {
        (backcast, part) = trend_block(x)
        x = (x - backcast) .* mask
        trend = trend + part
    }
    for _ in 0:blocks {
        (backcast, part) = season_block(x)
        x = (x - backcast) .* mask
        season = season + part
    }
    forecast = history[:, end - 1:end] .+ trend + season
}

model NBEATSGeneric(history: [N, lookback], known: [N, lookback];
                    horizon: int = 8, lookback: int = 16, width: int = 512, layers: int = 4, stacks: int = 30)
    -> (forecast: [N, horizon]) {
    """The generic network (N-BEATS-G, table 18): the past and the future are linear in the last hidden layer."""
    x = Backwards(history)
    mask = Backwards(known)
    forecast = Expand(history[:, end - 1:end], [N, horizon])
    for _ in 0:stacks {
        (backcast, part) = Split(Trunk(x; width, layers, out=lookback + horizon), (lookback, horizon), axis=1)
        x = (x - backcast) .* mask
        forecast = forecast + part
    }
}

model NHITS(history: [N, 5horizon];
            horizon: int = 96, width: int = 512, layers: int = 2, pools: (int...) = (8, 4, 1),
            spacings: (int...) = (24, 12, 1))
    -> (forecast: [N, horizon], parts: [N, len(pools), horizon]) {
    """
    N-HiTS: every block reads the maxima of `pool` values each and predicts only every `spacing`-th value of the
    future. Straight lines join them.
    """
    x = Backwards(history)
    let L = 5 * horizon
    parts = for (pool, spacing) in zip(pools, spacings) {
        coarse = MaxPool(Unsqueeze(x; axis=1); kernel=pool, ceil=true)[:, 0]
        let knots = max(horizon ÷ spacing, 1)
        (backcast, values) = Split(Trunk(coarse; width, layers, out=L + knots), (L, knots), axis=1)
        x = x - backcast
        yield Resize(Unsqueeze(values; axis=1); size=horizon, mode=:linear)[:, 0]
    }
    parts = Stack(parts..., axis=1)
    forecast = history[:, end - 1:end] .+ Sum(parts; axes=1)
}
```

- **Fidelity:** faithful to the authors' code. We trained N-BEATS-I on the 24,000 quarterly series
  of M4 with the settings of the paper and sMAPE as loss, one network for each length of the past
  from 16 to 56. Alone they reach 10.70 to 10.87 on the test data, their median 9.50. The paper has
  9.286 with 18 networks and 9.287 with 180, which differ in the loss as well. The exports agree
  with a transcription of the code within 2e-5 of the values.
- **Generic network and N-HiTS** agree with transcriptions of the authors' code with random weights
  within 1e-5, N-HiTS also for other pools and spacings and for lengths that do not divide evenly.
- **Counted from the present:** in the code the past runs backwards. Its waves continue those of the
  future, but its trend grows into the past.
- **Size of N-HiTS:** 96 steps ahead with the pools (8, 4, 1) and spacings (24, 12, 1), one of the
  settings that the authors try. They choose the best on validation data.
- **Left out:** training, the ensemble, and the inputs for known influences of NBEATSx.
- **Std ops:** `ReLU`, `Linear`, `const`, `Gather`, `arange`, `zeros`, `Expand`, `Split`, `MaxPool`,
  `Unsqueeze`, `Resize`, `Stack`, `Sum`.
- **Local layers:** `Trunk`, `TrendBlock`, `SeasonBlock` and `Backwards`.
- **ONNX:** all models export with `sinnd-onnx`: `NBEATS` with 161 nodes and 12,859,926 parameters,
  `NBEATSGeneric` with 561 and 24,269,520, `NHITS` with 76 and 1,921,548.

## References

- **Paper:** Boris N. Oreshkin, Dmitri Carpov, Nicolas Chapados, Yoshua Bengio, "N-BEATS: Neural
  basis expansion analysis for interpretable time series forecasting", ICLR 2020,
  <https://arxiv.org/abs/1905.10437>
- **Code:** <https://github.com/ServiceNow/N-BEATS>; N-HiTS, <https://github.com/cchallu/n-hits>
- **Reference implementation:** NeuralForecast, <https://github.com/Nixtla/neuralforecast>
- **Further reading:** Cristian Challu et al., "N-HiTS: Neural Hierarchical Interpolation for Time
  Series Forecasting", AAAI 2023, <https://arxiv.org/abs/2201.12886>; Kin G. Olivares et al.,
  "Neural basis expansion analysis with exogenous variables: Forecasting electricity prices with
  NBEATSx", International Journal of Forecasting 39(2), 2023, <https://arxiv.org/abs/2104.05522>
