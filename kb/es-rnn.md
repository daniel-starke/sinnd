---
name: ES-RNN
aliases: [Exponential Smoothing-Recurrent Neural Network, ESRNN]
authors: [Slawek Smyl]
organization: [Uber Technologies]
published: 2018-06
venue: International Journal of Forecasting 2020
field: time-series
tags: [forecasting, exponential-smoothing, dilated-lstm, attention, hybrid, seasonality, ensemble, m4-competition]
parameters:
  Quarterly (24,000 series): 191.4K
  Quarterly, network only: 47.4K
  Monthly, network only: 75.3K
  Hourly, network only: 52.2K
  Yearly, network only: 15.3K
license: MIT
sinnd: faithful
---

# ES-RNN

ES-RNN joins exponential smoothing, a classical method with a few numbers per series, with one
recurrent network for all series. Both are trained together. It won the M4 forecasting competition
of 2018.

## Purpose and applications

The M4 competition asked for forecasts of 100,000 series from economy, industry and population:
yearly, quarterly, monthly, weekly, daily and hourly. The series had no dates, so nobody knew which
month or quarter a value belonged to. Many were short.

Networks fail on such data without careful preparation. Series differ in size by orders of
magnitude, and each has its own season. If the season is removed beforehand by a separate method,
the result is worst at the end of the series, where the forecast starts. ES-RNN makes this
preparation a part of the model.

The organizers of M4 concluded that such hybrids are the way forward. Versions of the method were
developed at Uber and for electricity demand.

## Key innovations

- **Smoothing inside the network**: level and season of each series are followed step by step with
  the formulas of Holt and Winters. The numbers behind them, two speeds and the first round of
  seasonal factors, are learned for each series along with the network.
- **The network replaces the trend**: it sees the last values without level and season, and predicts
  how the series goes on relative to its present level.
- **Logarithms** of these ratios keep outliers from ruling the training.
- **Penalty for a restless level**: if the level is smooth, the season is where it belongs. The
  author doubts that he would have won without it.
- **Dilated LSTMs** that continue from the state 2, 4 or 8 steps ago instead of the last one, with
  shortcuts around blocks.
- **Several kinds of ensembles**: over runs, over the last epochs, and over networks that specialize
  in those series they are best at.

## Architecture

Reference variant: quarterly series, two years ahead (Table 1 of the paper).

| Stage | Operation | Output shape |
|---|---|---|
| Input | the series, its field (one of six), its number | `[N, T]`, `[N, 6]`, `[N]` |
| Smoothing | level and seasonal factor at every step, one after the other | `[N, T]` twice |
| Windows | the last 4 values at every step, divided by season and level, logarithm; the field | `[N, T - 3, 10]` |
| Block 1 | LSTMs with dilation 1 and 2, 40 units | `[N, T - 3, 40]` |
| Block 2 | LSTMs with dilation 4 and 8; the output of block 1 is added | `[N, T - 3, 40]` |
| Linear layer | logarithms of the next 8 values | `[N, T - 3, 8]` |
| Output | exponential of the last row, times the last level, times the next seasonal factors | `[N, 1, 8]` |

The formulas for level `l` and season `s` are `l = α y / s + (1 - α) l` and
`s' = β y / l + (1 - β) s`, where `s'` is used one year later. Hourly series have two seasons, day
and week; yearly series have none.

| Series | Dilations | Kind of LSTM | Units | Window | Steps ahead |
|---|---|---|:--:|:--:|:--:|
| Yearly | (1, 6) | attentive | 30 | 4 | 6 |
| Quarterly | (1, 2), (4, 8) | plain | 40 | 4 | 8 |
| Monthly | (1, 3, 6, 12) | residual | 50 | 12 | 18 |
| Weekly | (1, 52) | attentive | 40 | 10 | 13 |
| Daily | (1, 3), (7, 14) | plain | 40 | 7 | 14 |
| Hourly | (1, 4), (24, 168) | plain | 40 | 24 | 48 |

A **residual** LSTM adds its input before the output gate. An **attentive** one continues from a
weighted mean of all states of the last `dilation` steps; a small network chooses the weights.

## Features

- **Input:** one series of positive numbers of any length. Longer ones are cut in training, for
  example to 174 quarters.
- **Output:** all steps at once. Separate networks predict the limits of a 95% interval; those for
  yearly series have another layer with tanh.
- **No dates needed:** the season is learned from the series itself.
- **New series** need their own numbers and thus some training.
- **Checkpoints:** none. The C++ program trains and forecasts in one go.

## Compute and data

- **Training data:** the M4 series, a network for each of the six frequencies: 23,000 yearly, 24,000
  quarterly, 48,000 monthly and 5,000 others.
- **Training:** 10 to 37 epochs, one series at a time, on a CPU. A later version for GPUs needs 9
  minutes for the 15 epochs of the quarterly series, 322 times faster.
- **Result in M4:** symmetric error (sMAPE) 11.374, the best of 61 methods; the second had 11.720,
  the best purely statistical one 11.986 and the best pure machine learning 12.894.
- **By frequency:** yearly 13.176, quarterly 9.679, monthly 12.126.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Residual and attentive LSTMs | 2018 | other cells for monthly, yearly and weekly series | — |
| Interval networks | 2018 | twice as many outputs, trained with the interval score of the competition | — |
| Fast ES-RNN | 2019 | many series at once in PyTorch, plain LSTMs everywhere, a layer with tanh before the last one | — |
| ES-dRNN | 2021 | for electricity demand, with several seasons | — |
| N-BEATS | 2019 | drops smoothing and recurrence and is better on the same data | [N-BEATS](n-beats.md) |

## Lineage

- **Predecessors:** exponential smoothing by Holt and Winters, the [LSTM](lstm.md), dilated
  recurrent networks, shortcuts as in [ResNet](resnet.md).
- **Successors:** ES-dRNN; [N-BEATS](n-beats.md) was built to show that networks can do without the
  statistical part. [Deep state space models](deep-state-space.md) join statistics and networks in
  another way, by letting the network set the numbers of each series.

## Strengths and weaknesses

### Strengths

- Copes with series of very different size and with unknown seasons.
- Level and season can be looked at for each series.
- Small network; learns the trend from all series.
- Won a large open competition.

### Weaknesses

- Each series has its own learned numbers, so new series need training.
- Only for positive values.
- Season lengths, dilations and windows were chosen by hand for each frequency.
- Steps cannot be computed in parallel, neither the smoothing nor the LSTMs.
- The published result comes from an ensemble of many networks.

## SiNND

```sinnd
import std.nn

layer Pattern(queue: [N, S]; seasons: (int...), steps: int) -> (factor: [N, steps]) {
    """The product of all seasonal factors for the next `steps` steps. `queue` holds the next round of each pattern."""
    factor = ones([N, steps])
    for (k, K) in enumerate(seasons) {
        let columns = for step in 0:steps {
            yield sum(seasons[0:k]) + step % K
        }
        factor = factor .* Gather(queue, const(columns); axis=1)
    }
}

layer Smoothing(y: [N, T], @dtype(:int64) series: [N]; items: int, seasons: (int...), horizon: int)
    -> (levels: [N, T], factors: [N, T], ahead: [N, horizon]) {
    """
    Exponential smoothing with numbers learned for each series (equations 1 to 3): how fast the level and each
    seasonal pattern follow, and the first round of each pattern.
    """
    let kinds = len(seasons)
    own = Embedding(series; num=items, dim=1 + kinds + sum(seasons))
    speeds = Sigmoid(own[:, 0:1 + kinds])
    queue = exp(own[:, 1 + kinds:end])
    level = y[:, 0:1] ./ Pattern(queue; seasons, steps=1)
    (levels, factors) = scan value in Unsqueeze(y; axis=2), axis=1 {
        factor = Pattern(queue; seasons, steps=1)
        level = speeds[:, 0:1] .* value ./ factor + (1.0 .- speeds[:, 0:1]) .* level
        if kinds > 0 {
            surprise = value ./ (level .* factor)
            moved = for (k, round_) in enumerate(Split(queue, seasons, axis=1)) {
                speed = speeds[:, k + 1:k + 2]
                yield Concat(round_[:, 1:end], round_[:, 0:1] .* (speed .* surprise .+ 1.0 .- speed), axis=1)
            }
            queue = Concat(moved..., axis=1)
        }
        yield (level[:, 0], factor[:, 0])
    }
    ahead = Pattern(queue; seasons, steps=horizon)
}

layer Cell(x: [N, I], past_h: [N, D, H], past_c: [N, D, H], step: [];
           dilation: int, kind: enum(:plain, :residual, :attentive), first: bool)
    -> (h: [N, H], c: [N, H]) {
    """
    An LSTM cell that continues from the state `dilation` steps ago (section 2.2.5). The past states come newest
    first. A `:residual` cell adds its input before the output gate. An `:attentive` one reads a weighted mean of the last
    `dilation` states, once there are so many.
    """
    before = past_h[:, dilation - 1]
    if kind == :attentive && dilation > 1 {
        asked = Linear(x; out=H) + Linear(past_h[:, 0]; out=H, use_bias=false) + Linear(past_c[:, 0]; out=H, use_bias=false)
        weights = Softmax(Linear(tanh(asked); out=dilation))
        mean = Sum(Unsqueeze(weights; axis=2) .* past_h[:, 0:dilation]; axes=1)
        before = Where(step .>= dilation, mean, 0.0)
    }
    gates = Linear(x; out=4 * H) + Linear(before; out=4 * H, use_bias=false)
    (input, forget, output, new) = Split(gates, (H, H, H, H), axis=1)
    c = sigmoid(forget .+ 1.0) .* past_c[:, dilation - 1] + sigmoid(input) .* tanh(new)
    h = tanh(c)
    if kind == :residual && !first {
        h = h + x
    }
    h = sigmoid(output) .* h
}

layer Trend(history: [N, T], levels: [N, T], factors: [N, T], domain: [N, G];
            window: int, dilations: (int...), block: int, hidden: int, kind: enum(:plain, :residual, :attentive),
            tanh_layer: bool, out: int)
    -> (y: [N, T - window + 1, out]) {
    """
    The network shared by all series (figure 3). At every step it reads the logarithms of the last `window` values
    without season and level, and predicts those of the next values. The last dilation is the largest.
    """
    let W = T - window + 1
    let L = len(dilations)
    rows = Unsqueeze(arange(W); axis=1) .+ arange(window)
    x = log(Gather(history ./ factors, rows; axis=1) ./ Unsqueeze(levels[:, window - 1:end]; axis=2))
    x = Concat(x, Expand(Unsqueeze(domain; axis=1), [N, W, G]), axis=2)
    past_h = zeros([L, N, dilations[L - 1], hidden])
    past_c = past_h
    y = scan (value, step) in (Rearrange(x, [N, W, C], [W, N, C]), arange(W)) {
        h = value
        shortcut = value
        (states, memories) = for (l, dilation) in enumerate(dilations) {
            if l % block == 0 {
                shortcut = h
            }
            (h, c) = Cell(h, past_h[l], past_c[l], step; dilation, kind, first=l == 0)
            own = h
            if l >= block && l % block == block - 1 {
                h = h + shortcut
            }
            yield (own, c)
        }
        past_h = Concat(Unsqueeze(Stack(states..., axis=0); axis=2), past_h[:, :, 0:end - 1], axis=2)
        past_c = Concat(Unsqueeze(Stack(memories..., axis=0); axis=2), past_c[:, :, 0:end - 1], axis=2)
        yield h
    }
    y = Rearrange(y, [W, N, H], [N, W, H])
    if tanh_layer {
        y = tanh(Linear(y; out=hidden))
    }
    y = Linear(y; out)
}

model ESRNN(history: [N, T], domain: [N, 6], @dtype(:int64) series: [N];
            items: int = 24000, seasons: (int...) = (4,), window: int = 4, horizon: int = 8,
            dilations: (int...) = (1, 2, 4, 8), block: int = 2, hidden: int = 40,
            kind: enum(:plain, :residual, :attentive) = :plain, tanh_layer: bool = false, bounds: bool = false)
    -> (forecast: [N, ifelse(bounds, 2, 1), horizon]) {
    """
    The network for quarterly series in the M4 competition (table 1). `domain` marks one of six fields such as
    finance. With `bounds` the result is the lower and the upper limit of a 95% interval.
    """
    let results = ifelse(bounds, 2, 1)
    (levels, factors, ahead) = Smoothing(history, series; items, seasons, horizon)
    trend = Trend(history, levels, factors, domain;
                  window, dilations, block, hidden, kind, tanh_layer, out=results * horizon)
    trend = Rearrange(trend[:, end - 1], [N, (results, horizon)], [N, results, horizon])
    forecast = exp(trend) .* Unsqueeze(levels[:, end - 1:end] .* ahead; axis=1)
}

model ESRNNLoss(history: [N, T], domain: [N, 6], @dtype(:int64) series: [N];
                items: int = 24000, seasons: (int...) = (4,), window: int = 4, horizon: int = 8,
                dilations: (int...) = (1, 2, 4, 8), block: int = 2, hidden: int = 40,
                kind: enum(:plain, :residual, :attentive) = :plain, level: float = 0.45, smooth: float = 80.0)
    -> (loss: [N]) {
    """
    The loss of each series (section 3.1): the pinball loss of the logarithms at every step, and a penalty for a
    restless level.
    """
    (levels, factors, _) = Smoothing(history, series; items, seasons, horizon)
    trend = Trend(history, levels, factors, domain;
                  window, dilations, block, hidden, kind, tanh_layer=false, out=horizon)
    let steps = T - window - horizon
    rows = Unsqueeze(arange(steps); axis=1) .+ arange(horizon) .+ (window + 1)
    target = log(Gather(history ./ factors, rows; axis=1) ./ Unsqueeze(levels[:, window:T - horizon]; axis=2))
    error = target - trend[:, 1:steps + 1]
    pinball = 2.0 * Mean(max(level * error, (level - 1.0) * error); axes=(1, 2))
    growth = log(levels[:, 1:end] ./ levels[:, 0:T - 1])
    loss = pinball + smooth * Mean((growth[:, 1:end] - growth[:, 0:T - 2]).^2; axes=1)
}
```

- **Fidelity:** faithful to the author's C++ program. We trained a batched version in PyTorch on the
  24,000 quarterly series of M4 with the settings of the paper, but with 64 series at a time. A
  single run has an sMAPE of 9.885 on the test data; the export gives the same number. Six more
  runs, each averaged over its last five epochs, have 9.83 to 9.89, and the mean of their forecasts
  9.79. The author's ensemble has 9.679, the later GPU version 10.09.
- **All variants** of Table 1 and the loss agree with a reference that goes through the C++ program
  step by step in 64 bits, with random weights: the forecasts up to 1e-6 of their size.
- **Hyper-parameters of the others:** monthly
  `seasons=(12,), window=12, horizon=18, dilations=(1,3,6,12), block=4, hidden=50, kind=:residual`;
  yearly `seasons=(), horizon=6, dilations=(1,6), hidden=30, kind=:attentive`; hourly
  `seasons=(24,168), window=24, horizon=48, dilations=(1,4,24,168)`. The loss of series without
  season has `smooth=0`.
- **Paper and program differ:** the text calls daily series non-seasonal, Table 1 and the program
  use a season of 7. Table 1 gives weekly series a season of 52, the program none.
- **A detail of the program:** the first value updates neither level nor season. The formulas do the
  same by themselves, because the level starts as `y / s`.
- **Left out:** the noise on the inputs in training, the ensembles and the loss of the interval
  networks.
- **Std ops:** `ones`, `Gather`, `const`, `Embedding`, `Sigmoid`, `exp`, `Unsqueeze`, `Split`,
  `Concat`, `Linear`, `Softmax`, `tanh`, `Sum`, `Where`, `sigmoid`, `arange`, `log`, `Expand`,
  `zeros`, `Rearrange`, `Stack`, `Mean`, `max`.
- **Local layers:** `Pattern`, `Smoothing`, `Cell` (the three kinds of dilated LSTM) and `Trend`
  (the shared network).
- **ONNX:** both models export with `sinnd-onnx`, with 191,368 parameters each: `ESRNN` has 74 nodes
  around two loops, `ESRNNLoss` 107.

## References

- **Paper:** Slawek Smyl, "A hybrid method of exponential smoothing and recurrent neural networks
  for time series forecasting", International Journal of Forecasting 36(1), 2020,
  <https://doi.org/10.1016/j.ijforecast.2019.03.017>
- **Code:** <https://github.com/slaweks17/ES_RNN>, with the text of the paper
- **Further reading:** Andrew Redd, Kaung Khin, Aldo Marini, "Fast ES-RNN: A GPU Implementation of
  the ES-RNN Algorithm", 2019, <https://arxiv.org/abs/1907.03329>; Shiyu Chang et al., "Dilated
  Recurrent Neural Networks", 2017, <https://arxiv.org/abs/1710.02224>; Slawek Smyl, Grzegorz Dudek,
  Paweł Pełka, "ES-dRNN: A Hybrid Exponential Smoothing and Dilated Recurrent Neural Network Model
  for Short-Term Load Forecasting", 2021, <https://arxiv.org/abs/2112.02663>; Spyros Makridakis,
  Evangelos Spiliotis, Vassilios Assimakopoulos, "The M4 Competition: 100,000 time series and 61
  forecasting methods", International Journal of Forecasting 36(1), 2020,
  <https://doi.org/10.1016/j.ijforecast.2019.04.014>
