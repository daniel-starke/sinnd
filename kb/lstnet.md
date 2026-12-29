---
name: LSTNet
aliases: [Long- and Short-term Time-series Network, LSTNet-Skip, LSTNet-Attn]
authors: [Guokun Lai, Wei-Cheng Chang, Yiming Yang, Hanxiao Liu]
organization: [Carnegie Mellon University]
published: 2017-03-21
venue: SIGIR 2018
field: time-series
tags: [forecasting, multivariate, cnn, gru, recurrent-skip, attention, autoregressive, highway]
parameters:
  Electricity (321 variables): 325.9K
  Traffic (862 variables): 875.2K
  Solar energy (137 variables): 193.0K
  Exchange rates (8 variables): 20.0K
compute:
  Electricity: 41.5 MMACs @ 168 x 321
license: MIT
sinnd: faithful
---

# LSTNet

LSTNet forecasts many series at once that have short and long patterns, such as a daily and a weekly
rhythm. It joins a convolution, a GRU, a second GRU that jumps from day to day, and a simple linear
forecast.

## Purpose and applications

Traffic on many roads, the output of solar plants or the consumption of many customers depend on
each other and repeat in rhythms: the morning of today resembles the morning of yesterday. Linear
models with all variables become huge and overfit. A plain recurrent network forgets what happened
24 steps ago.

LSTNet predicts the value of every variable a fixed time ahead, for example 24 hours. The authors
published their data in a common format. Electricity, traffic, solar energy and exchange rates in
this form are still common tests for forecasts with many variables.

## Key innovations

- **Recurrent skip**: a GRU whose state comes from the same hour of the day before and not from the
  hour before. A week is then only 7 steps long.
- **Linear bypass**: a forecast from the last values of each variable, with the same few weights for
  all, is added to the network's output. Networks react badly when the level of a series shifts; the
  linear part follows at once.
- **Attention instead of skipping** (LSTNet-Attn): for data without a fixed rhythm, the last state
  picks similar states from the past.

## Architecture

Reference variant: electricity, one week of hours, forecast for 24 hours later.

| Stage | Operation | Output shape |
|---|---|---|
| Input | one week of all variables, each divided by its largest value | `[N, 168, 321]` |
| Convolution | 100 filters over 6 hours and all variables, ReLU | `[N, 163, 100]` |
| GRU | last state | `[N, 100]` |
| Recurrent skip | the last 6 whole days as 24 sequences, one per hour, GRU with 5 units | `[N, 24 · 5]` |
| Network's forecast | linear layer on both | `[N, 321]` |
| Linear bypass | the last 24 hours of each variable | `[N, 321]` |
| Output | sum of both | `[N, 321]` |

**LSTNet-Attn** has no second GRU. The last state is compared with all states by dot product, and
their weighted average goes into the linear layer next to it.

## Features

- **Input:** a window of fixed length with all variables. **Output:** one value per variable for one
  point in time; each horizon needs its own model.
- **Settings:** the length of the rhythm must be known for the skip version. The authors use 24 for
  hourly data and search among powers of two otherwise.
- **Loss:** squared or absolute error, chosen on validation data.
- **Output function:** a sigmoid for traffic, whose values lie between 0 and 1, and none for the
  others.
- **Checkpoints:** none; the released scripts train the model.

## Compute and data

- **Data:** traffic (862 sensors, 17,544 hours), solar energy (137 plants, 52,560 steps of 10
  minutes), electricity (321 customers, 26,304 hours), exchange rates (8 currencies, 7,588 days).
  60% are for training, 20% for validation, 20% for the test.
- **Training cost:** not reported.
- **Relative squared error 24 steps ahead**, LSTNet-Skip, LSTNet-Attn and a plain GRU: solar 0.4643,
  0.4403, 0.4852; traffic 0.4973, 0.5300, 0.5633; electricity 0.1007, 0.1059, 0.1295; exchange rates
  0.0449, 0.0590, 0.0626.
- **Exchange rates** have no rhythm: a linear model per variable is slightly better there (0.0445).
- **Leaving out parts:** without the linear bypass the results get worse on most data; without the
  skip or the convolution on some.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| LSTNet-Attn | 2017 | attention over the states instead of the second GRU | — |
| TPA-LSTM | 2019 | attention over patterns of each variable in time | — |
| MTGNN | 2020 | learns a graph between the variables, with dilated convolutions | — |
| Autoformer | 2021 | finds the rhythms by itself and forecasts all steps at once | [Autoformer](autoformer.md) |
| DLinear | 2022 | only linear layers, without a network | [DLinear](dlinear.md) |

## Lineage

- **Predecessors:** the [GRU](gru.md), convolutions over time, [highway networks](resnet.md) for the
  bypass, linear autoregression.
- **Successors:** TPA-LSTM and MTGNN with attention or graphs; later Transformers for forecasts such
  as the [Autoformer](autoformer.md) use the same data.

## Strengths and weaknesses

### Strengths

- Reaches far back with few recurrent steps.
- The linear part keeps it stable when the level of the data changes.
- Small and quick to train.
- Uses dependencies between the variables.

### Weaknesses

- The length of the rhythm is a fixed setting, and only one rhythm is possible.
- One model per horizon, and only a single number without uncertainty.
- The number of variables is built in.
- On data without rhythm no better than a linear model.

## SiNND

```sinnd
import std.nn

layer RecurrentSkip(h: [N, T, C]; period: int, hidden: int) -> (y: [N, period * hidden]) {
    """
    A GRU that steps from period to period (Eq. 3): one sequence per phase, such as all values of 5 o'clock. Steps
    before the first whole period are left out.
    """
    let periods = (T - 1) ÷ period
    phases = Rearrange(h[:, T - periods * period:end], [N, (periods, period), C], [(N, period), periods, C])
    (_, last) = GRU(phases; hidden)
    y = Rearrange(last, [(N, period), hidden], [N, (period, hidden)])
}

layer TemporalAttention(h: [N, T, C]) -> (y: [N, 2C]) {
    """Section 3.5: the last state weights all states by dot product. Used when the data have no fixed period."""
    last = h[:, T - 1:T]
    context = Softmax(last * h', axis=2) * h
    y = Concat(context, last, axis=2)[:, 0]
}

layer Autoregression(x: [N, T, V]; steps: int) -> (y: [N, V]) {
    """A linear forecast from the last values of each variable, with the same weights for all of them (Eq. 5)."""
    y = Linear(x[:, T - steps:end]'; out=1)[:, :, 0]
}

model LSTNet(x: [N, window, variables];
             window: int = 168, variables: int = 321, filters: int = 100, kernel: int = 6, hidden: int = 100,
             memory: enum(:skip, :attention) = :skip, period: int = 24, skip_hidden: int = 5, linear_steps: int = 24,
             output: enum(:none, :sigmoid) = :none, dropout: float = 0.2)
    -> (forecast: [N, variables]) {
    """
    The values of all variables a fixed time after the window, in the released setting for electricity. Each variable
    is divided by its largest value beforehand.
    """
    let steps = window - kernel + 1
    c = ReLU(Conv(x'; out=filters, kernel))
    c = Dropout(c; p=dropout)'
    c: [N, steps, filters]
    (states, last) = GRU(c; hidden)
    if memory == :skip {
        skipped = Dropout(RecurrentSkip(c; period, hidden=skip_hidden); p=dropout)
        summary = Concat(Dropout(last; p=dropout), skipped, axis=1)
    } else {
        summary = Dropout(TemporalAttention(states); p=dropout)
    }
    forecast = Linear(summary; out=variables) + Autoregression(x; steps=linear_steps)
    if output == :sigmoid {
        forecast = sigmoid(forecast)
    }
}
```

- **Fidelity:** faithful to the released code. We trained a transcription of it for current PyTorch
  with the released settings for electricity, 24 hours ahead. On the test data it has a relative
  squared error of 0.1003 and a correlation of 0.9012 (paper: 0.1007 and 0.9119), and so has the
  export, which agrees with it within 1e-6. The number of parameters is the same, 325,871.
- **Code and paper differ:** the paper describes padding in front of the convolution and ReLU inside
  the GRUs. The code has neither: the convolution loses 5 steps, and the GRUs are ordinary ones with
  tanh. The block follows the code.
- **LSTNet-Attn** (`memory=:attention`) is not in the released code. The paper leaves the way to
  compare states open and names the dot product as one option, which the block uses. It agrees with
  a reference after the paper.
- **Left out:** the division of each variable by its largest value, and undoing it after the
  forecast.
- **Std ops:** `Rearrange`, `GRU`, `Softmax`, `Concat`, `Linear`, `ReLU`, `Conv`, `Dropout`,
  `sigmoid`.
- **Local layers:** `RecurrentSkip`, `TemporalAttention` and `Autoregression`.
- **ONNX:** exports with `sinnd-onnx`, 79 nodes.

## References

- **Paper:** Guokun Lai, Wei-Cheng Chang, Yiming Yang, Hanxiao Liu, "Modeling Long- and Short-Term
  Temporal Patterns with Deep Neural Networks", SIGIR 2018, <https://arxiv.org/abs/1703.07015>
- **Code:** <https://github.com/laiguokun/LSTNet>; data,
  <https://github.com/laiguokun/multivariate-time-series-data>
- **Further reading:** Shun-Yao Shih, Fan-Keng Sun, Hung-yi Lee, "Temporal pattern attention for
  multivariate time series forecasting", Machine Learning, 2019,
  <https://doi.org/10.1007/s10994-019-05815-0>; Zonghan Wu et al., "Connecting the Dots:
  Multivariate Time Series Forecasting with Graph Neural Networks", KDD 2020,
  <https://arxiv.org/abs/2005.11650>
