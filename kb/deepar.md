---
name: DeepAR
authors: [David Salinas, Valentin Flunkert, Jan Gasthaus]
organization: [Amazon]
published: 2017-04-13
venue: International Journal of Forecasting 2020
field: time-series
tags: [forecasting, probabilistic-forecasting, autoregressive, lstm, global-model, negative-binomial, sampling, demand-forecasting]
parameters:
  Electricity (3 layers, 40 units, 370 series): 44.3K
license: Apache-2.0 (GluonTS)
sinnd: faithful
---

# DeepAR

DeepAR forecasts many related time series with one LSTM. For each step it predicts a distribution,
draws a value from it and feeds this value back. Many such runs show what may happen and how likely
it is.

## Purpose and applications

Classical methods fit a model to each series on its own. A shop has hundreds of thousands of
articles, many of them new or rarely sold, for which one series alone says little. And whoever
decides how much to order needs more than one number: what matters is how high the demand might get.

DeepAR learns from all series together, so it can also forecast series with a short past. Its output
is a set of possible futures, from which any quantile can be read, also for sums such as the demand
of the next two months. It was built for demand at Amazon. It is available as a cloud service and in
the open library GluonTS, and it is a common baseline.

## Key innovations

- **One model for all series**: the weights are shared, and a learned vector per series or product
  group tells them apart.
- **Distributions as output**: the network predicts mean and spread. For real numbers it is a normal
  distribution, for counts a negative binomial one, whose variance `μ + α μ²` grows faster than its
  mean.
- **Scaling per series**: some articles sell a thousand times more than others. The inputs are
  divided by the average of the series plus 1, and the outputs multiplied by it.
- **More weight for large series**: in training, windows are drawn in proportion to this average.
  Otherwise the few large series would hardly be seen.
- **Missing values** are replaced by draws from the model itself.

## Architecture

Reference variant: hourly electricity consumption, one week of past and one day of forecast (Table 3
of the paper).

| Stage | Operation | Output shape |
|---|---|---|
| Input | past, number of the series, age, hour and weekday for past and future | `[N, 168]`, `[N]`, `[N, 192, 3]` |
| Scale | one plus the mean of the past | `[N, 1]` |
| Input of a step | value of the step before / scale, 3 time features, 20 values for the series | `[N · 200, 24]` |
| 3 LSTM layers | 40 units each | `[N · 200, 40]` |
| Distribution | mean and standard deviation, times the scale | `[N · 200, 1]` twice |
| Next value | the known one in the past, a random draw in the future | `[N · 200, 1]` |
| Output | 200 paths and their quantiles | `[N, 200, 24]`, `[N, 2, 24]` |

The same network reads the past and writes the future; there is no separate decoder. In training the
true values are fed in everywhere, and the likelihood of all steps is maximized.

## Features

- **Input:** a series, its number or group, and features that are known in advance, such as
  calendar, price or promotion.
- **Output:** paths; all quantiles come from them, also for sums over several steps, because each
  path is consistent in time.
- **Likelihood:** normal and negative binomial in the paper; others are possible if one can draw
  from them.
- **New series** work as soon as their features are known.
- **Checkpoints:** none by the authors. GluonTS trains the model on own data.

## Compute and data

- **Training data:** up to 2 million windows from 370 to 534,884 series: car parts, electricity,
  traffic and sales at Amazon.
- **Training cost:** 3 to 10 hours with prediction on a machine with one GPU; 5 minutes on a laptop
  for the car parts.
- **Sales at Amazon**, average loss of the 50% and 90% quantiles relative to the best earlier
  method: 0.85 for 534,884 series, 0.77 for a part of them. For car parts 0.94.
- **Without scaling and weighted drawing**, the same comparison: 0.93 and 1.17.
- **Electricity**, summed error divided by the summed values: 0.07, matrix factorization 0.16.
  **Traffic:** 0.17 against 0.20.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| For counts | 2017 | negative binomial distribution; 120 units and weekly data for sales | — |
| DeepAR in GluonTS | 2019 | also reads values from a day or a week ago; Student's t distribution; 2 layers; the logarithm of the scale as a feature | — |
| MQ-RNN | 2017 | predicts quantiles of all future steps at once, without drawing | [MQ-RNN](mq-rnn.md) |
| Deep state space models | 2018 | the network sets up a state space model per series and does not read the values | [Deep state space models](deep-state-space.md) |
| Low-rank Gaussian copula | 2019 | several series with dependencies between them | — |
| TimeGrad | 2021 | a diffusion model draws the next values of many series | [TimeGrad](timegrad.md) |

## Lineage

- **Predecessors:** the [LSTM](lstm.md), language models that draw word by word,
  [WaveNet](wavenet.md) for sound; state space models and matrix factorization for forecasts.
- **Successors:** [deep state space models](deep-state-space.md), [TimeGrad](timegrad.md) and other
  models that draw step by step, among them the pre-trained [Lag-Llama](lag-llama.md) and
  [Chronos](chronos.md). [MQ-RNN](mq-rnn.md) of the same company avoids the drawing.

## Strengths and weaknesses

### Strengths

- Learns from many series and can forecast new ones.
- Gives consistent paths and thus the uncertainty of any sum.
- Handles counts, very different scales and missing values.
- Small and simple; standard parts.

### Weaknesses

- Forecasts step by step for each path; long horizons take long, and errors can add up.
- In training it reads true values, in use its own; the authors saw no harm, but the gap exists.
- Each series is forecast on its own, dependencies between them are lost.
- The kind of distribution has to be chosen.

## SiNND

```sinnd
import std.nn

layer Repeat(x: [N, S...]; times: int) -> (y: [N * times, S...]) {
    """Every row `times` times, one after the other."""
    y = Reshape(Expand(Unsqueeze(x; axis=1), [N, times, S...]), [N * times, S...])
}

layer SeriesScale(z: [N, C], observed: [N, C]) -> (scale: [N, 1]) {
    """One plus the mean of the known values (section 3.3)."""
    scale = 1.0 .+ Sum(z .* observed; axes=1, keepdims=true) ./ max(Sum(observed; axes=1, keepdims=true), 1.0)
}

layer Cells(x: [N, I], h: [L, N, H], c: [L, N, H]) -> (y: [N, H], next_h: [L, N, H], next_c: [L, N, H]) {
    """One time step of the stacked LSTM layers."""
    y = x
    (states, memories) = for l in 0:L {
        (y, memory) = LSTMCell(y, h[l], c[l]; hidden=H)
        yield (y, memory)
    }
    next_h = Stack(states..., axis=0)
    next_c = Stack(memories..., axis=0)
}

layer Likelihood(y: [B..., H], scale: [B..., 1]; kind: enum(:gaussian, :negative_binomial))
    -> (mean: [B..., 1], spread: [B..., 1]) {
    """
    Mean and standard deviation of a normal distribution, or mean and shape of a negative binomial one
    (sections 3.1 and 3.3).
    """
    (a, b) = Split(Linear(y; out=2), (1, 1), axis=-1)
    if kind == :gaussian {
        mean = scale .* a
        spread = scale .* Softplus(b)
    } else {
        mean = scale .* Softplus(a)
        spread = Softplus(b) ./ sqrt(scale)
    }
}

layer Draw(mean: [N, 1], spread: [N, 1], noise: [N, 1]; kind: enum(:gaussian, :negative_binomial), limit: int)
    -> (z: [N, 1]) {
    """A random value. Counts up to `limit` come from the summed probabilities and an even draw from 0..1."""
    if kind == :gaussian {
        z = mean + spread .* noise
    } else {
        rate = 1.0 ./ spread
        k = arange(limit, step=1.0)
        steps = log((k .+ rate) ./ (k .+ 1.0)) .- log(1.0 .+ 1.0 ./ (spread .* mean))
        logs = CumSum(steps; axis=1, exclusive=true) .- rate .* log(1.0 .+ spread .* mean)
        z = Sum(Where(CumSum(exp(logs); axis=1) .<= noise, 1.0, 0.0); axes=1, keepdims=true)
    }
}

model DeepAR(past: [N, C], observed: [N, C], @dtype(:int64) item: [N], covariates: [N, T, features];
             features: int = 3, items: int = 370, embedding: int = 20, hidden: int = 40, layers: int = 3, samples: int = 200,
             kind: enum(:gaussian, :negative_binomial) = :gaussian, limit: int = 1000,
             levels: (float...) = (0.5, 0.9))
    -> (paths: [N, samples, T - C], quantiles: [N, len(levels), T - C]) {
    """
    Draws `samples` possible futures. Each value drawn is the input of the next step. Missing values of the past
    are drawn in the same way.
    """
    scale = SeriesScale(past, observed)
    name = Expand(Unsqueeze(Embedding(item; num=items, dim=embedding); axis=1), [N, T, embedding])
    inputs = Concat(covariates, name, axis=2)
    future = zeros([N, T - C])
    known = Concat(past, future, axis=1)
    is_known = Concat(observed, future, axis=1)
    if kind == :gaussian {
        noise = random_normal_like(zeros([N * samples, T]))
    } else {
        noise = random_uniform_like(zeros([N * samples, T]))
    }
    nu = Repeat(scale; times=samples)
    h = zeros([layers, N * samples, hidden])
    c = h
    z = zeros([N * samples, 1])
    values = scan (x, value, seen, e) in (inputs, known, is_known, noise), axis=1 {
        (y, h, c) = Cells(Concat(z ./ nu, Repeat(x; times=samples), axis=1), h, c)
        (mean, spread) = Likelihood(y, nu; kind)
        drawn = Draw(mean, spread, Unsqueeze(e; axis=1); kind, limit)
        z = Where(Repeat(Unsqueeze(seen; axis=1); times=samples) .> 0.5,
                  Repeat(Unsqueeze(value; axis=1); times=samples), drawn)
        yield z[:, 0]
    }
    paths = Reshape(values[:, C:end], [N, samples, T - C])
    (sorted, _) = TopK(paths; k=samples, axis=1, largest=false)
    picked = for level in levels {
        yield sorted[:, round((samples - 1) * level)]
    }
    quantiles = Stack(picked..., axis=1)
}

model DeepARTraining(target: [N, T], @dtype(:int64) item: [N], covariates: [N, T, features];
                     conditioning: int = 168, features: int = 3, items: int = 370, embedding: int = 20, hidden: int = 40,
                     layers: int = 3)
    -> (log_likelihood: [N, T]) {
    """The same network in training: it reads the true previous values. The loss is the negative sum of the result."""
    scale = Unsqueeze(SeriesScale(target[:, 0:conditioning], ones([N, conditioning])); axis=1)
    name = Expand(Unsqueeze(Embedding(item; num=items, dim=embedding); axis=1), [N, T, embedding])
    previous = Concat(zeros([N, 1, 1]), Unsqueeze(target[:, 0:T - 1]; axis=2), axis=1)
    y = Concat(previous ./ scale, covariates, name, axis=2)
    for l in 0:layers {
        (y, _, _) = LSTM(y; hidden)
    }
    (mean, spread) = Likelihood(y, Expand(scale, [N, T, 1]); kind=:gaussian)
    error = (Unsqueeze(target; axis=2) - mean) ./ spread
    log_likelihood = (-0.5 * error.^2 .- log(spread) .- 0.9189385332046727)[:, :, 0]
}
```

- **Fidelity:** faithful. The authors did not release the code of the paper; GluonTS notes that its
  version is unrelated to the one in the company's cloud service. We trained a transcription of the
  equations with the sizes of Table 3 on the consumption of 370 customers from January to August
  2014. The export then forecast the first seven days of September, one after the other: error 0.074
  (paper: 0.07), loss of the 90% quantile 0.036. Taking the values of the week before gives 0.092.
  With random weights and given random numbers, all paths agree with a reference that computes one
  path after the other, up to 1e-6 for the normal distribution and exactly for counts.
- **Counts:** the block draws from the negative binomial distribution by adding up its probabilities
  from 0 to `limit`, here 1,000. Larger values cannot occur.
- **Past and future in one loop:** the block reads the past once per path. This is needed for
  missing values, which differ between paths. Without them, reading the past once per series would
  be enough and much faster.
- **Own choice:** the order of the inputs of a step. The sizes with 120 units (`hidden=120`, 5
  product groups) have about 0.30M parameters.
- **Left out:** the weighted choice of windows and the scaling of the features to mean 0 and
  variance 1, which the model expects done.
- **Std ops:** `Reshape`, `Expand`, `Unsqueeze`, `Sum`, `max`, `LSTMCell`, `Stack`, `Split`,
  `Linear`, `Softplus`, `sqrt`, `arange`, `log`, `CumSum`, `Where`, `exp`, `Embedding`, `Concat`,
  `zeros`, `random_normal_like`, `random_uniform_like`, `TopK`, `ones`, `LSTM`.
- **Local layers:** `Repeat`, `SeriesScale`, `Cells` (a step of the stacked LSTM), `Likelihood` and
  `Draw`.
- **ONNX:** both models export with `sinnd-onnx`, with 44,282 parameters each: `DeepAR` has 61 nodes
  around one loop, `DeepARTraining` 115.

## References

- **Paper:** David Salinas, Valentin Flunkert, Jan Gasthaus, "DeepAR: Probabilistic Forecasting with
  Autoregressive Recurrent Networks", 2017, <https://arxiv.org/abs/1704.04110>; journal version with
  Tim Januschowski, International Journal of Forecasting, 2020,
  <https://doi.org/10.1016/j.ijforecast.2019.07.001>
- **Code:** GluonTS,
  <https://github.com/awslabs/gluonts/tree/v0.16.2/src/gluonts/torch/model/deepar>
- **Further reading:** Alexander Alexandrov et al., "GluonTS: Probabilistic Time Series Models in
  Python", 2019, <https://arxiv.org/abs/1906.05264>; electricity data,
  <https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014>
