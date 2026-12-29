---
name: Temporal Fusion Transformer
aliases: [TFT]
authors: [Bryan Lim, Sercan Ö. Arık, Nicolas Loeff, Tomas Pfister]
organization: [University of Oxford, Google Cloud AI]
published: 2019-12-19
venue: International Journal of Forecasting 2021
field: time-series
tags: [forecasting, multi-horizon, attention, lstm, gating, variable-selection, quantiles, interpretable, covariates]
parameters:
  Electricity (160 units, 370 customers): 2.51M
  Traffic (320 units, 440 sensors): 9.87M
  Volatility (160 units, 3 regions): 3.16M
license: Apache-2.0
sinnd: faithful
---

# Temporal Fusion Transformer

The Temporal Fusion Transformer forecasts several steps ahead from inputs of all kinds: facts about
the series, the past, and what is known about the future. It gives quantiles, and shows which
variables and which past hours it relied on.

## Purpose and applications

A shop that plans its sales knows a lot: the store and the article, past sales and prices, and the
holidays and promotions to come. Most networks for forecasts can use only a part of this, or mix
everything in every step. And nobody can tell what they looked at.

The Temporal Fusion Transformer treats the three kinds of input separately and has parts whose
weights can be read. It was tested on electricity, traffic, sales and finance, and is available in
several open libraries.

## Key innovations

- **Gated residual networks** as the building block for everything: a small network behind a gate
  that can shut it. Where the data are few or noisy, whole parts of the model fall silent.
- **Selection of variables**: every variable is turned into a vector, and a network weighs them anew
  for each example and hour. The weights say what mattered.
- **Facts about the series** act in four places: selection of variables, start of the LSTM's two
  states, and once more before the attention.
- **Attention with one set of values**: heads differ in where they look, not in what they read.
  Their mean is a single pattern over the past that can be interpreted.
- **LSTM before the attention**: it handles neighboring hours and makes position encodings
  unnecessary.

## Architecture

Reference variant: electricity, one week back and one day ahead (Table 1).

| Stage | Operation | Output shape |
|---|---|---|
| Input | consumption; hour, weekday and time for past and future; the customer | `[N, 168]`, `[N, 192, 3]`, `[N]` |
| Variables | a linear layer or a table for each | `[N, 168, 4, 160]`, `[N, 24, 3, 160]`, `[N, 1, 160]` |
| Facts | selection, then four gated residual networks | 4 times `[N, 160]` |
| Selection | weighted sum of the variables of each hour | `[N, 168, 160]`, `[N, 24, 160]` |
| LSTMs | one for the past, one for the future that takes over its states | `[N, 192, 160]` |
| Enrichment | gated residual network that also reads the facts | `[N, 192, 160]` |
| Attention | 4 heads, only to earlier hours, mean of the heads | `[N, 192, 160]` |
| Last network | gated residual network | `[N, 192, 160]` |
| Output | linear layer for the 10%, 50% and 90% quantiles of the last 24 hours | `[N, 24, 3]` |

Each stage has a gated shortcut with layer normalization, one of them around everything behind the
LSTMs.

## Features

- **Input:** facts about the series, values known for past and future, values known only for the
  past; numbers and categories.
- **Output:** all steps at once, three quantiles each; weights of the variables and of the past
  hours.
- **Fixed** are the variables. The lengths of past and future are free in the block, but the authors
  train for one pair.
- **Scaling:** numbers have mean 0 and variance 1, for electricity per customer.
- **Checkpoints:** none by the authors. Implementations are in PyTorch Forecasting, Darts and
  NeuralForecast.

## Compute and data

- **Training data:** electricity (370 customers), traffic (440 sensors), sales of a grocery chain
  (130,000 combinations of article and store), volatility of stock indices. 500,000 examples are
  drawn per data set, 100,000 for volatility.
- **Training cost:** a little over 6 hours on one V100 for electricity, 52 minutes per epoch.
- **Loss of the 50% quantile**, best other method in brackets: electricity 0.055 (0.059), traffic
  0.095 (0.105), volatility 0.039 (0.042), sales 0.354 (0.379).
- **Loss of the 90% quantile:** electricity 0.027 (0.034), traffic 0.070 (0.075), volatility 0.020
  (0.021), sales 0.147 (0.152).
- **Without a part** the loss rises, most without attention or without the LSTMs. For electricity,
  however, the loss of the median is lower without the LSTMs.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Traffic, sales, volatility | 2019 | 320, 240 and 160 units; other variables and lengths | — |
| MQ-RNN | 2017 | also quantiles for all steps at once, with an LSTM and small networks | [MQ-RNN](mq-rnn.md) |
| Informer | 2020 | long horizons, sparse attention, no facts about the series | [Informer](informer.md) |
| N-HiTS | 2022 | linear layers for different time scales | [N-BEATS](n-beats.md) |

## Lineage

- **Predecessors:** [MQ-RNN](mq-rnn.md) for quantiles of all steps; the
  [Transformer](transformer.md); the [LSTM](lstm.md) as encoder and decoder; gated linear units.
- **Compared with:** [DeepAR](deepar.md), [deep state space models](deep-state-space.md) and
  [MQ-RNN](mq-rnn.md); its loss is lower wherever they were compared.

## Strengths and weaknesses

### Strengths

- Uses everything that is known, each kind in its own way.
- Shows which variables and hours counted.
- Quantiles without assumptions about the distribution.
- One pass for all steps.

### Weaknesses

- Many parts, and slow to train: 6 hours for electricity.
- Attention and LSTMs over the whole past; long pasts are expensive.
- The set of variables is built in.
- Quantiles are predicted on their own and may cross.
- Weights show what the model used, not what causes what.

## SiNND

```sinnd
import std.nn

layer Gated(x: [S..., I]; out: int) -> (y: [S..., out]) {
    """A linear layer whose outputs can be shut one by one (equation 5)."""
    y = Linear(x; out) .* sigmoid(Linear(x; out))
}

layer AddNorm(x: [S..., D], y: [S..., D]) -> (z: [S..., D]) {
    z = LayerNorm(x + y; eps=1e-3)
}

layer GatedResidual(x: [S..., I], context = nothing; hidden: int, out: int = nothing)
    -> (y: [S..., ifelse(isnothing(out), I, out)]) {
    """
    The gated residual network (equations 2 to 4). `context` says more about the series. With `out` the shortcut
    is a linear layer.
    """
    h = Linear(x; out=hidden)
    if !isnothing(context) {
        h = h .+ Linear(context; out=hidden, use_bias=false)
    }
    h = Linear(ELU(h); out=hidden)
    if isnothing(out) {
        y = AddNorm(x, Gated(h; out=I))
    } else {
        y = AddNorm(Linear(x; out), Gated(h; out))
    }
}

layer Selection(x: [S..., V, D], context = nothing) -> (y: [S..., D], weights: [S..., V]) {
    """Weighs the `V` variables anew for every example and time step (equations 6 to 8)."""
    weights = Softmax(GatedResidual(Reshape(x, [S..., V * D]), context; hidden=D, out=V))
    parts = for v in 0:V {
        yield GatedResidual(x[..., v, :]; hidden=D)
    }
    y = Sum(Stack(parts..., axis=-2) .* Unsqueeze(weights; axis=-1); axes=-2)
}

layer Attention(x: [N, T, D]; heads: int) -> (y: [N, T, D], weights: [N, T, T]) {
    """All heads read the same values, so that their mean weights say what counted (equations 13 to 16)."""
    let size = D / heads
    value = Linear(x; out=size, use_bias=false)
    q = Rearrange(Linear(x; out=D, use_bias=false), [N, T, (heads, size)], [N, heads, T, size])
    k = Rearrange(Linear(x; out=D, use_bias=false), [N, T, (heads, size)], [N, heads, T, size])
    weights = Mean(Softmax(q * k' / sqrt(size) .+ CausalMask(rows=T)); axes=1)
    y = Linear(weights * value; out=D, use_bias=false)
}

layer Fusion(constants: [N, S, D], past: [N, C, P, D], future: [N, K, F, D]; heads: int, quantiles: int)
    -> (forecast: [N, K, quantiles], attention: [N, K, C + K],
        constant_weights: [N, S], past_weights: [N, C, P], future_weights: [N, K, F]) {
    """The network behind the inputs (figure 2). Every variable has been turned into `D` numbers."""
    (about, constant_weights) = Selection(constants)
    for_selection = Unsqueeze(GatedResidual(about; hidden=D); axis=1)
    for_enrichment = Unsqueeze(GatedResidual(about; hidden=D); axis=1)
    h = GatedResidual(about; hidden=D)
    c = GatedResidual(about; hidden=D)
    (past, past_weights) = Selection(past, for_selection)
    (future, future_weights) = Selection(future, for_selection)
    (seen, h, c) = LSTM(past, h, c; hidden=D)
    (coming, _, _) = LSTM(future, h, c; hidden=D)
    local = AddNorm(Concat(past, future, axis=1), Gated(Concat(seen, coming, axis=1); out=D))
    enriched = GatedResidual(local, for_enrichment; hidden=D)
    (y, attention) = Attention(enriched; heads)
    y = AddNorm(enriched, Gated(y; out=D))
    y = AddNorm(local, Gated(GatedResidual(y; hidden=D); out=D))
    forecast = Linear(y[:, C:end]; out=quantiles)
    attention = attention[:, C:end]
}

layer Numbers(x: [N, T, V]; hidden: int) -> (y: [N, T, V, hidden]) {
    """A linear layer of its own for each numeric variable."""
    parts = for v in 0:V {
        yield Linear(x[:, :, v:v + 1]; out=hidden)
    }
    y = Stack(parts..., axis=2)
}

layer Categories(@dtype(:int64) x: [S..., V]; sizes: (int...), hidden: int) -> (y: [S..., V, hidden]) {
    """A table of its own for each variable that names one of several cases."""
    parts = for (v, size) in enumerate(sizes) {
        yield Embedding(x[..., v]; num=size, dim=hidden)
    }
    y = Stack(parts..., axis=-2)
}

model TemporalFusionTransformer(target: [N, C], known: [N, T, 3], @dtype(:int64) customer: [N];
                                customers: int = 370, hidden: int = 160, heads: int = 4, quantiles: int = 3)
    -> (forecast: [N, T - C, quantiles], attention: [N, T - C, T],
        past_weights: [N, C, 4], future_weights: [N, T - C, 3]) {
    """
    The network for electricity (table 1): one week of hours before, one day ahead. `known` holds hour, day of the week and hours since the
    start for all `T` hours. All numbers have mean 0 and variance 1 for each customer. The last three outputs show what the network looked at.
    """
    known = Numbers(known; hidden)
    past = Concat(known[:, 0:C], Numbers(Unsqueeze(target; axis=2); hidden), axis=2)
    constants = Categories(Unsqueeze(customer; axis=1); sizes=(customers,), hidden)
    (forecast, attention, _, past_weights, future_weights) =
        Fusion(constants, past, known[:, C:end]; heads, quantiles)
}

model TemporalFusionTransformerVolatility(seen: [N, C, 2], days: [N, T], @dtype(:int64) calendar: [N, T, 4],
                                          @dtype(:int64) region: [N];
                                          regions: int = 3, cases: (int...) = (5, 31, 53, 12), hidden: int = 160,
                                          heads: int = 1, quantiles: int = 3)
    -> (forecast: [N, T - C, quantiles], attention: [N, T - C, T],
        past_weights: [N, C, 7], future_weights: [N, T - C, 5]) {
    """
    The network for the volatility of stock indices: 252 trading days before, 5 ahead. `seen` holds the return of the
    day and the logarithm of the volatility, `calendar` the day of the week, day of the month, week and month.
    """
    known = Concat(Numbers(Unsqueeze(days; axis=2); hidden), Categories(calendar; sizes=cases, hidden), axis=2)
    observed = Numbers(seen; hidden)
    past = Concat(observed[:, :, 0:1], known[:, 0:C], observed[:, :, 1:2], axis=2)
    constants = Categories(Unsqueeze(region; axis=1); sizes=(regions,), hidden)
    (forecast, attention, _, past_weights, future_weights) =
        Fusion(constants, past, known[:, C:end]; heads, quantiles)
}
```

- **Fidelity:** faithful to the authors' TensorFlow code. We trained a transcription in PyTorch on
  the consumption of 370 customers in 2014, split as in the code, with 6 epochs in batches of 256.
  The export then forecast every hour of the seven test days for 369 customers: loss of the 50%
  quantile 0.055, of the 90% quantile 0.028 (paper: 0.055 and 0.027). Taking the values of the week
  before gives 0.093 for the median.
- **What it looked at:** for the coming day the hour of the day counts 71%, for the past 48%, and
  the consumption 31%. The first hour of a day attends most to the same hour 1, 2, 3 and 6 days
  before. The paper reports the same: the hour counts most, and attention repeats daily.
- **Both models** agree with the transcription for random weights and different lengths within 1e-6,
  including all weights they show.
- **Parameters:** the code uses the LSTM for GPUs, which has two bias vectors like the one of `std`.
  The one for CPUs has only one and thus 1,280 parameters less.
- **Volatility** has categories that depend on the data: 5 weekdays, 31 days, 53 weeks, 12 months
  and 3 regions here. Sales need further variables and are not shown.
- **Left out:** dropout, scaling and the draw of examples.
- **Std ops:** `Linear`, `sigmoid`, `LayerNorm`, `ELU`, `Softmax`, `Reshape`, `Sum`, `Stack`,
  `Unsqueeze`, `Rearrange`, `Mean`, `CausalMask`, `LSTM`, `Concat`, `Embedding`.
- **Local layers:** `Gated`, `AddNorm`, `GatedResidual`, `Selection`, `Attention`, `Fusion`
  (everything behind the inputs), `Numbers` and `Categories`.
- **ONNX:** both models export with `sinnd-onnx`: `TemporalFusionTransformer` with 423 nodes and
  2,505,803 parameters, `TemporalFusionTransformerVolatility` with 522 and 3,155,588.

## References

- **Paper:** Bryan Lim, Sercan Ö. Arık, Nicolas Loeff, Tomas Pfister, "Temporal Fusion Transformers
  for Interpretable Multi-horizon Time Series Forecasting", International Journal of Forecasting
  37(4), 2021, <https://arxiv.org/abs/1912.09363>
- **Code:** <https://github.com/google-research/google-research/tree/master/tft>
- **Further reading:** electricity data,
  <https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014>
