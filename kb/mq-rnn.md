---
name: MQ-RNN
aliases: [MQ-CNN, MQ-Forecaster, Multi-horizon Quantile Recurrent Forecaster]
authors: [Ruofeng Wen, Kari Torkkola, Balakrishnan Narayanaswamy, Dhruv Madeka]
organization: [Amazon]
published: 2017-11-29
venue: NIPS 2017 Time Series Workshop
field: time-series
tags: [forecasting, probabilistic-forecasting, quantile-regression, multi-horizon, sequence-to-sequence, lstm, dilated-convolution, forking-sequences]
parameters:
  MQ-CNN (GluonTS, 24 hours): 99.7K
  MQ-RNN (GluonTS, 24 hours): 160.2K
license: Apache-2.0 (GluonTS)
sinnd: faithful
---

# MQ-RNN

MQ-RNN forecasts several quantiles for all future steps at once. It does not assume a kind of
distribution and does not feed its own forecasts back. In training it makes a forecast from every
point of a series in one pass, which makes learning fast and stable.

## Purpose and applications

Whoever orders goods or buys power needs to know not only the most likely demand but also how high
it may get. Models such as [DeepAR](deepar.md) assume a distribution and draw values step by step.
If the assumption is wrong, so are the limits, and errors add up over many steps.

MQ-RNN predicts the wanted quantiles directly, for example the values that will not be exceeded in
50% and 90% of the cases, for each of the next 52 weeks. It was built for demand at Amazon and also
takes what is known about the future, such as holidays and promotions. With a convolution in place
of the LSTM it is called MQ-CNN.

## Key innovations

- **Quantiles instead of a distribution**: the loss for the quantile `q` counts an error by `q` if
  the forecast was too low and by `1 - q` if it was too high. Its best answer is the quantile.
- **All horizons at once**: the decoder is not recurrent. A global network writes a context for
  every future step, and a small local network with shared weights turns it into quantiles.
- **Known future**: the features of the coming steps go into both networks. The local one sees those
  of its own step, so a promotion causes a peak at the right day.
- **Forking sequences**: a decoder sits at every time step of the encoder, always with the same
  weights. One pass over a series trains the forecasts from all its points instead of a single one.
- **Lagged values**: each step of the encoder also reads the values of the last 52 weeks or 168
  hours. This helped more than connections between distant states.

## Architecture

Reference variant: the price of electricity for the next 24 hours, as in the GEFCom2014 competition.

| Stage | Operation | Output shape |
|---|---|---|
| Input | one week of prices, the week before it, 6 features for the past and the next day | `[N, 168]`, `[N, 168]`, `[N, 192, 6]` |
| Lagged values | each hour with the 168 hours before it, and its features | `[N, 168, 175]` |
| Encoder | LSTM with 30 units | `[N, 168, 30]` |
| Global network | last state and the features of the next 24 hours | `[N, 25, 10]` |
| Local network | context of the hour, common context, features of the hour | `[N, 24, 5]` |
| Output | quantiles 0.01, 0.25, 0.5, 0.75 and 0.99 | `[N, 24, 5]` |

In training the two networks run on the states of all 168 hours.

**The version in GluonTS**, an open library by the same company, is simpler. The encoder of `MQCNN`
has three dilated causal convolutions with 30 channels and passes on the series itself as well; the
one of `MQRNN` is a GRU that reads in both directions. The decoder is a single linear layer with
softplus for all hours. The quantiles are the lowest one plus steps that cannot be negative, so they
never cross.

## Features

- **Input:** past values, features of the past and of the future, features of the series itself.
- **Output:** any set of quantiles for every future step.
- **No drawing**: one pass gives the whole forecast.
- **New products** can be forecast from their features alone.
- **Encoder** as wished: LSTM, LSTM with a summary of earlier states, or dilated convolutions as in
  [WaveNet](wavenet.md), as long as it only looks back.
- **Checkpoints:** none.

## Compute and data

- **Training data:** weekly demand of about 60,000 products at Amazon from 2012 to 2017; prices and
  load from the GEFCom2014 competition.
- **Training cost:** not reported.
- **Demand at Amazon:** the paper shows results only as curves without units. MQ-RNN is better than
  the same network with a distribution, without forking, or with a recurrent decoder. The
  convolutional encoder is best, then the LSTM with lagged values.
- **GEFCom2014 price**, average quantile loss: 2.63; the winner of the competition had 2.72.
  **Load:** 7.43 against 7.45.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| MQ-RNN lag | 2017 | the encoder also reads many past values at each step | — |
| MQ-RNN narx | 2017 | a linear layer sums up the last states | — |
| MQ-CNN | 2017 | dilated causal convolutions as encoder | — |
| MQ-CNN and MQ-RNN in GluonTS | 2019 | a single decoder layer; in later versions quantiles that never cross | — |
| MQTransformer | 2020 | attention between past and future, and to earlier forecasts, so that forecasts jump less from week to week | — |
| Temporal Fusion Transformer | 2019 | quantiles for all steps with attention and selection of features | [Temporal Fusion Transformer](temporal-fusion-transformer.md) |

## Lineage

- **Predecessors:** encoder and decoder of [sequence-to-sequence](seq2seq.md) models, quantile
  regression (Koenker, 1978), [WaveNet](wavenet.md), [DeepAR](deepar.md).
- **Successors:** MQTransformer, the [Temporal Fusion Transformer](temporal-fusion-transformer.md)
  and most later networks that forecast all steps at once.

## Strengths and weaknesses

### Strengths

- No assumption about the distribution, and exactly the quantiles that are needed.
- Fast forecasts without drawing and without errors that add up.
- Uses all points of a series in training.
- Reacts to events that are known in advance.

### Weaknesses

- The quantiles of each step stand alone. The uncertainty of a sum over several steps cannot be
  derived from them.
- In the paper's form a higher quantile can come out below a lower one.
- Number of steps and quantiles are fixed in training.
- The paper leaves out most sizes, and its main data are not public.

## SiNND

```sinnd
import std.nn

layer Windows(x: [N, R, C]; first: int, count: int, length: int) -> (y: [N, count, length, C]) {
    """`count` cuts of `length` rows. The first starts at row `first`, each further one a row later."""
    rows = Unsqueeze(arange(count); axis=1) .+ arange(length) .+ first
    y = Gather(x, rows; axis=1)
}

# --- MQ-RNN of the paper ---

layer Encoder(x: [N, T, C]; hidden: int, summary: int) -> (h: [N, T, hidden]) {
    """An LSTM; with a `summary`, a linear layer over this many earlier states as well (NARX, section 3.4)."""
    (h, _, _) = LSTM(x; hidden)
    if summary > 0 {
        h = Conv(h'; out=hidden, kernel=summary + 1, pad=(summary, 0))'
    }
}

layer Decoder(h: [N, F, H], future: [N, F, K, C]; context: int, local_hidden: int, quantiles: int)
    -> (y: [N, F, K, quantiles]) {
    """
    The global network sees everything and writes a context for each hour to come and one for all of them. The local
    network turns them into quantiles, hour by hour with the same weights (section 3.2).
    """
    everything = Concat(h, Rearrange(future, [N, F, K, C], [N, F, (K, C)]), axis=2)
    contexts = ReLU(Linear(everything; out=(K + 1) * context))
    contexts = Rearrange(contexts, [N, F, (hours, context)], [N, F, hours, context])
    common = Expand(contexts[:, :, K:end], [N, F, K, context])
    y = ReLU(Linear(Concat(contexts[:, :, 0:K], common, future, axis=3); out=local_hidden))
    y = Linear(y; out=quantiles)
}

model MQRNN(earlier: [N, lags], target: [N, T], known: [N, T + K, features];
            K: int = 24, lags: int = 168, features: int = 6, hidden: int = 30, summary: int = 0, context: int = 10,
            local_hidden: int = 30, quantiles: int = 5, forks: int = 1)
    -> (forecasts: [N, forks, K, quantiles]) {
    """
    Quantiles of the next `K` values, in the setting for the price of electricity in GEFCom2014. `known` holds what
    is known about past and future hours, and every hour reads the values of the `lags` hours before it. Training forecasts from all `T` hours at once, with `forks` = T.
    """
    values = Windows(Unsqueeze(Concat(earlier, target, axis=1); axis=2); first=0, count=T, length=lags + 1)[..., 0]
    h = Encoder(Concat(values, known[:, 0:T], axis=2); hidden, summary)
    future = Windows(known; first=T - forks + 1, count=forks, length=K)
    forecasts = Decoder(h[:, T - forks:end], future; context, local_hidden, quantiles)
}

model QuantileLoss(forecasts: [N, F, K, Q], target: [N, F, K], counted: [N, F, K];
                   levels: (float...) = (0.01, 0.25, 0.5, 0.75, 0.99))
    -> (loss: []) {
    """The loss of section 3.1. `counted` is 0 for hours after the end of the data."""
    error = Unsqueeze(target; axis=3) .- forecasts
    loss = Sum(max(const(levels) .* error, (const(levels) .- 1.0) .* error) .* Unsqueeze(counted; axis=3))
}

# --- MQ-CNN and MQ-RNN of GluonTS ---

layer MeanScale(z: [N, T], observed: [N, T]) -> (scale: [N, 1]) {
    """The mean size of the known values of each series; for a series without any, the mean of all series."""
    count = Sum(observed; axes=1, keepdims=true)
    total = Sum(abs(z) .* observed; axes=1, keepdims=true)
    scale = Where(total .> 0.0, total ./ max(count, 1.0), Sum(total) ./ max(Sum(count), 1.0))
    scale = max(scale, 1e-10)
}

model MQCNN(target: [N, T], observed: [N, T], known: [N, T + K, features], @dtype(:int64) item: [N];
            K: int = 24, features: int = 4, items: int = 1, embedding: int = 1,
            encoder: enum(:convolution, :gru) = :convolution, channels: int = 30, kernels: (int...) = (7, 3, 3),
            dilations: (int...) = (1, 3, 9), hidden: int = 50, width: int = 30, quantiles: int = 11,
            scaling: bool = false, forks: int = 1)
    -> (forecasts: [N, forks, K, quantiles]) {
    """
    The estimators of GluonTS with their default sizes for hourly data. The decoder is a single layer for all hours,
    and the quantiles are sums of steps, so that they never cross.
    """
    if scaling {
        scale = MeanScale(target, observed)
    } else {
        scale = ones([N, 1])
    }
    z = Unsqueeze(target ./ scale; axis=2)
    fixed = Concat(Embedding(item; num=items, dim=embedding), log(scale), axis=1)
    fixed = Expand(Unsqueeze(fixed; axis=1), [N, T, embedding + 1])
    x = Concat(z, fixed, known[:, 0:T], Unsqueeze(observed; axis=2), axis=2)
    if encoder == :convolution {
        h = x'
        for (kernel, dilation) in zip(kernels, dilations) {
            h = ReLU(Conv(h; out=channels, kernel, dilation, pad=(dilation * (kernel - 1), 0)))
        }
        h = Concat(h', z, axis=2)
    } else {
        (h, _) = GRU(x; hidden, direction=:bidirectional)
    }
    future = Windows(known; first=T - forks + 1, count=forks, length=K)
    everything = Concat(h[:, T - forks:end], Rearrange(future, [N, F, K, C], [N, F, (K, C)]), axis=2)
    y = Rearrange(Softplus(Linear(everything; out=K * width)), [N, F, (K, width)], [N, F, K, width])
    forecasts = CumSum(Concat(Linear(y; out=1), ReLU(Linear(y; out=quantiles - 1)), axis=3); axis=3)
}
```

- **Fidelity:** `MQCNN` is faithful to the estimators of GluonTS 0.16.2 with their default sizes,
  for hourly data with 24 hours of forecast; `encoder=:gru` gives `MQRNNEstimator`. With random
  weights both agree with a transcription of that code within 5e-7, with and without scaling and for
  one or all forks.
- **The paper's network:** `MQRNN` has its structure, features and stated sizes (30 units, 168
  hours, 168 lagged values, 5 quantiles). The paper does not say how large the global and the local
  network are; the block gives each step a context of 10 values and the local network 30 units. We
  trained it on the price data of GEFCom2014 from scratch for each of the 12 forecast days, with the
  training length chosen on the three trial tasks. The export reaches an average quantile loss of
  3.37 (paper: 2.63); the prices of the day before as forecast have 6.76. With random weights it
  agrees with a reference after the paper within 1e-7, and every fork equals a forecast made at that
  time.
- **Looking ahead in GluonTS:** the GRU reads in both directions. In training, earlier forks
  therefore see values that come after them. In use, the backward part has read only the last step.
- **Left out:** the interpolation of 99 quantiles from 5, which the competition asked for, features
  of the series in `MQRNN`, and the features for the calendar, which the models take as input.
- **Std ops:** `Unsqueeze`, `arange`, `Gather`, `LSTM`, `Conv`, `Concat`, `Rearrange`, `ReLU`,
  `Linear`, `Expand`, `Sum`, `max`, `const`, `abs`, `Where`, `ones`, `Embedding`, `log`, `GRU`,
  `Softplus`, `CumSum`.
- **Local layers:** `Windows` (cuts for all forks), `Encoder`, `Decoder` and `MeanScale`.
- **ONNX:** all models export with `sinnd-onnx`: `MQRNN` has 69,555 parameters and 78 nodes, `MQCNN`
  99,672 and 60, `QuantileLoss` 13 nodes.

## References

- **Paper:** Ruofeng Wen, Kari Torkkola, Balakrishnan Narayanaswamy, Dhruv Madeka, "A Multi-Horizon
  Quantile Recurrent Forecaster", NIPS 2017 Time Series Workshop, <https://arxiv.org/abs/1711.11053>
- **Code:** GluonTS, <https://github.com/awslabs/gluonts/tree/v0.16.2/src/gluonts/mx/model/seq2seq>
- **Further reading:** Carson Eisenach, Yagna Patel, Dhruv Madeka, "MQTransformer: Multi-Horizon
  Forecasts with Context Dependent and Feedback-Aware Attention", 2020,
  <https://arxiv.org/abs/2009.14799>
