---
name: EXFormer
authors: [Dinggao Liu, Robert Ślepaczuk, Zhenpeng Tang]
organization: [Fujian Agriculture and Forestry University, University of Warsaw, University of British Columbia]
published: 2025-12-14
field: time-series
tags: [forecasting, finance, exchange-rates, multivariate, covariates, transformer, attention, convolution, squeeze-and-excitation, variable-selection, gru]
parameters:
  EUR/USD, 15 days: 122K
  USD/JPY and GBP/USD, 15 days: 4.35M
license: MIT (data; no code)
sinnd: simplified
---

# EXFormer

EXFormer forecasts how an exchange rate changes on the next day from 28 series of markets and
economy. It weighs the variables anew each day and compares short trends in place of single days.
The gain is doubtful: by the paper's own measure, a forecast of "no change" is about as good or
better.

## Purpose and applications

Exchange rates are hard to forecast; for forty years simple models have rarely been beaten. The
authors combine several known parts to use many related series and to show which of them count. The
target is the return of EUR/USD, USD/JPY and GBP/USD on the next day, as a basis for trading.

It is a study without released code. It is of interest as an example of the parts it combines, and
of the choice of a baseline.

## Key innovations

- **Attention on trends at several scales**: convolutions over 3, 5 and 7 days make the queries and
  keys. So two days match if their surroundings look alike. The idea with one kernel is older; the
  three kernels are new.
- **Weights for the variables on each day**: a softmax over the variables before all other layers.
  It serves as an explanation of the forecast.

## Architecture

Reference variant: EUR/USD, 15 days.

| Stage | Operation | Output shape |
|---|---|---|
| Input | 28 variables, scaled with the training data | `[N, 15, 28]` |
| Variable selector | a linear map per variable, scaled by its share of the day | `[N, 15, 448]` |
| Convolutions | kernels 3, 5 and 7 with ReLU, joined by a linear layer | `[N, 15, 16]` |
| Squeeze and excitation | a gate per feature from its mean over the days | `[N, 15, 16]` |
| Trend attention | three times with queries and keys from convolutions, joined by a linear layer | `[N, 15, 16]` |
| Decoder | network with 64 units, GRU, linear layer on its last state | `[N]` |

The figure and equations show no norms, no sums around the layers and no positions; the GRU gives
the days their order.

## Features

- **Input:** 5 to 30 days of 28 variables: nine exchange rates, three stock indices, six interest
  rates, four commodity indices and six figures of the US economy.
- **Output:** the return of the next day, and the share of each variable on each day.
- **Settings:** found by a search for each pair and length; 1 to 8 heads with 16 to 64 features
  each.
- **Checkpoints:** none. The repository holds only the table of data.

## Compute and data

- **Data:** daily values from May 2010 to August 2024, 80 % for training, 10 % each for validation
  and test.
- **Error in the paper,** in percent of a "random walk", 15 days: EUR/USD 71.5, USD/JPY 55.0,
  GBP/USD 48.7. The Transformer has 48.3, 55.8 and 49.1.
- **What the baseline is:** we computed the same measure on the published table. If the random walk
  means that tomorrow's *return* equals today's, a forecast of 0, so no change of the rate, gets
  48.3, 54.8 and 49.0. The constant results of several models in the paper (48.3 to 49.1) fit this.
  By that reading EXFormer is far worse than "no change" for EUR/USD and equal for the others.
- **Right signs in the paper:** 55.6 %, 59.8 % and 55.0 %. In the test period USD/JPY fell in our
  data on 58.3 % of the days, so always saying "down" comes close.
- **Our run,** the block trained on the table with the settings of the paper: errors 48.3 (mean of
  five starts), 55.2 and 49.4 (three starts); right signs 50.8 %, 47.2 % and 47.1 %; correlation
  with the true returns below 0.1. The model learned nothing useful.
- **Trading test in the paper,** 15 days, without costs: 18.6 %, 25.8 % and 18.4 % gain, with costs
  7.7 %, 19.9 % and 9.2 %. We did not repeat it.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| USD/JPY, GBP/USD | 2025 | 2 heads with 48 features (`heads=2, head_dim=48, hidden=384`) | — |
| Without one part | 2025 | no convolutions, gate, selector or trend attention; for comparison | — |

## Lineage

- **Predecessors:** the [Transformer](transformer.md); [SENet](senet.md) for the gate;
  [TFT](temporal-fusion-transformer.md) also weighs variables on each day; [GRU](gru.md).
- **Compared with:** [Informer](informer.md), [TCN](tcn.md), [LSTM](lstm.md), [GRU](gru.md),
  [MLP](multilayer-perceptron.md), [Chronos](chronos.md), ARIMA.

## Strengths and weaknesses

### Strengths

- Small.
- Shows which variables it uses on each day.
- The data are published, so the results can be checked.

### Weaknesses

- No sign that it beats a forecast of no change, neither in the paper's errors nor in our run.
- No code, and the paper leaves important sizes open.
- One test period of about 370 days, and three pairs.
- The shares explain only the first layer, not the forecast.

## SiNND

```sinnd
import std.nn

layer VariableSelector(x: [N, T, F]; dim: int) -> (y: [N, T, F * dim], share: [N, T, F]) {
    """
    Each variable has a linear map of its own from its value to `dim` features. One linear layer for all variables rates the
    features, and `share`, a softmax over the variables, scales them (equations 5 to 7). It tells which variables count on
    which day.
    """
    param weight: [F, dim]
    param bias: [F, dim]
    h = Unsqueeze(x; axis=3) .* weight .+ bias
    share = Softmax(Linear(h; out=1)[:, :, :, 0]; axis=2)
    y = Rearrange(h .* Unsqueeze(share; axis=3), [N, T, F, dim], [N, T, (F, dim)])
}

layer Along(x: [N, T, I]; out: int, kernel: int) -> (y: [N, T, out]) {
    """A convolution over the days."""
    y = Conv(x'; out, kernel=(kernel,), pad=:same)'
}

layer Reweigh(x: [N, T, D]; reduction: int) -> (y: [N, T, D]) {
    """Weighs the features by their means over all days (equations 10 to 12)."""
    mean = Mean(x; axes=1, keepdims=true)
    gate = Sigmoid(Linear(ReLU(Linear(mean; out=D / reduction, use_bias=false)); out=D, use_bias=false))
    y = x .* gate
}

layer TrendAttention(x: [N, T, D]; heads: int, kernels: (int...)) -> (y: [N, T, D]) {
    """
    Compares short stretches of days in place of single days: convolutions make queries and keys, once for each kernel
    (equations 14 to 17). The values are the same for all.
    """
    v = Linear(x; out=D)
    parts = for kernel in kernels {
        yield ScaledDotProductAttention(Along(x; out=D, kernel), Along(x; out=D, kernel), v; heads)
    }
    y = Linear(Concat(parts..., axis=2); out=D)
}

model EXFormer(x: [N, T, F];
               T: int = 15, F: int = 28, heads: int = 1, head_dim: int = 16, kernels: (int...) = (3, 5, 7), reduction: int = 4,
               hidden: int = 64)
    -> (next: [N], share: [N, T, F]) {
    """
    EXFormer as tuned for EUR/USD with 15 days: the return of the next day from 28 variables, all in units of their deviations.
    USD/JPY and GBP/USD use `heads=2, head_dim=48`.
    """
    let D = heads * head_dim
    (h, share) = VariableSelector(x; dim=D)
    parts = for kernel in kernels {
        yield ReLU(Along(h; out=D, kernel))
    }
    h = Reweigh(Linear(Concat(parts..., axis=2); out=D); reduction)
    h = TrendAttention(h; heads, kernels)
    h = Linear(ReLU(Linear(h; out=hidden)); out=D)
    next = Linear(GRU(h; hidden=D).h; out=1)[:, 0]
}
```

- **Fidelity:** simplified, because there is no code to compare with. The block follows equations 5
  to 19 and Table A.17. It agrees with our PyTorch transcription of the equations within 1e-7, with
  trained weights and with two heads.
- **Our choices where the paper is silent:** the gate has a quarter of the features inside, the
  network of the decoder four times the features and ReLU. The paper writes the convolutions of the
  attention in two dimensions with size `k × 1`; we read them as convolutions over the days. So the
  numbers of parameters are ours, too.
- **Left out:** dropout and training.
- **Std ops:** `Unsqueeze`, `Softmax`, `Linear`, `Rearrange`, `Conv`, `Mean`, `Sigmoid`, `ReLU`,
  `ScaledDotProductAttention`, `Concat`, `GRU`.
- **Local layers:** `VariableSelector`, `Along`, `Reweigh` and `TrendAttention`.
- **ONNX:** exports with `sinnd-onnx`: 94 nodes and 122,002 parameters; 4,353,122 for the other two
  pairs.

## References

- **Paper:** Dinggao Liu, Robert Ślepaczuk, Zhenpeng Tang, "EXFormer: A Multi-Scale Trend-Aware
  Transformer with Dynamic Variable Selection for Foreign Exchange Returns Prediction", 2025,
  <https://arxiv.org/abs/2512.12727>
- **Code:** none; data in <https://github.com/dinggaoliu/EXFormer>
