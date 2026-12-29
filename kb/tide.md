---
name: TiDE
aliases: [Time-series Dense Encoder]
authors: [Abhimanyu Das, Weihao Kong, Andrew Leach, Shaan Mathur, Rajat Sen, et al.]
organization: [Google Research, Google Cloud, "University of California, San Diego"]
published: 2023-04-17
venue: TMLR 2023
field: time-series
tags: [forecasting, mlp, encoder-decoder, covariates, residual, channel-independence, long-horizon]
parameters:
  TiDE (ETTh1, 96 steps ahead, script): 7.85M
  TiDE (ETTh1, 720 steps ahead, script): 5.69M
  TiDE (electricity, 96 steps ahead): 11.9M
compute:
  TiDE (7 series): 57.1 MMACs @ 720 back, 96 ahead
license: Apache-2.0
sinnd: faithful
---

# TiDE

TiDE forecasts long horizons with fully connected residual blocks. It reads the past of one series
together with everything that is known about past and future steps, such as the calendar or
promotions. A linear layer runs alongside, so it is never weaker than a linear model.

## Purpose and applications

Linear models are fast and strong for long horizons, but they cannot use known facts about the
future, and they cannot learn anything nonlinear. TiDE adds both and stays nearly as fast.

The authors also give a reason why linear models are so good. For data from a linear dynamical
system the simplest linear form of TiDE is proven to be nearly optimal, under some assumptions,
while LSTMs and Transformers do worse in a test with such data.

It is used for demand forecasts, energy, traffic and weather. The paper shows it on seven benchmarks
and on the sales of Walmart (M5).

## Key innovations

- **Residual block**: two layers with ReLU, a linear layer around them and layer normalization. All
  parts of the network consist of it.
- **Fewer features per step**: a small block reduces what is known about a step to 4 numbers.
  Without this, 720 past steps with 26 numbers each would flood the first layer.
- **Decoder per step**: after the dense decoder each future step gets a vector of its own. A last
  small block reads it together with the known facts of just this step. A holiday thus acts directly
  on its day.
- **Linear layer from past to future** beside everything else, as in the plain linear model.
- **One series at a time**: all series share the weights, and a learned vector tells them apart.

## Architecture

Reference variant: ETTh1, 7 series, 720 hours back, 96 hours ahead, 512 hidden units, as in the
authors' script.

| Stage | Operation | Output shape |
|---|---|---|
| Input | scaled values; 26 numbers and a class for each past and future hour | `[N, 720, 7]`, `[N, 816, 26]`, `[N, 816]` |
| Normalization | mean 0 and deviation 1 for each window and series, learned scale and shift | `[N, 7, 720]` |
| Known facts | class as 4 numbers; block with 64 units reduces each hour to 4 numbers | `[N, 816, 4]` |
| Joined | past, 3,264 numbers for the known facts, 16 for the series | `[N, 7, 4000]` |
| Encoder | one block with 512 units | `[N, 7, 512]` |
| Decoder | one block with 512 units; 32 numbers for each future hour | `[N, 7, 96, 32]` |
| Decoder per step | with the 4 numbers of the hour, block with 16 units | `[N, 7, 96, 1]` |
| Output | plus a linear layer from the past, scaled back | `[N, 96, 7]` |

The 26 numbers are minute, hour, day of the month, of the week and of the year, month and week, each
between about -0.5 and 0.5; the distances in days to 18 holidays; and one free column.

## Features

- **Known future:** numbers and classes per step, the same for all series in this code.
- **Traits** of a series, such as shop or product, can join the encoder input. The paper uses them
  for M5; the released code only has the learned vector.
- **Input and output:** any number of series of the same kind. Window and horizon are fixed.
- **Options:** layer normalization and the normalization per window can be switched off, and are for
  some data sets.
- **Checkpoints:** none. TiDE is part of Google Cloud's Vertex AI, NeuralForecast and Darts.

## Compute and data

- **Data:** ETT (4 sets), weather, electricity, traffic; M5.
- **Training:** squared error, Adam with a cosine schedule for the rate, up to 100 epochs. For M5
  the loss is that of a negative binomial distribution with extra zeros.
- **ETTh1**, squared error for 96, 192, 336 and 720 hours: 0.375, 0.412, 0.435 and 0.454; PatchTST
  (corrected) 0.379, 0.413, 0.435 and 0.446.
- **Traffic**, 96 to 720 hours: 0.336 to 0.386, PatchTST 0.360 to 0.432. **Weather:** 0.166 to
  0.313, PatchTST 0.149 to 0.314.
- **M5** (WRMSSE): 0.611 with all extra data, 0.637 with the date only; DeepAR 0.789, PatchTST
  0.976.
- **Speed:** about ten times faster than PatchTST at inference on electricity data. PatchTST ran out
  of memory from 1,440 past steps on.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| TiDE without extra data | 2023 | only the date | — |
| Linear TiDE | 2023 | no activations; used for the proof | — |
| TSMixer-Ext | 2023 | mixes steps and features in turn, several variables at once | [TSMixer](tsmixer.md) |
| N-HiTS | 2022 | stacked blocks for one series, each for another resolution | [N-BEATS](n-beats.md) |
| TimeXer | 2024 | Transformer whose helpers are other series | [iTransformer](itransformer.md) |

## Lineage

- **Predecessors:** [DLinear](dlinear.md) and its linear layer over time; [N-BEATS](n-beats.md) for
  forecasts by dense layers; [PatchTST](patchtst.md) for handling each series alone; RevIN for the
  normalization per window.
- **Compared with:** [PatchTST](patchtst.md), N-HiTS (in [N-BEATS](n-beats.md)),
  [DLinear](dlinear.md), [FEDformer](fedformer.md), [Autoformer](autoformer.md),
  [Informer](informer.md), [Pyraformer](pyraformer.md), [DeepAR](deepar.md) and [S4](s4.md).
- **Successors:** part of the authors went on to [TimesFM](timesfm.md), a pre-trained decoder for
  time series.

## Strengths and weaknesses

### Strengths

- Uses known facts about the future and traits, unlike PatchTST and the linear models.
- Fast, and the cost grows only linearly with window and horizon.
- Best results of its time on traffic, on a par with PatchTST on most other data.

### Weaknesses

- Series do not see each other.
- With a short past it loses its strength: with 96 steps iTransformer reports 0.479 for it on ETTh1,
  96 hours, and 0.386 for itself.
- Many settings, tuned anew for each data set.
- A new window or horizon needs a new training run.
- The layers are large: the first one reads 4,000 numbers at once.

## SiNND

```sinnd
import std.nn

layer DenseBlock(x: [B..., I]; hidden: int, out: int) -> (y: [B..., out]) {
    """Two linear layers, a linear layer around them, and a layer normalization of the sum (figure 1, right)."""
    y = LayerNorm(Linear(ReLU(Linear(x; out=hidden)); out) + Linear(x; out); eps=1e-3)
}

model TiDE(past: [N, window, series], past_time: [N, window, covariates], future_time: [N, horizon, covariates],
           @dtype(:int64) past_kind: [N, window], @dtype(:int64) future_kind: [N, horizon];
           window: int = 720, horizon: int = 96, series: int = 7, covariates: int = 26, kinds: int = 1,
           small: int = 4, project: int = 64, hidden: int = 512, layers: int = 1, decoder_dim: int = 32,
           last_hidden: int = 16)
    -> (forecast: [N, horizon, series]) {
    """
    TiDE for the hourly data of a transformer (ETTh1): 30 days of the past give the next four days. Every series is
    forecast on its own, from its past, a learned vector that stands for it, and what is known about each past and
    future step: 7 calendar numbers, the distances to 18 holidays, one free column and one free class.
    """
    param gain: [series]
    param shift: [series]
    mean = Mean(past; axes=1, keepdims=true)
    std = sqrt(Mean((past .- mean).^2; axes=1, keepdims=true))
    std = Where(std .== 0.0, 1.0, std)
    x = ((past .- mean) ./ std .* gain .+ shift)'

    let kind = Embedding(; num=kinds, dim=4)
    let reduce = DenseBlock(; hidden=project, out=small)
    before = reduce(Concat(past_time, kind(past_kind), axis=2))
    after = reduce(Concat(future_time, kind(future_kind), axis=2))
    past_facts = Rearrange(before, [N, window, small], [N, (small, window)])
    future_facts = Rearrange(after, [N, horizon, small], [N, (small, horizon)])
    facts = Unsqueeze(Concat(past_facts, future_facts, axis=1); axis=1)
    param identity: [series, 16]

    facts = Expand(facts, [N, series, small * (window + horizon)])
    h = Concat(x, facts, Expand(identity, [N, series, 16]), axis=2)
    for _ in 0:layers {
        h = DenseBlock(h; hidden, out=hidden)
    }
    for i in 0:layers {
        h = DenseBlock(h; hidden, out=ifelse(i == layers - 1, decoder_dim * horizon, hidden))
    }
    steps = Rearrange(h, [N, series, (decoder_dim, horizon)], [N, series, horizon, decoder_dim])
    steps = Concat(steps, Expand(Unsqueeze(after; axis=1), [N, series, horizon, small]), axis=3)
    y = Squeeze(DenseBlock(steps; hidden=last_hidden, out=1); axis=3) + Linear(x; out=horizon)
    forecast = (y' .- shift) ./ (gain .+ 1e-7) .* std .+ mean
}
```

- **Fidelity:** faithful to the authors' code. We trained a transcription with the settings of their
  script and the same 26 numbers. ETTh1, 96 hours: 0.376 for all three random starts (paper: 0.375).
  The export gives the same numbers. Our runs took 4 windows per step, the authors take one. The
  falling rate matters: with a fixed one and 16 windows per step the result was 0.393 to 0.397.
- **Export against transcription:** within 2e-6 for random weights, for the size of the script and
  for a smaller one with several blocks and three classes. One test series was constant, which the
  code treats apart.
- **Shape of the data:** the code takes one window per step and all its series as the batch. The
  block takes any number of windows with all their series.
- **Paper and script differ** for ETTh1: the paper names 256 units and 2 encoder and 2 decoder
  layers for all horizons, the script 512 units for 96 and 192 hours. Its setting `num_layers=2`
  builds one block each, as the last size of the list is an output. `layers` counts blocks here.
- **26 numbers:** 7 for the date, 18 for the holidays and a column of zeros that the code adds if
  there are no other data. In the same way it adds a class that is always 0.
- **Std ops:** `LayerNorm`, `Linear`, `ReLU`, `Mean`, `sqrt`, `Where`, `Embedding`, `Concat`,
  `Rearrange`, `Unsqueeze`, `Expand`, `Squeeze`.
- **Local layers:** `DenseBlock` (the residual block).
- **ONNX:** exports with `sinnd-onnx`: 106 nodes and 7,853,746 parameters, as many as in the code.

## References

- **Paper:** Abhimanyu Das, Weihao Kong, Andrew Leach, Shaan Mathur, Rajat Sen, Rose Yu, "Long-term
  Forecasting with TiDE: Time-series Dense Encoder", TMLR 2023, <https://arxiv.org/abs/2304.08424>
- **Code:** <https://github.com/google-research/google-research/tree/master/tide>
- **Reference implementation:** NeuralForecast,
  <https://github.com/Nixtla/neuralforecast/blob/main/neuralforecast/models/tide.py>
- **Further reading:** Cristian Challu et al., "N-HiTS: Neural Hierarchical Interpolation for Time
  Series Forecasting", <https://arxiv.org/abs/2201.12886>
