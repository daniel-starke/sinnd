---
name: DLinear
aliases: [Decomposition-Linear, LTSF-Linear]
authors: [Ailing Zeng, Muxi Chen, Lei Zhang, Qiang Xu]
organization: [The Chinese University of Hong Kong, International Digital Economy Academy]
published: 2022-05-26
venue: AAAI 2023
field: time-series
tags: [forecasting, multivariate, linear, decomposition, baseline, long-horizon]
parameters:
  DLinear (336 steps back, 96 ahead): 64.7K
  DLinear (336 steps back, 720 ahead): 485K
  DLinear with separate layers for 7 variables (336 back, 96 ahead): 453K
  NLinear (336 steps back, 96 ahead): 32.4K
compute:
  DLinear (7 variables): 0.45 MMACs @ 336 back, 96 ahead
  DLinear (321 customers): 44.4 MMACs @ 96 back, 720 ahead
license: Apache-2.0
sinnd: faithful
---

# DLinear

DLinear forecasts long horizons with two linear layers over time, one for the trend and one for the
rest. Its paper asked whether Transformers are any good for this task, as these tiny models beat
nearly all of them. It has been the standard baseline since.

## Purpose and applications

From 2019 on, one Transformer after the other was published for long horizons: LogTrans, Informer,
Autoformer, Pyraformer, FEDformer. They were compared with models that feed their own forecasts back
step by step, which adds up errors. The authors suspected that the progress came from writing all
steps at once, not from attention.

To test this they took the simplest model that does so: every future step is a weighted sum of the
past steps. The weights are the same for all variables, and no variable sees another.

The models serve as a baseline for new forecasting methods and wherever a small, fast and readable
model is wanted. The paper tests them on energy, traffic, exchange rates, weather and flu cases.

## Key innovations

- **One linear layer over time** (*Linear*): the whole past goes straight to all future steps. The
  order of the steps is built in, whereas attention needs extra position data to know it.
- **DLinear**: a moving average over 25 steps splits the past into trend and season, as in
  Autoformer. Each part gets a layer of its own. This helps if the data have a clear trend.
- **NLinear**: the last value of the window is subtracted before the layer and added again behind
  it. This helps if the level of the data changes between training and test.
- **An experiment as a contribution**: the paper takes Informer apart until only a linear layer is
  left, and the error falls at nearly every step.

## Architecture

Reference variant: DLinear for ETTh1, 7 variables, 336 hours back, 96 hours ahead, one set of
weights for all variables.

| Stage | Operation | Output shape |
|---|---|---|
| Input | scaled values of the last 336 hours | `[N, 336, 7]` |
| Trend | moving average over 25 hours; the first and the last value are repeated 12 times | `[N, 336, 7]` |
| Season | input minus trend | `[N, 336, 7]` |
| Forecast of each part | linear layer over time with bias, 336 to 96 | `[N, 96, 7]` each |
| Output | sum of both | `[N, 96, 7]` |

NLinear has only one such layer and no moving average. Without any preparation it is the plain
*Linear* model.

As both layers and the moving average are linear, DLinear is no more powerful than one linear layer.
The split changes what is easy to learn, not what can be expressed.

## Features

- **Input and output:** any number of variables. Window and horizon are fixed when the model is
  built.
- **Separate layers:** with `separate` every variable has its own weights, for data whose variables
  behave very differently.
- **Readable weights:** they show the periods of the data directly, such as days in electricity and
  traffic.
- **Speed:** 0.4 ms per pass in the paper, against 26.8 ms for a plain Transformer and 164.1 ms for
  Autoformer.
- **Checkpoints:** none from the authors. A model is trained within seconds: 6 to 9 in our runs.

## Compute and data

- **Data:** ETT (4 sets), electricity (321 customers), traffic (862 sensors), exchange rates,
  weather and flu cases. The test compares forecasts of 96 to 720 steps (24 to 60 weeks for flu).
- **Training:** squared error, Adam with 32 windows per batch for ETTh1 and a rate of 0.005 that is
  halved after each epoch, at most 10 epochs with early stopping.
- **ETTh1**, squared error for 96, 192, 336 and 720 hours: DLinear 0.375, 0.405, 0.439 and 0.472,
  NLinear 0.374, 0.408, 0.429 and 0.440, FEDformer 0.376, 0.420, 0.459 and 0.506.
- **Electricity**, 96 to 720 hours: DLinear 0.140 to 0.203, FEDformer 0.193 to 0.246. **Traffic:**
  0.410 to 0.466 against 0.587 to 0.626.
- **Overall** the best of the three linear models is 20% to 50% better than FEDformer in most cases.
  The gain is smallest on ETTh1 (1% to 13%).
- **Shuffled past:** on exchange rates the errors of FEDformer, Autoformer and Informer hardly
  change if the past steps are put in random order, but that of the linear model grows by 27%. On
  ETTh1 all but Informer suffer.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Linear | 2022 | one linear layer, no preparation | — |
| NLinear | 2022 | last value subtracted and added again (in the block) | — |
| DLinear-I | 2022 | separate layers for each variable (`separate`) | — |
| RLinear | 2023 | one linear layer between reversible instance normalization | — |
| TSMixer | 2023 | several linear layers over time with activations, and layers over the variables | [TSMixer](tsmixer.md) |
| TiDE | 2023 | residual blocks that also read calendar data and traits, next to a linear layer | [TiDE](tide.md) |
| TimeMixer | 2024 | trend and season on several scales of time | [TimeMixer](timemixer.md) |

## Lineage

- **Predecessors:** linear autoregression; [Autoformer](autoformer.md) and [FEDformer](fedformer.md)
  for the split by a moving average; [Informer](informer.md) for data and tests with all steps at
  once.
- **Compared with:** [FEDformer](fedformer.md), [Autoformer](autoformer.md),
  [Informer](informer.md), [Pyraformer](pyraformer.md) and LogTrans.
- **Successors:** [PatchTST](patchtst.md) took over the separate treatment of variables and answered
  for the Transformers; [TSMixer](tsmixer.md) and [TiDE](tide.md) extend the linear models.

## Strengths and weaknesses

### Strengths

- Tiny, fast, easy to train and to read.
- Better than the Transformers of its time in nearly all cases of the paper.
- Profits from a longer past, unlike those Transformers.
- Exposed a weak spot of a whole line of research; since then hardly a paper leaves it out.

### Weaknesses

- No variable sees another, and nothing nonlinear can be learned. The authors themselves name sudden
  changes as a limit.
- The comparison gives the linear models 336 steps of the past, but the Transformers 96. With 96
  steps for both, FEDformer is better on ETTh1 (0.376 against 0.395 for 96 hours), the linear model
  on exchange rates.
- DLinear alone is not always the best of the three: 720 hours ahead on ETTh2 it has 0.605, NLinear
  0.394 and FEDformer 0.463.
- No use of calendar data or other known facts about the future.
- A new horizon or window needs a new training run.

## SiNND

```sinnd
import std.nn

layer TimeLinear(x: [N, T, C]; out: int, separate: bool = false) -> (y: [N, out, C]) {
    """One linear layer over time that serves all variables or, with `separate`, one for each variable."""
    if separate {
        param weight: [C, T, out]
        param bias: [C, 1, out]
        y = Rearrange(Rearrange(x, [N, T, C], [C, N, T]) * weight .+ bias, [C, N, out], [N, out, C])
    } else {
        y = Linear(x'; out)'
    }
}

model DLinear(past: [N, window, features];
              window: int = 336, horizon: int = 96, features: int = 7, average: int = 25, separate: bool = false)
    -> (forecast: [N, horizon, features], season: [N, horizon, features], trend: [N, horizon, features]) {
    """
    DLinear for the hourly data of a transformer (ETTh1): two weeks of the past give the next four days. A moving
    average is the trend, the rest the season. Each part has a linear layer of its own; the forecast is their sum.
    """
    (season, trend) = SeriesDecomposition(past; window=average)
    season = TimeLinear(season; out=horizon, separate)
    trend = TimeLinear(trend; out=horizon, separate)
    forecast = season + trend
}

model NLinear(past: [N, window, features];
              window: int = 336, horizon: int = 96, features: int = 7, separate: bool = false)
    -> (forecast: [N, horizon, features]) {
    """The last value is subtracted before the only linear layer and added again behind it."""
    last = past[:, window - 1:window]
    forecast = TimeLinear(past .- last; out=horizon, separate) .+ last
}
```

- **Fidelity:** faithful to the authors' code. We trained a transcription with the settings of their
  script. ETTh1, 96 hours, three random starts: DLinear 0.371, 0.382 and 0.371 (paper: 0.375),
  NLinear 0.375, 0.378 and 0.372 (0.374), DLinear with separate layers 0.379, 0.378 and 0.379. The
  exports give the same numbers.
- **Export against transcription:** within 1.1e-5 for random weights whose results reach 25, for
  both models, shared and separate layers and other lengths, and within 3e-6 for the trained
  weights.
- **Average:** the released code always uses 25 steps and ignores its own option for it. Here it is
  `average`.
- **Separate layers:** the code has a list of layers. The block keeps their weights in one array,
  `[7, 336, 96]`.
- **Left out:** the plain *Linear* model, which is `Linear(past'; out=horizon)'`.
- **Std ops:** `Rearrange`, `Linear`, `SeriesDecomposition`.
- **Local layers:** `TimeLinear` (a linear layer over time, shared or one per variable).
- **ONNX:** exports with `sinnd-onnx`: DLinear with 16 nodes and 64,704 parameters, NLinear with 10
  nodes and 32,352, as many as in the code. For 96 steps back and 720 ahead there are 139,680, the
  139.7K of the paper.

## References

- **Paper:** Ailing Zeng, Muxi Chen, Lei Zhang, Qiang Xu, "Are Transformers Effective for Time
  Series Forecasting?", AAAI 2023, <https://arxiv.org/abs/2205.13504>
- **Code:** <https://github.com/cure-lab/LTSF-Linear>
- **Reference implementation:** Time-Series-Library,
  <https://github.com/thuml/Time-Series-Library/blob/main/models/DLinear.py>
- **Further reading:** Zhe Li, Shiyi Qi, Yiduo Li, Zenglin Xu, "Revisiting Long-term Time Series
  Forecasting: An Investigation on Linear Mapping" (RLinear), <https://arxiv.org/abs/2305.10721>
