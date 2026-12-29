---
name: SOFTS
aliases: [Series-Core Fused Time Series forecaster, STAR]
authors: [Lu Han, Xu-Yang Chen, Han-Jia Ye, De-Chuan Zhan]
organization: [Nanjing University]
published: 2024-04-22
venue: NeurIPS 2024
field: time-series
tags: [forecasting, multivariate, mlp, variate-tokens, linear-complexity, pooling, long-horizon]
parameters:
  SOFTS (ETTh1, 96 steps ahead): 511K
  SOFTS (electricity and traffic, 96 steps ahead): 4.44M
compute:
  SOFTS (7 variables): 5.6 MMACs @ 96 back, 96 ahead
  SOFTS (862 variables): 3.8 GMACs @ 96 back, 96 ahead
license: MIT
sinnd: faithful
---

# SOFTS

SOFTS forecasts many series at once with fully connected layers. The series do not look at each
other in pairs: together they form one common vector, the core, and each series then takes from it
what it needs. The cost thus grows only linearly with the number of series.

## Purpose and applications

Forecasts of many series, such as the sensors of a road network, gain if the series inform each
other. Attention does this for each pair of series and gets expensive with hundreds of them. It also
trusts the similarity of pairs, which may change, and a single broken sensor can disturb all others.

SOFTS replaces the pairs by a center, as computers in a network talk to a server and not to each
other. It keeps the accuracy of iTransformer or exceeds it, with less memory and time.

It was tested on energy, traffic, weather, solar power and traffic flow with up to 883 series.

## Key innovations

- **STAR** (star aggregate-redistribute): two layers turn each series into a proposal for the core;
  the proposals are pooled to one vector; two more layers merge each series with this core.
- **Linear cost**: the work per layer grows with the number of series, not with its square.
- **Stochastic pooling**: for each number of the core one series is drawn at random in training,
  with softmax probabilities. When the model is used, the mean with these probabilities is taken.
  This beats mean and maximum in nearly all tests.
- **Robust against bad series**: noise in one series changes the core only a little.
- **A part for other models**: STAR can replace attention in PatchTST, Crossformer and iTransformer,
  mostly with a gain.

## Architecture

Reference variant: ETTh1, 7 variables, 96 hours back, 96 hours ahead, 256 features, a core of 256
numbers, 1 layer.

| Stage | Operation | Output shape |
|---|---|---|
| Input | scaled values and 4 calendar numbers per hour | `[N, 96, 7]`, `[N, 96, 4]` |
| Normalization | mean 0 and deviation 1 for each window and variable | `[N, 96, 7]` |
| Embedding | linear layer over time; the calendar numbers are series, too | `[N, 11, 256]` |
| Core | two layers per token, then the mean weighted by a softmax over the tokens, for each number on its own | `[N, 1, 256]` |
| Fusion | token and core side by side, two layers; residual and layer normalization | `[N, 11, 256]` |
| Feed-forward network | 256 units, GELU; residual and layer normalization | `[N, 11, 256]` |
| Output | linear layer, the 7 tokens of the variables, scaled back | `[N, 96, 7]` |

Apart from STAR in place of attention and a missing last normalization, the network is that of
iTransformer.

## Features

- **Input and output:** many variables to many. As no weight belongs to a certain variable, their
  number may change.
- **Calendar:** extra tokens, as in iTransformer.
- **Window and horizon** are fixed when the model is built. A longer past lowers the error.
- **Checkpoints:** none from the authors. NeuralForecast has the model.

## Compute and data

- **Data:** ETT (4 sets), electricity, traffic, weather, solar power, PEMS traffic flow (4 sets).
- **Training:** squared error, Adam with a rate of 3e-4 that falls along a cosine, 1 to 4 layers,
  one RTX 3090 with 24 GB.
- **ETTh1**, squared error for 96, 192, 336 and 720 hours: 0.381, 0.435, 0.480 and 0.499;
  iTransformer 0.386, 0.441, 0.487 and 0.503.
- **Averages** over four horizons: traffic 0.409 (iTransformer 0.428), electricity 0.174 (0.178),
  PEMS07 with 883 sensors 0.087 (0.101).
- **Without STAR** the error rises from 0.409 to 0.442 on traffic and from 0.102 to 0.143 on PEMS04.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Other pooling | 2024 | mean, maximum or learned weights for the core; mostly worse | — |
| STAR in other models | 2024 | replaces the attention of PatchTST, Crossformer or iTransformer | — |
| iTransformer | 2023 | attention between all pairs of variables | [iTransformer](itransformer.md) |
| Crossformer | 2022 | several learned routers in place of one core, attention to and from them | [Crossformer](crossformer.md) |
| TSMixer | 2023 | linear layers over the variables, tied to their number and order | [TSMixer](tsmixer.md) |

## Lineage

- **Predecessors:** [iTransformer](itransformer.md) for the tokens and the frame;
  [Deep Sets](deep-sets.md) for functions of a set that do not depend on its order; stochastic
  pooling from networks for images.
- **Compared with:** [iTransformer](itransformer.md), [PatchTST](patchtst.md),
  [TSMixer](tsmixer.md), [Crossformer](crossformer.md), [TiDE](tide.md), [TimesNet](timesnet.md),
  [DLinear](dlinear.md), [SCINet](scinet.md), [FEDformer](fedformer.md).

## Strengths and weaknesses

### Strengths

- As good as attention between variables or better, at linear cost.
- Suits hundreds of series on one graphics card.
- Copes with broken or odd series.
- Short and simple.

### Weaknesses

- One vector carries all that the series tell each other. Relations between certain pairs, such as
  neighboring sensors, cannot be expressed directly.
- Only one linear layer reads the order of the steps.
- Little gain on data with few variables: 0.449 against 0.454 for iTransformer on ETTh1. FEDformer
  has 0.440.
- Training and use differ, as the core is drawn at random in training.
- Window and horizon are fixed, and the calendar of the future is not used.

## SiNND

```sinnd
import std.nn

layer Star(x: [N, V, D]; core: int) -> (y: [N, V, D]) {
    """
    Exchange between the variables over a common center (STAR). Every variable proposes a core; their mean, weighted by
    a softmax over the variables for each number, is the core of all. Each variable is then merged with it.
    """
    proposal = Linear(GELU(Linear(x; out=D)); out=core)
    center = Sum(proposal .* Softmax(proposal; axis=1); axes=1, keepdims=true)
    y = Linear(GELU(Linear(Concat(x, Expand(center, [N, V, core]), axis=2); out=D)); out=D)
}

layer EncoderLayer(x: [N, V, D]; core: int, hidden: int) -> (y: [N, V, D]) {
    """The exchange over the core, then a feed-forward network for each variable."""
    h = LayerNorm(x + Star(x; core))
    y = LayerNorm(h + MLP(h; hidden))
}

model SOFTS(past: [N, window, features], past_time: [N, window, marks];
            window: int = 96, horizon: int = 96, features: int = 7, marks: int = 4, dim: int = 256, core: int = 256,
            hidden: int = 256, layers: int = 1)
    -> (forecast: [N, horizon, features]) {
    """
    SOFTS for the hourly data of a transformer (ETTh1), four days ahead. The whole past of a variable is one token; the
    calendar numbers are tokens, too. The tokens of the variables give the forecast.
    """
    (x, mean, std) = SeriesNorm(past)
    h = Linear(Concat(x, past_time, axis=2)'; out=dim)
    for _ in 0:layers {
        h = EncoderLayer(h; core, hidden)
    }
    forecast = Linear(h; out=horizon)[:, 0:features]' .* std .+ mean
}
```

- **Fidelity:** faithful to the authors' code at inference. We trained a transcription with the
  settings of their script, including the random choice in the pooling. ETTh1, 96 hours, three
  random starts: 0.381, 0.381 and 0.384 (paper: 0.381). The export gives the same numbers.
- **Export against transcription:** within 2e-6 for random weights, for the size of the script and
  for three layers with a core smaller than the features.
- **Pooling:** the block shows the weighted mean that is used after training.
- **Left out:** dropout, which is 0 in the scripts, and the switch that turns off the normalization
  per window.
- **Std ops:** `Linear`, `GELU`, `Sum`, `Softmax`, `Concat`, `Expand`, `LayerNorm`, `MLP`,
  `SeriesNorm`.
- **Local layers:** `Star` (exchange over the core) and `EncoderLayer`.
- **ONNX:** exports with `sinnd-onnx`: 49 nodes and 510,816 parameters, as many as in the code.

## References

- **Paper:** Lu Han, Xu-Yang Chen, Han-Jia Ye, De-Chuan Zhan, "SOFTS: Efficient Multivariate Time
  Series Forecasting with Series-Core Fusion", NeurIPS 2024, <https://arxiv.org/abs/2404.14197>
- **Code:** <https://github.com/Secilia-Cxy/SOFTS>
- **Reference implementation:** NeuralForecast,
  <https://github.com/Nixtla/neuralforecast/blob/main/neuralforecast/models/softs.py>
