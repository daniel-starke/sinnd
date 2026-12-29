---
name: SCINet
aliases: [Sample Convolution and Interaction Network]
authors: [Minhao Liu, Ailing Zeng, Muxi Chen, Zhijian Xu, Qiuxia Lai, et al.]
organization: [The Chinese University of Hong Kong]
published: 2021-06-17
venue: NeurIPS 2022
field: time-series
tags: [forecasting, multivariate, cnn, downsampling, binary-tree, multi-resolution, long-horizon]
parameters:
  ETTh1 (7 variables, 48 steps ahead): 49.5K
  ETTh1 (7 variables, 720 steps ahead): 580K
  Exchange rates (8 variables, 24 steps ahead): 12.9K
  Electricity (321 variables, 24 steps ahead): 1.33M
  Traffic (862 variables, 24 steps ahead): 285M
license: Apache-2.0
sinnd: faithful
---

# SCINet

SCINet forecasts several series at once with convolutions. It splits the past again and again into
its even and odd steps, treats both halves with filters of their own, and lets them exchange what
they find.

## Purpose and applications

If one takes only every second value of a series, trend and season are still visible. SCINet uses
this property of time series to look at them on several time scales without losing any value.

Dilated convolutions as in the temporal convolutional network also reach far back, but share one set
of filters per layer, and need padding that hides the future. For a forecast from a fixed window
this is not necessary, as the future is not in the window.

It was tested on electricity, traffic, solar energy, exchange rates and transformer temperatures.
For traffic it needs no map of the roads.

## Key innovations

- **Split into even and odd steps** in every block. The two halves together are the whole; nothing
  is thrown away as in pooling.
- **Exchange between the halves**: each is multiplied by the exponential of a small network over the
  other, and then gets the output of another such network added or subtracted.
- **A binary tree** of such blocks. Deeper blocks see coarser series, and each has its own filters.
- **Realignment**: at the end all steps go back to their place in time, and the original series is
  added.
- **Two trees in a row**, if there are enough data: the second reads the past and the forecast of
  the first. Both forecasts are trained.

## Architecture

Reference variant: ETTh1, 7 variables of a transformer, 96 hours back and 48 ahead (Table 11).

| Stage | Operation | Output shape |
|---|---|---|
| Input | scaled values | `[N, 96, 7]` |
| Level 1 | 1 block | 2 times `[N, 7, 48]` |
| Level 2 | 2 blocks | 4 times `[N, 7, 24]` |
| Level 3 | 4 blocks | 8 times `[N, 7, 12]` |
| Realignment | even and odd steps in turn, level by level; the input is added | `[N, 7, 96]` |
| Output | linear layer over time, the same for all variables | `[N, 48, 7]` |

A block computes with four small networks `φ`, `ψ`, `ρ` and `η`:

`odd' = odd · exp(φ(even))`, `even' = even · exp(ψ(odd))`, then `even = even' + η(odd')` and
`odd = odd' - ρ(even')`.

Each network has a convolution over 5 steps to 28 channels, leaky ReLU, a convolution over 3 steps
back to 7 channels, and tanh. The window is repeated at its ends, so that the length stays.

## Features

- **Input:** a window whose length can be halved as often as there are levels. **Output:** all steps
  at once.
- **Mixing of variables:** every convolution sees all of them, except for electricity, where each
  has its own filters.
- **Settings:** width, levels (2 to 5), window, dropout and number of trees differ for each data set
  and horizon.
- **Options of the code:** scaling per window, position waves (used for the PeMS road data), and
  extra linear layers over overlapping sixths of the window.
- **Checkpoints:** none.

## Compute and data

- **Data:** eleven public sets with 7 to 883 variables and 7,588 to 69,680 steps.
- **Training:** at most 150 epochs with absolute error; the epoch best on the validation data
  counts.
- **ETTh1**, squared error for 24, 48, 168, 336 and 720 hours: 0.300, 0.361, 0.408, 0.504, 0.544.
  Autoformer is better for 720 (0.499).
- **The same from five runs** in the appendix: 0.340, 0.400, 0.458, 0.543, 0.573. The main table
  thus shows better runs than the average.
- **Exchange rates**, squared error for 96 and 720 days: 0.061 and 0.525, Autoformer 0.197 and
  1.447.
- **Next 24 hours**, relative error: electricity 0.0967 (TCN without causal padding 0.0989), traffic
  0.4453 (TPA-LSTM 0.4765), solar energy 0.4081 (TPA-LSTM 0.4389).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Two trees | 2021 | the second corrects the first; for solar energy, electricity and traffic | — |
| Filters per variable | 2021 | groups in all convolutions; for electricity | — |
| With decomposition | 2022 | separate networks for trend and rest, in the released code | — |
| TCN | 2018 | dilated convolutions instead of splits | [TCN](tcn.md) |
| TimesNet | 2022 | folds the series at its periods and uses convolutions for images | [TimesNet](timesnet.md) |

## Lineage

- **Predecessors:** the [temporal convolutional network](tcn.md) and [WaveNet](wavenet.md);
  downsampling in networks for images; coupled halves as in [RealNVP](real-nvp.md).
- **Compared with:** [LSTNet](lstnet.md), [Informer](informer.md), [Autoformer](autoformer.md),
  [Pyraformer](pyraformer.md) and, for traffic, graph networks such as [DCRNN](dcrnn.md).

## Strengths and weaknesses

### Strengths

- Sees several time scales without losing values.
- Only convolutions and linear layers; no recurrence, no attention.
- Small for few variables.
- Good without a graph, even on road networks.

### Weaknesses

- The size grows with the square of the number of variables, unless each has its own filters: 285M
  for 862 sensors.
- The window must be divisible by 4 to 32, and window and horizon are built in.
- Settings were searched for each data set and horizon.
- Results depend on the random start by several percent.
- Made for evenly spaced values without gaps, as the authors note.

## SiNND

```sinnd
import std.nn

layer Features(x: [N, C, T]; width: int, kernel: int, groups: int) -> (y: [N, C, T]) {
    """One of the four small networks of a block: two convolutions that see `kernel + 2` steps (appendix C)."""
    let side = (kernel + 1) ÷ 2
    h = Pad(x; pads=(0, 0, side, 0, 0, kernel + 1 - side), mode=:edge)
    h = LeakyReLU(Conv(h; out=width, kernel, groups); slope=0.01)
    y = tanh(Conv(h; out=C, kernel=3, groups))
}

layer Block(x: [N, C, T]; width: int, kernel: int, groups: int) -> (even: [N, C, T ÷ 2], odd: [N, C, T ÷ 2]) {
    """
    The SCI-Block (equations 1 and 2): the even and the odd steps are parted, scale each other and then add and
    subtract what they learn from each other.
    """
    even = x[:, :, 0:2:end]
    odd = x[:, :, 1:2:end]
    scaled_odd = odd .* exp(Features(even; width, kernel, groups))
    scaled_even = even .* exp(Features(odd; width, kernel, groups))
    even = scaled_even + Features(scaled_odd; width, kernel, groups)
    odd = scaled_odd - Features(scaled_even; width, kernel, groups)
}

layer Tree(x: [N, C, T]; levels: int, width: int, kernel: int, groups: int) -> (y: [N, C, T]) {
    """Blocks as a binary tree (section 3.2). At the end all steps return to their place."""
    (even, odd) = Block(x; width, kernel, groups)
    if levels > 1 {
        even = Tree(even; levels=levels - 1, width, kernel, groups)
        odd = Tree(odd; levels=levels - 1, width, kernel, groups)
    }
    y = Rearrange(Stack(even, odd, axis=3), [N, C, half, two], [N, C, (half, two)])
}

layer Overlapping(x: [N, C, T]) -> (y: [N, C, T]) {
    """An extra layer of the decoder: each sixth of the window from itself and what follows, a quarter in all."""
    assert T % 6 == 0, "the window must have six equal parts"
    let step = T ÷ 6
    parts = for k in 0:6 {
        yield Linear(x[:, :, k * step:min(k * step + T ÷ 4, T)]; out=step)
    }
    y = Concat(parts..., axis=2)
}

layer Forecast(x: [N, T, C]; horizon: int, width: int, kernel: int, levels: int, stacks: int, groups: int,
               decoder_layers: int, reread: int)
    -> (forecast: [N, horizon, C], first: [N, horizon, C]) {
    """Tree, shortcut and linear layers over time. A second tree reads the last `reread` values again and the first forecast."""
    h = x' + Tree(x'; levels, width, kernel, groups)
    for _ in 1:decoder_layers {
        h = Overlapping(h)
    }
    first = Linear(h; out=horizon, use_bias=decoder_layers > 1)'
    forecast = first
    if stacks == 2 {
        both = Concat(x[:, T - reread:end], first, axis=1)'
        forecast = Linear(both + Tree(both; levels, width, kernel, groups); out=horizon, use_bias=false)'
    }
}

model SCINet(x: [N, window, features];
             window: int = 96, horizon: int = 48, features: int = 7, expansion: float = 4.0, kernel: int = 5,
             levels: int = 3, stacks: int = 1, reread: int = window - horizon, groups: int = 1,
             decoder_layers: int = 1, positions: bool = false, normalize: bool = false)
    -> (forecast: [N, horizon, features], first: [N, horizon, features]) {
    """
    The network for hourly data of a transformer (ETTh1), two days ahead. With two `stacks` a second tree corrects
    the forecast of the first; both are trained. `normalize` removes mean and spread of the window and puts them back.
    """
    assert window % 2^levels == 0, "the window must split evenly on every level"
    let network = Forecast(; horizon, width=floor(features * expansion), kernel, levels, stacks, groups,
                           decoder_layers, reread)
    y = x
    if positions {
        y = x .+ SinusoidalPositions(arange(window); dim=features + features % 2, order=:sin_cos, shift=1.0)[:, 0:features]
    }
    if normalize {
        param weight: [features]
        param shift: [features]
        (y, mean, std) = SeriesNorm(y)
        (forecast, first) = network(y .* weight .+ shift)
        forecast = (forecast .- shift) ./ (weight .+ 1e-10) .* std .+ mean
        first = (first .- shift) ./ (weight .+ 1e-10) .* std .+ mean
    } else {
        (forecast, first) = network(y)
    }
}
```

- **Fidelity:** faithful to the authors' code. We trained a transcription with the settings of the
  README for 48 hours of ETTh1, with three random starts: squared error 0.376, 0.404 and 0.392 on
  the test data (paper: 0.361, on average over five runs 0.400), absolute error 0.401, 0.423 and
  0.422 (0.388 and 0.426). The exports give the same numbers.
- **Best after one epoch:** with these settings the first epoch was the best in all three runs.
- **All options** (two trees, filters per variable, extra linear layers, scaling, positions, even
  filter lengths) agree with the transcription for random weights within 1e-6 of the values.
- **Two trees:** `reread` is the number of past values that the second tree reads. By default it is
  as many as in the paper, so that its input is as long as the window; the ETT scripts use the whole
  window.
- **Left out:** dropout, training with the error of both trees, and the variant with decomposition.
- **Std ops:** `Pad`, `LeakyReLU`, `Conv`, `tanh`, `exp`, `Rearrange`, `Stack`, `Linear`, `Concat`,
  `SinusoidalPositions`, `arange`, `SeriesNorm`.
- **Local layers:** `Features` (one of the four networks), `Block`, `Tree` (calls itself),
  `Overlapping` and `Forecast`.
- **ONNX:** exports with `sinnd-onnx`: 245 nodes and 49,492 parameters, as many as in the code.

## References

- **Paper:** Minhao Liu, Ailing Zeng, Muxi Chen, Zhijian Xu, Qiuxia Lai, Lingna Ma, Qiang Xu,
  "SCINet: Time Series Modeling and Forecasting with Sample Convolution and Interaction", NeurIPS
  2022, <https://arxiv.org/abs/2106.09305>
- **Code:** <https://github.com/cure-lab/SCINet>
- **Reference implementation:** Time-Series-Library,
  <https://github.com/thuml/Time-Series-Library/blob/main/models/SCINet.py>
- **Further reading:** transformer data, <https://github.com/zhouhaoyi/ETDataset>
