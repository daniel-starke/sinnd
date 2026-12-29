---
name: Autoformer
aliases: [Decomposition Transformer]
authors: [Haixu Wu, Jiehui Xu, Jianmin Wang, Mingsheng Long]
organization: [Tsinghua University]
published: 2021-06-24
venue: NeurIPS 2021
field: time-series
tags: [forecasting, multivariate, transformer, auto-correlation, decomposition, fft, encoder-decoder, long-horizon]
parameters:
  Transformer data (ETT, 7 variables): 10.5M
  Weather (21 variables): 10.6M
  Electricity (321 customers): 12.1M
  Traffic (862 sensors): 14.9M
license: MIT
sinnd: faithful
---

# Autoformer

Autoformer forecasts long horizons with a Transformer that takes a series apart into season and
trend in every layer. In place of attention between single steps it finds the periods of the series
and adds up stretches that lie whole periods apart.

## Purpose and applications

A far future hides behind overlapping patterns: a slow trend, a daily and a weekly cycle. Attention
between single steps, sparse or not, has to find its way through this mixture.

Classical statistics separates trend and season first and forecasts each part. As this can only be
done for the past, it misses how both develop together. Autoformer makes the separation a part of
the network and repeats it layer by layer, for the future as well.

It was tested on energy, traffic, exchange rates, weather and flu cases. A version was used at the
2022 Winter Olympics to forecast wind and temperature at the venues.

## Key innovations

- **Decomposition inside the network**: a moving average splits every intermediate result into
  season and trend. The encoder keeps only the season. The decoder refines the season and adds up
  all trends that it finds.
- **Auto-Correlation**: the similarity of a series with itself, shifted by each possible delay,
  shows its periods. All delays are computed at once with the Fourier transform.
- **Stretches in place of steps**: the values are rolled by the `k` best delays and added with
  softmax weights. A step thus gets information from the same phase of other periods.
- **No positions**: the delays already carry the order.
- **Time and memory** grow with `O(L log L)`.

## Architecture

Reference variant: ETTh1, 7 variables, a window of 96 hours, 96 hours ahead, 512 channels, 2 encoder
layers and 1 decoder layer.

| Stage | Operation | Output shape |
|---|---|---|
| Input | scaled values and 4 calendar numbers per hour | `[N, 96, 7]`, `[N, 96, 4]` |
| Start values | season of the last 48 hours, then zeros; trend of the last 48 hours, then the mean of the window | `[N, 144, 7]` each |
| Embedding | convolution over 3 steps, plus calendar | `[N, 96, 512]` |
| Encoder layer, twice | Auto-Correlation, keep the season, feed-forward network with 2,048 units, keep the season | `[N, 96, 512]` |
| Decoder embedding | the same for the season, with weights of its own | `[N, 144, 512]` |
| Decoder layer | Auto-Correlation, then Auto-Correlation with the encoder, then a feed-forward network; each gives a trend | `[N, 144, 512]`, trend `[N, 144, 7]` |
| Output | season (linear layer) plus trend, last 96 hours | `[N, 96, 7]` |

**Auto-Correlation** of queries `Q`, keys `K` and values `V`:

1. `R(τ)` for all delays is the inverse Fourier transform of `F(Q) · conj(F(K))` (equation 8).
2. The `k = ⌊c·ln L⌋` delays with the largest `R` are kept. `c` is 1 to 3, here 3, which gives 13
   delays for 96 steps.
3. The result is the sum of `V`, rolled by each delay, with the softmax of the `R` values as weights
   (equation 6).

The moving average covers 25 steps; the first and the last value are repeated at the ends. The last
normalization of encoder and decoder also removes the mean over time, as a season should have none.

## Features

- **Input and output:** one or many variables, with the calendar of past and future.
- **Two readable parts:** the forecast is the sum of a season and a trend.
- **Readable periods:** in the paper the chosen delays match days and weeks for traffic, and months,
  quarters and years for exchange rates.
- **Window:** 96 steps for all data but flu (36). Longer windows did not always help.
- **Checkpoints:** none from the authors. The Hugging Face library has the model, too.

## Compute and data

- **Data:** ETT (4 sets), electricity, exchange rates, traffic, weather and flu cases; split 6:2:2
  for ETT and 7:1:2 for the others.
- **Training:** squared error, Adam with a rate of 1e-4, 32 windows per batch, at most 10 epochs
  with early stopping, one Titan RTX with 24 GB. The average of three runs is reported.
- **ETTm2**, squared error for 96, 192, 336 and 720 steps: 0.255, 0.281, 0.339 and 0.422, Informer
  0.365, 0.533, 1.363 and 3.379.
- **ETTh1** for 24, 48, 168, 336 and 720 hours: 0.384, 0.392, 0.490, 0.505 and 0.498.
- **Electricity**, 96 to 720 hours: 0.201 to 0.254. **Traffic:** 0.613 to 0.660.
- **Overall** the squared error is 38% lower than that of the best earlier model, on average over
  six data sets.
- **Decomposition alone** also helps others: the squared error of a plain Transformer falls from
  1.060 to 0.266 on ETT for 192 steps.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Delays per channel | 2021 | each channel picks its own delays (algorithm 2); slower, not used for the results | — |
| Informer | 2020 | attention between single steps, no decomposition | [Informer](informer.md) |
| FEDformer | 2022 | the same frame, with weights and attention in the frequency domain | [FEDformer](fedformer.md) |
| DLinear | 2022 | only the first decomposition and one linear layer for each part | [DLinear](dlinear.md) |
| TimesNet | 2022 | folds the series at its periods and uses convolutions for images | [TimesNet](timesnet.md) |

## Lineage

- **Predecessors:** the [Transformer](transformer.md); [Informer](informer.md) for the embedding and
  the decoder that writes all steps at once; the classical decomposition into trend and season; the
  autocorrelation of stochastic processes.
- **Compared with:** [Informer](informer.md), [Reformer](reformer.md), LogTrans,
  [LSTNet](lstnet.md), [TCN](tcn.md), [N-BEATS](n-beats.md), [DeepAR](deepar.md).
- **Successors:** [FEDformer](fedformer.md) by another group; [TimesNet](timesnet.md) by the same
  authors.

## Strengths and weaknesses

### Strengths

- Much better than Informer and other sparse Transformers for long horizons, and steadier as the
  horizon grows.
- Uses periods directly, without being told their length.
- Season and trend can be looked at one by one.
- Few settings; the same size for all data sets.

### Weaknesses

- The linear models of the [DLinear](dlinear.md) paper, which have no attention at all, beat the
  Transformers of their time in nearly all cases.
- One set of delays for all channels and variables, although they may have different periods.
- In training one set of delays even serves the whole batch, unlike at inference.
- Delays are whole steps, and only the 13 best ones count.
- Overfits quickly on small data: in our runs the first or second epoch was the best.
- A new horizon needs a new training run.

## SiNND

```sinnd
import std.nn

layer Ring(x: [N, T, C]; out: int) -> (y: [N, T, out]) {
    """A convolution over each step and its two neighbors. The first and the last step are neighbors, too."""
    y = Conv(Pad(x'; pads=(0, 0, 1, 0, 0, 1), mode=:wrap); out, kernel=3, use_bias=false)'
}

layer DataEmbedding(x: [N, T, C], time: [N, T, F]; dim: int) -> (y: [N, T, dim]) {
    """Values and calendar as one vector per step. There is no position: the delays carry the order."""
    y = Ring(x; out=dim) + Linear(time; out=dim, use_bias=false)
}

layer AutoCorrelation(x: [N, T, D], memory: [N, M, D]; factor: int, shared: bool = true) -> (y: [N, T, D]) {
    """
    Auto-Correlation (section 3.2). The correlation of queries and keys for every delay comes from their spectra
    (equation 8). The values are rolled by the `k` best delays and added with softmax weights (equation 6). With
    `shared` all channels use the delays of their mean, as the released code does, else each its own (algorithm 2).
    """
    let k = floor(factor * log(T))
    q = Linear(x; out=D)'
    keys = Linear(memory; out=D)'
    v = Linear(memory; out=D)'
    if M < T {
        keys = Pad(keys; pads=(0, 0, 0, 0, 0, T - M))
        v = Pad(v; pads=(0, 0, 0, 0, 0, T - M))
    }
    (a, b) = RFFT(q)
    (c, d) = RFFT(keys[:, :, 0:T])
    re = a .* c + b .* d
    im = b .* c - a .* d
    if shared {
        re = Mean(re; axes=1, keepdims=true)
        im = Mean(im; axes=1, keepdims=true)
    }
    (best, delay) = TopK(IRFFT(re, im; length=T); k)
    step = Mod(arange(T) .+ Unsqueeze(delay; axis=3), T)
    rolled = GatherElements(Expand(Unsqueeze(v[:, :, 0:T]; axis=2), [N, D, k, T]), Expand(step, [N, D, k, T]); axis=3)
    y = Linear(Sum(Unsqueeze(Softmax(best); axis=3) .* rolled; axes=2)'; out=D)
}

layer FeedForward(x: [N, T, D]; hidden: int) -> (y: [N, T, D]) {
    """Two linear layers without bias."""
    y = Linear(GELU(Linear(x; out=hidden, use_bias=false)); out=D, use_bias=false)
}

layer EncoderLayer(x: [N, T, D]; factor: int, shared: bool, hidden: int, average: int) -> (y: [N, T, D]) {
    """Keeps only the season of each result (equation 3); the trend is dropped."""
    (h, _) = SeriesDecomposition(x + AutoCorrelation(x, x; factor, shared); window=average)
    (y, _) = SeriesDecomposition(h + FeedForward(h; hidden); window=average)
}

layer DecoderLayer(x: [N, T, D], memory: [N, M, D];
                   factor: int, shared: bool, hidden: int, average: int, features: int)
    -> (y: [N, T, D], trend: [N, T, features]) {
    """Refines the season and gives the trend that was split off on the way (equation 4)."""
    (h, first) = SeriesDecomposition(x + AutoCorrelation(x, x; factor, shared); window=average)
    (h, second) = SeriesDecomposition(h + AutoCorrelation(h, memory; factor, shared); window=average)
    (y, third) = SeriesDecomposition(h + FeedForward(h; hidden); window=average)
    trend = Ring(first + second + third; out=features)
}

layer SeasonalNorm(x: [N, T, D]) -> (y: [N, T, D]) {
    """Layer normalization whose result has the mean 0 over time, as a season should."""
    h = LayerNorm(x)
    y = h .- Mean(h; axes=1, keepdims=true)
}

model Autoformer(past: [N, window, features], past_time: [N, window, marks], future_time: [N, horizon, marks];
                 window: int = 96, horizon: int = 96, start: int = 48, features: int = 7, marks: int = 4,
                 dim: int = 512, hidden: int = 2048, encoder_layers: int = 2, decoder_layers: int = 1,
                 factor: int = 3, shared: bool = true, average: int = 25)
    -> (forecast: [N, horizon, features], season: [N, horizon, features], trend: [N, horizon, features]) {
    """
    Autoformer for the hourly data of a transformer (ETTh1), four days ahead. The decoder starts with the season of
    the last `start` steps and zeros, and with their trend and the mean of the window. The forecast is the sum of the
    refined season and trend.
    """
    (season, trend) = SeriesDecomposition(past; window=average)
    season = Concat(season[:, window - start:end], zeros([N, horizon, features]), axis=1)
    mean = Expand(Mean(past; axes=1, keepdims=true), [N, horizon, features])
    trend = Concat(trend[:, window - start:end], mean, axis=1)
    memory = DataEmbedding(past, past_time; dim)
    for _ in 0:encoder_layers {
        memory = EncoderLayer(memory; factor, shared, hidden, average)
    }
    memory = SeasonalNorm(memory)
    h = DataEmbedding(season, Concat(past_time[:, window - start:end], future_time, axis=1); dim)
    for _ in 0:decoder_layers {
        (h, more) = DecoderLayer(h, memory; factor, shared, hidden, average, features)
        trend = trend + more
    }
    season = Linear(SeasonalNorm(h); out=features)[:, start:end]
    trend = trend[:, start:end]
    forecast = season + trend
}
```

- **Fidelity:** faithful to the authors' code at inference. We trained a transcription with the
  settings of their script. ETTh1, squared error: 48 hours, three random starts, 0.406, 0.441 and
  0.424 (paper: 0.392); 24 hours 0.388 (0.384); 168 hours 0.500 (0.490); 336 hours 0.525 (0.505).
  The exports give the same numbers, for the longer horizons checked on a part of the test data.
- **Export against transcription:** within 8e-5 for random weights whose results reach 12, for
  shared delays and delays per channel, and horizons shorter and longer than the window.
- **Heads do nothing here:** the code splits the channels into 8 heads, but averages the correlation
  over all heads and channels before it picks the delays. The block therefore has no `heads`.
- **Shared delays:** the paper calls this the speedup version and used it for all results.
  `shared=false` gives algorithm 2, where every channel has its own delays. In training the code
  also averages over the batch; this is left out.
- **Attention to the encoder:** the keys are filled up with zeros, or cut, to the length of the
  decoder. The correlation needs equal lengths.
- **Left out:** dropout and the tables for the calendar.
- **Std ops:** `Conv`, `Pad`, `Linear`, `RFFT`, `Mean`, `TopK`, `IRFFT`, `Mod`, `arange`,
  `Unsqueeze`, `GatherElements`, `Expand`, `Sum`, `Softmax`, `GELU`, `SeriesDecomposition`,
  `LayerNorm`, `Concat`, `zeros`.
- **Local layers:** `Ring` (convolution over a closed ring of steps), `DataEmbedding`,
  `AutoCorrelation`, `FeedForward`, `EncoderLayer`, `DecoderLayer` and `SeasonalNorm`.
- **ONNX:** exports with `sinnd-onnx`: 375 nodes and 10,535,943 parameters, as many as in the code.
  The Fourier transform of onnxruntime is less exact for lengths that are no power of two (relative
  error 1e-5).

## References

- **Paper:** Haixu Wu, Jiehui Xu, Jianmin Wang, Mingsheng Long, "Autoformer: Decomposition
  Transformers with Auto-Correlation for Long-Term Series Forecasting", NeurIPS 2021,
  <https://arxiv.org/abs/2106.13008>
- **Code:** <https://github.com/thuml/Autoformer>
- **Reference implementation:** Hugging Face Transformers,
  <https://huggingface.co/docs/transformers/model_doc/autoformer>
- **Further reading:** weather forecasts for stations worldwide with a later version,
  <https://www.nature.com/articles/s42256-023-00667-9>; Ailing Zeng et al., "Are Transformers
  Effective for Time Series Forecasting?" (DLinear), <https://arxiv.org/abs/2205.13504>
