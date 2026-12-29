---
name: FEDformer
aliases: [Frequency Enhanced Decomposed Transformer]
authors: [Tian Zhou, Ziqing Ma, Qingsong Wen, Xue Wang, Liang Sun, et al.]
organization: [Alibaba Group]
published: 2022-01-30
venue: ICML 2022
field: time-series
tags: [forecasting, multivariate, transformer, fourier, wavelets, frequency-domain, decomposition, encoder-decoder, long-horizon]
parameters:
  FEDformer-f (ETT, 96 steps ahead, complex weights counted once): 16.3M
  FEDformer-w (ETT, 96 steps ahead, complex weights counted once): 114M
license: MIT
sinnd: faithful
---

# FEDformer

FEDformer forecasts long horizons with a Transformer that works on frequencies in place of time
steps. It keeps a random choice of frequencies, mixes the channels at each of them and lets the
decoder attend to those of the encoder. Season and trend are split in every layer, as in Autoformer.

## Purpose and applications

Attention compares single steps and easily misses the overall course of a series: a test in the
paper finds that the forecasts of a plain Transformer and of Informer have another distribution than
the past. A series is also simpler in the frequency domain, where a few numbers describe most of it.

FEDformer combines both observations. The decomposition keeps the overall course, and all learning
between steps happens with a fixed number of frequencies. The cost then grows only linearly with the
length.

It was tested on transformer stations, electricity, exchange rates, traffic, weather and flu cases.

## Key innovations

- **Frequency enhanced block** in place of self-attention: Fourier transform, a complex matrix per
  frequency and head that mixes the channels, inverse transform.
- **Frequency enhanced attention** from the decoder to the encoder: queries and keys are the spectra
  of the two series. The scores go through a complex tanh, not a softmax.
- **Random frequencies**: at most 64 are drawn once before training, high ones included. Keeping
  only the lowest would lose sudden changes. The paper proves that a random choice keeps most of the
  information if the series have much in common.
- **Wavelets** as a second basis: FEDformer-w does the same on several scales of time, so that it
  also knows when something happened.
- **Mixture of moving averages** (MOEDecomp): several window lengths, weighted for each value by a
  softmax.

## Architecture

Reference variant: FEDformer-f for ETTh1, 7 variables, a window of 96 hours, 96 hours ahead, 512
channels, 8 heads, 2 encoder layers and 1 decoder layer.

| Stage | Operation | Output shape |
|---|---|---|
| Input | scaled values and 4 calendar numbers per hour | `[N, 96, 7]`, `[N, 96, 4]` |
| Start values | season of the last 48 hours, then zeros; trend of the last 48 hours, then the mean of the window | `[N, 144, 7]` each |
| Embedding | convolution over 3 steps, plus calendar | `[N, 96, 512]` |
| Encoder layer, twice | frequency block (all 48 frequencies), keep the season, feed-forward network with 2,048 units, keep the season | `[N, 96, 512]` |
| Decoder embedding | the same for the season, with weights of its own | `[N, 144, 512]` |
| Decoder layer | frequency block (64 of 72 frequencies), frequency attention (64 by 48), feed-forward network; each gives a trend | `[N, 144, 512]`, trend `[N, 144, 7]` |
| Output | season (linear layer) plus trend, last 96 hours | `[N, 96, 7]` |

**Frequency block:** `Y = F⁻¹(pad(select(F(X·W)) ⊙ R))`, where `R` holds a complex 64x64 matrix for
every kept frequency and head.

**Frequency attention:** `Y = F⁻¹(pad(tanh(Q̃ · K̃ᵀ) · Ṽ))` with the selected frequencies of
queries, keys and values.

**FEDformer-w** halves the series again and again with fixed Legendre filters, which keep 8 numbers
per place. On each scale the detail and the smooth part go through frequency blocks of their own;
the same three blocks serve all scales. The three coarsest scales are left out. Then the scales are
put together again.

## Features

- **Input and output:** one or many variables, with the calendar of past and future.
- **Two readable parts:** the forecast is the sum of a season and a trend.
- **Two bases:** Fourier or wavelets. They are good on different data.
- **Choice of frequencies:** random or the lowest ones. The choice belongs to the model: the same
  weights need the same frequencies.
- **Window:** 96 steps, for flu 36.
- **Checkpoints:** none.

## Compute and data

- **Data:** ETT (4 sets), electricity, exchange rates, traffic, weather and flu cases.
- **Training:** squared error, Adam with a rate of 1e-4, 32 windows per batch, early stopping after
  3 epochs without progress, V100 with 32 GB. The average of five runs is reported.
- **ETTh1**, squared error for 96, 192, 336 and 720 hours: FEDformer-f 0.376, 0.420, 0.459 and
  0.506; FEDformer-w 0.395, 0.469, 0.530 and 0.598; Autoformer 0.449, 0.500, 0.521 and 0.514.
- **Traffic**, 96 steps: FEDformer-w 0.562, FEDformer-f 0.587, Autoformer 0.613. **Flu**, 24 weeks:
  2.203, 3.228 and 3.483.
- **Overall** the squared error is 14.8% below that of Autoformer for many variables, and 22.6% for
  one.
- **Mixture of moving averages:** 2.96% better than a single one.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| FEDformer-w | 2022 | wavelets in place of the Fourier transform | — |
| Lowest frequencies | 2022 | no random choice; worse in the paper | — |
| Autoformer | 2021 | the same frame, with the autocorrelation in the time domain | [Autoformer](autoformer.md) |
| FNet | 2021 | Fourier transform in place of attention, without weights; for language | [FNet](fnet.md) |
| Fourier neural operator | 2020 | a matrix per frequency, for the lowest ones; for differential equations | [Fourier neural operator](fourier-neural-operator.md) |

## Lineage

- **Predecessors:** [Autoformer](autoformer.md) for the whole frame, [Informer](informer.md) for the
  embedding, the [Fourier neural operator](fourier-neural-operator.md) for weights per frequency,
  and multiwavelet operators for FEDformer-w.
- **Compared with:** [Autoformer](autoformer.md), [Informer](informer.md), LogTrans and
  [Reformer](reformer.md).
- **Successors:** [TimesNet](timesnet.md) also looks for the strongest frequencies, but chooses them
  anew for each batch.

## Strengths and weaknesses

### Strengths

- Among the Transformers of its time the best for long horizons, on all six data sets.
- Steady results: three runs of ours differ by less than 1%.
- A fixed number of frequencies, whatever the length.
- By a test in the paper the forecasts resemble the past in their distribution, unlike those of
  Informer.

### Weaknesses

- The linear models of the [DLinear](dlinear.md) paper, which have no attention at all, beat the
  Transformers of their time in nearly all cases.
- Most weights sit in the frequency matrices: in FEDformer-w 201 million numbers, against 12 million
  for the rest.
- The linear cost holds for a precomputed basis. The released code computes the whole Fourier
  transform.
- The choice of frequencies is not part of the stored weights. It has to be drawn again with the
  same random seed.
- A new horizon needs a new training run.

## SiNND

```sinnd
import std.nn

layer Ring(x: [N, T, C]; out: int) -> (y: [N, T, out]) {
    """A convolution over each step and its two neighbors. The first and the last step are neighbors, too."""
    y = Conv(Pad(x'; pads=(0, 0, 1, 0, 0, 1), mode=:wrap); out, kernel=3, use_bias=false)'
}

layer DataEmbedding(x: [N, T, C], time: [N, T, F]; dim: int) -> (y: [N, T, dim]) {
    """Values and calendar as one vector per step, without a position."""
    y = Ring(x; out=dim) + Linear(time; out=dim, use_bias=false)
}

layer Decomposition(x: [N, T, C]; windows: (int...)) -> (season: [N, T, C], trend: [N, T, C]) {
    """MOEDecomp (equation 10): the trend is a mixture of moving averages, whose shares depend on each value."""
    if len(windows) == 1 {
        (season, trend) = SeriesDecomposition(x; window=windows[0])
    } else {
        trends = for window in windows {
            (_, average) = SeriesDecomposition(x; window)
            yield average
        }
        shares = Softmax(Linear(Unsqueeze(x; axis=3); out=len(windows)))
        trend = Sum(Stack(trends..., axis=3) .* shares; axes=3)
        season = x - trend
    }
}

layer Spectrum(x: [N, T, D]; heads: int, dropped: (int...)) -> (re: [N, heads, _, _], im: [N, heads, _, _]) {
    """The Fourier coefficients of all channels at the frequencies below half the length, without the dropped ones."""
    let kept = for j in 0:T ÷ 2 - len(dropped) {
        let before = for i in 0:len(dropped) {
            yield ifelse(dropped[i] - i <= j, 1, 0)
        }
        yield j + sum(before)
    }
    (re, im) = RFFT(Rearrange(x, [N, T, (heads, E)], [N, heads, E, T]))
    re = Gather(re, const(kept); axis=3)
    im = Gather(im, const(kept); axis=3)
}

layer Placed(x: [N, H, E, M]; length: int, dropped: (int...)) -> (y: [N, H, E, length ÷ 2 + 1]) {
    """Puts the coefficients back to their frequencies; the dropped ones are 0."""
    let source = for f in 0:length ÷ 2 + 1 {
        let before = for g in dropped {
            yield ifelse(g < f, 1, 0)
        }
        let gone = for g in dropped {
            yield ifelse(g == f, 1, 0)
        }
        yield ifelse(sum(gone) > 0 || f == length ÷ 2, M, f - sum(before))
    }
    y = Gather(Pad(x; pads=(0, 0, 0, 0, 0, 0, 0, 1)), const(source); axis=3)
}

layer ChannelMix(re: [N, H, E, M], im: [N, H, E, M]) -> (y_re: [N, H, E, M], y_im: [N, H, E, M]) {
    """For every head and every frequency a complex matrix of its own that mixes the channels."""
    param weight_re: [H, E, E, M]
    param weight_im: [H, E, E, M]
    re = Rearrange(re, [N, H, E, M], [H, M, N, E])
    im = Rearrange(im, [N, H, E, M], [H, M, N, E])
    a = Rearrange(weight_re, [H, E, out, M], [H, M, E, out])
    b = Rearrange(weight_im, [H, E, out, M], [H, M, E, out])
    y_re = Rearrange(re * a - im * b, [H, M, N, E], [N, H, E, M])
    y_im = Rearrange(re * b + im * a, [H, M, N, E], [N, H, E, M])
}

layer FrequencyAttention(q_re: [N, H, E, Q], q_im: [N, H, E, Q], k_re: [N, H, E, M], k_im: [N, H, E, M])
    -> (y_re: [N, H, E, Q], y_im: [N, H, E, Q]) {
    """
    Attention between frequencies (equations 6 and 7) with a complex tanh in place of the softmax. The keys are the
    values, too.
    """
    a = tanh(q_re' * k_re - q_im' * k_im)
    angle = q_re' * k_im + q_im' * k_re
    size = cos(angle).^2 + (a .* sin(angle)).^2
    b = sin(angle) .* cos(angle) .* (1.0 .- a.^2) ./ size
    a = a ./ size
    y_re = k_re * a' - k_im * b'
    y_im = k_im * a' + k_re * b'
}

layer FourierBlock(x: [N, T, D]; heads: int, dropped: (int...)) -> (y: [N, T, D]) {
    """
    Frequency enhanced block (equations 3 and 4) for self-attention. As in the released code the results go to the
    lowest places of the new spectrum, and the numbers behind the inverse transform, channel after channel, are read
    as step after step.
    """
    (re, im) = Spectrum(x; heads, dropped)
    (re, im) = ChannelMix(re, im)
    let above = (0, 0, 0, 0, 0, 0, 0, len(dropped) + 1)
    y = Reshape(IRFFT(Pad(re; pads=above), Pad(im; pads=above); length=T), [N, T, D])
}

layer FourierAttention(q: [N, T, D], k: [N, M, D]; heads: int, dropped: (int...), key_dropped: (int...))
    -> (y: [N, T, D]) {
    """
    Frequency enhanced attention (equation 7) from the decoder to the encoder. The results return to their
    frequencies and are divided by the square of the width.
    """
    (q_re, q_im) = Spectrum(q; heads, dropped)
    (k_re, k_im) = Spectrum(k; heads, dropped=key_dropped)
    (re, im) = FrequencyAttention(q_re, q_im, k_re, k_im)
    (re, im) = ChannelMix(re, im)
    h = IRFFT(Placed(re; length=T, dropped), Placed(im; length=T, dropped); length=T) / D^2
    y = Reshape(h, [N, T, D])
}

layer Halve(x: [N, T, C, K], wavelets: [L, L]) -> (smooth: [N, T ÷ 2, C, K], detail: [N, T ÷ 2, C, K]) {
    """One step of the multiwavelet transform: every two steps become a smooth part and the detail that it lacks."""
    (smooth, detail) = Split(Concat(x[:, 0:2:end], x[:, 1:2:end], axis=3) * wavelets, (K, K), axis=3)
}

layer Double(smooth: [N, T, C, K], detail: [N, T, C, K], wavelets: [L, L]) -> (x: [N, 2T, C, K]) {
    """Undoes `Halve`; the matrix is orthogonal."""
    (even, odd) = Split(Concat(smooth, detail, axis=3) * wavelets', (K, K), axis=3)
    x = Rearrange(Stack(even, odd, axis=2), [N, T, two, C, K], [N, (T, two), C, K])
}

layer PowerOfTwo(x: [N, T, S...]; length: int) -> (y: [N, length, S...]) {
    """Repeats the first steps behind the last one up to a length that can be halved again and again."""
    y = x
    if length > T {
        y = Concat(x, x[:, 0:length - T], axis=1)
    }
}

layer LowPass(x: [N, T, C, K]; modes: int) -> (y: [N, T, C, K]) {
    """Mixes all channels at each of the lowest frequencies with a complex matrix and drops the others."""
    let count = min(modes, T ÷ 2 + 1)
    param weight_re: [C * K, C * K, modes]
    param weight_im: [C * K, C * K, modes]
    (re, im) = RFFT(Rearrange(x, [N, T, C, K], [N, (C, K), T]))
    re = Rearrange(re[:, :, 0:count], [N, D, M], [M, N, D])
    im = Rearrange(im[:, :, 0:count], [N, D, M], [M, N, D])
    a = Rearrange(weight_re[:, :, 0:count], [D, out, M], [M, D, out])
    b = Rearrange(weight_im[:, :, 0:count], [D, out, M], [M, D, out])
    new_re = Rearrange(re * a - im * b, [M, N, D], [N, D, M])
    new_im = Rearrange(re * b + im * a, [M, N, D], [N, D, M])
    let above = (0, 0, 0, 0, 0, T ÷ 2 + 1 - count)
    h = IRFFT(Pad(new_re; pads=above), Pad(new_im; pads=above); length=T)
    y = Rearrange(h, [N, (C, K), T], [N, T, C, K])
}

layer Scales(x: [N, T, C, K], wavelets: [L, L]; levels: int, detail_up: layer, smooth_up: layer, rest: layer, last: layer)
    -> (y: [N, T, C, K]) {
    """Works on the detail and the smooth part of every scale with the same three layers and puts them together."""
    (smooth, detail) = Halve(x, wavelets)
    up = detail_up(detail) + smooth_up(smooth)
    kept = rest(detail)
    if levels > 1 {
        smooth = Scales(smooth, wavelets; levels=levels - 1, detail_up, smooth_up, rest, last)
    } else {
        smooth = last(smooth)
    }
    y = Double(smooth + kept, up, wavelets)
}

layer WaveletBlock(x: [N, T, D]; channels: int = 128, degree: int = 8, ignored: int = 3, modes: int = 16)
    -> (y: [N, T, D]) {
    """
    Frequency enhanced block with multiwavelets (figure 5). `wavelets` holds the Legendre filters, which are fixed. The
    lowest `ignored` levels are left out.
    """
    state wavelets: [2degree, 2degree]
    let detail_up = LowPass(; modes)
    let smooth_up = LowPass(; modes)
    let rest = LowPass(; modes)
    let last = Linear(; out=degree)
    h = Rearrange(Linear(x; out=channels * degree), [N, T, (channels, degree)], [N, T, channels, degree])
    h = PowerOfTwo(h; length=2^ceil(log(T) / log(2) - 1e-9))
    h = Scales(h, wavelets; levels=floor(log(T) / log(2) + 1e-9) - ignored, detail_up, smooth_up, rest, last)
    y = Linear(Rearrange(h[:, 0:T], [N, T, channels, degree], [N, T, (channels, degree)]); out=D)
}

layer LowAttention(q: [N, T, C, K], k: [N, T, C, K]; modes: int, scale: float) -> (y: [N, T, C, K]) {
    """Attention between the lowest frequencies, without weights of its own."""
    let count = min(modes, T ÷ 2)
    (q_re, q_im) = RFFT(Rearrange(q, [N, T, C, K], [N, K, C, T]))
    (k_re, k_im) = RFFT(Rearrange(k, [N, T, C, K], [N, K, C, T]))
    (re, im) = FrequencyAttention(q_re[:, :, :, 0:count], q_im[:, :, :, 0:count], k_re[:, :, :, 0:count], k_im[:, :, :, 0:count])
    let above = (0, 0, 0, 0, 0, 0, 0, T ÷ 2 + 1 - count)
    y = Rearrange(IRFFT(Pad(re; pads=above), Pad(im; pads=above); length=T) * scale, [N, K, C, T], [N, T, C, K])
}

layer AttentionScales(q: [N, T, C, K], k: [N, T, C, K], wavelets: [L, L]; levels: int, modes: int, scale: float)
    -> (y: [N, T, C, K]) {
    """Attention between the parts of queries and keys on every scale."""
    (q_smooth, q_detail) = Halve(q, wavelets)
    (k_smooth, k_detail) = Halve(k, wavelets)
    kept = LowAttention(q_detail, k_detail; modes, scale)
    up = kept + LowAttention(q_smooth, k_smooth; modes, scale)
    if levels > 1 {
        smooth = AttentionScales(q_smooth, k_smooth, wavelets; levels=levels - 1, modes, scale)
    } else {
        smooth = LowAttention(q_smooth, k_smooth; modes, scale)
    }
    y = Double(smooth + kept, up, wavelets)
}

layer WaveletAttention(q: [N, T, D], k: [N, M, D]; channels: int = 64, degree: int = 8, ignored: int = 3, modes: int = 64)
    -> (y: [N, T, D]) {
    """Frequency enhanced attention with multiwavelets. The keys get zeros, or lose steps, to be as long as the queries."""
    state wavelets: [2degree, 2degree]
    let length = 2^ceil(log(T) / log(2) - 1e-9)
    let levels = floor(log(T) / log(2) + 1e-9) - ignored
    q = Rearrange(Linear(q; out=channels * degree), [N, T, (channels, degree)], [N, T, channels, degree])
    k = Rearrange(Linear(k; out=channels * degree), [N, M, (channels, degree)], [N, M, channels, degree])
    if T > M {
        k = Pad(k; pads=(0, 0, 0, 0, 0, T - M, 0, 0))
    } else {
        k = k[:, 0:T]
    }
    h = AttentionScales(PowerOfTwo(q; length), PowerOfTwo(k; length), wavelets; levels, modes, scale=1.0 / D^2)
    y = Linear(Rearrange(h[:, 0:T], [N, T, channels, degree], [N, T, (channels, degree)]); out=D)
}

layer FeedForward(x: [N, T, D]; hidden: int) -> (y: [N, T, D]) {
    """Two linear layers without bias."""
    y = Linear(GELU(Linear(x; out=hidden, use_bias=false)); out=D, use_bias=false)
}

layer EncoderLayer(x: [N, T, D]; block: layer, hidden: int, windows: (int...)) -> (y: [N, T, D]) {
    """Keeps only the season of each result (equation 1)."""
    (h, _) = Decomposition(x + Linear(block(Linear(x; out=D)); out=D); windows)
    (y, _) = Decomposition(h + FeedForward(h; hidden); windows)
}

layer DecoderLayer(x: [N, T, D], memory: [N, M, D];
                   block: layer, attention: layer, hidden: int, windows: (int...), features: int)
    -> (y: [N, T, D], trend: [N, T, features]) {
    """Refines the season and gives the trend that was split off on the way (equation 2)."""
    (h, first) = Decomposition(x + Linear(block(Linear(x; out=D)); out=D); windows)
    (h, second) = Decomposition(h + Linear(attention(Linear(h; out=D), Linear(memory; out=D)); out=D); windows)
    (y, third) = Decomposition(h + FeedForward(h; hidden); windows)
    trend = Ring(first + second + third; out=features)
}

layer SeasonalNorm(x: [N, T, D]) -> (y: [N, T, D]) {
    """Layer normalization whose result has the mean 0 over time, as a season should."""
    h = LayerNorm(x)
    y = h .- Mean(h; axes=1, keepdims=true)
}

layer Forecaster(past: [N, W, C], past_time: [N, W, F], future_time: [N, P, F];
                 encoder_block: layer, decoder_block: layer, attention: layer, start: int, dim: int, hidden: int,
                 encoder_layers: int, decoder_layers: int, windows: (int...))
    -> (season: [N, P, C], trend: [N, P, C]) {
    """
    The frame of Autoformer around the blocks. The decoder starts with the season of the last `start` steps and zeros,
    and with their trend and the mean of the window. All layers of the encoder share the weights of one block.
    """
    (season, trend) = Decomposition(past; windows)
    season = Concat(season[:, W - start:end], zeros([N, P, C]), axis=1)
    trend = Concat(trend[:, W - start:end], Expand(Mean(past; axes=1, keepdims=true), [N, P, C]), axis=1)
    memory = DataEmbedding(past, past_time; dim)
    for _ in 0:encoder_layers {
        memory = EncoderLayer(memory; block=encoder_block, hidden, windows)
    }
    memory = SeasonalNorm(memory)
    h = DataEmbedding(season, Concat(past_time[:, W - start:end], future_time, axis=1); dim)
    for _ in 0:decoder_layers {
        (h, more) = DecoderLayer(h, memory; block=decoder_block, attention, hidden, windows, features=C)
        trend = trend + more
    }
    season = Linear(SeasonalNorm(h); out=C)[:, start:end]
    trend = trend[:, start:end]
}

model FEDformer(past: [N, window, features], past_time: [N, window, marks], future_time: [N, horizon, marks];
                window: int = 96, horizon: int = 96, start: int = 48, features: int = 7, marks: int = 4,
                dim: int = 512, heads: int = 8, hidden: int = 2048, encoder_layers: int = 2, decoder_layers: int = 1,
                windows: (int...) = (24,), encoder_dropped: (int...) = (),
                decoder_dropped: (int...) = (11, 15, 17, 19, 33, 40, 50, 53),
                query_dropped: (int...) = (11, 12, 25, 26, 32, 38, 67, 70), key_dropped: (int...) = ())
    -> (forecast: [N, horizon, features], season: [N, horizon, features], trend: [N, horizon, features]) {
    """
    FEDformer-f for the hourly data of a transformer (ETTh1), four days ahead. At most 64 frequencies are kept, drawn at
    random once before training; the defaults are the ones that the released code drops with its random seed.
    """
    let encoder_block = FourierBlock(; heads, dropped=encoder_dropped)
    let decoder_block = FourierBlock(; heads, dropped=decoder_dropped)
    let attention = FourierAttention(; heads, dropped=query_dropped, key_dropped)
    (season, trend) = Forecaster(past, past_time, future_time; encoder_block, decoder_block, attention, start, dim,
                                 hidden, encoder_layers, decoder_layers, windows)
    forecast = season + trend
}

model FEDformerWavelet(past: [N, window, features], past_time: [N, window, marks], future_time: [N, horizon, marks];
                       window: int = 96, horizon: int = 96, start: int = 48, features: int = 7, marks: int = 4,
                       dim: int = 512, hidden: int = 2048, encoder_layers: int = 2, decoder_layers: int = 1,
                       windows: (int...) = (24,), ignored: int = 3, modes: int = 64)
    -> (forecast: [N, horizon, features], season: [N, horizon, features], trend: [N, horizon, features]) {
    """FEDformer-w: the same frame with blocks on several scales of time."""
    let encoder_block = WaveletBlock(; ignored)
    let decoder_block = WaveletBlock(; ignored)
    let attention = WaveletAttention(; ignored, modes)
    (season, trend) = Forecaster(past, past_time, future_time; encoder_block, decoder_block, attention, start, dim,
                                 hidden, encoder_layers, decoder_layers, windows)
    forecast = season + trend
}
```

- **Fidelity:** faithful to the authors' code. We trained a transcription with the settings of their
  script on ETTh1, 96 hours. FEDformer-f, three random starts: squared error 0.376, 0.377 and 0.377,
  absolute error 0.415, 0.414 and 0.414 (paper: 0.376 and 0.419). For 336 hours 0.469 (0.459).
  FEDformer-w, one run: 0.444 (0.395). The exports give the same numbers.
- **Export against transcription:** within 4e-5 for random weights whose results reach 20, for both
  bases, one or three moving averages and several layers. For FEDformer-f with 96 and 144 steps the
  difference is 0.0015: the Fourier transform of onnxruntime has a relative error of 1e-5 for
  lengths that are no power of two, and the complex tanh has poles.
- **Scrambled steps:** behind the inverse transform of FEDformer-f the numbers lie channel after
  channel. The code reads them as step after step, so that each new step gets 512 numbers in a row
  from a few neighboring channels, which cover several times the whole length. The next linear layer
  has to cope with this. FEDformer-w does not have this error.
- **Moved frequencies:** the frequency block of the code puts its results at the lowest places of
  the new spectrum, not at the chosen frequencies. This matters only where frequencies are dropped.
  The attention puts them back correctly.
- **One moving average:** the published script uses a single window of 24 steps. `windows` takes
  several.
- **Shared weights:** all encoder layers use the same frequency block.
- **Values:** the attention uses the keys as values, too.
- **Weights left out:** the code has projections for keys and values that nothing reads (1.8 million
  numbers in each version, and a few more in FEDformer-w). Dropout, Chebyshev filters and the
  softmax variant are left out as well.
- **Std ops:** `Conv`, `Pad`, `Linear`, `SeriesDecomposition`, `Softmax`, `Unsqueeze`, `Sum`,
  `Stack`, `RFFT`, `Rearrange`, `Gather`, `const`, `tanh`, `cos`, `sin`, `Reshape`, `IRFFT`,
  `Split`, `Concat`, `GELU`, `LayerNorm`, `Mean`, `zeros`, `Expand`.
- **Local layers:** `Spectrum` and `Placed` (choice of frequencies), `ChannelMix`,
  `FrequencyAttention`, `FourierBlock`, `FourierAttention`; `Halve`, `Double`, `PowerOfTwo`,
  `LowPass`, `Scales` and `AttentionScales` (both call themselves), `LowAttention`, `WaveletBlock`,
  `WaveletAttention`; `Ring`, `DataEmbedding`, `Decomposition`, `FeedForward`, `EncoderLayer`,
  `DecoderLayer`, `SeasonalNorm` and `Forecaster` (the frame).
- **ONNX:** both models export with `sinnd-onnx`. `FEDformer` has 366 nodes and 20,231,687 real
  numbers as weights, `FEDformerWavelet` 2,379 nodes and 212,912,279. Real and imaginary parts are
  counted one by one here. The filters are a `state`, as the code stores them with the weights.

## References

- **Paper:** Tian Zhou, Ziqing Ma, Qingsong Wen, Xue Wang, Liang Sun, Rong Jin, "FEDformer:
  Frequency Enhanced Decomposed Transformer for Long-term Series Forecasting", ICML 2022,
  <https://arxiv.org/abs/2201.12740>
- **Code:** <https://github.com/MAZiqing/FEDformer>
- **Reference implementation:** Time-Series-Library,
  <https://github.com/thuml/Time-Series-Library/blob/main/models/FEDformer.py>
- **Further reading:** Ailing Zeng et al., "Are Transformers Effective for Time Series Forecasting?"
  (DLinear), <https://arxiv.org/abs/2205.13504>
