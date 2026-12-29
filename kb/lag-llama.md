---
name: Lag-Llama
authors: [Kashif Rasul, Arjun Ashok, Andrew Robert Williams, Hena Ghonia, Rishika Bhagwatkar, et al.]
organization: [Morgan Stanley, ServiceNow Research, Université de Montréal, Mila - Quebec AI Institute, McGill University]
published: 2023-10-12
field: time-series
tags: [forecasting, univariate, probabilistic, foundation-model, zero-shot, transformer, decoder-only, autoregressive, lags, rope, student-t]
parameters:
  Lag-Llama: 2.45M
license: Apache-2.0
sinnd: faithful
---

# Lag-Llama

Lag-Llama is a small pre-trained model that forecasts series it has never seen. It is a decoder in
the style of LLaMA whose tokens hold values from 84 earlier times, from the step before to about
three years back for daily data. It gives a probability distribution for the next value and draws
whole futures from it. Its authors call it the first open-source foundation model for forecasting.

## Purpose and applications

Forecasting models used to be trained for one data set each. In language and vision, one large model
serves many tasks. Lag-Llama tries the same for series: train once on many data sets, then forecast
others at once (*zero-shot*) or after a little further training.

A difficulty are the different rhythms of the data. An hourly series repeats after 24 steps, a
monthly one after 12. The model must work for rhythms it has not been trained on.

The weights and the code are public. The model needs no GPU, and it is a common point of comparison
for later pre-trained models.

## Key innovations

- **Lags as tokens**: a token does not hold one value but the values 0, 7, 8, 10, ... up to 1,092
  steps before. The list joins the lags that suit data per quarter, month, week, day, hour, minute
  and second. So the model sees seasons of any rhythm without being told the rhythm.
- **Date and time as numbers**: second, minute, hour, weekday, day of the month and day of the year.
  For most series all but a few of them stand still, which hints at the rhythm.
- **Robust scaling**: median and interquartile range in place of mean and deviation, so single
  outliers do little harm. Both numbers are also part of every token, as logarithms.
- **Training on many sets**: series are drawn in proportion to the size of the sets. Mixing and
  masking of frequencies (Freq-Mix, Freq-Mask) enlarges the data.

## Architecture

Reference variant: the released model, 32 steps of context, 24 steps ahead.

| Stage | Operation | Output shape |
|---|---|---|
| Input | the last 32 values and 1,092 before them; which are known; calendar | `[N, 1124]` twice, `[N, 55, 6]` |
| Scaling | median and interquartile range of the known values | `[N, 1124]` |
| Tokens | 84 lags, 2 numbers for size and spread, 6 for the calendar | `[N, 32, 92]` |
| Embedding | linear layer | `[N, 32, 144]` |
| Decoder, 8 blocks | RMSNorm, causal attention with 9 heads of 16 and rotary positions; RMSNorm, SwiGLU with 512 units | `[N, 32, 144]` |
| Distribution | three linear layers on the last token: degrees of freedom, mean and scale of a Student's t distribution | `[N, 1]` three times |
| Drawing | a random value, scaled back and appended; the next step starts at the scaling | `[N, 100, 24]` |

- **Degrees of freedom** are 2 plus a positive number, so the variance is always finite.
- **Growing context**: the tokens of drawn steps are added to the 32 of the start. Median and range
  are computed again with the drawn values in every step.
- **Paper and code differ** in details. The paper computes the interquartile range from the medians
  of both halves, the code interpolates between neighbors. The paper names calendar features up to
  the quarter of the year, the code has six up to the day of the year.

## Features

- **Input:** one series; several variables are forecast one by one. Missing values are left out of
  the scaling and count as 0.
- **Horizon:** any, one step at a time.
- **Output:** 100 random futures. With the option `use_single_pass_sampling` of the code, the
  network runs once per step and only the mean is appended, which is faster but not a true joint
  draw.
- **Context:** 32 steps in training. The authors advise to try 32 to 1,024, and to stretch the
  rotary positions for more than 32 (`stretch` in the block).
- **Kept keys and values:** optional in the code. The old tokens then keep their old scaling, so the
  result differs slightly.

## Compute and data

- **Data:** 27 open data sets from energy, transport, nature, air quality, cloud computing and
  finance. 20 are for training: 7,965 series with about 352 million steps. Seven are kept for the
  test.
- **Training:** a random search over 100 settings on one Nvidia P100 with 12 GB; rate 1e-4, batches
  of 256.
- **Zero-shot, unseen sets:** average rank 6.7 among 15 entries, behind five models trained for the
  task, the best of them the Temporal Fusion Transformer with 5.0. The error (CRPS) is 0.011 for
  exchange rates and 0.063 for ETTm2.
- **After fine-tuning:** average rank 2.8, the best of all, with the lowest error in three of seven
  sets. With only 20% to 80% of the history it also ranks first on average.
- **Our run, zero-shot:** exchange rates, last 30 days of 8 currencies: 0.0107, as in the paper. But
  the last value repeated has 0.0092. Oil temperature of ETTm2, the last 200 windows of 6 hours:
  0.050, last value repeated 0.073.
- **Longer context in our run** made both worse: with 128 steps and stretched positions 0.0142 for
  the exchange rates; for the last 40 windows of ETTm2 0.101 in place of 0.048.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Negative binomial or quantile network | 2024 | other outputs in the code; not in the released model | — |
| Lag-Llama fine-tuned | 2024 | further training on the target data; the authors tune context and rate | — |
| TimesFM | 2023 | patches of 32 steps, forecasts 128 steps at once | [TimesFM](timesfm.md) |
| Chronos | 2024 | values become words of a vocabulary | [Chronos](chronos.md) |
| Moirai | 2024 | patches of several variables, a mixture of distributions | [Moirai](moirai.md) |

## Lineage

- **Predecessors:** [LLaMA](llama.md) for the blocks; [DeepAR](deepar.md) for lags, scaling and
  drawing step by step; the GluonTS library, on which the code is built.
- **Compared with:** [DeepAR](deepar.md), [PatchTST](patchtst.md),
  [Temporal Fusion Transformer](temporal-fusion-transformer.md), [N-BEATS](n-beats.md),
  [Informer](informer.md), [Autoformer](autoformer.md), ETSformer, GPT4TS, ARIMA and others.
- **Next pre-trained models:** [TimesFM](timesfm.md), [Chronos](chronos.md), [Moirai](moirai.md),
  [MOMENT](moment.md), [Time-MoE](time-moe.md).

## Strengths and weaknesses

### Strengths

- Tiny: 2.45 million weights, 10 MB, against 200 million of TimesFM.
- Gives a full distribution and joint draws over the horizon, not only a line.
- Any rhythm and any horizon.
- Gains a lot from a little further training.

### Weaknesses

- Zero-shot it trails models trained for the task; for exchange rates in our run even the last
  value.
- One step at a time with 100 draws is slow for long horizons, and errors add up.
- Needs 1,092 steps before the context to fill all lags; missing ones are 0.
- No links between series and no other known facts than the calendar.
- In the study of the Chronos authors it is weaker than Chronos and Moirai.

## SiNND

```sinnd
import std.nn

layer Repeat(x: [N, S...]; times: int) -> (y: [N * times, S...]) {
    """Every row `times` times, one after the other."""
    y = Reshape(Expand(Unsqueeze(x; axis=1), [N, times, S...]), [N * times, S...])
}

layer RobustScale(x: [N, W], known: [N, W]) -> (center: [N, 1], spread: [N, 1]) {
    """
    Median and interquartile range of the known values (section 4.4). Of two middle values the lower one is the median. A
    series without known values gets 0 and 1.
    """
    (sorted, _) = TopK(Where(known .> 0.5, x, 3.4e38); k=W, axis=1, largest=false)
    count = Sum(Where(known .> 0.5, 1, 0); axes=1, keepdims=true)
    last = max(count - 1, 0)
    (low, middle, high) = for quarter in (1, 2, 3) {
        place = FloorDiv(quarter * last, 4)
        value = GatherElements(sorted, place; axis=1)
        if quarter != 2 {
            above = GatherElements(sorted, min(place + 1, last); axis=1)
            value = value + Gather(const((0.0, 0.25, 0.5, 0.75)), Mod(quarter * last, 4)) .* (above - value)
        }
        yield value
    }
    center = Where(count .> 0, middle, 0.0)
    spread = Where(count .> 0, max(high - low, 1e-10), 1.0)
}

layer Tokens(x: [N, W], known: [N, W], calendar: [N, T, F]; lags: (int...)) -> (tokens: [N, T, len(lags) + 2 + F], center: [N, 1], spread: [N, 1]) {
    """
    A token for each of the last `T` steps (section 4.1): the scaled values `lag` steps before, the size and the spread of the
    series, the calendar. Lag 0 is the value of the step itself.
    """
    (center, spread) = RobustScale(x, known)
    scaled = (x .- center) ./ spread
    lagged = for lag in lags {
        yield scaled[:, W - T - lag:W - lag]
    }
    summary = Concat(log(1.0 + abs(center)), log(spread), axis=1)
    tokens = Concat(Stack(lagged..., axis=2), Expand(Unsqueeze(summary; axis=1), [N, T, 2]), calendar, axis=2)
}

layer Attention(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; heads: int) -> (y: [N, T, D]) {
    """Causal self-attention with rotary positions. No projection has a bias."""
    q = RotaryEmbedding(Linear(x; out=D, use_bias=false), cos_cache, sin_cache; heads)
    k = RotaryEmbedding(Linear(x; out=D, use_bias=false), cos_cache, sin_cache; heads)
    v = Linear(x; out=D, use_bias=false)
    y = Linear(ScaledDotProductAttention(q, k, v; heads, causal=true); out=D, use_bias=false)
}

layer Decoder(tokens: [N, T, F]; layers: int, heads: int, head_dim: int, hidden: int, stretch: float)
    -> (y: [N, T, heads * head_dim]) {
    """The blocks of LLaMA (section 4.2)."""
    positions = Expand(arange(T, step=1.0) / stretch, [N, T])
    (cos_cache, sin_cache) = RotaryCache(positions; dim=head_dim)
    y = Linear(tokens; out=heads * head_dim)
    for i in 0:layers {
        y = y + Attention(RMSNorm(y), cos_cache, sin_cache; heads)
        y = y + GatedMLP(RMSNorm(y); hidden)
    }
    y = RMSNorm(y)
}

layer StudentT(h: [N, D]) -> (freedom: [N, 1], mean: [N, 1], scale: [N, 1]) {
    """The distribution of the next scaled value (section 4.3)."""
    freedom = 2.0 + Softplus(Linear(h; out=1))
    mean = Linear(h; out=1)
    scale = max(Softplus(Linear(h; out=1)), 1.1920929e-7)
}

layer Draw(freedom: [N, 1], mean: [N, 1], scale: [N, 1]) -> (z: [N, 1]) {
    """A random value of the distribution from two even draws (polar method of Bailey)."""
    radius = sqrt(freedom .* (random_uniform_like(mean; low=1.2e-38).^(-2.0 ./ freedom) - 1.0))
    z = mean + scale .* radius .* cos(6.283185307179586 * random_uniform_like(mean))
}

model LagLlama(past: [N, C + 1092], known: [N, C + 1092], calendar: [N, C + P - 1, 6];
               C: int = 32, P: int = 24, samples: int = 100, layers: int = 8, heads: int = 9, head_dim: int = 16,
               hidden: int = 512, stretch: float = 1.0)
    -> (paths: [N, samples, P]) {
    """
    Draws `samples` possible futures of `P` steps. Each value drawn is appended to the series, which is then scaled again and
    read from the start of the context. `known` is 0 for missing values and in front of a short series. `calendar` holds
    second, minute, hour, weekday, day of the month and day of the year from -0.5 to 0.5.
    """
    let lags = (0, 7, 8, 10, 11, 12, 13, 14, 19, 20, 21, 22, 23, 24, 26, 27, 28, 29, 30, 34, 35, 36, 46, 47, 48, 50, 51, 52, 55,
                57, 58, 59, 60, 61, 70, 71, 72, 83, 94, 95, 96, 102, 103, 104, 117, 118, 119, 120, 121, 142, 143, 144, 154,
                155, 156, 166, 167, 168, 177, 178, 179, 180, 181, 334, 335, 336, 362, 363, 364, 502, 503, 504, 670, 671, 672,
                718, 719, 720, 726, 727, 728, 1090, 1091, 1092)
    let T = C + P - 1
    calendar = Repeat(calendar; times=samples)
    empty = zeros([N, P])
    series = Repeat(Concat(Where(known .> 0.5, past, 0.0), empty, axis=1); times=samples)
    seen = Repeat(Concat(known, empty, axis=1); times=samples)
    drawn = scan step in arange(P) {
        (tokens, center, spread) = Tokens(series[:, 0:T + 1092], seen[:, 0:T + 1092], calendar; lags)
        h = Gather(Decoder(tokens; layers, heads, head_dim, hidden, stretch), C - 1 + step; axis=1)
        (freedom, mean, scale) = StudentT(h)
        z = center + spread .* Draw(freedom, mean, scale)
        here = arange(C + P + 1092) .== C + 1092 + step
        series = Where(here, z, series)
        seen = Where(here, 1.0, seen)
        yield z[:, 0]
    }
    paths = Reshape(drawn', [N, samples, P])
}
```

- **Fidelity:** faithful to the authors' PyTorch code with the released weights, without kept keys
  and values (the default of its estimator). Our transcription and the export agree within 8e-6 for
  drawn paths of values up to 100, with gaps, short series, two contexts and stretched positions.
- **Random numbers:** the code draws from the t distribution of PyTorch. The block computes it from
  two even numbers by an exact formula; a million draws fit the distribution for 2.1, 3.7 and 12
  degrees of freedom (Kolmogorov-Smirnov distance below 0.0006).
- **Scores of the export** with its own draws: 0.0107 for the exchange rates, 0.056 for 24 windows
  of ETTm2 (transcription 0.057).
- **Left out:** training, the other outputs and scalings, dynamic stretching of the positions.
- **Std ops:** `Reshape`, `Expand`, `Unsqueeze`, `TopK`, `Where`, `Sum`, `max`, `FloorDiv`,
  `GatherElements`, `min`, `Gather`, `const`, `Mod`, `Concat`, `log`, `abs`, `Stack`,
  `RotaryEmbedding`, `Linear`, `ScaledDotProductAttention`, `arange`, `RotaryCache`, `RMSNorm`,
  `GatedMLP`, `Softplus`, `sqrt`, `random_uniform_like`, `cos`, `zeros`.
- **Local layers:** `Repeat`, `RobustScale`, `Tokens`, `Attention`, `Decoder`, `StudentT` and
  `Draw`.
- **ONNX:** exports with `sinnd-onnx`: 41 nodes, one of them the `Scan` loop with the network, and
  2,449,299 parameters, as in the paper.

## References

- **Paper:** Kashif Rasul, Arjun Ashok, Andrew Robert Williams, Hena Ghonia, Rishika Bhagwatkar, et
  al., "Lag-Llama: Towards Foundation Models for Probabilistic Time Series Forecasting", 2023,
  <https://arxiv.org/abs/2310.08278>
- **Code:** <https://github.com/time-series-foundation-models/lag-llama>
- **Weights:** <https://huggingface.co/time-series-foundation-models/Lag-Llama>
- **Reference implementation:** GluonTS for scaling, lags and calendar,
  <https://github.com/awslabs/gluonts>
