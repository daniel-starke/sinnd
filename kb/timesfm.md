---
name: TimesFM
aliases: [Time-series Foundation Model]
authors: [Abhimanyu Das, Weihao Kong, Rajat Sen, Yichen Zhou]
organization: [Google Research]
published: 2023-10-14
venue: ICML 2024
field: time-series
tags: [forecasting, univariate, foundation-model, zero-shot, transformer, decoder-only, patches, quantiles, autoregressive]
parameters:
  TimesFM 1.0: 204M
  TimesFM 2.0: 499M
  TimesFM 2.5: 231M
  TimesFM 3.0: 331M
license: Apache-2.0 (weights of version 3.0 for non-commercial use only)
sinnd: faithful
---

# TimesFM

TimesFM is Google's pre-trained model for forecasting. It reads a series in pieces of 32 steps with
a decoder like that of a language model and writes the next 128 steps at once. Trained on about 100
billion values, mostly page views of Wikipedia, it forecasts unseen series almost as well as models
trained for them.

## Purpose and applications

A forecasting model for a new data set takes training, validation and tuning. The authors ask if one
model can replace that, as large language models do for text. For this they needed a lot of data,
and a model that accepts any length of the past and any horizon.

TimesFM serves retail, finance, energy, traffic and other data. Google offers it in BigQuery and in
its spreadsheets. The versions up to 2.5 are open for any use.

## Key innovations

- **Patches with a causal decoder**: [PatchTST](patchtst.md) reads all patches at once and learns
  one forecast per window. Here every patch forecasts what follows it, so each window teaches many
  lengths of the past at once.
- **Output longer than input**: a patch of 32 steps forecasts 128. A horizon of 512 needs 4 rounds
  in place of 16. In the paper the error falls steadily from 8 to 128 steps.
- **Masking of the start**: a random part of the first patch is hidden in training. Together with
  the causal order the model meets every length from 1 to 512.
- **Data**: page views of Wikipedia, Google Trends, open sets and 3 million artificial series. The
  artificial ones help with rhythms that are rare in the real data, such as 15 minutes.

## Architecture

Reference variant: TimesFM 1.0, 512 steps back, 128 steps ahead.

| Stage | Operation | Output shape |
|---|---|---|
| Input | values, which are known, and a class for the rhythm (0 up to daily, 1 weekly or monthly, 2 quarterly or yearly) | `[N, 512]` twice, `[N]` |
| Scaling | mean and deviation of the first patch with at least three known values | `[N, 16, 32]` |
| Embedding | values and mask of a patch through a block with one hidden layer and a shortcut, plus vector of the rhythm and sines for the position | `[N, 16, 1280]` |
| Decoder, 20 blocks | RMSNorm and causal attention with 16 heads; LayerNorm and a ReLU network with 1,280 units | `[N, 16, 1280]` |
| Output | such a block again, on the last patch: the mean and 9 quantiles | `[N, 128, 10]` |
| Longer horizons | the mean is appended to the series, and the last 512 steps are read again | `[N, P, 10]` |

- **Scale of the scores**: in place of `1 / sqrt(80)` each dimension of a head has a learned factor,
  which starts at this value.
- **Short series** are filled up in front. Empty patches are hidden, and positions count from the
  first patch that is not empty.
- **Scaling by the first patch** keeps the order in time: statistics of the whole window would tell
  the early patches about the future.

**TimesFM 2.5** changes most parts:

- Each patch is scaled with mean and deviation of all values up to it. The class of the rhythm is
  gone.
- Rotary positions, RMSNorm for queries and keys, norms also behind attention and network, SiLU in
  place of ReLU, no biases.
- The median, not the mean, is appended for longer horizons.
- A second output block with 28 million weights gives the quantiles of 1,024 steps at once. Only
  their distances from the median are used.
- Options: the forecast of the mirrored series is subtracted, so a mirrored series gets a mirrored
  forecast; quantiles are kept in order; a series without negative values gets none.

## Features

- **Input:** one series. The code fills gaps with straight lines.
- **Context:** 512 steps for version 1.0, 2,048 for 2.0, 16,384 for 2.5 and 15,360 for 3.0.
- **Output:** mean and quantiles from 0.1 to 0.9. For versions 1.0 and 2.0 the authors call the
  quantiles experimental and not calibrated.
- **Known facts about the future:** a linear regression around the model (*XReg*) for versions up to
  2.5; built in since 3.0.
- **Checkpoints:** files for PyTorch, some also for JAX and `transformers`. The paper's smaller
  models with 17 and 70 million weights were not released.

## Compute and data

- **Data:** page views of Wikipedia from 2012 to 2023 (about 300 billion values before weighting),
  Google Trends for 22,000 queries (0.5 billion), M4, electricity, traffic, weather and more;
  artificial series of 2,048 steps. 80% of the examples are real.
- **Training:** 1.5 million steps with batches of 4,096; two days on 16 TPU v5e cores for the 200M
  model.
- **Monash archive, 18 sets, zero-shot:** absolute error relative to the last value repeated 0.685
  (geometric mean); N-BEATS, trained for each set, 0.701; DeepAR 0.748. With the arithmetic mean
  N-BEATS is slightly ahead (0.784 against 0.801).
- **ETT, 96 and 192 steps:** on the last window only, as good as PatchTST trained for the task.
- **Darts, 8 series:** 0.577; seasonal ARIMA 0.522 and GPT-3 as forecaster (llmtime) 0.488.
- **Version 2.0:** up to 25% better than 1.0 on leading benchmarks, says its README. **Version 3.0**
  ranks first on fev-bench and TIME and first of the pre-trained models on GIFT-Eval at its release
  in August 2026, by the authors' account.
- **Our run on ETTh1,** zero-shot, 512 steps back and 96 ahead, every eighth or sixteenth test
  window: version 1.0 has a squared error of 0.423 and an absolute one of 0.408 (the Time-MoE paper
  gives 0.414 and 0.404), version 2.5 0.391 and 0.384.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| TimesFM 2.0 | 2024 | 50 blocks, 2,048 steps, no sines for the position (`layers=50`, `C=2048`, `positions=false`) | — |
| TimesFM 2.5 | 2025 | half as large, scaling per patch, second output block (`TimesFM25` in the block) | — |
| TimesFM 3.0 | 2026 | attention between variables, covariates, patches of 64 steps ahead | — |
| Lag-Llama | 2023 | values at many lags as token, one step at a time, draws | [Lag-Llama](lag-llama.md) |
| Timer | 2024 | a decoder over patches for several tasks | [Timer](timer.md) |
| Time-MoE | 2024 | single values as tokens, mixture of experts | [Time-MoE](time-moe.md) |

## Lineage

- **Predecessors:** [GPT](gpt.md) for the decoder; [PatchTST](patchtst.md) for patches;
  [TiDE](tide.md), by part of the same authors, for the blocks at input and output.
- **Compared with:** [N-BEATS](n-beats.md), [DeepAR](deepar.md), [PatchTST](patchtst.md),
  [FEDformer](fedformer.md), [Autoformer](autoformer.md), [WaveNet](wavenet.md), ARIMA and llmtime.
- **Next pre-trained models:** [Chronos](chronos.md), [Moirai](moirai.md), [MOMENT](moment.md),
  [Toto](toto.md), [Sundial](sundial.md).

## Strengths and weaknesses

### Strengths

- Good forecasts without any training, for many fields and rhythms.
- Fast: 512 steps are only 16 tokens, and 128 steps come at once.
- Any length of the past and any horizon.
- Kept up by its authors, with four generations so far.

### Weaknesses

- No links between series and no known facts inside the model before version 3.0.
- Quantiles of the first two versions are not calibrated.
- Most training data are not published in the used form.
- The ETT results of the paper rest on a single window per set.
- Version 3.0 is not free for commercial use, apart from Google's own services.

## SiNND

```sinnd
import std.nn

layer ResidualBlock(x: [B..., I]; out: int, hidden: int, use_bias: bool = true) -> (y: [B..., out]) {
    """One hidden layer with a linear shortcut around it."""
    y = Linear(SiLU(Linear(x; out=hidden, use_bias)); out, use_bias) + Linear(x; out, use_bias)
}

layer DimScale(x: [N, T, D]; heads: int) -> (y: [N, T, D]) {
    """A learned factor for each dim of a head. It starts at `1 / sqrt(D / heads)`, the usual scale of the scores."""
    let E = D / heads
    param weight: [E]
    factor = 1.442695041 / sqrt(E) * Softplus(weight)
    y = x .* Reshape(Expand(factor, [heads, E]), [D])
}

layer KeyMask(known: [N, K]) -> (mask: [N, 1, K, K]) {
    """Hides empty patches. The number is finite, since an empty patch has nothing else to look at."""
    mask = Expand(Reshape(Where(known .> 0.5, 0.0, -1e30), [N, 1, 1, K]), [N, 1, K, K])
}

layer Block(x: [N, K, D], mask; heads: int) -> (y: [N, K, D]) {
    """Block of versions 1.0 and 2.0: causal attention behind an RMSNorm, then a ReLU network behind a LayerNorm."""
    (q, k, v) = Split(Linear(RMSNorm(x; eps=1e-6); out=3D), (D, D, D), axis=2)
    x = x + Linear(ScaledDotProductAttention(DimScale(q; heads), k, v, mask; heads, causal=true, scale=1.0); out=D)
    y = x + Linear(ReLU(Linear(LayerNorm(x; eps=1e-6); out=D)); out=D)
}

layer Decoder(x: [N, C], known: [N, C], @dtype(:int64) frequency: [N]; patch: int, ahead: int, dim: int, layers: int, heads: int,
              positions: bool)
    -> (y: [N, ahead, 10]) {
    """
    Forecasts the next `ahead` values. All values are scaled by mean and deviation of the first patch with at least three
    known values (section 5). The positions count from the first patch that is not empty.
    """
    let K = C / patch
    patches = Reshape(x .* known, [N, K, patch])
    seen = Reshape(known, [N, K, patch])
    count = Sum(seen; axes=2)
    enough = Where(count .>= 3.0, 1, 0)
    first = Where(Max(enough; axes=1) .> 0, ArgMax(enough; axis=1), K - 1)
    chosen = Where(arange(K) .== Unsqueeze(first; axis=1), 1.0, 0.0)
    weight = seen .* Unsqueeze(chosen; axis=2)
    total = max(Sum(weight; axes=(1, 2), keepdims=true), 1.0)
    mean = Sum(patches .* weight; axes=(1, 2), keepdims=true) ./ total
    deviation = max(sqrt(Sum(weight .* (patches .- mean).^2; axes=(1, 2), keepdims=true) ./ total), 1e-6)
    h = ResidualBlock(Concat((patches .- mean) ./ deviation .* seen, 1.0 - seen, axis=2); out=dim, hidden=dim)
    some = Max(seen; axes=2)
    if positions {
        place = Mod(arange(K) .- ArgMax(some; axis=1, keepdims=true), K)
        h = h + SinusoidalPositions(place; dim, order=:sin_cos, shift=1.0)
    }
    h = h .+ Unsqueeze(Embedding(frequency; num=3, dim); axis=1)
    mask = KeyMask(some)
    for i in 0:layers {
        h = Block(h, mask; heads)
    }
    y = Reshape(ResidualBlock(h[:, -1]; out=ahead * 10, hidden=dim), [N, ahead, 10]) .* deviation .+ mean
}

model TimesFM(past: [N, C], known: [N, C], @dtype(:int64) frequency: [N];
              C: int = 512, P: int = 128, patch: int = 32, ahead: int = 128, dim: int = 1280, layers: int = 20, heads: int = 16,
              positions: bool = true)
    -> (point: [N, P], quantiles: [N, P, 9]) {
    """
    TimesFM 1.0. Forecasts `P` steps, 128 at a time; each part is read like known values for the next one. `known` is 0 in front
    of a short series. `frequency` is 0 up to daily values, 1 for weeks and months, 2 for quarters and years. Version 2.0 has
    `layers=50`, `C=2048` and `positions=false`.
    """
    assert C % patch == 0, "`patch` must divide `C`"
    let decode = Decoder(; patch, ahead, dim, layers, heads, positions)
    series = past
    seen = known
    parts = for _ in 0:(P + ahead - 1) ÷ ahead {
        part = decode(series, seen, frequency)
        series = Concat(series, part[:, :, 0], axis=1)[:, -C:end]
        seen = Concat(seen, ones([N, ahead]), axis=1)[:, -C:end]
        yield part
    }
    forecast = Concat(parts..., axis=1)[:, 0:P]
    point = forecast[:, :, 0]
    quantiles = forecast[:, :, 1:end]
}

layer RunningScale(patches: [N, K, L], seen: [N, K, L]) -> (mean: [N, K, 1], deviation: [N, K, 1]) {
    """Mean and deviation of all known values up to each patch, so that no patch sees the future."""
    count = zeros([N, 1])
    mean_now = zeros([N, 1])
    squares = zeros([N, 1])
    (mean, spread) = scan (x, m) in (patches, seen), axis=1 {
        count = count + Sum(m; axes=1, keepdims=true)
        before = mean_now
        mean_now = before + Sum(m .* (x .- before); axes=1, keepdims=true) ./ max(count, 1.0)
        squares = squares + Sum(m .* (x .- before) .* (x .- mean_now); axes=1, keepdims=true)
        yield (mean_now, sqrt(max(squares, 0.0) ./ max(count, 1.0)))
    }
    deviation = Where(spread .< 1e-6, 1.0, spread)
}

layer RotaryBlock(x: [N, K, D], cos_cache: [N, K, R], sin_cache: [N, K, R], mask; heads: int) -> (y: [N, K, D]) {
    """Block of version 2.5: rotary positions, normalized queries and keys, a norm in front of and behind each part, no biases."""
    let E = D / heads
    (q, k, v) = Split(Linear(RMSNorm(x; eps=1e-6); out=3D, use_bias=false), (D, D, D), axis=2)
    q = RMSNorm(Reshape(RotaryEmbedding(q, cos_cache, sin_cache; heads), [N, K, heads, E]); eps=1e-6)
    k = RMSNorm(Reshape(RotaryEmbedding(k, cos_cache, sin_cache; heads), [N, K, heads, E]); eps=1e-6)
    a = ScaledDotProductAttention(DimScale(Reshape(q, [N, K, D]); heads), Reshape(k, [N, K, D]), v, mask; heads, causal=true, scale=1.0)
    x = x + RMSNorm(Linear(a; out=D, use_bias=false); eps=1e-6)
    h = Linear(SiLU(Linear(RMSNorm(x; eps=1e-6); out=D, use_bias=false)); out=D, use_bias=false)
    y = x + RMSNorm(h; eps=1e-6)
}

layer RotaryDecoder(x: [N, C], known: [N, C]; patch: int, ahead: int, reach: int, dim: int, layers: int, heads: int)
    -> (y: [N, ahead, 10], spreads: [N, reach, 10]) {
    """The next `ahead` values and, from a second head, the spread of the next `reach` ones."""
    let K = C / patch
    patches = Reshape(x .* known, [N, K, patch])
    seen = Reshape(known, [N, K, patch])
    (mean, deviation) = RunningScale(patches, seen)
    h = ResidualBlock(Concat((patches .- mean) ./ deviation .* seen, 1.0 - seen, axis=2); out=dim, hidden=dim)
    some = seen[:, :, patch - 1]
    (cos_cache, sin_cache) = RotaryCache(arange(K, step=1.0) .- Sum(1.0 - some; axes=1, keepdims=true); dim=dim / heads)
    mask = KeyMask(some)
    for i in 0:layers {
        h = RotaryBlock(h, cos_cache, sin_cache, mask; heads)
    }
    last = h[:, -1]
    m = mean[:, K - 1:K]
    s = deviation[:, K - 1:K]
    y = Reshape(ResidualBlock(last; out=ahead * 10, hidden=dim, use_bias=false), [N, ahead, 10]) .* s .+ m
    spreads = Reshape(ResidualBlock(last; out=reach * 10, hidden=dim, use_bias=false), [N, reach, 10]) .* s .+ m
}

model TimesFM25(past: [N, C], known: [N, C];
                C: int = 1024, P: int = 128, patch: int = 32, ahead: int = 128, reach: int = 1024, dim: int = 1280, layers: int = 20,
                heads: int = 16)
    -> (median: [N, P], quantiles: [N, P, 9]) {
    """
    TimesFM 2.5 with all options of the authors' example: the forecast of the mirrored series is subtracted, the second head
    gives the distances of the quantiles from the median, quantiles never cross, and a series without negative values gets a
    forecast without them.
    """
    assert C % patch == 0, "`patch` must divide `C`"
    assert P <= reach, "the second head reaches `reach` steps"
    let decode = RotaryDecoder(; patch, ahead, reach, dim, layers, heads)
    (up, down) = for sign in (1.0, -1.0) {
        series = sign * past
        seen = known
        (part, spreads) = decode(series, seen)
        medians = part[:, :, 5]
        for _ in 0:(P - 1) ÷ ahead {
            series = Concat(series, medians[:, -ahead:end], axis=1)
            seen = Concat(seen, ones([N, ahead]), axis=1)
            (part, _) = decode(series, seen)
            medians = Concat(medians, part[:, :, 5], axis=1)
        }
        yield Unsqueeze(medians[:, 0:P]; axis=2) .+ (spreads[:, 0:P] .- spreads[:, 0:P, 5:6])
    }
    forecast = for level in 1:10 {
        yield (up[:, :, level] - down[:, :, 10 - level]) / 2.0
    }
    centre = forecast[4]
    edge = centre
    lower = for level in (3, 2, 1, 0) {
        edge = min(edge, forecast[level])
        yield edge
    }
    edge = centre
    upper = for level in (5, 6, 7, 8) {
        edge = max(edge, forecast[level])
        yield edge
    }
    all = Stack(lower[3], lower[2], lower[1], lower[0], centre, upper..., axis=2)
    lowest = Where(Min(past; axes=1, keepdims=true) .>= 0.0, 0.0, -inf)
    quantiles = max(all, Unsqueeze(lowest; axis=2))
    median = quantiles[:, :, 4]
}
```

- **Fidelity:** faithful to the authors' PyTorch code with the released weights. `TimesFM` agrees
  with our transcription within 4e-5 for 512 and 256 steps back, full and short series, up to 200
  steps ahead. `TimesFM25` agrees within 7e-6 with a transcription with all options, up to 300 steps
  ahead, and that one within 3e-6 with `transformers`, which has no fix for crossing quantiles.
- **Scores of the exports** are those named above.
- **Left out:** filling of gaps, XReg, the split into moving average and rest, kept keys and values
  (they only save time), the scaling of the whole input before 2.5 (it cancels out), training,
  version 3.0.
- **Std ops:** `Linear`, `SiLU`, `sqrt`, `Softplus`, `Reshape`, `Expand`, `Where`, `Split`,
  `RMSNorm`, `ScaledDotProductAttention`, `ReLU`, `LayerNorm`, `Sum`, `Max`, `ArgMax`, `arange`,
  `Unsqueeze`, `max`, `Concat`, `Mod`, `SinusoidalPositions`, `Embedding`, `ones`, `zeros`,
  `RotaryEmbedding`, `RotaryCache`, `min`, `Stack`, `Min`.
- **Local layers:** `ResidualBlock`, `DimScale`, `KeyMask`, `Block`, `Decoder`, `RunningScale`,
  `RotaryBlock` and `RotaryDecoder`.
- **ONNX:** exports with `sinnd-onnx`: `TimesFM` 522 nodes and 203,568,960 parameters, `TimesFM25`
  1,346 nodes and 231,289,280 parameters. All counts equal the released files, for version 2.0 as
  well.

## References

- **Paper:** Abhimanyu Das, Weihao Kong, Rajat Sen, Yichen Zhou, "A decoder-only foundation model
  for time-series forecasting", ICML 2024, <https://arxiv.org/abs/2310.10688>
- **Code:** <https://github.com/google-research/timesfm>
- **Weights:** <https://huggingface.co/google/timesfm-1.0-200m-pytorch>,
  <https://huggingface.co/google/timesfm-2.0-500m-pytorch>,
  <https://huggingface.co/google/timesfm-2.5-200m-pytorch>,
  <https://huggingface.co/google/timesfm-3.0-pytorch>
- **Reference implementation:** `transformers`, `TimesFm2_5ModelForPrediction`,
  <https://github.com/huggingface/transformers>
