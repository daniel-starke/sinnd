---
name: MOMENT
aliases: [MOMENT-1]
authors: [Mononito Goswami, Konrad Szafer, Arjun Choudhry, Yifu Cai, Shuo Li, et al.]
organization: [Carnegie Mellon University, University of Pennsylvania]
published: 2024-02-06
venue: ICML 2024
field: time-series
tags: [foundation-model, forecasting, classification, anomaly-detection, imputation, self-supervised, masked-modeling, transformer, encoder-only, t5, patches]
parameters:
  MOMENT-1 Small: 18.9M
  MOMENT-1 Base: 85.0M
  MOMENT-1 Large: 308M
license: MIT
sinnd: faithful
---

# MOMENT

MOMENT is a pre-trained encoder for series that serves many tasks, not only forecasts. It learned to
restore hidden pieces of 13 million series. The same network then fills gaps, finds anomalies and
describes a series by a vector, and with one small new layer it forecasts.

## Purpose and applications

Most models for series are trained for one task on one data set. Text and images have models that
learn from large mixed collections and then serve many tasks with little further training. For
series such a collection was missing, as was a common test for models with little training.

The authors provide both, and a family of open models. MOMENT is used as a ready-made source of
features, for example for heart signals, and as a point of comparison for later pre-trained models.

## Key innovations

- **One model, five tasks**: long and short forecasts, classes, anomalies and gaps. Each is seen as
  restoring a series or as reading the features of the encoder.
- **Time Series Pile**: a collection of open data from 13 fields with 13 million series and 1.23
  billion values.
- **A learned vector for hidden patches**: earlier models set them to 0, which is also a normal
  value.
- **Tests with little help**: without any training on the target, or with only the last linear layer
  trained.

## Architecture

Reference variant: MOMENT-1 Large, 512 steps.

| Stage | Operation | Output shape |
|---|---|---|
| Input | variables; which steps exist, which are visible | `[N, C, 512]`, `[N, 512]` twice |
| Scaling | mean and deviation of the visible steps of each variable | `[N, C, 512]` |
| Patches | 64 pieces of 8 steps | `[N · C, 64, 8]` |
| Embedding | linear layer, or the learned vector if a step of the patch is hidden; plus sines for the position | `[N · C, 64, 1024]` |
| Encoder, 24 layers | that of T5: attention with 16 heads and learned biases for distances, network with a GELU gate and 2,816 units | `[N · C, 64, 1024]` |
| Restoring | linear layer to 8 steps, scaled back | `[N, C, 512]` |

- **Forecast**: a new linear layer reads all 64 patches in one row and writes the horizon
  (`MOMENTForecast`).
- **Forecast without training**: the last patches are hidden and the model restores them
  (`observed=0` there).
- **Classes**: the mean over variables and patches is a vector for a support vector machine or a
  linear layer (`MOMENTEmbedding`).
- **Anomalies**: the squared distance between a series and its restored version (`error`).
- **Two kinds of positions**: the sines came in by accident, as the paper admits, but tests showed
  that they help.
- **Paper and released models differ** in size. The paper names 6, 12 and 24 layers with networks of
  2,048, 3,072 and 4,096 units and about 40, 125 and 385 million weights. The files have 8, 12 and
  24 layers with 1,024, 2,048 and 2,816 units, as in Flan-T5.

## Features

- **Input:** 512 steps. Longer series are thinned out, shorter ones filled up in front and masked.
  Any number of variables, each processed alone.
- **Patches count as a whole**: if one step is hidden or missing, the whole patch is.
- **Checkpoints:** three sizes, with the layer for restoring. Layers for forecasts and classes must
  be trained.
- **Extra content:** the files also hold a table for 32,128 words of T5 and the sines for 5,000
  positions, which are not needed. Base has 113 million values in the file but 85 million weights in
  use.

## Compute and data

- **Data:** the training parts of nine sets for long forecasts, the Monash archive with 58 sets, the
  UCR and UEA archives with 159 sets and TSB-UAD with 1,980 series with anomalies.
- **Training:** 30% of the patches hidden, squared error on them, two epochs, batches of 2,048, Adam
  with weight decay and a rate from 1e-4 to 1e-5. 404 hours on one RTX A6000 for Large. By our
  calculation that is 41 kg of CO₂; the paper's table says 41 tons, with the same power and grid.
- **Random start** reached a lower loss than a start with the weights of Flan-T5.
- **Long forecasts, only the last layer trained:** ETTh1, 96 steps: 0.387 and 0.410; PatchTST 0.370
  and 0.399, GPT4TS 0.376 and 0.397. PatchTST leads in most cases, MOMENT is close.
- **Gaps:** ETTh1 without training 0.402 and 0.403, with a trained last layer 0.139 and 0.234;
  straight lines 0.775 and 0.534.
- **Classes:** mean accuracy 0.794 on 91 UCR sets with a support vector machine on the vectors;
  TS2Vec, trained for each set, 0.851, TimesNet 0.572.
- **Anomalies:** adjusted F1 0.585 without training and 0.628 with a trained last layer; nearest
  neighbors 0.554, but these have a higher VUS-ROC (0.706 against 0.684).
- **Our run on ETTh1, gaps, no training:** 0.407 and 0.403 on average for 12.5%, 25%, 37.5% and 50%
  of the patches; straight lines 0.808 and 0.545. With a new last layer, trained on every second
  window for four rounds, the forecast for 96 steps has 0.385 and 0.407 on every fourth test window
  (paper 0.387 and 0.410).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| MOMENT-1 Small, Base | 2024 | 8 layers with 512 features, 12 with 768 | — |
| MOMENT with a new layer | 2024 | forecasts (`MOMENTForecast`), vectors (`MOMENTEmbedding`) | — |
| Self-supervised PatchTST | 2022 | the same training on a single data set | [PatchTST](patchtst.md) |
| Moirai | 2024 | restores only the end of a series, with a distribution | [Moirai](moirai.md) |
| Timer | 2024 | a decoder for several tasks | [Timer](timer.md) |

## Lineage

- **Predecessors:** [T5](t5.md) for the encoder; [BERT](bert.md) and the
  [Masked Autoencoder](mae.md) for learning by gaps; [PatchTST](patchtst.md) for patches and
  separate variables; RevIN for the scaling; [TimesNet](timesnet.md) for the set of tasks.
- **Compared with:** [Time-LLM](time-llm.md), GPT4TS, [PatchTST](patchtst.md),
  [DLinear](dlinear.md), [TimesNet](timesnet.md), [FEDformer](fedformer.md), [N-BEATS](n-beats.md),
  [Anomaly Transformer](anomaly-transformer.md).
- **Relatives:** [TimesFM](timesfm.md), [Chronos](chronos.md), [Lag-Llama](lag-llama.md),
  [Time-MoE](time-moe.md).

## Strengths and weaknesses

### Strengths

- Many tasks with one set of weights, some without any training.
- Good features for small data sets, where training a model of one's own fails.
- Simple and open: data, code, weights and training logs.

### Weaknesses

- Forecasts without training are weak: in the comparison of Time-MoE 0.688 for ETTh1, 96 steps,
  where others have 0.35 to 0.47.
- Fixed window of 512 steps, no links between variables.
- Blind to the level of a series, since each window is scaled.
- No probabilities.
- Statistical methods are better for short forecasts, as the paper shows.

## SiNND

```sinnd
import std.nn

layer Attention(x: [N, T, D], bias: [N, H, T, T]; head_dim: int) -> (y: [N, T, D]) {
    """Attention of T5: no biases in the projections, and the scores are not divided by the root of the head width."""
    let W = H * head_dim
    q = Linear(x; out=W, use_bias=false)
    k = Linear(x; out=W, use_bias=false)
    v = Linear(x; out=W, use_bias=false)
    y = Linear(ScaledDotProductAttention(q, k, v, bias; heads=H, scale=1.0); out=D, use_bias=false)
}

layer Encoder(x: [N, C, T], known: [N, T], observed: [N, T]; patch: int, dim: int, layers: int, heads: int, head_dim: int, hidden: int)
    -> (h: [N * C, T / patch, dim], mean: [N, C, 1], deviation: [N, C, 1]) {
    """
    The part that all tasks share (section 3.2). Each channel is scaled by mean and deviation of its known and observed values
    and cut into patches. A patch with an unobserved value is replaced by one learned vector; a patch with an unknown value
    is there, but no other patch looks at it. The encoder is that of T5 with a gated network.
    """
    assert T % patch == 0, "`patch` must divide `T`"
    let K = T / patch
    seen = Unsqueeze(known .* observed; axis=1)
    count = max(Sum(seen; axes=2, keepdims=true), 1.0)
    mean = Sum(x .* seen; axes=2, keepdims=true) ./ count
    deviation = sqrt(Sum(seen .* (x .- mean).^2; axes=2, keepdims=true) ./ count) + 1e-5
    tokens = Linear(Reshape((x .- mean) ./ deviation, [N * C, K, patch]); out=dim, use_bias=false)
    param hidden_patch: [dim]
    (whole, usable) = for mask in (observed, known) {
        patches = Min(Reshape(mask, [N, K, patch]); axes=2)
        yield Reshape(Expand(Unsqueeze(patches; axis=1), [N, C, K]), [N * C, K])
    }
    h = Where(Unsqueeze(whole; axis=2) .> 0.5, tokens, hidden_patch) .+ SinusoidalPositions(arange(K); dim)
    bias = RelativePositionBias(; heads, rows=K)() .+ Reshape(Where(usable .> 0.5, 0.0, -1e30), [N * C, 1, 1, K])
    for i in 0:layers {
        h = h + Attention(RMSNorm(h; eps=1e-6), bias; head_dim)
        h = h + GatedMLP(RMSNorm(h; eps=1e-6); hidden, act=GELU(; approximate=:tanh))
    }
    h = RMSNorm(h; eps=1e-6)
}

model MOMENT(x: [N, C, T], known: [N, T], observed: [N, T];
             T: int = 512, patch: int = 8, dim: int = 1024, layers: int = 24, heads: int = 16, head_dim: int = 64,
             hidden: int = 2816)
    -> (reconstruction: [N, C, T], error: [N, C, T]) {
    """
    MOMENT-1 Large as it was pre-trained. `observed` is 0 for values to fill in: gaps, or the last steps for a forecast
    without any training. With 1 everywhere, `error` tells how unusual each value is. `known` is 0 in front of a short series.
    """
    (h, mean, deviation) = Encoder(x, known, observed; patch, dim, layers, heads, head_dim, hidden)
    reconstruction = Reshape(Linear(h; out=patch), [N, C, T]) .* deviation .+ mean
    error = (reconstruction - x).^2
}

model MOMENTForecast(x: [N, C, T], known: [N, T];
                     P: int = 96, T: int = 512, patch: int = 8, dim: int = 1024, layers: int = 24, heads: int = 16, head_dim: int = 64,
                     hidden: int = 2816)
    -> (forecast: [N, C, P]) {
    """The encoder with a new linear layer that reads all patches at once. Only this layer is trained (linear probing)."""
    (h, mean, deviation) = Encoder(x, known, ones([N, T]); patch, dim, layers, heads, head_dim, hidden)
    y = Linear(Reshape(h, [N * C, T / patch * dim]); out=P)
    forecast = Reshape(y, [N, C, P]) .* deviation .+ mean
}

model MOMENTEmbedding(x: [N, C, T], known: [N, T];
                      T: int = 512, patch: int = 8, dim: int = 1024, layers: int = 24, heads: int = 16, head_dim: int = 64,
                      hidden: int = 2816)
    -> (embedding: [N, dim]) {
    """One vector per sample, the mean over channels and known patches. A simple classifier can work with it."""
    (h, _, _) = Encoder(x, known, known; patch, dim, layers, heads, head_dim, hidden)
    usable = Min(Reshape(known, [N, T / patch, patch]); axes=2, keepdims=true)
    pooled = Mean(Reshape(h, [N, C, T / patch, dim]); axes=1)
    embedding = Sum(pooled .* usable; axes=1) ./ max(Sum(usable; axes=1), 1.0)
}
```

- **Fidelity:** faithful to the authors' PyTorch code with the released weights. All three sizes
  agree within 5e-6 with a transcription around the T5 encoder of `transformers`, for the restored
  series, the vectors and the forecasts (these with random weights in the new layer), with filled-up
  series, hidden patches and partly hidden patches.
- **Series without any visible step:** the code gives no number, the block restores around 0.
- **Left out:** the random choice of patches in training, the losses, the layer for classes on top
  of the vectors.
- **Std ops:** `Linear`, `ScaledDotProductAttention`, `Unsqueeze`, `max`, `Sum`, `sqrt`, `Reshape`,
  `Min`, `Expand`, `Where`, `SinusoidalPositions`, `arange`, `RelativePositionBias`, `RMSNorm`,
  `GatedMLP`, `GELU`, `ones`, `Mean`.
- **Local layers:** `Attention` and `Encoder`.
- **ONNX:** exports with `sinnd-onnx`: `MOMENT` 433 nodes and 308,349,448 parameters,
  `MOMENTForecast` 437 and 314,632,800, `MOMENTEmbedding` 434 and 308,341,248. The first count
  equals the released file without the table of words and the sines.

## References

- **Paper:** Mononito Goswami, Konrad Szafer, Arjun Choudhry, Yifu Cai, Shuo Li, Artur Dubrawski,
  "MOMENT: A Family of Open Time-series Foundation Models", ICML 2024,
  <https://arxiv.org/abs/2402.03885>
- **Code:** <https://github.com/moment-timeseries-foundation-model/moment>
- **Weights:** <https://huggingface.co/AutonLab/MOMENT-1-small>,
  <https://huggingface.co/AutonLab/MOMENT-1-base>, <https://huggingface.co/AutonLab/MOMENT-1-large>
- **Data:** <https://huggingface.co/datasets/AutonLab/Timeseries-PILE>
- **Reference implementation:** `transformers`, `T5EncoderModel`,
  <https://github.com/huggingface/transformers>
