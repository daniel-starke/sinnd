---
name: TSMixer
aliases: [Time-Series Mixer, TMix-Only, TSMixer-Ext, Tiny Time Mixer, TTM]
authors: [Si-An Chen, Chun-Liang Li, Nate Yoder, Sercan O. Arik, Tomas Pfister]
organization: [National Taiwan University, Google Cloud AI Research]
published: 2023-03-10
venue: TMLR 2023
field: time-series
tags: [forecasting, multivariate, mlp, mixer, covariates, probabilistic, pretrained, long-horizon]
parameters:
  TSMixer (ETTh1, 96 steps ahead): 1.76M
  TSMixer (ETTm2, script): 605K
  TSMixer (traffic, 862 sensors): 19.8M
  Tiny Time Mixer (512 back, 96 ahead): 805K
compute:
  TSMixer (7 variables): 33.4 MMACs @ 512 back, 96 ahead
  Tiny Time Mixer (7 variables): 54.7 MMACs @ 512 back, 96 ahead
license: Apache-2.0
sinnd: faithful
---

# TSMixer

TSMixer forecasts with fully connected layers alone. They work in turn over the steps and over the
variables, as MLP-Mixer does with the patches and channels of an image. A larger version also reads
what is known about the future and about the series. Tiny Time Mixers use the idea for a small model
that is trained once and then forecasts new series.

## Purpose and applications

Linear models had beaten the Transformers for long horizons. The authors explain why: the weights of
a linear layer belong to fixed steps, which suits periodic data, while attention computes its
weights from the data and overfits. TSMixer keeps the linear layers over time, stacks them and adds
layers over the variables.

The second goal is real business data. Shops know prices, promotions and holidays in advance, and
where a product is sold. The extended version (TSMixer-Ext) puts all this together and forecasts the
sales of 30,490 products at Walmart (M5).

IBM Research published another model of the same name three months later, which mixes patches
(PatchTSMixer). Its successor TTM serves as a ready-made forecaster for data by the minute and by
the hour.

## Key innovations

- **Mixing in turns**: one layer over time, the same for all variables; then two layers over the
  variables, the same for all steps. The number of weights grows with `L + C`, not with `L · C`.
- **Normalization over the grid**: every pair of step and variable has its own mean and deviation
  (batch normalization).
- **Aligning** (TSMixer-Ext): the past is brought to the length of the forecast by a linear layer.
  Then the past, the known future and the traits of the series have the same length and can be
  joined.
- **Traits in every layer**: the fixed features are added again before each mixing of features.
- **Pieces of different size** (TTM): the first layers see each patch cut into 4 pieces, the next
  into 2, the last ones whole. One small model thus copes with data of different resolution.

## Architecture

Reference variant: TSMixer for ETTh1, 7 variables, 512 hours back, 96 hours ahead, 6 blocks, 512
hidden units.

| Stage | Operation | Output shape |
|---|---|---|
| Input | scaled values | `[N, 512, 7]` |
| Normalization | mean 0 and deviation 1 per window and variable, learned scale and shift | `[N, 512, 7]` |
| Block, 6 times: over time | grid normalization, linear layer 512 to 512, ReLU, residual | `[N, 512, 7]` |
| Block, 6 times: over the variables | grid normalization, 7 to 512, ReLU, 512 to 7, residual | `[N, 512, 7]` |
| Forecast | linear layer over time, 512 to 96 | `[N, 96, 7]` |
| Output | scaled back | `[N, 96, 7]` |

**TSMixer-Ext** (appendix B.3.3) normalizes behind each sum and over all steps and features of a
sample at once:

- The past goes from 35 to 28 days, then through a feature mixing together with the traits. The
  known future gets a feature mixing, too.
- Both are joined. Two blocks mix time and features, each time with the traits.
- A last layer gives two numbers per day for a negative binomial distribution of the sales.

**Tiny Time Mixer** forecasts each variable alone. 512 steps become 8 patches of 64 with 192
features. Three groups of two layers work on 32, 16 and 8 pieces. A decoder with two layers and 128
features and a linear layer give 96 steps. Each layer mixes over the pieces, then over the features;
every result is weighted by a softmax over its own entries.

## Features

- **TMix-Only:** without `mix_features` no variable sees another. It is as good as TSMixer on the
  usual benchmarks.
- **TSMixer-Ext** reads past and known future features and traits, and gives a distribution.
- **TTM without training:** the released models forecast new series at once. A small part of the
  data is enough to adapt them.
- **TTM with several variables:** in fine-tuning the decoder can mix variables and add known future
  values. This is not in the block.
- **Checkpoints:** none from Google. IBM publishes many TTM models for different windows and
  horizons.

## Compute and data

- **Data:** ETT, weather, electricity and traffic for the basic model; M5 (30,490 series, 1,942
  days) for TSMixer-Ext; about 1 billion windows of public data for TTM.
- **Training:** squared error, Adam, up to 100 epochs, stopped after 5 without progress. Dropout is
  0.9 for nearly all ETT runs.
- **ETTh1**, squared error for 96, 192, 336 and 720 hours: 0.361, 0.404, 0.420 and 0.463; PatchTST
  0.370, 0.413, 0.422 and 0.447.
- **On average** over seven sets the error is 1.5% above that of PatchTST and 16.7% below that of
  FEDformer. TMix-Only is 0.7% better than TSMixer.
- **M5** (WRMSSE, lower is better): TSMixer-Ext 0.640, TFT 0.670, DeepAR 0.789. Without extra
  features TSMixer has 0.737, TMix-Only 0.960 and PatchTST 0.976: here the variables do help each
  other.
- **TTM without training**, ETTh1, 96 hours: 0.364 with 1M weights; Moirai 0.375 to 0.384 with 14M
  to 311M, TimesFM 0.421 with 200M.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| TMix-Only | 2023 | no mixing over the variables (`mix_features=false`) | — |
| TSMixer-Ext | 2023 | known future and traits (`TSMixerExt` in the block) | — |
| TSMixer of IBM (PatchTSMixer) | 2023 | mixes patches and features, optionally variables; softmax gates | — |
| Tiny Time Mixer | 2024 | pre-trained, pieces of three sizes (`TinyTimeMixer` in the block) | — |
| TiDE | 2023 | residual blocks over past, calendar and traits of one series | [TiDE](tide.md) |
| SOFTS | 2024 | variables exchange information over a common center | [SOFTS](softs.md) |

## Lineage

- **Predecessors:** [MLP-Mixer](mlp-mixer.md) for images; [DLinear](dlinear.md); RevIN for the
  normalization per window; [PatchTST](patchtst.md) for the patches of the IBM models.
- **Compared with:** [PatchTST](patchtst.md), [FEDformer](fedformer.md),
  [Autoformer](autoformer.md), [Informer](informer.md),
  [Temporal Fusion Transformer](temporal-fusion-transformer.md), [DeepAR](deepar.md).
- **Successors:** Tiny Time Mixers. [TimeMixer](timemixer.md) and [SOFTS](softs.md) also forecast
  with dense layers alone, mixing scales or series.

## Strengths and weaknesses

### Strengths

- Simple and fast; only matrix products.
- Uses other variables where they help, and does no harm where they do not.
- TSMixer-Ext takes every kind of extra information.
- TTM is tiny for a pre-trained model and runs on a CPU.

### Weaknesses

- On the usual benchmarks the mixing of variables brings nothing.
- Window, horizon and number of variables are built into the weights.
- The settings differ much between data sets and horizons (1 to 8 blocks, 8 to 512 units).
- Google released only the basic model, not the extended one that its best results are about.
- Two models share the name. Papers and libraries do not always say which one they mean.
- TTM: one model per window and horizon, and at least 512 steps of the past.

## SiNND

```sinnd
import std.nn

layer GridNorm(x: [N, T, C]) -> (y: [N, T, C]) {
    """Batch normalization with a mean, a deviation, a scale and a shift for every pair of step and variable."""
    y = Reshape(BatchNorm(Reshape(x, [N, T * C]); eps=1e-3, momentum=0.99), [N, T, C])
}

layer Mixer(x: [N, T, C]; hidden: int, mix_features: bool) -> (y: [N, T, C]) {
    """One layer over time that all variables share, then two layers over the variables that all steps share."""
    y = x + ReLU(Linear(GridNorm(x)'; out=T))'
    if mix_features {
        y = y + MLP(GridNorm(y); hidden, act=ReLU)
    }
}

model TSMixer(past: [N, window, features];
              window: int = 512, horizon: int = 96, features: int = 7, blocks: int = 6, hidden: int = 512,
              mix_features: bool = true)
    -> (forecast: [N, horizon, features]) {
    """
    TSMixer for the hourly data of a transformer (ETTh1): 512 hours of the past give the next 96. Without
    `mix_features` it is TMix-Only, where no variable sees another.
    """
    param gain: [features]
    param shift: [features]
    (x, mean, std) = SeriesNorm(past)
    h = x .* gain .+ shift
    for _ in 0:blocks {
        h = Mixer(h; hidden, mix_features)
    }
    forecast = (Linear(h'; out=horizon)' .- shift) ./ gain .* std .+ mean
}

layer MatrixNorm(x: [N, T, C]) -> (y: [N, T, C]) {
    """Layer normalization over all steps and features of a sample at once."""
    y = Reshape(LayerNorm(Reshape(x, [N, T * C]); eps=1e-3), [N, T, C])
}

layer FeatureMixing(x: [N, T, C]; out: int) -> (y: [N, T, out]) {
    """Two layers over the features. If their number changes, the residual gets a linear layer, too."""
    h = Linear(ReLU(Linear(x; out=C)); out)
    if out == C {
        y = MatrixNorm(x + h)
    } else {
        y = MatrixNorm(Linear(x; out) + h)
    }
}

layer ConditionalMixing(x: [N, T, C], fixed: [N, S]; out: int) -> (y: [N, T, out]) {
    """Feature mixing that also sees the fixed features of the series, repeated for every step (equation 7)."""
    known = FeatureMixing(Expand(Unsqueeze(fixed; axis=1), [N, T, S]); out)
    y = FeatureMixing(Concat(x, known, axis=2); out)
}

model TSMixerExt(past: [N, window, inputs], future: [N, horizon, known], fixed: [N, traits];
                 window: int = 35, horizon: int = 28, inputs: int = 15, known: int = 13, traits: int = 6,
                 blocks: int = 2, hidden: int = 64, outputs: int = 2)
    -> (parameters: [N, horizon, outputs]) {
    """
    TSMixer with everything that is known beside the past (section 4.2), here for the sales of Walmart (M5): sales,
    prices and events of the last 35 days, prices and events of the next 28, and traits such as store and department.
    Each day gets the two numbers of a negative binomial distribution, before their range is limited.
    """
    h = ConditionalMixing(Linear(past'; out=horizon)', fixed; out=hidden)
    h = Concat(h, ConditionalMixing(future, fixed; out=hidden), axis=2)
    for _ in 0:blocks {
        h = MatrixNorm(h + ReLU(Linear(h'; out=horizon))')
        h = ConditionalMixing(h, fixed; out=hidden)
    }
    parameters = Linear(h; out=outputs)
}

layer GatedMixing(x: [B..., D]) -> (y: [B..., D]) {
    """Two layers whose result is weighted by a softmax over its own features."""
    h = MLP(x; hidden=2D)
    y = h .* Softmax(Linear(h; out=D))
}

layer PatchMixer(x: [N, P, D]) -> (y: [N, P, D]) {
    """Mixes the patches of a series, then the features of each patch."""
    h = x + GatedMixing(LayerNorm(x)')'
    y = h + GatedMixing(LayerNorm(h))
}

model TinyTimeMixer(past: [N, window, features];
                    window: int = 512, horizon: int = 96, patch: int = 64, dim: int = 192,
                    pieces: (int...) = (4, 2, 1), layers: int = 2, decoder_dim: int = 128, decoder_layers: int = 2)
    -> (forecast: [N, horizon, features]) {
    """
    Tiny Time Mixer (TTM), trained once on public data and used for new series without training. Every variable is
    forecast on its own. The first layers see each patch cut into 4 pieces, the next into 2, the last ones whole.
    """
    let P = window ÷ patch
    (x, mean, std) = SeriesNorm(past)
    h = Linear(Rearrange(x, [N, (P, patch), features], [(N, features), P, patch]); out=dim)
    for count in pieces {
        h = Rearrange(h, [(N, features), P, (count, D)], [(N, features), (P, count), D])
        for _ in 0:layers {
            h = PatchMixer(h)
        }
        h = Rearrange(h, [(N, features), (P, count), D], [(N, features), P, (count, D)])
    }
    h = Linear(h; out=decoder_dim)
    for _ in 0:decoder_layers {
        h = PatchMixer(h)
    }
    y = Linear(Rearrange(h, [(N, features), P, decoder_dim], [N, features, (P, decoder_dim)]); out=horizon)
    forecast = y' .* std .+ mean
}
```

- **Fidelity:** `TSMixer` follows the authors' code. We trained a transcription with the best
  settings of the paper for ETTh1, 96 hours: 0.364 and 0.362 for two random starts (paper: 0.361).
  `TinyTimeMixer` follows IBM's code. The export with the released weights has a squared error of
  0.363 on the whole test data of ETTh1 without any training, for both releases r1 and r2 (paper:
  0.365 and 0.364 for its two models with 1M weights).
- **TSMixer-Ext** follows the formulas of appendix B.3 with our reading of the features: 15 columns
  of the past (sales and 14 more), 13 of the future, 6 traits. This gives 173K weights; the paper
  counts 244K and does not say how the classes are embedded.
- **Export against transcription:** within 4e-6 for random weights and `TSMixer`, 3e-7 for
  `TSMixerExt` and 1e-5 for `TinyTimeMixer` with released weights and values up to 17.
- **Order in the basic model:** the paper normalizes before each layer here, but behind the sum in
  TSMixer-Ext.
- **TTM outside the block:** the token for the resolution of the data, mixing of variables and known
  future values. The released models of this size do not use them.
- **Std ops:** `Reshape`, `BatchNorm`, `ReLU`, `Linear`, `MLP`, `SeriesNorm`, `LayerNorm`, `Expand`,
  `Unsqueeze`, `Concat`, `Softmax`, `Rearrange`.
- **Local layers:** `GridNorm`, `Mixer`, `MatrixNorm`, `FeatureMixing`, `ConditionalMixing`,
  `GatedMixing` and `PatchMixer`.
- **ONNX:** exports with `sinnd-onnx`: `TSMixer` with 134 nodes and 1,757,336 parameters,
  `TSMixerExt` with 139 nodes and 173,272, `TinyTimeMixer` with 235 nodes and 805,280, as many as in
  the released files.

## References

- **Paper:** Si-An Chen, Chun-Liang Li, Nate Yoder, Sercan O. Arik, Tomas Pfister, "TSMixer: An
  All-MLP Architecture for Time Series Forecasting", TMLR 2023, <https://arxiv.org/abs/2303.06053>
- **Code:** <https://github.com/google-research/google-research/tree/master/tsmixer>
- **Tiny Time Mixers:** Vijay Ekambaram et al., "Tiny Time Mixers (TTMs): Fast Pre-trained Models
  for Enhanced Zero/Few-Shot Forecasting of Multivariate Time Series", NeurIPS 2024,
  <https://arxiv.org/abs/2401.03955>; code <https://github.com/ibm-granite/granite-tsfm>; weights
  <https://huggingface.co/ibm-granite/granite-timeseries-ttm-r2>
- **Further reading:** Vijay Ekambaram et al., "TSMixer: Lightweight MLP-Mixer Model for
  Multivariate Time Series Forecasting" (PatchTSMixer), KDD 2023,
  <https://arxiv.org/abs/2306.09364>; TSMixer-Ext in PyTorch,
  <https://github.com/ditschuk/pytorch-tsmixer>
