---
name: PatchTST
aliases: [Patch Time Series Transformer]
authors: [Yuqi Nie, Nam H. Nguyen, Phanwadee Sinthong, Jayant Kalagnanam]
organization: [Princeton University, IBM Research]
published: 2022-11-27
venue: ICLR 2023
field: time-series
tags: [forecasting, multivariate, transformer, patches, channel-independence, self-supervised, masked-modeling, long-horizon]
parameters:
  PatchTST/42 (ETTh1, 96 steps ahead): 81.7K
  PatchTST/64 (ETTh1, 96 steps ahead): 116K
  PatchTST/42 (electricity, 96 steps ahead): 921K
  PatchTST/64 (electricity, 720 steps ahead): 6.31M
  Pre-training (42 patches of 12 steps): 603K
compute:
  PatchTST/42 (7 variables, 96 steps ahead): 6.2 MMACs @ 336 back
  PatchTST/64 (321 customers, 96 steps ahead): 9.4 GMACs @ 512 back
license: Apache-2.0
sinnd: faithful
---

# PatchTST

PatchTST cuts a series into short overlapping pieces and gives them to a plain Transformer encoder
as tokens. Every variable is forecast on its own, by the same network. It showed that Transformers
can beat linear models at long horizons after all.

## Purpose and applications

DLinear had shown that a linear layer beats the special Transformers for long horizons. The authors
kept the Transformer and changed its input. A single hour says little, as a single letter does; a
piece of 16 hours has a shape. Fewer tokens also make room for a longer past.

The model forecasts energy use, traffic, weather and flu cases in the paper. With a second way of
training it also learns from series without a task and can then be adapted to other data.

## Key innovations

- **Patches**: 16 steps form a token, and a new one starts every 8 steps. The attention then costs
  8² times less, and the past may be longer.
- **Channel independence**: each variable passes through the network alone, with the same weights.
  Attention can differ between variables, and noise in one does not reach the others.
- **Plain encoder**: no decoder, no special attention. A single linear layer writes the whole future
  from all tokens.
- **Learning by gaps**: 40% of the patches are set to 0, and the model restores them. This works for
  patches, whereas single missing steps could be guessed from their neighbors.
- **Normalization per window**: each window is scaled to mean 0 and deviation 1, and the forecast is
  scaled back.

## Architecture

Reference variant: PatchTST/42 for ETTh1, 7 variables, 336 hours back, 96 hours ahead, 16 features,
4 heads, 3 layers.

| Stage | Operation | Output shape |
|---|---|---|
| Input | scaled values | `[N, 336, 7]` |
| Normalization | mean 0 and deviation 1 for each window and variable | `[N, 336, 7]` |
| Extension | the last value is repeated 8 times | `[N, 7, 344]` |
| Patches | 42 pieces of 16 hours, 8 hours apart | `[N, 7, 42, 16]` |
| Embedding | linear layer, plus a learned position | `[N · 7, 42, 16]` |
| Encoder, 3 layers | attention, then a feed-forward network with 128 units; batch normalization behind each sum | `[N · 7, 42, 16]` |
| Head | all tokens in one row, linear layer | `[N, 7, 96]` |
| Output | scaled back | `[N, 96, 7]` |

- **Residual attention**: the scores of a layer are added to those of the next one before the
  softmax, as in RealFormer. The code does this, the paper does not mention it.
- **Batch normalization** replaces layer normalization, as an earlier study found it better for time
  series.
- **Larger data** (weather, electricity, traffic, ETTm) use 128 features, 16 heads and 256 units.

## Features

- **Input and output:** any number of variables, even another one than in training. Window and
  horizon are fixed.
- **PatchTST/64** reads 512 steps and has 64 patches.
- **Separate heads:** with `separate` each variable has its own last layer.
- **Pre-training** on 512 steps in 42 patches of 12 steps that do not overlap. Then either only a
  new head is trained, or the head first and the whole network after it.
- **Moving to other data:** a model pre-trained on electricity also works for weather and traffic, a
  little worse than one trained on the data themselves.
- **Checkpoints:** none from the authors for these data. The model is part of Hugging Face
  Transformers, GluonTS, NeuralForecast and tsai.

## Compute and data

- **Data:** ETT (4 sets), weather, traffic, electricity and flu cases.
- **Training:** squared error, Adam with a rate of 1e-4, up to 100 epochs. Dropout is 0.3 for ETTh
  and flu cases, 0.2 for the larger sets.
- **ETTh1**, squared error for 96, 192, 336 and 720 hours: PatchTST/42 0.375, 0.414, 0.431 and
  0.449; DLinear 0.375, 0.405, 0.439 and 0.472.
- **Traffic**, 96 to 720 hours: PatchTST/64 0.360 to 0.432, DLinear 0.410 to 0.466, FEDformer 0.576
  to 0.621.
- **Overall** the squared error of PatchTST/64 is 21.0% below the best results of earlier
  Transformers, that of PatchTST/42 20.2%.
- **Patches save time:** with 336 steps of traffic data training took 464 s instead of 10,040 s.
- **Pre-training** helps on the large sets: 0.352 instead of 0.367 for traffic, 96 hours.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Self-supervised PatchTST | 2022 | restores hidden patches (`PatchTSTPretraining` in the block) | — |
| Crossformer | 2022 | segments of every variable, and attention between the variables | [Crossformer](crossformer.md) |
| PatchTSMixer | 2023 | the same patches with fully connected layers in place of attention | [TSMixer](tsmixer.md) |
| iTransformer | 2023 | the whole past of a variable is one token, attention between the variables | [iTransformer](itransformer.md) |
| TimeXer | 2024 | patches for the variable to forecast, one token for each of the others | [iTransformer](itransformer.md) |
| MOMENT | 2024 | large encoder over patches, pre-trained on many sets by restoring gaps | [MOMENT](moment.md) |

## Lineage

- **Predecessors:** the [Transformer](transformer.md); patches as in the
  [Vision Transformer](vision-transformer.md); gaps as in [BERT](bert.md) and the
  [Masked Autoencoder](mae.md); [DLinear](dlinear.md) for weights shared by all variables; RevIN for
  the normalization per window.
- **Compared with:** [DLinear](dlinear.md), [FEDformer](fedformer.md), [Autoformer](autoformer.md),
  [Informer](informer.md), [Pyraformer](pyraformer.md), LogTrans.
- **Successors:** patches became common in models for time series, among them [TimesFM](timesfm.md),
  [MOMENT](moment.md) and [Moirai](moirai.md).

## Strengths and weaknesses

### Strengths

- Better than linear models on large data and than all earlier Transformers in the paper.
- Gains from a longer past.
- Simple: a standard encoder, two new ideas for its input.
- Can learn without a task and be moved to other data.

### Weaknesses

- Variables cannot inform each other. On road traffic with hundreds of sensors, iTransformer has
  about half its error (0.119 against 0.217 on average).
- Little gain over DLinear on small data such as ETTh1.
- The program for the published numbers left out the last incomplete batch of the test data. The
  authors of TiDE corrected this and measured 0.379 in place of 0.370 for PatchTST/64 on ETTh1, 96
  hours.
- The cost grows with the number of variables, as each one is computed alone.
- No calendar or other known facts about the future.
- The last layer reads all tokens at once, so it holds most weights for long horizons, and a new
  horizon needs a new one.

## SiNND

```sinnd
import std.nn

layer Patches(x: [N, C, T]; size: int, stride: int) -> (y: [N, C, P, size]) {
    """Cuts every series into pieces of `size` steps, `stride` steps apart. The last one ends at the last step."""
    let P = (T - size) ÷ stride + 1
    let first = (T - size) % stride
    steps = Unsqueeze(arange(P) .* stride .+ first; axis=1) .+ arange(size)
    y = Gather(x, steps; axis=2)
}

layer FeatureNorm(x: [B, P, D]) -> (y: [B, P, D]) {
    """Batch normalization of every feature over all patches of all series."""
    y = BatchNorm(x')'
}

layer ResidualAttention(x: [B, P, D], previous: [B, heads, P, P] = nothing; heads: int)
    -> (y: [B, P, D], scores: [B, heads, P, P]) {
    """Multi-head attention that adds the scores of the layer before to its own (RealFormer)."""
    let d = D / heads
    q = Rearrange(Linear(x; out=D), [B, P, (heads, d)], [B, heads, P, d])
    k = Rearrange(Linear(x; out=D), [B, P, (heads, d)], [B, heads, P, d])
    v = Rearrange(Linear(x; out=D), [B, P, (heads, d)], [B, heads, P, d])
    scores = q * k' * (1.0 / √d)
    if !isnothing(previous) {
        scores = scores + previous
    }
    y = Linear(Rearrange(Softmax(scores) * v, [B, heads, P, d], [B, P, (heads, d)]); out=D)
}

layer EncoderLayer(x: [B, P, D], previous: [B, heads, P, P] = nothing; heads: int, hidden: int)
    -> (y: [B, P, D], scores: [B, heads, P, P]) {
    """Attention and a feed-forward network, each with a batch normalization behind the sum."""
    (h, scores) = ResidualAttention(x, previous; heads)
    h = FeatureNorm(x + h)
    y = FeatureNorm(h + MLP(h; hidden))
}

layer Encoder(patches: [N, C, P, size]; dim: int, layers: int, heads: int, hidden: int) -> (y: [N, C, P, dim]) {
    """The Transformer over the patches of one series. All series share it and never see each other."""
    param position: [P, dim]
    h = Rearrange(Linear(patches; out=dim) .+ position, [N, C, P, dim], [(N, C), P, dim])
    (h, scores) = EncoderLayer(h; heads, hidden)
    for _ in 1:layers {
        (h, scores) = EncoderLayer(h, scores; heads, hidden)
    }
    y = Rearrange(h, [(N, C), P, dim], [N, C, P, dim])
}

layer Head(x: [N, C, F]; out: int, separate: bool) -> (y: [N, C, out]) {
    """A linear layer that serves all series or, with `separate`, one for each series."""
    if separate {
        param weight: [C, F, out]
        param bias: [C, 1, out]
        y = Rearrange(Rearrange(x, [N, C, F], [C, N, F]) * weight .+ bias, [C, N, out], [N, C, out])
    } else {
        y = Linear(x; out)
    }
}

model PatchTST(past: [N, window, features];
               window: int = 336, horizon: int = 96, features: int = 7, patch: int = 16, stride: int = 8,
               extend: bool = true, dim: int = 16, layers: int = 3, heads: int = 4, hidden: int = 128,
               separate: bool = false)
    -> (forecast: [N, horizon, features]) {
    """
    PatchTST/42 for the hourly data of a transformer (ETTh1): two weeks of the past become 42 patches of 16 hours, and
    all of them together give the next four days. With `extend` the last value is repeated `stride` times, which adds a
    patch.
    """
    (x, mean, std) = SeriesNorm(past)
    x = x'
    if extend {
        x = Pad(x; pads=(0, 0, 0, 0, 0, stride), mode=:edge)
    }
    h = Encoder(Patches(x; size=patch, stride); dim, layers, heads, hidden)
    h = Rearrange(h, [N, features, P, dim], [N, features, (dim, P)])
    forecast = Head(h; out=horizon, separate)' .* std .+ mean
}

model PatchTSTPretraining(past: [N, window, features];
                          window: int = 512, features: int = 7, patch: int = 12, hide: float = 0.4,
                          dim: int = 128, layers: int = 3, heads: int = 16, hidden: int = 512)
    -> (restored: [N, features, P, patch], hidden_patches: [N, features, P], loss: []) {
    """
    Learning without a task: 40 % of the patches, which do not overlap here, are set to 0, and a linear layer restores
    them from the encoder. The loss counts only the hidden patches. Later a head for forecasts replaces the last layer.
    """
    let P = window ÷ patch
    let keep = floor(P * (1.0 - hide))
    (x, _, _) = SeriesNorm(past)
    patches = Patches(x'; size=patch, stride=patch)
    rank = ArgSort(ArgSort(random_uniform_like(patches[..., 0])))
    hidden_patches = Where(rank .>= keep, 1.0, 0.0)
    seen = patches .* Unsqueeze(1.0 .- hidden_patches; axis=3)
    restored = Linear(Encoder(seen; dim, layers, heads, hidden); out=patch)
    error = Mean((restored - patches).^2; axes=3)
    loss = Sum(error .* hidden_patches) ./ Sum(hidden_patches)
}
```

- **Fidelity:** faithful to the authors' code. We trained a transcription with the settings of their
  script. ETTh1, 96 hours, three random starts: 0.378, 0.377 and 0.375 (paper: 0.375). The exports
  give the same numbers.
- **Export against transcription:** within 6e-6 for random weights whose results reach 13, for both
  models, shared and separate heads and other sizes. For the pre-training the hidden patches agree
  exactly and the loss to 1e-6.
- **Position of the patches:** the block lets the last patch end with the window, as the code for
  pre-training does. The code for training with a task starts at the first step instead. Both agree
  for all published sizes, where the length is a multiple of the stride.
- **Paper and code differ:** the paper names a dropout of 0.2 for all data, the script for ETTh1
  uses 0.3.
- **Options of the code left out:** scale and shift that are learned per variable, the last value in
  place of the mean, and a split into trend and rest with two networks. All three are off in the
  scripts.
- **Random gaps** are drawn anew in each run. A head for forecasts after pre-training is that of
  `PatchTST` with `patch=12`, `stride=12` and `extend=false`.
- **Std ops:** `Unsqueeze`, `arange`, `Gather`, `BatchNorm`, `Rearrange`, `Linear`, `Softmax`,
  `MLP`, `SeriesNorm`, `Pad`, `ArgSort`, `random_uniform_like`, `Where`, `Mean`, `Sum`.
- **Local layers:** `Patches`, `FeatureNorm` (batch normalization over the features),
  `ResidualAttention`, `EncoderLayer`, `Encoder` and `Head`.
- **ONNX:** exports with `sinnd-onnx`: `PatchTST` with 155 nodes and 81,728 parameters,
  `PatchTSTPretraining` with 169 nodes and 603,404, as many as in the code. onnxruntime has no
  random numbers for opset 22 and later on the CPU: use `--opset 21` for the pre-training.

## References

- **Paper:** Yuqi Nie, Nam H. Nguyen, Phanwadee Sinthong, Jayant Kalagnanam, "A Time Series is Worth
  64 Words: Long-term Forecasting with Transformers", ICLR 2023, <https://arxiv.org/abs/2211.14730>
- **Code:** <https://github.com/yuqinie98/PatchTST>
- **Reference implementation:** Hugging Face Transformers,
  <https://huggingface.co/docs/transformers/model_doc/patchtst>
- **Further reading:** Ruining He, Anirudh Ravula, Bhargav Kanagal, Joshua Ainslie, "RealFormer:
  Transformer Likes Residual Attention", <https://arxiv.org/abs/2012.11747>; Taesung Kim et al.,
  "Reversible Instance Normalization for Accurate Time-Series Forecasting against Distribution
  Shift" (RevIN), ICLR 2022, <https://github.com/ts-kim/RevIN>; the corrected test: Abhimanyu Das et
  al., "Long-term Forecasting with TiDE: Time-series Dense Encoder",
  <https://arxiv.org/abs/2304.08424>
