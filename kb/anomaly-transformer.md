---
name: Anomaly Transformer
authors: [Jiehui Xu, Haixu Wu, Jianmin Wang, Mingsheng Long]
organization: [Tsinghua University]
published: 2021-10-06
venue: ICLR 2022
field: time-series
tags: [anomaly-detection, unsupervised, multivariate, transformer, self-attention, reconstruction]
parameters:
  PSM and SMAP (25 variables): 4.80M
  SMD (38 variables): 4.83M
  MSL (55 variables): 4.86M
license: MIT
sinnd: faithful
---

# Anomaly Transformer

The Anomaly Transformer finds unusual moments in the measurements of machines without labeled
examples. It compares where each step looks with a bell curve around it: an anomaly has little in
common with the rest of the series and looks mostly at its neighbors.

## Purpose and applications

Servers, spacecraft and water works are watched by dozens of sensors. Faults are rare and seldom
labeled, so a detector has to learn from normal operation alone.

Most detectors rebuild the series and take the error as the score. Yet a network that rebuilds well
also rebuilds many faults. The Anomaly Transformer adds a second sign, taken from the attention
itself.

A normal step finds similar steps all over the window. A fault is rare, so only its direct
neighbors, which belong to the same fault, resemble it.

## Key innovations

- **Association discrepancy**: the difference between the learned attention of a step (series
  association) and a bell curve around it (prior association), measured by the Kullback-Leibler
  divergence in both directions. It is small for anomalies.
- **Attention with a learned prior**: a further linear layer gives the width of the bell curve for
  every step and head.
- **Minimax training**: in one phase the bell curve follows the attention, in the other the
  attention moves away from the bell curve. Normal steps manage this, anomalies hardly. A direct
  maximum would only make the curve narrow.
- **Joint score**: the error of the rebuilt step times a softmax over the negative discrepancies of
  the window.

## Architecture

Reference variant: PSM, 25 measurements of servers, windows of 100 steps, 3 layers, 512 channels, 8
heads.

| Stage | Operation | Output shape |
|---|---|---|
| Input | scaled measurements | `[N, 100, 25]` |
| Embedding | convolution over 3 steps, plus position waves | `[N, 100, 512]` |
| Encoder layer, 3 times | attention, feed-forward network with 512 units | `[N, 100, 512]` |
| Associations | per layer and head: attention and bell curve | `[N, 8, 100, 100]` each |
| Rebuilt | layer normalization, linear layer | `[N, 100, 25]` |
| Score | softmax over the window of -50 times the discrepancy, times the squared error | `[N, 100]` |

The bell curve of step `i` is `exp(-|j - i|² / 2σᵢ²) / (√(2π)·σᵢ)`, scaled to the sum 1. The code
computes `σ = 3^(sigmoid(5s) + 1e-5) - 1` from the output `s` of the linear layer, so that it stays
between 0 and 2.

**Training** with the weight 3 for the discrepancy `D`: the attention gets the gradient of
`error - 3·D`, with the bell curve held fixed. The bell curve gets that of `error + 3·D`, with the
attention held fixed.

## Features

- **No labels** are needed for training.
- **Input:** any number of measurements, in windows of 100 steps without overlap at inference.
- **Threshold:** chosen so that a given share of the steps counts as anomalous: 0.5% for SMD, 0.1%
  for SWaT, 1% for the others.
- **Checkpoints:** none.

## Compute and data

- **Data:** SMD and PSM (servers), MSL and SMAP (NASA), SWaT (water works), with 27.8% (PSM) to 4.2%
  (SMD) anomalous steps in the test data, and the artificial NeurIPS-TS set.
- **Training:** Adam with a rate of 1e-4, one Titan RTX with 24 GB. The paper has 32 windows per
  batch and up to 10 epochs, the scripts 256 windows and 3 epochs (SMD 10).
- **F1 after point adjustment:** SMD 92.33, MSL 93.59, SMAP 96.69, SWaT 94.07, PSM 97.89. The best
  earlier model, THOC, has 88.01 on average, this one 94.96.
- **Parts of the score**, average F1: only the error 76.20, only the discrepancy 91.55, both 94.96.
- **Parts of the training:** a fixed bell curve 79.05, a learned one without minimax 87.48.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Score from the error alone | 2022 | for a fair comparison of networks in the TimesNet paper; F1 falls to 80.50 | [TimesNet](timesnet.md) |
| OmniAnomaly | 2019 | recurrent network with random hidden states; the probability of the rebuilt step is the score | [OmniAnomaly](omnianomaly.md) |
| DCdetector | 2023 | two views of the series by attention over patches, compared without rebuilding | — |

## Lineage

- **Predecessors:** the [Transformer](transformer.md); detectors that rebuild their input, from the
  [autoencoder](autoencoder.md) to [OmniAnomaly](omnianomaly.md); [Informer](informer.md) for the
  code of embedding and encoder.
- **Compared with:** 18 detectors, among them [OmniAnomaly](omnianomaly.md), InterFusion, THOC, an
  [LSTM](lstm.md) and the isolation forest.

## Strengths and weaknesses

### Strengths

- Needs no labels.
- Uses a sign that detectors based on the error do not see.
- One setting for all data sets.
- Best results of its time under the usual protocol.

### Weaknesses

- **The protocol flatters.** With point adjustment one hit in a fault counts as if the whole fault
  had been found. Kim et al. show that even random scores then look excellent. In our run on PSM the
  model gets an F1 of 0.977 with it, but as many steps marked at random get 0.975 (average of 20
  draws). Without it the model has 0.02, and marking every step has 0.43.
- The released code checks the training on the test data, and takes the threshold from training and
  test data together.
- The softmax compares only the steps of one window. The same step can get another score if the
  window starts elsewhere.
- Cost grows with the square of the window; too short windows fail, as the authors note.
- Two gradient passes per step in training.

## SiNND

```sinnd
import std.nn

layer DataEmbedding(x: [N, T, C]; dim: int) -> (y: [N, T, dim]) {
    """
    Values and position as one vector per step. The convolution also sees the steps before and after; the first and
    the last step are neighbors.
    """
    h = Conv(Pad(x'; pads=(0, 0, 1, 0, 0, 1), mode=:wrap); out=dim, kernel=3, use_bias=false)'
    y = h .+ SinusoidalPositions(arange(T); dim)
}

layer AnomalyAttention(x: [N, T, D]; heads: int)
    -> (y: [N, T, D], series: [N, heads, T, T], prior: [N, heads, T, T]) {
    """
    Self-attention with two associations (equation 2). `series` is the usual attention. `prior` is a normal
    distribution around each step, whose width between 0 and 2 is learned, scaled to the sum 1.
    """
    let size = D ÷ heads
    q = Rearrange(Linear(x; out=D), [N, T, (heads, size)], [N, heads, T, size])
    k = Rearrange(Linear(x; out=D), [N, T, (heads, size)], [N, heads, T, size])
    v = Rearrange(Linear(x; out=D), [N, T, (heads, size)], [N, heads, T, size])
    width = 3.0.^(sigmoid(5.0 * Linear(x; out=heads)) .+ 1e-5) .- 1.0
    width = Unsqueeze(width'; axis=3)
    series = Softmax(q * k' / sqrt(size))
    place = arange(T, step=1.0)
    distance = Unsqueeze(place; axis=1) .- place
    prior = exp(-distance.^2 ./ (2.0 * width.^2)) ./ (sqrt(2.0 * 3.141592653589793) * width)
    prior = prior ./ Sum(prior; axes=3, keepdims=true)
    y = Linear(Rearrange(series * v, [N, heads, T, size], [N, T, (heads, size)]); out=D)
}

layer Divergence(p: [N, H, T, T], q: [N, H, T, T]) -> (y: [N, T]) {
    """Kullback-Leibler divergence of the rows, averaged over the heads."""
    y = Mean(Sum(p .* (log(p .+ 1e-4) - log(q .+ 1e-4)); axes=3); axes=1)
}

layer EncoderLayer(x: [N, T, D]; heads: int, hidden: int) -> (y: [N, T, D], discrepancy: [N, T]) {
    """Attention and a feed-forward network. `discrepancy` is small where a step only looks at its neighbors."""
    (h, series, prior) = AnomalyAttention(x; heads)
    h = LayerNorm(x + h)
    y = LayerNorm(h + MLP(h; hidden))
    discrepancy = Divergence(series, prior) + Divergence(prior, series)
}

model AnomalyTransformer(x: [N, window, features];
                         window: int = 100, features: int = 25, dim: int = 512, heads: int = 8, hidden: int = 512,
                         layers: int = 3, temperature: float = 50.0)
    -> (score: [N, window], rebuilt: [N, window, features], discrepancy: [N, window]) {
    """
    Anomaly Transformer for the server data PSM. The error of the rebuilt window counts most where the association
    discrepancy is low (equation 6). In training the attention maximizes the discrepancy and the width of the prior
    minimizes it, both with the weight 3 next to the error.
    """
    h = DataEmbedding(x; dim)
    discrepancy = zeros([N, window])
    for _ in 0:layers {
        (h, more) = EncoderLayer(h; heads, hidden)
        discrepancy = discrepancy + more
    }
    rebuilt = Linear(LayerNorm(h); out=features)
    score = Softmax(-temperature * discrepancy) .* Mean((x - rebuilt).^2; axes=2)
}
```

- **Fidelity:** faithful to the authors' code. We trained a transcription with the settings of the
  script for PSM, one run: F1 of 0.977 after point adjustment (paper: 0.979), precision 0.973 and
  recall 0.981. The export gives the same scores within 4e-5.
- **Export against transcription:** within 2e-5 for random weights, for score, rebuilt window and
  discrepancy.
- **Paper and code differ:** the code multiplies the discrepancy by 50 before the softmax and adds
  up the layers; the paper takes their mean and names no factor. `temperature` is this factor.
- **First epoch:** the code keeps a new state only if two losses fall at the same time, of which one
  falls and the other rises with the discrepancy. In our run it kept the first of the three epochs.
- **Threshold:** it is not part of the model. The code takes the 99th percentile of the scores of
  all training and test windows for PSM.
- **Unused weights:** each attention layer of the code has a normalization that nothing reads (3,072
  numbers in all). The block leaves it out.
- **Left out:** the two losses of the training, which hold a part of the network fixed.
- **Std ops:** `Conv`, `Pad`, `SinusoidalPositions`, `arange`, `Rearrange`, `Linear`, `sigmoid`,
  `Unsqueeze`, `Softmax`, `exp`, `Sum`, `Mean`, `log`, `LayerNorm`, `MLP`, `zeros`.
- **Local layers:** `DataEmbedding`, `AnomalyAttention`, `Divergence` and `EncoderLayer`.
- **ONNX:** exports with `sinnd-onnx`: 264 nodes and 4,798,513 parameters.

## References

- **Paper:** Jiehui Xu, Haixu Wu, Jianmin Wang, Mingsheng Long, "Anomaly Transformer: Time Series
  Anomaly Detection with Association Discrepancy", ICLR 2022, <https://arxiv.org/abs/2110.02642>
- **Code:** <https://github.com/thuml/Anomaly-Transformer>
- **Reference implementation:** the code of the authors; data in
  <https://huggingface.co/datasets/thuml/Time-Series-Library>
- **Further reading:** Siwon Kim et al., "Towards a Rigorous Evaluation of Time-series Anomaly
  Detection", <https://arxiv.org/abs/2109.05257>; Yiyuan Yang et al., "DCdetector: Dual Attention
  Contrastive Representation Learning for Time Series Anomaly Detection",
  <https://arxiv.org/abs/2306.10347>
