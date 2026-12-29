---
name: SAITS
aliases: [Self-Attention-based Imputation for Time Series]
authors: [Wenjie Du, David Côté, Yan Liu]
organization: [Concordia University, Ciena]
published: 2022-02-17
venue: Expert Systems with Applications 2023
field: time-series
tags: [imputation, missing-values, multivariate, transformer, attention, masking]
parameters:
  SAITS (PhysioNet 2012): 5.32M
  SAITS-base (PhysioNet 2012): 1.38M
  SAITS (Air-Quality): 3.07M
  SAITS (Electricity): 11.5M
compute:
  SAITS (PhysioNet 2012): 266 MMACs @ 48 steps, 37 variables
  SAITS-base (PhysioNet 2012): 70.6 MMACs @ 48 steps, 37 variables
license: MIT
sinnd: faithful
---

# SAITS

SAITS fills the gaps in time series with many variables. Two stacks of attention layers estimate the
missing values one after the other, and a learned weight joins both results. The attention never
lets a step look at itself, so it has to gather what the other steps know.

## Purpose and applications

Measurements have gaps: a sensor fails, a blood value is taken twice a day only. In the clinical
data of PhysioNet 2012 four of five values are missing. Many methods need complete tables, so the
gaps have to be filled first.

Before SAITS this was mostly done by recurrent networks such as BRITS. They walk through a series
step by step, which is slow, and errors add up over long gaps. A plain Transformer trained the same
way fails: it learns to copy what it sees and ignores the gaps, since nothing tells it that its
values there are wrong.

The paper tests clinical data, air quality in Beijing, electricity use and transformer temperatures.
Deaths in hospital can be predicted better from data filled by SAITS. The authors' library PyPOTS
applies the same training to more than 20 forecasting models.

## Key innovations

- **Diagonal mask in the attention**: no step attends to itself, so the attention brings in only
  what follows from the other steps. The paper says that estimates depend on other steps alone; this
  is not quite so, as the shortcut around the attention still carries the values of the step itself.
- **Two blocks**: the second one reads the series with the gaps already filled and corrects it.
- **Learned weight between both**: neither block is always better. For each step and variable a
  sigmoid layer decides, from the mask and from the attention of the last layer.
- **Two tasks in training**: 20% of the measured values are hidden and have to be found (*masked
  imputation*), and the others have to be reproduced (*observed reconstruction*). With the second
  task alone the error in the gaps grows during training.

## Architecture

Reference variant: the authors' best setting for PhysioNet 2012, 48 hours, 37 variables, two blocks
of 5 layers.

| Stage | Operation | Output shape |
|---|---|---|
| Input | values with 0 in the gaps, mask with 1 for measured values | `[N, 48, 37]` twice |
| Tokens | values and mask of an hour, linear layer, waves for the position | `[N, 48, 256]` |
| Block 1 | 5 layers: attention with 8 heads and diagonal mask, network with 512 units | `[N, 48, 256]` |
| First estimate | linear layer; it fills the gaps | `[N, 48, 37]` |
| Block 2 | the same with the filled series and weights of its own | `[N, 48, 256]` |
| Second estimate | two linear layers with a ReLU between them | `[N, 48, 37]` |
| Weight | mask and mean attention of the last layer, linear layer, sigmoid | `[N, 48, 37]` |
| Output | weighted mean of both estimates in the gaps, measured values elsewhere | `[N, 48, 37]` |

The normalization stands before attention and network, unlike in the figure of the paper. In Eq. 19
the weight belongs to the second estimate, in the code to the first; this makes no difference, as
the layer can learn either.

## Features

- **Any pattern of gaps**, given by the mask. Whole hours may be missing.
- **Fixed window and variables:** the weight layer reads one attention value per step.
- **One value per gap**, without a statement on how sure it is.
- **Several outputs:** both estimates and their mean are available for all values.
- **Checkpoints:** none in the repository. PyPOTS trains the model with a few lines.

## Compute and data

- **Data:** PhysioNet 2012, 11,988 stays in intensive care, 80% missing; Air-Quality, 132 variables,
  1.6%; Electricity, 370 customers; ETT, 7 variables. 10% of the measured values in validation and
  test are hidden for the scores.
- **Training:** Adam, 128 series per batch, stops after 30 epochs without progress; 5 s per epoch
  for PhysioNet 2012 on a Quadro RTX 5000 (BRITS 12.8 s).
- **PhysioNet 2012**, mean absolute error of standardized values: 0.186, SAITS-base 0.192,
  Transformer with the same training 0.190, BRITS 0.256.
- **Other sets**, SAITS and BRITS: Air-Quality 0.137 and 0.153, Electricity 0.735 and 0.847, ETT
  0.092 and 0.130.
- **Diagonal mask:** without it SAITS-base has 0.200 instead of 0.192 on PhysioNet 2012 and 0.147
  instead of 0.121 on ETT.
- **Death in hospital** predicted from the filled data: area under the curve 84.8%, with BRITS
  83.5%.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| SAITS-base | 2022 | two layers per block, 4 heads, narrow networks, the same for all data | — |
| Version in PyPOTS | 2023 | normalization behind attention and network, as in the figure | — |
| BRITS | 2018 | recurrent, forward and backward | — |
| CSDI | 2021 | diffusion model that draws many possible values | [CSDI](csdi.md) |
| TimesNet | 2022 | convolutions over periods; fills gaps as one of four tasks | [TimesNet](timesnet.md) |

## Lineage

- **Predecessors:** the [Transformer](transformer.md); [BERT](bert.md) for learning by hiding parts
  of the input; BRITS for data, tests and the loss on measured values.
- **Compared with:** BRITS, M-RNN, GP-VAE, networks with an adversary, and NRTSI, another attention
  model.
- **Successors:** the training was taken over for many models in PyPOTS; TSI-Bench by the same
  authors compares 28 methods.

## Strengths and weaknesses

### Strengths

- Fast: all steps at once, half of BRITS's time or less per epoch.
- Better than the recurrent models in all four data sets.
- The training with hidden values helps other models as well.
- Simple parts and one pass.

### Weaknesses

- A plain Transformer with the same training is nearly as good on PhysioNet 2012 (0.190 against
  0.186); much of the gain comes from the training.
- No measure of uncertainty; CSDI gives a distribution.
- Window and variables are fixed, and the cost of attention grows with the square of the window.
- Tested with values that are missing at random. Real gaps are often long or have a reason.

## SiNND

```sinnd
import std.nn

layer OthersAttention(x: [N, T, D]; heads: int, key: int, value: int) -> (y: [N, T, D], share: [N, heads, T, T]) {
    """Diagonally-masked self-attention (Eq. 6): no step attends to itself, only to the others."""
    q = Rearrange(Linear(x; out=heads * key, use_bias=false), [N, T, (heads, key)], [N, heads, T, key])
    k = Rearrange(Linear(x; out=heads * key, use_bias=false), [N, T, (heads, key)], [N, heads, T, key])
    v = Rearrange(Linear(x; out=heads * value, use_bias=false), [N, T, (heads, value)], [N, heads, T, value])
    step = arange(T)
    share = Softmax(Where(step .== Unsqueeze(step, axis=1), -1e9, q * k' / sqrt(key)))
    y = Linear(Rearrange(share * v, [N, heads, T, value], [N, T, (heads, value)]); out=D, use_bias=false)
}

layer EncoderLayer(x: [N, T, D]; heads: int, key: int, value: int, hidden: int, dropout: float)
    -> (y: [N, T, D], share: [N, heads, T, T]) {
    """Attention between the steps and a network for every step, each behind a layer normalization."""
    (a, share) = OthersAttention(LayerNorm(x); heads, key, value)
    h = x + Dropout(a, p=dropout)
    y = h + Dropout(Linear(ReLU(Linear(LayerNorm(h, eps=1e-6); out=hidden)); out=D), p=dropout)
}

layer Block(x: [N, T, F], seen: [N, T, F]; layers: int, dim: int, heads: int, key: int, value: int, hidden: int,
            dropout: float) -> (y: [N, T, dim], share: [N, T, T]) {
    """One of the two blocks: values and mask of a step become a token; also returns the last attention, mean over the heads."""
    y = Linear(Concat(x, seen, axis=2); out=dim) .+ SinusoidalPositions(arange(T, step=1.0); dim)
    all = zeros([N, heads, T, T])
    for _ in 0:layers {
        (y, all) = EncoderLayer(y; heads, key, value, hidden, dropout)
    }
    share = Mean(all, axes=1)
}

model SAITS(x: [N, window, features], seen: [N, window, features];
            window: int = 48, features: int = 37, layers: int = 5, dim: int = 256, heads: int = 8, key: int = 32,
            value: int = 32, hidden: int = 512, dropout: float = 0.0)
    -> (filled: [N, window, features], first: [N, window, features], second: [N, window, features],
        joined: [N, window, features]) {
    """
    Fills the gaps in 48 hours of measurements of a patient (PhysioNet 2012). `x` has mean 0 and deviation 1 for each
    variable and 0 in the gaps; `seen` is 1 for a measured value and 0 for a gap. The first block fills the gaps, the
    second one reads the result and fills them again, and `joined` weighs both. `filled` keeps the measured values.
    """
    (h, _) = Block(x, seen; layers, dim, heads, key, value, hidden, dropout)
    first = Linear(h; out=features)
    complete = seen .* x + (1.0 - seen) .* first
    (h, share) = Block(complete, seen; layers, dim, heads, key, value, hidden, dropout)
    second = Linear(ReLU(Linear(h; out=features)); out=features)
    trust = sigmoid(Linear(Concat(seen, share, axis=2); out=features))
    joined = trust .* first + (1.0 - trust) .* second
    filled = seen .* x + (1.0 - seen) .* joined
}
```

- **Fidelity:** faithful to the authors' PyTorch code (`impute`). We trained a transcription with
  their settings on PhysioNet 2012, prepared with their steps, on random splits of our own. Mean
  absolute and root mean squared error: 0.188 and 0.421 (paper: 0.186 and 0.431). SAITS-base with
  two starts and splits: 0.207 and 0.198 (paper: 0.192).
- **Export against transcription:** within 6e-6 for random weights, for both sizes and a small one
  with other shapes, for all four outputs. Within 1.1e-5 for the trained weights on 256 stays.
- **Left out:** the losses, the option without the mask as input and shared layers, which no
  released setting uses.
- **Std ops:** `Rearrange`, `Linear`, `arange`, `Softmax`, `Where`, `Unsqueeze`, `sqrt`,
  `LayerNorm`, `Dropout`, `ReLU`, `Concat`, `SinusoidalPositions`, `zeros`, `Mean`, `sigmoid`.
- **Local layers:** `OthersAttention`, `EncoderLayer` and `Block`.
- **ONNX:** exports with `sinnd-onnx`: 395 nodes and 5,322,806 parameters, as in the paper. The
  three other sizes of the front matter fit the paper, too.

## References

- **Paper:** Wenjie Du, David Côté, Yan Liu, "SAITS: Self-Attention-based Imputation for Time
  Series", Expert Systems with Applications 219, 2023, <https://arxiv.org/abs/2202.08516>
- **Code:** <https://github.com/WenjieDu/SAITS>
- **Reference implementation:** PyPOTS, <https://github.com/WenjieDu/PyPOTS>
- **BRITS:** Wei Cao, Dong Wang, Jian Li, Hao Zhou, Lei Li, Yitan Li, "BRITS: Bidirectional
  Recurrent Imputation for Time Series", NeurIPS 2018, <https://arxiv.org/abs/1805.10572>
- **TSI-Bench:** Wenjie Du et al., "TSI-Bench: Benchmarking Time Series Imputation", 2024,
  <https://arxiv.org/abs/2406.12747>
