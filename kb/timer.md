---
name: Timer
aliases: [Timer-XL]
authors: [Yong Liu, Haoran Zhang, Chenyu Li, Xiangdong Huang, Jianmin Wang, et al.]
organization: [Tsinghua University]
published: 2024-02-04
venue: ICML 2024
field: time-series
tags: [forecasting, imputation, anomaly-detection, univariate, foundation-model, zero-shot, transformer, decoder-only, autoregressive, patches, rope, swiglu]
parameters:
  Timer-base-84m (released): 84.1M
  Timer forecasting (paper): 67.4M
  Timer imputation (paper): 2.1M
license: MIT (code of the paper), Apache-2.0 (Timer-base-84m)
sinnd: faithful
---

# Timer

Timer is a decoder for series that works like GPT: it reads pieces of 96 steps and forecasts the
next piece. The same principle fills gaps and finds anomalies. The released model with 84 million
weights belongs to the successor paper, Timer-XL, and forecasts series it was never trained on.

## Purpose and applications

Models for series were trained for one data set, and with little data they fail. The authors want
what language has: one model, trained in advance on much mixed data, that needs few or no examples
for a new task. They collect the data, bring all series into one form and train a plain decoder.

It serves for forecasts of single series without training, for three tasks after a little training,
and as a point of comparison.

## Key innovations

- **One form for all series**: each variable is scaled, and windows of one length are drawn from the
  pool of all variables. Series of a data set need no common clock.
- **Next piece as the only task**: every position forecasts the piece behind it, so one training
  step gives many examples, and any length of past and horizon works.
- **Three tasks in one form**: a forecast is the next piece; a gap is filled with the piece that the
  steps before it suggest; an anomaly is a piece that differs from its forecast.
- **Unified Time Series Dataset (UTSD)**: up to 1 billion values from seven fields, sorted by how
  hard they are to forecast.

## Architecture

Reference variant: Timer-base-84m, 2,880 steps back, 96 ahead.

| Stage | Operation | Output shape |
|---|---|---|
| Input | one series | `[N, 2880]` |
| Scaling | mean 0, deviation 1 | `[N, 2880]` |
| Tokens | 30 pieces of 96 steps, linear layer | `[N, 30, 1024]` |
| Decoder, 8 blocks | causal attention with 8 heads and rotary positions, SwiGLU with 2,048 units; norm behind each addition | `[N, 30, 1024]` |
| Output | norm, linear layer, last piece, scaled back | `[N, 96]` |

- **Longer horizons**: the forecast becomes a new token, and the model runs again.
- **Scale of new tokens**: the released program keeps keys and values and sees only the new piece in
  each further round. So it scales that piece by its own mean and deviation, not by those of the
  past. The first forecast is not affected, later ones become worse (see below). `own_scale=false`
  scales the whole series again in each round.
- **The model of the paper** (`TimerTasks`) differs: sines for the positions, GELU in place of
  SwiGLU, a bias in nearly every layer. Its three tasks have weights and sizes of their own.
- **Timer-XL** also describes attention over several variables, in which a piece sees all variables
  up to its own time. The released model has only one variable.

## Features

- **Input:** one series without gaps, at least 96 steps; trained with up to 2,880. Older steps that
  fill no whole piece are dropped.
- **Horizon:** any, in rounds of 96.
- **Output:** one value per step, no distribution.
- **A constant series** divides by zero, in the released program as well.
- **Checkpoints:** `timer-base-84m`; for the paper one file each for forecasts, gaps and anomalies,
  meant for further training.

## Compute and data

- **Data:** the paper uses up to 1 billion values of UTSD, for tests without further training up to
  28 billion with LOTSA. The released model saw 260 billion.
- **Training (paper):** 15 pieces per window, 8,192 windows per step, 10 epochs, AdamW, A100 GPUs.
- **Little data:** with 1 % of the examples of ETTh1, 5 % of Traffic, 3 % of PEMS03 and 25 % of
  PEMS04 Timer is as good as the best of PatchTST and iTransformer with all of them.
- **Growth:** larger models and more data lower the error on PEMS with few examples from 0.194 to
  0.123 and from 0.231 to 0.138.
- **Gaps:** better than TimesNet in all 44 tests with 5 % of the data, in 86.4 % with 20 % and in
  56.8 % with all of it.
- **Timer-base-84m without further training** (Timer-XL paper, mean of four horizons): ETTh1 0.404,
  ETTh2 0.347, ETTm1 0.373, ETTm2 0.273, electricity 0.174, weather 0.256.
- **Our run on ETTh1,** all test windows, 2,880 steps back, 96 ahead: 0.366 and 0.392 (paper 0.369
  and 0.391).
- **The scale of new tokens in our run:** 192 steps 0.415 as released, 0.401 with the whole series
  scaled again (paper 0.405); 720 steps 0.445 and 0.420 (paper 0.423). The paper's results seem to
  come from the second way.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Timer (paper) | 2024 | sines, GELU, 1 to 67 million weights; `TimerTasks` | — |
| Timer-XL | 2024 | up to 2,880 steps, attention over variables; its model for one variable is `Timer` | — |
| Sundial | 2025 | patches of 16 steps, draws futures from noise; also called Timer 3.0 | [Sundial](sundial.md) |

## Lineage

- **Predecessors:** [GPT](gpt.md) for the principle, [PatchTST](patchtst.md) for patches and
  separate variables, [LLaMA](llama.md) for positions and SwiGLU of the released model.
- **Compared with:** [iTransformer](itransformer.md), [PatchTST](patchtst.md),
  [TimesNet](timesnet.md), [Anomaly Transformer](anomaly-transformer.md); without further training
  [Moirai](moirai.md), [MOMENT](moment.md), [Chronos](chronos.md), [TimesFM](timesfm.md),
  [Time-MoE](time-moe.md).
- **Successors:** [Sundial](sundial.md).

## Strengths and weaknesses

### Strengths

- Simple: a small, plain decoder with one kind of token.
- Few tokens: 2,880 steps are 30.
- One principle for forecasts, gaps and anomalies.
- Data, code and weights are open.

### Weaknesses

- No distribution and no covariates; the released model sees one variable at a time.
- Whole pieces of 96 steps only, so short series do not fit.
- The released program treats the scale of new pieces wrongly for horizons above 96.
- Gaps are filled only from the steps before them; what follows is ignored.

## SiNND

```sinnd
import std.nn

layer Block(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; heads: int, hidden: int) -> (y: [N, T, D]) {
    """Causal attention with rotary positions, then a gated network. The norms stand behind each addition."""
    q = RotaryEmbedding(Linear(x; out=D), cos_cache, sin_cache; heads)
    k = RotaryEmbedding(Linear(x; out=D), cos_cache, sin_cache; heads)
    v = Linear(x; out=D)
    x = LayerNorm(x + Linear(ScaledDotProductAttention(q, k, v; heads, causal=true); out=D, use_bias=false))
    y = LayerNorm(x + GatedMLP(x; hidden))
}

layer Decoder(tokens: [N, T, S]; dim: int, layers: int, heads: int, hidden: int) -> (next: [N, T, S]) {
    """From each token of `S` steps the token that follows it (equation 3)."""
    h = Linear(tokens; out=dim, use_bias=false)
    (cos_cache, sin_cache) = RotaryCache(Expand(arange(T, step=1.0), [N, T]); dim=dim / heads)
    for i in 0:layers {
        h = Block(h, cos_cache, sin_cache; heads, hidden)
    }
    next = Linear(LayerNorm(h); out=S, use_bias=false)
}

layer Standard(x: [N, C]) -> (y: [N, C], mean: [N, 1], deviation: [N, 1]) {
    """A series with mean 0 and deviation 1."""
    mean = Mean(x; axes=1, keepdims=true)
    deviation = sqrt(Sum((x .- mean).^2; axes=1, keepdims=true) / (C - 1))
    y = (x .- mean) ./ deviation
}

model Timer(past: [N, C];
            C: int = 2880, P: int = 96, patch: int = 96, dim: int = 1024, layers: int = 8, heads: int = 8, hidden: int = 2048,
            own_scale: bool = true)
    -> (forecast: [N, P]) {
    """
    The released model (`timer-base-84m`): forecasts 96 steps and reads them as a new token until `P` steps are there. With
    `own_scale` each new token is scaled by its own mean and deviation, as the released program does. Otherwise the whole
    series is scaled again in each round. Of a length that is no multiple of 96 the oldest steps are dropped.
    """
    let T = C ÷ patch
    let decoder = Decoder(; dim, layers, heads, hidden)
    series = past[:, C - T * patch:C]
    (scaled, mean, deviation) = Standard(series)
    tokens = Reshape(scaled, [N, T, patch])
    part = decoder(tokens)[:, -1] .* deviation .+ mean
    all = part
    for turn in 1:(P + patch - 1) ÷ patch {
        if own_scale {
            (scaled, mean, deviation) = Standard(part)
            tokens = Concat(tokens, Unsqueeze(scaled; axis=1), axis=1)
        } else {
            series = Concat(series, part, axis=1)
            (scaled, mean, deviation) = Standard(series)
            tokens = Reshape(scaled, [N, T + turn, patch])
        }
        part = decoder(tokens)[:, -1] .* deviation .+ mean
        all = Concat(all, part, axis=1)
    }
    forecast = all[:, 0:P]
}

layer FirstBlock(x: [N, T, D]; heads: int, hidden: int) -> (y: [N, T, D]) {
    """The block of the paper: a network with GELU in place of the gated one, a bias everywhere."""
    (q, k, v) = for _ in 0:3 {
        yield Linear(x; out=D)
    }
    x = LayerNorm(x + Linear(ScaledDotProductAttention(q, k, v; heads, causal=true); out=D))
    y = LayerNorm(x + Linear(GELU(Linear(x; out=hidden)); out=D))
}

model TimerTasks(x: [N, C], visible: [N, C];
                 C: int = 672, patch: int = 96, dim: int = 1024, layers: int = 8, heads: int = 8, hidden: int = 2048)
    -> (forecast: [N, patch], filled: [N, C], error: [N, C / patch - 1]) {
    """
    The model of the paper for its three tasks. `forecast` are the next steps. `filled` has the gaps, whole tokens with
    `visible` 0, filled from the steps before them. `error` tells how far each token but the first is from its forecast; large
    values are anomalies. Each task has weights of its own: forecasts the sizes above, gaps `patch=24, dim=256, layers=4,
    hidden=512`, anomalies the same with `patch=96`.
    """
    assert C % patch == 0, "`patch` must divide `C`"
    let T = C / patch
    count = Sum(visible; axes=1, keepdims=true)
    mean = Sum(x .* visible; axes=1, keepdims=true) ./ count
    deviation = sqrt(Sum(((x .- mean) .* visible).^2; axes=1, keepdims=true) ./ count + 1e-5)
    tokens = Reshape((x .- mean) .* visible ./ deviation, [N, T, patch])
    h = Linear(tokens; out=dim, use_bias=false) .+ SinusoidalPositions(arange(T, step=1.0); dim)
    for i in 0:layers {
        h = FirstBlock(h; heads, hidden)
    }
    next = Reshape(Linear(LayerNorm(h); out=patch), [N, C]) .* deviation .+ mean
    forecast = next[:, C - patch:C]
    guess = Concat(x[:, 0:patch], next[:, 0:C - patch], axis=1)
    filled = Where(visible .> 0.5, x, guess)
    error = Mean(Reshape((x - guess)[:, patch:C].^2, [N, T - 1, patch]); axes=2)
}
```

- **Fidelity:** faithful to the released programs. `Timer` agrees with our transcription and the
  released weights within 2e-5 for 96 and 230 steps, for both ways to scale; `TimerTasks` within
  3e-6 with the three files of the paper.
- **Steps:** the block reads the whole series again for each round. The program keeps keys and
  values, with the same result.
- **Gaps in our run:** 192 steps of ETTh1, each piece of 24 hidden with a chance of 37.5 %: squared
  error 0.53 with the released file, 1.35 with straight lines. A small sample, without the further
  training of the paper.
- **Left out:** the losses, the attention of Timer-XL over several variables, for which no weights
  were released.
- **Std ops:** `RotaryEmbedding`, `Linear`, `LayerNorm`, `ScaledDotProductAttention`, `GatedMLP`,
  `RotaryCache`, `Expand`, `arange`, `Mean`, `sqrt`, `Sum`, `Reshape`, `Concat`, `Unsqueeze`,
  `GELU`, `SinusoidalPositions`, `Where`.
- **Local layers:** `Block`, `Decoder`, `Standard` and `FirstBlock`.
- **ONNX:** exports with `sinnd-onnx`: `Timer` 202 nodes and 84,142,080 parameters, as in the
  released file; `TimerTasks` 209 nodes and 67,397,728 parameters, 2,121,240 for gaps and 2,158,176
  for anomalies.

## References

- **Paper:** Yong Liu, Haoran Zhang, Chenyu Li, Xiangdong Huang, Jianmin Wang, Mingsheng Long,
  "Timer: Generative Pre-trained Transformers Are Large Time Series Models", ICML 2024,
  <https://arxiv.org/abs/2402.02368>
- **Code:** <https://github.com/thuml/Large-Time-Series-Model>
- **Weights:** <https://huggingface.co/thuml/timer-base-84m>
- **Data:** <https://huggingface.co/datasets/thuml/UTSD>
- **Further reading:** Yong Liu, Guo Qin, Xiangdong Huang, Jianmin Wang, Mingsheng Long, "Timer-XL:
  Long-Context Transformers for Unified Time Series Forecasting", ICLR 2025,
  <https://arxiv.org/abs/2410.04803>
