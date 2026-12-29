---
name: Time-MoE
authors: [Xiaoming Shi, Shiyu Wang, Yuqi Nie, Dianqi Li, Zhou Ye, et al.]
organization: [Xiaohongshu, Princeton University, Squirrel Ai Learning, Griffith University]
published: 2024-09-24
venue: ICLR 2025
field: time-series
tags: [forecasting, univariate, foundation-model, zero-shot, transformer, decoder-only, autoregressive, mixture-of-experts, moe, swiglu, rope]
parameters:
  Time-MoE base: 113M / 50M
  Time-MoE large: 453M / 200M
  Time-MoE ultra: 2.4B / 1.1B
license: Apache-2.0
sinnd: faithful
---

# Time-MoE

Time-MoE is a pre-trained decoder for series in which each layer has eight small networks and one
large one, and each value passes through two of the small ones and the large one. So the model can
hold more knowledge than it computes with. Four output layers forecast 1, 8, 32 or 64 steps at once,
and a simple rule combines them to any horizon.

## Purpose and applications

Language models became better by growing, and sparse ones grow without the full price. Pre-trained
models for series were small and dense. The authors test whether the recipe of large sparse language
models holds for series, too, and collect the data for it.

The model forecasts unseen series, one variable at a time. The two smaller sizes are meant for CPUs.
The data set Time-300B is published and serves other projects.

## Key innovations

- **Mixture of experts for series**: a router gives each value to 2 of 8 experts, next to one shared
  expert for what all series have in common. In a comparison of the authors, sparse models were
  better than dense ones with as many active weights.
- **Four horizons at once**: from each value the model learns to forecast the next 1, 8, 32 and 64.
  This helps training, and in use 96 steps take two runs (64 + 32) in place of 96.
- **Values as tokens**: no patches, so any length fits, and no detail is lost.
- **Time-300B**: 309 billion values from nine fields, cleaned of gaps and of stretches where nothing
  moves. Nine tenths of them are weather and climate.

## Architecture

Reference variant: Time-MoE large, 512 steps back, 96 steps ahead.

| Stage | Operation | Output shape |
|---|---|---|
| Input | one series, scaled to mean 0 and deviation 1 | `[N, 512]` |
| Embedding | each value: `SiLU(W x) ⊙ V x` | `[N, 512, 768]` |
| Decoder, 12 blocks | RMSNorm, causal attention with 12 heads and rotary positions; RMSNorm, experts | `[N, 512, 768]` |
| Experts | 2 of 8 SwiGLU networks with 1,536 units, weighted by the router; one with 3,072 units behind a gate | `[N, 512, 768]` |
| Output | RMSNorm; linear layers for 1, 8, 32 and 64 steps | `[N, 512, h]` |
| Forecast | 64 steps from the last value, then 32 from the last forecast | `[N, 96]` |

- **Weights of the experts** are their shares in a softmax over all eight. The two chosen ones are
  not rescaled to 1.
- **Biases** only in the layers for query, key and value.
- **Size of the experts**: the paper lists 384 units for large (an eighth of the 3,072), the
  released model has 1,536 (half). Only the latter gives the 453 million weights of the same table.
- **Loss**: Huber loss, which outliers hurt less, plus 0.02 times a term that keeps the experts
  equally busy.

## Features

- **Input:** one series without gaps, any length; past and forecast together at most 4,096 steps.
- **Scaling** is up to the caller. The README divides by the deviation of the window. The authors'
  own test on ETTh1 does not and uses only the statistics of the training months
  (`normalize=false`).
- **Horizon:** any. For 100 steps the model runs 64, 32 and four times 1.
- **Output:** one value per step, no distribution.
- **Checkpoints:** base and large in 16-bit numbers; ultra was not released.

## Compute and data

- **Data:** 48 million series, 309 billion values. For training about 117 billion were used.
- **Training:** 100,000 steps with 1,024 windows of 4,096 values on 128 A100 GPUs, AdamW with a rate
  of 0.001, 16-bit numbers.
- **Zero-shot, six data sets, four horizons:** mean squared error 0.336 for base and large, 0.322
  for ultra; Moirai base 0.347, TimesFM 0.396 (without weather), Chronos Large 0.416, MOMENT 0.461.
- **After one epoch of training on the target data:** 0.306, 0.304 and 0.301; TimeMixer, trained for
  each set, 0.337, iTransformer 0.349.
- **Parts of the model** (base, 96 steps, six sets, 0.262): dense network 0.272, no balance term
  0.275, one horizon of 32 only 0.269, squared error as loss 0.267.
- **Our run on ETTh1,** 512 steps back, 96 ahead: base 0.3575 and 0.3818 over all test windows
  (paper 0.357 and 0.381), large 0.352 and 0.382 over every fourth (paper 0.350 and 0.382). With
  scaling per window base has 0.370 in place of 0.367 on every eighth window.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Time-MoE base | 2024 | 384 features (`dim=384`, `hidden=1536`) | — |
| Time-MoE ultra | 2024 | 36 blocks, 1,024 features, 16 heads | — |
| Dense variant | 2024 | one network with as many weights as are active; for comparison | — |
| Moirai-MoE | 2024 | experts in a model with patches | [Moirai](moirai.md) |
| Timer | 2024 | dense decoder over patches | [Timer](timer.md) |

## Lineage

- **Predecessors:** [sparse mixture of experts](sparse-mixture-of-experts.md),
  [Switch Transformer](switch-transformer.md) for the balance term, DeepSeekMoE for the shared
  expert (as in [DeepSeek-V3](deepseek-v3.md)); [LLaMA](llama.md) for norm, positions and SwiGLU;
  [Chronos](chronos.md) for single values as tokens.
- **Compared with:** [Moirai](moirai.md), [TimesFM](timesfm.md), [MOMENT](moment.md),
  [Chronos](chronos.md); trained for each set [iTransformer](itransformer.md),
  [TimeMixer](timemixer.md), [TimesNet](timesnet.md), [PatchTST](patchtst.md),
  [Crossformer](crossformer.md), [TiDE](tide.md), [DLinear](dlinear.md), [FEDformer](fedformer.md).
- **Relatives:** [Sundial](sundial.md), [Toto](toto.md).

## Strengths and weaknesses

### Strengths

- Among the best zero-shot models of its time on the common long-horizon sets.
- Grows with little extra computing per value.
- Any length and horizon with one model.
- Data, code and two sizes are open.

### Weaknesses

- One token per value: 512 steps are 512 tokens, for TimesFM 16.
- One series at a time, no covariates, no gaps, no distribution.
- Errors add up over the rounds; a horizon like 95 needs many of them (64 + 3 · 8 + 7 · 1).
- In our export every expert computes every value; the saving needs a program that skips the others.
- The largest model, which has the best scores, is not available.

## SiNND

```sinnd
import std.nn

layer Block(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; heads: int, experts: int, k: int, hidden: int)
    -> (y: [N, T, D]) {
    """
    Causal attention, then a mixture of experts (equations 2 to 8). For each point a router picks `k` of the `experts` small
    networks and weights them by their shares among all experts. A large network behind a gate of its own always runs.
    """
    h = RMSNorm(x; eps=1e-6)
    q = RotaryEmbedding(Linear(h; out=D), cos_cache, sin_cache; heads)
    key = RotaryEmbedding(Linear(h; out=D), cos_cache, sin_cache; heads)
    v = Linear(h; out=D)
    x = x + Linear(ScaledDotProductAttention(q, key, v; heads, causal=true); out=D, use_bias=false)
    y = x + MixtureOfExperts(RMSNorm(x; eps=1e-6); experts, k, expert=GatedMLP(; hidden=hidden / k), normalize=false,
                             shared=GatedMLP(; hidden), shared_gate=true)
}

layer Backbone(x: [N, T]; dim: int, layers: int, heads: int, experts: int, k: int, hidden: int) -> (y: [N, T, dim]) {
    """Each value is a token of its own (equation 1)."""
    x = Unsqueeze(x; axis=2)
    h = SiLU(Linear(x; out=dim, use_bias=false)) .* Linear(x; out=dim, use_bias=false)
    (cos_cache, sin_cache) = RotaryCache(Expand(arange(T, step=1.0), [N, T]); dim=dim / heads)
    for i in 0:layers {
        h = Block(h, cos_cache, sin_cache; heads, experts, k, hidden)
    }
    y = RMSNorm(h; eps=1e-6)
}

model TimeMoE(x: [N, T];
              T: int = 512, dim: int = 768, layers: int = 12, heads: int = 12, experts: int = 8, k: int = 2, hidden: int = 3072)
    -> (next_1: [N, T, 1], next_8: [N, T, 8], next_32: [N, T, 32], next_64: [N, T, 64]) {
    """
    Time-MoE large as it is trained: from each point, four output layers forecast the next 1, 8, 32 and 64 values.
    """
    h = Backbone(x; dim, layers, heads, experts, k, hidden)
    next_1 = Linear(h; out=1, use_bias=false)
    next_8 = Linear(h; out=8, use_bias=false)
    next_32 = Linear(h; out=32, use_bias=false)
    next_64 = Linear(h; out=64, use_bias=false)
}

model TimeMoEForecast(past: [N, C];
                      C: int = 512, P: int = 96, dim: int = 768, layers: int = 12, heads: int = 12, experts: int = 8, k: int = 2,
                      hidden: int = 3072, normalize: bool = true)
    -> (forecast: [N, P]) {
    """
    Forecasts `P` values with as few steps as possible (algorithm 1): always with the output layer that reaches farthest
    without going too far. 96 values take a step of 64 and one of 32. `C + P` may be at most 4096.
    """
    let backbone = Backbone(; dim, layers, heads, experts, k, hidden)
    mean = zeros([N, 1])
    deviation = ones([N, 1])
    if normalize {
        mean = Mean(past; axes=1, keepdims=true)
        deviation = sqrt(Sum((past .- mean).^2; axes=1, keepdims=true) / (C - 1))
    }
    series = (past .- mean) ./ deviation
    for (reach, larger) in ((64, P + 1), (32, 64), (8, 32), (1, 8)) {
        let head = Linear(; out=reach, use_bias=false)
        for _ in 0:(P % larger) ÷ reach {
            series = Concat(series, head(backbone(series)[:, -1]), axis=1)
        }
    }
    forecast = series[:, C:end] .* deviation .+ mean
}
```

- **Fidelity:** faithful to the authors' PyTorch code with the released weights. Both released sizes
  agree with our transcription, all four outputs within 5e-5 for 200 steps, forecasts of 96 and 41
  steps within 2e-4 for values up to 18.
- **Steps:** the block reads the whole series again for each round. The code keeps keys and values,
  with the same result.
- **Left out:** the losses, the dense variant, the kept keys and values.
- **Std ops:** `RMSNorm`, `RotaryEmbedding`, `Linear`, `ScaledDotProductAttention`,
  `MixtureOfExperts`, `GatedMLP`, `Unsqueeze`, `SiLU`, `RotaryCache`, `Expand`, `arange`, `zeros`,
  `ones`, `Mean`, `sqrt`, `Sum`, `Concat`.
- **Local layers:** `Block` and `Backbone`.
- **ONNX:** exports with `sinnd-onnx`: `TimeMoE` 1,283 nodes and 453,196,800 parameters, as in the
  released file. Base has 113,352,192, also as released, and ultra 2,416,545,792 by the same count.
  `TimeMoEForecast` has 2,569 nodes for the two rounds and only the output layers it needs
  (453,189,888 parameters).

## References

- **Paper:** Xiaoming Shi, Shiyu Wang, Yuqi Nie, Dianqi Li, Zhou Ye, Qingsong Wen, Ming Jin,
  "Time-MoE: Billion-Scale Time Series Foundation Models with Mixture of Experts", ICLR 2025,
  <https://arxiv.org/abs/2409.16040>
- **Code:** <https://github.com/Time-MoE/Time-MoE>
- **Weights:** <https://huggingface.co/Maple728/TimeMoE-50M>,
  <https://huggingface.co/Maple728/TimeMoE-200M>
- **Data:** <https://huggingface.co/datasets/Maple728/Time-300B>
