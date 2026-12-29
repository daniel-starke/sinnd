---
name: Sundial
aliases: [Timer 3.0]
authors: [Yong Liu, Guo Qin, Zhiyuan Shi, Zhi Chen, Caiyin Yang, et al.]
organization: [Tsinghua University]
published: 2025-02-02
venue: ICML 2025
field: time-series
tags: [forecasting, probabilistic, univariate, foundation-model, zero-shot, transformer, decoder-only, patches, flow-matching, generative, rope, swiglu, adaln]
parameters:
  Sundial Small: 32M
  Sundial Base: 128M
  Sundial Large: 444M
license: Apache-2.0
sinnd: faithful
---

# Sundial

Sundial is a pre-trained forecaster that draws possible futures. A decoder reads the past, and a
small second network turns random noise into a future of 720 steps that fits to it. So the model
needs no assumption about the kind of distribution.

## Purpose and applications

A forecast should tell how sure it is. Earlier pre-trained models chose a fixed kind of
distribution, a set of quantiles, or rounded values that a language model can draw. A squared error
leads to a mean of all futures, which is too smooth. Sundial learns the distribution itself, as
image generators do.

It forecasts single series without training on them: values, ranges or any other figure that can be
computed from the drawn futures. The database Apache IoTDB includes it.

## Key innovations

- **TimeFlow loss**: flow matching for the next piece of a series, given the state of the decoder.
  Unlike in most flow models the network guesses the finished future; the direction of each step is
  that guess minus the noise at the start.
- **The large part runs once**: the decoder computes one state, and only the small network runs
  again for each step and each future.
- **720 steps at once** from patches of 16, which saves rounds.
- **TimeBench**: 1,032 billion values for training, more than half of them weather data.

## Architecture

Reference variant: Sundial Base, 2,880 steps back, 720 ahead, 20 futures.

| Stage | Operation | Output shape |
|---|---|---|
| Input | one series, scaled to mean 0 and deviation 1 | `[N, 2880]` |
| Tokens | 180 patches of 16 steps, next to 16 marks for real steps; network with 3,072 units plus a linear layer | `[N, 180, 768]` |
| Decoder, 12 blocks | norm, causal attention with 12 heads and rotary positions; norm, SwiGLU with 3,072 units | `[N, 180, 768]` |
| State | norm, last patch | `[N, 768]` |
| Noise | normal random values | `[N, 20, 720]` |
| Flow network, 50 times | three small blocks with shift, scale and gate from the state and the time | `[N, 20, 720]` |
| Output | scaled back | `[N, 20, 720]` |

- **Steps**: with the start noise `e` and the guess `g(x, t)` each step adds `(g(x, t) - e) / 50` to
  `x`.
- **Shorter horizons** cut the 720 steps. For longer ones the median of the futures is appended to
  the past, and the model runs again. So all futures share one path beyond step 720.
- **Loss** in the released code: step `k` of the 720 counts `1/k`.

## Features

- **Input:** one series without gaps, any length up to 2,880 steps.
- **Output:** any number of futures; the README uses 20.
- **Speed:** 949 ms on an Apple M1 Pro for 2,880 steps back, 720 ahead and 20 futures, 510 ms for
  one (model card).
- **Quality or speed:** more futures and more steps give better results, without new training.
- **Checkpoints:** only Base.

## Compute and data

- **Data:** TimeBench: 62 % weather (ERA5), 22 % LOTSA, 9 % data of Chronos, 5 % heart signals, the
  rest finance, sensors and synthetic series. The test sets are left out.
- **Training:** 32 A100 GPUs, AdamW; the time is not given. One model each for 16 and 720 steps.
- **Six common data sets, mean of four horizons:** Base 0.290 squared error; with a squared error as
  loss 0.296, with diffusion 0.314.
- **GIFT-Eval:** scaled error 0.673, the best of the paper's table; CRPS 0.472, second to TimesFM
  with 0.465.
- **FEV:** second among pre-trained models behind Chronos, and 35 times faster.
- **Our run on ETTh1,** 2,880 steps back, 96 ahead, every fourth window, 20 futures: median 0.345
  and 0.378, mean 0.341 and 0.379 (paper 0.348 and 0.385). 720 steps, every sixteenth window: median
  0.441 and 0.442 (paper 0.481 and 0.493).
- **The futures lie too close together** in our run: between the quantiles 0.1 and 0.9 are 43 % of
  the true values at 96 steps and 49 % at 720, where 80 % should be.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Sundial Small | 2025 | 6 blocks, 512 features, 8 heads | — |
| Sundial Large | 2025 | 24 blocks, 1,024 features, 16 heads, flow network with 6 blocks | — |
| Short horizon | 2025 | trained for 16 steps at once, for FEV | — |

## Lineage

- **Predecessors:** [Timer](timer.md) and Timer-XL by the same group; flow matching, as in
  [F5-TTS](f5-tts.md), and the shift, scale and gate of the
  [diffusion Transformer](diffusion-transformer.md) for the second network; [LLaMA](llama.md) for
  positions and SwiGLU.
- **Compared with:** [Chronos](chronos.md), [Moirai](moirai.md), [TimesFM](timesfm.md),
  [Time-MoE](time-moe.md), [TabPFN](tabpfn.md), [PatchTST](patchtst.md).
- **Relatives:** [TimeGrad](timegrad.md) and [CSDI](csdi.md) draw futures by diffusion, trained for
  one data set; [Toto](toto.md) draws from a mixture.

## Strengths and weaknesses

### Strengths

- Whole futures with any distribution, not only a range for each step.
- Among the best models without further training on long horizons.
- Extra futures are cheap.
- Runs on a normal processor.

### Weaknesses

- Its ranges are too narrow, at least on ETTh1.
- One series at a time, no covariates, no gaps.
- Random: the same input gives other futures each time.
- Small, Large and the data set are not available.

## SiNND

```sinnd
import std.nn

layer Block(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; heads: int, hidden: int) -> (y: [N, T, D]) {
    """Causal attention with rotary positions, then a gated network, each behind a norm."""
    h = LayerNorm(x)
    q = RotaryEmbedding(Linear(h; out=D), cos_cache, sin_cache; heads)
    k = RotaryEmbedding(Linear(h; out=D), cos_cache, sin_cache; heads)
    v = Linear(h; out=D)
    x = x + Linear(ScaledDotProductAttention(q, k, v; heads, causal=true); out=D, use_bias=false)
    y = x + GatedMLP(LayerNorm(x); hidden)
}

layer Decoder(x: [N, C]; patch: int, dim: int, layers: int, heads: int, hidden: int) -> (h: [N, dim]) {
    """
    What the series says about its future (section 4.1): the state of the last patch. Zeros in front fill up the first patch,
    and a second half of each token tells which steps are real.
    """
    let gap = -C % patch
    let T = (C + gap) / patch
    (values, real) = for part in (x, ones_like(x)) {
        yield Reshape(Pad(part; pads=(0, gap, 0, 0)), [N, T, patch])
    }
    tokens = Concat(values, real, axis=2)
    y = Linear(SiLU(Linear(tokens; out=hidden)); out=dim) + Linear(tokens; out=dim)
    (cos_cache, sin_cache) = RotaryCache(Expand(arange(T, step=1.0), [N, T]); dim=dim / heads)
    for i in 0:layers {
        y = Block(y, cos_cache, sin_cache; heads, hidden)
    }
    h = LayerNorm(y)[:, -1]
}

layer FlowBlock(x: [N, S, D], c: [N, D]) -> (y: [N, S, D]) {
    """A small network whose input and output are shifted and scaled by the condition."""
    m = Modulation(c; dim=D, chunks=3)
    h = Modulate(LayerNorm(x; eps=1e-6), m[:, 0], m[:, 1])
    y = x + Unsqueeze(m[:, 2]; axis=1) .* Linear(SiLU(Linear(h; out=D)); out=D)
}

layer FlowNet(x: [N, S, A], time: [1], h: [N, D]; depth: int) -> (clean: [N, S, A]) {
    """Guesses the finished futures from noisy ones at a time from 0 (noise) to 1 (section 4.2)."""
    c = Linear(SiLU(Linear(TimestepEmbedding(1000.0 * time; dim=256); out=D)); out=D) .+ Linear(h; out=D)
    y = Linear(x; out=D)
    for i in 0:depth {
        y = FlowBlock(y, c)
    }
    m = Modulation(c; dim=D, chunks=2)
    clean = Linear(Modulate(LayerNorm(y; eps=1e-6, affine=false), m[:, 0], m[:, 1]); out=A)
}

model Sundial(past: [N, C];
              C: int = 2880, P: int = 720, samples: int = 20, steps: int = 50, ahead: int = 720, patch: int = 16, dim: int = 768,
              layers: int = 12, heads: int = 12, hidden: int = 3072, depth: int = 3)
    -> (paths: [N, samples, P]) {
    """
    Sundial Base: draws `samples` possible futures. The decoder runs once, the small flow network turns noise into 720 steps in
    `steps` steps. For a longer horizon the median of the futures becomes part of the series.
    """
    let decoder = Decoder(; patch, dim, layers, heads, hidden)
    let flow = FlowNet(; depth)
    mean = Mean(past; axes=1, keepdims=true)
    deviation = sqrt(Mean((past .- mean).^2; axes=1, keepdims=true)) + 1e-5
    series = (past .- mean) ./ deviation
    parts = for round in 0:(P + ahead - 1) ÷ ahead {
        h = decoder(series)
        noise = random_normal_like(Expand(Reshape(mean, [N, 1, 1]), [N, samples, ahead]))
        x = noise
        scan step in arange(steps, step=1.0) {
            x = x + (flow(x, Reshape(step / steps, [1]), h) - noise) / steps
        }
        (sorted, _) = TopK(x; k=samples, axis=1, largest=false)
        series = Concat(series, sorted[:, (samples - 1) ÷ 2], axis=1)
        yield x
    }
    paths = Concat(parts..., axis=2)[:, :, 0:P] .* Unsqueeze(deviation; axis=2) .+ Unsqueeze(mean; axis=2)
}
```

- **Fidelity:** faithful to the released program and weights. With the same noise the export agrees
  with our transcription within 2e-5 for 720 steps and 5e-5 for 1,000.
- **Steps:** the block reads the whole series again beyond step 720. The program keeps keys and
  values, with the same result.
- **Left out:** the losses.
- **Std ops:** `LayerNorm`, `RotaryEmbedding`, `Linear`, `ScaledDotProductAttention`, `GatedMLP`,
  `ones_like`, `Reshape`, `Pad`, `Concat`, `SiLU`, `RotaryCache`, `Expand`, `arange`, `Modulation`,
  `Modulate`, `Unsqueeze`, `TimestepEmbedding`, `Mean`, `sqrt`, `random_normal_like`, `TopK`.
- **Local layers:** `Block`, `Decoder`, `FlowBlock` and `FlowNet`.
- **ONNX:** exports with `sinnd-onnx`: 315 nodes and 128,329,680 parameters, as in the released
  file.

## References

- **Paper:** Yong Liu, Guo Qin, Zhiyuan Shi, Zhi Chen, Caiyin Yang, Xiangdong Huang, Jianmin Wang,
  Mingsheng Long, "Sundial: A Family of Highly Capable Time Series Foundation Models", ICML 2025,
  <https://arxiv.org/abs/2502.00816>
- **Code:** <https://github.com/thuml/Sundial>
- **Weights:** <https://huggingface.co/thuml/sundial-base-128m>
