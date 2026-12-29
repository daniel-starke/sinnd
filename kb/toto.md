---
name: Toto
aliases: [Toto-Open-Base-1.0, Toto 2.0]
authors: [Ben Cohen, Emaad Khwaja, Youssef Doubli, Salahidine Lemaachi, Chris Lettieri, et al.]
organization: [Datadog, Carnegie Mellon University]
published: 2025-05-20
venue: NeurIPS 2025
field: time-series
tags: [forecasting, probabilistic, multivariate, observability, foundation-model, zero-shot, transformer, decoder-only, patches, factorized-attention, mixture-distribution, quantiles, rope, xpos, swiglu]
parameters:
  Toto 1.0: 151M
  Toto 2.0 4m: 4.1M
  Toto 2.0 22m: 21.9M
  Toto 2.0 313m: 313M
  Toto 2.0 1B: 1B
  Toto 2.0 2.5B: 2.5B
license: Apache-2.0
sinnd: faithful
---

# Toto

Toto is a pre-trained forecaster for the measurements of computer systems: load, delays, error
counts. Eleven of its twelve layers look along the time, one looks across the variables. Version 1.0
draws futures from a mixture of distributions, version 2.0 gives quantiles for the whole horizon in
one run.

## Purpose and applications

A company that watches servers has millions of series. They are noisy, full of zeros and sudden
peaks, change their scale without notice, and many belong together. Training a model for each is
impossible, and pre-trained models had seen few such data. Datadog trained one mostly for this
field.

It is meant for warnings, capacity planning and the search for anomalies, but forecasts series of
all kinds. With it came BOOM, a test with 350 million values from real systems.

## Key innovations

- **Scaling that never looks ahead**: each patch is scaled by mean and deviation of all steps up to
  its end, so changes of scale do not spoil the rest.
- **Attention where it is needed**: eleven layers over time, one over variables. This costs far less
  than attention between all patches of all variables.
- **Mixture of 24 Student's t distributions**, which fits peaks and several likely levels.
- **Robust part in the loss** (Cauchy loss), without which the mixture tends to collapse.
- **Growth that pays** (2.0): one recipe for five sizes, and each is better than the one before.

## Architecture

Reference variant: Toto 1.0, 7 variables, 4,096 steps back.

| Stage | Operation | Output shape |
|---|---|---|
| Input | variables; which steps are known; which variables belong together | `[N, 7, 4096]` twice, `[N, 7]` |
| Patches | scaled up to the end of each patch, 64 pieces of 64 steps, linear layer | `[N, 7, 64, 768]` |
| 11 blocks over time | RMSNorm, causal attention with 12 heads, rotary positions with xPos; RMSNorm, SwiGLU with 3,072 units | `[N, 7, 64, 768]` |
| 1 block over variables | the same without positions and mask | `[N, 7, 64, 768]` |
| Output | last patch, linear layer to 768 features for each of 64 steps | `[N, 7, 64, 768]` |
| Mixture | weight, freedom, center and spread of 24 distributions | `[N, 7, 64, 24]` four times |

- **Longer horizons** (`TotoForecast`): draw 64 steps, append them to the past, run again. Each path
  goes on by itself.
- **xPos** lets attention fade with the distance.
- **Toto 2.0** (`Toto2`) puts masked patches of 32 steps in place of the future and fills them in
  one run. It adds an inverse hyperbolic sine behind the scaling, networks for input and output, a
  learned factor for each number of a query, and nine quantiles. All layers are scaled by their
  width, so settings found for a small model fit a large one.

## Features

- **Input:** many variables of equal rhythm. Unknown steps are 0 with a mark. In 1.0 they pass
  through the model like values, in 2.0 patches without any known step are hidden.
- **Length:** trained with 4,096 steps; shorter pasts work.
- **Output:** 1.0 draws paths, 2.0 gives the quantiles 0.1 to 0.9 of each step.
- **Point forecasts of 1.0:** take the median of many draws. The mean suffers from rare, huge values
  (see below).
- **Covariates:** only after further training, in 1.0.

## Compute and data

- **Data:** 1.0: 2.36 trillion values, of which 1.00 from Datadog, 0.78 synthetic and 0.58 public.
  2.0: 5.04 trillion (4m and 22m: 3.40), only from Datadog and synthetic.
- **BOOM:** Toto 1.0 scaled error 0.617 and CRPS 0.375, Moirai Base 0.710 and 0.428, TimesFM 2.0
  0.725 and 0.447.
- **GIFT-Eval:** Toto 1.0 0.673 and 0.437, TimesFM 2.0 0.680 and 0.465, Chronos-Bolt 0.725 and
  0.485.
- **ETTh1, mean of four horizons:** Toto 1.0 0.435, behind Moirai Small (0.400) and Time-MoE
  (0.400); best on electricity (0.161) and weather (0.224).
- **Toto 2.0:** the version with 22 million weights has a mean rank of 26.8 on GIFT-Eval, Toto 1.0
  has 35.1. A forecast of 1,024 steps takes one run in place of 16.
- **Our run on ETTh1,** 4,096 steps back, 96 ahead, all variables together: Toto 2.0 22m 0.367 and
  0.377, 4m 0.363 and 0.381, all windows; Toto 1.0 0.394 and 0.390 with the median of 30 draws,
  every sixteenth window (paper 0.382 and 0.381).
- **The mean of the draws** has a squared error of 9.9 in the same run of Toto 1.0: single draws far
  out spoil it.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Toto (first report) | 2024 | not released | — |
| Toto 2.0 | 2026 | patches of 32, whole horizon at once, quantiles; 4 million to 2.5 billion weights; `Toto2` | — |
| Toto 2.0 2.5B-FT | 2026 | further training with public data, for GIFT-Eval | — |

## Lineage

- **Predecessors:** [PatchTST](patchtst.md) for patches, [TimesFM](timesfm.md) for the decoder,
  [LLaMA](llama.md) for norm, positions and SwiGLU, [Crossformer](crossformer.md) for layers that
  change between time and variables.
- **Compared with:** [Moirai](moirai.md), [TimesFM](timesfm.md), [Chronos](chronos.md),
  [Timer](timer.md), [Time-MoE](time-moe.md), [TabPFN](tabpfn.md), [DeepAR](deepar.md),
  [DLinear](dlinear.md).
- **Relatives:** [Sundial](sundial.md) draws futures without a fixed distribution.

## Strengths and weaknesses

### Strengths

- Best on measurements of computer systems, and strong on other data.
- Uses related variables at a moderate cost.
- Copes with changes of scale and with peaks.
- Weights, code and the test BOOM are open.

### Weaknesses

- The data of Datadog are not open.
- Toto 1.0 needs many draws and one run per 64 steps.
- Not the best on ETTh1.
- No calendar and no covariates without further training.
- The nine quantiles of 2.0 do not tell how steps depend on each other.

## SiNND

```sinnd
import std.nn

layer CausalScale(x: [N, V, L], known: [N, V, L]; patch: int)
    -> (mean: [N, V, L / patch, 1], variance: [N, V, L / patch, 1]) {
    """
    Mean and variance of all known steps up to the end of each patch (section 3.2.1), with the sums of Welford.
    """
    count = max(CumSum(known; axis=2), 1.0)
    level = CumSum(x .* known; axis=2) ./ count
    before = Concat(zeros([N, V, 1]), level[:, :, 0:L - 1], axis=2)
    square = CumSum((x - before) .* (x - level) .* known; axis=2)
    (mean, variance) = for part in (level, square ./ max(count - 1.0, 1.0)) {
        yield Reshape(part, [N, V, L / patch, patch])[:, :, :, -1:end]
    }
}

layer Growth(time: [T]; dim: int, base: float, paired: bool) -> (y: [T, dim]) {
    """
    The factors of xPos: queries grow with time and keys shrink, so that attention fades with the distance. `paired` gives both
    numbers of a rotated pair one factor.
    """
    half = (2.0 * arange(dim ÷ 2, step=1.0) + 0.4 * dim) / (1.4 * dim)
    if paired {
        factor = Reshape(Stack(half, half, axis=1), [dim])
    } else {
        factor = Concat(half, half, axis=0)
    }
    y = exp(Unsqueeze(time / base; axis=1) .* log(factor))
}

layer Attention(x: [B, M, D], mask: [B, 1, M, M] = nothing; heads: int, time: bool) -> (y: [B, M, D]) {
    """Over the patches of a series with a causal mask and rotary positions, or over the variables without an order."""
    let E = D / heads
    parts = Rearrange(Reshape(Linear(x; out=3D), [B, M, 3, E, heads]), [B, M, Q, E, heads], [B, M, Q, (heads, E)])
    (q, k, v) = for i in 0:3 {
        yield parts[:, :, i]
    }
    if time {
        (cos_cache, sin_cache) = RotaryCache(Expand(arange(M, step=1.0), [B, M]); dim=E)
        growth = Reshape(Expand(Unsqueeze(Growth(arange(M, step=1.0); dim=E, base=512.0, paired=false); axis=1), [M, heads, E]), [M, D])
        q = RotaryEmbedding(q, cos_cache, sin_cache; heads, interleaved=true) .* growth
        k = RotaryEmbedding(k, cos_cache, sin_cache; heads, interleaved=true) ./ growth
    }
    y = Linear(ScaledDotProductAttention(q, k, v, mask; heads, causal=time); out=D)
}

layer Network(x: [N, V, L], known: [N, V, L], family: [N, V]; patch: int, dim: int, layers: int, heads: int, hidden: int, parts: int)
    -> (weight: [N, V, patch, parts], freedom: [N, V, patch, parts], center: [N, V, patch, parts],
        spread: [N, V, patch, parts]) {
    """The mixture of Student's t distributions for each of the next `patch` steps."""
    let T = L / patch
    (mean, variance) = CausalScale(x, known; patch)
    deviation = sqrt(variance + 0.1)
    h = Linear((Reshape(x, [N, V, T, patch]) .- mean) ./ deviation; out=dim)
    same = Where(Unsqueeze(family; axis=2) .== Unsqueeze(family; axis=1), 0.0, -1e30)
    apart = Rearrange(Expand(Reshape(same, [N, 1, 1, V, V]), [N, T, 1, V, V]), [N, T, O, V, W], [(N, T), O, V, W])
    for i in 0:layers {
        y = RMSNorm(h; eps=1e-8)
        if i % 12 == 11 {
            across = Attention(Rearrange(y, [N, V, T, dim], [(N, T), V, dim]), apart; heads, time=false)
            h = h + Rearrange(across, [(N, T), V, dim], [N, V, T, dim])
        } else {
            h = h + Reshape(Attention(Reshape(y, [N * V, T, dim]); heads, time=true), [N, V, T, dim])
        }
        h = h + GatedMLP(RMSNorm(h; eps=1e-8); hidden, use_bias=true)
    }
    steps = Reshape(Linear(h[:, :, -1]; out=patch * dim), [N, V, patch, dim])
    freedom = 2.0 + max(Softplus(Linear(steps; out=parts)), 1.1920929e-7)
    center = Linear(steps; out=parts) .* deviation[:, :, -1:end] .+ mean[:, :, -1:end]
    spread = max(Softplus(Linear(steps; out=parts)), 1.1920929e-7) .* deviation[:, :, -1:end]
    weight = Softmax(Linear(steps; out=parts))
}

model Toto(past: [N, V, C], known: [N, V, C], @dtype(:int64) family: [N, V];
           V: int = 7, C: int = 4096, patch: int = 64, dim: int = 768, layers: int = 12, heads: int = 12, hidden: int = 3072,
           parts: int = 24)
    -> (weight: [N, V, patch, parts], freedom: [N, V, patch, parts], center: [N, V, patch, parts],
        spread: [N, V, patch, parts], mean: [N, V, patch]) {
    """
    Toto 1.0: the distribution of the next 64 steps. `past` is 0 where `known` is 0, also in front of a short series. Only
    variables with the same number in `family` see each other.
    """
    assert C % patch == 0, "`patch` must divide `C`"
    (weight, freedom, center, spread) = Network(past, known, family; patch, dim, layers, heads, hidden, parts)
    mean = Sum(weight .* center; axes=3)
}

layer Draw(weight: [S..., K], freedom: [S..., K], center: [S..., K], spread: [S..., K]) -> (x: [S...]) {
    """Picks one distribution by its weight and draws from it with two even random numbers (polar method of Bailey)."""
    edge = CumSum(weight; axis=-1)
    pick = Sum(Where(edge[..., 0:K - 1] .< random_uniform_like(edge[..., 0:1]), 1, 0); axes=-1, keepdims=true)
    (n, m, s) = for part in (freedom, center, spread) {
        yield GatherElements(part, pick; axis=-1)[..., 0]
    }
    radius = sqrt(n .* (random_uniform_like(n; low=1.2e-38).^(-2.0 ./ n) - 1.0))
    x = m + s .* radius .* cos(6.283185307179586 * random_uniform_like(n))
}

model TotoForecast(past: [N, V, C], known: [N, V, C], @dtype(:int64) family: [N, V];
                   V: int = 7, C: int = 512, P: int = 96, samples: int = 16, patch: int = 64, dim: int = 768, layers: int = 12,
                   heads: int = 12, hidden: int = 3072, parts: int = 24)
    -> (paths: [N, samples, V, P]) {
    """Toto 1.0: draws `samples` possible futures. Each patch drawn becomes part of the series."""
    assert C % patch == 0, "`patch` must divide `C`"
    let network = Network(; patch, dim, layers, heads, hidden, parts)
    (series, seen) = for x in (past, known) {
        yield Reshape(Expand(Unsqueeze(x; axis=1), [N, samples, V, C]), [N * samples, V, C])
    }
    group_of = Reshape(Expand(Unsqueeze(family; axis=1), [N, samples, V]), [N * samples, V])
    for _ in 0:(P + patch - 1) ÷ patch {
        (weight, freedom, center, spread) = network(series, seen, group_of)
        x = Draw(weight, freedom, center, spread)
        series = Concat(series, x, axis=2)
        seen = Concat(seen, ones_like(x), axis=2)
    }
    paths = Reshape(series[:, :, C:C + P], [N, samples, V, P])
}

layer Scaled(x: [B..., I]; out: int, power: float = 0.5, use_bias: bool = true) -> (y: [B..., out]) {
    """A linear layer whose output shrinks with the number of inputs. So its weights can stay near 1 at any width."""
    y = Linear(x; out, use_bias) / I^power
}

layer Unit(x: [B..., D]) -> (y: [B..., D]) {
    """RMS norm without weights."""
    y = x ./ sqrt(Mean(x.^2; axes=-1, keepdims=true) + 1e-4)
}

layer ResidualBlock(x: [B..., I]; out: int, hidden: int, power: float = 0.5) -> (y: [B..., out]) {
    """A network with one hidden layer next to a linear layer. The factor gives SiLU a spread of 1."""
    y = (Scaled(1.766783 * SiLU(Scaled(x; out=hidden)); out, power) + Scaled(x; out, power)) / 2^0.5
}

layer ScaledAttention(x: [B, M, D], mask: [B, 1, M, M]; heads: int, time: bool) -> (y: [B, M, D]) {
    """As in the first version, with a learned factor for each number of a query and positions on half of each head."""
    let E = D / heads
    param stretch: [E]
    (q, k, v) = Split(Scaled(x; out=3D), (D, D, D); axis=2)
    q = q .* Reshape(Expand(Softplus(stretch) / log(2.0), [heads, E]), [D])
    if time {
        (cos_cache, sin_cache) = RotaryCache(Expand(arange(M, step=1.0), [B, M]); dim=E / 2)
        growth = Concat(Growth(arange(M, step=1.0); dim=E / 2, base=256.0, paired=true), ones([M, E / 2]), axis=1)
        growth = Reshape(Expand(Unsqueeze(growth; axis=1), [M, heads, E]), [M, D])
        q = RotaryEmbedding(q, cos_cache, sin_cache; heads, interleaved=true, dim=E / 2) .* growth
        k = RotaryEmbedding(k, cos_cache, sin_cache; heads, interleaved=true, dim=E / 2) ./ growth
        later = Where(Unsqueeze(arange(M); axis=0) .> Unsqueeze(arange(M); axis=1), -1e30, 0.0)
        mask = mask .+ later
    }
    y = Scaled(ScaledDotProductAttention(q, k, v, mask; heads, scale=1.0 / E); out=D)
}

model Toto2(past: [N, V, C], known: [N, V, C], @dtype(:int64) family: [N, V];
            V: int = 7, C: int = 4096, P: int = 96, patch: int = 32, dim: int = 512, layers: int = 6, every: int = 6, heads: int = 8,
            hidden: int = 1368, levels: int = 9, amount: float = 0.75, ratio: float = 5.136215466577748)
    -> (quantiles: [N, V, P, levels]) {
    """
    Toto 2.0 with 22 million weights: the quantiles 0.1 to 0.9 of `P` steps in one run. Masked patches stand for the future. The last of each `every` layers
    looks across the variables. `amount` and `ratio` set how much each layer adds to the state.
    """
    assert C % patch == 0, "`patch` must divide `C`"
    let T = C / patch
    let F = (P + patch - 1) ÷ patch
    seen = Concat(known[:, :, 0:C - patch], ones([N, V, patch]), axis=2)
    (mean, variance) = CausalScale(past, seen; patch)
    deviation = max(sqrt(variance), 1e-6)
    mask = Reshape(seen, [N, V, T, patch])
    x = (Reshape(past, [N, V, T, patch]) .- mean) ./ deviation .* mask
    x = sign(x) .* log(abs(x) + sqrt(x.^2 + 1.0))
    empty = zeros([N, V, F, patch])
    tokens = Concat(Concat(x, 1.0 - mask, axis=3), Concat(empty, empty + 1.0, axis=3), axis=2)
    h = ResidualBlock(tokens; out=dim, hidden=4dim)
    some = Concat(Max(mask; axes=3), ones([N, V, F]), axis=2)
    ids = Where(some .> 0.5, Unsqueeze(family; axis=2), -1)
    of_time = Reshape(ids, [N * V, T + F])
    of_family = Rearrange(ids, [N, V, M], [(N, M), V])
    (gaps, apart) = for i in (of_time, of_family) {
        yield Unsqueeze(Where(Unsqueeze(i; axis=2) .== Unsqueeze(i; axis=1), 0.0, -1e30); axis=1)
    }
    let of_network = amount * (2 / (1 + ratio^2))^0.5
    let of_attention = ratio * of_network
    for i in 0:layers {
        let before = layers + 2.0 * i * amount^2
        let a = of_attention / before^0.5
        let b = of_network / (before + of_attention^2)^0.5
        y = Unit(h)
        if i % every == every - 1 {
            across = ScaledAttention(Rearrange(y, [N, V, M, dim], [(N, M), V, dim]), apart; heads, time=false)
            y = Rearrange(across, [(N, M), V, dim], [N, V, M, dim])
        } else {
            y = Reshape(ScaledAttention(Reshape(y, [N * V, T + F, dim]), gaps; heads, time=true), [N, V, T + F, dim])
        }
        h = (h + a * y) / (1 + a^2)^0.5
        y = Unit(h)
        y = Scaled(Scaled(y; out=hidden, use_bias=false) .* SiLU(Scaled(y; out=hidden, use_bias=false)); out=dim, use_bias=false)
        h = (h + b * y) / (1 + b^2)^0.5
    }
    y = ResidualBlock(Unit(h)[:, :, T - 1:T - 1 + F]; out=patch * levels, hidden=4dim, power=1.0)
    y = Rearrange(y, [N, V, F, (patch, levels)], [N, V, (F, patch), levels])[:, :, 0:P]
    y = (exp(y) - exp(-y)) / 2.0 .* deviation[:, :, -1:end] .+ mean[:, :, -1:end]
    (quantiles, _) = TopK(y; k=levels, largest=false)
}
```

- **Fidelity:** faithful to the released programs and weights, checked with three variables, gaps,
  padding in front and two groups. The parameters of Toto 1.0 agree with our transcription within
  5e-6 of the largest value, drawn paths over two rounds with the same random numbers within 3e-4
  for values up to 103. Toto 2.0 agrees within 2e-4 for 4m and 22m.
- **Kept keys and values:** the program of 1.0 keeps them and shifts the center of xPos by one patch
  in some rounds. The block computes everything again; the difference is at most 0.02 for values up
  to 34 after four rounds.
- **Left out:** the limits of 1.0 on the deviation (10 billion times larger or smaller than that of
  the whole past), the replacement of infinite draws, covariates, the rounds with medians of 2.0 for
  horizons above 768 steps, the losses. The program computes the scaling in 64 bits, the export in
  32.
- **Std ops:** `max`, `CumSum`, `Concat`, `zeros`, `Reshape`, `arange`, `Stack`, `exp`, `Unsqueeze`,
  `log`, `Rearrange`, `Linear`, `RotaryCache`, `Expand`, `RotaryEmbedding`,
  `ScaledDotProductAttention`, `sqrt`, `Where`, `RMSNorm`, `GatedMLP`, `Softplus`, `Softmax`, `Sum`,
  `random_uniform_like`, `GatherElements`, `cos`, `ones_like`, `Mean`, `SiLU`, `Split`, `ones`,
  `sign`, `abs`, `Max`, `TopK`.
- **Local layers:** `CausalScale`, `Growth`, `Attention`, `Network`, `Draw`, `Scaled`, `Unit`,
  `ResidualBlock` and `ScaledAttention`.
- **ONNX:** exports with `sinnd-onnx`: `Toto` 738 nodes and 151,306,080 parameters, as in the
  released file; `TotoForecast` 1,542 nodes for two rounds; `Toto2` 632 nodes and 21,915,584
  parameters. The file has 12 more, fixed factors that the block computes.

## References

- **Paper:** Ben Cohen, Emaad Khwaja, Youssef Doubli, Salahidine Lemaachi, Chris Lettieri et al.,
  "This Time is Different: An Observability Perspective on Time Series Foundation Models", NeurIPS
  2025, <https://arxiv.org/abs/2505.14766>
- **Code:** <https://github.com/DataDog/toto>
- **Weights:** <https://huggingface.co/Datadog/Toto-Open-Base-1.0>,
  <https://huggingface.co/Datadog/Toto-2.0-22m>
- **Data:** BOOM, <https://huggingface.co/datasets/Datadog/BOOM>
- **Further reading:** Emaad Khwaja, Chris Lettieri, Gerald Woo et al., "Toto 2.0: Time Series
  Forecasting Enters the Scaling Era", 2026, <https://arxiv.org/abs/2605.20119>
- **Further reading:** Ben Cohen et al., "Toto: Time Series Optimized Transformer for
  Observability", 2024, <https://arxiv.org/abs/2407.07874>
