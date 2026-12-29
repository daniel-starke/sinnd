---
name: CSDI
aliases: [Conditional Score-based Diffusion Models for Imputation]
authors: [Yusuke Tashiro, Jiaming Song, Yang Song, Stefano Ermon]
organization: [Stanford University, Mitsubishi UFJ Trust Investment Technology Institute, Japan Digital Design]
published: 2021-07-07
venue: NeurIPS 2021
field: time-series
fields: [science]
tags: [imputation, missing-values, diffusion, probabilistic, transformer, self-supervised, healthcare, multivariate]
parameters:
  Healthcare (35 variables): 414.1K
  Air quality (36 stations): 414.1K
  Electricity forecasts (370 series): 616.0K
compute:
  Healthcare: 644 MMACs per diffusion step and draw
license: MIT
sinnd: faithful
---

# CSDI

CSDI fills gaps in records of several measurements over time. A diffusion model draws the missing
values, given the known ones, so that one sees not only the likely value but also how sure it is.
The same model can forecast.

## Purpose and applications

Records of patients are full of gaps: blood values are taken every few hours, blood pressure every
hour, and 80% of a table by the hour is empty. Sensors fail, forms stay incomplete. Most methods
fill each gap with one number and thus pretend to know it.

Diffusion models can draw missing parts of images, but those were trained without gaps and only see
the known part with noise added. CSDI is trained for filling gaps from the start, and sees the known
values as they are.

It was tested on intensive care and air quality, for values at new points in time, and for
forecasts. It is a common baseline for filling gaps.

## Key innovations

- **Known values as a condition**: they enter without noise on a channel of their own, together with
  a mask that says where they are.
- **Training on data with gaps**: a random part of the known values is hidden and has to be found
  again. The part varies from 0 to 100%, so that any amount of gaps can be filled later.
- **Attention in two directions**: first along time for each measurement, then between the
  measurements for each hour. Both are cheaper than attention over the whole table.
- **Forecasts as gaps at the end**: the same network, only the hidden part is chosen differently.

## Architecture

Reference variant: healthcare, 35 measurements over 48 hours, 100 draws.

| Stage | Operation | Output shape |
|---|---|---|
| Input | values, mask, hours | `[N, 35, 48]` twice, `[N, 48]` |
| Side information | hour as 128 waves, 16 learned numbers per measurement, mask | `[N, 35, 48, 145]` |
| Start | noise for each draw | `[N · 100, 35, 48]` |
| 50 diffusion steps | the network guesses the noise, a part of it is removed | `[N · 100, 35, 48]` |
| Output | median of the draws in the gaps, known values elsewhere | `[N, 35, 48]` |

**The network** has 4 blocks with 64 channels:

| Stage | Operation | Output shape |
|---|---|---|
| Input | known values and noisy guesses, linear layer | `[N, 35, 48, 64]` |
| Block | number of the step added; Transformer layer over time, then over the measurements | `[N, 35, 48, 64]` |
| Gate | side information added, `sigmoid · tanh`, linear layer | shortcut and output, `[N, 35, 48, 64]` each |
| Output | sum of the outputs of all blocks, two linear layers | `[N, 35, 48]` |

The steps follow a quadratic noise schedule from 0.0001 to 0.5.

## Features

- **Input:** a table with any gaps, and the time of each column, which need not be evenly spaced.
- **Output:** any number of draws; their median is the best single value.
- **Length:** free, though the network was trained for one. The set of measurements is built in.
- **Values** must be scaled to mean 0 and variance 1 for each measurement.
- **Checkpoints:** the authors' repository contains the weights for healthcare.

## Compute and data

- **Training data:** 4,000 stays in intensive care from the PhysioNet challenge of 2012; a year of
  fine dust at 36 stations in Beijing.
- **Training:** 200 epochs in batches of 16.
- **Healthcare**, error of the distribution (CRPS) with 10%, 50% and 90% of the known values hidden:
  0.238, 0.330 and 0.522. The best earlier methods have 0.489, 0.581 and 0.922.
- **Error of the median** (MAE): 0.217, 0.301 and 0.481; BRITS 0.284, 0.368 and 0.517.
- **Air quality:** CRPS 0.108 against 0.301, MAE 9.60 against 10.54.
- **Without the condition**, as in earlier diffusion models, CRPS is 0.360, 0.458 and 0.671 for
  healthcare.
- **Forecasts** (CRPS-sum): electricity 0.017 and traffic 0.020 are better than TimeGrad (0.021,
  0.044), solar energy, taxi rides and page views similar.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| For forecasts | 2021 | attention with cost linear in the length; trained on 64 random series at a time | — |
| For air quality | 2021 | hides values with the gaps of another example as well | — |
| TimeGrad | 2021 | diffusion for forecasts, one hour after the other | [TimeGrad](timegrad.md) |
| SSSD | 2022 | state space layers instead of attention along time | — |
| PriSTI | 2023 | for sensors with known positions, with a first guess by interpolation | — |
| SAITS | 2022 | attention without diffusion; one value per gap | [SAITS](saits.md) |

## Lineage

- **Predecessors:** [DDPM](ddpm.md) for diffusion, DiffWave for the network, [TimeGrad](timegrad.md)
  as an earlier diffusion model for time series, BRITS for filling gaps with recurrent networks, and
  hidden words in [BERT](bert.md) for the training.
- **Successors:** SSSD, PriSTI and other diffusion models for gaps and forecasts.

## Strengths and weaknesses

### Strengths

- Draws show how sure a filled value is.
- Learns from data that have gaps themselves.
- Uses all measurements and both directions of time.
- One model for gaps, new points in time and forecasts.
- Small, with released weights.

### Weaknesses

- Slow: 50 passes for each draw, and 100 draws for a good distribution.
- Attention between measurements costs the square of their number.
- The set of measurements is fixed.
- Draws are never exactly equal to the known values elsewhere; the block puts these back.

## SiNND

```sinnd
import std.nn

layer FullAttention(x: [N, S, C]; heads: int, hidden: int) -> (y: [N, S, C]) {
    """A usual Transformer layer, normalized after each part."""
    x = LayerNorm(x + MultiHeadAttention(x; heads))
    y = LayerNorm(x + Linear(GELU(Linear(x; out=hidden)); out=C))
}

layer LinearAttention(x: [N, S, C]; heads: int) -> (y: [N, S, C]) {
    """
    A layer for long rows (section 6.3): keys and values are summed up in a small table that all queries read.
    Normalized before each part.
    """
    let size = C / heads
    h = LayerNorm(x)
    q = Softmax(Rearrange(Linear(h; out=C, use_bias=false), [N, S, (heads, size)], [N, heads, S, size]); axis=-1)
    k = Softmax(Rearrange(Linear(h; out=C, use_bias=false), [N, S, (heads, size)], [N, heads, S, size]); axis=-2)
    v = Rearrange(Linear(h; out=C, use_bias=false), [N, S, (heads, size)], [N, heads, S, size])
    read = q * (k' * v) / sqrt(size)
    x = x + Linear(Rearrange(read, [N, heads, S, size], [N, S, (heads, size)]); out=C)
    y = x + Linear(GELU(Linear(LayerNorm(x); out=4C)); out=C)
}

layer Block(x: [N, K, L, C], side: [N, K, L, S], step: [N, E];
            heads: int, hidden: int, attention: enum(:full, :linear))
    -> (y: [N, K, L, C], skip: [N, K, L, C]) {
    """
    A residual layer (figure 3): attention along time for each variable, then between the variables at each point
    in time, and a gate that also reads the side information.
    """
    h = x .+ Rearrange(Linear(step; out=C), [N, C], [N, 1, 1, C])
    h = Rearrange(h, [N, K, L, C], [(N, K), L, C])
    if attention == :full {
        h = FullAttention(h; heads, hidden)
        h = FullAttention(Rearrange(h, [(N, K), L, C], [(N, L), K, C]); heads, hidden)
    } else {
        h = LinearAttention(h; heads)
        h = LinearAttention(Rearrange(h, [(N, K), L, C], [(N, L), K, C]); heads)
    }
    h = Linear(Rearrange(h, [(N, L), K, C], [N, K, L, C]); out=2C) + Linear(side; out=2C)
    (gate, filter) = Split(h, (C, C), axis=3)
    (rest, skip) = Split(Linear(sigmoid(gate) .* tanh(filter); out=2C), (C, C), axis=3)
    y = (x + rest) / sqrt(2.0)
}

layer SideInformation(known: [N, K, L], times: [N, L]; time_dim: int, name_dim: int)
    -> (side: [N, K, L, time_dim + name_dim + 1]) {
    """The time, a learned vector for each variable, and which values are known."""
    param names: [K, name_dim]
    time = SinusoidalPositions(times; dim=time_dim)
    time = Expand(Unsqueeze(time; axis=1), [N, K, L, time_dim])
    name = Expand(Unsqueeze(names; axis=1), [N, K, L, name_dim])
    side = Concat(time, name, Unsqueeze(known; axis=3), axis=3)
}

layer Denoiser(values: [N, K, L], noisy: [N, K, L], known: [N, K, L], side: [N, K, L, S],
               @dtype(:float32) step: [N];
               channels: int, blocks: int, heads: int, hidden: int, width: int, attention: enum(:full, :linear))
    -> (noise: [N, K, L]) {
    """Predicts the noise in the unknown values. The known ones enter without noise, on a channel of their own."""
    speeds = 10.0.^(arange(width ÷ 2, step=1.0) / (width ÷ 2 - 1) * 4.0)
    angles = Unsqueeze(step; axis=1) .* speeds
    step = SiLU(Linear(SiLU(Linear(Concat(sin(angles), cos(angles), axis=1); out=width)); out=width))
    x = ReLU(Linear(Stack(known .* values, (1.0 .- known) .* noisy, axis=3); out=channels))
    skips = zeros([N, K, L, channels])
    for _ in 0:blocks {
        (x, skip) = Block(x, side, step; heads, hidden, attention)
        skips = skips + skip
    }
    noise = Linear(ReLU(Linear(skips / sqrt(1.0 * blocks); out=channels)); out=1)[..., 0]
}

layer Repeat(x: [N, S...]; times: int) -> (y: [N * times, S...]) {
    """Every row `times` times, one after the other."""
    y = Reshape(Expand(Unsqueeze(x; axis=1), [N, times, S...]), [N * times, S...])
}

model CSDI(values: [N, K, L], known: [N, K, L], @dtype(:float32) times: [N, L];
           K: int = 35, channels: int = 64, blocks: int = 4, heads: int = 8, hidden: int = 64,
           time_dim: int = 128, name_dim: int = 16, width: int = 128, attention: enum(:full, :linear) = :full,
           steps: int = 50, beta_first: float = 1e-4, beta_last: float = 0.5, samples: int = 100)
    -> (filled: [N, K, L], draws: [N, samples, K, L]) {
    """
    Fills gaps in the records of patients: 35 measurements over 48 hours. Where `known` is 0, `values` is not read. The result keeps
    the known values and takes the median of all draws for the others.
    """
    let betas = for i in 0:steps {
        yield (sqrt(beta_first) + (sqrt(beta_last) - sqrt(beta_first)) * i / (steps - 1))^2
    }
    let logs = for beta in betas {
        yield log(1.0 - beta)
    }
    let (scale, share, sigma) = for i in 0:steps {
        let left = exp(sum(logs[0:i + 1]))
        yield (1.0 / sqrt(1.0 - betas[i]), betas[i] / sqrt(1.0 - left),
               ifelse(i > 0, sqrt((1.0 - left / (1.0 - betas[i])) / (1.0 - left) * betas[i]), 0.0))
    }
    let denoise = Denoiser(; channels, blocks, heads, hidden, width, attention)
    side = Repeat(SideInformation(known, times; time_dim, name_dim); times=samples)
    given = Repeat(values; times=samples)
    mask = Repeat(known; times=samples)
    x = random_normal_like(given)
    scan (i, a, b, s) in (arange(steps, step=1.0), const(scale), const(share), const(sigma)), reverse=true {
        noise = denoise(given, x, mask, side, Expand(i, [N * samples]))
        x = a .* (x - b .* noise) + s .* random_normal_like(x)
    }
    draws = Reshape(x, [N, samples, K, L])
    (sorted, _) = TopK(draws; k=samples, axis=1, largest=false)
    filled = Where(known .> 0.5, values, sorted[:, (samples - 1) ÷ 2])
}

model CSDITraining(values: [N, K, L], observed: [N, K, L], known: [N, K, L], @dtype(:float32) times: [N, L],
                   noise: [N, K, L], @dtype(:int64) step: [N];
                   K: int = 35, channels: int = 64, blocks: int = 4, heads: int = 8, hidden: int = 64,
                   time_dim: int = 128, name_dim: int = 16, width: int = 128,
                   attention: enum(:full, :linear) = :full, steps: int = 50, beta_first: float = 1e-4,
                   beta_last: float = 0.5)
    -> (loss: []) {
    """
    The loss (section 4.2). A part of the `observed` values is hidden: `known` marks the others. The network has to
    tell the noise in the hidden ones.
    """
    let shares = for i in 0:steps {
        let logs = for k in 0:i + 1 {
            yield log(1.0 - (sqrt(beta_first) + (sqrt(beta_last) - sqrt(beta_first)) * k / (steps - 1))^2)
        }
        yield exp(sum(logs))
    }
    share = Rearrange(Gather(const(shares), step), [N], [N, 1, 1])
    noisy = sqrt(share) .* values + sqrt(1.0 .- share) .* noise
    guess = Denoiser(values, noisy, known, SideInformation(known, times; time_dim, name_dim), step;
                     channels, blocks, heads, hidden, width, attention)
    hidden_ones = observed - known
    loss = Sum(((noise - guess) .* hidden_ones).^2) ./ max(Sum(hidden_ones), 1.0)
}
```

- **Fidelity:** faithful to the authors' code, checked with their released weights. For 100 patients
  of the first test part and 50 draws, a transcription of the code has a CRPS of 0.233, 0.342 and
  0.538 with 10%, 50% and 90% hidden (paper: 0.238, 0.330 and 0.522), and a MAE of 0.210, 0.307 and
  0.487 (0.217, 0.301 and 0.481). With the same random numbers the export draws the same values
  within 1e-6 of the largest; on 8 of the patients it has a CRPS of 0.229.
- **Forecasting** with linear attention agrees with the package that the authors use, for random
  weights. Both kinds and the loss agree within 1e-6.
- **Waves for the diffusion step** are computed in 32 bits as in the code. The fastest turns by up
  to 490,000 radians, so that the last digits matter: with exactly computed speeds the difference to
  the code grew from 1e-6 to 5e-4 in the check with random weights.
- **Conv or linear:** the code uses convolutions over single cells, the block linear layers, which
  are the same.
- **Left out:** dropout, the choice of the hidden values in training and the variant without
  condition.
- **Std ops:** `LayerNorm`, `MultiHeadAttention`, `Linear`, `GELU`, `Softmax`, `Rearrange`, `sqrt`,
  `Split`, `sigmoid`, `tanh`, `SinusoidalPositions`, `Expand`, `Unsqueeze`, `Concat`, `arange`,
  `SiLU`, `sin`, `cos`, `ReLU`, `Stack`, `zeros`, `Reshape`, `random_normal_like`, `const`, `TopK`,
  `Where`, `Gather`, `Sum`, `max`.
- **Local layers:** `FullAttention`, `LinearAttention`, `Block`, `SideInformation`, `Denoiser` and
  `Repeat`.
- **ONNX:** both models export with `sinnd-onnx`, with 414,065 parameters each, as released: `CSDI`
  has 65 nodes around one loop, `CSDITraining` 347. onnxruntime has no random numbers for opset 22
  and later on the CPU: use `--opset 21`.

## References

- **Paper:** Yusuke Tashiro, Jiaming Song, Yang Song, Stefano Ermon, "CSDI: Conditional Score-based
  Diffusion Models for Probabilistic Time Series Imputation", NeurIPS 2021,
  <https://arxiv.org/abs/2107.03502>
- **Code and weights:** <https://github.com/ermongroup/CSDI>
- **Further reading:** Zhifeng Kong et al., "DiffWave: A Versatile Diffusion Model for Audio
  Synthesis", ICLR 2021, <https://arxiv.org/abs/2009.09761>; Juan Miguel Lopez Alcaraz, Nils
  Strodthoff, "Diffusion-based Time Series Imputation and Forecasting with Structured State Space
  Models", 2022, <https://arxiv.org/abs/2208.09399>; Mingzhe Liu et al., "PriSTI: A Conditional
  Diffusion Framework for Spatiotemporal Imputation", ICDE 2023, <https://arxiv.org/abs/2302.09746>;
  healthcare data, <https://physionet.org/content/challenge-2012/1.0.0/>
