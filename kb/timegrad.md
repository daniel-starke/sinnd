---
name: TimeGrad
authors: [Kashif Rasul, Calvin Seward, Ingmar Schuster, Roland Vollgraf]
organization: [Zalando Research]
published: 2021-01-28
venue: ICML 2021
field: time-series
tags: [forecasting, probabilistic-forecasting, multivariate, diffusion, lstm, wavenet, autoregressive, sampling]
parameters:
  Electricity (370 series): 364.5K
  Solar energy (137 series): 144.0K
  Traffic (963 series): 1.17M
compute:
  Electricity: 1.8 MMACs per diffusion step and path
license: MIT
sinnd: faithful
---

# TimeGrad

TimeGrad forecasts many series together by drawing possible futures. A recurrent network remembers
the past, and for each step a diffusion model turns noise into the next values of all series at
once.

## Purpose and applications

Demand at many sites or traffic on many roads rises and falls together. Whoever needs the
uncertainty of the sum must know how the series depend on each other. A normal distribution with all
covariances is too large for hundreds of series, simpler ones miss what is not normal. Models with
flows can only bend one distribution into another, and have trouble with separate clusters of
values.

TimeGrad brought diffusion models, known from images, to forecasts. It draws from any distribution
without writing down its formula. It was built at an online shop, and tested on electricity,
traffic, solar energy, taxi rides, exchange rates and page views.

## Key innovations

- **Diffusion model as the output of a recurrent network**: the LSTM sums up the past; its state
  steers a network that removes noise.
- **All series in one vector**: dependencies between them are learned with the rest.
- **Simple training**: mix the true values with noise and let the network guess the noise. No
  likelihood, no opponent.
- **Convolutions over the series**, not over time: the network that removes the noise is built like
  DiffWave for sound, with the list of series in place of time.

## Architecture

Reference variant: electricity of 370 customers, one day ahead, 100 paths.

| Stage | Operation | Output shape |
|---|---|---|
| Input | past values, calendar as 4 waves | `[N, 192, 370]`, `[N, 48, 4]` |
| Scale | each series divided by its mean size over the last day | `[N, 192, 370]` |
| Input of the LSTM | all values 1, 24 and 168 hours before, one learned number per series, calendar | `[N, 24, 1484]` |
| 2 LSTM layers | 40 units, over the last day; then a linear layer | `[N, 24, 100]` |
| For each hour to come | one more LSTM step per path | `[N · 100, 100]` |
| 100 diffusion steps | from noise to the values of this hour | `[N · 100, 370]` |
| Output | times the scale | `[N, 100, 24, 370]` |

The values drawn for one hour are the input of the next.

**The network against the noise** has 8 blocks with 8 channels and convolutions over 3 series, every
second one with a gap of one series. The list of series is treated as a ring. Each block also reads
the state of the LSTM, widened to 370 numbers, and the number of the diffusion step as waves.

## Features

- **Input:** past values of all series, calendar and other influences known in advance; gaps in the
  past are left out of the scale.
- **Output:** paths; from them all quantiles, also of sums.
- **Series:** 8 to 2,000 in the paper; the number and the order are built in.
- **Lags** depend on the time step: 1, 24 and 168 for hours; 1, 7 and 14 for days.
- **Checkpoints:** none; the library PyTorchTS has an example for training on electricity.

## Compute and data

- **Training data:** six public sets with 8 to 2,000 series and 792 to 7,009 steps.
- **Training:** batches of 64 windows on one V100. The published example trains 2,000 steps in 12
  minutes.
- **Error of the distribution of the sum** (CRPS-sum), best other method in brackets: electricity
  0.0206 (0.0207), solar energy 0.287 (0.301), traffic 0.044 (0.056), taxi rides 0.114 (0.179), page
  views 0.0485 (0.063), exchange rates 0.006 (0.005).
- **Diffusion steps:** 100 are best for electricity, about 10 are nearly as good.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| With a GRU | 2021 | instead of the LSTM; in the published example | — |
| DeepAR | 2017 | draws each series on its own, from a chosen distribution | [DeepAR](deepar.md) |
| Transformer-MAF | 2020 | by the same group: a flow instead of diffusion, a Transformer instead of the LSTM | — |
| CSDI | 2021 | removes the noise from all steps at once and also fills gaps | [CSDI](csdi.md) |
| TSDiff | 2023 | trained without a task and steered to forecasts, gaps or refinement afterwards | — |

## Lineage

- **Predecessors:** [DeepAR](deepar.md) for the recurrent network that draws step by step;
  [DDPM](ddpm.md) for diffusion; [WaveNet](wavenet.md) and DiffWave for the blocks.
- **Successors:** [CSDI](csdi.md), SSSD and TSDiff, which treat all steps at once.

## Strengths and weaknesses

### Strengths

- Any distribution, with dependencies between hundreds of series.
- Paths that are consistent over time and between series.
- Stable, simple training.
- Small network.

### Weaknesses

- Slow: 100 passes for each hour and path, one hour after the other.
- Errors of one hour enter the next.
- Convolutions over the list of series assume that neighbors in the list belong together, which is
  arbitrary.
- A fixed set of series.

## SiNND

```sinnd
import std.nn

layer Repeat(x: [N, S...]; times: int) -> (y: [N * times, S...]) {
    """Every row `times` times, one after the other."""
    y = Reshape(Expand(Unsqueeze(x; axis=1), [N, times, S...]), [N * times, S...])
}

layer Ring(x: [M, C, D]; side: int) -> (y: [M, C, D + 2side]) {
    """Continues the row of series at both ends with those of the other end."""
    y = Pad(x; pads=(0, 0, side, 0, 0, side), mode=:wrap)
}

layer Block(x: [M, C, W], context: [M, 1, W], step: [M, E]; dilation: int) -> (y: [M, C, W], skip: [M, C, W]) {
    """
    A block after WaveNet and DiffWave (figure 2), here with convolutions over the series and not over time.
    `context` is what the recurrent network knows.
    """
    h = x .+ Unsqueeze(Linear(step; out=C); axis=2)
    h = Conv(Ring(h; side=dilation); out=2C, kernel=3, dilation) + Conv(context; out=2C, kernel=1)
    (gate, filter) = Split(h, (C, C), axis=1)
    h = LeakyReLU(Conv(sigmoid(gate) .* tanh(filter); out=2C, kernel=1); slope=0.4)
    (rest, skip) = Split(h, (C, C), axis=1)
    y = (x + rest) / sqrt(2.0)
}

layer Denoiser(noisy: [M, D], context: [M, H], @dtype(:float32) step: [M];
               channels: int, blocks: int, cycle: int, waves: int, width: int)
    -> (noise: [M, D]) {
    """Predicts the noise in the values of all `D` series at one point in time."""
    let speeds = for i in 0:waves {
        yield 10.0^(4.0 * i / waves)
    }
    angles = Unsqueeze(step; axis=1) .* const(speeds)
    step = SiLU(Linear(SiLU(Linear(Concat(sin(angles), cos(angles), axis=1); out=width)); out=width))
    context = LeakyReLU(Linear(LeakyReLU(Linear(context; out=D ÷ 2); slope=0.4); out=D); slope=0.4)
    context = Ring(Unsqueeze(context; axis=1); side=2)
    x = LeakyReLU(Conv(Ring(Unsqueeze(noisy; axis=1); side=2); out=channels, kernel=1); slope=0.4)
    skips = zeros([M, channels, D + 4])
    for b in 0:blocks {
        (x, skip) = Block(x, context, step; dilation=2^(b % cycle))
        skips = skips + skip
    }
    x = LeakyReLU(Conv(skips / sqrt(1.0 * blocks); out=channels, kernel=3); slope=0.4)
    noise = Conv(x; out=1, kernel=3)[:, 0]
}

layer SeriesScale(x: [N, C, D], observed: [N, C, D]) -> (scale: [N, D]) {
    """The mean size of the known values of each series; for a series without any, the mean of the batch."""
    count = Sum(observed; axes=1)
    total = Sum(abs(x) .* observed; axes=1)
    common = Sum(total; axes=0) ./ max(Sum(count; axes=0), 1.0)
    scale = max(Where(total .> 0.0, total ./ max(count, 1.0), common), 1e-10)
}

layer Memory(lagged: [N, T, L, D], calendar: [N, T, F], h1, c1, h2, c2; hidden: int, context: int)
    -> (known: [N, T, context], h1: [N, hidden], c1: [N, hidden], h2: [N, hidden], c2: [N, hidden]) {
    """
    Two LSTM layers over earlier values of all series, a learned number per series and the calendar. The last layer
    makes the input of the denoiser.
    """
    param series: [D]
    x = Concat(Rearrange(lagged, [N, T, L, D], [N, T, (L, D)]), Expand(series, [N, T, D]), calendar, axis=2)
    (y, h1, c1) = LSTM(x, h1, c1; hidden)
    (y, h2, c2) = LSTM(y, h2, c2; hidden)
    known = Linear(y; out=context)
}

layer Lagged(x: [N, T, D]; lags: (int...), length: int, beyond: int = 0) -> (y: [N, length, len(lags), D]) {
    """The values `lag` steps before each of the last `length` steps, or of the step `beyond` the end."""
    parts = for lag in lags {
        yield x[:, T + beyond - lag - length:T + beyond - lag]
    }
    y = Stack(parts..., axis=2)
}

model TimeGrad(past: [N, T, D], observed: [N, C, D], calendar: [N, C + P, 4];
               D: int = 370, C: int = 24, P: int = 24, lags: (int...) = (1, 24, 168), hidden: int = 40,
               context: int = 100, steps: int = 100, beta_first: float = 1e-4, beta_last: float = 0.1,
               channels: int = 8, blocks: int = 8, cycle: int = 2, waves: int = 16, width: int = 64,
               samples: int = 100)
    -> (paths: [N, samples, P, D]) {
    """
    Draws possible futures of 370 customers, one day ahead (algorithm 2). For each hour a diffusion model turns noise
    into the values of all customers. They are the input of the next hour.
    """
    let betas = for i in 0:steps {
        yield beta_first + (beta_last - beta_first) * i / (steps - 1)
    }
    let logs = for beta in betas {
        yield log(1.0 - beta)
    }
    let (to_clean, from_noise, mean_clean, mean_x, sigma) = for i in 0:steps {
        let left = exp(sum(logs[0:i + 1]))
        let before = left / (1.0 - betas[i])
        yield (sqrt(1.0 / left), sqrt(1.0 / left - 1.0), betas[i] * sqrt(before) / (1.0 - left),
               (1.0 - before) * sqrt(1.0 - betas[i]) / (1.0 - left),
               ifelse(i > 0, sqrt(betas[i] * (1.0 - before) / (1.0 - left)), 0.0))
    }
    let memory = Memory(; hidden, context)
    let denoise = Denoiser(; channels, blocks, cycle, waves, width)
    scale = SeriesScale(past[:, T - C:end], observed)
    scaled = past ./ Unsqueeze(scale; axis=1)
    start = zeros([N, hidden])
    (_, h1, c1, h2, c2) = memory(Lagged(scaled; lags, length=C), calendar[:, 0:C], start, start, start, start)
    h1 = Repeat(h1; times=samples)
    c1 = Repeat(c1; times=samples)
    h2 = Repeat(h2; times=samples)
    c2 = Repeat(c2; times=samples)
    recent = Repeat(scaled[:, T - lags[len(lags) - 1]:end]; times=samples)
    future = scan day in Repeat(calendar[:, C:end]; times=samples), axis=1 {
        (known, h1, c1, h2, c2) = memory(Lagged(recent; lags, length=1, beyond=1), Unsqueeze(day; axis=1), h1, c1, h2, c2)
        x = random_normal_like(recent[:, 0])
        scan (i, a, b, c, d, s) in (arange(steps, step=1.0), const(to_clean), const(from_noise), const(mean_clean),
                                    const(mean_x), const(sigma)), reverse=true {
            clean = a .* x - b .* denoise(x, known[:, 0], Expand(i, [N * samples]))
            x = c .* clean + d .* x + s .* random_normal_like(x)
        }
        recent = Concat(recent[:, 1:end], Unsqueeze(x; axis=1), axis=1)
        yield x
    }
    paths = Reshape(future, [N, samples, P, D]) .* Reshape(scale, [N, 1, 1, D])
}

model TimeGradTraining(target: [N, T, D], observed: [N, C, D], calendar: [N, C + P, 4], noise: [N, C + P, D],
                       @dtype(:int64) step: [N, C + P];
                       D: int = 370, C: int = 24, P: int = 24, lags: (int...) = (1, 24, 168), hidden: int = 40,
                       context: int = 100, steps: int = 100, beta_first: float = 1e-4, beta_last: float = 0.1,
                       channels: int = 8, blocks: int = 8, cycle: int = 2, waves: int = 16, width: int = 64)
    -> (loss: []) {
    """
    The loss (algorithm 1). `target` ends with the `P` hours to forecast. Each hour gets its own random `noise` and `step`,
    and the network has to tell the noise from the mixture.
    """
    let shares = for i in 0:steps {
        let logs = for k in 0:i + 1 {
            yield log(1.0 - beta_first - (beta_last - beta_first) * k / (steps - 1))
        }
        yield exp(sum(logs))
    }
    scale = SeriesScale(target[:, T - C - P:T - P], observed)
    scaled = target ./ Unsqueeze(scale; axis=1)
    start = zeros([N, hidden])
    (known, _, _, _, _) = Memory(Lagged(scaled; lags, length=C + P), calendar, start, start, start, start; hidden, context)
    share = Unsqueeze(Gather(const(shares), step); axis=2)
    mixed = sqrt(share) .* scaled[:, T - C - P:end] + sqrt(1.0 .- share) .* noise
    guess = Denoiser(Rearrange(mixed, [N, L, D], [(N, L), D]), Rearrange(known, [N, L, H], [(N, L), H]),
                     Rearrange(step, [N, L], [(N, L)]); channels, blocks, cycle, waves, width)
    loss = Mean((guess - Rearrange(noise, [N, L, D], [(N, L), D])).^2)
}
```

- **Fidelity:** faithful to the authors' library PyTorchTS. We trained a transcription on the
  electricity data of the paper and drew 100 paths for each of the seven test days. Three runs have
  a CRPS-sum of 0.0247, 0.0233 and 0.0208 (paper: 0.0206 on average over ten runs). The export of
  the first one gives 0.0250 with other random numbers. Taking the values of the week before gives
  0.042.
- **Sampling and loss** agree with the transcription for random weights and given random numbers
  within 1e-6 of the values, for whole paths with missing past values.
- **Paper and code differ:** the paper divides by the mean, the code by the mean of the absolute
  values, and by the mean of the batch if a series has only zeros or gaps. The paper calls the
  activation ReLU, the code uses a leaky one with slope 0.4.
- **Padding:** in the code the row of series grows by 2 at each end in front of the blocks, and
  shrinks again behind them.
- **Left out:** dropout in the LSTM, other noise schedules and losses of the library, and the GRU.
- **Std ops:** `Reshape`, `Expand`, `Unsqueeze`, `Pad`, `Linear`, `Conv`, `Split`, `LeakyReLU`,
  `sigmoid`, `tanh`, `sqrt`, `const`, `SiLU`, `Concat`, `sin`, `cos`, `zeros`, `Sum`, `abs`, `max`,
  `Where`, `Rearrange`, `LSTM`, `Stack`, `random_normal_like`, `arange`, `Gather`, `Mean`.
- **Local layers:** `Repeat`, `Ring`, `Block`, `Denoiser`, `SeriesScale`, `Memory` (the recurrent
  network with its inputs) and `Lagged`.
- **ONNX:** both models export with `sinnd-onnx`, with 364,536 parameters each, as in the library:
  `TimeGrad` has 145 nodes around two nested loops, `TimeGradTraining` 313. onnxruntime has no
  random numbers for opset 22 and later on the CPU: use `--opset 21`.

## References

- **Paper:** Kashif Rasul, Calvin Seward, Ingmar Schuster, Roland Vollgraf, "Autoregressive
  Denoising Diffusion Models for Multivariate Probabilistic Time Series Forecasting", ICML 2021,
  <https://arxiv.org/abs/2101.12072>
- **Code:** PyTorchTS,
  <https://github.com/zalandoresearch/pytorch-ts/tree/master/pts/model/time_grad>
- **Further reading:** Kashif Rasul et al., "Multivariate Probabilistic Time Series Forecasting via
  Conditioned Normalizing Flows", 2020, <https://arxiv.org/abs/2002.06103>; Zhifeng Kong et al.,
  "DiffWave: A Versatile Diffusion Model for Audio Synthesis", ICLR 2021,
  <https://arxiv.org/abs/2009.09761>; Marcel Kollovieh et al., "Predict, Refine, Synthesize:
  Self-Guiding Diffusion Models for Probabilistic Time Series Forecasting", 2023,
  <https://arxiv.org/abs/2307.11494>
