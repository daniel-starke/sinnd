---
name: Pangu-Weather
aliases: [Pangu, 3DEST]
authors: [Kaifeng Bi, Lingxi Xie, Hengheng Zhang, Xin Chen, Xiaotao Gu, et al.]
organization: [Huawei Cloud Computing]
published: 2022-11-03
venue: Nature 2023
field: science
tags: [weather-forecasting, transformer, swin-transformer, window-attention, 3d-transformer, earth-specific-positional-bias, encoder-decoder, hierarchical-temporal-aggregation, autoregressive, era5, scientific-machine-learning]
parameters:
  Pangu-Weather (one lead-time model, 1h/3h/6h/24h): 64.2M
  Pangu-Weather system (four models): 256.9M
compute:
  One model call (0.25°): 1.4 s on 1 NVIDIA V100
license: CC BY-NC-SA 4.0 (weights; commercial use forbidden)
sinnd: faithful
---

# Pangu-Weather

Pangu-Weather is a 3-D Earth-specific transformer (3DEST) that forecasts global weather at 0.25°
resolution on a 721 x 1,440 latitude-longitude grid from ERA5 initial fields at 13 pressure levels
and 4 surface variables. It was the first data-driven model reported to beat ECMWF's operational
deterministic forecast (IFS HRES) on both upper-air and surface variables from 1 hour to 7 days,
using four lead-time models (1, 3, 6 and 24 hours) combined by hierarchical temporal aggregation.

## Purpose and applications

Numerical weather prediction integrates the atmosphere's equations on supercomputers; ECMWF's IFS
produces a global medium-range forecast in hours on a large cluster. Machine-learning weather models
instead learn the time step from historical reanalysis. Pangu-Weather was built for fast
deterministic global medium-range forecasting at the highest ERA5 resolution (0.25°, about 28 km at
the equator), with a single forward pass taking about 1.4 seconds on one NVIDIA V100 (measured for
the 24-hour model; all four share the architecture, so one call costs the same). It is used as an AI
forecast baseline and for tropical-cyclone track prediction, extreme-event studies and ensemble
forecasts with perturbed initial states; ECMWF's `ai-models-panguweather` toolkit and chart suite
run the released models, and Pangu-Weather is compared in ECMWF's 2023 report on data-driven weather
forecasting. Its weights are released for non-commercial research.

## Key innovations

- **3-D Earth-specific transformer (3DEST):** extends hierarchical shifted-window attention to the
  three dimensions height (pressure level), latitude and longitude. Pressure levels become a third
  spatial axis with patch embedding `2 x 4 x 4` for upper-air fields and `4 x 4` for surface fields;
  surface and upper-air patches share one token grid and pass through an encoder-decoder with
  `2 + 6 + 6 + 2` blocks instead of global attention over the flattened 3-D grid.
- **Earth-specific positional bias (BESP):** Swin's translation-invariant relative bias is replaced
  by a learned bias per window type (window coordinates in pressure level and latitude) and per
  head, indexed by the query and key coordinates inside the window (`z_i + 2 z_j`, `h_i + 6 h_j`,
  `w_i - w_j + 11`; longitude is cyclic and evenly spaced, so it needs only the relative
  difference). This gives each latitude band and height its own spatial relation, costs no extra
  FLOPs and made the model converge faster than shared relative bias, at the cost of more bias
  parameters.
- **Hierarchical temporal aggregation:** four separate models are trained to predict 1, 3, 6 and 24
  hours ahead. At inference a greedy decomposition into these lead times gives the smallest number
  of calls for a requested horizon (for example 7 days = seven 24-hour calls; 23 hours = 6 + 6 + 6 +
  3 + 1 + 1 hours). Unlike backpropagation through autoregressive steps, each model is trained on a
  single step, avoiding nested optimization and reducing accumulated rollout error.

## Architecture

Reference variant: one Pangu-Weather 3DEST model at 0.25° resolution (the 1 h, 3 h, 6 h and 24 h
checkpoints share this architecture and differ only in training targets). A state has 5 upper-air
variables (`Z`, geopotential; `Q`, specific humidity; `T`, temperature; `U`, `V`, wind components)
at 13 pressure levels (1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50 hPa, the
order of the released ONNX input; the paper lists the same levels from 50 to 1000 hPa), 4 surface
variables (`MSLP`, `U10`, `V10`, `T2M`) and 3 static masks (normalized topography, land-sea mask and
soil type). ERA5 normalization uses per-variable, per-level training mean and standard deviation,
and its inverse is applied to the outputs, so the block takes and returns physical units. The
released ONNX also appends a fixed 13-level height field `const_h` to the upper-air channels; it is
an affine function of the normalized topography channel per pressure level.

| Stage | Operation | Output shape |
|---|---|---|
| Input | normalized upper-air fields + `const_h`, surface fields + 3 static masks | upper `[N, 6, 13, 721, 1440]`, surface `[N, 7, 721, 1440]` |
| Patch embedding | pad upper-air to `14 x 724 x 1440`, Conv3d `6 -> 192`, kernel/stride `(2, 4, 4)`; pad surface to `724 x 1440`, Conv2d `7 -> 192`, kernel/stride `(4, 4)`; prepend surface token level | `[N, 8, 181, 360, 192]` |
| Encoder stage 1 | 2 Earth-specific blocks, 192 channels, 6 heads, 144-token windows `2 x 6 x 12`, 4 x 31 = 124 window types | `[N, 8, 181, 360, 192]` |
| Downsample | pad latitude to 182, merge `2 x 2` patches (768 values), LayerNorm, Linear `768 -> 384` | `[N, 8, 91, 180, 384]` |
| Encoder stage 2 | 6 Earth-specific blocks, 384 channels, 12 heads, 4 x 16 = 64 window types | `[N, 8, 91, 180, 384]` |
| Decoder stage 3 | 6 Earth-specific blocks, 384 channels, 12 heads, 64 window types | `[N, 8, 91, 180, 384]` |
| Upsample | Linear `384 -> 768`, expand `2 x 2`, crop latitude to 181, LayerNorm, Linear `768 -> 192` | `[N, 8, 181, 360, 192]` |
| Decoder stage 4 | 2 Earth-specific blocks, 192 channels, 6 heads, 124 window types; concat encoder skip on channels | `[N, 8, 181, 360, 384]` |
| Patch recovery | per-token Linear `384 -> 160` (upper) / `64` (surface), unpatchify, crop to `13 x 721 x 1440`, de-normalize | `upper_out [N, 5, 13, 721, 1440]`, `surface_out [N, 4, 721, 1440]` |

Each Earth-specific block follows the released ONNX order: 3-D window attention with a residual
`x = x + LayerNorm(attention(x))`, then a GELU MLP with hidden width `4 * dim` and
`x = x + LayerNorm(MLP(x))`. LayerNorm uses epsilon `1e-5`, and the MLP activation is exact GELU
(erf). Attention pads latitude by 5 (181 -> 186, 91 -> 96), divides the grid into windows of
`2 x 6 x 12 = 144` tokens with 30 longitude windows, and uses a learned bias table of shape
`[3312, window_types, heads]` per block sharing the intra-window coordinate pairs across query/key
pairs. Odd blocks roll the grid by half a window (`-1`, `-3`, `-6` along pressure level, latitude
and longitude) and mask query-key pairs from different regions with `-100` before softmax; the two
holdout halves at the longitude boundary merge because longitude is cyclic. The head dimension is 32
in every stage. The first block's 124 window types index 4 level bands and 31 latitude bands; the
384-channel stages use 4 level and 16 latitude bands (padded latitude 96 / window 6).

## Features

- **Inputs and outputs:** 5 upper-air variables at 13 pressure levels and 4 surface variables on the
  global 0.25° grid, 721 latitudes from 90° to -90° and 1,440 longitudes from 0° to 359.75°;
  geopotential `Z` is in m²/s², not geopotential height (multiply height by `9.80665`), and inputs
  are single-precision arrays. Outputs are the same fields at the target lead time in physical
  units. The 3 fixed static masks are inputs of the released graph.
- **Lead times and rollout:** four checkpoints predict 1, 3, 6 and 24 hours; hierarchical temporal
  aggregation composes them greedily to any medium-range horizon (evaluated to 7 days) with the
  fewest iterations. Each forecast is deterministic and has no ensemble spread; initial states come
  from ERA5 or ECMWF HRES, with a small accuracy drop for HRES (mainly T2M).
- **Resolution, size and speed:** fixed 0.25° grid and 13 pressure levels; 64,226,528 distinct
  parameters per model (40,379,904 in compressed bias tables and 23,846,624 in convolutions, linear
  layers and norms), 256.9M for the four-model system. One forward pass runs in about 1.4 s on one
  V100; the official ONNX files are about 1.1 GiB each because they store the bias tables expanded
  to `[1, window_types, heads, 144, 144]`: 252,813,312 values instead of the 40,379,904 distinct
  bias parameters, so 276,659,936 initializer values in all.
- **Checkpoints and licensing:** official Huawei Cloud repository provides ONNX checkpoints for all
  four lead times, inference scripts and a lite recipe. Trained weights are CC BY-NC-SA 4.0 and
  commercial use is forbidden; the code repository states the license for the weights and requires
  users to follow ECMWF's ERA5 data policy.

## Compute and data

- **Training data:** ERA5 reanalysis at 0.25°, hourly, 1979–2017 (39 years; about 60 TB) for
  training, 2019 for validation and 2018, 2020, 2021 for testing (1 January 2018 excluded because it
  overlaps training); 13 pressure levels, 5 upper-air and 4 surface variables and 3 static masks,
  normalized per variable and level with training statistics. The lite version uses 2007-2017 at 00
  UTC only (under 1 TB) and a coarser `2 x 8 x 8` first-stage patch embedding, with the cosine
  annealing schedule adjusted when the epochs are halved.
- **Training cost:** four independent models, each trained for 100 epochs with Adam (learning rate
  `5e-4` and the MAE loss with surface weight `0.25`, both from the official pseudocode), weight
  decay `3e-6`, DropPath rising linearly to `0.2` over the eight stages, batch size 192 across 192
  NVIDIA Tesla V100 GPUs (one example per GPU). Each model took 16 days (about 3,000 V100 GPU-days,
  192 x 16); the paper notes none had fully converged after 100 epochs.
- **Results:** Pangu-Weather beats operational IFS on all evaluated upper-air and surface variables
  and lead times up to 7 days, with a forecast-time gain of more than 12 hours for all variables and
  more than 24 hours for specific humidity. On the 2018/2020/2021 test years, 3-day/5-day RMSE for
  Z500 is 134.5 / 296.7 m²/s² (IFS: 152.8 / 333.7; FourCastNet: 462.5 at 5 days) and for T850 is
  1.14 / 1.79 K (IFS: 1.37 / 2.06); 3-day/5-day RMSE for T2M is 1.05 / 1.53 K (IFS: 1.34 / 1.75) and
  for U10 is 1.61 / 2.53 m/s (IFS: 1.94 / 2.90). Tropical-cyclone track forecasts and WeatherBench
  evaluation at 5.625° also improve over IFS and FourCastNet.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Pangu-Weather (reference, 1 h) | 2022 | 0.25°, 13 pressure levels, 3DEST with 2 + 6 + 6 + 2 blocks, 192/384 channels, 6/12 heads, `2 x 6 x 12` windows and Earth-specific bias; 64,226,528 distinct parameters | — |
| Pangu-Weather 3 h / 6 h / 24 h | 2022 | Same architecture and parameter count trained for 3-, 6- and 24-hour steps; greedy hierarchical temporal aggregation picks the smallest sequence of lead-time models for a requested horizon | — |
| Pangu-Weather lite | 2023 | 2007–2017 00 UTC data only (under 1 TB), `2 x 8 x 8` first-stage patch embedding, 50 or 100 epochs and one 24-hour model; 8 x 6 GPU-days (~1% of full compute), 5-day Z500 RMSE 338.2 (Lite1) / 357.5 (Lite2), outperforms IFS on T850, T2M and U10 at 00 UTC | — |
| FourCastNet | 2022 | Adaptive Fourier Neural Operator baseline at 0.25° with 6-hour steps and iterative autoregressive training; 2-D token mixing and no vertical 3-D attention; compared as the previous best AI model | [Fourier neural operator](fourier-neural-operator.md) |
| Aurora | 2024 | Microsoft Earth-system foundation model successor: 3-D Swin Transformer U-Net backbone (encoder 6 + 10 + 8 and decoder 8 + 10 + 6 layers over 3 stages) with 3-D Perceiver encoder/decoder over 3 latent pressure levels, 1.3B parameters and pretraining on more than 1M hours of heterogeneous data; fine-tuned for 0.25° weather (better than IFS HRES and GraphCast on over 91% of targets), 0.1° HRES, 0.4° air pollution, 0.25° ocean waves and tropical cyclones | — |

## Lineage

- **Predecessors:** [Swin Transformer](swin-transformer.md), whose shifted-window hierarchical
  attention and patch merging are extended to 3-D and made Earth-specific; the
  [Vision Transformer](vision-transformer.md) patch embedding and the Transformer architecture;
  FourCastNet (2022) and its AFNO backbone ([Fourier neural operator](fourier-neural-operator.md)),
  the first 0.25° data-driven weather model, which used 2-D tokens and 6-hour steps and motivated
  the 3-D design and temporal aggregation; ERA5 and the global weather benchmarks of the field.
- **Successors:** [GraphCast](graphcast.md) (DeepMind, December 2022), which took the lead a month
  later with a graph network on an icosahedral multi-mesh and used Pangu-Weather as its
  machine-learning baseline; Aurora (Microsoft, 2024), a general Earth-system foundation model that
  scales the 3-D Swin U-Net idea with a Perceiver encoder/decoder and multi-dataset pretraining;
  Pangu-Weather remains a common baseline in AI weather forecasting, and its weights are used
  through ECMWF's ai-models ecosystem and in operational comparison studies.

## Strengths and weaknesses

### Strengths

- High deterministic skill at 0.25° with 64M parameters per model: beats operational IFS on all
  evaluated variables and lead times up to 7 days, including more than 24 h forecast-time gain for
  specific humidity and improved Z500, T850, T2M and U10 RMSE.
- Fast inference (about 1.4 s per forecast on one V100) and a simple greedy lead-time composition;
  hierarchical temporal aggregation avoids backpropagation through rollout steps and reduces the
  number of model calls and accumulated error compared with fixed-step autoregression.
- The 3-D Earth-specific bias models height and latitude dependence without global attention or
  spherical graph construction; the compressed bias table keeps the distinct parameter count at
  64.2M and adds no attention FLOPs.
- Open ONNX checkpoints for all four lead times, a small CPU/GPU inference script and a lite
  training recipe make the model reproducible for research; ECMWF's ai-models toolkit supports it.

### Weaknesses

- Deterministic single-member forecasts do not represent uncertainty, blur fine-scale structure and
  under-disperse extremes; ensembles require perturbing initial states or a separate model.
- Four separate checkpoints (256.9M parameters total) must be selected and composed for each
  horizon; the fixed 24-hour step still accumulates error in long rollouts, and forecasts beyond 7
  days were not evaluated in the paper.
- Fixed 0.25° grid, 13 pressure levels and 4 surface variables with ERA5 normalization and fixed
  static masks; changing resolution, levels or variables requires retraining, and the released ONNX
  includes fixed `const_h` from static topography.
- Weights are CC BY-NC-SA 4.0 with commercial use explicitly forbidden; training needs about 60 TB
  of ERA5 and ~3,000 V100 GPU-days per model, and the full model still depends on ERA5 or HRES
  initial conditions.

## SiNND

```sinnd
import std.nn

layer EarthAttention(x: [N, Wb, types, 144, dim], mask = nothing;
                     dim: int, heads: int, types: int)
    -> (y: [N, Wb, types, 144, dim]) {
    """
    3-D window attention with the Earth-specific positional bias (Eq. 3): the bias
    table has one entry per window type, head and encoded pair of window positions.
    """
    let d = dim / heads
    let win = 144
    param bias: [3312, types, heads]
    let index = for i in 0:144 {
        let zi = i ÷ 72
        let hi = (i % 72) ÷ 12
        let wi = i % 12
        let row = for j in 0:144 {
            let zj = j ÷ 72
            let hj = (j % 72) ÷ 12
            let wj = j % 12
            yield (zi + 2 * zj) * 828 + (hi + 6 * hj) * 23 + wi - wj + 11
        }
        yield row
    }
    qkv = Rearrange(Linear(x, out=3 * dim), [N, Wb, types, win, (K, heads, d)],
                    [K, N, Wb, types, heads, win, d])
    b = Gather(bias, const(index))
    b = Rearrange(b, [S, T, types, heads], [types, heads, S, T])
    b = Unsqueeze(Unsqueeze(b, axis=0), axis=1)
    scores = (qkv[0] / sqrt(d)) * qkv[1]' .+ b
    if !isnothing(mask) {
        scores = scores .+ Unsqueeze(Unsqueeze(Unsqueeze(mask, axis=0), axis=1), axis=3)
    }
    a = Softmax(scores) * qkv[2]
    y = Linear(Rearrange(a, [N, Wb, types, heads, win, d],
                         [N, Wb, types, win, (heads, d)]), out=dim)
}

layer EarthBlock(x: [N, Z, H, W, dim]; dim: int, heads: int, types: int,
                 roll: bool = false)
    -> (y: [N, Z, H, W, dim]) {
    """
    One Earth-specific Transformer block: 3-D window attention with the
    Earth-specific bias, then the MLP, both with post-normalization residuals
    (Eq. 2). Odd blocks roll the padded grid by half a window and mask the
    split windows.
    """
    let wz = 2
    let wh = 6
    let ww = 12
    let Zb = Z / wz
    let Hp = H + 5
    let Hb = Hp / wh
    let Wb = W / ww
    assert H % wh == 1, "the padded latitude must be divisible by the window height"
    assert types == Zb * Hb, "`types` must equal the number of window types"
    shortcut = x
    xp = Pad(x; pads=(0, 0, 0, 0, 0, 0, 0, 5, 0, 0))
    if roll {
        xr = Concat(xp[:, 1:end], xp[:, 0:1], axis=1)
        xr = Concat(xr[:, :, 3:end], xr[:, :, 0:3], axis=2)
        xr = Concat(xr[:, :, :, 6:end], xr[:, :, :, 0:6], axis=3)
        let zids = for i in 0:Z {
            yield ifelse(i < Z - wz, 0, ifelse(i < Z - wz / 2, 1, 2))
        }
        let hids = for i in 0:Hp {
            yield ifelse(i < Hp - wh, 0, ifelse(i < Hp - wh / 2, 1, 2))
        }
        region = Unsqueeze(const(zids), axis=1) * 3 .+ Unsqueeze(const(hids), axis=0)
        region = Rearrange(region, [(Zb, wz), (Hb, wh)], [(Zb, Hb), wz, wh])
        region = Expand(Unsqueeze(region, axis=3), [types, wz, wh, ww])
        region = Rearrange(region, [types, wz, wh, ww], [types, (wz, wh, ww)])
        mask = Where(Equal(Unsqueeze(region, axis=2), Unsqueeze(region, axis=1)),
                     0.0, -100.0)
        windows = Rearrange(xr, [N, (Zb, wz), (Hb, wh), (Wb, ww), dim],
                            [N, Wb, (Zb, Hb), (wz, wh, ww), dim])
        a = EarthAttention(windows, mask; dim, heads, types)
    } else {
        windows = Rearrange(xp, [N, (Zb, wz), (Hb, wh), (Wb, ww), dim],
                            [N, Wb, (Zb, Hb), (wz, wh, ww), dim])
        a = EarthAttention(windows; dim, heads, types)
    }
    a = Rearrange(a, [N, Wb, (Zb, Hb), (wz, wh, ww), dim],
                  [N, (Zb, wz), (Hb, wh), (Wb, ww), dim])
    if roll {
        a = Concat(a[:, -1:end], a[:, 0:-1], axis=1)
        a = Concat(a[:, :, -3:end], a[:, :, 0:-3], axis=2)
        a = Concat(a[:, :, :, -6:end], a[:, :, :, 0:-6], axis=3)
    }
    a = a[:, :, 0:-5, :, :]
    x = shortcut + LayerNorm(a)
    y = x + LayerNorm(MLP(x, hidden=4 * dim))
}

layer EarthStage(x: [N, Z, H, W, dim]; depth: int, dim: int, heads: int, types: int)
    -> (y: [N, Z, H, W, dim]) {
    """A stack of `depth` Earth-specific blocks, shifting every second block."""
    for i in 0:depth {
        x = EarthBlock(x; dim, heads, types, roll=(i % 2 == 1))
    }
    y = x
}

layer PatchStem(upper: [N, 6, 13, 721, 1440], surface: [N, 7, 721, 1440];
                dim: int = 192) -> (y: [N, 8, 181, 360, dim]) {
    """Patchify the padded upper-air and surface fields and project each patch."""
    upper = Pad(upper; pads=(0, 0, 0, 0, 0, 0, 0, 1, 3, 0))
    surface = Pad(surface; pads=(0, 0, 0, 0, 0, 0, 3, 0))
    upper = Conv(upper, out=dim, kernel=(2, 4, 4), stride=(2, 4, 4))
    surface = Conv(surface, out=dim, kernel=(4, 4), stride=(4, 4))
    x = Concat(Unsqueeze(surface, axis=2), upper, axis=2)
    y = Rearrange(x, [N, C, Z, H, W], [N, Z, H, W, C])
}

layer DownSample(x: [N, 8, 181, 360, 192]) -> (y: [N, 8, 91, 180, 384]) {
    """Merge 2x2 patches of every level and project 768 -> 384."""
    let dh = 2
    let dw = 2
    x = Pad(x; pads=(0, 0, 0, 0, 0, 0, 0, 1, 0, 0))
    x = Rearrange(x, [N, Z, (Hh, dh), (Ww, dw), C], [N, (Z, Hh, Ww), (dh, dw, C)])
    x = Linear(LayerNorm(x), out=2 * 192, use_bias=false)
    y = Rearrange(x, [N, (Z, Hh, Ww), D], [N, Z, Hh, Ww, D])
}

layer UpSample(x: [N, 8, 91, 180, 384]) -> (y: [N, 8, 181, 360, 192]) {
    """Expand every token to a 2x2 patch, crop latitude, normalize and project 192 -> 192."""
    let dh = 2
    let dw = 2
    x = Linear(x, out=768, use_bias=false)
    x = Rearrange(x, [N, Z, Hh, Ww, (dh, dw, C)], [N, Z, (Hh, dh), (Ww, dw), C])
    x = x[:, :, 0:181, :, :]
    y = Linear(LayerNorm(x), out=192, use_bias=false)
}

layer PatchRecovery(x: [N, 8, 181, 360, 384])
    -> (upper: [N, 5, 13, 721, 1440], surface: [N, 4, 721, 1440]) {
    """Unpatchify the upper-air and surface token streams back to the grid."""
    let Pz = 2
    let Ph = 4
    let Pw = 4
    let Vu = 5
    let Vs = 4
    s = x[:, 0, :, :, :]
    s = Rearrange(s, [N, H, W, C], [N, (H, W), C])
    s = Linear(s, out=Vs * Ph * Pw)
    s = Rearrange(s, [N, (H, W), (Vs, Ph, Pw)], [N, Vs, H, Ph, W, Pw])
    s = Rearrange(s, [N, Vs, H, Ph, W, Pw], [N, Vs, (H, Ph), (W, Pw)])
    surface = s[:, :, 0:721, :]
    u = x[:, 1:end, :, :, :]
    u = Rearrange(u, [N, Z7, H, W, C], [N, (Z7, H, W), C])
    u = Linear(u, out=Vu * Pz * Ph * Pw)
    u = Rearrange(u, [N, (Z7, H, W), (Vu, Pz, Ph, Pw)],
                  [N, Vu, Z7, Pz, H, Ph, W, Pw])
    u = Rearrange(u, [N, Vu, Z7, Pz, H, Ph, W, Pw],
                  [N, Vu, (Z7, Pz), (H, Ph), (W, Pw)])
    upper = u[:, :, 0:13, 0:721, :]
}

model PanguWeather(upper: [N, 5, 13, 721, 1440], surface: [N, 4, 721, 1440],
                   static: [3, 721, 1440])
    -> (upper_out: [N, 5, 13, 721, 1440], surface_out: [N, 4, 721, 1440]) {
    """
    Pangu-Weather single 3DEST model at 0.25 degrees: upper-air fields Z, Q, T, U, V
    at 13 pressure levels (1000..50 hPa), surface fields MSLP, U10, V10, T2M, and the
    three fixed normalized constant masks (topography, land-sea mask, soil type).
    Inputs and outputs are in physical units; normalization and its inverse are inside.
    """
    upper_mean = const((
        (737.14124, 7010.652, 13779.719, 28888.28, 40613.367, 54132.938, 70076.44, 89246.13, 100862.39, 115558.266, 133116.12, 157736.69, 200256.84),
        (0.0070133596, 0.0060178763, 0.004562867, 0.0024278432, 0.0015402562, 0.0008515993, 0.0003852235, 0.00012706264, 5.7638295e-05, 1.9377729e-05, 5.2364235e-06, 2.626976e-06, 2.6768835e-06),
        (281.47382, 277.22357, 274.66406, 267.6943, 260.32483, 253.47238, 241.80777, 228.28392, 222.50856, 218.53505, 213.75784, 208.1075, 212.16068),
        (-0.033002265, 0.61667615, 1.4166641, 3.3408191, 4.808324, 6.554375, 8.805898, 11.7850485, 13.327053, 14.189686, 13.523402, 10.265531, 5.6455164),
        (0.18656012, 0.20512187, 0.14266253, 0.021518903, -0.0271271, -0.02384314, -0.017686332, -0.022883456, -0.029745013, -0.045016967, -0.036933195, 0.014141205, 0.0042431746)
    ))
    upper_std = const((
        (1072.2588, 1229.2328, 1471.2686, 2138.3645, 2698.8694, 3357.0735, 4156.842, 5099.9595, 5553.761, 5832.267, 5832.714, 5523.641, 5961.2007),
        (0.00591504, 0.0050723064, 0.0041128616, 0.0025488604, 0.0017691946, 0.0010788838, 0.0005076611, 0.00016836928, 7.4438154e-05, 2.2667666e-05, 3.794387e-06, 5.7997573e-07, 3.7318281e-07),
        (17.178993, 16.123508, 15.629847, 14.818018, 13.461638, 13.09006, 12.7062235, 10.742118, 8.544547, 7.220727, 8.949627, 12.538908, 10.291498),
        (6.1387267, 7.9362583, 8.183397, 9.164018, 10.329165, 11.978776, 14.336835, 17.113083, 17.961666, 17.672134, 16.040451, 13.522721, 15.284616),
        (5.304545, 6.466178, 6.2601175, 6.8662934, 7.798172, 9.17533, 11.221743, 13.331173, 13.371083, 11.872399, 9.565281, 7.4740696, 7.0540032)
    ))
    surface_mean = const((100957.83, -0.05055757, 0.18899263, 278.44345))
    surface_std = const((1320.9279, 5.4929, 4.712085, 21.501575))
    height_alpha = const((7.78662256, 6.7922645, 5.67488124, 3.90451407, 3.09361929, 2.48706928, 2.00856201, 1.63712563, 1.50335495, 1.43156586, 1.43145619, 1.51155258, 1.40060283))
    height_beta = const((2.78536533, -2.67392664, -6.83488071, -11.7681085, -13.6685361, -15.0158059, -15.962278, -16.7692233, -17.4906002, -19.1751322, -22.1839018, -27.8824981, -32.9687057))
    upper = (upper .- Reshape(upper_mean, [1, 5, 13, 1, 1])) ./
        Reshape(upper_std, [1, 5, 13, 1, 1])
    surface = (surface .- Reshape(surface_mean, [1, 4, 1, 1])) ./
        Reshape(surface_std, [1, 4, 1, 1])
    # The released ONNX appends a fixed 13-level height field const_h to the upper-air
    # channels; it is an affine function of the static topography channel to float32
    # precision, one scale and offset per pressure level.
    h = Reshape(height_alpha, [13, 1, 1]) .* static[0] .+ Reshape(height_beta, [13, 1, 1])
    h = Expand(Unsqueeze(Unsqueeze(h, axis=0), axis=1), [N, 1, 13, 721, 1440])
    upper = Concat(upper, h, axis=1)
    masks = Expand(Unsqueeze(static, axis=0), [N, 3, 721, 1440])
    surface = Concat(surface, masks, axis=1)
    x = PatchStem(upper, surface; dim=192)
    x = EarthStage(x; depth=2, dim=192, heads=6, types=124)
    skip = x
    x = DownSample(x)
    x = EarthStage(x; depth=6, dim=384, heads=12, types=64)
    x = EarthStage(x; depth=6, dim=384, heads=12, types=64)
    x = UpSample(x)
    x = EarthStage(x; depth=2, dim=192, heads=6, types=124)
    x = Concat(skip, x, axis=-1)
    (upper_out, surface_out) = PatchRecovery(x)
    upper_out = upper_out .* Reshape(upper_std, [1, 5, 13, 1, 1]) .+
        Reshape(upper_mean, [1, 5, 13, 1, 1])
    surface_out = surface_out .* Reshape(surface_std, [1, 4, 1, 1]) .+
        Reshape(surface_mean, [1, 4, 1, 1])
}
```

- **Fidelity:** faithful to the released 1-hour ONNX checkpoint (`pangu_weather_1.onnx`), which
  holds one 3DEST model with 64,226,528 distinct parameters; the 3 h, 6 h and 24 h checkpoints share
  the architecture and differ only in weights. The block includes the ERA5 normalization and output
  de-normalization with the statistics of the release, the 13-level `const_h` height channel derived
  from the static topography input (affine per level, largest deviation from the stored field
  `3.8e-6`), and the three fixed static masks as a graph input instead of a constant; the masks
  themselves, the four-model hierarchical temporal aggregation, DropPath and the training loop stay
  outside. Inputs and outputs are in physical units, with a batch axis the release does not have,
  and the pressure levels in the order of the released input, 1000 to 50 hPa (the release applies
  its statistics to the reversed axis and reverses the result again, so its internal order is the
  same). The block keeps the Earth-specific bias as the distinct `[3312, window_types, heads]` table
  per block that the index of the official pseudocode reads, while the release stores it expanded;
  masked query-key pairs get `-100` as in the release.
- **Std ops:** `Conv`, `Linear`, `LayerNorm`, `MLP` (one hidden layer, exact GELU), `Softmax`,
  `Gather`, `Rearrange`, `Reshape`, `Pad`, `Concat`, `Unsqueeze`, `Expand`, `Where`, `Equal`,
  `const`, `sqrt`.
- **Local layers:** `EarthAttention` (window attention and Earth-specific bias), `EarthBlock`
  (shifted-window attention and post-norm MLP residuals), `EarthStage` (stack of blocks),
  `PatchStem` (3-D and 2-D patch convolution), `DownSample` (patch merge), `UpSample` (patch split)
  and `PatchRecovery` (unpatchify upper-air and surface outputs).
- **ONNX:** exports with `sinnd-onnx` at the default opset 23 / IR 11: 223 initializers (as many as
  the release has), 1,132 nodes and 64,226,528 parameters in about 260 MB, against the release's
  1.10 GiB. Inputs `upper [N, 5, 13, 721, 1440]`, `surface [N, 4, 721, 1440]` and
  `static [3, 721, 1440]`, outputs `upper_out` and `surface_out` of the same weather shapes. Main
  ops: `Slice` 166, `Reshape` 141, `Add` 133, `Transpose` 109, `MatMul` 101, `Unsqueeze` 100,
  `Constant` 95, `Concat` 75, `Squeeze` 50, `LayerNormalization` 34, `Pad` 19, `Div` 18, `Gather`
  17, `Softmax` 16, `Gelu` 16, `Mul` 11, `Expand` 10, `Equal` 8, `Where` 8, `Sub` 2, `Conv` 2,
  `Shape` 1. `onnx.checker` accepts the export and onnxruntime runs it.
- **Numeric check:** all 223 tensors of the released 1-hour ONNX (mirror
  `justinchuby/pangu-weather-1h-onnx-catalogue`, SHA-256 of the upstream file) map one to one onto
  the export's initializers with equal shapes, and the 252,813,312 expanded bias values collapse
  onto the 40,379,904 distinct ones without a single disagreement, which confirms the index formula.
  Filled with them and run on a synthetic physical state drawn from the ERA5 statistics, the export
  agrees with the release: upper-air maximum absolute difference `1.56e-2`, mean `7.13e-5`, 99th
  percentile `9.77e-4` on fields whose mean magnitude is `1.6e4`; surface maximum `7.81e-3`, mean
  `6.50e-5`, 99th percentile `3.05e-5` on `2.5e4`. The two maxima are single float32 steps at those
  magnitudes, so the difference is the order of the operations and the affine `const_h`. Both
  sessions need the onnxruntime memory arena and memory pattern turned off, otherwise the release
  exhausts the machine's memory.

## References

- **Paper:** Kaifeng Bi, Lingxi Xie, Hengheng Zhang, Xin Chen, Xiaotao Gu, Qi Tian, "Pangu-Weather:
  A 3D High-Resolution Model for Fast and Accurate Global Weather Forecast", arXiv:2211.02556
  (2022), <https://arxiv.org/abs/2211.02556>; peer-reviewed version "Accurate medium-range global
  weather forecasting with 3D neural networks", Nature 619, 533–538 (2023),
  <https://doi.org/10.1038/s41586-023-06185-3>
- **Code and weights:** Huawei Cloud Pangu-Weather, <https://github.com/198808xc/Pangu-Weather>;
  ONNX checkpoints for 1, 3, 6 and 24 hours distributed from the repository's Google Drive and Baidu
  links; Hugging Face mirror of the 1-hour ONNX model,
  <https://huggingface.co/justinchuby/pangu-weather-1h-onnx-catalogue>
- **Reference implementation:** ECMWF `ai-models` plugin,
  <https://github.com/ecmwf-lab/ai-models-panguweather>
- **Further reading:** Cristian Bodnar, Wessel P. Bruinsma, Ana Lucic, Megan Stanley, Anna Vaughan,
  et al., "A foundation model for the Earth system", Nature 641, 1180-1187 (2025),
  <https://doi.org/10.1038/s41586-025-09005-y>; preprint arXiv:2405.13063 (2024-05-20, as "Aurora: A
  Foundation Model of the Atmosphere"), <https://arxiv.org/abs/2405.13063>, code
  <https://github.com/microsoft/aurora>; Jaideep Pathak et al., "FourCastNet: A Global Data-driven
  High-resolution Weather Model using Adaptive Fourier Neural Operators", arXiv:2202.11214 (2022),
  <https://arxiv.org/abs/2202.11214>; ECMWF technical report "The rise of data-driven weather
  forecasting" (2023), <https://arxiv.org/abs/2307.10128>
