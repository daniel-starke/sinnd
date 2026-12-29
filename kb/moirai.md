---
name: Moirai
aliases: [Moirai-1.0-R, Moirai-1.1-R, Moirai-MoE, Moirai 2.0]
authors: [Gerald Woo, Chenghao Liu, Akshat Kumar, Caiming Xiong, Silvio Savarese, et al.]
organization: [Salesforce AI Research, Singapore Management University]
published: 2024-02-04
venue: ICML 2024
field: time-series
tags: [forecasting, probabilistic, multivariate, foundation-model, zero-shot, transformer, encoder-only, masked-modeling, patches, mixture-distribution, mixture-of-experts, quantiles, rope, swiglu]
parameters:
  Moirai Small: 13.8M
  Moirai Base: 91.4M
  Moirai Large: 311M
  Moirai-MoE Small: 117M / 11M
  Moirai-MoE Base: 935M / 86M
  Moirai 2.0 Small: 11.4M
license: Apache-2.0 (code), CC-BY-NC-4.0 (weights)
sinnd: faithful
---

# Moirai

Moirai is a pre-trained forecaster for any number of variables and any rhythm. It puts the patches
of all variables in one row, hides those of the future and lets a Transformer encoder fill them with
distributions. Two successors change much of this: Moirai-MoE uses experts, and Moirai 2.0 is a
small decoder with quantiles.

## Purpose and applications

One model for all series must cope with rhythms from seconds to years, with one or many variables,
and with values of every kind: counts, prices, temperatures. Earlier models were trained for one
data set with a fixed number of variables. The authors look for a design without such limits and
publish a large collection of data for it.

It forecasts series without training on them, alone or together with related ones, and serves as a
point of comparison for nearly all later pre-trained models. The weights may be used for research
only.

## Key innovations

- **Any number of variables**: all patches stand in one row. Rotary positions tell the time, and two
  learned numbers per head tell whether two patches belong to the same variable. No variable has a
  number of its own, so their order does not matter.
- **Patches of several sizes**: 8 to 128 steps, with weights of their own for input and output.
  Coarse rhythms use short patches.
- **Mixture of four distributions**: Student's t for most values, a very narrow normal one for
  constant stretches, a negative binomial one for counts and a log-normal one for skewed values.
- **LOTSA**: 27.65 billion time steps from nine fields.
- **Router without weights** (Moirai-MoE): the state of each patch is compared with stored centers
  of clusters.

## Architecture

Reference variant: Moirai Base, 7 variables, 512 steps back, 96 ahead, patches of 64.

| Stage | Operation | Output shape |
|---|---|---|
| Input | variables; which steps are known | `[N, 7, 512]` twice |
| Patches | scaled by mean and deviation of the known steps, 8 pieces of 64 | `[N, 7, 8, 64]` |
| Embedding | linear layer of this patch size; a learned vector for the 2 future patches | `[N, 70, 768]` |
| Encoder, 12 blocks | RMSNorm, attention with 12 heads over all 70 patches; RMSNorm, SwiGLU with 2,048 units | `[N, 70, 768]` |
| Output | RMSNorm, linear layers of this patch size: 4 shares and 8 parameters per step | `[N, 7, 96, 12]` |

- **Attention**: queries and keys get an RMSNorm; rotary positions act on half of each head.
- **An accident in the shares**: the released program cuts the weights for the four shares at the
  wrong places. For patches of 8, 16 and 32 steps only the share of Student's t looks at the input,
  for 64 also that of the normal distribution. The others have a fixed number before the softmax.
  The models were trained like this, so the block does the same.
- **Forecasts**: the program draws 100 values per step and takes the median. `mean` in the block is
  the exact mean of the mixture.
- **Moirai-MoE** (`MoiraiMoE`): only patches of 16 and a causal mask, so it forecasts patch by
  patch. Each patch takes 2 of 32 experts. The paper calls the distance to the centers the score,
  and the program takes the largest: the two *farthest* centers win.
- **Moirai 2.0** (`Moirai2`): patches of 16, a mark for each known step, 9 quantiles for the next 64
  steps. For longer horizons the series goes on once with each quantile, and the 81 forecasts are
  reduced to 9.

## Features

- **Input:** any number of variables of equal rhythm, with gaps. Known covariates are further
  variables with known future; the block leaves them out.
- **Length:** the row may have any length, trained with up to 512 patches. More variables leave less
  room for the past.
- **Output:** distributions (1.0, 1.1, MoE) or quantiles (2.0).
- **Patch size:** chosen by the user, or by the error on the last known stretch.
- **Checkpoints:** Small, Base, Large of 1.0 and 1.1; Small and Base of MoE; Small of 2.0.

## Compute and data

- **Data:** LOTSA; for 2.0 a new collection with 36 million series and 295 billion values.
- **Training:** Small 100,000 steps, Base and Large 1 million, 256 rows per step, AdamW, A100 GPUs.
  MoE Small 50,000 and Base 250,000 steps on 16 GPUs.
- **ETTh1 without training, mean of four horizons:** Small 0.400, Base 0.434, Large 0.510; larger is
  not better there. ETTm2: 0.300, 0.272, 0.276.
- **Parts of the model** (Small, Monash collection, 0.655): one patch size 1.156, learned vectors
  for variables 0.904, without LOTSA 0.809, only Student's t 0.740.
- **Moirai-MoE:** Small has a 17 % lower error on Monash than Moirai Small, on ten unseen sets 3 to
  14 % less CRPS than all sizes of Moirai.
- **Moirai 2.0 on GIFT-Eval:** scaled error 0.728, CRPS 0.516; Moirai 1.0 Small, trained on its
  data, 0.946 and 0.65. Sizes with 87 and 305 million weights are worse than the small one.
- **Our run on ETTh1,** 96 steps ahead, each variable alone: 1.0 Small with 5,000 steps back 0.387
  and 0.403 with the median of 100 draws, 0.379 and 0.403 with the exact mean (paper 0.375 and
  0.402); 1.1 Base 0.382 and 0.399; 2.0 Small with 2,880 steps back 0.376 and 0.378 on every fourth
  window.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Moirai 1.1 | 2024 | trained again, about 20 % less error on yearly and quarterly data | — |
| Moirai-MoE | 2024 | one patch size, decoder, 32 experts; `MoiraiMoE` | — |
| Moirai 2.0 | 2025 | small decoder with quantiles, variables no longer trained together; `Moirai2` | — |

## Lineage

- **Predecessors:** [PatchTST](patchtst.md) for patches, [MAE](mae.md) and [BERT](bert.md) for
  hidden pieces, [LLaMA](llama.md) for norm, positions and SwiGLU, [DeepAR](deepar.md) for
  distributions as output.
- **Compared with:** [TFT](temporal-fusion-transformer.md), [TiDE](tide.md),
  [PatchTST](patchtst.md), [iTransformer](itransformer.md), [TimesNet](timesnet.md),
  [Crossformer](crossformer.md), [DLinear](dlinear.md), [FEDformer](fedformer.md).
- **Relatives:** [Chronos](chronos.md), [TimesFM](timesfm.md), [Lag-Llama](lag-llama.md),
  [MOMENT](moment.md), [Timer](timer.md), [Time-MoE](time-moe.md) with experts, [Toto](toto.md) for
  many variables.

## Strengths and weaknesses

### Strengths

- Several variables and gaps, with a distribution for each step.
- The whole horizon in one run (1.0 and 1.1).
- Moirai 2.0 is accurate with only 11 million weights.
- The training data and code are open.

### Weaknesses

- The weights must not be used commercially.
- The cost grows with the square of the number of variables.
- Distributions belong to single steps; paths over time have no connection.
- Results depend on the patch size and the length of the past, which the paper tuned for each data
  set.
- The authors gave up the training on several variables in 2.0, since it helped little.

## SiNND

```sinnd
import std.nn

layer Patches(x: [N, V, L], known: [N, V, L]; patch: int)
    -> (tokens: [N, V, (L + patch - 1) ÷ patch, patch], real: [N, V, (L + patch - 1) ÷ patch, patch], center: [N, V, 1],
        spread: [N, V, 1]) {
    """
    Each variable scaled by the mean and deviation of its known steps and cut into pieces of `patch` steps. Zeros in front fill
    up the first piece before the scaling.
    """
    let T = (L + patch - 1) ÷ patch
    count = Sum(known; axes=2, keepdims=true)
    center = Sum(x .* known; axes=2, keepdims=true) ./ Where(count .== 0.0, 1.0, count)
    square = Sum((x .- center).^2 .* known; axes=2, keepdims=true)
    spread = sqrt(square ./ Where(count .== 1.0, 1.0, count - 1.0) + 1e-5)
    (values, real) = for part in (x, known) {
        yield Reshape(Pad(part; pads=(0, 0, T * patch - L, 0, 0, 0)), [N, V, T, patch])
    }
    tokens = (values .- Unsqueeze(center; axis=3)) ./ Unsqueeze(spread; axis=3)
}

layer Block(x: [N, M, D], cos_cache: [N, M, R], sin_cache: [N, M, R], same: [M, M], hide: [N, M, M]; heads: int, network: layer)
    -> (y: [N, M, D]) {
    """
    Attention over the patches of all variables (section 3.2.1). Rotary positions on half of each head tell the time, a learned
    number per head tells whether two patches belong to one variable.
    """
    param bias: [2, heads]
    let E = D / heads
    h = RMSNorm(x)
    (q, k) = for _ in 0:2 {
        part = RMSNorm(Rearrange(Linear(h; out=D, use_bias=false), [N, M, (heads, E)], [N, M, heads, E]))
        yield RotaryEmbedding(Rearrange(part, [N, M, heads, E], [N, M, (heads, E)]), cos_cache, sin_cache; heads,
                              interleaved=true, dim=E / 2)
    }
    v = Linear(h; out=D, use_bias=false)
    (other, own) = for i in 0:2 {
        yield Reshape(bias[i], [1, heads, 1, 1])
    }
    mask = Where(same .> 0.5, own, other) .+ Unsqueeze(hide; axis=1)
    x = x + Linear(ScaledDotProductAttention(q, k, v, mask; heads); out=D, use_bias=false)
    y = x + network(RMSNorm(x))
}

layer Transformer(x: [N, V, T, D], known: [N, V, T]; layers: int, heads: int, network: layer, causal: bool) -> (y: [N, V, T, D]) {
    """
    All patches in one row. Time starts with the first patch that has a known step. The patches before it only fill up the row
    and are hidden. With `causal` a patch sees no later ones.
    """
    begun = min(CumSum(Max(known; axes=1); axis=1), 1.0)
    time = max(CumSum(begun; axis=1) - 1.0, 0.0)
    (cos_cache, sin_cache) = RotaryCache(Reshape(Expand(Unsqueeze(time; axis=1), [N, V, T]), [N, V * T]); dim=D / heads / 2)
    row = Reshape(Expand(Unsqueeze(arange(V); axis=1), [V, T]), [V * T])
    same = Where(Unsqueeze(row; axis=1) .== Unsqueeze(row; axis=0), 1.0, 0.0)
    real = Reshape(Expand(Unsqueeze(begun; axis=1), [N, V, T]), [N, V * T])
    hide = Where(Unsqueeze(real; axis=2) .== Unsqueeze(real; axis=1), 0.0, -1e30)
    if causal {
        step = Reshape(Expand(arange(T), [V, T]), [V * T])
        hide = hide .+ Where(Unsqueeze(step; axis=0) .> Unsqueeze(step; axis=1), -1e30, 0.0)
    }
    h = Reshape(x, [N, V * T, D])
    for i in 0:layers {
        h = Block(h, cos_cache, sin_cache, same, hide; heads, network)
    }
    y = Reshape(RMSNorm(h), [N, V, T, D])
}

layer SizedLinear(h: [N, V, F, D]; out: int, sizes: int, level: int, widest: int, patch: int) -> (y: [N, V, F * patch, out]) {
    """
    `out` values for each step of a patch, with weights of its own for each patch size. Of the weights for `out` values and the
    `widest` patch the released model uses the first `out * patch` rows. The others count as 0, and only their biases remain.
    """
    param weight: [sizes, out * widest, D]
    param bias: [sizes, out * widest]
    row = Pad(h * weight[level, 0:out * patch]'; pads=(0, 0, 0, 0, 0, 0, 0, out * (widest - patch))) .+ bias[level]
    y = Rearrange(Rearrange(row, [N, V, F, (out, widest)], [N, V, F, widest, out])[:, :, :, 0:patch], [N, V, F, patch, out],
                  [N, V, (F, patch), out])
}

layer Mixture(h: [N, V, F, D], center: [N, V, 1], spread: [N, V, 1]; P: int, sizes: int, level: int, widest: int, patch: int)
    -> (mean: [N, V, P], share: [N, V, P, 4], student: [N, V, P, 3], normal: [N, V, P, 1], counts: [N, V, P, 2],
        positive: [N, V, P, 2]) {
    """
    Four distributions for each step and their shares (section 3.2.2): Student's t (freedom, center, spread), a normal one with
    spread 0.001 (center), a negative binomial one (number, log odds) and a log-normal one (center, spread). They hold for the
    scaled values, only `mean` is scaled back.
    """
    share = Softmax(SizedLinear(h; out=4, sizes, level, widest, patch)[:, :, 0:P]; axis=3)
    (freedom, middle, width, normal, number, odds, log_middle, log_width) = for _ in 0:8 {
        yield SizedLinear(h; out=1, sizes, level, widest, patch)[:, :, 0:P]
    }
    student = Concat(2.0 + Softplus(freedom), middle, max(Softplus(width), 1.1920929e-7), axis=3)
    counts = Concat(Softplus(number), odds, axis=3)
    positive = Concat(log_middle, max(Softplus(log_width), 1.1920929e-7), axis=3)
    means = Concat(middle, normal, Softplus(number) .* exp(odds), exp(log_middle + positive[:, :, :, 1:2].^2 / 2.0), axis=3)
    mean = Sum(share .* means; axes=3) .* spread .+ center
}

model Moirai(past: [N, V, C], known: [N, V, C];
             V: int = 7, C: int = 512, P: int = 96, level: int = 3, dim: int = 768, layers: int = 12, heads: int = 12,
             hidden: int = 2048)
    -> (mean: [N, V, P], share: [N, V, P, 4], student: [N, V, P, 3], normal: [N, V, P, 1], counts: [N, V, P, 2],
        positive: [N, V, P, 2]) {
    """
    Moirai 1.0 and 1.1 Base: distributions for `P` steps of all variables at once. `level` 0 to 4 chooses patches of 8, 16, 32,
    64 or 128 steps. `known` is 0 for gaps and in front of a short series.
    """
    let patch = 8 * 2^level
    let F = (P + patch - 1) ÷ patch
    param weight: [5, dim, 128]
    param bias: [5, dim]
    param masked: [dim]
    (tokens, real, center, spread) = Patches(past .* known, known; patch)
    h = Concat(tokens * weight[level, :, 0:patch]' .+ bias[level], Expand(masked, [N, V, F, dim]), axis=2)
    seen = Concat(Max(real; axes=3), ones([N, V, F]), axis=2)
    h = Transformer(h, seen; layers, heads, network=GatedMLP(; hidden), causal=false)
    (mean, share, student, normal, counts, positive) = Mixture(h[:, :, -F:end], center, spread; P, sizes=5, level, widest=128, patch)
}

layer Experts(x: [N, M, D]; experts: int, hidden: int) -> (y: [N, M, D]) {
    """
    Two of the `experts` networks for each patch. The router has no weights: it takes the two experts whose stored centers are
    farthest from the patch.
    """
    state centers: [experts, D]
    distance = sqrt(Sum((Unsqueeze(x; axis=2) .- centers).^2; axes=3))
    (far, chosen) = TopK(distance; k=2)
    share = Softmax(far)
    y = zeros_like(x)
    for i in 0:experts {
        y = y + Sum(Where(chosen .== i, share, 0.0); axes=2, keepdims=true) .* GatedMLP(x; hidden)
    }
}

model MoiraiMoE(past: [N, V, C], known: [N, V, C];
                V: int = 7, C: int = 512, dim: int = 384, layers: int = 6, heads: int = 6, hidden: int = 512, experts: int = 32)
    -> (mean: [N, V, 16], share: [N, V, 16, 4], student: [N, V, 16, 3], normal: [N, V, 16, 1], counts: [N, V, 16, 2],
        positive: [N, V, 16, 2]) {
    """
    Moirai-MoE Small: distributions for the next 16 steps. For a longer horizon draw a value for each step, append them to
    `past` and run the model again.
    """
    (tokens, real, center, spread) = Patches(past .* known, known; patch=16)
    h = Linear(SiLU(Linear(tokens; out=dim)); out=dim) + Linear(tokens; out=dim)
    h = Transformer(h, Max(real; axes=3); layers, heads, network=Experts(; experts, hidden), causal=true)
    (mean, share, student, normal, counts, positive) =
        Mixture(h[:, :, -1:end], center, spread; P=16, sizes=1, level=0, widest=16, patch=16)
}

layer ResidualBlock(x: [B..., I]; out: int, hidden: int) -> (y: [B..., out]) {
    """A network with one hidden layer next to a linear layer."""
    y = Linear(SiLU(Linear(x; out=hidden)); out) + Linear(x; out)
}

layer Quantiles(x: [N, V, L], known: [N, V, L]; dim: int, layers: int, heads: int, hidden: int, levels: int)
    -> (y: [N, V, 64, levels]) {
    """Quantiles of the next 64 steps from the state of the last patch."""
    (tokens, real, center, spread) = Patches(x, known; patch=16)
    h = ResidualBlock(Concat(tokens, real, axis=3); out=dim, hidden=dim)
    h = Transformer(h, Max(real; axes=3); layers, heads, network=GatedMLP(; hidden), causal=true)
    y = ResidualBlock(h[:, :, -1]; out=4 * levels * 16, hidden=dim)
    y = Rearrange(Reshape(y, [N, V, 4, levels, 16]), [N, V, K, levels, S], [N, V, (K, S), levels])
    y = y .* Unsqueeze(spread; axis=3) .+ Unsqueeze(center; axis=3)
}

model Moirai2(past: [N, V, C], known: [N, V, C];
              V: int = 7, C: int = 512, P: int = 96, dim: int = 384, layers: int = 6, heads: int = 6, hidden: int = 1024,
              levels: int = 9)
    -> (quantiles: [N, V, P, levels]) {
    """
    Moirai 2.0 Small: the quantiles 0.1 to 0.9 of `P` steps. Beyond 64 steps the series goes on once with each quantile, and
    the 81 forecasts are reduced to 9 again. `past` holds the mean of the earlier steps where a step is unknown.
    """
    let forecast = Quantiles(; dim, layers, heads, hidden, levels)
    part = forecast(past, known)
    all = part
    if P > 64 {
        (series, seen) = for x in (past, known) {
            yield Expand(Unsqueeze(x; axis=1), [N, levels, V, C])
        }
        for round in 1:(P + 63) ÷ 64 {
            series = Concat(series, Rearrange(part, [N, V, S, levels], [N, levels, V, S]), axis=3)
            seen = Concat(seen, ones([N, levels, V, 64]), axis=3)
            let L = C + 64 * round
            every = forecast(Reshape(series, [N * levels, V, L]), Reshape(seen, [N * levels, V, L]))
            every = Rearrange(Reshape(every, [N, levels, V, 64, levels]), [N, Q, V, S, levels], [N, V, S, (Q, levels)])
            (sorted, _) = TopK(every; k=levels^2, largest=false)
            picked = for q in 0:levels {
                let place = (levels^2 - 1) * (q + 1) / (levels + 1.0)
                let below = floor(place)
                yield (1.0 - place + below) * sorted[:, :, :, below] + (place - below) * sorted[:, :, :, below + 1]
            }
            part = Stack(picked..., axis=3)
            all = Concat(all, part, axis=2)
        }
    }
    quantiles = all[:, :, 0:P]
}
```

- **Fidelity:** faithful to the released programs and weights, checked with three variables, gaps
  and padding in front. Moirai 1.0 Small and 1.1 Base agree with our transcription within 1e-5 of
  the largest value for all five patch sizes, Moirai-MoE Small within 1e-6, Moirai 2.0 Small within
  3e-5 for 40 and 150 steps.
- **Draws:** left out, since ONNX has no operator for the counts of a negative binomial
  distribution. So `MoiraiMoE` gives one patch; for more the caller draws and runs it again.
- **Gaps:** a gap is 0 before the scaling, as in the program. Moirai 2.0 expects the mean of the
  steps before it.
- **Left out:** covariates, several series packed in one row, the choice of the patch size, the
  losses.
- **Std ops:** `Sum`, `Where`, `sqrt`, `Reshape`, `Pad`, `Unsqueeze`, `RMSNorm`, `Rearrange`,
  `Linear`, `RotaryEmbedding`, `ScaledDotProductAttention`, `min`, `CumSum`, `Max`, `max`,
  `RotaryCache`, `Expand`, `arange`, `Softmax`, `Concat`, `Softplus`, `exp`, `ones`, `GatedMLP`,
  `TopK`, `zeros_like`, `SiLU`, `Stack`.
- **Local layers:** `Patches`, `Block`, `Transformer`, `SizedLinear`, `Mixture`, `Experts`,
  `ResidualBlock` and `Quantiles`.
- **ONNX:** exports with `sinnd-onnx`: `Moirai` 663 nodes and 91,357,728 parameters, as in the
  released files; `MoiraiMoE` 2,622 nodes and 117,025,800 parameters next to 73,728 numbers of the
  centers; `Moirai2` 764 nodes for two rounds and 11,387,208 parameters.

## References

- **Paper:** Gerald Woo, Chenghao Liu, Akshat Kumar, Caiming Xiong, Silvio Savarese, Doyen Sahoo,
  "Unified Training of Universal Time Series Forecasting Transformers", ICML 2024,
  <https://arxiv.org/abs/2402.02592>
- **Code:** <https://github.com/SalesforceAIResearch/uni2ts>
- **Weights:** <https://huggingface.co/Salesforce/moirai-1.1-R-base>,
  <https://huggingface.co/Salesforce/moirai-moe-1.0-R-small>,
  <https://huggingface.co/Salesforce/moirai-2.0-R-small>
- **Further reading:** Xu Liu et al., "Moirai-MoE: Empowering Time Series Foundation Models with
  Sparse Mixture of Experts", 2024, <https://arxiv.org/abs/2410.10469>
- **Further reading:** Chenghao Liu et al., "Moirai 2.0: When Less Is More for Time Series
  Forecasting", 2025, <https://arxiv.org/abs/2511.11698>
