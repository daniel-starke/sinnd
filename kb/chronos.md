---
name: Chronos
aliases: [Chronos-T5, Chronos-Bolt, Chronos-2]
authors: [Abdul Fatir Ansari, Lorenzo Stella, Caner Turkmen, Xiyuan Zhang, Pedro Mercado, et al.]
organization: [AWS AI Labs, Amazon Supply Chain Optimization Technologies, UC San Diego, University of Freiburg, Rutgers University, UC Berkeley, New York University]
published: 2024-03-12
venue: TMLR 2024
field: time-series
tags: [forecasting, probabilistic, foundation-model, zero-shot, transformer, t5, encoder-decoder, quantization, patches, quantiles, covariates]
parameters:
  Chronos-T5 Tiny: 8.39M
  Chronos-T5 Small: 46.2M
  Chronos-T5 Base: 201M
  Chronos-T5 Large: 709M
  Chronos-Bolt Tiny: 8.65M
  Chronos-Bolt Base: 205M
  Chronos-2: 119M
license: Apache-2.0
sinnd: faithful
---

# Chronos

Chronos treats forecasting as a language. It rounds the values of a series to 4,093 levels, calls
each level a word and trains an ordinary language model (T5) to continue the text. Its successors
keep the idea of one pre-trained model for all series but drop the words: Chronos-Bolt reads patches
and writes quantiles, Chronos-2 also reads related series and covariates.

## Purpose and applications

Both a language model and a forecasting model continue a sequence. The authors ask how much a
language model must be changed to work on series, and answer: hardly at all. Only the step from
numbers to words and back is new.

The model forecasts unseen series at once and gives probabilities, not only a line. Amazon ships it
in AutoGluon and SageMaker. It is a standard point of comparison for pre-trained models.

## Key innovations

- **Values as words**: a series is divided by its mean absolute value and rounded to 4,093 evenly
  spaced levels from -15 to 15. Zero stays zero, which matters for sales. Classification then
  replaces regression, so the distribution may have any shape, also two peaks.
- **No change to the language model**: T5 in its known sizes with a vocabulary of 4,096 and the
  usual loss, trained from random weights. Weights from language did not help.
- **TSMixup**: new series as weighted sums of up to three real ones from different sets.
- **KernelSynth**: artificial series from Gaussian processes with random kernels. About 10% of them
  in the mix is best.
- **Group attention (Chronos-2)**: in turn with attention over time, series with the same group
  number look at each other. A group can hold several targets, covariates with or without known
  future, or simply similar series.

## Architecture

Reference variant: Chronos-T5 Base, 512 steps back, 64 steps ahead.

| Stage | Operation | Output shape |
|---|---|---|
| Input | values and which are known | `[N, 512]` twice |
| Words | mean absolute value as scale; number of the nearest level plus 3; 0 for a missing value; 1 behind the end | `[N, 513]`, `[N, 1]` |
| Encoder, 12 layers | T5: attention with 12 heads and learned biases for distances, ReLU network with 3,072 units | `[N, 513, 768]` |
| Decoder, 12 layers | starts from word 0; attention to earlier words and to the encoder | `[N · 20, 768]` per step |
| Choice | product with the embedding table; draw among the 50 most probable words, never the end | `[N, 20]` per step |
| Output | levels of the words times the scale | `[N, 20, 64]` |

Beyond 64 steps, the median of the paths is appended and the model starts again.

**Chronos-Bolt** has the same encoder and decoder, but:

- Values are scaled to mean 0 and deviation 1, and a token is a patch of 16 steps with its mask.
  2,048 steps are 128 tokens.
- The decoder runs once, on one start token. An output block writes 9 quantiles for all 64 steps, so
  nothing is drawn.
- For longer horizons the series goes on once with each of the 9 quantiles. The 81 forecasts are
  reduced to 9 again.

**Chronos-2** has only an encoder:

- After the scaling a logarithm-like curve (arcsinh) tames outliers.
- The patches of the future stand in the input, too. They are empty for targets and hold the values
  of covariates whose future is known.
- Rotary positions replace the biases for distances. Each token also holds its time, relative to the
  first step ahead.
- 21 quantiles from 0.01 to 0.99, for up to 1,024 steps at once.

## Features

- **Input:** Chronos and Chronos-Bolt one series, Chronos-2 groups of series. Gaps and short series
  are masked.
- **Context:** 512, 2,048 and 8,192 steps.
- **Output:** 20 random paths, 9 or 21 quantiles.
- **No calendar and no rhythm** has to be given.
- **Sizes:** Chronos-T5 also as Mini (20.5M), Bolt as Mini (21.2M) and Small (47.7M), Chronos-2 as
  Small (28M).
- **Fine-tuning** is part of the package for Chronos-2 and of AutoGluon.

## Compute and data

- **Data:** 28 open sets with 890,000 series and 84 billion values; from them 10 million mixed and 1
  million artificial series.
- **Training:** 200,000 steps with batches of 256 on 8 A100 GPUs: 18 hours or $588 for Base, 63
  hours or $2,066 for Large.
- **15 sets known from training:** quantile loss relative to the same season before: 0.564 for Large
  and 0.580 for Base; PatchTST, trained for each set, 0.601.
- **27 unseen sets:** 0.645 and 0.662; the Temporal Fusion Transformer, trained for each set, 0.639,
  Moirai Base 0.696, a mix of statistical models (SCUM) 0.728, Lag-Llama 1.097. Small rises to the
  top after 1,000 steps of fine-tuning.
- **Chronos-Bolt:** up to 250 times faster than Chronos of the same size with 5% less error, says
  the README.
- **Chronos-2:** wins 90.7% of the comparisons on fev-bench, TimesFM 2.5 75.9%, Chronos-Bolt 60.3%;
  300 series per second on an A10G.
- **Our run on ETTh1,** zero-shot, 512 steps back and 96 ahead, every eighth test window: squared
  and absolute error 0.392 and 0.384 for Bolt Base, 0.404 and 0.384 for Chronos-2 with each variable
  alone, 0.379 and 0.379 with all seven variables as a group. Chronos-T5 Base with the median of 20
  paths has 0.528 and 0.411 on 210 windows spread over the test months (the Time-MoE paper gives
  0.440 and 0.393 for all windows).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Chronos-GPT2 | 2024 | the same words with a GPT-2 of 90 million weights | — |
| Chronos-Bolt | 2024 | patches and quantiles (`ChronosBolt` in the block) | — |
| Chronos-2 | 2025 | groups of series, covariates (`Chronos2` in the block) | — |
| Chronos-3 | 2026 | five sizes from 25M to 1.5B, 32,768 steps, 103 quantiles, a text can steer the forecast | — |
| Lag-Llama | 2023 | values stay numbers, a parametric distribution | [Lag-Llama](lag-llama.md) |
| Moirai | 2024 | patches of several variables, a mixture of distributions | [Moirai](moirai.md) |

## Lineage

- **Predecessors:** [T5](t5.md); [WaveNet](wavenet.md) for classes in place of numbers;
  [DeepAR](deepar.md) for scaling and drawn paths; [PatchTST](patchtst.md) for the patches of Bolt;
  [Crossformer](crossformer.md) and other models with attention between variables for Chronos-2.
- **Compared with:** [Moirai](moirai.md), [Lag-Llama](lag-llama.md), [TimesFM](timesfm.md),
  [Toto](toto.md), [Sundial](sundial.md), [PatchTST](patchtst.md),
  [Temporal Fusion Transformer](temporal-fusion-transformer.md), [N-HiTS](n-beats.md) and
  statistical models.
- **Relatives:** [Time-LLM](time-llm.md) uses a language model that was trained on text.

## Strengths and weaknesses

### Strengths

- Accurate without training, over many fields.
- Distributions of any shape from the first version.
- Simple: a known architecture, open data, code and weights in many sizes.
- Chronos-Bolt runs fast on a CPU; Chronos-2 handles covariates in the same network.

### Weaknesses

- The first version is slow: 64 steps with 20 paths each.
- Values beyond 15 times the mean size are cut off, and rounding hides small changes on top of a
  large level.
- The loss does not know that neighboring words are neighboring values.
- Chronos and Chronos-Bolt forecast each series alone.
- Links between series and covariates were learned from artificial data only.

## SiNND

```sinnd
import std.nn

layer Attend(x: [N, L, D], k: [N, S, W], v: [N, S, W], bias; heads: int) -> (y: [N, L, D]) {
    """Attention of T5 to ready keys and values: no biases, and the scores are not divided by the root of the head width."""
    y = Linear(ScaledDotProductAttention(Linear(x; out=W, use_bias=false), k, v, bias; heads, scale=1.0); out=D, use_bias=false)
}

layer Project(x: [N, L, D]; width: int) -> (k: [N, L, width], v: [N, L, width]) {
    """Keys and values."""
    k = Linear(x; out=width, use_bias=false)
    v = Linear(x; out=width, use_bias=false)
}

layer FeedForward(x: [N, L, D]; hidden: int) -> (y: [N, L, D]) {
    """Two linear layers without biases and a ReLU."""
    y = x + Linear(ReLU(Linear(RMSNorm(x; eps=1e-6); out=hidden, use_bias=false)); out=D, use_bias=false)
}

layer Hide(known: [N, T]; rows: int) -> (bias: [N, 1, rows, T]) {
    """Hides tokens as keys. The number is finite, since an empty series has nothing else to look at."""
    bias = Expand(Reshape(Where(known .> 0.5, 0.0, -1e30), [N, 1, 1, T]), [N, 1, rows, T])
}

layer Encoder(x: [N, T, D], known: [N, T]; layers: int, heads: int, head_dim: int, hidden: int)
    -> (keys: [layers, N, T, heads * head_dim], values: [layers, N, T, heads * head_dim]) {
    """The encoder of T5, and the keys and values that each layer of the decoder takes from its result."""
    bias = RelativePositionBias(; heads, rows=T)() .+ Hide(known; rows=T)
    for l in 0:layers {
        h = RMSNorm(x; eps=1e-6)
        (k, v) = Project(h; width=heads * head_dim)
        x = FeedForward(x + Attend(h, k, v, bias; heads); hidden)
    }
    x = RMSNorm(x; eps=1e-6)
    (ks, vs) = for l in 0:layers {
        (k, v) = Project(x; width=heads * head_dim)
        yield (k, v)
    }
    keys = Stack(ks..., axis=0)
    values = Stack(vs..., axis=0)
}

layer DecoderStep(x: [N, S, D], old_keys: [layers, N * S, A, W], old_values: [layers, N * S, A, W], keys: [layers, N, T, W],
                  values: [layers, N, T, W], hide: [N, 1, S, T], at: []; heads: int, hidden: int)
    -> (y: [N, S, D], next_keys: [layers, N * S, A, W], next_values: [layers, N * S, A, W]) {
    """One token of each of `S` sequences through the decoder of T5. The keys and values of the tokens before are kept."""
    bias = RelativePositionBias(; heads, rows=A, bidirectional=false)() .+ CausalMask(rows=A)
    bias = Reshape(Gather(bias, at; axis=1), [1, heads, 1, A])
    here = Reshape(arange(A) .== at, [A, 1])
    (ks, vs) = for l in 0:layers {
        h = Reshape(RMSNorm(x; eps=1e-6), [N * S, 1, D])
        (k, v) = Project(h; width=W)
        k = Where(here, k, old_keys[l])
        v = Where(here, v, old_values[l])
        x = x + Reshape(Attend(h, k, v, bias; heads), [N, S, D])
        x = x + Attend(RMSNorm(x; eps=1e-6), keys[l], values[l], hide; heads)
        x = FeedForward(x; hidden)
        yield (k, v)
    }
    y = RMSNorm(x; eps=1e-6)
    next_keys = Stack(ks..., axis=0)
    next_values = Stack(vs..., axis=0)
}

layer Quantize(x: [N, C], known: [N, C]; bins: int, limit: float) -> (tokens: [N, C], scale: [N, 1]) {
    """
    Divides by the mean size of the known values and takes the number of the nearest of `bins` values from `-limit` to `limit`
    (section 3.1). The numbers start at 3; 0 stands for a missing value, 1 for the end.
    """
    size = Sum(abs(x) .* known; axes=1, keepdims=true) ./ max(Sum(known; axes=1, keepdims=true), 1.0)
    scale = Where(size .> 0.0, size, 1.0)
    number = floor((x ./ scale + limit) * ((bins - 1) / (2.0 * limit)) + 0.5)
    tokens = Where(known .> 0.5, min(max(number, 0.0), bins - 1.0) + 3.0, 0.0)
}

layer Paths(past: [N, C], known: [N, C]; ahead: int, samples: int, vocab: int, limit: float, dim: int, layers: int, heads: int,
            head_dim: int, hidden: int, top: int, temperature: float)
    -> (paths: [N, samples, ahead]) {
    """
    Draws `samples` futures token by token, each time among the `top` most probable tokens. The end token is not allowed. The
    output layer is the embedding table.
    """
    let W = heads * head_dim
    param words: [vocab, dim]
    (tokens, scale) = Quantize(past .* known, known; bins=vocab - 3, limit)
    source = Concat(Gather(words, tokens), Expand(words[1], [N, 1, dim]), axis=1)
    seen = Concat(known, ones([N, 1]), axis=1)
    (keys, values) = Encoder(source, seen; layers, heads, head_dim, hidden)
    hide = Hide(seen; rows=samples)
    k = zeros([layers, N * samples, ahead, W])
    v = k
    x = Expand(words[0], [N, samples, dim])
    drawn = scan at in arange(ahead) {
        (y, k, v) = DecoderStep(x, k, v, keys, values, hide, at; heads, hidden)
        logits = Where(arange(vocab) .== 1, -inf, y / sqrt(dim) * words')
        (best, order) = TopK(logits / temperature; k=top)
        noise = -log(-log(random_uniform_like(best, low=1.2e-38)))
        token = GatherElements(order, ArgMax(best + noise; axis=2, keepdims=true); axis=2)[:, :, 0]
        x = Gather(words, token)
        yield token
    }
    value = arange(vocab - 3, step=1.0) * (2.0 * limit / (vocab - 4)) .- limit
    paths = Gather(value, max(Rearrange(drawn, [ahead, N, samples], [N, samples, ahead]) - 3, 0)) .* Unsqueeze(scale; axis=2)
}

model Chronos(past: [N, C], known: [N, C];
              C: int = 512, P: int = 64, samples: int = 20, context: int = 512, ahead: int = 64, vocab: int = 4096,
              limit: float = 15.0, dim: int = 768, layers: int = 12, heads: int = 12, head_dim: int = 64, hidden: int = 3072,
              top: int = 50, temperature: float = 1.0)
    -> (paths: [N, samples, P]) {
    """
    Chronos-T5 Base. Draws possible futures of `P` steps, 64 at a time; behind each part the series goes on with the median of
    the paths. `known` is 0 for missing values and in front of a short series.
    """
    let draw = Paths(; ahead, samples, vocab, limit, dim, layers, heads, head_dim, hidden, top, temperature)
    series = past[:, -min(C, context):end]
    seen = known[:, -min(C, context):end]
    parts = for part in 0:(P + ahead - 1) ÷ ahead {
        let keep = min(C + (part + 1) * ahead, context)
        drawn = draw(series, seen)
        (sorted, _) = TopK(drawn; k=samples, axis=1, largest=false)
        series = Concat(series, sorted[:, (samples - 1) ÷ 2], axis=1)[:, -keep:end]
        seen = Concat(seen, ones([N, ahead]), axis=1)[:, -keep:end]
        yield drawn
    }
    paths = Concat(parts..., axis=2)[:, :, 0:P]
}

layer ResidualBlock(x: [B..., I]; out: int, hidden: int) -> (y: [B..., out]) {
    """One hidden layer with a linear shortcut around it."""
    y = Linear(ReLU(Linear(x; out=hidden)); out) + Linear(x; out)
}

layer Standard(x: [N, C], known: [N, C]) -> (y: [N, C], mean: [N, 1], deviation: [N, 1]) {
    """Known values with mean 0 and deviation 1; missing ones are 0."""
    count = max(Sum(known; axes=1, keepdims=true), 1.0)
    mean = Sum(x .* known; axes=1, keepdims=true) ./ count
    spread = sqrt(Sum(known .* (x .- mean).^2; axes=1, keepdims=true) ./ count)
    deviation = Where(Sum(known; axes=1, keepdims=true) .> 0.5, Where(spread .== 0.0, 1e-5, spread), 1.0)
    y = (x .- mean) ./ deviation .* known
}

layer Direct(past: [N, C], known: [N, C]; patch: int, ahead: int, levels: int, dim: int, layers: int, heads: int, head_dim: int,
             hidden: int)
    -> (y: [N, ahead, levels]) {
    """T5 with patches as input. The decoder runs once and gives all quantiles of the next `ahead` steps."""
    let T = C / patch
    param special: [2, dim]
    (x, mean, deviation) = Standard(past .* known, known)
    seen = Reshape(known, [N, T, patch])
    h = ResidualBlock(Concat(Reshape(x, [N, T, patch]), seen, axis=2); out=dim, hidden)
    some = Concat(Max(seen; axes=2), ones([N, 1]), axis=1)
    (keys, values) = Encoder(Concat(h, Expand(special[1], [N, 1, dim]), axis=1), some; layers, heads, head_dim, hidden)
    none = zeros([layers, N, 1, heads * head_dim])
    (y, _, _) = DecoderStep(Expand(special[0], [N, 1, dim]), none, none, keys, values, Hide(some; rows=1), arange(1)[0]; heads, hidden)
    y = Reshape(ResidualBlock(y; out=levels * ahead, hidden), [N, levels, ahead])' .* Unsqueeze(deviation; axis=2) .+ Unsqueeze(mean; axis=2)
}

model ChronosBolt(past: [N, C], known: [N, C];
                  C: int = 2048, P: int = 64, context: int = 2048, patch: int = 16, ahead: int = 64, levels: int = 9, dim: int = 768,
                  layers: int = 12, heads: int = 12, head_dim: int = 64, hidden: int = 3072)
    -> (quantiles: [N, P, levels]) {
    """
    Chronos-Bolt Base: the quantiles 0.1 to 0.9 of `P` steps. Beyond 64 steps, the series goes on once with each quantile, and
    the 81 forecasts are reduced to 9 again.
    """
    assert C % patch == 0, "`patch` must divide `C`"
    let forecast = Direct(; patch, ahead, levels, dim, layers, heads, head_dim, hidden)
    part = forecast(past[:, -min(C, context):end], known[:, -min(C, context):end])
    all = part
    if P > ahead {
        series = Expand(Unsqueeze(past[:, -min(C, context):end]; axis=1), [N, levels, min(C, context)])
        seen = Expand(Unsqueeze(known[:, -min(C, context):end]; axis=1), [N, levels, min(C, context)])
        for round in 1:(P + ahead - 1) ÷ ahead {
            let keep = min(C + round * ahead, context)
            series = Concat(series, part', axis=2)[:, :, -keep:end]
            seen = Concat(seen, ones([N, levels, ahead]), axis=2)[:, :, -keep:end]
            every = forecast(Reshape(series, [N * levels, keep]), Reshape(seen, [N * levels, keep]))
            every = Rearrange(Reshape(every, [N, levels, ahead, levels]), [N, Q, ahead, levels], [N, ahead, (Q, levels)])
            (sorted, _) = TopK(every; k=levels^2, largest=false)
            picked = for q in 0:levels {
                let place = (levels^2 - 1) * (q + 1) / (levels + 1.0)
                let below = floor(place)
                yield (1.0 - place + below) * sorted[:, :, below] + (place - below) * sorted[:, :, below + 1]
            }
            part = Stack(picked..., axis=2)
            all = Concat(all, part, axis=1)
        }
    }
    (quantiles, _) = TopK(all[:, 0:P]; k=levels, largest=false)
}

layer Arcsinh(x: [S...]) -> (y: [S...]) {
    """Almost `x` for small values, a logarithm for large ones."""
    y = sign(x) .* log(abs(x) + sqrt(x.^2 + 1.0))
}

layer Patches(x: [N, C], known: [N, C], start: []; patch: int, span: float) -> (tokens: [N, C / patch, 3patch], some: [N, C / patch]) {
    """For each patch the time, counted from the first step to forecast, the values and which of them are known."""
    time = Expand((arange(C, step=1.0) .+ start) / span, [N, C])
    parts = for part in (time, x, known) {
        yield Reshape(part, [N, C / patch, patch])
    }
    tokens = Concat(parts..., axis=2)
    some = Max(parts[2]; axes=2)
}

layer GroupBlock(x: [N, T, D], cos_cache: [1, T, R], sin_cache: [1, T, R], hide: [N, 1, T, T], apart: [T, 1, N, N]; heads: int,
                 head_dim: int, hidden: int)
    -> (y: [N, T, D]) {
    """Attention over the time of each series with rotary positions, then over the series of a group at each time."""
    let W = heads * head_dim
    h = RMSNorm(x; eps=1e-6)
    (cosine, sine) = for angle in (cos_cache, sin_cache) {
        yield Expand(angle, [N, T, R])
    }
    q = RotaryEmbedding(Linear(h; out=W, use_bias=false), cosine, sine; heads)
    k = RotaryEmbedding(Linear(h; out=W, use_bias=false), cosine, sine; heads)
    v = Linear(h; out=W, use_bias=false)
    x = x + Linear(ScaledDotProductAttention(q, k, v, hide; heads, scale=1.0); out=D, use_bias=false)
    across = Rearrange(RMSNorm(x; eps=1e-6), [N, T, D], [T, N, D])
    (k, v) = Project(across; width=W)
    x = x + Rearrange(Attend(across, k, v, apart; heads), [T, N, D], [N, T, D])
    y = FeedForward(x; hidden)
}

model Chronos2(past: [N, C], known: [N, C], future: [N, P], future_known: [N, P], @dtype(:int64) family: [N];
               C: int = 2048, P: int = 64, patch: int = 16, span: float = 8192.0, levels: int = 21, dim: int = 768, layers: int = 12,
               heads: int = 12, head_dim: int = 64, hidden: int = 3072)
    -> (quantiles: [N, P, levels]) {
    """
    Chronos-2: 21 quantiles from 0.01 to 0.99 of up to 1,024 steps at once. Series with the same number in `family` see each
    other. A covariate is a series of its own, whose `future` may be known.
    """
    assert C % patch == 0 && P % patch == 0, "`patch` must divide `C` and `P`"
    param special: [2, dim]
    let embed = ResidualBlock(; out=dim, hidden)
    (x, mean, deviation) = Standard(past .* known, known)
    (before, some) = Patches(Arcsinh(x), known, full([], -1.0 * C); patch, span)
    ahead = Arcsinh((future .- mean) ./ deviation) .* future_known
    (after, _) = Patches(ahead, future_known, zeros([]); patch, span)
    h = Concat(embed(before), Expand(special[1], [N, 1, dim]), embed(after), axis=1)
    seen = Concat(some, ones([N, 1 + P / patch]), axis=1)
    let T = C / patch + 1 + P / patch
    (cos_cache, sin_cache) = RotaryCache(Reshape(arange(T, step=1.0), [1, T]); dim=head_dim)
    same = Where(Unsqueeze(family; axis=1) .== Unsqueeze(family; axis=0), 1.0, 0.0)
    apart = Reshape(Where(Unsqueeze(same; axis=0) .* Unsqueeze(seen'; axis=1) .> 0.5, 0.0, -1e30), [T, 1, N, N])
    hide = Hide(seen; rows=T)
    for l in 0:layers {
        h = GroupBlock(h, cos_cache, sin_cache, hide, apart; heads, head_dim, hidden)
    }
    last = RMSNorm(h; eps=1e-6)[:, -(P ÷ patch):end]
    y = Rearrange(ResidualBlock(last; out=levels * patch, hidden), [N, K, (levels, patch)], [N, (K, patch), levels])
    y = (exp(y) - exp(-y)) / 2.0 .* Unsqueeze(deviation; axis=2) .+ Unsqueeze(mean; axis=2)
    (quantiles, _) = TopK(y; k=levels, largest=false)
}
```

- **Fidelity:** faithful to the authors' code with the released weights. Chronos-T5 Tiny and Base
  agree within 5e-6 with `transformers` and the tokenizer of the code, for the same random numbers.
  In long runs a draw can fall on another word if two words are equally likely up to rounding; the
  path then takes another way. Bolt Tiny and Base agree within 4e-6 up to 150 steps, Chronos-2
  within 9e-5 for values up to 50, with groups, gaps and known futures.
- **Nearest level:** the block computes it, the code searches in a table. Both agree for all values
  of our check but may differ exactly at a border.
- **Left out:** training, categories as covariates, more than 1,024 steps for Chronos-2,
  Chronos-GPT2, Chronos-3.
- **Std ops:** `Linear`, `ScaledDotProductAttention`, `ReLU`, `RMSNorm`, `Expand`, `Reshape`,
  `Where`, `RelativePositionBias`, `Stack`, `CausalMask`, `Gather`, `arange`, `Sum`, `abs`, `max`,
  `floor`, `min`, `Concat`, `ones`, `zeros`, `sqrt`, `TopK`, `log`, `random_uniform_like`,
  `GatherElements`, `ArgMax`, `Rearrange`, `Unsqueeze`, `Max`, `sign`, `RotaryEmbedding`, `full`,
  `RotaryCache`, `exp`.
- **Local layers:** `Attend`, `Project`, `FeedForward`, `Hide`, `Encoder`, `DecoderStep`,
  `Quantize`, `Paths`, `ResidualBlock`, `Standard`, `Direct`, `Arcsinh`, `Patches` and `GroupBlock`.
- **ONNX:** exports with `sinnd-onnx`: `Chronos` 314 nodes and 201,374,976 parameters, `ChronosBolt`
  719 nodes and 205,292,928, `Chronos2` 471 nodes and 119,477,664. All counts, also of the other T5
  sizes, equal the released files.

## References

- **Paper:** Abdul Fatir Ansari, Lorenzo Stella, Caner Turkmen, Xiyuan Zhang, Pedro Mercado, et al.,
  "Chronos: Learning the Language of Time Series", TMLR 2024, <https://arxiv.org/abs/2403.07815>
- **Chronos-2:** Abdul Fatir Ansari, Oleksandr Shchur, Jaris Küken, Andreas Auer, Boran Han, et al.,
  "Chronos-2: From Univariate to Universal Forecasting", 2025, <https://arxiv.org/abs/2510.15821>
- **Code:** <https://github.com/amazon-science/chronos-forecasting>
- **Weights:** <https://huggingface.co/amazon/chronos-t5-base>,
  <https://huggingface.co/amazon/chronos-bolt-base>, <https://huggingface.co/amazon/chronos-2>
- **Reference implementation:** `transformers`, `T5ForConditionalGeneration`,
  <https://github.com/huggingface/transformers>
