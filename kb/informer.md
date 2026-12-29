---
name: Informer
aliases: [Informer2020]
authors: [Haoyi Zhou, Shanghang Zhang, Jieqi Peng, Shuai Zhang, Jianxin Li, et al.]
organization: [Beihang University, UC Berkeley, Rutgers University, SEDD Company]
published: 2020-12-14
venue: AAAI 2021
field: time-series
tags: [forecasting, multivariate, transformer, sparse-attention, distilling, encoder-decoder, long-horizon]
parameters:
  Informer (ETTh1, 2+1 layers): 11.3M
  Informer (electricity, 321 customers): 12.5M
  Two encoders with 3 and 1 layers, 2 decoder layers: 22.6M
  InformerStack (encoders with 3, 2 and 1 layers): 25.5M
license: Apache-2.0
sinnd: faithful
---

# Informer

Informer is a Transformer for forecasts over long horizons. Only a few queries attend to the whole
past, the encoder halves the sequence between its layers, and the decoder writes the whole future at
once.

## Purpose and applications

Planning in a power grid needs the load of the next weeks, not only of the next hours. A recurrent
network that feeds its own forecasts back gets slower and worse with every step. A Transformer sees
far back, but time and memory grow with the square of the length, and its decoder also writes one
step after the other.

Informer removes these three limits. The authors tested it on the temperature and load of electrical
transformers, the consumption of 321 customers and the weather of about 1,600 places.

For this work they collected and published the ETT data (two years of two transformer stations). ETT
has since become a standard benchmark, and Informer is a common baseline on it.

## Key innovations

- **ProbSparse self-attention**: most queries spread their attention almost evenly, so their result
  is close to a plain mean. Informer finds the few others and computes full attention only for them.
  A query counts as active if its best score lies far above its mean score.
- **Sampled test for active queries**: the scores for this test come from a few random keys per
  query. Test and attention together cost `O(L log L)`, not `O(L²)`.
- **Self-attention distilling**: between two encoder layers a convolution and max pooling halve the
  number of steps. The memory of the whole encoder stays near that of its first layer.
- **Generative decoder**: it gets the last known steps as a start and zeros for the future, whose
  calendar is known, and fills in all steps in one pass. No error can build up from step to step.

## Architecture

Reference variant: the script of the authors for ETTh1 and 48 hours: 7 variables, a window of 96
hours, 512 channels, 8 heads, 2 encoder layers and 1 decoder layer.

| Stage | Operation | Output shape |
|---|---|---|
| Input | scaled values and 4 calendar numbers per hour | `[N, 96, 7]`, `[N, 96, 4]` |
| Embedding | convolution over 3 steps, plus calendar, plus position waves | `[N, 96, 512]` |
| Encoder layer 1 | ProbSparse attention (25 of 96 queries are active), feed-forward network with 2,048 units | `[N, 96, 512]` |
| Distilling | convolution over 3 steps, batch normalization, ELU, max pooling | `[N, 48, 512]` |
| Encoder layer 2 | the same with 20 of 48 active queries, layer normalization | `[N, 48, 512]` |
| Decoder input | the last 48 known steps, then 48 zeros, embedded with weights of its own | `[N, 96, 512]` |
| Decoder layer | causal ProbSparse attention, full attention to the encoder, feed-forward network | `[N, 96, 512]` |
| Output | layer normalization, linear layer, last 48 steps | `[N, 48, 7]` |

**ProbSparse attention** for `L` steps and the factor `c = 5`:

1. Each query is compared with `c·⌈ln L⌉` random keys.
2. Its sparsity measure is `M = max(scores) - mean(scores)` (equation 4). The code divides the sum
   by `L`, not by the number of sampled keys.
3. The `c·⌈ln L⌉` queries with the largest `M` attend to all keys.
4. All other steps get the mean of the values. In the decoder they get the sum of all values up to
   their step.

The four calendar numbers are the hour, the day of the week, of the month and of the year, each
between -0.5 and 0.5.

## Features

- **Input and output:** many variables to many, many to one, or one to one. Window, start and
  horizon are fixed when the model is built.
- **Speed:** one pass for the whole future.
- **Several encoders:** `InformerStack` runs up to three encoders, over the whole window, its last
  half and its last quarter, and joins their results.
- **Full attention** can replace ProbSparse attention. The paper calls this variant Informer†.
- **Calendar:** 3 numbers per step for daily data, 5 for minutes, 6 for seconds. Learned or fixed
  tables are an option.
- **Checkpoints:** none from the authors.

## Compute and data

- **Data:** ETTh1 and ETTh2 (hourly) and ETTm1 (every 15 minutes) with 12 months for training and 4
  each for validation and test; electricity (15, 3 and 4 months) and weather (28, 10 and 10 months).
- **Training:** squared error, Adam with a rate of 1e-4 that is halved after each epoch, 32 windows
  per batch, at most 8 epochs, one V100 with 32 GB.
- **ETTh1**, 7 variables, squared error for 24, 48, 168, 336 and 720 hours: 0.577, 0.685, 0.931,
  1.128 and 1.215. LSTNet has 1.293 to 2.655, LogTrans 0.686 to 1.397.
- **All results counted:** Informer is the best method in 32 of 50 columns for one variable (with
  full attention in 12) and in 33 of 50 for many (14).
- **One variable:** the squared error is on average 49.3% (168 steps), 61.1% (336) and 65.1% (720)
  below DeepAR, ARIMA and Prophet. DeepAR is better on electricity for horizons up to 336 hours.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Informer† | 2020 | full attention in place of ProbSparse attention | — |
| InformerStack | 2020 | several encoders over shorter and shorter ends of the window | — |
| LogTrans | 2019 | each step attends to steps at distances that grow exponentially, and to local ones; queries and keys from causal convolutions | — |
| Autoformer | 2021 | splits off the trend in every layer; compares whole stretches in place of single steps | [Autoformer](autoformer.md) |
| Pyraformer | 2021 | attention along a tree of coarser and coarser steps | [Pyraformer](pyraformer.md) |
| FEDformer | 2022 | attention between frequencies | [FEDformer](fedformer.md) |

## Lineage

- **Predecessors:** the [Transformer](transformer.md); sparse attention as in the
  [Sparse Transformer](sparse-transformer.md), LogTrans, [Longformer](longformer.md) and
  [Reformer](reformer.md).
- **Compared with:** [LSTNet](lstnet.md), [DeepAR](deepar.md), Prophet, ARIMA and an LSTM with
  attention.
- **Successors:** [Autoformer](autoformer.md), [Pyraformer](pyraformer.md) and
  [FEDformer](fedformer.md) keep its data, its embedding and the decoder that writes all steps at
  once.

## Strengths and weaknesses

### Strengths

- Long windows fit into memory: in the paper full attention ran out of memory for windows of 1,440
  hours, and Informer without distilling for 960. The whole Informer could read 2,880.
- All future steps in one pass.
- One network for one or many variables, with known calendar data for the future.
- Made long horizons a research topic of its own, with public data and code.

### Weaknesses

- Newer models are clearly better. For 336 hours of ETTh1, Autoformer reports 0.505 against 1.128.
  The linear models of the [DLinear](dlinear.md) paper beat the Transformers of their time in nearly
  all cases.
- It overfits quickly on ETT: in our runs the first or second epoch was mostly the best.
- The keys for the test are drawn at random also at inference, so two runs differ slightly.
- For windows of about 100 steps little is saved: 25 of 96 queries are active, and the attention to
  the encoder stays full.
- A new horizon needs a new training run.

## SiNND

```sinnd
import std.nn

layer DataEmbedding(x: [N, T, C], time: [N, T, F]; dim: int) -> (y: [N, T, dim]) {
    """
    Values, calendar and position as one vector per step. The convolution also sees the steps before and after; the
    first and the last step are neighbors.
    """
    h = Conv(Pad(x'; pads=(0, 0, 1, 0, 0, 1), mode=:wrap); out=dim, kernel=3)'
    y = h + Linear(time; out=dim) .+ SinusoidalPositions(arange(T); dim)
}

layer ProbSparseAttention(x: [N, T, D]; heads: int, factor: int, causal: bool = false, mix: bool = false,
                          sparse: bool = true) -> (y: [N, T, D]) {
    """
    ProbSparse self-attention (equation 3, algorithm 1). Every query is compared with a few random keys. The `u`
    queries whose best score is farthest above the mean (equation 4) attend to all keys. All others get the mean of
    the values, or with `causal` the sum up to their step. With `mix` the heads are laid out one after the other, so
    that each output step gets pieces of several steps.
    """
    let u = min(factor * ceil(log(T)), T)
    let size = D ÷ heads
    q = Rearrange(Linear(x; out=D), [N, T, (heads, size)], [N, heads, T, size])
    k = Rearrange(Linear(x; out=D), [N, T, (heads, size)], [N, heads, T, size])
    v = Rearrange(Linear(x; out=D), [N, T, (heads, size)], [N, heads, T, size])
    if sparse {
        some = Gather(k, floor(random_uniform([T, u]) * T); axis=2)
        trial = Squeeze(Unsqueeze(q; axis=3) * some'; axis=3)
        sparsity = Max(trial; axes=3) - Sum(trial; axes=3) / T
        (_, active) = TopK(sparsity; k=u)
        row = active .+ T * Reshape(arange(N * heads), [N, heads, 1])
        scores = Gather(Reshape(q, [N * heads * T, size]), row) * k' / sqrt(size)
        if causal {
            scores = Where(arange(T) .> Unsqueeze(active; axis=3), -inf, scores)
            others = CumSum(v; axis=2)
        } else {
            others = Expand(Mean(v; axes=2, keepdims=true), [N, heads, T, size])
        }
        h = ScatterND(Reshape(others, [N * heads * T, size]), Unsqueeze(row; axis=3), Softmax(scores) * v)
        h = Reshape(h, [N, heads, T, size])
    } else {
        scores = q * k' / sqrt(size)
        if causal {
            scores = Where(arange(T) .> Unsqueeze(arange(T); axis=1), -inf, scores)
        }
        h = Softmax(scores) * v
    }
    if mix {
        h = Reshape(h, [N, T, D])
    } else {
        h = Rearrange(h, [N, heads, T, size], [N, T, (heads, size)])
    }
    y = Linear(h; out=D)
}

layer EncoderLayer(x: [N, T, D]; heads: int, hidden: int, factor: int, sparse: bool) -> (y: [N, T, D]) {
    """Attention and a feed-forward network, each with a residual and a layer normalization behind it."""
    h = LayerNorm(x + ProbSparseAttention(x; heads, factor, sparse))
    y = LayerNorm(h + MLP(h; hidden))
}

layer Distilling(x: [N, T, D]) -> (y: [N, (T + 1) ÷ 2, D]) {
    """Self-attention distilling (equation 5): keeps the stronger features of every two steps."""
    h = Conv(Pad(x'; pads=(0, 0, 1, 0, 0, 1), mode=:wrap); out=D, kernel=3)
    y = MaxPool(ELU(BatchNorm(h)); kernel=3, stride=2, pad=1)'
}

layer Encoder(x: [N, T, D]; layers: int, heads: int, hidden: int, factor: int, sparse: bool, distill: bool)
    -> (y: [N, _, D]) {
    """Layers with distilling between them, which halves the number of steps each time."""
    for i in 0:layers {
        x = EncoderLayer(x; heads, hidden, factor, sparse)
        if distill && i < layers - 1 {
            x = Distilling(x)
        }
    }
    y = LayerNorm(x)
}

layer DecoderLayer(x: [N, T, D], memory: [N, M, D]; heads: int, hidden: int, factor: int, sparse: bool, mix: bool)
    -> (y: [N, T, D]) {
    """Causal self-attention, full attention to the past and a feed-forward network."""
    h = LayerNorm(x + ProbSparseAttention(x; heads, factor, causal=true, mix, sparse))
    h = LayerNorm(h + MultiHeadAttention(h, memory; heads))
    y = LayerNorm(h + MLP(h; hidden))
}

model Informer(past: [N, window, features], past_time: [N, window, marks], future_time: [N, horizon, marks];
               window: int = 96, horizon: int = 48, start: int = 48, features: int = 7, outputs: int = features, marks: int = 4,
               dim: int = 512, heads: int = 8, hidden: int = 2048, encoders: (int...) = (2,),
               decoder_layers: int = 1, factor: int = 5, sparse: bool = true, distill: bool = true, mix: bool = true)
    -> (forecast: [N, horizon, outputs]) {
    """
    Informer for hourly data of a transformer (ETTh1), two days ahead. The decoder reads the last `start` known steps
    and zeros for the future, whose calendar is known, and answers in one pass. `encoders` holds the layers of each
    encoder; the second one reads only the last half of the steps, the third one the last quarter.
    """
    x = DataEmbedding(past, past_time; dim)
    parts = for i in 0:len(encoders) {
        yield Encoder(x[:, window - window ÷ 2^i:end]; layers=encoders[i], heads, hidden, factor, sparse, distill)
    }
    memory = Concat(parts..., axis=1)
    known = Concat(past[:, window - start:end], zeros([N, horizon, features]), axis=1)
    h = DataEmbedding(known, Concat(past_time[:, window - start:end], future_time, axis=1); dim)
    for _ in 0:decoder_layers {
        h = DecoderLayer(h, memory; heads, hidden, factor, sparse, mix)
    }
    forecast = Linear(LayerNorm(h); out=outputs)[:, start:end]
}
```

- **Fidelity:** faithful to the authors' code. We trained a transcription with the settings of their
  scripts. ETTh1, 48 hours, five random starts: squared error 0.626 to 0.768, on average 0.707,
  absolute error 0.646 (paper: 0.685 and 0.625). 24 hours: 0.515 (0.577). 168 hours, three starts:
  on average 1.169 (0.931). The exports give the same numbers.
- **Export against transcription:** within 6e-7 for random weights and given random keys, with
  several encoders, full attention, without distilling and without mixing. With trained weights the
  difference stays below 2e-5, except for a few windows where two queries have nearly the same
  measure and another one is chosen.
- **Mixed heads:** with `mix`, the default of the code, the decoder does not put the heads of a step
  side by side. It reads the numbers of head after head as step after step. An output step thus gets
  pieces of eight steps in a row of one head. The paper does not mention this.
- **Paper and code differ:** the paper has encoders with 3 and 1 layers, 2 decoder layers, 16 heads
  in the encoder and a dropout of 0.1. The published scripts use one encoder with 2 layers, 1
  decoder layer, 8 heads and 0.05.
- **Random keys** are drawn anew in each run, with repetition as in the code.
- **Left out:** dropout and the tables for the calendar.
- **Std ops:** `Conv`, `Pad`, `Linear`, `SinusoidalPositions`, `arange`, `Rearrange`, `Gather`,
  `floor`, `random_uniform`, `Squeeze`, `Unsqueeze`, `Max`, `Sum`, `TopK`, `Reshape`, `Where`,
  `CumSum`, `Expand`, `Mean`, `ScatterND`, `Softmax`, `LayerNorm`, `MLP`, `MaxPool`, `ELU`,
  `BatchNorm`, `MultiHeadAttention`, `Concat`, `zeros`.
- **Local layers:** `DataEmbedding`, `ProbSparseAttention` (also with full attention),
  `EncoderLayer`, `Distilling`, `Encoder` and `DecoderLayer`.
- **ONNX:** exports with `sinnd-onnx`: 290 nodes and 11,330,055 parameters, as many as in the code.
  onnxruntime has no random numbers for opset 22 and later on the CPU: use `--opset 21`.

## References

- **Paper:** Haoyi Zhou, Shanghang Zhang, Jieqi Peng, Shuai Zhang, Jianxin Li, Hui Xiong, Wancai
  Zhang, "Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting", AAAI
  2021, <https://arxiv.org/abs/2012.07436>
- **Code:** <https://github.com/zhouhaoyi/Informer2020>
- **Reference implementation:** Time-Series-Library,
  <https://github.com/thuml/Time-Series-Library/blob/main/models/Informer.py>
- **Data:** <https://github.com/zhouhaoyi/ETDataset>
- **Further reading:** Shiyang Li et al., "Enhancing the Locality and Breaking the Memory Bottleneck
  of Transformer on Time Series Forecasting" (LogTrans), <https://arxiv.org/abs/1907.00235>; Ailing
  Zeng et al., "Are Transformers Effective for Time Series Forecasting?" (DLinear),
  <https://arxiv.org/abs/2205.13504>
