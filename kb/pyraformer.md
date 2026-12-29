---
name: Pyraformer
aliases: [Pyramidal Attention Transformer]
authors: [Shizhan Liu, Hang Yu, Cong Liao, Jianguo Li, Weiyao Lin, et al.]
organization: [Ant Group, Shanghai Jiao Tong University, TU Wien]
published: 2021-10
venue: ICLR 2022 (oral)
field: time-series
tags: [forecasting, multivariate, probabilistic, transformer, sparse-attention, multi-resolution, pyramid, long-horizon]
parameters:
  ETTh1 (168 hours ahead): 11.2M
  ETTh1 (720 hours ahead): 19.1M
  ETTh1 with attention decoder (168 hours ahead): 13.0M
  ETTm1 (96 steps ahead): 3.42M
  Single step (electricity, 370 customers): 6.64M
license: Apache-2.0
sinnd: faithful
---

# Pyraformer

Pyraformer forecasts with attention along a pyramid. Convolutions build coarser and coarser versions
of the series, and each node attends only to its neighbors, its parent and its children. The cost
grows linearly with the length, yet any two steps are only a few hops apart.

## Purpose and applications

Time series have short and long patterns: hours, days, weeks. A recurrent network passes a signal
through every step in between. Full attention connects all steps directly, but its cost grows with
the square of the length. Sparse attention had to choose between a lower cost and longer ways.

Pyraformer gets both, a linear cost and short ways. Distant steps meet at the top of the pyramid,
where few nodes cover the whole series.

The authors, most of them from Ant Group, name the traffic of online services as an example: a good
forecast warns of overload and tells how many servers are needed. Pyraformer was tested on such
traffic, wind power, electricity and transformer stations.

## Key innovations

- **Pyramidal attention**: the nodes form a tree with `C` children per parent. A node attends to the
  `A` nearest nodes of its scale, to its children and to its parent, at most `A + C + 1` in all.
- **Short ways**: if `C` grows with the length, the longest way between two steps stays constant,
  and one layer costs `O(L)`.
- **Coarser scales by convolution**: a convolution whose stride equals its width makes a parent from
  its children. A narrow layer before and a wide one behind save nine tenths of the weights.
- **Forecast from the ends**: the last nodes of all scales together give the forecast. They stand
  for the last hour up to the last days.
- **A kernel of its own** (with TVM) computes only the needed pairs. The usual mask over all pairs
  gives the same result, but saves nothing.

## Architecture

Reference variant: ETTh1, 7 variables, a window of 168 hours, 168 hours ahead, `C = 4`, `A = 3`, 512
channels, 4 layers with 6 heads.

| Stage | Operation | Output shape |
|---|---|---|
| Input | scaled values, 4 calendar numbers per hour | `[N, 168, 7]`, `[N, 168, 4]` |
| End token | a step of zeros with the calendar of the first future hour | `[N, 169, 7]` |
| Embedding | convolution over 3 steps, plus calendar, plus position waves | `[N, 169, 512]` |
| Coarser scales | linear layer to 128, three convolutions with width and stride 4, linear layer back | 169 + 42 + 10 + 2 nodes: `[N, 223, 512]` |
| Attention layer, 4 times | 6 heads with 128 channels each along the pyramid, feed-forward network with 512 units | `[N, 223, 512]` |
| Ends | last node of each of the 4 scales | `[N, 2048]` |
| Output | one linear layer without bias for all steps and variables | `[N, 168, 7]` |

If a scale cannot be divided by `C`, its last nodes all belong to the last parent.

**Second decoder:** the calendar of the future, embedded like the input with values of 0, attends to
all nodes of the pyramid. A second layer attends to the nodes and, causally, to the result of the
first. This is close to the decoder of the Transformer.

**Single step:** for one future value the network gives the mean and the deviation of a normal
distribution. The series is divided by its mean, and a number tells the customers apart.

## Features

- **Three tasks:** long horizons, with one of two decoders, and the distribution of the next value.
- **Settings:** `C` of 4 to 6 and `A` of 3 or 5. More steps need a larger `C`; the paper gives a
  bound. `C` may differ between the scales, for example 12, 7 and 4 for half a day, half a week and
  half a month of hourly data.
- **Memory:** 1.91 GB for 20,000 steps with the kernel of the authors, where Informer did not fit
  into 12 GB.
- **Checkpoints:** released for ETT, electricity, wind, app traffic and artificial data.

## Compute and data

- **Data:** ETTh1, ETTm1, electricity (370 customers), wind power (28 countries, 1986 to 2015) and
  the traffic of 1,083 app and data center pairs at Ant Group.
- **Training for long horizons:** squared error, Adam with a rate of 1e-4 that falls to a tenth
  after each of the 5 epochs, 32 windows per batch.
- **Training for single steps:** likelihood plus 100 times the squared error, 10 epochs. In the
  first epoch it also rebuilds the input. Hard samples count more.
- **ETTh1**, squared error for 168, 336 and 720 hours: 0.808, 0.945 and 1.022; Informer 1.075, 1.329
  and 1.384.
- **Electricity, next hour:** normalized deviation 0.041 and error 0.324, like full attention (0.041
  and 0.328), with 4% of the pairs.
- **Decoder:** the linear one was better than the one with attention.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Attention decoder | 2021 | the future asks all nodes of the pyramid | — |
| Other scales | 2021 | plain convolutions, or mean or maximum in their place; the bottleneck was nearly as good as the best with a tenth of the weights | — |
| Informer | 2020 | full attention for a few queries; halves the sequence between layers | [Informer](informer.md) |
| Longformer | 2020 | attention to neighbors and a few global tokens | [Longformer](longformer.md) |
| TimesNet | 2022 | folds the series at its periods | [TimesNet](timesnet.md) |

## Lineage

- **Predecessors:** the [Transformer](transformer.md); [Informer](informer.md) for data, embedding
  and training loop; sparse attention with global tokens as in ETC and [Longformer](longformer.md);
  trees over text as in BP-Transformer.
- **Compared with:** [Informer](informer.md), LogTrans, [Longformer](longformer.md),
  [Reformer](reformer.md), ETC and full attention.

## Strengths and weaknesses

### Strengths

- Linear cost and short ways at once, with a proof.
- Best results of its comparison with the fewest pairs of queries and keys.
- Several time scales, which can follow known periods.
- Point forecasts and distributions.

### Weaknesses

- The saving needs a special kernel. With the usual mask it costs as much as full attention.
- For the windows of the experiments (a few hundred steps) even the special kernel is not faster, as
  the authors note.
- The linear decoder has one weight per future step, variable and channel: 19.1M weights for 720
  hours.
- The code keeps the epoch that is best on the test data; there is no validation set. This flatters
  the results.
- Autoformer reports a much lower error on ETTh1: 0.490 for 168 hours.

## SiNND

```sinnd
import std.nn

layer Ring(x: [N, T, C]; out: int) -> (y: [N, T, out]) {
    """A convolution over each step and its two neighbors. The first and the last step are neighbors, too."""
    y = Conv(Pad(x'; pads=(0, 0, 1, 0, 0, 1), mode=:wrap); out, kernel=3)'
}

layer DataEmbedding(x: [N, T, C], time: [N, T, F]; dim: int) -> (y: [N, T, dim]) {
    """Values, calendar and position as one vector per step."""
    y = Ring(x; out=dim) + Linear(time; out=dim) .+ SinusoidalPositions(arange(T); dim)
}

layer CoarserScales(x: [N, T, D]; children: (int...), width: int) -> (nodes: [N, _, D]) {
    """
    The construction module (section 3.2): convolutions without overlap make one node from every `children` nodes of
    the scale below. All scales follow each other, the finest first.
    """
    h = Linear(x; out=width)'
    scales = for c in children {
        h = ELU(BatchNorm(Conv(h; out=width, kernel=c, stride=c)))
        yield h
    }
    nodes = LayerNorm(Concat(x, Linear(Concat(scales..., axis=2)'; out=D), axis=1))
}

layer PyramidMask(; sizes: (int...), children: (int...), adjacent: int) -> (mask: [_, _]) {
    """
    The edges of the pyramid (equation 2): a node sees its neighbors on its own scale, its children and its parent.
    The last node of a scale also takes the children that are left over.
    """
    parts = for s in 0:len(sizes) {
        yield full([sizes[s]], 1.0 * s)
    }
    parents = for s in 0:len(children) {
        yield sum(sizes[0:s + 1]) .+ min(floor(arange(sizes[s], step=1.0) / children[s]), sizes[s + 1] - 1.0)
    }
    scale = Concat(parts..., axis=0)
    parent = Concat(parents..., full([sizes[len(children)]], -1.0), axis=0)
    place = arange(sum(sizes), step=1.0)
    near = (abs(Unsqueeze(place; axis=1) .- place) .<= adjacent ÷ 2) .& (Unsqueeze(scale; axis=1) .== scale)
    up = Unsqueeze(parent; axis=1) .== place
    mask = Where(near .| up .| up', 0.0, -inf)
}

layer AttentionLayer(x: [N, T, D], memory: [N, M, D], mask = nothing; heads: int, key: int, hidden: int)
    -> (y: [N, T, D]) {
    """Attention and a feed-forward network, each with a residual and a layer normalization behind it."""
    q = Linear(x; out=heads * key, use_bias=false)
    k = Linear(memory; out=heads * key, use_bias=false)
    v = Linear(memory; out=heads * key, use_bias=false)
    h = LayerNorm(x + Linear(ScaledDotProductAttention(q, k, v, mask; heads); out=D); eps=1e-6)
    y = LayerNorm(h + MLP(h; hidden); eps=1e-6)
}

layer Pyramid(x: [N, T, D]; children: (int...), adjacent: int, width: int, layers: int, heads: int, key: int, hidden: int)
    -> (nodes: [N, _, D], last: [N, (len(children) + 1) * D]) {
    """The pyramidal attention module (section 3.1). `last` joins the last node of every scale."""
    let sizes = for s in 0:len(children) + 1 {
        yield T ÷ prod(children[0:s])
    }
    nodes = CoarserScales(x; children, width)
    mask = PyramidMask(; sizes, children, adjacent)()
    for _ in 0:layers {
        nodes = AttentionLayer(nodes, nodes, mask; heads, key, hidden)
    }
    ends = for s in 0:len(sizes) {
        yield nodes[:, sum(sizes[0:s + 1]) - 1]
    }
    last = Concat(ends..., axis=1)
}

model Pyraformer(past: [N, window, features], past_time: [N, window, marks], future_time: [N, horizon, marks];
                 window: int = 168, horizon: int = 168, features: int = 7, marks: int = 4, dim: int = 512,
                 children: (int...) = (4, 4, 4), adjacent: int = 3, width: int = 128, layers: int = 4, heads: int = 6,
                 key: int = 128, hidden: int = 512, decoder: enum(:linear, :attention) = :linear)
    -> (forecast: [N, horizon, features]) {
    """
    Pyraformer for the hourly data of a transformer (ETTh1), a week ahead. With the `:linear` decoder an empty step
    ends the window, and one matrix turns the last node of every scale into the whole forecast. The `:attention`
    decoder asks all nodes with the calendar of the future.
    """
    let pyramid = Pyramid(; children, adjacent, width, layers, heads, key, hidden)
    if decoder == :linear {
        x = Concat(past, zeros([N, 1, features]), axis=1)
        (_, last) = pyramid(DataEmbedding(x, Concat(past_time, future_time[:, 0:1], axis=1); dim))
        forecast = Reshape(Linear(last; out=horizon * features, use_bias=false), [N, horizon, features])
    } else {
        (nodes, _) = pyramid(DataEmbedding(past, past_time; dim))
        h = AttentionLayer(DataEmbedding(zeros([N, horizon, features]), future_time; dim), nodes; heads, key, hidden)
        mask = Concat(zeros([horizon, size(nodes, 1)]), CausalMask(; rows=horizon)(), axis=1)
        h = AttentionLayer(h, Concat(nodes, h, axis=1), mask; heads, key, hidden)
        forecast = Linear(h; out=features, use_bias=false)
    }
}

model PyraformerSingleStep(past: [N, window], calendar: [N, window + 1, marks], @dtype(:float32) series: [N], scale: [N];
                           window: int = 168, marks: int = 3, count: int = 370, dim: int = 512,
                           children: (int...) = (4, 4, 4), adjacent: int = 3, width: int = 128, layers: int = 4,
                           heads: int = 4, key: int = 128, hidden: int = 512)
    -> (mean: [N], sigma: [N]) {
    """
    Mean and standard deviation of the next hour for one of `count` customers. `scale` is the mean of the customer's
    known values plus 1. The calendar includes the hour to forecast, whose value is entered as -1.
    """
    x = Concat(past ./ Unsqueeze(scale; axis=1), full([N, 1], -1.0), axis=1)
    who = Expand(Reshape(series / count - 0.5, [N, 1, 1]), [N, window + 1, 1])
    h = Ring(Unsqueeze(x; axis=2); out=dim) + Linear(Concat(calendar, who, axis=2); out=dim)
    h = h .+ SinusoidalPositions(arange(window + 1); dim)
    (_, last) = Pyramid(h; children, adjacent, width, layers, heads, key, hidden)
    mean = Softplus(Linear(last; out=1, use_bias=false))[:, 0] .* scale
    sigma = Softplus(Linear(last; out=1, use_bias=false))[:, 0] .* scale
}
```

- **Fidelity:** faithful to the authors' code. With their released weights the export with the
  attention decoder has a squared error of 0.95537 and an absolute one of 0.75726 on ETTh1 for 168
  hours; the values stored with the weights are 0.95549 and 0.75733. The released weights for single
  steps give a normalized deviation of 0.0414 and an error of 0.3245 for the test week of the
  electricity data (stored: 0.0414 and 0.3243; paper: 0.041 and 0.324). This run used a
  transcription, and the export agrees with it within 5e-5 of the values.
- **Linear decoder:** the released weights for ETTh1 and 168 hours belong to the attention decoder.
  We trained a transcription of the linear one, which is the default of the code. 168 hours, three
  random starts: 0.783, 0.785 and 0.792 (paper: 0.808); 336 hours: 0.929 (0.945); 720 hours: 0.995
  (1.022). As in the code, this is the best epoch on the test data.
- **Export against transcription:** within 1e-6 for random weights, with both decoders and for
  single steps, with scales that do not divide evenly.
- **Attention:** as a mask over all pairs, as in the default of the code. The special kernel gives
  the same numbers.
- **End token:** 0 for long horizons, -1 for single steps. The paper has 0 for both.
- **Left out:** dropout, the other ways to build the scales, an embedding for single customers over
  long horizons, and the first epoch of the training for single steps.
- **Std ops:** `Conv`, `Pad`, `Linear`, `SinusoidalPositions`, `arange`, `ELU`, `BatchNorm`,
  `LayerNorm`, `Concat`, `full`, `min`, `floor`, `abs`, `Unsqueeze`, `Where`,
  `ScaledDotProductAttention`, `MLP`, `zeros`, `Reshape`, `CausalMask`, `Expand`, `Softplus`.
- **Local layers:** `Ring`, `DataEmbedding`, `CoarserScales`, `PyramidMask`, `AttentionLayer` and
  `Pyramid`.
- **ONNX:** both models export with `sinnd-onnx`: `Pyraformer` with 185 nodes and 11,155,712
  parameters (12,966,144 with the attention decoder), `PyraformerSingleStep` with 202 nodes and
  6,644,992. These are the numbers of the code.

## References

- **Paper:** Shizhan Liu, Hang Yu, Cong Liao, Jianguo Li, Weiyao Lin, Alex X. Liu, Schahram Dustdar,
  "Pyraformer: Low-Complexity Pyramidal Attention for Long-Range Time Series Modeling and
  Forecasting", ICLR 2022, <https://openreview.net/forum?id=0EXmFzUn5I>; copy at TU Wien,
  <https://doi.org/10.34726/2945>
- **Code:** <https://github.com/ant-research/Pyraformer>
- **Reference implementation:** Time-Series-Library,
  <https://github.com/thuml/Time-Series-Library/blob/main/models/Pyraformer.py>
