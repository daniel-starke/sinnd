---
name: Graph WaveNet
aliases: [GWNet, MTGNN]
authors: [Zonghan Wu, Shirui Pan, Guodong Long, Jing Jiang, Chengqi Zhang]
organization: [University of Technology Sydney, Monash University]
published: 2019-05-31
venue: IJCAI 2019
field: time-series
fields: [graph]
tags: [forecasting, spatio-temporal, traffic, graph, graph-convolution, learned-graph, dilated-convolution, gated-conv, cnn]
parameters:
  Graph WaveNet (207 sensors): 301K
  Graph WaveNet (325 sensors): 303K
  MTGNN (207 sensors): 402K
  MTGNN (325 sensors): 570K
compute:
  Graph WaveNet (207 sensors): 666 MMACs @ 12 steps back, 12 ahead
  Graph WaveNet (325 sensors): 1.43 GMACs @ 12 steps back, 12 ahead
  MTGNN (207 sensors): 205 MMACs @ 12 steps back, 12 ahead
license: MIT
sinnd: faithful
---

# Graph WaveNet

Graph WaveNet forecasts traffic for a whole hour in one pass. Besides the roads it uses links
between the sensors that it learns by itself. Over time it works with the gated convolutions of
WaveNet. Its successor MTGNN needs no road network at all.

## Purpose and applications

A road network does not tell everything about which sensors belong together. Two sensors with a road
between them may have nothing in common, and two far apart may see the same commuters. Earlier
models trusted the given graph. They also fed their own forecasts back step by step, which is slow
and adds up errors.

Graph WaveNet was tested with the speeds at 207 sensors in Los Angeles and 325 in the Bay Area. It
is one of the standard baselines for traffic, and learned links are now common.

MTGNN by the same group carries the idea over to series without any graph, such as the electricity
use of 321 customers or solar plants.

## Key innovations

- **Self-adaptive adjacency matrix**: every sensor has two learned vectors, one as a sender and one
  as a receiver. Their products say who influences whom. The matrix is trained along with the rest
  and can replace the roads or add to them.
- **Graph convolution between convolutions over time**: each of the eight layers has its own weights
  for the graph, so it can spread short patterns differently from long ones.
- **Convolutions with gaps**: alternating gaps of 1 and 2 steps let the last layer see the whole
  hour.
- **All steps at once**: the output layer writes 12 numbers per sensor. Nothing is fed back.
- **MTGNN** adds sparse links with one direction only, *mix-hop* layers that keep a share of the
  first values, and convolutions of four lengths side by side.

## Architecture

Reference variant: Graph WaveNet for METR-LA, 207 sensors, one hour back, one hour ahead.

| Stage | Operation | Output shape |
|---|---|---|
| Input | scaled speed and time of day, one step of zeros in front | `[N, 2, 207, 13]` |
| Start | linear layer | `[N, 32, 207, 13]` |
| Links | roads forward, roads backward, learned links; each row sums to 1 | three times `[207, 207]` |
| Layers 1 to 8 | `tanh` times `sigmoid` of two convolutions over 2 steps with gaps 1, 2, 1, 2, ...; graph convolution; dropout; shortcut; batch normalization | `[N, 32, 207, 12]` down to `[N, 32, 207, 1]` |
| Straight to the output | linear layer from each layer, all added up | `[N, 256, 207, 1]` |
| Output | ReLU, linear layer to 512, ReLU, linear layer | `[N, 12, 207]` |

The **graph convolution** joins the values of a sensor with those after one and two steps along each
kind of link, 7 times 32 features, and mixes them by one linear layer.

**MTGNN** for the same data has 3 layers. Convolutions over 2, 3, 6 and 7 steps replace the pair
with gaps. Each sensor keeps its 20 strongest learned links. One mix-hop layer follows the links and
one goes against them. Layer normalization over all features, sensors and steps takes the place of
batch normalization. For long windows of single values the gaps double from layer to layer
(`growth`).

## Features

- **With or without roads:** `roads` and `learned` choose the links. With learned links alone the
  mean error rises only from 3.04 to 3.10.
- **Input:** speed and time of day; further numbers per sensor are possible (`features`).
- **Window and horizon** are fixed. The window may be shorter than the 13 steps the layers see.
- **Tied to its sensors** through the learned vectors.
- **Checkpoints:** none from the authors.

## Compute and data

- **Data:** METR-LA and PEMS-BAY, prepared as for DCRNN.
- **Training:** mean absolute error without missing readings, Adam with a rate of 0.001, 64 windows
  per batch, dropout 0.3, 100 epochs. An epoch on METR-LA takes 54 s on a Titan Xp, DCRNN 249 s,
  STGCN 19 s.
- **Speed in use**, validation data of METR-LA: 2.3 s, STGCN 11.4 s, DCRNN 18.7 s.
- **METR-LA**, mean absolute error after 15, 30 and 60 minutes: 2.69, 3.07 and 3.53; DCRNN 2.77,
  3.15 and 3.60.
- **PEMS-BAY:** 1.30, 1.63 and 1.95; DCRNN 1.38, 1.74 and 2.07.
- **Kinds of links**, mean error on METR-LA: none 3.58, roads forward 3.13, learned 3.10, roads both
  ways 3.08, all three 3.04.
- **MTGNN**, mean of ten runs: 2.69, 3.05 and 3.49 on METR-LA, 1.32, 1.65 and 1.94 on PEMS-BAY.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Learned links only | 2019 | no roads (`roads=:none` in the block) | — |
| Improved Graph WaveNet | 2019 | better settings, more shortcuts, first trained for the near steps (Shleifer et al.) | — |
| MTGNN | 2020 | sparse learned links, no roads, convolutions of several lengths (in the block) | — |
| AGCRN | 2020 | learned links in a recurrent network | — |
| DCRNN | 2017 | the same graph convolution in a GRU | [DCRNN](dcrnn.md) |
| STGCN | 2017 | convolutions without gaps, forecast fed back | [STGCN](stgcn.md) |

## Lineage

- **Predecessors:** [WaveNet](wavenet.md) for gated convolutions with gaps and the sum of all layers
  at the output; [DCRNN](dcrnn.md) for the diffusion convolution, data and tests; [STGCN](stgcn.md)
  for convolutions over time and graph in turn; [GCN](gcn.md).
- **Relatives:** [TCN](tcn.md), convolutions with gaps for any kind of series.
- **Successors:** MTGNN; [LSTNet](lstnet.md) and other models without a graph are its rivals on data
  such as electricity. [Crossformer](crossformer.md) and [iTransformer](itransformer.md) find links
  between series by attention.

## Strengths and weaknesses

### Strengths

- More accurate than DCRNN and STGCN at every horizon, and the fastest of the three in use.
- Works without a road network.
- The learned links can be looked at: some sensors influence most of the others.
- Small, and made of standard layers.

### Weaknesses

- Full matrices between all sensors: cost and memory grow with the square of their number.
- The learned links are the same at all times.
- New sensors need new training.
- The gain over DCRNN is small: 2% to 3% on METR-LA.
- The released code builds eight layers that are never used, so its state holds 8,448 weights more
  than the model has.

## SiNND

```sinnd
import std.nn

layer LearnedLinks(; nodes: int, size: int = 10) -> (y: [nodes, nodes]) {
    """Self-adaptive adjacency matrix (Eq. 5): how much each sensor sends to the others, from two vectors per sensor."""
    param source: [nodes, size]
    param target: [size, nodes]
    y = Softmax(ReLU(source * target), axis=1)
}

layer GraphConvolution(x: [N, C, V, T], links: [L, V, V]; out: int, L: int, steps: int = 2) -> (y: [N, out, V, T]) {
    """Diffusion over each kind of link (Eq. 6): the values after 0, 1, ... `steps` steps, joined by a linear layer."""
    parts = for i in 0:L {
        h = x
        walk = for _ in 0:steps {
            h = links[i]' * h
            yield h
        }
        yield Concat(walk..., axis=1)
    }
    y = Conv(Concat(x, parts..., axis=1); out, kernel=(1, 1))
}

layer SpatialTemporalLayer(x: [N, C, V, T], links: [L, V, V]; L: int, kernel: int, dilation: int, skip: int, steps: int,
                           dropout: float) -> (y: [N, C, V, T - dilation * (kernel - 1)], newest: [N, skip, V, 1]) {
    """A gated convolution over time with gaps (Eq. 9), then the graph convolution. `newest` goes straight to the output."""
    value = Conv(x; out=C, kernel=(1, kernel), dilation=(1, dilation))
    gate = Conv(x; out=C, kernel=(1, kernel), dilation=(1, dilation))
    h = tanh(value) .* sigmoid(gate)
    newest = Conv(h[:, :, :, -1:end]; out=skip, kernel=(1, 1))
    if L > 0 {
        h = Dropout(GraphConvolution(h, links; out=C, L, steps), p=dropout)
    } else {
        h = Conv(h; out=C, kernel=(1, 1))
    }
    y = BatchNorm(h + x[:, :, :, dilation * (kernel - 1):end])
}

model GraphWaveNet(past: [N, window, nodes, features], weight: [nodes, nodes];
                   window: int = 12, nodes: int = 207, features: int = 2, horizon: int = 12, channels: int = 32,
                   blocks: int = 4, layers: int = 2, kernel: int = 2, steps: int = 2, size: int = 10,
                   roads: enum(:both, :forward, :none) = :both, learned: bool = true, dropout: float = 0.3)
    -> (forecast: [N, horizon, nodes]) {
    """
    Forecasts the scaled speed at all sensors for the next hour at once. `past` holds the last hour in steps of 5 minutes:
    scaled speed and time of day from 0 to 1. `weight` are the weights of the roads from one sensor to the other. `roads`
    and `learned` choose the kinds of links; without any the model works on every sensor alone.
    """
    let field = 1 + blocks * (kernel - 1) * (2^layers - 1)
    assert window <= field, "the layers do not reach over the whole `window`"
    let L = ifelse(roads == :both, 2, ifelse(roads == :forward, 1, 0)) + ifelse(learned, 1, 0)
    h = Rearrange(past, [N, window, nodes, features], [N, features, nodes, window])
    h = Conv(Pad(h; pads=(0, 0, 0, field - window, 0, 0, 0, 0)); out=channels, kernel=(1, 1))
    links = zeros([0, nodes, nodes])
    if roads != :none {
        links = Unsqueeze(weight ./ Sum(weight, axes=1, keepdims=true); axis=0)
    }
    if roads == :both {
        links = Concat(links, Unsqueeze(weight' ./ Sum(weight', axes=1, keepdims=true); axis=0), axis=0)
    }
    if learned {
        links = Concat(links, Unsqueeze(LearnedLinks(; nodes, size)(); axis=0), axis=0)
    }
    total = zeros([N, 8channels, nodes, 1])
    for _ in 0:blocks {
        for i in 0:layers {
            (h, newest) = SpatialTemporalLayer(h, links; L, kernel, dilation=2^i, skip=8channels, steps, dropout)
            total = total + newest
        }
    }
    y = ReLU(Conv(ReLU(total); out=16channels, kernel=(1, 1)))
    forecast = Squeeze(Conv(y; out=horizon, kernel=(1, 1)); axis=3)
}

# --- MTGNN ---

layer NearestLinks(; nodes: int, size: int = 40, neighbors: int = 20, sharpness: float = 3.0) -> (y: [nodes, nodes]) {
    """
    Links that lead in one direction only, at most `neighbors` from each sensor. A little noise, new in every call,
    chooses among links that are about equally strong.
    """
    a = tanh(sharpness * Linear(Embedding(arange(nodes); num=nodes, dim=size); out=size))
    b = tanh(sharpness * Linear(Embedding(arange(nodes); num=nodes, dim=size); out=size))
    links = ReLU(tanh(sharpness * (a * b' - b * a')))
    noisy = links + 0.01 * random_uniform_like(links)
    (best, _) = TopK(noisy; k=neighbors, axis=1)
    y = Where(noisy .>= best[:, -1:end], links, 0.0)
}

layer MixHop(x: [N, C, V, T], links: [V, V]; out: int, depth: int = 2, stay: float = 0.05) -> (y: [N, out, V, T]) {
    """Mix-hop propagation: in every step a sensor mixes its neighbors and itself, and keeps a share of its first values."""
    index = arange(V)
    share = links + Where(index .== Unsqueeze(index, axis=1), 1.0, 0.0)
    share = share ./ Sum(share, axes=1, keepdims=true)
    h = x
    hops = for _ in 0:depth {
        h = stay * x + (1.0 - stay) * (share * h)
        yield h
    }
    y = Conv(Concat(x, hops..., axis=1); out, kernel=(1, 1))
}

layer DilatedInception(x: [N, C, V, T]; dilation: int) -> (y: [N, C, V, T - 6dilation]) {
    """Convolutions over 2, 3, 6 and 7 steps side by side, for periods of many lengths."""
    parts = for kernel in (2, 3, 6, 7) {
        part = Conv(x; out=C / 4, kernel=(1, kernel), dilation=(1, dilation))
        yield part[:, :, :, dilation * (7 - kernel):end]
    }
    y = Concat(parts..., axis=1)
}

layer WholeNorm(x: [N, C, V, T]) -> (y: [N, C, V, T]) {
    """Layer normalization over all features, sensors and steps, with a scale and a shift for each number."""
    y = Rearrange(LayerNorm(Rearrange(x, [N, C, V, T], [N, (C, V, T)])), [N, (C, V, T)], [N, C, V, T])
}

model MTGNN(past: [N, window, nodes, features];
            window: int = 12, nodes: int = 207, features: int = 2, horizon: int = 12, channels: int = 32, skip: int = 64,
            hidden: int = 128, layers: int = 3, growth: int = 1, neighbors: int = 20, size: int = 40, depth: int = 2,
            stay: float = 0.05, dropout: float = 0.3) -> (forecast: [N, horizon, nodes]) {
    """
    The successor by the same group, for many series without a known graph. It learns sparse links between them and
    spreads the values along the links and against them. `growth` is the factor of the gaps from layer to layer.
    """
    let gaps = for i in 0:layers {
        yield growth^i
    }
    let field = 1 + 6 * sum(gaps)
    let start = max(window, field)
    links = NearestLinks(; nodes, size, neighbors)()
    x = Rearrange(past, [N, window, nodes, features], [N, features, nodes, window])
    x = Pad(x; pads=(0, 0, 0, start - window, 0, 0, 0, 0))
    total = Conv(Dropout(x, p=dropout); out=skip, kernel=(1, start))
    h = Conv(x; out=channels, kernel=(1, 1))
    for i in 0:layers {
        before = h
        value = DilatedInception(h; dilation=gaps[i])
        h = Dropout(tanh(value) .* sigmoid(DilatedInception(h; dilation=gaps[i])), p=dropout)
        let left = start - 6 * sum(gaps[0:i + 1])
        total = total + Conv(h; out=skip, kernel=(1, left))
        h = MixHop(h, links; out=channels, depth, stay) + MixHop(h, links'; out=channels, depth, stay)
        h = WholeNorm(h + before[:, :, :, 6gaps[i]:end])
    }
    total = total + Conv(h; out=skip, kernel=(1, start - field + 1))
    y = ReLU(Conv(ReLU(total); out=hidden, kernel=(1, 1)))
    forecast = Squeeze(Conv(y; out=horizon, kernel=(1, 1)); axis=3)
}
```

- **Fidelity:** faithful to the authors' PyTorch code. We trained transcriptions with the settings
  of the scripts on METR-LA, one start each. Errors after 15, 30 and 60 minutes: Graph WaveNet 2.70,
  3.08 and 3.56 after 60 epochs instead of 100 (paper: 2.69, 3.07 and 3.53), MTGNN 2.69, 3.06 and
  3.53 (paper: 2.69, 3.05 and 3.49).
- **Export against transcription:** relative differences below 1e-6 for random weights, with all
  kinds of links, other sizes, windows shorter than the layers see, and MTGNN with growing gaps; for
  the trained weights on 64 windows within 4.3e-6 (Graph WaveNet) and 2.2e-5 (MTGNN).
- **Convolutions:** the code calls some of them one-dimensional although their input has two
  dimensions; only old versions of PyTorch accept this. They are read as two-dimensional.
- **Random choice in MTGNN:** the code adds noise of up to 0.01 before it picks the 20 strongest
  links, also in use. The block does the same, so two calls differ slightly: in our trained model
  1.5% of the links change.
- **Left out:** the start of the learned vectors from the road network and MTGNN's training with a
  part of the sensors.
- **Std ops:** `Softmax`, `ReLU`, `Concat`, `Conv`, `tanh`, `sigmoid`, `Dropout`, `BatchNorm`,
  `Rearrange`, `Pad`, `zeros`, `Unsqueeze`, `Sum`, `Squeeze`, `Linear`, `Embedding`, `arange`,
  `random_uniform_like`, `TopK`, `Where`, `LayerNorm`.
- **Local layers:** `LearnedLinks`, `GraphConvolution` and `SpatialTemporalLayer`; for MTGNN
  `NearestLinks`, `MixHop`, `DilatedInception` and `WholeNorm`.
- **ONNX:** exports with `sinnd-onnx`: `GraphWaveNet` with 366 nodes and 300,952 parameters, `MTGNN`
  with 268 nodes and 402,284, as many as the code uses. onnxruntime runs the random numbers of
  `MTGNN` only up to opset 21.

## References

- **Paper:** Zonghan Wu, Shirui Pan, Guodong Long, Jing Jiang, Chengqi Zhang, "Graph WaveNet for
  Deep Spatial-Temporal Graph Modeling", IJCAI 2019, <https://arxiv.org/abs/1906.00121>
- **Code:** <https://github.com/nnzhan/Graph-WaveNet>
- **MTGNN:** Zonghan Wu, Shirui Pan, Guodong Long, Jing Jiang, Xiaojun Chang, Chengqi Zhang,
  "Connecting the Dots: Multivariate Time Series Forecasting with Graph Neural Networks", KDD 2020,
  <https://arxiv.org/abs/2005.11650>, code <https://github.com/nnzhan/MTGNN>
- **Reference implementation:** version with the improvements of Shleifer et al.,
  <https://github.com/sshleifer/Graph-WaveNet>
- **Improvements:** Sam Shleifer, Clara McCreery, Vamsi Chitters, "Incrementally Improving Graph
  WaveNet Performance on Traffic Prediction", 2019, <https://arxiv.org/abs/1912.07390>
- **AGCRN:** Lei Bai, Lina Yao, Can Li, Xianzhi Wang, Can Wang, "Adaptive Graph Convolutional
  Recurrent Network for Traffic Forecasting", NeurIPS 2020, <https://arxiv.org/abs/2007.02842>
