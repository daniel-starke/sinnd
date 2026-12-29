---
name: STGCN
aliases: [Spatio-Temporal Graph Convolutional Networks]
authors: [Bing Yu, Haoteng Yin, Zhanxing Zhu]
organization: [Peking University, Beijing Institute of Big Data Research]
published: 2017-09-14
venue: IJCAI 2018
field: time-series
fields: [graph]
tags: [forecasting, spatio-temporal, traffic, graph, graph-convolution, chebyshev, temporal-convolution, gated-conv, cnn]
parameters:
  STGCN (228 stations): 334K
  STGCN (1,026 stations): 845K
  STGCN, first order (228 stations): 330K
compute:
  STGCN (228 stations): 1.51 GMACs @ 12 steps back, 9 ahead
  STGCN, first order (228 stations): 967 MMACs @ 12 steps back, 9 ahead
license: BSD-2-Clause
sinnd: faithful
---

# STGCN

STGCN forecasts traffic with convolutions alone: along time for each station and along the roads for
each time step. Without recurrence it trains 14 times faster than a recurrent graph network and was
more accurate as well.

## Purpose and applications

Traffic forecasts need two things: the course over time and the influence of neighboring roads. The
recurrent graph networks of 2017 had both, but had to walk through the past step by step, which
makes training slow. Such networks also react slowly to sudden changes, according to the authors.

STGCN was built for forecasts of 15 to 45 minutes from the speeds of the last hour. The paper tests
it with 12 roads in Beijing and with up to 1,026 stations in California. It is a common baseline for
traffic, and its layout of graph layers between time layers is found in many later models.

## Key innovations

- **Convolutions only**: all steps of the window are computed at the same time, in training and in
  use.
- **ST-Conv block**: a gated convolution over time, a graph convolution, another convolution over
  time. The graph convolution in the middle works on fewer features, which saves weights.
- **Graph convolution on a series**: the same Chebyshev filter (ChebNet) is applied to every time
  step. With order 3 a station hears from stations up to two links away.
- **First-order version**: a single matrix as in GCN. It is about as accurate for the near future
  and faster for large networks.

## Architecture

Reference variant: the authors' code for PeMSD7(M), 228 stations, 12 steps of 5 minutes back, 9
ahead.

| Stage | Operation | Output shape |
|---|---|---|
| Input | scaled speeds of the last hour | `[N, 12, 228]` |
| Graph | distances to weights, scaled Laplacian, polynomials of order 0 to 2 | `[3, 228, 228]` |
| Block 1 | time (3 steps, 32 features, gate), graph (32), time (3 steps, 64, ReLU), layer normalization | `[N, 64, 8, 228]` |
| Block 2 | the same with 32, 32 and 128 features | `[N, 128, 4, 228]` |
| Output | gated convolution over the 4 steps left, normalization, sigmoid layer, linear layer with a bias per station | `[N, 228]` |
| Next steps | the forecast is put behind the window, and all is run again, 9 times | `[N, 9, 228]` |

Every convolution over time makes the window 2 steps shorter, as nothing is filled up. Each
convolution has a shortcut around it: features are squeezed by a linear layer or filled up with
zeros.

The normalization has a scale and a shift for each pair of station and feature. That is why the
number of weights grows with the number of stations: they make up 44% of the weights for 228
stations.

**Paper and code differ.** The paper describes 64, 16 and 64 features and a gate in both
convolutions over time (`gated`). The code has the sizes above, and the second convolution ends in a
ReLU. The 454,000 weights that the paper names fit a network with two gates per block, 16 features
in the middle and 1,026 stations (453,570 by our count), although that paragraph is about 228
stations.

## Features

- **Input:** one value per station. The graph is given by the distances between the stations.
- **Horizon:** any, since the model feeds itself; the code reports the errors after 15, 30 and 45
  minutes.
- **Tied to its stations:** because of the normalization and the bias, a trained model fits only the
  network it was trained on.
- **Undirected:** the Laplacian needs links that count the same in both directions.
- **Checkpoints:** none. The PeMSD7 data are in the repository, the data of Beijing are not.

## Compute and data

- **Data:** PeMSD7, district 7 of California, workdays of May and June 2012, with 228 (M) or 1,026
  (L) stations; BJER4, 12 roads of the east ring road in Beijing, workdays of July and August 2014.
  The code uses 34 days for training, 5 for validation and 5 for the test.
- **Training:** squared error of the next step only, RMSprop with a rate of 0.001 that falls by 30%
  every 5 epochs, 50 windows per batch, 50 epochs. It took 272 s for 228 stations on a GTX 1080, a
  graph GRU 3,825 s; for 1,026 stations 1,927 s against 19,512 s.
- **PeMSD7(M)**, mean absolute error after 15, 30 and 45 minutes: 2.25, 3.03 and 3.57; graph GRU
  2.37, 3.31 and 4.01; LSTM 3.57, 3.94 and 4.16; first-order version 2.26, 3.09 and 3.79.
- **PeMSD7(L):** 2.37, 3.27 and 3.97; graph GRU 2.48, 3.43 and 4.12.
- **BJER4:** 3.78, 4.45 and 5.03; graph GRU 3.84, 4.62 and 5.32.
- **On METR-LA** it is behind DCRNN in the paper of Graph WaveNet: 2.88, 3.47 and 4.59 after 15, 30
  and 60 minutes, DCRNN 2.77, 3.15 and 3.60.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| STGCN(1st) | 2017 | one matrix instead of polynomials (`first_order` in the block) | — |
| Paper's sizes | 2017 | 16 features in the middle, 64 outside, two gates per block (`gated`) | — |
| ChebNet, GCN | 2016 | the graph convolutions alone, for data without time | [GCN](gcn.md) |
| DCRNN | 2017 | recurrent, directed roads, trained for the whole hour | [DCRNN](dcrnn.md) |
| Graph WaveNet | 2019 | convolutions with gaps, learned links, the whole hour at once | [Graph WaveNet](graph-wavenet.md) |
| GMAN | 2019 | attention over stations and over time | — |

## Lineage

- **Predecessors:** ChebNet and [GCN](gcn.md) for the graph; [ConvS2S](convs2s.md) for gated
  convolutions in place of recurrence; layer normalization and the shortcuts of [ResNet](resnet.md).
- **Compared with:** [DCRNN](dcrnn.md)'s idea in the form of a graph GRU, [LSTM](lstm.md) networks,
  ARIMA and linear models.
- **Successors:** [Graph WaveNet](graph-wavenet.md), which sees a longer past with fewer layers, and
  further graph networks for traffic such as GMAN.

## Strengths and weaknesses

### Strengths

- Fast to train and simple: convolutions, matrix products, one kind of normalization.
- More accurate than a graph GRU on the data of the paper.
- A forecast needs the distances only, no further facts about the roads.

### Weaknesses

- Trained for the next step only. Errors add up when it feeds itself: on METR-LA it is clearly
  behind DCRNN after an hour.
- For the same reason it is slow in use: 11.4 s for the validation data of METR-LA, Graph WaveNet
  2.3 s.
- Full matrices between all stations: the cost grows with the square of their number.
- Roads have no direction, and the links are fixed.
- Knows neither the time of day nor the day of the week.

## SiNND

```sinnd
import std.nn

layer RoadGraph(distance: [V, V]; width: float = 0.1, least: float = 0.5) -> (weight: [V, V]) {
    """
    Weights of the links between stations (Eq. 10): the bell curve exp(-d^2 / width) of the distance in units of 10,000,
    and 0 below `least` and on the diagonal.
    """
    near = exp(-(distance / 10000.0).^2 / width)
    index = arange(V)
    other = index .!= Unsqueeze(index, axis=1)
    weight = Where(And(near .>= least, other), near, 0.0)
}

layer Unit(; size: int) -> (y: [size, size]) {
    """The matrix with ones on the diagonal."""
    index = arange(size)
    y = Where(index .== Unsqueeze(index, axis=1), 1.0, 0.0)
}

layer Balanced(links: [V, V], degree: [V]) -> (y: [V, V]) {
    """D^-1/2 A D^-1/2 for the matrix D with `degree` on its diagonal; 0 for stations without a link."""
    scale = Where(degree .> 0.0, 1.0 ./ sqrt(max(degree, 1e-30)), 0.0)
    y = Unsqueeze(scale, axis=1) .* links .* scale
}

layer Widen(x: [N, C, S...]; out: int) -> (y: [N, out, S...]) {
    """Shortcut of the residual connections: as it is, filled up with zeros or squeezed by a convolution of size 1."""
    if C < out {
        y = Pad(x, pads=(0, 0, 0, 0, 0, out - C, 0, 0))
    } else if C > out {
        y = Conv(x; out, kernel=(1, 1), use_bias=false)
    } else {
        y = x
    }
}

layer TemporalConv(x: [N, C, T, V]; out: int, kernel: int = 3, gated: bool = true) -> (y: [N, out, T - kernel + 1, V]) {
    """Convolution over time without filling up. With `gated` a second output decides what passes (Eq. 7), else ReLU."""
    same = Widen(x; out)[:, :, kernel - 1:end]
    if gated {
        (value, gate) = Split(Conv(x; out=2out, kernel=(kernel, 1)), (out, out), axis=1)
        y = (value + same) .* sigmoid(gate)
    } else {
        y = ReLU(Conv(x; out, kernel=(kernel, 1)) + same)
    }
}

layer GraphConv(x: [N, C, T, V], graphs: [K, V, V]; out: int, K: int) -> (y: [N, out, T, V]) {
    """Graph convolution (Eq. 3 and 6): sums the inputs spread by each of the matrices T_k, with weights per matrix."""
    parts = for k in 0:K {
        yield x * graphs[k]
    }
    y = ReLU(Conv(Concat(parts..., axis=1); out, kernel=(1, 1)) + Widen(x; out))
}

layer StationNorm(x: [N, C, T, V]) -> (y: [N, C, T, V]) {
    """Layer normalization of every time step over all stations and features, with a scale and a shift for each."""
    h = LayerNorm(Rearrange(x, [N, C, T, V], [N, T, (V, C)]); eps=1e-6)
    y = Rearrange(h, [N, T, (V, C)], [N, C, T, V])
}

layer STConvBlock(x: [N, C, T, V], graphs: [K, V, V]; middle: int, out: int, kernel: int, K: int,
                  gated: bool) -> (y: [N, out, T - 2(kernel - 1), V]) {
    """Time, graph, time: the graph convolution works on few features (Eq. 8). `gated` is for the second one over time."""
    h = GraphConv(TemporalConv(x; out=middle, kernel), graphs; out=middle, K)
    y = StationNorm(TemporalConv(h; out, kernel, gated))
}

layer NextStep(x: [N, T, V], graphs: [K, V, V]; T: int, V: int, middle: (int...), widths: (int...), kernel: int, K: int,
               gated: bool) -> (y: [N, V]) {
    """Forecast of the next step: two blocks, a convolution over all steps that are left, a linear layer."""
    h = Unsqueeze(x, axis=1)
    for i in 0:len(widths) {
        h = STConvBlock(h, graphs; middle=middle[i], out=widths[i], kernel, K, gated)
    }
    let left = T - 2len(widths) * (kernel - 1)
    let width = widths[len(widths) - 1]
    h = StationNorm(TemporalConv(h; out=width, kernel=left))
    h = sigmoid(Conv(h; out=width, kernel=(1, 1)))
    param bias: [V]
    y = Conv(h; out=1, kernel=(1, 1), use_bias=false)[:, 0, 0] .+ bias
}

model STGCN(past: [N, window, stations], distance: [stations, stations];
            window: int = 12, stations: int = 228, horizon: int = 9, middle: (int...) = (32, 32),
            widths: (int...) = (64, 128), kernel: int = 3, order: int = 3, largest: float = 2.0,
            first_order: bool = false, gated: bool = false) -> (forecast: [N, horizon, stations]) {
    """
    Forecasts the speed at the stations of a road network from the scaled speeds of the last hour, in steps of 5 minutes.
    The network knows only the next step; its forecast is put behind the past to get the one after. `largest` is the
    largest eigenvalue of the graph's Laplacian. With `first_order` a single matrix takes the place of the polynomials.
    With `gated` the second convolution over time of a block has a gate as well, as in the paper but not in the code.
    """
    weight = RoadGraph(distance)
    unit = Unit(; size=stations)()
    let K = ifelse(first_order, 1, order)
    if first_order {
        looped = weight + unit
        graphs = Unsqueeze(unit + Balanced(looped, Sum(looped, axes=1)), axis=0)
    } else {
        degree = Sum(weight, axes=1)
        laplacian = (2.0 / largest) * Balanced(unit .* degree - weight, degree) - unit
        before = unit
        now = laplacian
        more = for k in 2:order {
            next = 2.0 * (laplacian * now) - before
            before = now
            now = next
            yield next
        }
        graphs = Stack(unit, laplacian, more..., axis=0)
    }
    seen = past
    steps = scan _ in arange(horizon) {
        next = NextStep(seen, graphs; T=window, V=stations, middle, widths, kernel, K, gated)
        seen = Concat(seen[:, 1:end], Unsqueeze(next, axis=1), axis=1)
        yield next
    }
    forecast = Rearrange(steps, [horizon, N, stations], [N, horizon, stations])
}
```

- **Fidelity:** faithful to the authors' TensorFlow code, here from the distances to the forecast.
  We trained a transcription with the settings of the code on PeMSD7(M). Errors after 15, 30 and 45
  minutes: 2.23, 3.02 and 3.60 for one random start, 2.24, 3.04 and 3.61 for another (paper: 2.25,
  3.03 and 3.57); first-order version 2.25, 3.06 and 3.66 (paper: 2.26, 3.09 and 3.79).
- **Export against transcription:** within 1.4e-4 for the trained weights of both versions (scaled
  speeds, nine rounds) and 3e-5 for random ones, with both kinds of graph, one or two blocks, other
  sizes and stations without a link.
- **Largest eigenvalue:** the code computes it for the graph; here it is the hyper-parameter
  `largest`. For PeMSD7(M) it is exactly 2, the default and the upper limit for any graph.
- **First order:** the code adds the values of the station itself once more to the matrix of Eq. 5;
  the block does the same.
- **Left out:** dropout, which the code switches off even in training, and the scaling of the
  speeds.
- **Std ops:** `exp`, `arange`, `Unsqueeze`, `Where`, `And`, `sqrt`, `max`, `Pad`, `Conv`, `Split`,
  `sigmoid`, `ReLU`, `Concat`, `LayerNorm`, `Rearrange`, `Sum`, `Stack`.
- **Local layers:** `RoadGraph`, `Unit`, `Balanced`, `Widen`, `TemporalConv`, `GraphConv`,
  `StationNorm`, `STConvBlock` and `NextStep`.
- **ONNX:** exports with `sinnd-onnx`: 52 nodes with one `Scan` loop over the 9 steps and 333,604
  parameters, as many as in the code.

## References

- **Paper:** Bing Yu, Haoteng Yin, Zhanxing Zhu, "Spatio-Temporal Graph Convolutional Networks: A
  Deep Learning Framework for Traffic Forecasting", IJCAI 2018, <https://arxiv.org/abs/1709.04875>
- **Code and data:** <https://github.com/VeritasYin/STGCN_IJCAI-18>
- **Reference implementation:** the code of the authors; a PyTorch version is
  <https://github.com/FelixOpolka/STGCN-PyTorch>
- **GMAN:** Chuanpan Zheng, Xiaoliang Fan, Cheng Wang, Jianzhong Qi, "GMAN: A Graph Multi-Attention
  Network for Traffic Prediction", AAAI 2020, <https://arxiv.org/abs/1911.08415>
