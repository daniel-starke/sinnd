---
name: DCRNN
aliases: [Diffusion Convolutional Recurrent Neural Network, DCGRU]
authors: [Yaguang Li, Rose Yu, Cyrus Shahabi, Yan Liu]
organization: [University of Southern California, California Institute of Technology]
published: 2017-07-06
venue: ICLR 2018
field: time-series
fields: [graph]
tags: [forecasting, spatio-temporal, traffic, graph, graph-convolution, diffusion, rnn, gru, encoder-decoder, scheduled-sampling]
parameters:
  DCRNN (any number of sensors): 372K
compute:
  DCRNN (207 sensors): 987 MMACs @ 12 steps back, 12 ahead
  DCRNN (325 sensors): 1.55 GMACs @ 12 steps back, 12 ahead
license: MIT
sinnd: faithful
---

# DCRNN

DCRNN forecasts the traffic at all sensors of a road network. It is an encoder-decoder made of GRU
cells, in which every matrix product also mixes in the values of sensors up and down the road. It
was the first strong model of its kind, and its two data sets are the standard test for traffic to
this day.

## Purpose and applications

Traffic at one sensor depends on the sensors around it, and "around" follows the roads: two sensors
on opposite lanes can be a few meters apart and show very different speeds. Earlier neural networks
looked at each sensor alone or put them on a grid like the pixels of an image. The graph
convolutions of the time only handled links without a direction.

DCRNN describes traffic as something that spreads along directed roads. The task in the paper is to
forecast the speed for the next hour from the last hour, in steps of 5 minutes.

A version for large networks forecasts all 11,160 sensors on the highways of California: the network
is cut into parts that share one model. The README also lists uses for air quality, brain activity
and the load of computer networks.

## Key innovations

- **Diffusion convolution**: a value walks along the roads for a few random steps, each road taken
  with a probability that falls with its length. The layer has separate weights for the values after
  0, 1, 2, ... steps. The cost grows with the number of roads only, not with the square of the
  number of sensors.
- **Both directions**: a second walk goes against the traffic. So the model sees a jam ahead as well
  as a wave of cars from behind.
- **DCGRU**: a GRU cell whose matrix products are replaced by diffusion convolutions. All sensors
  share the weights.
- **Scheduled sampling for forecasts**: in training the decoder reads the true last value at first
  and its own forecast more and more often. It learns to cope with its own errors, which helps most
  for the far steps.

## Architecture

Reference variant: METR-LA, 207 sensors, 1,722 roads (counting one from each sensor to itself), one
hour back, one hour ahead.

| Stage | Operation | Output shape |
|---|---|---|
| Input | scaled speed and time of day, 12 steps | `[N, 12, 207, 2]` |
| Shares of the roads | weight of a road divided by the sum of all that leave the sensor, or reach it | `[1722]` twice |
| Encoder | two DCGRU layers with 64 features read the past step by step | two states `[N, 207, 64]` |
| Decoder | two DCGRU layers start from these states and from a first input of 0 | `[N, 207, 64]` per step |
| Output | linear layer without bias; the forecast is the next input | `[N, 12, 207, 1]` |

**One diffusion convolution** joins the input and the state of every sensor, takes two steps with
the traffic and two against it, and adds up five linear layers: one for the values themselves and
one for each step. A cell has two of them, one for both gates and one for the new content.

**The code differs from Eq. 2** in two points, and the released weights need both. Step 2 is not the
plain second step but `2 P(P x) - x`, the recursion of the Chebyshev polynomials. And the second
walk does not start from `x` but from the result of the first step of the first walk.

## Features

- **Any road network:** the weights do not depend on the number of sensors, so a trained model can
  be run on another graph.
- **Input:** speed and time of day; the code can add the day of the week.
- **Horizon:** the decoder can run for any number of steps; it was trained for 12.
- **Gaps:** missing readings are stored as 0 and are left out of the loss and the scores, but the
  network does see the zeros.
- **Checkpoints:** the authors released weights for Los Angeles and the Bay Area.

## Compute and data

- **Data:** METR-LA, 207 loop detectors on the highways of Los Angeles, March to June 2012, 6.5
  million readings; PEMS-BAY, 325 sensors in the Bay Area, January to May 2017, 16.9 million
  readings. 70% for training, 10% for validation, 20% for the test. The weight of a road is a bell
  curve of its length, short weights are cut off.
- **Training:** mean absolute error, Adam with a rate of 0.01 that is divided by 10 after 20, 30, 40
  and 50 epochs, 64 windows per batch, up to 100 epochs. An epoch takes about 5 minutes for METR-LA
  and 13 for PEMS-BAY on one GTX 1080 Ti.
- **METR-LA**, mean absolute error after 15, 30 and 60 minutes: 2.77, 3.15 and 3.60; an LSTM without
  the graph 3.44, 3.77 and 4.37. After a fix in the code the README reports 2.67, 3.08 and 3.56.
- **PEMS-BAY:** 1.38, 1.74 and 2.07; LSTM 2.05, 2.20 and 2.37. After the fix 1.31, 1.66 and 1.98.
- **Directed roads count:** the same network with undirected roads and ChebNet's convolution has
  2.80, 3.24 and 3.81 on METR-LA.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| DCRNN-UniConv, DCRNN-NoConv | 2017 | only the walk with the traffic, or no walk at all; both worse | — |
| GCRNN | 2017 | undirected roads and Chebyshev polynomials of the Laplacian | — |
| DCRNN-SEQ | 2017 | trained without scheduled sampling; falls behind for far steps | — |
| DCRNN in parts | 2019 | large networks cut into parts with shared weights | — |
| STGCN | 2017 | convolutions over time instead of a GRU | [STGCN](stgcn.md) |
| Graph WaveNet | 2019 | convolutions over time, learned links, the whole hour at once | [Graph WaveNet](graph-wavenet.md) |
| AGCRN | 2020 | recurrent, with learned links and weights of its own for each sensor | — |

## Lineage

- **Predecessors:** [sequence to sequence](seq2seq.md) learning and the [GRU](gru.md); ChebNet and
  [GCN](gcn.md) for convolutions on graphs; diffusion-convolutional networks (Atwood and Towsley)
  for the walk; scheduled sampling from language models (Bengio et al.); [ConvLSTM](convlstm.md) has
  the same idea for images.
- **Compared with:** ARIMA, vector autoregression, support vector regression and [LSTM](lstm.md)
  networks.
- **Successors:** [Graph WaveNet](graph-wavenet.md) took over data, tests and the diffusion
  convolution, and most later traffic models its data and split.

## Strengths and weaknesses

### Strengths

- Uses the direction and the length of roads.
- Small, and the number of weights does not grow with the network.
- Strong for the far steps, thanks to scheduled sampling.
- Released weights and data; the results can be checked.

### Weaknesses

- Slow: 24 steps one after the other. Graph WaveNet needs an eighth of the time for a forecast.
- Needs a graph with distances. Links that are not in it are not found.
- The graph is the same at all times, a closed road is not noticed.
- Training can blow up; the README advises to restart from the last good state or to lower the rate
  earlier.
- Paper and code differ in the convolution, so a version written after the paper does not fit the
  released weights.

## SiNND

```sinnd
import std.nn

layer Walk(x: [N, V, C], @dtype(:int64) from: [E], @dtype(:int64) to: [E], share: [E]) -> (y: [N, V, C]) {
    """One step of a random walk: every road carries a share of the values at its start to its end."""
    y = SegmentReduce(Gather(x, from, axis=1) .* Unsqueeze(share, axis=1), to; size=V, axis=1)
}

layer Diffusion(x: [N, V, C], @dtype(:int64) from: [E], @dtype(:int64) to: [E], share: [E]; out: int, steps: int)
    -> (y: [N, V, out], before: [N, V, C]) {
    """
    The values after 1 to `steps` steps of a walk, each with weights of its own. As in the authors' code, step k is the
    Chebyshev polynomial 2 P x_(k-1) - x_(k-2) and not the plain power of Eq. 2. Also returns the values before the last.
    """
    before = x
    now = Walk(x, from, to, share)
    y = Linear(now; out, use_bias=false)
    for k in 2:steps + 1 {
        next = 2.0 * Walk(now, from, to, share) - before
        y = y + Linear(next; out, use_bias=false)
        before = now
        now = next
    }
}

layer DiffusionConvolution(x: [N, V, C], @dtype(:int64) src: [E], @dtype(:int64) dst: [E], outflow: [E], inflow: [E];
                           out: int, steps: int = 2) -> (y: [N, V, out]) {
    """
    Diffusion convolution (Eq. 2): a sensor hears from the sensors upstream and, by the walk in the other direction, from
    those downstream. In the code the second walk starts from what the first one leaves behind, not from `x`.
    """
    own = Linear(x; out)
    (with_traffic, rest) = Diffusion(x, src, dst, outflow; out, steps)
    (against_traffic, _) = Diffusion(rest, dst, src, inflow; out, steps)
    y = own + with_traffic + against_traffic
}

layer DCGRU(x: [N, V, C], states: [layers, N, V, hidden], @dtype(:int64) src: [E], @dtype(:int64) dst: [E],
            outflow: [E], inflow: [E]; layers: int, hidden: int, steps: int)
    -> (y: [N, V, hidden], new: [layers, N, V, hidden]) {
    """One time step of stacked GRU cells whose matrix products are diffusion convolutions (section 2.3)."""
    y = x
    parts = for i in 0:layers {
        h = states[i]
        gates = sigmoid(DiffusionConvolution(Concat(y, h, axis=2), src, dst, outflow, inflow; out=2hidden, steps))
        (reset, keep) = Split(gates, (hidden, hidden), axis=2)
        fresh = tanh(DiffusionConvolution(Concat(y, reset .* h, axis=2), src, dst, outflow, inflow; out=hidden, steps))
        y = keep .* h + (1.0 - keep) .* fresh
        yield y
    }
    new = Stack(parts..., axis=0)
}

model DCRNN(x: [N, T, V, features], @dtype(:int64) src: [E], @dtype(:int64) dst: [E], weight: [E];
            features: int = 2, targets: int = 1, horizon: int = 12, layers: int = 2, hidden: int = 64, steps: int = 2)
    -> (y: [N, horizon, V, targets]) {
    """
    Forecasts the speed at all sensors of a road network. `x` holds the last hour in steps of 5 minutes: the scaled speed
    and the time of day from 0 to 1. The roads lead from `src` to `dst`, and `weight` falls with their length; the road
    from a sensor to itself has weight 1. An encoder reads the past, a decoder writes the next hour step by step.
    """
    outflow = weight ./ Gather(SegmentReduce(weight, src; size=V), src)
    inflow = weight ./ Gather(SegmentReduce(weight, dst; size=V), dst)
    states = zeros([layers, N, V, hidden])
    scan now in x, axis=1 {
        (_, states) = DCGRU(now, states, src, dst, outflow, inflow; layers, hidden, steps)
    }
    last = zeros([N, V, targets])
    steps_ahead = scan _ in arange(horizon) {
        (h, states) = DCGRU(last, states, src, dst, outflow, inflow; layers, hidden, steps)
        last = Linear(h; out=targets, use_bias=false)
        yield last
    }
    y = Rearrange(steps_ahead, [horizon, N, V, targets], [N, horizon, V, targets])
}
```

- **Fidelity:** faithful to the authors' TensorFlow code. We ran a transcription with the released
  weights over the whole test data. METR-LA after 15, 30 and 60 minutes: 2.66, 3.06 and 3.54
  (README: 2.67, 3.08, 3.56). PEMS-BAY: 1.31, 1.64 and 1.96 (README: 1.31, 1.66, 1.98).
- **Export against transcription:** on 96 windows of each test set with the released weights within
  6e-5 (scaled speeds), and within 2e-6 for random weights with one to three layers and steps.
- **Left out:** scheduled sampling, which is for training only; the scaling of the speed, which uses
  mean and deviation of the training data; the code's options for undirected roads, one direction
  and gates without a graph.
- **Std ops:** `SegmentReduce`, `Gather`, `Unsqueeze`, `Linear`, `sigmoid`, `Concat`, `Split`,
  `tanh`, `Stack`, `zeros`, `arange`, `Rearrange`.
- **Local layers:** `Walk`, `Diffusion`, `DiffusionConvolution` and `DCGRU`.
- **ONNX:** exports with `sinnd-onnx`: 28 nodes with two `Scan` loops and 372,352 parameters, as
  many as in the released checkpoint. `SegmentReduce` becomes `ScatterND` with a sum; onnxruntime
  1.32 computes it correctly only on a single thread.

## References

- **Paper:** Yaguang Li, Rose Yu, Cyrus Shahabi, Yan Liu, "Diffusion Convolutional Recurrent Neural
  Network: Data-Driven Traffic Forecasting", ICLR 2018, <https://arxiv.org/abs/1707.01926>
- **Code and weights:** <https://github.com/liyaguang/DCRNN>
- **Reference implementation:** PyTorch version named in the README,
  <https://github.com/chnsh/DCRNN_PyTorch>
- **DCRNN in parts:** Tanwi Mallick, Prasanna Balaprakash, Eric Rask, Jane Macfarlane,
  "Graph-Partitioning-Based Diffusion Convolutional Recurrent Neural Network for Large-Scale Traffic
  Forecasting", 2019, <https://arxiv.org/abs/1909.11197>
- **AGCRN:** Lei Bai, Lina Yao, Can Li, Xianzhi Wang, Can Wang, "Adaptive Graph Convolutional
  Recurrent Network for Traffic Forecasting", NeurIPS 2020, <https://arxiv.org/abs/2007.02842>
