---
name: Convolutional LSTM Network
aliases: [ConvLSTM, Convolutional LSTM, ConvLSTM network]
authors: [Xingjian Shi, Zhourong Chen, Hao Wang, Dit-Yan Yeung, Wai-kin Wong, et al.]
organization: [Hong Kong University of Science and Technology, Hong Kong Observatory]
published: 2015-06-13
venue: NIPS 2015
field: sequence
fields: [vision/video, time-series]
tags: [convlstm, recurrent, lstm, convolutional, spatiotemporal, nowcasting, video-prediction]
parameters:
  Moving MNIST, 2 layers, 128 states: 10.0M
  Moving MNIST, 3 layers, 128-64-64: 7.6M
sinnd: faithful
---

# Convolutional LSTM Network

A recurrent layer whose input-to-state and state-to-state transitions are convolutions instead of
matrix products, so the gates and the state keep the spatial layout of the input. Stacked into an
encoding-forecasting network it reads a sequence of maps and predicts the next ones, which turned
precipitation nowcasting into a spatiotemporal sequence forecasting problem that a network learns
end to end.

## Purpose and applications

A fully connected LSTM sees a frame as one vector: it learns one weight per pixel pair, discards the
neighbourhood structure that makes a rain field or a moving digit coherent, and has too many
redundant parameters for spatial data. Extrapolation by optical flow, the usual answer for radar
nowcasting at the time (such as the ROVER algorithm), separates the flow estimation from the
advection and cannot be trained end to end.

ConvLSTM replaces the two matrix products of the FC-LSTM by convolutions over 3-D tensors and keeps
everything else of the cell, so neighbouring cells interact through the kernel and the number of
parameters depends on the kernel rather than on the grid. The paper formulates precipitation
nowcasting as predicting a fixed-length future sequence from a sequence of observed radar maps,
builds a radar echo dataset and beats both the FC-LSTM and ROVER on it. The layer became the
standard recurrent building block for spatiotemporal data: video prediction, action recognition on
top of convolutional features, traffic and weather forecasting, and the encoder-decoder networks
that followed.

## Key innovations

- **Convolutional LSTM cell**: `i`, `f`, `o` and the cell candidate are convolutions of the input
  and the previous state, `C` and `H` are spatial maps, and the Hadamard products act per cell, so a
  cell's new state depends on the local neighbourhood of the previous one. A 1×1 state-to-state
  kernel reduces the cell to a per-position FC-LSTM.
- **Zero-padded states as the outside world**: padding the state before the convolution lets the
  boundary cells see a different outside from the interior, which is what a bouncing digit or a rain
  field entering the region needs.
- **Encoding-forecasting structure**: an encoding stack condenses the observed sequence into its
  last states, a forecasting stack continues from copies of those states without further input, and
  one 1×1 convolution over the concatenated forecasting states produces each predicted map.
- **The kernel of the state transition matters**: a 1×1 state-to-state kernel does not grow the
  receptive field with time and is about 1,050 (two layers) and 560 (three layers) worse in
  cross-entropy than 5×5 kernels at a similar parameter count, while deeper stacks with fewer states
  do better than a wide one.

## Architecture

The reference setting is the Moving-MNIST model of section 4.1: 10 input frames, 10 predicted
frames, a 64×64 frame folded into 16×16 cells of 4×4 patch measurements (Fig. 1), two ConvLSTM
layers of 128 states with 5×5 kernels in the encoding network, the same two layers in the
forecasting network, and one 1×1 convolution for the output (Fig. 3).

| Stage | Operation | Output shape |
|---|---|---|
| Input | 10 observed frames, each folded into 4×4 patches | `[N, 10, 16, 16, 16]` |
| Encoding | ConvLSTM layer over the time axis, 128 states, 5×5 kernels | `[N, 10, 128, 16, 16]` |
| Encoding | second ConvLSTM layer over the first layer's states | `[N, 10, 128, 16, 16]` |
| Copy | last `H` and `C` of both layers initialize the forecasters | `[N, 128, 16, 16]` |
| Forecasting | ConvLSTM layer driven by its copied state only | `[N, 10, 128, 16, 16]` |
| Forecasting | ConvLSTM layer over the first forecaster's states | `[N, 10, 128, 16, 16]` |
| Readout | 1×1 convolution over the concatenated forecasting states, sigmoid | `[N, 10, 16, 16, 16]` |
| Output | predicted frames, patches unfolded | `[N, 10, 1, 64, 64]` |

## Features

- The layer accepts grids of any spatial size and any number of input channels; the state has the
  same layout as the input, so a layer can be stacked on any convolutional feature map.
- Streaming and causal: one (`H`, `C`) pair per cell, a constant cost per frame and the same weights
  at every step; the sequence length is a property of the input, not of the network.
- All spatial positions share the cell's weights, and the receptive field of a state grows with
  every step when the state-to-state kernel is larger than 1×1.
- Training is plain back-propagation through time; the paper trains with RMSProp, a learning rate of
  `10⁻³`, decay 0.9 and early stopping.
- No pre-trained weights are known; the experiments used Theano.

## Compute and data

- **Training data:** Moving-MNIST sequences of 20 frames (10 input, 10 prediction) with two
  handwritten digits bouncing in a 64×64 patch, drawn from a 500-digit subset of MNIST, start
  position and direction uniform, speed in `[3, 5)`; 15,000 sequences split into 10,000 training,
  2,000 validation and 3,000 test sequences. Out-of-domain runs use three digits from a disjoint
  500-digit subset.
- **Training cost:** one NVIDIA K20 GPU; the paper reports no wall-clock figure.
- **Results:** Moving MNIST, average cross-entropy per sequence: ConvLSTM(5×5)-5×5-128-5×5-128
  3,733.56 and the 3-layer 128-64-64 3,670.85, against 3,887.94 for one layer of 256 states,
  4,832.49 for the FC-LSTM-2048-2048 and 4,782.84 / 4,231.50 for the 9×9-input, 1×1-state variants.
  Radar echo dataset (2-layer, 64 states, 3×3 kernels, 5 frames in, 15 out, averaged over the 15
  steps): Rainfall-MSE 1.420, CSI 0.577, FAR 0.195, POD 0.660, correlation 0.908, against 1.684,
  0.522, 0.301, 0.642 and 0.850 for ROVER2, the best variant of ROVER, and 1.865, 0.286, 0.335,
  0.351 and 0.774 for the FC-LSTM-2000-2000.
- **Radar data:** the three years of Hong Kong weather radar 2011-2013, the 97 rainiest days, one
  frame every 6 minutes; intensities normalized to gray levels, cropped to the central 330×330
  region, disk-filtered (radius 10) and resized to 100×100, patch size 2; 8,148 training, 2,037
  validation and 2,037 test sequences of 20 frames.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| ConvGRU | 2015 | gated recurrent unit with convolutions in place of the LSTM cell: reset and update gates, no separate cell state | — |
| PredRNN | 2017 | adds a spatiotemporal memory that every layer reads and writes, passed down the stack as well as through time | — |
| PredRNN++ | 2018 | gradient highway and a causal LSTM cell for deeper stacks and longer horizons | — |
| TrajGRU | 2017 | learns the sampling locations of the recurrent convolution from the input (flow-like, location-variant), the successor model of the nowcasting benchmark | — |

## Lineage

- **Predecessors:** [Long short-term memory](lstm.md), whose cell this keeps including the peephole
  connections; the future-predictor LSTM encoder-decoder of Srivastava, Mansimov and Salakhutdinov
  (2015), whose structure and training scheme the paper follows; fully convolutional networks, which
  established spatial maps as layer states.
- **Successors:** ConvGRU and the gated convolutional recurrences, PredRNN and its spatiotemporal
  memory, TrajGRU and the precipitation nowcasting benchmark.

## Strengths and weaknesses

### Strengths

- Spatial structure is preserved end to end: neighbouring cells share the kernel, the receptive
  field grows with depth and time, and boundaries can be treated differently through padding.
- Few parameters per unit of state: the 2-layer Moving-MNIST model has 10.0M parameters against
  142.7M for the FC-LSTM baseline, which is worse, and the 3-layer model is better still with 7.6M.
- Trains with plain BPTT and RMSProp, needs no auxiliary loss, and beats the optical-flow
  extrapolation on every nowcasting metric the paper reports. The authors name the boundaries, where
  clouds enter the map, as one reason.
- The cell is a drop-in replacement for an LSTM cell on any grid, which is why it spread beyond
  weather into video and spatiotemporal forecasting.

### Weaknesses

- The recurrence is sequential in time, so training over long sequences is slow and cannot be
  parallelized like attention over the same axis.
- Blurred multi-step predictions: beyond a few frames the model averages over plausible futures, an
  effect the paper attributes to the uncertainty of the task.
- The 5×5 state-to-state kernel is a hand-chosen locality; large motions need larger kernels or
  learned sampling (TrajGRU).
- The cell sees only its neighbourhood in one step; information crosses the map over several steps
  and layers.

## SiNND

```sinnd
import std.nn

layer ConvLSTMCell(h: [N, hidden, H, W], c: [N, hidden, H, W], x: [N, C, H, W] = nothing;
                   hidden: int, kernel: int, state_kernel: int)
    -> (h_next: [N, hidden, H, W], c_next: [N, hidden, H, W]) {
    """
    Eq. 3: an LSTM cell whose matrix products are convolutions. The gates also see the cell state
    of their own unit. The first forecasting layer has no input `x`.
    """
    param peephole_i: [hidden, 1, 1]
    param peephole_f: [hidden, 1, 1]
    param peephole_o: [hidden, 1, 1]
    a = Conv(h; out=4 * hidden, kernel=(state_kernel, state_kernel), pad=:same)
    if !isnothing(x) {
        a = a + Conv(x; out=4 * hidden, kernel=(kernel, kernel), pad=:same, use_bias=false)
    }
    (i, f, g, o) = Split(a, (hidden, hidden, hidden, hidden), axis=1)
    i = sigmoid(i + c .* peephole_i)
    f = sigmoid(f + c .* peephole_f)
    c_next = f .* c + i .* tanh(g)
    o = sigmoid(o + c_next .* peephole_o)
    h_next = o .* tanh(c_next)
}

layer EncodingLayer(x: [N, T, C, H, W]; hidden: int, kernel: int, state_kernel: int)
    -> (states: [N, T, hidden, H, W], h: [N, hidden, H, W], c: [N, hidden, H, W]) {
    """Reads the observed frames, or the states of the layer below, from zero states."""
    h = zeros([N, hidden, H, W])
    c = zeros([N, hidden, H, W])
    states = scan x_t in x, axis=1 {
        (h, c) = ConvLSTMCell(h, c, x_t; hidden, kernel, state_kernel)
        yield h
    }
}

layer ForecastingLayer(h: [N, hidden, H, W], c: [N, hidden, H, W], x: [N, T, C, H, W] = nothing;
                       hidden: int, kernel: int, state_kernel: int, steps: int)
    -> (states: [N, steps, hidden, H, W]) {
    """
    Continues from the last states of the encoding layer. The first layer has no input, the others
    read the states of the layer below.
    """
    let cell = ConvLSTMCell(; hidden, kernel, state_kernel)
    if isnothing(x) {
        states = scan i in arange(steps) {
            (h, c) = cell(h, c)
            yield h
        }
        states = Rearrange(states, [S, N, B...], [N, S, B...])
    } else {
        states = scan x_t in x, axis=1 {
            (h, c) = cell(h, c, x_t)
            yield h
        }
    }
}

model ConvLSTM(frames: [N, T, 1, 64, 64]; steps: int = 10, patch: int = 4,
               hidden: (int...) = (128, 128), kernel: int = 5, state_kernel: int = 5)
    -> (forecast: [N, steps, 1, 64, 64]) {
    """
    The two-layer Moving-MNIST model of section 4.1: `T` observed frames, `steps` predicted ones.
    Every forecasting layer continues from the last states of its encoding layer.
    """
    let P = patch
    let Q = patch
    x = Rearrange(frames, [N, T, 1, (H, P), (W, Q)], [N, T, (P, Q), H, W])
    (last_h, last_c) = for width in hidden {
        (x, h, c) = EncodingLayer(x; hidden=width, kernel, state_kernel)
        yield (h, c)
    }
    y = ForecastingLayer(last_h[0], last_c[0]; hidden=hidden[0], kernel, state_kernel, steps)
    all_states = y
    for i in 1:len(hidden) {
        y = ForecastingLayer(last_h[i], last_c[i], y; hidden=hidden[i], kernel, state_kernel, steps)
        all_states = Concat(all_states, y, axis=2)
    }
    maps = Rearrange(all_states, [N, S, F, H, W], [(N, S), F, H, W])
    patches = sigmoid(Conv(maps; out=patch * patch, kernel=(1, 1)))
    forecast = Rearrange(patches, [(N, steps), (P, Q), H, W], [N, steps, 1, (H, P), (W, Q)])
}
```

- **Fidelity:** faithful: Eq. 3 with its peephole terms and the Moving-MNIST model of section 4.1 as
  the encoding-forecasting structure of Fig. 3. The parameter counts of all five networks in Table 1
  confirm the reading: 10,042,896 with the defaults, and exactly the published numbers for
  `hidden=(256,)`, `hidden=(128, 64, 64)` and `kernel=9` with `state_kernel=1`. They show that the
  first forecasting layer has no input, that every other layer reads the states of the layer below,
  and that a peephole weight belongs to a channel, not to a cell of the grid. The sigmoid at the
  output is an assumption: the paper does not mention it, but its cross-entropy needs values between
  0 and 1. The radar model has `patch=2`, `hidden=(64, 64)`, 3×3 kernels and `steps=15` on maps of
  100×100. Left out: training.
- **Std ops:** `Conv`, `Split`, `sigmoid`, `tanh`, `zeros`, `arange`, `Rearrange`, `Concat`.
- **Local layers:** `ConvLSTMCell` (Eq. 3), `EncodingLayer` and `ForecastingLayer`.
- **ONNX:** exports with `sinnd-onnx` (42 nodes, one `Scan` per layer). No weights were released.
  With random weights the export agrees with a PyTorch transcription of Eq. 3 and Fig. 3 within
  2e-7, for 3 and 10 observed frames and for two and three layers.

## References

- **Paper:** Xingjian Shi, Zhourong Chen, Hao Wang, Dit-Yan Yeung, Wai-kin Wong, Wang-chun Woo,
  "Convolutional LSTM Network: A Machine Learning Approach for Precipitation Nowcasting", NIPS 2015.
  <https://arxiv.org/abs/1506.04214>
- **Code:** the paper's implementation is Theano and was not released; a widely used PyTorch cell is
  <https://github.com/ndrplz/ConvLSTM_pytorch> (MIT).
- **Reference implementation:** a PyTorch cell that restores the peephole terms of Eq. 3,
  <https://github.com/KL4805/ConvLSTM-Pytorch>.
- **Further reading:** Nicolas Ballas, Li Yao, Chris Pal, Aaron Courville, "Delving Deeper into
  Convolutional Networks for Learning Video Representations", ICLR 2016,
  <https://arxiv.org/abs/1511.06432>; Xingjian Shi, Zhihan Gao, Leonard Lausen, Hao Wang, Dit-Yan
  Yeung, Wai-kin Wong, Wang-chun Woo, "Deep Learning for Precipitation Nowcasting: A Benchmark and A
  New Model", NIPS 2017, <https://arxiv.org/abs/1706.03458>; Yunbo Wang, Mingsheng Long, Jianmin
  Wang, Zhifeng Gao, Philip S. Yu, "PredRNN: Recurrent Neural Networks for Predictive Learning using
  Spatiotemporal LSTMs", NIPS 2017.
