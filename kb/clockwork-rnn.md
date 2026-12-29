---
name: Clockwork RNN
aliases: [CW-RNN, Clockwork recurrent neural network]
authors: [Jan Koutník, Klaus Greff, Faustino Gomez, Jürgen Schmidhuber]
organization: [IDSIA, USI & SUPSI]
published: 2014-02-14
venue: ICML 2014
field: sequence
fields: [speech, audio, time-series]
tags: [rnn, recurrent, multi-timescale, clocked-updates, block-triangular, sequence-classification]
parameters:
  Word classifier, 102 units, 7 modules: 9.9K
  Sequence generator, 40 units, 9 modules: 971
sinnd: faithful
---

# Clockwork RNN

A simple recurrent network whose hidden layer is cut into modules that run at different clock rates:
module `i` updates only when its period `T_i` divides the time step and holds its state otherwise.
Because a module reads only itself and the slower modules, the recurrent matrix is block-triangular
and the network has fewer weights and fewer operations per step than an RNN of the same width, while
a whole hierarchy of time scales is available to the output.

## Purpose and applications

Built to bridge long time lags without the machinery of a gated cell: a module with period 64
changes once per 64 steps, so the gradient of a distant input flows back through few updates, and
the slow modules keep a coarse, long-lived context while the fast modules model the local detail.
The paper tests it on generation of an audio signal and on spoken word classification, where it
beats an SRN and an LSTM with the same number of weights.

## Key innovations

- **Clocked modules**: the hidden layer is partitioned into `g` modules of size `k`; module `i` is
  evaluated only at the steps `t` with `t mod T_i = 0` and keeps its previous activation otherwise,
  so each module integrates the input over its own horizon.
- **Exponential period series**: with `T_i = 2^(i-1)` the active modules are a contiguous prefix of
  the hidden vector at every step. The authors name linear, Fibonacci, logarithmic and random series
  as alternatives they did not test.
- **Block-triangular recurrent matrix**: module `i` receives connections from module `j` only if
  `T_j >= T_i`, so the blocks from faster to slower modules are zero. A full `n × n` recurrent
  matrix becomes `n²(g+1)/(2g)` weights, and a step evaluates only the block rows of the active
  modules: the paper's lower bound for the speed-up over an SRN of the same width is `g/4`.
- **No gates**: the recurrence stays a plain `tanh` layer trained by BPTT with Nesterov momentum,
  and the long memory comes from the clocks instead of from learned gates or a specialized cell.

## Architecture

The layer has an input, one hidden and an output layer as an SRN, but the hidden vector is split
into `g` modules of `k` neurons and the hidden and input weight matrices are partitioned into the
matching block rows `W_Hi` and `W_Ii`. At step `t` module `i` computes

`y_H,i(t) = f_H(W_Ii x(t) + Σ_{j >= i} W_Hij y_H,j(t−1) + b_i)` if `t mod T_i = 0`, else
`y_H,i(t) = y_H,i(t−1)`, and the output layer `y_O(t) = f_O(W_O y_H(t))` sees the whole hidden
vector. Reference variant: the largest spoken word classifier, 13 inputs, one hidden layer of 102
neurons in 7 modules with periods 1 to 64, softmax over 25 words.

| Stage | Operation | Output shape |
|---|---|---|
| Input | 12 MFCC channels plus energy per 10 ms frame | `[N, T, 13]` |
| Hidden | 7 modules of 14 or 15 `tanh` neurons with the periods 1, 2, 4, ..., 64 | `[N, T, 102]` |
| Output | softmax over the 25 words at the last frame | `[N, 25]` |

## Features

- Strictly causal and streaming: `O(n²)` weights and state, constant memory per step, no access to
  the past beyond the hidden vector.
- Only the active modules compute; with periods 1 to 64 about two of seven modules run per step on
  average, and the paper's bound for the speed-up is `g/4`.
- The periods, the number of modules and their sizes are chosen by hand; the lowest period may be
  greater than 1, which acts as a low-pass filter for noisy data.
- Trained like an SRN (BPTT, SGD with momentum). The LSTM of the comparison only worked well with a
  forget gate bias of 5.
- The state is piecewise constant, which makes the update pattern of the modules static and
  predictable but limits the work per step to whole modules.
- The smallest generator (100 weights) is about as good as the second largest LSTM (500 weights).

## Compute and data

- **Training data:** TIMIT utterances of 25 words that form five suffix clusters (making, walking,
  ...; biblical, cyclical, ...), seven speakers per word, 175 sequences (125 train, 50 test); frames
  of 12 MFCCs plus energy, sampled every 10 ms over a 25 ms window with pre-emphasis 0.97 and
  normalized per channel. Training adds Gaussian noise with standard deviation 0.6 to the inputs.
  The generation task uses five pieces of music of 320 samples each (7 ms at 44.1 kHz).
- **Training cost:** SGD with Nesterov-style momentum 0.9 and learning rate `3 × 10⁻⁴` for the
  words, weights drawn with a standard deviation of 0.1, hidden state zero, stop after five epochs
  without improvement on the training set (2,000 epochs for generation); every configuration is run
  100 times.
- **Results:** spoken word classification error 16.8 ± 3.5 % for the largest CW-RNN, against 34.2 ±
  5.6 % for the largest LSTM and 66.8 ± 4.7 % for the largest SRN; sequence generation of five
  320-step music excerpts without input, normalized MSE 0.007 ± 0.004 against 0.04 ± 0.01 for the
  LSTM and 0.46 ± 0.08 for the SRN.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| RNNs with multiple timescales (Alpay et al.) | 2016 | Studies recurrent layers whose parts work at different, partly learned timescales | — |
| Hierarchical multiscale RNN | 2016 | Boundary detectors decide when a layer updates, so the time scales are learned instead of fixed by a clock | — |
| Phased LSTM | 2016 | An LSTM with a time gate: a learned phase, period and duty cycle open the cell for a fraction of each period, also for irregularly sampled event streams | — |
| Skip RNN | 2018 | A learned binary gate skips the whole state update per step, with a budget on the update rate; the counterpart with a single clock for all units | — |

## Lineage

- **Predecessors:** [Simple recurrent network](elman-rnn.md) (the SRN it modifies),
  [Long short-term memory](lstm.md) (the gated cell it is compared against), NARX RNNs (extra
  recurrent connections with fixed delays).
- **Successors:** Phased LSTM, the hierarchical multiscale RNN and Skip RNN (learned updates).

## Strengths and weaknesses

### Strengths

- Fewer weights and fewer operations per step than an SRN of the same width, with a simple,
  gate-free recurrence that trains with plain BPTT.
- Long lags become short paths for the slow modules, which is enough to beat an LSTM of the same
  weight count on the paper's spoken word and generation tasks.
- The clock periods state the expected time scales explicitly, so the model is easy to size for a
  known sampling rate, and a module that is not active costs nothing.
- Works on a very small data set of 175 utterances, with a standard deviation of 3.5 points over 100
  random starts.

### Weaknesses

- Periods and module sizes are hyper-parameters, not learned; a bad choice of periods wastes
  capacity, and the paper only uses the exponential series.
- All neurons of a module share one rate, so a module cannot mix fast and slow units.
- A module only sees the input at its own ticks and gets nothing from the faster modules, so an
  input between the ticks never reaches the slow ones.
- It was only tested on two small tasks with networks of up to about 10,000 weights.
- Only a fraction of the state changes per step, which is awkward for dense matrix hardware that
  would rather update everything at once.

## SiNND

```sinnd
import std.nn

layer Clockwork(drive: [N, T, units]; units: int, modules: int) -> (y: [N, T, units]) {
    """
    Hidden layer in `modules` groups with the periods 1, 2, 4, ... (Eq. 1 to 4): a group computes a
    new state when its period divides the time step and keeps the old one otherwise. `drive` is the
    weighted input with the bias.
    """
    param recurrent_weight: [units, units]
    index = FloorDiv(arange(units) * modules, units)               # the group of every unit
    # a unit reads its own group and the slower ones; the blocks of the faster ones are zero
    connected = Unsqueeze(index, axis=1) .>= Unsqueeze(index, axis=0)
    weight = Where(connected, recurrent_weight, 0.0)
    active = Mod(Unsqueeze(arange(T), axis=1), 2.^index) .== 0
    h = zeros([N, units])
    y = scan (drive_t, active_t) in (drive, Expand(active, [N, T, units])), axis=1 {
        h = Where(active_t, tanh(drive_t + h * weight), h)
        yield h
    }
}

model ClockworkRNN(frames: [N, T, 13]; units: int = 102, modules: int = 7, classes: int = 25)
    -> (prob: [N, classes]) {
    """The largest word classifier of section 4.2: 13 channels per frame, 25 spoken words."""
    h = Clockwork(Linear(frames, out=units); units, modules)
    prob = Softmax(Linear(h[:, end - 1], out=classes))
}

model ClockworkGenerator(; length: int = 320, units: int = 40, modules: int = 9)
    -> (signal: [length]) {
    """The largest generator of section 4.1: no input, the weights store a piece of music."""
    param bias: [units]
    h = Clockwork(Expand(bias, [1, length, units]); units, modules)
    signal = Reshape(Linear(h, out=1), [length])
}
```

- **Fidelity:** faithful: Eq. 1 to 4 with the largest network of each experiment. `ClockworkRNN` has
  9,949 weights and `ClockworkGenerator` 971, the paper's 10k and 1k; the counts of all other sizes
  in its Tables 1 and 2 fit as well. The export has 14,407 and 1,681, since it also stores the
  blocks from faster to slower modules, which are multiplied by zero. The paper divides 102 units
  "evenly" into seven modules; the block makes them 14 or 15 units wide. The time starts at 0, so
  all modules run in the first step. The block computes every module in every step and then keeps or
  replaces its state, which gives the same result without the saving of time. Left out: the noise
  and the stopping rule of the training.
- **Std ops:** `FloorDiv`, `arange`, `Unsqueeze`, `Where`, `Mod`, `zeros`, `Expand`, `tanh`,
  `Linear`, `Softmax`, `Reshape`.
- **Local layers:** `Clockwork`: the std op `RNN` neither keeps states nor leaves out blocks of its
  matrix.
- **ONNX:** both models export with `sinnd-onnx` (41 and 33 nodes, one `Scan` each). With random
  weights they agree within 1e-7 with a version that computes only the active modules from their own
  blocks, for 1, 35, 130 and 320 steps.

## References

- **Paper:** Jan Koutník, Klaus Greff, Faustino Gomez, Jürgen Schmidhuber, "A Clockwork RNN", ICML
  2014. <https://arxiv.org/abs/1402.3511>, <http://proceedings.mlr.press/v32/koutnik14.pdf>
- **Code:** none published with the paper.
- **Reference implementation:** flandolfi, `clockwork-rnn` (Keras),
  <https://github.com/flandolfi/clockwork-rnn>; the NumPy reference of the `schmidhuber-problems`
  collection, <https://github.com/cybertronai/schmidhuber-problems/tree/main/clockwork-rnn>
- **Further reading:** Tayfun Alpay, Stefan Heinrich, Stefan Wermter, "Learning Multiple Timescales
  in Recurrent Neural Networks", ICANN 2016, <https://doi.org/10.1007/978-3-319-44778-0_16>;
  Junyoung Chung, Sungjin Ahn, Yoshua Bengio, "Hierarchical Multiscale Recurrent Neural Networks",
  <https://arxiv.org/abs/1609.01704>; Daniel Neil, Michael Pfeiffer, Shih-Chii Liu, "Phased LSTM:
  Accelerating Recurrent Network Training for Long or Event-based Sequences", NIPS 2016,
  <https://arxiv.org/abs/1610.09513>; Víctor Campos et al., "Skip RNN: Learning to Skip State
  Updates in Recurrent Neural Networks", ICLR 2018, <https://arxiv.org/abs/1708.06834>
