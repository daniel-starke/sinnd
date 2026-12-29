---
name: Legendre Memory Unit
aliases: [LMU, Legendre Memory Units]
authors: [Aaron R. Voelker, Ivana Kajić, Chris Eliasmith]
organization: [Centre for Theoretical Neuroscience, University of Waterloo, Applied Brain Research]
published: 2019-12
venue: NeurIPS 2019
field: sequence
fields: [language, time-series]
tags: [rnn, recurrent, linear-memory, legendre-polynomials, delay-network, orthogonal-projection, continuous-time, streaming, permuted-mnist, mackey-glass, neuromorphic]
parameters:
  psMNIST (212 units, 256 memory): 102K
license: Applied Brain Research Open License (non-commercial and small business use)
sinnd: faithful
---

# Legendre Memory Unit

A recurrent cell whose memory is a fixed linear dynamical system, derived rather than learned: `d`
coupled ODEs project the sliding input window onto the shifted Legendre polynomials, and a small
nonlinear hidden state reads that projection and writes back into it. Because the matrices come from
a delay line, the cell holds 100,000-step dependencies with a few hundred state variables and
converges in a handful of epochs, which made it the state of the art among RNNs on permuted
sequential MNIST. HiPPO generalized its derivation and led to the state-space models.

## Purpose and applications

Recurrent memory fails on long sequences: an [LSTM](lstm.md) forgets beyond roughly 500 to 1,000
steps, and non-saturating units such as the [IndRNN](indrnn.md) reach 2,000 to 5,000 before training
becomes unstable (§1). They also tie the size of the memory to the size of the nonlinear state.
Signals in continuous time have no such bound — a sensor stream never ends — and a network that
filters them should keep a fixed window of the past in a form it can read at any scale.

The Legendre Memory Unit answers with a memory taken from neuroscience: the delay network of Voelker
and Eliasmith (2018), a spiking circuit that approximates a delay line `e^(-θs)` with `d` coupled
integrators derived from Padé approximants of the delay (§2, §4). The LMU puts that memory inside a
deep-learning cell, decouples the `d` linear memory variables from `n` nonlinear hidden units, and
learns only the encoders into the memory and the kernels that read it. The paper demonstrates it on
a capacity task with delays of 100,000 steps, on permuted sequential MNIST, and on chaotic
Mackey-Glass prediction, and sketches a spiking implementation on Loihi and Braindrop (§5).

## Key innovations

- **A memory derived from the ideal delay line** (§2, Eq. 1-3): `θ ṁ(t) = A m(t) + B u(t)` with the
  Padé matrices of `e^(-θs)`, so `m(t)` is the input window `u(t - θ')` projected onto the shifted
  Legendre polynomials `P_0 … P_(d-1)`; the approximation error scales as `O(θω/d)` for input
  frequency `ω`. Nothing about this memory is trained, and at `d = 1` it degenerates to a leaky
  integrator with time constant `θ`.
- **A discretization that keeps the time scale** (§2, Eq. 4-5): `m_t = A-bar m_(t-1) + B-bar u_t`
  with `A-bar = (Δt/θ) A + I`, `B-bar = (Δt/θ) B` under Euler, or the zero-order hold the release
  uses; the same `θ` describes the window at any step size, which the paper credits for the
  step-size independence of the learned features.
- **Linear memory and nonlinear state separated** (§2, Eq. 6-7):
  `h_t = f(W_x x_t + W_h h_(t-1) + W_m m_t)` while the scalars
  `u_t = e_x' x_t + e_h' h_(t-1) + e_m' m_(t-1)` write into the memory. Memory size `d` and state
  size `n` become independent knobs — `d` costs a linear, `n` a quadratic number of parameters — and
  the kernels learn computations *across* the window (derivative, energy, median) from its
  coefficients.
- **A training recipe that needs no regularizers** (§3): `A`, `B` and `θ` stay fixed, `e_m` starts
  at zero for stability, kernels are Xavier normal and encoders LeCun uniform, `f = tanh`; no layer
  normalization, no gradient clipping, Adam with defaults.
- **A spiking implementation with `O(m)` cost** (§5, Fig. 6): `m` Poisson neurons in `d` populations
  compute Eq. 1 with an error of `O(d/√m)`, which also runs on the chips Loihi and Braindrop.

## Architecture

A layer holds two states: the memory `m_t` of `d` Legendre dimensions and the hidden state `h_t` of
`n` units. At every step the encoders turn the input and the last hidden state into the scalar `u_t`
that drives the memory, the fixed transition integrates it, and one kernel reads the new memory
together with the input to produce `h_t` (Fig. 2). The reference variant is the released psMNIST
classifier: `n = 212` hidden units, `d = 256` memory dimensions, `θ = 784` steps, `Δt = 1`, a tanh
hidden cell, no feedback from `h` or `m` into the memory, and the last output state through a linear
layer to ten classes. The model of the paper (§3.2) has the same sizes and learns the feedback,
starting from zero.

| Stage | Operation | Output shape |
|---|---|---|
| Input | 28x28 MNIST digit, pixels/255, one pixel per step, fixed permutation | `[N, 784]` |
| Encode | `u_t = e_x' x_t`, one weight per input channel | `[N, 1]` |
| Memory | `m_t = A-bar m_(t-1) + B-bar u_t`, `A-bar` 256x256, `B-bar` 1x256, `θ = 784` | `[N, 256]` |
| Hidden | `tanh([m_t, x_t] W + h_(t-1) W_h + b)`, 257 in, 212 out | `[N, 212]` |
| Output | last state, linear layer, softmax | `[N, 10]` |

## Features

- Streaming with `n + d` state variables: 468 here against 784 input elements and about 25,000 for
  the Dilated RNN (§3.2).
- Constant time and memory per step.
- The memory is interpretable: Eq. 3 decodes the window back from `m_t`, so linear functionals of
  the coefficients are derivatives, energies and medians of the recent history.
- Scale-invariant: one `θ` fixes the window for every step size, and `θ`, `A-bar`, `B-bar` may be
  trained through the ODE solver when the time scale is unknown.
- Inputs are real-valued univariate streams per step; multivariate inputs enter through the encoder
  matrix, multi-channel memory (`memory_d > 1`) through one Legendre system per channel.
- Implementation flexibility in the release: a feedforward path that convolves the input with the
  impulse response (FFT or raw convolution) when no feedback into the memory is needed. The memory
  alone was scaled to `d` = 10,240 and `θ` = 512,000,000 steps.

## Compute and data

- **Training data:** permuted sequential MNIST (60K training and 10K test digits, 784 steps, fixed
  permutation); the capacity task, 2.5 s of 10 Hz band-limited white noise sampled at `Δt = 1/T` and
  recalled at `k = 5` delays; Mackey-Glass with a 17-step time constant, predicting 15 steps ahead
  from data of the 2015 Montreal deep learning summer school.
- **Training cost:** Adam with defaults, 10 epochs on psMNIST (100 for the compared RNNs), at most
  500 epochs elsewhere, best model by validation loss; Mackey-Glass 12.89 s per epoch against 20.34
  for the LSTM on the same setup. The paper reports no hardware.
- **Results:** psMNIST 97.15% test (96.97% validation) against 95.38% for the NRU, 92.49% for the
  [SRU](sru.md), 92.39% for the GRU and 89.86% for the LSTM in the same setup, and 96.1% for the
  Dilated RNN from its own paper, with 468 state variables and ~102K parameters against ~165K for
  the others; Mackey-Glass NRMSE 0.054 against 0.079 for four LSTM layers, 0.050 for the hybrid; the
  capacity task keeps 10 values across 100,000 steps with 500 parameters and without any training,
  where the LSTM struggles from 400 steps on.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| LMU-0 | 2019 | the isolated memory of the capacity task: kernels and encoders off, `e_x = 1`, `f` the identity, a linear readout of the `k` delays | — |
| `memory_d` > 1 | 2019 | the release holds `memory_d` independent Legendre systems of `order` dimensions each, so `d = memory_d * order` and encoding and decoding are matrices instead of vectors; the psMNIST run uses `memory_d = 1` | — |
| Feedforward LMU | 2019 | no feedback from `h` or `m` into the memory: the output is the convolution of the input with the impulse response, evaluated by FFT or a raw convolution | — |
| Trainable `θ` | 2019 | `θ` (and with it `A-bar`, `B-bar`) learned by backpropagating through the ODE solver, for tasks whose time scale is unknown | — |
| Gated and biased writes | 2019 | §2 mentions gating `u_t`, forgetting `m_t` and bias terms as extensions; none of the experiments uses them | — |
| HiPPO | 2020 | derives such memories for any weighting of the past: the LMU is its case of a fixed window (LegT), and LegS covers the whole history without a `θ` | — |
| S4 | 2021 | a trained state-space layer that starts from the HiPPO-LegS matrix | [S4](s4.md) |

## Lineage

- **Predecessors:** the delay network (Voelker & Eliasmith, 2018), a spiking implementation of the
  Legendre delay line that supplies Eq. 1 and 2; the [LSTM](lstm.md) and [GRU](gru.md) as the gated
  alternative; the non-saturating recurrent unit (Chandar et al., 2019), whose state is computed
  from the input, the last state and a separate memory in the same way; the
  [Neural ODE](neural-ode.md) for training through the discretization.
- **Successors:** HiPPO (Gu et al., 2020) with its HiPPO-RNN and LegS variants, and through it the
  structured state-space line — [S4](s4.md), which trains the recurrence, and [Mamba](mamba.md),
  which makes it depend on the input.

## Strengths and weaknesses

### Strengths

- Memory capacity far beyond gated RNNs at a fraction of the state: 100,000 steps of a slowly
  changing signal with 105 state variables and 500 parameters.
- The memory has no weights to train and does not saturate, so training converges fast and needs no
  normalization or clipping.
- The projection is optimal and unique: perturbing the diagonal of `A-bar` by 0.01 already drops
  psMNIST to chance level (§4), so the initialization is a genuinely good starting point rather than
  a heuristic.
- Interpretable, orthonormal state: the coefficients decode the recent window, and error bounds are
  analytic in `d`, `θ` and the input frequency.
- Suited for neuromorphic hardware with spiking neurons.

### Weaknesses

- `θ` sets the window and has to be known before training; the memory cannot stretch beyond it
  without retraining or the trainable-`θ` extension.
- No gates: the model cannot decide by the input what to write or forget. A mix with LSTM layers was
  slightly better on Mackey-Glass.
- The memory is dense in `d` (`d` coefficients and a `d × d` transition), and `d` must grow with
  `θω`; a white-noise window of `d` steps essentially needs `d` dimensions.
- Evidence is limited to psMNIST, Mackey-Glass and the capacity task; HiPPO-LegS reaches 98.3% on
  psMNIST.
- The released implementation is Keras 3/TensorFlow only, and its license permits non-commercial and
  small-business use only.

## SiNND

```sinnd
import std.nn

layer LMULayer(x: [N, T, I]; hidden: int, order: int, feedback: bool = false)
    -> (h: [N, T, hidden]) {
    """
    Eq. 4, 6 and 7. The memory `m` holds the last `theta` steps of one signal `u` as coefficients of
    `order` Legendre polynomials. Its matrices follow from `theta` (Eq. 2) and are not trained.
    With `feedback` the hidden state and the memory also write into the memory.
    """
    state transition: [order, order]
    state write: [1, order]
    let encode = Linear(; out=1, use_bias=false)
    param recurrent_weight: [hidden, hidden]
    let read = Linear(; out=hidden)
    m = zeros([N, order])
    state_t = zeros([N, hidden])
    h = scan x_t in x, axis=1 {
        if feedback {
            u = encode(Concat(x_t, state_t, m, axis=1))
        } else {
            u = encode(x_t)
        }
        m = m * transition + u * write
        state_t = tanh(read(Concat(m, x_t, axis=1)) + state_t * recurrent_weight)
        yield state_t
    }
}

model LegendreMemoryUnit(pixels: [N, T]; hidden: int = 212, order: int = 256, classes: int = 10,
                         feedback: bool = false) -> (prob: [N, classes]) {
    """
    The classifier of section 3.2 for permuted MNIST: 784 pixels in a fixed random order, one per
    step, and a memory of `theta = 784` steps.
    """
    h = LMULayer(Unsqueeze(pixels, axis=2); hidden, order, feedback)
    prob = Softmax(Linear(h[:, end - 1], out=classes))
}
```

- **Fidelity:** faithful: the psMNIST classifier released with the official code: 101,771 trained
  parameters and the matrices of the memory (65,792 numbers) as `state`. The matrices follow from
  Eq. 2 with a zero-order hold for `θ` = 784 and are stored transposed, as in the code.
  `feedback=true` adds the encoders `e_h` and `e_m` that the paper's own model learns (102,239
  parameters; the paper says about 102k). The fixed permutation of the pixels is left to the caller
  (`numpy.random.RandomState(0).permutation(784)` for the released weights). Left out: training.
- **Std ops:** `Linear`, `zeros`, `Concat`, `tanh`, `Unsqueeze`, `Softmax`.
- **Local layers:** `LMULayer`.
- **ONNX:** exports with `sinnd-onnx` (21 nodes, one `Scan`). With the released weights the
  probabilities agree within 4e-7 with a PyTorch transcription of the official cell for 50 digits,
  and 96.41% of the 10,000 test digits of MNIST are recognized. The authors state more than 96% for
  these weights and 97.15% for the model of the paper.

## References

- **Paper:** Aaron R. Voelker, Ivana Kajić, Chris Eliasmith, "Legendre Memory Units: Continuous-Time
  Representation in Recurrent Neural Networks", NeurIPS 2019.
  <https://papers.nips.cc/paper_files/paper/2019/hash/952285b9b7e7a1be5aa7849f32ffff05-Abstract.html>
  (no arXiv version)
- **Code:** <https://github.com/nengo/keras-lmu> — `keras_lmu/layers.py` with `LMUCell`, `LMU` and
  `LMUFeedforward`, the psMNIST notebook and its released checkpoint. The address in the paper,
  <https://github.com/abr/neurips2019>, leads there. Applied Brain Research Open License.
- **Reference implementation:** the example `docs/examples/psMNIST.ipynb` of the same repository
  with trained weights.
- **Further reading:** Aaron R. Voelker, Chris Eliasmith, "Improving Spiking Dynamical Networks:
  Accurate Delays, Higher-Order Synapses, and Time Cells", Neural Computation 30(3), 2018; Albert Gu
  et al., "HiPPO: Recurrent Memory with Optimal Polynomial Projections", NeurIPS 2020.
  <https://arxiv.org/abs/2008.07669>; Albert Gu et al., "Efficiently Modeling Long Sequences with
  Structured State Spaces", ICLR 2022. <https://arxiv.org/abs/2111.00396>
