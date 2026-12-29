---
name: Echo state network
aliases: [ESN, Echo state networks, Reservoir computing, Reservoir computer]
authors: [Herbert Jaeger]
organization: [GMD - German National Research Center for Information Technology]
published: 2001
field: sequence
fields: [fundamental, time-series, speech, robotics]
tags: [reservoir-computing, rnn, recurrent, frozen-weights, ridge-regression, dynamical-systems, chaotic-attractor]
parameters:
  Mackey-Glass generator, 400 units: 161.2K (400 trained)
  Regression, 100 units: 10.2K (101 trained)
compute:
  Regression, 100 units: 10.2K MACs @ time step
sinnd: faithful
---

# Echo state network

A recurrent network whose large, randomly connected hidden layer is left untrained: only a linear
readout on its activations is fitted, by ordinary regression. Jaeger's 2001 report called the hidden
state an *echo* of the input history and showed that a random sparse reservoir with suitable scaling
reproduces chaotic attractors and periodic signals after a closed-form fit; the idea became
reservoir computing, the counterpart of the spiking liquid state machine of Maass, Natschläger and
Markram.

## Purpose and applications

Built to train recurrent networks without backpropagation through time: the recurrence is random and
fixed, so training is a linear least-squares problem with a unique solution and no
vanishing-gradient problem, no learning rate and no epochs over the network. ESNs model and predict
chaotic and slow dynamical systems (Mackey-Glass, Lorenz, NARMA) and classify time series and
speech. The same construction, now called reservoir computing, is the standard way to exploit
physical reservoirs (analog circuits, photonics, spintronics, mechanical and biological systems)
whose dynamics cannot be trained at all.

## Key innovations

- **Echo state property**: the state after a long input history must be uniquely determined by that
  history (fading memory), independent of the initial state. With tanh units this is certain if the
  largest singular value of `W` is below 1, and impossible for inputs around 0 if the spectral
  radius is above 1. In practice the matrix is scaled to a spectral radius slightly below 1.
- **Train only the readout**: `W_in`, `W` and `W_back` are drawn once and frozen; the output weights
  solve a linear regression between the collected reservoir states and the target. The whole
  training is one least-squares solve instead of BPTT.
- **Random sparse reservoir as a dynamics basis**: sparse random connectivity decouples sub-networks
  and yields many different nonlinear functions of the input history for the readout to combine.
- **Leaky-integrator units**: an update `x ← (1 − δCa)x + δC f(...)` with a time constant, which
  lets the same random network model slow continuous systems that plain sigmoid units cannot.

## Architecture

The input drives the internal units through a random matrix `W_in`; the units are recurrently
connected by a random sparse matrix `W`; an optional random matrix `W_back` feeds the previous
output back. Internal units are `tanh` (or another sigmoid); the readout is linear on the internal
state, optionally also on the input and the previous output, and may end with a `tanh`. Only the
readout is trained. Reference variant: the leaky-integrator network of the report's Mackey-Glass
experiments, 400 units, one constant input of 0.2, one output with feedback, and a readout of the
400 states alone. `u` counts the time steps `n`.

| Stage | Operation | Output shape |
|---|---|---|
| Input | known part of the series, squashed by `tanh(y - 1)` | `[N, T, 1]` |
| Reservoir | `x(n+1) = (1 − δCa)x(n) + δC tanh(W_in u(n+1) + W x(n) + W_back y(n) + b)` | `[N, 400]` |
| Readout | `y(n+1) = tanh(W_out x(n+1))`, `W_out` by regression | `[N, 1]` |
| Forecast | the output is fed back instead of the series, 84 steps, original scale | `[N, 84, 1]` |

## Features

- Strictly causal and streaming: constant `O(units²)` work and memory per step, independent of the
  sequence length; no attention over the past.
- Training touches only the weights of the readout and costs one least-squares solve on the
  collected states; a new readout can be fitted for a new task without touching the reservoir.
- Quality depends on a few global hyper-parameters: spectral radius, input scaling, leaking rate,
  connectivity, and the ridge penalty.
- Reservoir weights are a random draw, so a trained ESN is only meaningful together with its
  weights; two reservoirs of the same size are not interchangeable.
- Several readouts can use the same state at once.
- Before a prediction the network has to follow the series for a while (1,000 steps in the report)
  until its state no longer depends on the start.

## Compute and data

- **Training data:** Mackey-Glass sequences of 3,000 and 21,000 steps at delays τ = 17 and τ = 30, a
  periodic melody (period 48), a `sin⁷` signal, and a switchable-attractor task with 20 channels of
  rare spikes.
- **Training cost:** a single pass over the training sequence to collect states and one linear
  regression. Choosing the five global scales by hand took the author about an hour.
- **Results:** Mackey-Glass τ = 30, model from the 3,000-step sequence: NRMSE of 84-step predictions
  ≈ 0.11 (0.032 from 21,000 steps) and RMSE of 120-step predictions ≈ 0.048 (the best earlier model,
  a perceptron with output feedback trained with extended Kalman filtering, reaches 0.040). The
  easier case τ = 17 gives NRMSE84 ≈ 0.00028 and 0.00012, against 0.0088 for the best model of an
  earlier survey; the `sin⁷` generation reaches a test MSE of 3.7 × 10⁻¹⁵; the 20-channel switchable
  attractor keeps test errors between 6 × 10⁻⁶ and 5 × 10⁻⁵.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Liquid state machine | 2002 | Spiking leaky-integrate-and-fire reservoir with a trained readout; the same idea from computational neuroscience | — |
| ESN without output feedback | 2001 | The reservoir only follows an input, and the readout gives a value for every step (`EchoStateRegression` below) | — |
| Leaky-integrator ESN | 2007 | Leaking rate, spectral radius and input and feedback scaling optimized by gradient descent | — |
| Intrinsic plasticity ESN | 2008 | Reservoir neurons adapt their gain and bias online to the input statistics before the readout is fitted | — |
| Deep reservoir computing | 2016 | Several reservoirs stacked, each reading the states of the previous one | — |
| Next-generation reservoir computing | 2021 | Replaces the random reservoir by an explicit polynomial feature map of the last inputs; still linear in the readout | — |
| ReservoirPy | 2020 | Reference implementation of reservoirs, readouts and the ESN wrapper | — |

## Lineage

- **Predecessors:** [Simple recurrent network](elman-rnn.md) (the recurrence it freezes),
  [Hopfield network](hopfield-network.md) (attractor dynamics).
- **Successors:** reservoir computing with physical and analog substrates, next-generation reservoir
  computing.

## Strengths and weaknesses

### Strengths

- Training is a convex least-squares problem with a closed-form solution: fast, deterministic and
  free of the instabilities of BPTT.
- Constant memory and cost per step, so very long streams and real-time control are natural.
- Works on hardware that cannot be trained at all (analog, photonic, spintronic reservoirs).
- Many tasks can share one reservoir through separate readouts.

### Weaknesses

- The random reservoir is not adapted to the task; performance depends strongly on spectral radius,
  input scaling and leaking rate, which are tuned by search.
- A fixed-size state gives a fading, limited memory; the memory capacity is at most the number of
  units, as Jaeger proved for independent random inputs.
- Only the last linear step is learned, so the network cannot discover task-specific nonlinear
  representations the way an [LSTM](lstm.md) or a [Transformer](transformer.md) can.
- It wastes units: the report itself expects that a trained network with 20 units could solve the
  tasks of its 400-unit network, if one could find it.

## SiNND

```sinnd
import std.nn

layer LeakyUnits(x: [N, units], u: [N, I], y: [N, O] = nothing;
                 units: int, step: float = 1.0, decay: float = 1.0)
    -> (next: [N, units]) {
    """
    One step of leaky integrator units (Eq. 21) with the time constant `step` and the leaking decay
    rate `decay`. The random weights are never trained; `y` is the last output, fed back.
    """
    state input_weight: [I, units]
    state recurrent_weight: [units, units]
    drive = u * input_weight + x * recurrent_weight
    if !isnothing(y) {
        state feedback_weight: [O, units]
        drive = drive + y * feedback_weight
    }
    next = (1.0 - step * decay) * x + step * tanh(drive)
}

model EchoStateNetwork(series: [N, T, 1]; units: int = 400, horizon: int = 84, input: float = 0.2,
                       step: float = 0.44, decay: float = 0.9)
    -> (forecast: [N, horizon, 1]) {
    """
    The Mackey-Glass generator of section 6: it follows the known `series`, then runs freely for
    `horizon` steps on its own output. Only the `units` weights of the readout are trained.
    """
    let reservoir = LeakyUnits(; units, step, decay)
    param readout: [units, 1]
    constant = full([N, 1], input)
    x = zeros([N, units])
    y = zeros([N, 1])
    scan known in series, axis=1 {
        x = reservoir(x, constant, y)
        y = tanh(known - 1.0)                          # teacher forcing, scaled as in section 6.1
    }
    outputs = scan i in arange(horizon) {
        x = reservoir(x, constant, y)
        potential = x * readout
        y = tanh(potential)
        yield potential + 1.0                          # back on the scale of `series`
    }
    forecast = Rearrange(outputs, [horizon, N, C], [N, horizon, C])
}

model EchoStateRegression(u: [N, T, 1]; units: int = 100, leak: float = 0.3, outputs: int = 1)
    -> (y: [N, T, outputs]) {
    """The common form without feedback: a linear readout of the reservoir state at every step."""
    let reservoir = LeakyUnits(; units, step=leak)
    x = zeros([N, units])
    states = scan u_t in u, axis=1 {
        x = reservoir(x, u_t)
        yield x
    }
    y = Linear(states, out=outputs)
}
```

- **Fidelity:** faithful: the Mackey-Glass generator of section 6 of the report: 400 leaky units
  (Eq. 21 with time constant 0.44 and decay 0.9), a constant input, output feedback and a readout
  with 400 trained weights. The other 160,800 weights are `state`, since they are random and stay
  fixed. The report scales `W` to a spectral radius of 0.79 with 1.25% of the connections, draws the
  input weights from 0 and ±0.14 and the feedback weights from [-0.56, 0.56]. `EchoStateRegression`
  is the common form of the ReservoirPy library without feedback (100 units, leaking rate 0.3; Eq.
  21 with decay 1). Left out: the regression itself and the noise that is added to the states during
  it.
- **Std ops:** `tanh`, `full`, `zeros`, `arange`, `Rearrange`, `Linear`.
- **Local layers:** `LeakyUnits`; the std op `RNNCell` has no leaking rate and trains all weights.
- **ONNX:** both models export with `sinnd-onnx` (17 and 9 nodes; the loops are `Scan` ops). The
  regression agrees with a network fitted by ReservoirPy within 3e-6. For the generator the
  experiment of the report was repeated: weights drawn as described, the readout fitted to 3,000
  steps, 50 forecasts of 84 steps. For τ = 30 the NRMSE84 of the export is 0.108 (report: 0.11). For
  τ = 17 it is 0.0008 with 64-bit numbers, but 0.07 in the 32-bit export: without noise the
  regression gives large readout weights that cancel each other.

## References

- **Paper:** Herbert Jaeger, "The 'echo state' approach to analysing and training recurrent neural
  networks", GMD Report 148, German National Research Center for Information Technology, 2001.
  <https://www.ai.rug.nl/minds/uploads/EchoStatesTechRep.pdf> (with an erratum note of 2010)
- **Code:** none published with the report (the experiments used Mathematica).
- **Reference implementation:** ReservoirPy, <https://github.com/reservoirpy/reservoirpy>,
  <https://reservoirpy.readthedocs.io>
- **Further reading:** Maass, Natschläger, Markram, "Real-time computing without stable states",
  Neural Computation 2002, <https://doi.org/10.1162/089976602760407955>; Jaeger, Lukoševičius,
  Popovici, "Optimization and applications of echo state networks with leaky-integrator neurons",
  Neural Networks 2007, <https://doi.org/10.1016/j.neunet.2007.04.016>; Lukoševičius and Jaeger,
  "Reservoir computing approaches to recurrent neural network training", Computer Science Review
  2009, <https://doi.org/10.1016/j.cosrev.2009.03.005>; Jaeger and Haas, "Harnessing nonlinearity",
  Science 2004, <https://doi.org/10.1126/science.1091277>; Gauthier et al., "Next generation
  reservoir computing", Nature Communications 2021, <https://doi.org/10.1038/s41467-021-25801-2>
