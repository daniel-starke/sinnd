---
name: Liquid time-constant networks
aliases: [LTC, Liquid neural networks, CfC, Closed-form continuous-time networks]
authors: [Ramin Hasani, Mathias Lechner, Alexander Amini, Daniela Rus, Radu Grosu]
organization: [MIT, IST Austria, TU Wien]
published: 2020-06-08
venue: AAAI 2021
field: fundamental
fields: [sequence, time-series, robotics]
tags: [rnn, ode, continuous-time, biologically-inspired, neural-circuit-policy]
parameters:
  LTC HAR, 32 units: 77K
license: Apache-2.0
sinnd: faithful
---

# Liquid time-constant networks

A continuous-time recurrent network whose neurons follow the conductance-based ODE `dx/dt =
-[1/τ + f(x, I)] x + f(x, I) A`: the nonlinearity `f` gates both the input and the decay, so every
neuron's time constant varies with its input ("liquid"). Hasani et al. (2020) proved the states
stay bounded, solved the ODE with a fused semi-implicit step and found the networks expressive
and robust on time series. The closed-form successor CfC removes the solver.

## Purpose and applications

Built for compact, stable and interpretable models of time series and control, inspired by the
nervous system of *C. elegans*. Used for activity and gesture recognition, sensor time series,
autonomous driving and drone navigation with very small neural circuit policies (NCPs of 19
neurons), and in the closed-form form CfC for fast sequence modelling. Liquid AI's later
foundation models carry the name but use different architectures.

## Key innovations

- **Input-dependent time constant**: the system time constant `τ_sys = τ / (1 + τ f(x, I))` is
  set by the same synaptic nonlinearity as the drive, which gives bounded states and richer
  dynamics than a continuous-time RNN with a fixed `τ`.
- **Fused ODE solver**: one step `x ← (x + Δt f A) / (1 + Δt (1/τ + f))`, implicit in the decay
  and explicit in `f`, applied 6 times per input; stable for stiff dynamics.
- **Biophysical synapses**: in the official model `f` is a sum of sigmoid synapses with weights,
  thresholds `μ`, slopes `σ` and reversal potentials `E`, plus leak and membrane capacitance.
- **Expressivity analysis**: trajectory-length measures show LTCs produce longer latent
  trajectories than CT-RNNs and neural ODEs.

## Architecture

The input passes an elementwise affine map, then sensory synapses into the LTC neurons; the
neurons are fully connected by recurrent synapses and updated by six fused solver steps per input
step; a linear readout maps the states to outputs. Reference variant: the human activity
recognition model of the official experiments (`har.py`): 32 units, 561 features, sequences of 16
steps, 6 classes.

| Stage | Operation | Output shape |
|---|---|---|
| Input | 561 features per step | `[N, 16, 561]` |
| Input mapping | elementwise weight and bias | `[N, 16, 561]` |
| LTC cells | sensory and recurrent sigmoid synapses, 6 fused unfolds per step | `[N, 16, 32]` |
| Output | linear readout per step | `[N, 16, 6]` |

## Features

- Recurrent and causal; processes streams step by step with a small state.
- Very small models suffice for control (NCP with 19 neurons and sparse wiring); the synapse
  parameters are interpretable.
- Irregular sampling can be modelled by the elapsed time in the solver (CfC takes it as input).
- Cost per step is 6 solver unfolds of `units²` synapses, slower than an LSTM of the same size.

## Compute and data

- **Training data:** UCI HAR, gesture segmentation, person activity, occupancy, traffic, ozone,
  power and the half-cheetah kinematics; MuJoCo and driving data for NCPs.
- **Training cost:** small; the official TensorFlow 1 experiments train with Adam (learning rate
  0.01 for LTCs), batch 16.
- **Results:** gesture accuracy 69.6% (best of the compared RNNs, CT-GRU 68.3%); activity
  recognition 95.7% (neural ODE 97.3%); person activity 85.5% (CT-GRU 85.3%).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Neural circuit policies (NCP) | 2020 | Sparse four-layer wiring of LTC neurons after *C. elegans*, 19 neurons for steering | — |
| LTC with RK4 or explicit Euler | 2020 | Other solvers in the official code | — |
| CfC (closed-form continuous-time) | 2022 | Closed-form approximation of the LTC solution with sigmoid time gates, no solver, 1-5 orders faster | — |
| Liquid S4 | 2022 | Input-dependent state transition added to S4 | [S4](s4.md) |

## Lineage

- **Predecessors:** continuous-time RNNs, [neural ODE](neural-ode.md), conductance-based neuron
  models of computational neuroscience, [LSTM](lstm.md).
- **Successors:** NCP, CfC, Liquid S4, input-dependent state-space models such as
  [Mamba](mamba.md).

## Strengths and weaknesses

### Strengths

- Bounded, stable dynamics and robustness to noise; strong results with very few neurons.
- Interpretable synapse-level parameters and sparse circuit wirings.
- Competitive with LSTMs and CT-GRUs on several time series.

### Weaknesses

- The unrolled solver makes training and inference slow; long sequences suffer from vanishing
  gradients like other RNNs.
- Many parameters per synapse (4 per connection) and parameter constraints (positive weights,
  capacitance, leak) that need clipping during training.
- Superseded for long-range modelling by parallelizable state-space and attention models.

## SiNND

```sinnd
import std.nn

layer LTCLayer(x: [N, T, F]; units: int, unfolds: int = 6) -> (ys: [N, T, units]) {
    """Liquid time-constant cells with sigmoid synapses and the fused semi-implicit solver."""
    param input_weight: [F]
    param input_bias: [F]
    param sensory_mu: [F, units]
    param sensory_sigma: [F, units]
    param sensory_weight: [F, units]
    param sensory_erev: [F, units]
    """Reversal potentials of the input synapses."""
    param mu: [units, units]
    param sigma: [units, units]
    param weight: [units, units]
    param erev: [units, units]
    param vleak: [units]
    param gleak: [units]
    """Leak conductance."""
    param cm: [units]
    """Membrane capacitance."""
    v = zeros([N, units])
    ys = scan xt in x, axis=1 {
        inputs = Unsqueeze(xt .* input_weight .+ input_bias, axis=-1)
        sensory = sensory_weight .* sigmoid(sensory_sigma .* (inputs .- sensory_mu))
        sensory_numerator = Sum(sensory .* sensory_erev, axes=1)
        sensory_denominator = Sum(sensory, axes=1)
        for unfold in 0:unfolds {                       # x ← (C x + Σ f E) / (C + g + Σ f)
            synapse = weight .* sigmoid(sigma .* (Unsqueeze(v, axis=-1) .- mu))
            numerator = cm .* v .+ gleak .* vleak + Sum(synapse .* erev, axes=1)
            denominator = cm .+ gleak .+ Sum(synapse, axes=1)
            v = (numerator + sensory_numerator) ./ (denominator + sensory_denominator)
        }
        yield v
    }
}

model LiquidTimeConstant(features: [N, 16, 561]; units: int = 32, classes: int = 6)
    -> (logits: [N, 16, classes]) {
    """Human activity recognition of the official experiments: 32 LTC cells, linear head."""
    logits = Linear(LTCLayer(features; units), out=classes)
}
```

- **Fidelity:** faithful: the `LTCCell` of the official `ltc_model.py` (affine input mapping, fully
  connected synapses, semi-implicit solver with 6 unfolds) with the dense head of `har.py`, 77,320
  parameters. The parameter constraints applied after each training step are not part of the graph.
- **Std ops:** `Linear`, `Sum`, `Unsqueeze`, `sigmoid`, `zeros`.
- **Local layers:** `LTCLayer`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Ramin Hasani, Mathias Lechner, Alexander Amini, Daniela Rus, Radu Grosu, "Liquid
  time-constant networks", AAAI 2021. <https://arxiv.org/abs/2006.04439>
- **Code:** <https://github.com/raminmh/liquid_time_constant_networks>
- **Reference implementation:** ncps (Neural Circuit Policies) for PyTorch and Keras
  <https://github.com/mlech26l/ncps>
- **Further reading:** Lechner et al., "Neural circuit policies enabling auditable autonomy", Nature
  Machine Intelligence 2020, <https://doi.org/10.1038/s42256-020-00237-3>; Hasani et al.,
  "Closed-form continuous-time neural networks", Nature Machine Intelligence 2022 (arXiv:
  "Closed-form continuous-time neural models"), <https://arxiv.org/abs/2106.13898>; Hasani et al.,
  "Liquid structural state-space models", ICLR 2023, <https://arxiv.org/abs/2209.12951>
