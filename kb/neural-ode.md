---
name: Neural ODE
aliases: [Neural ordinary differential equations, ODE-Net, Continuous-depth network]
authors: [Ricky T. Q. Chen, Yulia Rubanova, Jesse Bettencourt, David Duvenaud]
organization: [University of Toronto, Vector Institute]
published: 2018-06-19
venue: NeurIPS 2018
field: fundamental
fields: [generative/image, time-series]
tags: [ode, continuous-depth, adjoint, residual, normalizing-flow]
parameters:
  ODE-Net MNIST: 0.22M
license: MIT
sinnd: simplified
---

# Neural ODE

A network whose hidden state follows an ordinary differential equation `dz/dt = f(z, t, θ)`
parameterized by a neural network; the output is the state at the end time, computed by a
black-box ODE solver. Chen et al. (2018) showed how to train it with constant memory through the
adjoint method, and turned residual networks, normalizing flows and latent time-series models
into continuous-depth models.

## Purpose and applications

Built to treat depth as continuous: a residual block `z + f(z)` is one Euler step, so a network can
instead integrate `f` with an adaptive solver that trades accuracy for speed. Used for
continuous normalizing flows (FFJORD), irregularly sampled time series (latent ODEs, ODE-RNN),
physical and dynamical systems modelling, and as the base of neural SDEs and neural controlled
differential equations.

## Key innovations

- **ODE block**: a layer that integrates learned dynamics from `t0` to `t1`; one shared `f`
  replaces a stack of residual blocks, and the number of evaluations is chosen by the solver.
- **Adjoint sensitivity training**: gradients come from solving an augmented ODE backwards in
  time, so memory is constant in the number of solver steps.
- **Continuous normalizing flows**: the change of log density follows `d log p / dt = -tr(∂f/∂z)`,
  which avoids the determinant of discrete flows.
- **Latent ODE**: a generative time-series model whose latent trajectory is an ODE solution,
  evaluated at arbitrary observation times.

## Architecture

A small convolutional stem downsamples the image, one ODE block integrates its feature maps from
`t = 0` to `t = 1`, and a classifier pools and maps them to the classes. The dynamics `f` is two
3x3 convolutions with group normalization, each fed the time `t` as an extra input channel.
Reference variant: the MNIST ODE-Net of the official `odenet_mnist.py`.

| Stage | Operation | Output shape |
|---|---|---|
| Input | grayscale digit | `[N, 1, 28, 28]` |
| Downsampling | conv 3x3, two conv 4x4 stride 2, GroupNorm, ReLU | `[N, 64, 6, 6]` |
| ODE block | `dz/dt = f(z, t)` from 0 to 1, adaptive solver, tolerance 1e-3 | `[N, 64, 6, 6]` |
| Head | GroupNorm, ReLU, global average pooling | `[N, 64]` |
| Output | fully connected | `[N, 10]` |

## Features

- Accuracy and cost are tuned at inference by the solver tolerance; the number of function
  evaluations adapts to the input.
- Invertible by integrating backwards; the state can be read at any time `t`.
- Handles irregularly sampled sequences natively (latent ODE).
- Training is slower than a ResNet of similar size, and the number of evaluations tends to grow
  during training.

## Compute and data

- **Training data:** MNIST (60K images) with augmentation.
- **Training cost:** 160 epochs of SGD with momentum 0.9, learning rate 0.1, batch 128 (official
  script).
- **Results:** MNIST test error 0.42% with 0.22M parameters, against 0.41% of a 0.60M-parameter
  ResNet and 0.47% of an RK-Net (Runge-Kutta backpropagated directly).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| RK-Net | 2018 | Same dynamics, gradients by backpropagation through the solver steps | — |
| Latent ODE / ODE-RNN | 2019 | VAE with ODE latent dynamics and an ODE-RNN encoder for irregular series | — |
| FFJORD | 2018 | Continuous normalizing flow with Hutchinson trace estimation | — |
| Augmented neural ODE | 2019 | Extra zero state dimensions so trajectories need not cross | — |
| Neural SDE | 2019 | Stochastic dynamics with a learned diffusion term | — |
| Neural CDE | 2020 | Dynamics driven by a continuous path of the input data | — |
| Closed-form continuous-time networks | 2022 | Closed-form solution instead of a numerical solver | [Liquid time-constant](liquid-time-constant.md) |

## Lineage

- **Predecessors:** [ResNet](resnet.md) (a residual block is an Euler step), continuous-time
  RNNs, adjoint methods of optimal control.
- **Successors:** FFJORD and continuous normalizing flows, latent ODEs,
  [liquid time-constant networks](liquid-time-constant.md), neural SDEs and CDEs, flow matching
  in [diffusion](ddpm.md) and [rectified flow](mmdit.md) models.

## Strengths and weaknesses

### Strengths

- Constant memory training through the adjoint method; parameters shared across depth.
- Principled model of continuous dynamics and irregular time series.
- Explicit speed-accuracy trade-off at inference through the solver tolerance.

### Weaknesses

- Many function evaluations make training and inference slower than a ResNet; stiff dynamics
  can blow up the step count.
- The adjoint gradient can be inaccurate when the backward solve diverges from the forward one.
- Trajectories of an ODE cannot cross, which limits the representable maps without augmentation.

## SiNND

```sinnd
import std.nn

layer TimeConv(t: [N, 1, H, W], x: [N, C, H, W]; out: int) -> (y: [N, out, H, W]) {
    """ConcatConv2d: the time t enters as an extra constant input channel."""
    y = Conv(Concat(t, x, axis=1); out, kernel=3, pad=:same)
}

layer Dynamics(t: [N, 1, H, W], z: [N, C, H, W]) -> (dz: [N, C, H, W]) {
    """ODEfunc f(z, t, θ): norm, ReLU, time conv, norm, ReLU, time conv, norm."""
    h = TimeConv(t, ReLU(GroupNorm(z, groups=32)), out=C)
    h = TimeConv(t, ReLU(GroupNorm(h, groups=32)), out=C)
    dz = GroupNorm(h, groups=32)
}

layer RungeKutta4(z0: [N, C, H, W]; f: layer, steps: int, start: float = 0.0, stop: float = 1.0)
    -> (z: [N, C, H, W]) {
    """Fixed-step classical Runge-Kutta solver of dz/dt = f(z, t) from `start` to `stop`."""
    let dt = (stop - start) / steps
    z = z0
    ones = ones_like(z[:, 0:1])
    for step in 0:steps {
        let t = start + step * dt
        k1 = f(ones * t, z)
        k2 = f(ones * (t + dt / 2), z + k1 * (dt / 2))
        k3 = f(ones * (t + dt / 2), z + k2 * (dt / 2))
        k4 = f(ones * (t + dt), z + k3 * dt)
        z = z + (k1 + k2 * 2 + k3 * 2 + k4) * (dt / 6)
    }
}

model NeuralODE(image: [N, 1, 28, 28]; dim: int = 64, classes: int = 10, steps: int = 4)
    -> (logits: [N, classes]) {
    """ODE-Net for MNIST: downsampling, one ODE block integrated over [0, 1], classifier."""
    x = ReLU(GroupNorm(Conv(image, out=dim, kernel=3), groups=32))
    x = ReLU(GroupNorm(Conv(x, out=dim, kernel=4, stride=2, pad=1), groups=32))
    x = Conv(x, out=dim, kernel=4, stride=2, pad=1)                    # [N, 64, 6, 6]
    let dynamics = Dynamics(;)
    x = RungeKutta4(x; f=dynamics, steps)                          # ODE block
    x = GlobalAvgPool(ReLU(GroupNorm(x, groups=32)))
    logits = Linear(x, out=classes)
}
```

- **Fidelity:** simplified: the ODE-Net of `odenet_mnist.py` (conv downsampling), 208,266
  parameters, but the adaptive Dormand-Prince solver is replaced by 4 fixed steps of classical
  Runge-Kutta (16 evaluations of `f`); the adjoint method is a training procedure and not part of
  the graph.
- **Std ops:** `Conv`, `GroupNorm`, `ReLU`, `Concat`, `GlobalAvgPool`, `Linear`, `ones_like`.
- **Local layers:** `TimeConv` (ConcatConv2d), `Dynamics` (shared through `let`, one set of
  weights for all evaluations), `RungeKutta4`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Ricky T. Q. Chen, Yulia Rubanova, Jesse Bettencourt, David Duvenaud, "Neural
  ordinary differential equations", NeurIPS 2018. <https://arxiv.org/abs/1806.07366>
- **Code:** <https://github.com/rtqichen/torchdiffeq>
- **Reference implementation:** MNIST ODE-Net of torchdiffeq
  <https://github.com/rtqichen/torchdiffeq/blob/master/examples/odenet_mnist.py>
- **Further reading:** Grathwohl et al., "FFJORD: free-form continuous dynamics for scalable
  reversible generative models", ICLR 2019, <https://arxiv.org/abs/1810.01367>; Rubanova et al.,
  "Latent ODEs for irregularly-sampled time series", NeurIPS 2019,
  <https://arxiv.org/abs/1907.03907>; Dupont et al., "Augmented neural ODEs", NeurIPS 2019,
  <https://arxiv.org/abs/1904.01681>; Kidger et al., "Neural controlled differential equations
  for irregular time series", NeurIPS 2020, <https://arxiv.org/abs/2005.08926>
