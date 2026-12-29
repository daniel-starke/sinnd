---
name: Physics-informed neural networks
aliases: [PINN, PINNs, Physics Informed Deep Learning]
authors: [Maziar Raissi, Paris Perdikaris, George Em Karniadakis]
organization: [Brown University, University of Pennsylvania]
published: 2017-11-28
venue: Journal of Computational Physics 2019
field: science
fields: [fundamental, time-series]
tags: [physics-informed, pinn, pde, mlp, tanh, automatic-differentiation, collocation, forward-problems, inverse-problems, mesh-free, scientific-machine-learning, data-efficient]
parameters:
  Burgers continuous-time (8 hidden x 20): 3,021
  Schrödinger continuous-time (4 hidden x 100): 30,802
  Navier-Stokes inverse (8 hidden x 20): 3,062
  Allen-Cahn discrete-time (4 hidden x 200): 141,301
license: MIT
sinnd: faithful
---

# Physics-informed neural networks

Physics-informed neural networks (PINNs) train a standard neural network to approximate the
solution of a partial differential equation while a residual evaluated at collocation points
penalizes every violation of the governing physical law. Automatic differentiation gives the
exact derivatives of the network with respect to space and time, so the same parameters serve
both as a mesh-free surrogate solution and, in inverse problems, as the PDE coefficients to be
discovered from scattered measurements.

## Purpose and applications

Numerical PDE solvers discretize the space-time domain into a mesh and need a system solve for
every initial and boundary condition. PINNs instead represent the solution `u(t, x)` by a smooth
network evaluated at arbitrary coordinates, and add the PDE residual `f := u_t + N[u]` of the
governing equation as a training penalty. This makes them attractive in the small-data regime of
scientific machine learning: they can solve forward problems without a mesh and, because the
unknown parameters `λ` of the differential operator become trainable variables, discover the
coefficients of a PDE from a handful of scattered and noisy observations. The two-part 2017
preprint and the 2019 journal version demonstrate the idea on Burgers', Schrödinger,
Allen-Cahn, KdV and incompressible Navier-Stokes equations. Today PINNs are used for forward and
inverse problems in fluid dynamics, heat transfer, electromagnetics, materials, biophysics,
geophysics and finance, and are implemented in libraries such as DeepXDE, PINA, Modulus and
PINNs-Torch.

## Key innovations

- **PDE residual through automatic differentiation**: the physics network `f(t, x)` shares the
  network parameters of `u(t, x)` and is assembled from `u_t`, `u_x` and higher derivatives with
  the chain rule. Training minimizes `MSE = MSE_u + MSE_f`, where `MSE_u` fits the initial and
  boundary data and `MSE_f` penalizes the residual at collocation points. No discretization or
  numerical differentiation is involved.
- **Forward and inverse problems in one framework**: when the coefficients `λ` of the PDE are
  unknown, the network and `λ` are learned jointly from observations of `u(t, x)`. Part II
  identifies Burgers' and KdV coefficients and the Reynolds-number-related coefficients of the
  Navier-Stokes equations, including from data corrupted with 1-10% noise, and recovers the
  pressure field without pressure observations.
- **Continuous-time and discrete-time models**: the continuous-time model enforces the PDE at
  collocation points with derivatives from automatic differentiation. The discrete-time model
  instead uses a `q`-stage implicit Runge-Kutta integrand network that predicts the intermediate
  stages `u^{n+c_j}` and the next step at once, which needs fewer collocation points and allows
  large time steps while preserving high-order accuracy.
- **Mesh-free, data-efficient surrogate**: a small tanh network can represent a whole
  spatio-temporal solution; the Burgers' example uses only 3,021 parameters, 100 initial and
  boundary data and 10,000 collocation points and reaches a relative L2 error of `6.7 · 10^-4`
  without any mesh.

## Architecture

Reference variant: the continuous-time inference network for Burgers' equation of the official
`appendix/continuous_time_inference (Burgers)/Burgers.py` (the JCP 2019 paper and Part I).

The input is a batch of space-time coordinates `coords = (x, t)` with `x ∈ [-1, 1]` and
`t ∈ [0, 1]`. The network rescales each coordinate to `[-1, 1]` with the domain bounds
`H = 2 (coords - lb) / (ub - lb) - 1`, where `lb` and `ub` are the minimum and the maximum of
the reference data, `lb = [-1, 0]` and `ub = [1, 0.99]` for the shipped `burgers_shock.mat`
(256 positions on `[-1, 1]`, 100 time steps `0, 0.01, ..., 0.99`). It applies eight hidden
layers of 20 units with `tanh` activation and biases, and ends in one linear output unit that
predicts `u(x, t)`. This is 9 affine layers (the paper's "9-layer deep neural network") with
`2·20 + 20 + 7·(20·20 + 20) + 20·1 + 1 = 3,021` parameters, initialized with truncated normal
Xavier scaling and zero biases.

For training, the same network defines the physics residual
`f = u_t + u u_x - (0.01 / π) u_xx` on `N_f` collocation points via automatic differentiation.
The loss is `MSE_u + MSE_f` over `N_u` sampled initial and boundary values and the collocation
residual, minimized with L-BFGS (up to 50,000 iterations); the physics residual and loss are
training terms and not part of the inference graph.

| Stage | Operation | Output shape |
|---|---|---|
| Input | coordinate pairs `(x, t)` on `[-1, 1] × [0, 1]` | `[N, 2]` |
| Normalization | `2 (coords - lb) / (ub - lb) - 1` with `lb = [-1, 0]`, `ub = [1, 0.99]` | `[N, 2]` |
| Hidden 1 | `Linear(2, 20)` with bias, `tanh` | `[N, 20]` |
| Hidden 2-8 | seven `Linear(20, 20)` with bias, `tanh` | `[N, 20]` |
| Output | `Linear(20, 1)` with bias | `[N, 1]` |
| Residual (training) | shared network, autodiff `u_t`, `u_x`, `u_xx`; `f = u_t + u u_x - (0.01 / π) u_xx` | `[N, 1]` |

## Features

- Input is any batch of coordinates in the PDE domain; the solution is continuous and can be
  queried at arbitrary points without a mesh or time step.
- One framework covers forward problems (known coefficients, data on initial and boundary
  conditions) and inverse problems (unknown PDE coefficients learned beside the network weights).
- Smooth activations (`tanh`) keep the derivatives needed by the PDE residual differentiable;
  multi-output heads represent coupled systems such as the complex Schrödinger solution
  `(u, v)`, the Navier-Stokes velocity and pressure `(u, v, p)` and the Runge-Kutta stages of
  the discrete-time model.
- Initial, Dirichlet, Neumann and periodic boundary conditions enter as additional loss terms;
  there is no pre-trained checkpoint, each PDE and domain is trained from scratch.
- Full-batch L-BFGS is used in the paper; Adam or mini-batches can replace it for larger data
  sets. The discrete-time variant handles large time steps and needs fewer collocation points
  per time step than the continuous-time variant.

## Compute and data

- **Training data:** Burgers' equation `u_t + u u_x - (0.01 / π) u_xx = 0` on
  `x ∈ [-1, 1], t ∈ [0, 1]` with initial condition `u(0, x) = -sin(π x)` and zero boundary
  values; the exact solution of this problem is available analytically and the repository ships
  it on a 256 × 100 grid (`burgers_shock.mat`). The forward experiment uses
  `N_u = 100` initial/boundary values and `N_f = 10,000` Latin-hypercube collocation points;
  Schrödinger uses `N_0 = 50`, `N_b = 50`, `N_f = 20,000`; the Navier-Stokes inverse example uses
  5,000 scattered points (1% of the available data); discrete-time Burgers sub-samples 250 points
  of the snapshot at `t = 0.1`, Allen-Cahn 200 points at `t = 0.1`, and KdV 199 and 201 points of
  the snapshots at `t = 0.2` and `t = 0.8`.
- **Training cost:** full-batch L-BFGS-B (at most 50,000 iterations, tolerance at machine
  epsilon); the Burgers' example took about 60 seconds on one NVIDIA Titan X GPU. Discrete-time
  models use `q`-stage Runge-Kutta networks that predict all stages at once: Burgers 3 hidden
  layers of 50 units with `q = 500` and Allen-Cahn 4 hidden layers of 200 units with `q = 100`,
  both a single step of `Δt = 0.8`; KdV 4 hidden layers of 50 units with `Δt = 0.6`.
- **Results:** Burgers' forward relative L2 error `6.7 · 10^-4` with `N_u = 100`,
  `N_f = 10,000` (Table 1; `4.9 · 10^-4` with `N_u = 200` and the same `N_f`, `4.2 · 10^-2` with
  `N_u = 20`); Schrödinger `1.97 · 10^-3`; discrete-time Burgers `8.2 · 10^-4`;
  Allen-Cahn `6.99 · 10^-3`. Inverse Burgers identifies `λ_1` and `λ_2` with `0.096%` and
  `0.469%` error from clean data (`N = 2,000`) and `0.101%` / `6.391%` with 10% noise;
  Navier-Stokes inverse errors are `0.078%` and `4.67%` (`0.17%` and `5.70%` with 1% noise);
  KdV errors are `0.023%` and `0.006%` (`0.057%` / `0.017%` with 1% noise).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Burgers continuous-time inference | 2017 | 9 layers (8 hidden x 20 tanh), 3,021 parameters, `N_u = 100`, `N_f = 10,000`, relative L2 `6.7 · 10^-4`; this block | — |
| Schrödinger continuous-time inference | 2017 | complex solution as two outputs `(u, v)`, 5 layers (4 hidden x 100 tanh), 30,802 parameters, periodic boundary and gradient conditions | — |
| Navier-Stokes inverse | 2017 | 3 inputs `(x, y, t)` and 2 outputs: the stream function `ψ` and the pressure `p`, with `u = ψ_y`, `v = -ψ_x` from autodiff so that the continuity equation holds by construction; 9 layers (8 hidden x 20 tanh), 3,062 parameters beside the two unknown `λ` | — |
| Discrete-time inference (Burgers, Allen-Cahn) | 2017 | `q`-stage implicit Runge-Kutta integrand network over `x` alone predicts the `q` stages `u^{n+c_j}` and `u^{n+1}` at once; 3 hidden layers of 50 units with `q = 500` (Burgers) or 4 hidden layers of 200 units with `q = 100` (Allen-Cahn), no time derivatives by autodiff | — |
| Discrete-time identification (KdV, Burgers) | 2017 | two data snapshots (199 and 201 sub-sampled points), `q`-stage network, unknown `λ_1`, `λ_2` learned with the weights | — |
| cPINN / XPINN | 2020 | domain decomposition into subdomains with separate subnets and interface losses for parallel training: cPINN on conservation laws with flux continuity, XPINN on space-time subdomains of any PDE | — |
| Physics-informed DeepONet | 2021 | branch and trunk networks learn the solution operator over parametrized PDEs with a physics residual | [DeepONet](deeponet.md) |
| PINNsFormer | 2023 | Transformer over pseudo-time sequences instead of a point-wise MLP for time-dependent PDEs, with a `Wavelet` activation | — |
| [KAN](kolmogorov-arnold-network.md) | 2024 | spline edge functions of a KAN replace the tanh MLP inside the PINN | [KAN](kolmogorov-arnold-network.md) |

## Lineage

- **Predecessors:** [multilayer perceptron](multilayer-perceptron.md) as the universal function
  approximator; Gaussian-process regression with linear PDE constraints (Raissi, Perdikaris and
  Karniadakis, 2017), sparse regression for PDE discovery (SINDy, Brunton et al., 2016) and
  mesh-free collocation methods; automatic differentiation of computational graphs.
- **Successors:** physics-informed neural operators such as physics-informed
  [DeepONet](deeponet.md) (2021),
  domain-decomposition PINNs (XPINN, cPINN), PINNsFormer (2023), KAN-based PINNs and a broad
  family of scientific machine-learning models that add differential-equation residuals to
  neural networks.

## Strengths and weaknesses

### Strengths

- Mesh-free and continuous: one small network represents a whole spatio-temporal solution and
  can be evaluated at arbitrary coordinates, with no grid or time-stepping scheme.
- Data-efficient: the PDE residual regularizes the network, so a few initial/boundary
  observations suffice; Burgers' equation reaches `6.7 · 10^-4` relative L2 error with 100 data
  points and 3,021 parameters.
- Handles forward and inverse problems with the same code: unknown PDE coefficients become
  trainable parameters and noisy, scattered data can be used directly.
- Simple implementation with automatic differentiation and a standard MLP; applies to nonlinear,
  coupled and higher-order PDEs and to multi-dimensional domains.

### Weaknesses

- Each new PDE, domain and boundary condition requires training from scratch; training is
  slower than a dedicated finite-element or finite-difference solve on forward problems and
  needs loss-weight and architecture tuning.
- Spectral bias and optimization difficulties: plain PINNs converge slowly on high-frequency,
  stiff, multiscale or shock-forming solutions and can fail to reach the accuracy of classical
  solvers without modifications or many collocation points.
- Continuous-time models need many collocation points in high dimensions; the discrete-time
  model trades that for a `q`-stage network whose output grows with the Runge-Kutta order.
- No error estimate or uncertainty by default, and the trained network is specific to one
  instance rather than a reusable operator; its inference graph is just an MLP, so the PDE
  constraint is not part of an exported ONNX model.

## SiNND

```sinnd
import std.nn

layer PINNMLP(x: [N, I]; hidden: int, depth: int, out: int) -> (y: [N, out]) {
    """
    Fully connected part of a physics-informed neural network: `depth` hidden layers of
    `hidden` units with `tanh` activation and biases, then a linear output layer with bias.
    """
    h = x
    for _ in 0:depth {
        h = Tanh(Linear(h, out=hidden))
    }
    y = Linear(h; out)
}

model PINN(coords: [N, 2]; hidden: int = 20, depth: int = 8, out: int = 1,
           lower: (float...) = (-1.0, 0.0), upper: (float...) = (1.0, 0.99))
    -> (u: [N, out]) {
    """
    Physics-informed neural network (Raissi, Perdikaris and Karniadakis, 2019) for the
    continuous-time Burgers' equation of `appendix/continuous_time_inference (Burgers)`:
    `coords` are the `(x, t)` pairs of the domain, rescaled to `[-1, 1]` per coordinate by
    `2 (coords - lower) / (upper - lower) - 1`. The official code takes `lower` and `upper`
    from the extent of the reference data, which is `x in [-1, 1]` and `t in [0, 0.99]` for
    `burgers_shock.mat`. Eight hidden layers of 20 tanh units and one linear output layer
    (9 layers, 3,021 parameters) predict `u(x, t)`. The residual
    `f = u_t + u u_x - (0.01 / pi) u_xx` and the data and physics losses of training are
    computed by automatic differentiation outside this inference graph.
    """
    lo = const(value=lower)
    hi = const(value=upper)
    h = 2.0 * (coords .- lo) ./ (hi .- lo) .- 1.0
    u = PINNMLP(h; hidden, depth, out)
}
```

- **Fidelity:** faithful: the exact inference network and input scaling of the Burgers'
  continuous-time example (`appendix/continuous_time_inference (Burgers)/Burgers.py`): 9 layers
  (8 hidden layers of 20 tanh units and a linear output), 3,021 parameters. Xavier initialization,
  the sampling of `N_u` and `N_f`, the L-BFGS training loop and the automatic-differentiation
  residual `f = u_t + u u_x - (0.01 / π) u_xx` with the loss `MSE_u + MSE_f` are training
  procedures left out; the defining PDE constraint is therefore not part of the inference graph.
  The official `layers` list `[2, 20, 20, 20, 20, 20, 20, 20, 20, 1]` has 10 entries, i.e. 8 hidden
  layers and 9 weight matrices, which is the paper's "9-layer" network with 3,021 parameters;
  `neural_net` rescales with `2 (X - lb) / (ub - lb) - 1`, where `lb` and `ub` are the extent of
  the reference data rather than the nominal domain, so `ub` is `[1, 0.99]` for `burgers_shock.mat`
  and `lower` and `upper` are hyper-parameters here; the code concatenates `[x, t]` in that order
  although the paper writes `u(t, x)`; the hidden layers use `tanh`, the output layer is linear,
  every layer has a bias, and the weights are stored `[in, out]` as in TensorFlow, which is also
  the SiNND layout (only `float32` is used). `hidden`, `depth` and `out` allow the other widths and
  depths of Tables 1 and 2: the Schrödinger network is `depth=4, hidden=100, out=2` with
  `lower = (-5.0, 0.0)`, `upper = (5.0, pi/2)` (30,802 parameters); the Navier-Stokes inverse
  network has 3 inputs `(x, y, t)` and 2 outputs (3,062 parameters) and the discrete-time networks
  take `x` alone (Allen-Cahn `depth=4, hidden=200, out=101`, 141,301 parameters), both shapes the
  model signature does not cover.
- **Std ops:** `Linear`, `Tanh`, `const`.
- **Local layers:** `PINNMLP` (the coordinate network; the PDE residual and loss are training
  terms outside SiNND).
- **ONNX:** exports with `sinnd-onnx` at the default opset 23 / IR 11: 35 nodes, 18 initializers,
  input `coords [N, 2]`, output `u [N, 1]`; ops `MatMul` 9, `Add` 9, `Tanh` 8, `Constant` 4,
  `Sub` 3, `Mul` 1, `Div` 1. `onnx.checker` full check accepts the export and the import back
  passes `sinnd-check`.
- **Numeric check:** no weights are released, so the export filled with fan-in scaled random
  weights was compared with an own transcription of the official `neural_net` (TensorFlow code
  transcribed to float32 NumPy, same normalization and layer order): the outputs agree to at most
  `1.2 · 10^-6` absolute over seeds 0-2 and batch sizes 1, 7 and 100 on coordinates drawn from the
  Burgers domain.

## References

- **Paper:** Maziar Raissi, Paris Perdikaris, George Em Karniadakis, "Physics-informed neural
  networks: A deep learning framework for solving forward and inverse problems involving
  nonlinear partial differential equations", Journal of Computational Physics 378, 686-707,
  2019. <https://doi.org/10.1016/j.jcp.2018.10.045>; Part I "Physics Informed Deep Learning
  (Part I): Data-driven Solutions of Nonlinear Partial Differential Equations",
  <https://arxiv.org/abs/1711.10561>, and Part II "Physics Informed Deep Learning (Part II):
  Data-driven Discovery of Nonlinear Partial Differential Equations",
  <https://arxiv.org/abs/1711.10566>, 2017.
- **Code:** <https://github.com/maziarraissi/PINNs> (MIT)
- **Reference implementation:** DeepXDE <https://github.com/lululxvi/deepxde>; PINNs-Torch
  <https://github.com/rezaakb/pinns-torch>
- **Further reading:** Ameya D. Jagtap, George Em Karniadakis, "Extended Physics-Informed Neural
  Networks (XPINNs): A Generalized Space-Time Domain Decomposition Based Deep Learning Framework
  for Nonlinear Partial Differential Equations", Communications in Computational Physics 28(5),
  2002-2041, 2020, <https://doi.org/10.4208/cicp.OA-2020-0164>; Ameya D. Jagtap, Ehsan Kharazmi,
  George Em Karniadakis, "Conservative physics-informed neural networks on discrete domains for
  conservation laws: Applications to forward and inverse problems", Computer Methods in Applied
  Mechanics and Engineering 365, 113028, 2020,
  <https://doi.org/10.1016/j.cma.2020.113028>; Sifan Wang, Hanwen Wang, Paris
  Perdikaris, "Learning the solution operator of parametric partial differential equations with
  physics-informed DeepONets", Science Advances 7(40), eabi8605, 2021,
  <https://arxiv.org/abs/2103.10974>; Zhiyuan Zhao, Xueying Ding, B. Aditya Prakash,
  "PINNsFormer: A Transformer-Based Framework For Physics-Informed Neural Networks", ICLR 2024,
  <https://arxiv.org/abs/2307.11833>; Tamara G. Grossmann, Urszula Julia Komorowska, Jonas Latz,
  Carola-Bibiane Schönlieb, "Can physics-informed neural networks beat the finite element
  method?", IMA Journal of Applied Mathematics 89(1), 143-174, 2024,
  <https://arxiv.org/abs/2302.04107>
