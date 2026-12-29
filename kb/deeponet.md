---
name: Deep operator network
aliases: [DeepONet, DeepONets, Deep Operator Network]
authors: [Lu Lu, Pengzhan Jin, Guofei Pang, Zhongqiang Zhang, George Em Karniadakis]
organization: [Massachusetts Institute of Technology, Brown University, Chinese Academy of Sciences, Worcester Polytechnic Institute]
published: 2019-10-08
venue: Nature Machine Intelligence 2021
field: science
fields: [science, fundamental]
tags: [operator-learning, deeponet, branch-net, trunk-net, neural-operator, pde, ode, scientific-machine-learning, surrogate, mlp, relu, mesh-free]
parameters:
  Antiderivative unstacked (100 sensors, width 40): 7,401
  Antiderivative stacked (100 sensors, width 40): 164,961
  Diffusion-reaction unstacked (100 sensors, width 100): 30,601
license: CC BY-NC-SA 4.0
sinnd: faithful
---

# Deep operator network

Deep operator network (DeepONet) learns an operator that maps an input function to an output
function from data. A branch network encodes the input function sampled at fixed sensors and a
trunk network encodes the query location; their inner product gives the output function value.
This split gives much smaller generalization error than a single fully connected network on the
same operator problem.

## Purpose and applications

Numerical ODE and PDE solvers must be run again for every input function or parameter value.
DeepONet instead approximates the solution operator `G` itself: after training, one forward pass
of the branch and trunk networks predicts `G(u)(y)` for a new input function `u` and query
location `y`. The formulation covers explicit operators (antiderivative, Legendre transform,
fractional derivatives and Laplacian) and implicit operators that are solution maps of
differential equations (a nonlinear pendulum, diffusion-reaction, advection and
advection-diffusion systems, and stochastic ODEs and PDEs). It is used as a fast surrogate in
scientific machine learning, design optimization, inverse and stochastic problems, and as the
basis of the broader family of neural operators.

## Key innovations

- **Branch and trunk networks from the operator approximation theorem**: Chen and Chen's
  universal approximation theorem for operators represents `G(u)(y)` as a sum of products of a
  functional of `u` and a function of `y`. DeepONet realizes this as a branch network
  `b(u) = [b_1, ..., b_p]` over the input function samples and a trunk network
  `t(y) = [t_1, ..., t_p]` over the query location, with the output
  `G(u)(y) ≈ sum_k b_k t_k + b_0`. The split is a strong inductive bias for operator learning.
- **Stacked and unstacked forms**: the stacked DeepONet uses `p` separate branch networks, each
  producing one scalar `b_k`. The unstacked DeepONet uses one branch network that outputs all
  `p` coefficients with shared parameters, which uses fewer parameters and generalizes better;
  it is the default in the paper and the released code.
- **Activation and bias placement**: the trunk network applies the activation in its last layer
  as well, while the branch network ends in a linear layer. Adding bias to the branch network
  and an output bias `b_0` reduces both training and test errors and makes training more stable.
- **Learning from sparse pointwise values**: training data are triples `(u, y, G(u)(y))` with
  arbitrary query locations `y`; no output grid is needed (unlike CNN or Seq2Seq baselines). The
  paper reports polynomial rates from half to fourth order and exponential convergence of test
  error with the number of training points.

## Architecture

Reference variant: the unstacked DeepONet of the antiderivative example in the official
`src/deeponet_pde.py`, which builds DeepXDE's `OpNN([m, 40, 40], [dim_x, 40, 40], "relu",
"Glorot normal", use_bias=True, stacked=False)` with `m = 100` sensors, `dim_x = 1` query
coordinate, branch and trunk width 40 and `p = 40` basis functions.
The branch network maps the input function values `u = [u(x_1), ..., u(x_100)]` to
`b ∈ R^40` through `Linear(100, 40)` with ReLU and `Linear(40, 40)` without an output
activation. The trunk network maps the query location `y` to `t ∈ R^40` through
`Linear(1, 40)` with ReLU and `Linear(40, 40)` with ReLU, so the last trunk activation is kept.
The output is the dot product `sum_k b_k t_k` plus the scalar `b_0`, taken row by row
(`einsum("bi,bi->b")`): each row pairs one input function with one query location, so a batch of
`N` rows gives `N` operator values. To evaluate one input function at many locations the code
repeats its row, which is what `OpNN._feed_dict_inputs` does when only locations are fed.

| Stage | Operation | Output shape |
|---|---|---|
| Input | function samples at 100 fixed sensors `u`, query locations `y` | `[N, 100]`, `[N, 1]` |
| Branch | `Linear(100, 40)` + ReLU, `Linear(40, 40)` (linear output) | `[N, 40]` |
| Trunk | `Linear(1, 40)` + ReLU, `Linear(40, 40)` + ReLU | `[N, 40]` |
| Merge | row-wise `sum_k b_k t_k` + bias `b_0` | `[N, 1]` |

The block has 7,401 parameters: 5,680 in the branch network (`4,040 + 1,640`), 1,720 in the
trunk network (`80 + 1,640`) and the one output bias `b_0`.

## Features

- Input is a function sampled at a fixed set of sensor locations (any number and placement) and
  a query location in any dimension; both are independent of the output resolution.
- Output is the operator value at arbitrary query locations, evaluated for a batch of input
  functions at once; sparse training sets with one query point per input function are allowed.
- Covers explicit operators, implicit ODE/PDE solution operators and stochastic operators (with
  a KL expansion or an augmented trunk input); operator parameters can be appended to `y`.
- The branch and trunk networks are modular: the paper uses fully connected networks with ReLU,
  and discusses CNN and attention subnets for structured or sequential data.
- No pre-trained checkpoint: each operator is trained from scratch, typically with Adam at a
  learning rate of 0.001; the released code uses Glorot normal initialization and biases.

## Compute and data

- **Training data:** generated by numerical solvers or analytical solutions. The antiderivative
  example uses Gaussian random field inputs with correlation length `0.2`, `m = 100` sensors,
  10,000 training functions with one query location each and 100,000 test functions, trained for
  5 × 10^4 iterations of Adam at learning rate 0.001 (Table S2 of the supplement and the defaults
  of `src/deeponet_pde.py`). The paper covers twelve problem settings: the antiderivative, the
  Legendre transform, 1-D and 2-D fractional operators, a nonlinear ODE, a gravity pendulum with
  an external force, a diffusion-reaction system, four advection cases, advection-diffusion, and
  stochastic ODE/PDE problems pathwise and in mean and standard deviation. Sensor counts range
  from 15 to 225, and Table S3 gives the network size per case: width 40 for the antiderivative
  and the ODE problems, 40 or 60 for the fractional operators and 100 for the remaining ones.
- **Training cost:** small MLPs and cheap training: 0.10 hours for the antiderivative DeepONet
  against 1.39 for the best fully connected network and 0.77 for the best Seq2Seq model, on four
  cores of an Intel Xeon Gold 6242 (Table S4); the most expensive case, the 2-D fractional
  Laplacian, takes 76.41 hours. Inference of one antiderivative output takes 1.3 × 10^-4 s versus
  8.0 × 10^-4 s for the numerical solver, and the gap grows to 1.5 × 10^-4 s versus 117.6 s for
  the 1-D fractional operator (Table S5).
- **Results:** on the antiderivative operator (Table S6, mean and standard deviation over runs)
  the unstacked DeepONet with bias has the lowest test MSE, `2.0 × 10^-6 ± 6.2 × 10^-7`, ahead of
  the unstacked variant without bias (`2.3 × 10^-6`), the stacked variants with and without bias
  (`9.8 × 10^-6` and `1.1 × 10^-5`), the best Seq2Seq model (`8.9 × 10^-6`), the best fully
  connected network (`7.0 × 10^-5`) and the best ResNet (`1.3 × 10^-4`); the generalization error
  of the DeepONets is much smaller than that of the baselines. The paper also reports polynomial
  convergence rates from half to fourth order and exponential convergence of the test error with
  the size of the training set.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Stacked DeepONet | 2019 | `p` separate branch networks each output one scalar `b_k`; more parameters (164,961 vs 7,401 for the antiderivative geometry) and larger generalization error | — |
| Unstacked DeepONet | 2019 | one branch network outputs all `p` coefficients with shared weights; default in the paper and code | — |
| DeepONet with bias | 2019 | adds biases to the branch layers and an output bias `b_0`; lower test error and more stable training | — |
| Subnet variants (CNN, ResNet, Fourier features) | 2019-2022 | replace the branch or trunk network by another architecture for structured inputs or high-frequency features | — |
| Physics-informed DeepONet | 2021 | adds PDE residuals evaluated by automatic differentiation to the operator loss | — |
| POD-DeepONet | 2022 | replaces the trunk network by precomputed proper orthogonal decomposition modes; the branch predicts their coefficients | — |
| MIONet | 2022 | tensor-product multiple-input operator with several branch/trunk pairs, one per input function | — |

## Lineage

- **Predecessors:** Chen and Chen's universal approximation theorem for operators (1995);
  fully connected networks, ResNets and Seq2Seq models used as baselines; [PINN](pinn.md) for
  physics-informed training with differential-equation residuals.
- **Successors:** the [Fourier neural operator](fourier-neural-operator.md) (2020) and other
  neural operators;
  physics-informed DeepONet (2021), POD-DeepONet (2022), MIONet (2022) and related
  operator-learning architectures.

## Strengths and weaknesses

### Strengths

- The branch/trunk split gives a strong inductive bias and much smaller generalization error
  than a single fully connected network or ResNet with the same data.
- Accepts unstructured sensor locations and arbitrary query points; no output grid is needed,
  so training sets can contain a single point per input function.
- Simple MLP subnets and modest parameter counts: 7,401 parameters for the antiderivative
  configuration, with fast inference compared with solving the equation numerically.
- Modular formulation covers explicit and implicit operators, parametric operators (append the
  parameter to the query location) and stochastic problems, and the subnets can be replaced.

### Weaknesses

- Needs many solution evaluations from a numerical solver to generate training data; the
  training set is a product of input functions and query locations, which makes training
  expensive compared with function approximation.
- Sensor locations must be the same for every input function, and each new operator is trained
  from scratch; there is no reusable pre-trained backbone in the original formulation.
- Fully connected subnets do not exploit regular grid structure; CNN or attention variants are
  needed when the input is an image or a long sequence.
- Accuracy depends strongly on the sensor count, the input function space and the network
  size; the paper reports no error bound and notes that width and depth theory is still open.

## SiNND

```sinnd
import std.nn

layer BranchNet(u: [N, M]; width: int = 40, p: int = 40) -> (b: [N, p]) {
    """
    Branch network of a DeepONet: maps an input function sampled at `M` fixed sensors
    `[u(x_1), ..., u(x_M)]` to the `p` coefficients `b_k`. Its last layer is linear.
    """
    h = ReLU(Linear(u, out=width))
    b = Linear(h, out=p)
}

layer TrunkNet(y: [N, D]; width: int = 40, p: int = 40) -> (t: [N, p]) {
    """
    Trunk network of a DeepONet: maps a query location `y` in `R^D` to the `p` basis
    functions `t_k`; the activation is applied in the last layer as well (paper §2.2).
    """
    h = ReLU(Linear(y, out=width))
    t = ReLU(Linear(h, out=p))
}

model DeepONet(u: [N, 100], y: [N, 1]; width: int = 40, p: int = 40) -> (g: [N, 1]) {
    """
    Unstacked DeepONet with bias of the antiderivative example (100 sensors, 1-D query
    locations, width = p = 40, ReLU): the branch network encodes the values of the input
    function at the sensors, the trunk network the query location, and their dot product
    gives `G(u)(y) = sum_k b_k t_k + b_0`. Row `i` pairs the input function `u[i]` with the
    location `y[i]`, as `einsum("bi,bi->b")` of the official code does; one function at many
    locations is evaluated by repeating its row.
    """
    param bias: [1]
    b = BranchNet(u; width, p)
    t = TrunkNet(y; width, p)
    g = Sum(b .* t, axes=(-1,), keepdims=true) .+ bias
}
```

- **Fidelity:** faithful: the inference graph of the unstacked DeepONet with bias of the
  antiderivative example in `src/deeponet_pde.py`, which builds DeepXDE's
  `OpNN([m, 40, 40], [dim_x, 40, 40], "relu", "Glorot normal", use_bias=True, stacked=False)`
  for `m = 100`, `dim_x = 1`, `width = p = 40`. Both subnets have two dense layers; the branch
  output is linear and the trunk applies ReLU also to its output, every `Linear` has a bias and
  the output adds `b_0` (7,401 parameters: 5,680 branch, 1,720 trunk, 1 bias). The merge is the
  row-wise dot product `einsum("bi,bi->b")` of `OpNN.build`, so `u` and `y` share the batch dim
  and one input function at many locations is evaluated by repeating its row, as
  `_feed_dict_inputs` does. Table S3 of the supplement lists trunk depth 3 and branch depth 2 for
  this configuration, counting the trunk's input layer because the trunk activates its output.
  Weights are `[in, out]` as in TensorFlow, which is also the SiNND layout. Left out: training
  (Adam at `lr = 0.001`, 5 × 10^4 iterations, 10,000 training functions, Glorot normal
  initialization), the stacked variant (164,961 parameters for the same geometry: 40 branch
  networks of 4,081 parameters, the 1,720-parameter trunk and the output bias) and the other
  problem settings (for example the diffusion-reaction case with width 100 and a 2-D query).
- **Std ops:** `Linear`, `ReLU`, `Sum` and broadcasting `.*` and `.+`.
- **Local layers:** `BranchNet` and `TrunkNet` (the two-layer MLP subnets); the model declares
  the output bias `bias: [1]`.
- **ONNX:** exports with `sinnd-onnx` at the default opset 23 / IR 11: 15 nodes, 9 initializers,
  inputs `u [N, 100]` and `y [N, 1]`, output `g [N, 1]`; ops `Add` 5, `MatMul` 4, `Relu` 3,
  `Mul` 1, `Constant` 1, `ReduceSum` 1. `onnx.checker` full check accepts the export and the
  import back passes `sinnd-check`.
- **Numeric check:** no weights are released, so the export filled with fan-in scaled random
  weights was compared with an own NumPy transcription of `OpNN.build` (branch with a linear
  output, trunk with an activated output, row-wise dot product plus `b_0`): the outputs agree to
  at most `1.7 × 10^-6` absolute over seeds 0-2 and batch sizes 1, 5 and 33.

## References

- **Paper:** Lu Lu, Pengzhan Jin, Guofei Pang, Zhongqiang Zhang, George Em Karniadakis,
  "Learning nonlinear operators via DeepONet based on the universal approximation theorem of
  operators", Nature Machine Intelligence 3, 218-229, 2021.
  <https://doi.org/10.1038/s42256-021-00302-5>; earlier preprint "DeepONet: Learning nonlinear
  operators for identifying differential equations based on the universal approximation theorem
  of operators", <https://arxiv.org/abs/1910.03193>, 2019.
- **Code:** <https://github.com/lululxvi/deeponet> (CC BY-NC-SA 4.0); supplementary information
  of the journal version, <https://doi.org/10.1038/s42256-021-00302-5>
- **Reference implementation:** DeepXDE <https://github.com/lululxvi/deepxde>; NVIDIA Modulus
  DeepONet
  <https://docs.nvidia.com/deeplearning/modulus/modulus-v2209/user_guide/neural_operators/deeponet.html>
- **Further reading:** Tianping Chen and Hong Chen, "Universal approximation to nonlinear
  operators by neural networks with arbitrary activation functions and its application to
  dynamical systems", IEEE Transactions on Neural Networks 6(4), 911-917, 1995; Sifan Wang,
  Hanwen Wang, Paris Perdikaris, "Learning the solution operator of parametric partial
  differential equations with physics-informed DeepONets", Science Advances 7(40), eabi8605, 2021,
  <https://arxiv.org/abs/2103.10974>; Lu Lu et al., "A comprehensive and fair comparison of two
  neural operators (with practical extensions) based on FAIR data", Computer Methods in Applied
  Mechanics and Engineering 393, 114778, 2022, <https://arxiv.org/abs/2111.05512>; Pengzhan Jin,
  Shuai Meng, Lu Lu, "MIONet: Learning multiple-input operators via tensor product", SIAM
  Journal on Scientific Computing 44(6), A3490-A3514, 2022, <https://arxiv.org/abs/2202.06137>
