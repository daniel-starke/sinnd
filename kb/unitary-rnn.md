---
name: Unitary Evolution RNN
aliases: [uRNN, Unitary RNN, Orthogonal RNN]
authors: [Martin Arjovsky, Amar Shah, Yoshua Bengio]
organization: [Universidad de Buenos Aires, University of Cambridge, Université de Montréal]
published: 2015-11-20
venue: ICML 2016
field: sequence
fields: [language, time-series, speech]
tags: [rnn, recurrent, unitary, orthogonal, complex, long-term-dependencies, fft, modrelu]
parameters:
  Copying memory, 128 units: 6.2K
  Adding problem, 512 units: 8.2K
license: BSD-3-Clause
sinnd: faithful
---

# Unitary Evolution RNN

A recurrent network whose hidden-to-hidden matrix is unitary, the complex generalization of an
orthogonal matrix: it preserves the norm of the state, so repeated application neither shrinks nor
grows a gradient. The matrix is never stored but composed from a diagonal, a reflection, a fixed
permutation and a Fourier transform, so `O(n)` parameters and `O(n log n)` work per step give a
hidden layer of any width with eigenvalues of absolute value exactly one.

## Purpose and applications

Vanishing and exploding gradients come from the state-to-state Jacobian `D W`: a `W` whose
eigenvalues drift away from one makes the product over `T` steps shrink or blow up exponentially,
which is what the gates of an LSTM and the careful initialization of an IRNN only mitigate. Fixing
`W` to be unitary puts every eigenvalue on the unit circle by construction, and with a ReLU-like
nonlinearity the spectral norm of the Jacobian is bounded by one at every step, so the bound on
`∂C/∂h_t` is uniform in `T` and gradient clipping becomes unnecessary.

The family was built for exactly the tasks where a long memory is measurable: copying a ten-symbol
sequence after up to 500 blank steps, the adding problem, and pixel-by-pixel MNIST. Its lasting
contribution is the recipe rather than a deployed model: a large matrix is a product of cheap
structured factors, whose parameters receive the gradient.

## Key innovations

- **Unitary recurrence**: the hidden state is complex and the recurrent matrix `W` satisfies
  `W* W = I`, so `‖W h‖ = ‖h‖` for every step and the forward pass cannot saturate the state norm.
- **`O(n)` parameters for an `n × n` matrix**: `W = D3 R2 F⁻¹ D2 Π R1 F D1` composes three blocks
  without parameters (two Fourier transforms and a fixed permutation) with diagonal phases and
  reflections, keeping `3n` angles and two complex `n`-vectors, `7n` real numbers, instead of `n²`
  weights.
- **Gradient bound with ReLU**: for a diagonal Jacobian `D` with entries at most one,
  `‖∂C/∂h_t‖ ≤ ‖∂C/∂h_T‖ · Π ‖D_k‖ ≤ ‖∂C/∂h_T‖`, a bound that does not depend on the sequence
  length; no gradient clipping is needed.
- **Complex state in a real framework**: the complex vector is carried as its real and imaginary
  parts and every complex matrix product is the real block matrix `[[A, -B], [B, A]]` of Eq. 7, so
  the whole model is plain real arithmetic.
- **modReLU**: the nonlinearity rescales the modulus and keeps the phase, `σ(z) = (|z| + b) z/|z|`
  if `|z| + b ≥ 0` else `0`, with one bias per complex unit; separate ReLUs on the real and
  imaginary parts destroy the phase and trained poorly in the paper's tests.

## Architecture

The hidden layer holds `n_h` complex units and follows the plain recurrence
`z_t = W h_{t-1} + V x_t`, `h_t = σ_modReLU(z_t)`, with a complex input matrix `V ∈ C^{n_h × n_in}`
and a learned initial state `h_0`. `W` is the composition of Eq. 6. The state passes, in this order,
the diagonal `D1`, the Fourier transform `F`, the reflection `R1`, the permutation `Π`, the diagonal
`D2`, the inverse Fourier transform `F⁻¹`, the reflection `R2` and the diagonal `D3`. The diagonals
hold `D_jj = exp(i w_j)` with one angle per unit; a reflection is `R = I - 2 v v* / ‖v‖²`, stored as
its complex vector `v`; `F` is the `1/√n`-normalized discrete Fourier transform, which the paper
applies with an FFT and which needs no storage. The real output layer `U ∈ R^{n_o × 2n_h}` reads the
stacked real and imaginary parts, `o_t = U (Re h_t, Im h_t) + b_o`, and a softmax over the
categories turns `o_t` into predictions. Reference variant: the 128-unit copying-memory model of
section 5.1.

| Stage | Operation | Output shape |
|---|---|---|
| Input | one of 10 symbols per step | `[N, T]` |
| Input map | complex `V ∈ C^{10×128}` | `[N, T, 256]` |
| Recurrence | unitary `W = D3 R2 F⁻¹ D2 Π R1 F D1` on (real, imag) | `[N, T, 256]` |
| Nonlinearity | modReLU `(|z| + b) z/|z|`, one bias per unit | `[N, T, 256]` |
| Readout | real `U ∈ R^{9×256}` and softmax over 8 symbols and the blank | `[N, T, 9]` |

## Features

- Strictly causal and streaming: one state vector of `2n_h` reals, constant memory per step, and the
  same unitary applied at every step.
- The recurrent matrix has `3n_h` angles and two complex vectors and is applied as two Fourier
  transforms plus `O(n_h)` elementwise work instead of a dense `n_h × n_h` product.
- The state norm is preserved through the recurrence, so input, state and output stay on the same
  scale and no gradient clipping or gate bias initialization is needed.
- There are no gates, no layer normalization and no auxiliary losses.
- Because `W` is unitary it is invertible for free (`W⁻¹ = W*`), so with an invertible nonlinearity
  the states could be recomputed in the backward pass instead of stored. The paper proposes this but
  does not do it.
- No pre-trained checkpoints were published; the official code is a Theano experiment.

## Compute and data

- **Training data:** synthetic copying memory and adding tasks, and MNIST read pixel by pixel (also
  with one fixed random permutation of the pixel order).
- **Training cost:** RMSProp with learning rate `10⁻³` and decay 0.9, no gradient clipping for the
  uRNN; on the copying task the uRNN converges after few iterations, while the LSTM stays at the
  memoryless baseline for lags beyond 100.
- **Results:** copying memory with 128 units and about 6.5K parameters solves lags of 100, 200, 300
  and 500 perfectly, where the tanh RNN never beats the baseline and the LSTM (40 units, about the
  same parameter count) only for a lag of 100; the adding problem with 512 units (about 9K
  parameters) beats the 0.167 baseline for `T` up to 400, like an LSTM with 60K parameters, while a
  tanh RNN with 16K never does; pixel MNIST reaches 95.1 % (LSTM 98.2 %) in the natural order and
  91.4 % (LSTM 88 %) on permuted pixels, the state of the art on that task at the time, after fewer
  than 20K iterations.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Full-capacity uRNN | 2016 | learns all `n²` phases of a unitary matrix by projection or a unitary penalty instead of composing fixed blocks; more expressive, `O(n²)` storage | — |
| Tunable efficient unitary RNN (EURNN) | 2016 | composes `2 × 2` unitary rotations into a sparse, layered mesh; capacity `L` from 1 to `n` trades expressiveness for speed, no FFT | — |
| Orthogonal RNN with Householder reflections | 2016 | real orthogonal matrices as products of Householder reflections | — |

## Lineage

- **Predecessors:** [Simple recurrent network](elman-rnn.md) (the recurrence it constrains),
  [Long short-term memory](lstm.md) and [Gated recurrent unit](gru.md) (the gated answer to the same
  problem), orthogonally initialized RNNs (Saxe et al. 2014) and the IRNN of Le et al. (2015, the
  identity-initialized ReLU RNN), and Fastfood (Le et al. 2010), whose structured random matrices
  gave the composition idea.
- **Successors:** the full-capacity uRNN and EURNN (the parametrization became complete and faster),
  and orthogonal RNNs through Householder products.

## Strengths and weaknesses

### Strengths

- The gradient bound is a construction, not a heuristic: with a ReLU-like nonlinearity no choice of
  the weights can make the propagated gradient grow with the sequence length. It can still vanish,
  since the nonlinearity sets units to zero.
- `O(n)` recurrent parameters and `O(n log n)` work per step make very wide hidden layers
  affordable, which matters because the fixed-size state is the memory bottleneck of a recurrent
  model.
- Trains without clipping, without gate biases and without the slow start of gated cells; on the
  copying task it leaves the memoryless plateau almost immediately.
- The state does not saturate the way an LSTM's does: the paper measures hidden-state norms that
  still grow steadily after 1,000 steps. An LSTM trained on the adding problem with 750 steps had
  only learned the first of the two numbers (correlation 0.991).

### Weaknesses

- The composition spans only a restricted subgroup of the unitary matrices; the paper's own line of
  work (full-capacity uRNN, EURNN) exists because this limits expressiveness.
- There is no data-dependent forgetting: the rotation is the same at every step, so the only way the
  network can discard information is through the modReLU modulus, unlike the gates of an LSTM.
- Complex arithmetic costs four real multiplications per complex one, and the speed depends on a
  fast FFT.
- The permutation between the two Fourier transforms is a hand-chosen fixed matrix, one more
  structural hyper-parameter that the gradient never sees.
- BPTT still needs the intermediate states unless the nonlinearity is made invertible, and all
  results come from small synthetic tasks and MNIST.

## SiNND

```sinnd
import std.nn

layer Rotation(z: [N, hidden, 2]; hidden: int) -> (y: [N, hidden, 2]) {
    """The diagonal matrix `D`: unit `j` is multiplied by `exp(i angle_j)`."""
    param angle: [hidden]
    (re, im) = (z[..., 0], z[..., 1])
    y = Stack(re .* cos(angle) - im .* sin(angle), im .* cos(angle) + re .* sin(angle), axis=-1)
}

layer Reflection(z: [N, hidden, 2]; hidden: int) -> (y: [N, hidden, 2]) {
    """The matrix `R = I - 2 v v* / |v|^2`."""
    param v_re: [hidden, 1]
    param v_im: [hidden, 1]
    (re, im) = (z[..., 0], z[..., 1])
    scale = 2.0 ./ Sum(v_re .* v_re + v_im .* v_im)
    dot_re = (re * v_re + im * v_im) .* scale             # v* z
    dot_im = (im * v_re - re * v_im) .* scale
    y = z - Stack(dot_re * v_re' - dot_im * v_im', dot_re * v_im' + dot_im * v_re', axis=-1)
}

layer Fourier(z: [N, hidden, 2]; hidden: int, inverse: bool = false) -> (y: [N, hidden, 2]) {
    """The Fourier transform `F` or its inverse, scaled to be unitary."""
    y = DFT(z; inverse) * hidden^ifelse(inverse, 0.5, -0.5)
}

layer ModReLU(z: [N, hidden, 2]; hidden: int) -> (y: [N, hidden, 2]) {
    """Eq. 8: the threshold changes the absolute value and keeps the phase."""
    param bias: [hidden, 1]
    modulus = sqrt(Sum(z .* z; axes=(-1,), keepdims=true))
    y = z .* (ReLU(modulus .+ bias) ./ (modulus + 1e-5))
}

layer UnitaryRecurrence(drive: [N, T, D]; hidden: int) -> (states: [N, T, D]) {
    """
    `h_t = modReLU(W h_(t-1) + V x_t)` with the unitary `W = D3 R2 F^-1 D2 P R1 F D1` (Eq. 6) on
    `hidden` complex units, held as pairs of a real and an imaginary part.
    """
    param initial: [hidden, 2]
    state permutation: [hidden]                            # `P`: random, but fixed
    let d1 = Rotation(; hidden)
    let r1 = Reflection(; hidden)
    let d2 = Rotation(; hidden)
    let r2 = Reflection(; hidden)
    let d3 = Rotation(; hidden)
    let activation = ModReLU(; hidden)
    h = Expand(initial, [N, hidden, 2])
    states = scan drive_t in Rearrange(drive, [N, T, (hidden, P)], [N, T, hidden, P]), axis=1 {
        z = r1(Fourier(d1(h); hidden))
        z = d2(Gather(z, permutation, axis=1))
        z = d3(r2(Fourier(z; hidden, inverse=true)))
        h = activation(z + drive_t)
        yield h
    }
    states = Rearrange(states, [N, T, hidden, P], [N, T, (hidden, P)])
}

model UnitaryRNN(@dtype(:int64) symbols: [N, T]; hidden: int = 128, inputs: int = 10,
                 outputs: int = 9)
    -> (prob: [N, T, outputs]) {
    """The copying memory model of section 5.1: 8 symbols, a blank and, as input, a delimiter."""
    h = UnitaryRecurrence(Embedding(symbols; num=inputs, dim=2 * hidden); hidden)
    prob = Softmax(Linear(h, out=outputs))
}

model UnitaryRNNLast(x: [N, T, inputs]; inputs: int = 2, hidden: int = 512, outputs: int = 1)
    -> (y: [N, outputs]) {
    """
    One result after the last step: the adding problem of section 5.2, or with `inputs=1` and
    `outputs=10` the logits of the MNIST digits read pixel by pixel in section 5.3.
    """
    h = UnitaryRecurrence(Linear(x, out=2 * hidden, use_bias=false); hidden)
    y = Linear(h[:, end - 1], out=outputs)
}
```

- **Fidelity:** faithful: the composition of Eq. 6 applied step by step as in the official code,
  with its guard of 1e-5 in the modReLU. `UnitaryRNN` is the copying model with 6,153 parameters
  (paper: roughly 6,500) and, like the code, 9 outputs, since the delimiter is never predicted.
  `UnitaryRNNLast` is the model of the adding problem (8,193 parameters; paper: almost 9K) and, with
  other settings, the MNIST classifier (16,394). The fixed random permutation is a `state`. The code
  multiplies by the reflection of the conjugate vector, which is the same family of matrices. Left
  out: training.
- **Std ops:** `Stack`, `cos`, `sin`, `Sum`, `DFT`, `sqrt`, `ReLU`, `Expand`, `Rearrange`, `Gather`,
  `Embedding`, `Softmax`, `Linear`.
- **Local layers:** `Rotation`, `Reflection`, `Fourier` and `ModReLU` (the building blocks on pairs
  of a real and an imaginary part) and `UnitaryRecurrence`.
- **ONNX:** both models export with `sinnd-onnx` (18 and 21 nodes, one `Scan`, `DFT` ops inside),
  with a warning that the permutation is cast from a float to an integer. With random weights they
  agree with a NumPy transcription of the official code: probabilities within 2e-6 after 40 and 70
  steps, the adding model within 6e-6 after 200 steps and the MNIST model within 3e-4 on values up
  to 3 after 784 steps.

## References

- **Paper:** Martin Arjovsky, Amar Shah, Yoshua Bengio, "Unitary Evolution Recurrent Neural
  Networks", ICML 2016. <https://arxiv.org/abs/1511.06464>
- **Code:** Theano, <https://github.com/amarshah/complex_RNN> (BSD-3-Clause)
- **Reference implementation:** TensorFlow, <https://github.com/rand0musername/urnn>; a PyTorch
  EUNN/EURNN cell, <https://pypi.org/project/torch-eunn>
- **Further reading:** Scott Wisdom, Thomas Powers, John Hershey, Jonathan Le Roux, Les Atlas,
  "Full-Capacity Unitary Recurrent Neural Networks", NIPS 2016, <https://arxiv.org/abs/1611.00035>;
  Li Jing, Yichen Shen, Tena Dubcek, John Peurifoy, Scott Skirlo, Yann LeCun, Max Tegmark, Marin
  Soljačić, "Tunable Efficient Unitary Neural Networks (EUNN) and their application to RNNs", ICML
  2017, <https://arxiv.org/abs/1612.05231>; Zakaria Mhammedi, Andrew Hellicar, Ashfaqur Rahman,
  James Bailey, "Efficient Orthogonal Parametrisation of Recurrent Neural Networks Using Householder
  Reflections", ICML 2017, <https://arxiv.org/abs/1612.00188>
