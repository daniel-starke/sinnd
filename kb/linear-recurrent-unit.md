---
name: Linear Recurrent Unit
aliases: [LRU, Linear Recurrent Units]
authors: [Antonio Orvieto, Samuel L Smith, Albert Gu, Anushan Fernando, Caglar Gulcehre, et al.]
organization: [ETH Zurich, DeepMind]
published: 2023-03-11
venue: ICML 2023
field: sequence
fields: [language, vision/classification, time-series]
tags: [rnn, recurrent, linear-recurrence, diagonal, complex-state, exponential-parameterization, parallel-scan, long-range, sequence-model, ssm-alternative]
parameters:
  sCIFAR (color): 7.9M
sinnd: faithful
---

# Linear Recurrent Unit

The Linear Recurrent Unit (LRU) is a recurrent layer with a complex diagonal linear recurrence, a
stable exponential parameterization of its eigenvalues and a per-eigenvalue input normalization. The
paper shows step by step that a plain deep RNN with these changes, a ring initialization close to
the unit disk and a normalization layer reaches accuracies close to deep state space models such as
S4, S4D and S5 on the tasks of the Long Range Arena, with training that runs in parallel over time
and a state of constant size at inference.

## Purpose and applications

Recurrent networks give fast inference on long sequences but train poorly because of vanishing and
exploding gradients and their sequential recurrence. Deep state space models (SSMs) such as S4 avoid
both problems and dominate the Long Range Arena (LRA), but they combine several ingredients: a
continuous-time system and its discretization, HiPPO-derived state matrices, structured fast kernels
and complex diagonal recurrences. Concurrent work (S4D, DSS, S5) showed that parts of the theory can
be removed without losing accuracy, which left open what actually drives the success of deep SSMs
and whether a plain RNN can match them.

The LRU answers that question directly (Section 1). Starting from a vanilla deep RNN block, the
paper linearizes the recurrence, diagonalizes its matrix over the complex numbers, so that every
layer is one multi-input, multi-output recurrence; it then shows that an exponential
parameterization `Lambda = exp(-exp(nu_log) + i exp(theta_log))` keeps the eigenvalues inside the
unit disk during training, that initializing them uniformly on a ring between `r_min` and `r_max`
reproduces for the range from 0 to 1 the spectrum of a Glorot-initialized matrix (Theorem 3.1, Lemma
3.2) and that a learned normalization `exp(gamma_log)` compensates the forward-pass blow-up near the
unit circle (Proposition 3.3, Eq. 7). The resulting six-layer models reach 89.0% on colored
sequential CIFAR-10 and 94.2% on Path-X (Table 3), and train up to 29 times faster than a tanh RNN
(Table 4). [Griffin](griffin.md) builds a language model on a gated variant of the layer.

## Key innovations

- **Linear complex diagonal recurrence (Section 3.1-3.2, Eq. 1, 4, 7):** the RNN update becomes
  `z_t = Lambda z_{t-1} + exp(gamma_log) .* (B u_t)` with a diagonal complex `Lambda`, complex `B`
  and `C`, and the readout `y_t = Re(C z_t) + D u_t`. Removing the recurrent nonlinearity raises the
  accuracy on all four tasks of Table 1, and the diagonal form can be computed by a parallel
  associative scan. All channels share one state, unlike in S4 with one state space model per
  channel.
- **Stable exponential parameterization (Section 3.3):**
  `Lambda = diag(exp(-exp(nu_log) + i exp(theta_log)))` decouples magnitude from oscillation
  frequency and keeps `|Lambda|` below 1 for any `nu_log`, unlike learning real and imaginary parts
  directly.
- **Ring initialization equivalent to Glorot (Section 3.2.1, Lemma 3.2):** for uniform `u1, u2` in
  `[0, 1]`, `nu = -0.5 log(u1 (r_max^2 - r_min^2) + r_min^2)` and `theta = 2 pi u2` sample
  `exp(-nu + i theta)` uniformly on the complex ring between `r_min` and `r_max`. With `[0, 1]` this
  recovers the unit-disk spectrum of a Glorot-initialized dense matrix in the infinite-width limit;
  tuning `r_min` and `r_max` toward the unit circle improves long-range tasks once stability is
  enforced (Table 2, Table 8).
- **Learned eigendirection normalization (Section 3.4, Eq. 7, Proposition 3.3):** near the unit
  circle the state grows with the length of the memory. One learned parameter per state direction,
  initialized as `gamma_log = log(sqrt(1 - |Lambda|^2))`, scales the input `B u_t` and removes the
  growth; Path-X needs it together with smaller initial phases.


## Architecture

Reference variant: the model for colored CIFAR-10 images read as a sequence of 1,024 pixels (Table
9): six residual blocks of width 512 with state size 384. In every block batch normalization feeds
the LRU, whose output passes through GELU and a gated linear unit `Linear(h) .* sigmoid(Linear(h))`
before it is added to the residual stream.

| Stage | Operation | Output shape |
|---|---|---|
| Input | 32x32 RGB CIFAR-10 image, pixels in raster order | `[N, 1024, 3]` |
| Encoder | per-pixel linear map 3 -> 512 with bias | `[N, 1024, 512]` |
| 6 blocks, normalization | BatchNorm over batch and sequence, eps 1e-5 | `[N, 1024, 512]` |
| | complex diagonal LRU, 384 complex state values, skip `D u_t` | `[N, 1024, 512]` |
| | GELU, GLU `out1(h) .* sigmoid(out2(h))`, residual add | `[N, 1024, 512]` |
| Pool | mean over the 1,024 sequence positions | `[N, 512]` |
| Output | linear map 512 -> 10 | `[N, 10]` |

For one input `u_t`, the layer computes `Lambda = exp(-exp(nu_log) + i exp(theta_log))`,
`z_t = Lambda z_{t-1} + exp(gamma_log) .* (B u_t)`, `y_t = Re(C z_t) + D .* u_t`, starting from
`z_0 = 0`. The state is one complex vector of `states` values per sequence and layer, not one state
per input channel: `B` is `states x H`, `C` is `H x states`, `D` is a per-channel vector of length
`H` in the Appendix A code (Eq. 1 writes `D` as a matrix). The eigenvalues are learned through
`nu_log` and `theta_log`; the initialization ranges `r_min`, `r_max` and `max_phase` only set their
starting values. `gamma_log` starts at `log(sqrt(1 - |Lambda|^2))`.

Every task uses six blocks (Table 9) with its own width `H`, state size `N`, training length and
initial ring (Table 8). The learning rate of the recurrent parameters is multiplied by the factor
given here:

| Task | H | N | Iterations | Batch | LR factor | Dropout | Ring `[r_min, r_max]` |
|---|:--:|:--:|:--:|:--:|:--:|:--:|---|
| sCIFAR-10 (color) | 512 | 384 | 180K | 50 | 0.25 | 0.1 | `[0.9, 0.999]` |
| ListOps | 128 | 256 | 80K | 32 | 0.5 | 0.0 | `[0.0, 0.99]` |
| Text | 256 | 192 | 50K | 32 | 0.1 | 0.1 | `[0.5, 0.9]` |
| Retrieval | 128 | 256 | 100K | 64 | 0.5 | 0.1 | `[0.5, 0.9]` |
| Pathfinder | 192 | 256 | 500K | 64 | 0.25 | 0.0 | `[0.9, 0.999]` |
| Path-X | 128 | 256 | 250K | 32 | 0.25 | 0.0 | `[0.999, 0.9999]` |

All tasks use the phase range `[0, 2 pi]` except Path-X, which uses `[0, pi/10]`. The models for
Pathfinder and Path-X read the sequence in both directions, and the gated linear unit of Path-X has
one linear layer instead of two (Section D.1).

## Features

- **Constant-state recurrence:** inference keeps 384 complex values per layer, whatever the length
  of the sequence; most of the work per step are the projections `B` and `C`. Training computes the
  same recurrence with a parallel associative scan.
- **Long context:** the tasks have sequences of up to 16K steps (Path-X).
- **No positional encoding:** the order of the steps enters through the recurrence alone.
- **Modalities:** the paper classifies pixel sequences, texts, pairs of documents and nested lists.
- **Checkpoints:** none, and no official repository; the paper prints the code of the layer
  (Appendix A).
- **Optimization recipe:** AdamW with 10% linear warmup from `1e-7` then cosine decay to `1e-7`; a
  smaller learning rate for the recurrent parameters and `gamma_log`, and weight decay 0.05 on all
  parameters except the recurrent ones.

## Compute and data

- **Training data:** the six tasks of the Long Range Arena, one model per task; for CIFAR-10 the
  paper uses the colored images instead of the gray ones of the benchmark.
- **Training cost:** 50K to 500K iterations on A100 GPUs with batches of 32 to 64. Table 4 reports
  15.9 steps/s on sCIFAR-10 (8x a tanh RNN), 2.1 on ListOps (1.9x), 14.7 on Text (29x), 5.7 on
  Retrieval (11.4x), 15.5 on Pathfinder (7.4x) and 2.4 on Path-X (17x), similar to S5.
- **Results:** Table 3 test accuracy: LRU 89.0 (sCIFAR-10), 60.2 (ListOps), 89.4 (Text), 89.9
  (Retrieval), 95.1 (Pathfinder) and 94.2 (Path-X). In the same order the authors' runs of S4D reach
  91.5, 60.2, 86.4, 89.5, 94.2 and 97.5 and those of S5 88.8, 58.5, 86.2, 88.9, 95.7 and 96.0; the
  published S4 has 91.1, 59.6, 86.8, 90.9, 94.2 and 96.4. On sCIFAR-10 a tanh RNN in the same blocks
  reaches 69.9%, a linear one 72.2%, the diagonal one 86.5%, the stable form 87.2%, the ring 88.1%
  and the normalization 89.0% (Tables 1 and 7).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| RG-LRU (Griffin, Hawk) | 2024 | Real-valued state with gates that depend on the input; language models | [Griffin](griffin.md) |
| S4 | 2021 | Diagonal-plus-low-rank state matrix from a continuous-time system with a learned step size; one state space model per channel, computed as a convolution | [S4](s4.md) |
| S4D / DSS / S5 | 2022 | Diagonal state matrices with a learned step size; S5 has one state for all channels, like the LRU | — |
| Gated linear attention | 2023 | Decay that depends on the input, with a matrix-valued state | [Gated Linear Attention](gated-linear-attention.md) |
| Mamba | 2023 | Diagonal state space model whose step size and input and output matrices depend on the input | [Mamba](mamba.md) |
| minGRU / minLSTM | 2024 | LSTM and GRU whose gates see only the input, so that they are linear recurrences too | [minimal RNN](min-rnn.md) |
| RetNet | 2023 | Fixed decay per head with a matrix-valued state | [RetNet](retnet.md) |

## Lineage

- **Predecessors:** [S4](s4.md) and its diagonal descendants S4D, DSS and S5, whose blocks it takes
  over; the parallel scan of linear RNNs (Martin and Cundy, 2017); the
  [Unitary Evolution RNN](unitary-rnn.md), which also controls the eigenvalues of the recurrence by
  its parameterization.
- **Successors:** [Griffin](griffin.md) with the gated RG-LRU layer. [RWKV](rwkv.md),
  [RetNet](retnet.md) and [Mamba](mamba.md) are other linear recurrences of the same year.

## Strengths and weaknesses

### Strengths

- Comes close to S4, S4D and S5 on all six tasks with a plain linear RNN, which shows that a good
  parameterization and normalization can replace the continuous-time discretization and the HiPPO
  initialization.
- The layer is simple: one diagonal complex state per layer, `O(N H)` parameters and work per step,
  constant memory at inference; it trains 1.9x to 29x faster than a tanh RNN.
- The paper isolates the contributions of linearization, diagonalization, stable exponential
  parameterization, ring initialization and `gamma` normalization with ablations, and gives a
  closed-form sampling rule (Lemma 3.2) plus a blow-up analysis (Proposition 3.3) that explain the
  design.


### Weaknesses

- The recurrence is the same for every input: unlike Mamba or Griffin it cannot decide by content
  what to keep. The paper evaluates only classifiers of the Long Range Arena, no language models.
- The ring, the phase range and the learning rate of the recurrent parameters are tuned per task
  (Tables 8 and 9), and Path-X trains only with the restricted phase range.
- `B` and `C` are complex matrices and hold most of the parameters of the recurrence, while S4 has
  only vectors per channel.
- It does not improve on the accuracy of the state space models (sCIFAR-10 89.0 against 91.5 for
  S4D, Path-X 94.2 against 97.5).

## SiNND

```sinnd
import std.nn

layer LinearRecurrentUnit(x: [N, T, H]; states: int) -> (y: [N, T, H]) {
    """
    Linear recurrent unit (paper Eq. 7): `s_t = λ s_t-1 + γ (B x_t)`, `y_t = Re(C s_t) + D x_t`, with
    a complex state that all channels share. Every state value has its own
    `λ = exp(-exp(ν) + i exp(θ))`, whose magnitude is always below 1, and a learned scale `γ` of its
    input.
    """
    param nu_log: [states]
    param theta_log: [states]
    param gamma_log: [states]
    param B_re: [states, H]
    param B_im: [states, H]
    param C_re: [H, states]
    param C_im: [H, states]
    param D: [H]
    size = exp(-exp(nu_log))
    (lr, li) = (size .* cos(exp(theta_log)), size .* sin(exp(theta_log)))
    # the projections run for all steps at once, only the recurrence is sequential
    input_re = x * B_re' .* exp(gamma_log)
    input_im = x * B_im' .* exp(gamma_log)
    (re, im) = (zeros([N, states]), zeros([N, states]))
    (all_re, all_im) = scan (ur, ui) in (input_re, input_im), axis=1 {
        (re, im) = (lr .* re .- li .* im .+ ur, lr .* im .+ li .* re .+ ui)
        yield (re, im)
    }
    y = all_re * C_re' .- all_im * C_im' .+ D .* x
}

layer LRUBlock(x: [N, T, H]; states: int) -> (y: [N, T, H]) {
    """
    Residual block (paper Fig. 1): batch norm, the recurrent unit, and GELU with a gated linear unit,
    which mixes the channels.
    """
    h = GELU(LinearRecurrentUnit(BatchNorm(x')'; states); approximate=:tanh)
    y = x + Linear(h, out=H) .* sigmoid(Linear(h, out=H))
}

model LRU(pixels: [N, T, channels]; channels: int = 3, classes: int = 10, dim: int = 512,
          states: int = 384, layers: int = 6) -> (logits: [N, classes]) {
    """
    Classifier for colored CIFAR-10 images read pixel by pixel (paper Table 9), so `T` is
    1024: six blocks and the mean over the sequence.
    """
    x = Linear(pixels, out=dim)
    for i in 0:layers {
        x = LRUBlock(x; states)
    }
    logits = Linear(Mean(x, axes=1), out=classes)
}
```

- **Fidelity:** faithful to the layer of Appendix A and the model for colored CIFAR-10 of Table 9.
  The paper does not print the code of the block; its details (GELU in the tanh form before a gated
  linear unit of two linear layers, pre-norm batch normalization) follow minimal-LRU. Left out:
  dropout, the initialization of the eigenvalues, the bidirectional models for Pathfinder and Path-X
  and the gated unit with one linear layer. The model returns scores without the final softmax.
- **Checked:** no weights are published. Small models with random weights agree with a transcription
  of Appendix A and minimal-LRU in double precision within 1.3e-4 on a range of -79 to 61 (2e-6
  relative), for sequences of 1 to 40 steps.
- **Parameters:** 7,893,770: six blocks of 1,314,432 (recurrent unit 788,096, gated linear unit
  525,312, batch normalization 1,024), the input layer (2,048) and the output layer (5,130).
- **Std ops:** `exp`, `cos`, `sin`, `zeros`, `GELU`, `BatchNorm`, `Linear`, `sigmoid`, `Mean`.
- **Local layers:** `LinearRecurrentUnit` and `LRUBlock`.
- **ONNX:** exports with `sinnd-onnx` with 239 nodes and 6 `Scan` loops, 299 nodes with the loop
  bodies.

## References

- **Paper:** Antonio Orvieto, Samuel L Smith, Albert Gu, Anushan Fernando, Caglar Gulcehre, Razvan
  Pascanu, Soham De, "Resurrecting Recurrent Neural Networks for Long Sequences", ICML 2023.
  <https://arxiv.org/abs/2303.06349>
- **Code:** no official repository; Appendix A of the paper has the JAX code of the layer.
- **Reference implementation:** minimal-LRU (JAX, unofficial, MIT)
  <https://github.com/NicolasZucchet/minimal-LRU>; LRU-pytorch (unofficial, MIT)
  <https://github.com/Gothos/LRU-pytorch>
- **Further reading:** Soham De, Samuel L. Smith, Anushan Fernando, Aleksandar Botev, George
  Cristian-Muraru, et al., "Griffin: Mixing Gated Linear Recurrences with Local Attention for
  Efficient Language Models", 2024. <https://arxiv.org/abs/2402.19427>; Eric Martin, Chris Cundy,
  "Parallelizing Linear Recurrent Neural Nets Over Sequence Length", 2017.
  <https://arxiv.org/abs/1709.04057>
