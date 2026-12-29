---
name: Neural Turing Machine
aliases: [NTM]
authors: [Alex Graves, Greg Wayne, Ivo Danihelka]
organization: [Google DeepMind]
published: 2014-10-20
field: fundamental
fields: [sequence]
tags: [memory-augmented, external-memory, attention, rnn, algorithmic]
parameters:
  NTM copy, LSTM controller: 67,561
  NTM copy, feedforward controller: 17,162
license: BSD-3-Clause
sinnd: simplified
---

# Neural Turing Machine

A recurrent controller coupled to an external memory matrix through differentiable read and write
heads. Graves, Wayne and Danihelka (2014) addressed the memory by content and by location with
soft attention weights, so the whole machine trains end to end by gradient descent, and showed
that it learns simple algorithms such as copying and sorting that generalize to longer sequences
than an LSTM.

## Purpose and applications

Built to give neural networks a working memory that is separate from their computation, so they
can store and retrieve data over long sequences and learn algorithms. Its addressing mechanisms
introduced soft attention over memory, a precursor of the attention in
[transformers](transformer.md); applications grew through its successor, the differentiable
neural computer (graph traversal, question answering), and memory-augmented few-shot learners.

## Key innovations

- **Differentiable external memory**: an `R x W` matrix read as `r = Σ w(i) M(i)` and written by
  erase and add vectors, `M(i) ← M(i) (1 - w(i) e) + w(i) a`, with soft weightings `w`.
- **Content addressing**: cosine similarity between a key and every row, sharpened by a key
  strength `β` and normalized by softmax.
- **Location addressing**: interpolation with the previous weighting through a gate `g`, a
  circular convolution with a shift distribution `s`, and sharpening with `γ ≥ 1`, which lets a
  head iterate over consecutive rows.

## Architecture

At every step the controller receives the input and the previous read vectors; its output
parameterizes each head (key, `β`, `g`, `s`, `γ`, and for write heads erase and add vectors); the
read vectors and the controller output give the step's output. Reference variant: the copy task
with an LSTM controller of 100 units, one read and one write head and 128 x 20 memory.

| Stage | Operation | Output shape |
|---|---|---|
| Input | 8 bits and a delimiter per step | `[N, T, 9]` |
| Controller | LSTM over input and previous read | `[N, 100]` per step |
| Heads | content and location addressing over 128 rows | `[N, 128]` per head |
| Read | weighted sum of memory rows | `[N, 20]` |
| Write | erase and add | `[N, 128, 20]` |
| Output | sigmoid of linear map of controller output and read | `[N, T, 8]` |

## Features

- Sequence input and output of arbitrary length; memory size is independent of the controller
  size.
- Learned programs for copy, repeat copy, associative recall, dynamic N-grams and priority sort
  generalize to longer sequences than seen in training.
- Memory accesses can be inspected through the head weightings.
- Training is unstable and sensitive to initialization (memory contents, read vectors).

## Compute and data

- **Training data:** synthetic algorithmic tasks (random binary vectors of 8 bits, sequences of 1
  to 20 vectors for copy).
- **Training cost:** RMSProp with momentum 0.9, learning rate 1e-4 or 3e-5, gradients clipped to
  `(-10, 10)`.
- **Results:** on copy the NTM with an LSTM controller (67,561 parameters) learns faster and
  generalizes to sequences of length 120 after training on up to 20, where an LSTM of 3 x 256
  units (1.35M parameters) fails beyond the training lengths.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| NTM with feedforward controller | 2014 | No recurrent state; memory is the only state | — |
| Memory networks | 2014 | Read-only memory of the input with attention; no learned writes | [Memory network](memory-network.md) |
| Differentiable neural computer (DNC) | 2016 | Dynamic memory allocation, usage vector and temporal link matrix instead of shifts | — |
| Memory-augmented neural network (MANN) | 2016 | Least-recently-used write addressing for one-shot learning | — |
| Sparse access memory | 2016 | Sparse reads and writes to scale to large memories | — |
| NTM with constant memory initialization | 2018 | Stable training by constant initial memory (Collier and Beel) | — |

## Lineage

- **Predecessors:** [LSTM](lstm.md), soft attention of
  [RNNsearch](bahdanau-attention.md), [Hopfield networks](hopfield-network.md) as
  content-addressable memory.
- **Successors:** DNC, [memory networks](memory-network.md), MANN,
  [transformers](transformer.md) and their memory variants, [Titans](titans.md).

## Strengths and weaknesses

### Strengths

- Separates memory from computation; memory capacity grows without more parameters.
- Learns simple algorithms that generalize to longer inputs than an LSTM.
- Interpretable memory access patterns.

### Weaknesses

- Training is unstable and slow to converge; results depend on initialization and
  hyper-parameters.
- Sequential reads and writes cannot be parallelized over time; cost grows with the memory size at
  every step.
- Superseded in practice by attention-based models and the DNC.

## SiNND

```sinnd
import std.nn

layer Addressing(h: [N, H], memory: [N, R, W], previous: [N, R]) -> (w: [N, R]) {
    """Head: content addressing, interpolation, circular shift by -1, 0, 1 and sharpening."""
    (key, strength, gate, shift, sharpness) = Split(Linear(h, out=W + 6), (W, 1, 1, 3, 1),
                                                    axis=-1)
    dot = Sum(memory .* Unsqueeze(key, axis=1), axes=-1)
    norms = sqrt(Sum(memory.^2, axes=-1)) .* Unsqueeze(sqrt(Sum(key.^2, axes=-1)), axis=-1)
    beta = log(exp(strength) + 1.0)                                  # softplus, β > 0
    content = Softmax(beta .* (dot ./ (norms + 1e-8)), axis=-1)      # w^c
    g = sigmoid(gate)
    gated = g .* content .+ (1.0 - g) .* previous                    # w^g
    s = Softmax(shift, axis=-1)
    next = Concat(gated[:, 1:end], gated[:, 0:1], axis=1)
    last = Concat(gated[:, -1:end], gated[:, 0:-1], axis=1)
    shifted = next .* s[:, 0:1] .+ gated .* s[:, 1:2] .+ last .* s[:, 2:3]
    sharpened = shifted.^(log(exp(sharpness) + 1.0) + 1.0)           # γ ≥ 1
    w = sharpened ./ Sum(sharpened, axes=-1, keepdims=true)
}

model NeuralTuringMachine(x: [N, T, 9]; hidden: int = 100, rows: int = 128, width: int = 20,
                          outputs: int = 8)
    -> (y: [N, T, outputs]) {
    """Copy task: LSTM controller, one read and one write head, 128 x 20 memory."""
    state initial_memory: [rows, width]
    """Fixed random memory contents at the start of every sequence."""
    state initial_read: [width]
    memory = zeros([N, rows, width]) .+ initial_memory
    read = zeros([N, width]) .+ initial_read
    h = zeros([N, hidden])
    c = zeros([N, hidden])
    read_weight = zeros([N, rows])
    write_weight = zeros([N, rows])
    y = scan xt in x, axis=1 {
        (h, c) = LSTMCell(Concat(xt, read, axis=-1), h, c; hidden)      # controller
        read_weight = Addressing(h, memory, read_weight)
        read = Sum(Unsqueeze(read_weight, axis=-1) .* memory, axes=1)          # r = Σ w M
        write_weight = Addressing(h, memory, write_weight)
        erase = sigmoid(Linear(h, out=width))
        add = Linear(h, out=width)
        location = Unsqueeze(write_weight, axis=-1)
        memory = memory .* (1.0 - location .* Unsqueeze(erase, axis=1))
        memory = memory .+ location .* Unsqueeze(add, axis=1)
        yield sigmoid(Linear(Concat(h, read, axis=-1), out=outputs))
    }
}
```

- **Fidelity:** simplified: the copy-task NTM in the form of pytorch-ntm (input concatenated with
  the previous read, output from the controller output and the current read, fixed random initial
  memory and read vector), 62,660 parameters against the paper's 67,561, whose exact controller
  and head parameterization are not published. Shifts are limited to -1, 0, 1; softplus is written
  as `log(exp(x) + 1)`.
- **Std ops:** `LSTMCell`, `Linear`, `Split`, `Concat`, `Softmax`, `Sum`, `Unsqueeze`, `sigmoid`,
  `exp`, `log`, `sqrt`, `zeros`.
- **Local layers:** `Addressing`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Alex Graves, Greg Wayne, Ivo Danihelka, "Neural Turing machines", arXiv 2014.
  <https://arxiv.org/abs/1410.5401>
- **Code:** no official code was released.
- **Reference implementation:** pytorch-ntm <https://github.com/loudinthecloud/pytorch-ntm>
- **Further reading:** Graves et al., "Hybrid computing using a neural network with dynamic
  external memory", Nature 2016, <https://doi.org/10.1038/nature20101>; Santoro et al., "One-shot
  learning with memory-augmented neural networks", ICML 2016, <https://arxiv.org/abs/1605.06065>;
  Collier and Beel, "Implementing neural Turing machines", ICANN 2018,
  <https://arxiv.org/abs/1807.08518>
