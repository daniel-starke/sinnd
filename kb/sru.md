---
name: Simple Recurrent Unit
aliases: [SRU, Bi-SRU, simple recurrent unit]
authors: [Tao Lei, Yu Zhang, Sida I. Wang, Hui Dai, Yoav Artzi]
organization: [ASAPP Inc., Google Brain, Princeton University, Cornell University]
published: 2017-09-08
venue: EMNLP 2018
field: sequence
fields: [language, speech]
tags: [rnn, recurrent, elementwise-recurrence, highway, gated-recurrence, text-classification, question-answering, machine-translation, language-model, speech-recognition]
parameters:
  Sentence classifier (2 x 128): 204K
  SQuAD Document Reader (6 bidirectional layers): 3.2M
  enwik8 (12 layers, projection 512): 49M
license: MIT
sinnd: faithful
---

# Simple Recurrent Unit

A recurrent unit whose state is a per-dimension gated average of the previous state and the
projected input, and whose gates read the state through a point-wise weight instead of a matrix.
Every hidden dimension therefore evolves independently, so a layer computes all of its matrix
products for all timesteps in one batched multiplication and runs the recurrence as a cheap
elementwise loop — 5 to 9 times faster than a cuDNN LSTM on the paper's classification and question
answering tasks, at equal or better accuracy.

## Purpose and applications

An LSTM or GRU cell hides a matrix product inside the recurrence: `h_{t-1}` is mixed across
dimensions by `V h_{t-1}` before the gates can be computed, so step `t` waits for step `t - 1` to
finish and the GPU idles on long sequences or small batches. The SRU keeps the gated recurrence but
replaces that matrix by a point-wise weight `v ⊙ c_{t-1}` (§3). The state dimension `j` then depends
on `c_{t-1}[j]` alone, and the expensive part of the layer becomes one matrix multiplication over
the whole sequence, like a convolution or a feed-forward layer (§3.1, Algorithm 1).

The paper evaluates the unit as a drop-in replacement for the recurrent blocks of four task
families: sentence classification, reading comprehension on SQuAD, the feed-forward network of a
Transformer for WMT English→German, and character-level language modelling on enwik8. The repository
also holds speech recognition recipes with 12 layers of SRU and Bi-SRU.

## Key innovations

- **Point-wise recurrent gates** (§3, Eq. 1 and 3): the forget and reset gates read the state as
  `v_f ⊙ c_{t-1}` and `v_r ⊙ c_{t-1}` with one weight per dimension, so each dimension of `c_t` is
  independent of the others and the recurrence can be parallelised across the hidden dimension as
  well as across the batch.
- **Two-step decomposition** (§3.1, Algorithm 1): first one grouped matrix multiplication
  `[W; W_f; W_r] [x_1 … x_L]` computes all timesteps at once, then a fused elementwise kernel
  carries the state. The recurrent part costs `O(L·B·d)` instead of the LSTM's `O(L·B·d²)`, and a
  bidirectional layer shares both steps.
- **Highway connection with a scaling correction** (§3.2, Eq. 4): a reset gate mixes the state with
  the layer input, so the gradient reaches the previous layer directly; the input is scaled by
  `α = sqrt(1 + 2·exp(b))`, which is `sqrt(3)` at a zero highway bias, restoring the variance that
  the recurrence and the highway would otherwise reduce to between a third and a half per layer.
- **Initialisation for depth** (§3.2, Appendix A): weight matrices of variance `1/d` (uniform
  `[-sqrt(3/d), sqrt(3/d)]`), a learned `v` drawn at unit variance, a highway bias that can be
  lowered (the language model uses `-3`) to start with the skip path dominant.

## Architecture

A layer projects its input `x_t` to `W x_t`, `W_f x_t` and `W_r x_t` in one matrix, then runs the
scan of Eq. 1 to 4 with a highway skip. Reference variant: the sentence classifier of §4.1 —
300-dimensional word2vec vectors (unit-normalised, frozen), two SRU layers of 128 units and a
softmax over the class labels from the last output state. The loop carries only the state `c_t`; the
projections of all steps are computed before it.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids of a sentence | `[N, T]` |
| Embedding | fixed 300-d word vectors | `[N, T, 300]` |
| SRU layer 1 | `300 → 128`, batched projection and scan | `[N, T, 128]` |
| SRU layer 2 | `128 → 128` | `[N, T, 128]` |
| Readout | last output state | `[N, 128]` |
| Output | linear layer and softmax | `[N, classes]` |

## Features

- Causal and streaming: the state is one `d`-vector per layer.
- The released implementation covers bidirectional layers (SQuAD, speech), a low-rank projection of
  the input matrix (§B.4), input or output layer normalisation, sequence packing with a padding
  mask, recurrent dropout and a TorchScript path.
- Fewer parameters than an LSTM of the same width, since the recurrent matrices are replaced by two
  `d`-vectors: 204K against 352K for the two-layer sentence classifier of Table 1.
- No `tanh` on the state in the default configuration (`use_tanh=False`): the state itself is the
  candidate, which keeps the recurrence linear apart from the two sigmoids.
- `highway_bias` sets how much the skip path dominates at initialisation.

## Compute and data

- **Training data:** six sentence classification sets (MR, CR, SUBJ, TREC, MPQA, SST) with 300-d
  word2vec vectors trained on 100 billion Google News tokens; SQuAD, over 100K question-answer pairs
  from Wikipedia; WMT English→German, 4.5M sentence pairs with a shared 32,000-token word-piece
  vocabulary; enwik8, the first 90M characters of Wikipedia for training and 5M each for validation
  and test.
- **Training cost:** classification, Adam at 0.001, batch 32, dropout 0.5, 100 epochs, 10-fold cross
  validation (5 runs on SST); SQuAD, Adamax with variational dropout, batch 32, hidden 128, up to
  100 epochs; translation, 4 or 5 Transformer base layers with the SRU in place of the feed-forward
  network, ~3.5 days per run on one V100; enwik8, batch 128 and unroll 100 (64 and 256 for the
  12-layer model), highway bias -3, Noam schedule.
- **Results:** with the same setup, SST 89.2 ± 0.3% (2 layers) against 88.1 ± 0.8% for the LSTM and
  88.9 ± 0.2% for QRNN with highway, at 320 s against 2409 s and 371 s for 100 epochs; MR 82.3%,
  TREC 94.0%, CR 84.9% (2 layers), up to MR 83.1% and CR 86.4% with 8 layers. SQuAD dev 71.4 EM /
  80.2 F1 with 6 layers against 69.5 / 78.8 for the bi-LSTM, with the recurrent part at 100 s
  against 316 s per epoch. WMT English→German 28.3 ± 0.1 test BLEU (5 layers plus SRU) against 27.6
  ± 0.2 for the 6-layer Transformer base. enwik8 test 1.19 bits per character (12 layers, 49M
  parameters, projected input), against 1.23 for the best LSTM (3 layers, 47M); with 37M parameters
  and the same setup the LSTM reaches 1.38 and the SRU 1.26.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| SRU v1 | 2017 | the released `v1=True` sets `v_f` and `v_r` to zero, so the gates read the input only; 0.1 to 0.3 points below in exact match on SQuAD (Table 5) | — |
| Bidirectional SRU (Bi-SRU) | 2018 | two directions in one layer; used for SQuAD | — |
| SRU with projection | 2018 | §B.4: `[W; W_f; W_r] = PᵀQ` with a projection dimension smaller than input and output; 49M parameters reach 1.19 bpc on enwik8 | — |
| Transformer + SRU | 2018 | §4.3: the feed-forward network of each Transformer layer replaced by an SRU over the sequence; the 5-layer model gains 0.7 BLEU on average over the 6-layer base model | — |
| SRU++ | 2021 | self-attention inside every SRU layer; language models with little compute | — |
| Layer-normalised SRU | 2018 | `layer_norm` before the projections or `normalize_after` on the output, with weights scaled down 0.1 at initialisation | — |
| Quasi-Recurrent Neural Network | 2017 | masked convolutions compute the gates first; the same parameterless elementwise recurrence follows | [QRNN](qrnn.md) |
| minGRU / minLSTM | 2024 | gates that depend on the input alone, so that a parallel scan can train it | [minGRU / minLSTM](min-rnn.md) |

## Lineage

- **Predecessors:** the [LSTM](lstm.md) gates and the [GRU](gru.md)'s reset gate; the
  [QRNN](qrnn.md), which first split a recurrent layer into a parallel convolutional part and a
  cheap elementwise recurrence; recurrent highway networks (Zilly et al., 2017), whose highway bias
  and depth argument the initialisation follows; highway networks (Srivastava et al., 2015).
- **Successors:** SRU++; other recurrences with an independent state per dimension, such as
  [minGRU / minLSTM](min-rnn.md).

## Strengths and weaknesses

### Strengths

- 5 to 9 times faster than a cuDNN LSTM on the paper's classification and QA tasks, with equal or
  better accuracy.
- About 60% of the parameters of an equally wide LSTM (204K against 352K for the two-layer
  classifier of Table 1) and no recurrent matrix to regularise, so it is cheap to stack 8 to 12
  layers.
- Streaming inference with a `d`-vector state per layer.

### Weaknesses

- The point-wise gates cannot look at other dimensions of the state, so the layer is less expressive
  than an LSTM of the same width; depth compensates (8 layers reach 86.4% on CR, just above the
  86.3% of the best earlier model).
- The comparison against attention and convolution is only at base-model scale: the translation gain
  is 0.2 to 0.7 BLEU, not a new state of the art.
- Speed depends on the fused kernel; separate operations per step add overhead. The gates read the
  state, so a parallel scan over time is not possible.
- The state still has to be carried between chunks, so training on long documents needs truncated
  BPTT, and its initialisation (α, `v`, highway bias) is part of the recipe.

## SiNND

```sinnd
import std.nn

layer SRULayer(x: [N, T, I]; hidden: int, highway_bias: float = 0.0) -> (h: [N, T, hidden]) {
    """
    Eq. 1 to 4 with the scaled highway of section 3.2. The matrix products of all steps come first;
    inside the loop every unit only sees its own state. If the widths differ, the highway has a
    matrix of its own, which is trained with the scale included.
    """
    param forget_state: [hidden]
    param reset_state: [hidden]
    param forget_bias: [hidden]
    param reset_bias: [hidden]
    let scale = sqrt(1.0 + 2.0 * exp(highway_bias))
    if I == hidden {
        skip = x * scale
    } else {
        skip = Linear(x, out=hidden, use_bias=false)
    }
    (u, u_forget, u_reset) = Split(Linear(x, out=3 * hidden, use_bias=false), (hidden, hidden, hidden), axis=2)
    c = zeros([N, hidden])
    h = scan (u_t, f_t, r_t, skip_t) in (u, u_forget, u_reset, skip), axis=1 {
        f = sigmoid(f_t + c .* forget_state .+ forget_bias)
        r = sigmoid(r_t + c .* reset_state .+ reset_bias)      # sees the old state, as `f` does
        c = f .* c + (1.0 - f) .* u_t
        yield r .* c + (1.0 - r) .* skip_t
    }
}

model SRU(@dtype(:int64) words: [N, T]; vocab: int = 20000, embedding: int = 300,
          hidden: int = 128, layers: int = 2, classes: int = 2) -> (prob: [N, classes]) {
    """
    The sentence classifier of section 4.1. The word vectors are word2vec vectors of length 1,
    which are not trained.
    """
    state vectors: [vocab, embedding]
    h = Gather(vectors, words)
    for i in 0:layers {
        h = SRULayer(h; hidden)
    }
    prob = Softmax(Linear(h[:, end - 1], out=classes))
}
```

- **Fidelity:** faithful: the classifier of §4.1 with 204,034 trained parameters (the paper's 204k;
  `layers=8` gives 502,018 for its 502k). The first layer has four matrices, since its input is
  wider than its state; the others have three and scale their input by √3. The word vectors are a
  `state`, since they are not trained; their number (20,000) is an example. Both gates read the old
  state, as in Eq. 1 and 3 and the official kernel; Algorithm 1 of the paper computes the reset gate
  from the new one. The official code stores the matrices interleaved per unit. Left out: dropout
  and training.
- **Std ops:** `Linear`, `Split`, `zeros`, `sigmoid`, `Gather`, `Softmax`.
- **Local layers:** `SRULayer`: the gates of the std recurrent ops have full matrices.
- **ONNX:** exports with `sinnd-onnx` (27 nodes, one `Scan` per layer). With random weights of the
  official initialization the probabilities agree within 1e-7 with a PyTorch transcription of the
  official cell and its CPU kernel, for two and eight layers and sentences of 1, 7 and 40 words.

## References

- **Paper:** Tao Lei, Yu Zhang, Sida I. Wang, Hui Dai, Yoav Artzi, "Simple Recurrent Units for
  Highly Parallelizable Recurrence", EMNLP 2018. <https://arxiv.org/abs/1709.02755>
- **Code:** <https://github.com/asappresearch/sru> (formerly `taolei87/sru`), MIT licensed: the
  PyTorch cell, the fused CPU/CUDA kernels and the classification, QA (DrQA), translation (OpenNMT)
  and enwik8 training scripts.
- **Reference implementation:** the package's `sru_cpu_impl.cpp` kernel, which defines the gate
  order and the interleaved projection layout; the `sru` PyPI package (2.6.0) is the same code.
- **Further reading:** James Bradbury et al., "Quasi-Recurrent Neural Networks", ICLR 2017.
  <https://arxiv.org/abs/1611.01576>; Julian Zilly et al., "Recurrent Highway Networks", ICML 2017.
  <https://arxiv.org/abs/1607.03474>; Albert Gu, Tri Dao, "Mamba: Linear-Time Sequence Modeling with
  Selective State Spaces", 2023. <https://arxiv.org/abs/2312.00752>
