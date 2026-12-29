---
name: Minimal RNN
aliases: [minRNN, minGRU, minLSTM, minimal GRU, minimal LSTM]
authors: [Leo Feng, Frederick Tung, Mohamed Osama Ahmed, Yoshua Bengio, Hossein Hajimirsadeghi]
organization: [Borealis AI, Mila – Université de Montréal]
published: 2024-10-02
field: sequence
fields: [language, time-series, reinforcement-learning]
tags: [rnn, recurrent, gated-linear-recurrence, parallel-scan, linear-time, gru, lstm, selective-copying, language-model, long-sequences, streaming]
parameters:
  minGRU, selective copying (3 x 64, expansion 6): 227.1K
  minLSTM, selective copying (3 x 64, expansion 6): 302.0K
license: CC BY-NC-SA 4.0
sinnd: faithful
---

# Minimal RNN

Two deletions turn the LSTM and the GRU into linear recurrences that train like a Transformer: drop
the previous hidden state from every gate and drop the `tanh` range restriction (together with the
LSTM's output gate and cell state), and what remains is `v_t = a_t ⊙ v_{t-1} + b_t` with `a_t` and
`b_t` functions of the input alone. A parallel scan computes it in logarithmic depth instead of
backpropagating through time, with between an eighth and two fifths of the parameters, and the
resulting minGRU and minLSTM are comparable to Mamba and Transformers on small tasks: selective
copying, D4RL, the Chomsky hierarchy, Long Range Arena and character-level Shakespeare.

## Purpose and applications

Sequence models split into two camps. Gated RNNs such as the [LSTM](lstm.md) and [GRU](gru.md) keep
a small state and run in constant time per step, but their training is sequential: the gate at step
`t` reads the state of step `t - 1`, so the gradient must travel back through every step (BPTT), and
the whole sequence has to be unrolled in order. Transformers train in parallel but pay quadratic
attention, and the recurrent models that closed that gap — [S4](s4.md), [Mamba](mamba.md), RWKV,
`xLSTM` — did it by making the recurrence linear: `v_t = a_t ⊙ v_{t-1} + b_t` is a prefix scan, and
its gradient is a prefix scan too (§2.3).

The paper asks whether that linearization is a property of the new architectures or a simplification
that the old gated RNNs already admit. It is a simplification: remove `h_{t-1}` from the gates of an
LSTM or GRU, remove the `tanh` that restricted their range, and the cell becomes the same linear
recurrence, with one projection per step and no matrix product inside the loop. The authors argue
this is what the modern models effectively do, and they evaluate the stripped-down pair on the
benchmarks that introduced the modern ones — selective copying and the Mamba block suite, the
Chomsky hierarchy and Long Range Arena as in xLSTM, D4RL decision making as in Decision Mamba, and
character-level language modelling with the nanoGPT code (§4, Appendix).

## Key innovations

- **Gates without the previous state** (§3.1.1, §3.2.1): `z_t = σ(L(x_t))` instead of
  `σ(L([x_t, h_{t-1}]))`, and likewise for the LSTM's forget and input gates. The GRU's reset gate
  disappears with it, since it only weighed `h_{t-1}`. Every gate and candidate now depends on the
  input alone, so `a_t` and `b_t` are known for all steps at once and the recurrence is a scan.
- **No range restriction** (§3.1.2, §3.2.2): the candidate is a plain linear map instead of
  `tanh(L(x_t))`, and for the LSTM the output gate and the separate cell state go as well, leaving
  `h_t = f_t ⊙ h_{t-1} + i_t ⊙ h~_t`. The state is no longer bounded, but the paper finds training
  stable with the default initialization. For tasks where the scale of the state should not grow
  with time it offers normalized gates `f'_t = f_t / (f_t + i_t)` and `i'_t = i_t / (f_t + i_t)`
  (§3.2.3).
- **A third of the parameters** (§3.1.3, §3.2.4): minGRU needs `O(2 d_h d_x)` weights against
  `O(3 d_h (d_x + d_h))` for the GRU, minLSTM `O(3 d_h d_x)` against `O(4 d_h (d_x + d_h))`; with
  state expansion `d_h = α d_x` that is 33/22/17/13% (GRU) and 38/25/19/15% (LSTM) of the original
  at `α = 1, 2, 3, 4`.
- **Parallel training at RNN inference cost** (§4.1): on a T4 at batch 64 a training step takes 2.72
  ms (minGRU) and 2.97 ms (minLSTM) at length 512 against 2.71 ms for Mamba, and 175x and 235x less
  than a GRU and an LSTM written in plain PyTorch; at length 4096 the factors are 1324 and 1361. The
  price is about 88% more training memory than the sequential models.

## Architecture

A minRNN layer is one projection that produces the gate and the candidate for every timestep, a scan
that applies `v_t = a_t ⊙ v_{t-1} + b_t` over the time axis, and one projection of the expanded
state back to the model width. Layers are stacked with a norm before the recurrence and a residual
around it; the language model adds a causal depthwise convolution in front and a gated feed-forward
network behind each layer. The reference variant is the selective-copying model of §4.2, Table 1/2
and the release's `selective_copy.yaml`: vocabulary 16, sequences of 4096 tokens followed by 16
`<PRED>` markers, `dim = 64`, `expansion = 6`, three layers.

| Stage | Operation | Output shape |
|---|---|---|
| Input | 4096 tokens (`<EMPTY>` = 15, data 1-14) and 16 `<PRED>` markers | `[N, 4112]` |
| Embedding | one 64-wide vector per token | `[N, 4112, 64]` |
| Layer | norm, minGRU with a state of 384, projection to 64, residual | `[N, 4112, 64]` |
| Stack | two more identical layers | `[N, 4112, 64]` |
| Output | norm, bias-free linear layer to 16 logits per position | `[N, 4112, 16]` |
| Task | the last 16 outputs are the 16 memorized tokens | `[N, 16, 16]` |

## Features

- Constant-size state: one vector of `expansion × dim` per layer (384 here), so decoding costs the
  same for every token and needs no key-value cache.
- Training is parallel over the sequence, and its cost is linear in the length.
- Small: a minGRU cell at `d_x = d_h = 512` has 0.52M weights against 1.57M for a GRU of the same
  width.
- Stable with default PyTorch initialization; the release also learns the initial state and keeps
  the states positive with `g(x) = x + 0.5` for `x ≥ 0` and `σ(x)` otherwise, since its parallel
  scan works with logarithms. A higher bias of the forget gate speeds up convergence of the minLSTM
  (Fig. 5; 3 in the release).
- Inputs are token ids (embedding) or real vectors (linear input projection, used for the
  decision-transformer and Long Range Arena runs); the block is causal by construction.
- Inference speed: 6.6%, 4.1%, 4.9% and 2.9% faster than Mamba at batch 8, 16, 32 and 64 (minGRU),
  minLSTM 3.6%, 2.9%, 0% and 1.3% slower; both are 19.6% and 41.5% faster than GRU and LSTM at batch
  64 (§D.2, inference after reading a context).
- The release ships no trained checkpoints; the repository is the cleaned reference code for the
  paper's synthetic tasks.

## Compute and data

- **Training data:** selective copying (vocabulary 16, sequences of 4096, 16 tokens to memorize,
  generated on the fly); the Chomsky hierarchy and its two xLSTM tasks; three Long Range Arena tasks
  (Retrieval 4000 steps, ListOps 2048, G-Image 1024); D4RL MuJoCo HalfCheetah, Hopper and Walker in
  the Medium, Medium-Replay and Medium-Expert datasets; character-level Shakespeare (1,003,854
  training and 111,540 test characters).
- **Training cost:** a T4, P100 or Quadro 5000 with 16 GB (§Limitations). Selective copying: 400K
  steps of batch 64 in two accumulations, Adam at 3e-4 (AdamW with weight decay 0.05 in the
  release), gradient norm clipped at 1, dropout 0.1, early stopping on validation accuracy. Chomsky:
  2 blocks, 500K steps, batch 256. Long Range Arena: 6-8 blocks of 128 or 512, 250K steps, AdamW at
  1e-3, 10% warmup, cosine decay. D4RL: 3 layers, 100K steps. Shakespeare: 3 layers of 384 with
  expansion 2, dropout 0.2, 5K steps.
- **Results:** selective copying 99.5 ± 0.2% (minGRU) and 96.0 ± 2.8% (minLSTM) with three layers,
  against 99.8% for Mamba's S6, 97.0% for S4 with S6, 30.1% for H3 with Hyena and 18.3% for S4
  itself; one layer reaches only 37.0% and 37.6%. D4RL averages 78.2 (minGRU) and 78.1 (minLSTM)
  against 76.4 for the Decision Transformer, 78.8 for Decision Mamba. Chomsky hierarchy and Long
  Range Arena average 0.73 for minLSTM against 0.71 for xLSTM[1:0], 0.64 for Mamba and 0.48 for
  Llama. Character-level Shakespeare ends at test loss 1.548 (minGRU), 1.555 (minLSTM), 1.547
  (Transformer) and 1.575 (Mamba), with the Transformer needing about 2.5 times the steps.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| minLSTM with coefficient normalization | 2024 | §3.2.3: normalized gates `f/(f+i)` and `i/(f+i)` keep the state's scale time-independent; `use_coeff_norm` in the release, off in the reported runs | — |
| Positive states and learned `h_0` | 2024 | the release maps candidates and the initial state through `g` and learns `h_0` per layer, because its scan works with logarithms; the equations of the paper have neither | — |
| Forget-gate bias | 2024 | Fig. 5: a higher start value of the bias retains information earlier and converges faster (`forget_bias_init_scale`, 3 in the release) | — |
| Language model | 2024 | §C.2-3: `Conv4 → minRNN → MLP` per layer, 3 layers of 384, expansion 2, dropout 0.2, char-level nanoGPT | — |
| Chomsky and Long Range Arena models | 2024 | §C.2-3: `Conv4 → minRNN` (2 blocks) and `Conv4 → minRNN → MLP` (6-8 blocks of 128 or 512) | — |
| Decision-transformer RL model | 2024 | the attention of a [Decision Transformer](decision-transformer.md) replaced by a minRNN, 3 layers of 128 (256 for two Hopper sets) | — |
| GILR | 2018 | Martin & Cundy's gated linear RNN: the same recurrence trained by a parallel scan, with an activation on the candidate; minGRU is GILR without it | — |
| HGRN / HGRN2 | 2023 | linear recurrences with a lower-bounded forget gate and an output gate; HGRN2 adds state expansion | [HGRN](hgrn.md) |
| xLSTM[1:0] | 2024 | the parallelizable half of [xLSTM](xlstm.md): input-only gates as here, but a matrix memory read by a query vector (mLSTM) | [xLSTM](xlstm.md) |
| Mamba / Mamba-2 | 2023 | input-dependent decay in a state-space model with a per-channel state instead of a gated candidate | [Mamba](mamba.md) |

## Lineage

- **Predecessors:** the [LSTM](lstm.md) and [GRU](gru.md), whose recurrences are simplified here;
  the [QRNN](qrnn.md) and [SRU](sru.md), which first made a gated recurrence cheap by moving the
  matrix products out of the loop; the [IndRNN](indrnn.md) with its recurrence per neuron; GILR
  (Martin & Cundy, 2018), the same gated linear RNN trained with a parallel scan; Blelloch's
  parallel prefix scan (1990), the primitive that makes the linear recurrence cheap;
  [Mamba](mamba.md) and [xLSTM](xlstm.md), whose benchmarks the paper uses.

## Strengths and weaknesses

### Strengths

- Training cost is linear in the sequence length and parallel over it: 175x (GRU) and 235x (LSTM)
  faster per step at length 512 on a T4, 1324x and 1361x at 4096, and within 10% of Mamba's runtime.
- 13% to 38% of the parameters of the gated original.
- Streaming with one state vector per layer.
- Comparable to modern recurrent models on their own small benchmarks: minGRU nearly matches S6 on
  selective copying, both match Decision Mamba on D4RL, and the average of minLSTM on the Chomsky
  and Long Range Arena tasks exceeds that of xLSTM[1:0].
- Simple enough to state in a few lines (Appendix A), and stable with default initialization.

### Weaknesses

- The gates cannot read the previous state, so a single layer's gates are time-independent; the
  paper's own ablation needs two to three layers (37% at one, 99.5% at three).
- About 88% more training memory than the sequential counterparts.
- Evidence is small-scale: synthetic copying and Chomsky tasks, 5K steps of character-level
  Shakespeare, D4RL, and Long Range Arena at up to 4000 steps — no large pre-trained model and no
  long-context language-model result.
- Without its normalization the state of the minLSTM can grow with time; the authors find it less
  stable than the minGRU.
- The release has no checkpoints and covers synthetic tasks only; the language model of the paper is
  not part of the repository.

## SiNND

```sinnd
import std.nn

layer UnitRMS(x: [S..., D]) -> (y: [S..., D]) {
    """RMS normalization of the official code: vectors of length `√D`, times a learned scale."""
    param scale: [D]
    y = L2Normalize(x) * sqrt(D) .* scale
}

layer Positive(x: [S...]) -> (y: [S...]) {
    """Keeps a state above 0, since the parallel scan of the official code works with logarithms."""
    y = Where(x .>= 0.0, x + 0.5, sigmoid(x))
}

layer MinGRU(x: [N, T, D]; hidden: int) -> (y: [N, T, D]) {
    """
    Section 3.1.3: `h_t = (1 - z_t) h_(t-1) + z_t c_t`, where the update gate `z` and the candidate
    `c` depend on the input alone.
    """
    param initial: [hidden]
    (c, z) = Split(Linear(x, out=2 * hidden), (hidden, hidden), axis=2)
    h = Expand(Positive(initial), [N, hidden])
    states = scan (c_t, z_t) in (Positive(c), sigmoid(z)), axis=1 {
        h = (1.0 - z_t) .* h + z_t .* c_t
        yield h
    }
    y = Linear(states, out=D)
}

layer MinLSTM(x: [N, T, D]; hidden: int, normalize: bool = false) -> (y: [N, T, D]) {
    """
    Section 3.2.4: `h_t = f_t h_(t-1) + i_t c_t` with separate gates. `normalize` divides both gates
    by their sum (section 3.2.3).
    """
    param initial: [hidden]
    (c, f, i) = Split(Linear(x, out=3 * hidden), (hidden, hidden, hidden), axis=2)
    f = sigmoid(f)
    i = sigmoid(i)
    if normalize {
        total = f + i
        f = f ./ total
        i = i ./ total
    }
    h = Expand(Positive(initial), [N, hidden])
    states = scan (c_t, f_t, i_t) in (Positive(c), f, i), axis=1 {
        h = f_t .* h + i_t .* c_t
        yield h
    }
    y = Linear(states, out=D)
}

model MinRNN(@dtype(:int64) tokens: [N, T]; vocab: int = 16, dim: int = 64, layers: int = 3,
             expansion: int = 6, cell: layer = MinGRU(; hidden=dim * expansion))
    -> (logits: [N, T, vocab]) {
    """
    The model for selective copying (section 4.2): 16 of 4,096 tokens are to be repeated at the 16
    markers that follow. For the other cell set `cell=MinLSTM(; hidden=384)`.
    """
    h = Embedding(tokens; num=vocab, dim)
    for i in 0:layers {
        h = h + cell(UnitRMS(h))
    }
    logits = Linear(UnitRMS(h), out=vocab, use_bias=false)
}
```

- **Fidelity:** faithful: the model for selective copying of the official code
  (`configs/selective_copy.yaml`) with minGRU cells and 227,136 parameters; the released class has
  192 more in norms that it does not use. With `cell=MinLSTM(; hidden=384)` it has 302,016
  parameters. The learned first state and the function that keeps candidates and first states
  positive come from the official code; the equations of the paper have neither. The official code
  computes the recurrence as a parallel scan of logarithms, the block step by step, which gives the
  same result. Its norm stores the scale minus one. Left out: the convolution and the feed-forward
  networks of the larger models, dropout and training.
- **Std ops:** `L2Normalize`, `sqrt`, `Where`, `sigmoid`, `Split`, `Linear`, `Expand`, `Embedding`.
- **Local layers:** `UnitRMS` (std `RMSNorm` adds an `eps` inside the root), `Positive`, `MinGRU`,
  `MinLSTM`.
- **ONNX:** exports with `sinnd-onnx` (92 nodes, one `Scan` per layer). No weights were released.
  With random weights the logits agree within 2e-6 with a PyTorch transcription of the official
  parallel scan, on values up to 3, for both cells, with and without the normalized gates, and texts
  of 1, 50 and 4,112 tokens.

## References

- **Paper:** Leo Feng, Frederick Tung, Mohamed Osama Ahmed, Yoshua Bengio, Hossein Hajimirsadeghi,
  "Were RNNs All We Needed?", 2024. <https://arxiv.org/abs/2410.01201>
- **Code:** <https://github.com/BorealisAI/minRNNs> — the official release (CC BY-NC-SA 4.0):
  `models/minRNNs.py` with both cells, `models/model.py` with the stack, `models/modules.py` with
  `RMSNorm`, the causal depthwise convolution and `FeedForward`, `models/associative_scan.py` for
  the log-space scan and `configs/selective_copy.yaml` for the block's hyper-parameters.
- **Reference implementation:** <https://github.com/lucidrains/minGRU-pytorch> — Phil Wang's
  independent implementation, from which the official repository takes modules.
- **Further reading:** Guy E. Blelloch, "Prefix Sums and Their Applications", 1990; Eric Martin,
  Chris Cundy, "Parallelizing Linear Recurrent Neural Networks over the Sequence Dimension", NeurIPS
  2018; Maximilian Beck et al., "xLSTM: Extended Long Short-Term Memory", 2024.
  <https://arxiv.org/abs/2405.04517>; Albert Gu, Tri Dao, "Mamba: Linear-Time Sequence Modeling with
  Selective State Spaces", 2023. <https://arxiv.org/abs/2312.00752>
