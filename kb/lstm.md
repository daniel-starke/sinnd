---
name: Long short-term memory
aliases: [LSTM, Vanilla LSTM, LSTM with forget gate]
authors: [Sepp Hochreiter, Jürgen Schmidhuber]
organization: [Technische Universität München, IDSIA]
published: 1997-11-15
venue: Neural Computation 1997
field: sequence
fields: [language, speech, time-series, fundamental]
tags: [rnn, recurrent, gating, memory-cell, constant-error-carousel]
parameters:
  PTB medium (2 x 650): 19.8M
  PTB large (2 x 1500): 66M
sinnd: faithful
---

# Long short-term memory

A recurrent network built from memory cells whose internal state is carried forward by a linear
self-connection, the *constant error carousel*, with multiplicative gates that decide what is
written, kept and read. It learns dependencies over hundreds and thousands of steps where simple
RNNs fail, and was the dominant sequence model for speech, translation and language modeling until
the Transformer.

## Purpose and applications

Built to solve the vanishing gradient problem of recurrent networks trained by backpropagation
through time: in a simple RNN the error signal shrinks or grows exponentially with the time lag.
LSTMs powered handwriting recognition (2009), speech recognition (Google voice search 2015),
machine translation ([Seq2seq](seq2seq.md), [GNMT](gnmt.md)), language models
([AWD-LSTM](awd-lstm.md), [ELMo](elmo.md)), speech synthesis ([Tacotron](tacotron.md)) and
reinforcement learning agents ([AlphaStar](alphastar.md)). Today they remain common in time-series
forecasting, on-device keyword spotting and streaming speech, and their ideas return in
[xLSTM](xlstm.md) and gated linear recurrences.

## Key innovations

- **Constant error carousel (CEC)**: the cell state has a self-connection of weight 1.0 and a
  linear activation, so the error flowing back through it neither vanishes nor explodes.
- **Multiplicative gates**: an input gate protects the cell from irrelevant inputs and an output
  gate protects other units from the cell content; the network learns when to store and when to
  read.
- **Forget gate** (Gers, Schmidhuber and Cummins 1999, part of every modern LSTM): a third gate
  scales the carried state, so a cell can reset itself on continual input streams.

## Architecture

At every step the input `x_t` and the previous output `h_{t-1}` give, through one affine map, the
pre-activations of the input gate `i`, forget gate `f`, cell input `g` and output gate `o`. The
cell state is `c_t = σ(f) ⊙ c_{t-1} + σ(i) ⊙ tanh(g)` and the output `h_t = σ(o) ⊙ tanh(c_t)`.
Layers stack by feeding `h_t` to the next layer. Reference variant: the medium word-level
language model of Zaremba et al. (2014) on Penn Treebank, two layers of 650 cells, dropout 0.5 on
the non-recurrent connections.

| Stage | Operation | Output shape |
|---|---|---|
| Input | word ids | `[N, T]` |
| Embedding | lookup, 650 dims, dropout | `[N, T, 650]` |
| LSTM 1 | 650 memory cells, dropout | `[N, T, 650]` |
| LSTM 2 | 650 memory cells, dropout | `[N, T, 650]` |
| Output | fully connected over the vocabulary | `[N, T, 10000]` |

## Features

- Sequences of any length, processed step by step with constant memory; streams and carries
  state across segments (truncated BPTT).
- Learns lags of more than 1000 steps on synthetic tasks (the 1997 paper) and keeps long-range
  context in practice better than [simple RNNs](elman-rnn.md).
- Native in every framework (`torch.nn.LSTM`, Keras `LSTM`, cuDNN) and as the ONNX `LSTM` op;
  bidirectional and stacked versions are built in.

## Compute and data

- **Training data:** the 1997 paper used synthetic tasks (embedded Reber grammar, noisy and
  long-lag sequences, adding and multiplication problems, temporal order); the reference variant
  Penn Treebank (929k training words, 10k vocabulary).
- **Training cost:** reference variant: 39 epochs of SGD with gradient clipping, unrolled over 35
  steps, batch 20.
- **Results:** PTB medium: perplexity 86.2 validation, 82.7 test; PTB large (1500 cells, dropout
  0.65): 82.2 validation, 78.4 test.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Original LSTM | 1997 | Input and output gates only, no forget gate; truncated gradients inside the cell | — |
| Forget gate | 1999 | Learned scaling of the carried cell state; the standard form of the sheet | — |
| Peephole LSTM | 2000 | Gates also see the cell state `c` (diagonal weights) | — |
| Bidirectional LSTM | 2005 | Forward and backward LSTM over the sequence, full BPTT (Graves and Schmidhuber) | [BiLSTM-CRF](bilstm-crf.md) |
| LSTM with projection (LSTMP) | 2014 | Linear projection of `h` to a smaller size for large acoustic models | — |
| Regularized LSTM LM | 2014 | Dropout on non-recurrent connections only (the reference variant) | — |
| Coupled input-forget gate | 2015 | `i = 1 - f` (CIFG); one of the variants of "LSTM: a search space odyssey" | — |
| ConvLSTM | 2015 | Convolutions instead of matrix products for spatio-temporal data | [ConvLSTM](convlstm.md) |
| AWD-LSTM | 2017 | DropConnect on recurrent weights, averaged SGD | [AWD-LSTM](awd-lstm.md) |
| GRU | 2014 | Two gates, no separate cell state | [GRU](gru.md) |
| xLSTM | 2024 | Exponential gating, matrix memory (mLSTM) and scalar memory (sLSTM) blocks | [xLSTM](xlstm.md) |

## Lineage

- **Predecessors:** [Simple recurrent network](elman-rnn.md), backpropagation through time,
  Hochreiter's 1991 analysis of vanishing gradients.
- **Successors:** [GRU](gru.md), [Seq2seq](seq2seq.md), [AWD-LSTM](awd-lstm.md),
  [ConvLSTM](convlstm.md), [QRNN](qrnn.md), [SRU](sru.md), [xLSTM](xlstm.md),
  [minGRU / minLSTM](min-rnn.md); highway networks and [ResNet](resnet.md) shortcuts follow the
  same idea of an ungated (or gated) identity path.

## Strengths and weaknesses

### Strengths

- Learns long-range dependencies that [simple RNNs](elman-rnn.md) cannot, with stable training.
- Constant memory per step and true streaming, unlike attention whose cost grows with the context.
- Mature: decades of tuning recipes, fused kernels and hardware support.

### Weaknesses

- Strictly sequential over time; training does not parallelize over the sequence like a
  [Transformer](transformer.md) or linear recurrences ([Mamba](mamba.md)), and it scales worse
  with data and compute.
- Four gate matrices make it slower and larger than a [GRU](gru.md) of the same width, often for
  similar accuracy.
- Fixed-size state; precise recall of distant tokens is weaker than with attention.

## SiNND

```sinnd
import std.nn

layer LSTMLayer(x: [N, T, I]; hidden: int) -> (ys: [N, T, hidden]) {
    """Memory cells with input gate i, forget gate f, cell input g and output gate o."""
    param input_weight: [I, 4hidden]
    param recurrent_weight: [hidden, 4hidden]
    param bias: [4hidden]
    h = zeros([N, hidden])
    c = zeros([N, hidden])
    ys = scan xt in x, axis=1 {
        a = xt * input_weight + h * recurrent_weight .+ bias
        (i, f, g, o) = Split(a, (hidden, hidden, hidden, hidden), axis=-1)
        c = sigmoid(f) .* c + sigmoid(i) .* tanh(g)     # constant error carousel
        h = sigmoid(o) .* tanh(c)
        yield h
    }
}

model LongShortTermMemory(@dtype(:int64) tokens: [N, T];
                          vocab: int = 10000, dim: int = 650, depth: int = 2,
                          dropout: float = 0.5)
    -> (logits: [N, T, vocab]) {
    """Medium word-level language model of Zaremba et al. (2014): two layers of 650 cells."""
    x = Dropout(Embedding(tokens; num=vocab, dim), p=dropout)
    for layer_index in 0:depth {
        x = Dropout(LSTMLayer(x, hidden=dim), p=dropout)
    }
    logits = Linear(x, out=vocab)
}
```

- **Fidelity:** faithful: the medium PTB model of Zaremba et al. (LSTM with forget gate, no
  peepholes, one bias per gate); 19,775,200 parameters. `dim=1500, dropout=0.65` gives the large
  model (66.0M). Training details (truncated BPTT, carried state across batches) are left out.
- **Std ops:** `Embedding`, `Dropout`, `Linear`, `Split`, `zeros`, `sigmoid`, `tanh`.
- **Local layers:** `LSTMLayer`, written out to show the gates; the std op `LSTM(x,
  hidden=dim).ys` computes the same with two bias vectors (PyTorch and ONNX layout) and exports as
  the ONNX `LSTM` op.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime); the `scan`
  becomes an ONNX `Scan`.

## References

- **Paper:** Sepp Hochreiter, Jürgen Schmidhuber, "Long short-term memory", Neural Computation
  9(8), 1735-1780, 1997. <https://doi.org/10.1162/neco.1997.9.8.1735>
- **Code:** Zaremba et al., Torch code of the reference variant
  <https://github.com/wojzaremba/lstm>
- **Reference implementation:** PyTorch `torch.nn.LSTM`
  <https://pytorch.org/docs/stable/generated/torch.nn.LSTM.html>; PyTorch word language model
  example <https://github.com/pytorch/examples/tree/main/word_language_model>
- **Further reading:** Gers, Schmidhuber, Cummins, "Learning to forget: continual prediction with
  LSTM", Neural Computation 2000, <https://doi.org/10.1162/089976600300015015>; Graves and
  Schmidhuber, "Framewise phoneme classification with bidirectional LSTM and other neural network
  architectures", Neural Networks 2005, <https://doi.org/10.1016/j.neunet.2005.06.042>; Zaremba,
  Sutskever, Vinyals, "Recurrent neural network regularization", 2014,
  <https://arxiv.org/abs/1409.2329>; Greff et al., "LSTM: a search space odyssey", IEEE TNNLS
  2017, <https://arxiv.org/abs/1503.04069>
