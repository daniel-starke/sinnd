---
name: Gated recurrent unit
aliases: [GRU, RNN Encoder-Decoder hidden unit]
authors: [Kyunghyun Cho, Bart van Merriënboer, Caglar Gulcehre, Dzmitry Bahdanau, Fethi Bougares, et al.]
organization: [Université de Montréal, Jacobs University Bremen, Université du Maine]
published: 2014-06-03
venue: EMNLP 2014
field: sequence
fields: [language, speech, time-series, recommendation]
tags: [rnn, recurrent, gating, reset-gate, update-gate, encoder-decoder]
parameters:
  RNN encoder (Cho et al. 2014): 5.8M
sinnd: simplified
---

# Gated recurrent unit

A recurrent unit with two gates: a reset gate that decides how much of the previous state enters
the candidate state, and an update gate that interpolates between the previous state and the
candidate. Introduced with the RNN encoder-decoder for machine translation, it learns long-range
dependencies like an [LSTM](lstm.md) with fewer parameters and no separate cell state.

## Purpose and applications

Built as the hidden unit of the RNN encoder-decoder of Cho et al., which scored phrase pairs for
statistical machine translation; the authors wanted a unit that is "much simpler to compute and
implement" than the LSTM while still capturing long-term dependencies. GRUs became the recurrent
unit of attention-based translation ([RNNsearch](bahdanau-attention.md)), session-based
recommendation (GRU4Rec), speech recognition and synthesis, time-series forecasting
([DCRNN](dcrnn.md), [DeepAR](deepar.md) variants) and spatio-temporal models; they remain a
common choice for small and streaming sequence models.

## Key innovations

- **Reset gate**: `r = σ(x W_r + h U_r)` multiplies the previous state before it enters the
  candidate `h̃ = tanh(x W + (r ⊙ h) U)`, so a unit can drop its history and act on the current
  input alone (short-term units have active reset gates).
- **Update gate as interpolation**: `z = σ(x W_z + h U_z)` mixes old state and candidate,
  `h_t = z ⊙ h_{t-1} + (1 - z) ⊙ h̃`. With `z` near 1 the state is copied unchanged, which acts
  like the constant error carousel of the LSTM without a separate cell or output gate
  (long-term units have active update gates).

## Architecture

A GRU layer carries one state vector `h`. At each step the input gives three pre-activations
(reset, update, candidate); the recurrent state gives those of the two gates directly and, after
the reset gate, that of the candidate. Reference variant: the encoder of the RNN encoder-decoder
of Cho et al. (2014): a 15,000-word vocabulary, word embeddings of dimension 100 (rank-100
input matrices), 1000 GRUs, and the summary `c = tanh(V h_T)` of the whole source phrase. The
decoder (not part of the block) starts from `tanh(V' c)` and conditions every gate on `c`.

| Stage | Operation | Output shape |
|---|---|---|
| Input | source word ids | `[N, T]` |
| Embedding | lookup, 100 dims | `[N, T, 100]` |
| GRU | 1000 units, `h_0 = 0` | `[N, T, 1000]` |
| Summary | `c = tanh(V h_T)` | `[N, 1000]` |

## Features

- Sequences of any length with constant memory per step; streams like any RNN.
- Three gate blocks instead of the four of an [LSTM](lstm.md): 25% fewer recurrent parameters
  and less compute at equal width; the state is also the output.
- Native in every framework (`torch.nn.GRU`, Keras `GRU`, cuDNN) and as the ONNX `GRU` op; most
  libraries default to the cuDNN form with the reset gate after the recurrent product
  (`linear_before_reset`).

## Compute and data

- **Training data:** WMT'14 English to French; the encoder-decoder was trained on 348M words of
  selected parallel data with 15,000-word vocabularies on both sides.
- **Training cost:** Adadelta, phrase pairs as training examples; hardware not reported.
- **Results:** adding the encoder-decoder phrase scores to a phrase-based system raised BLEU from
  30.64 to 31.20 (dev) and from 33.30 to 33.87 (test); Chung et al. (2014) found GRU and LSTM
  comparable on polyphonic music and speech signal modeling, both far ahead of tanh RNNs.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| cuDNN / PyTorch GRU | 2015 | Reset gate applied after the recurrent product, `r ⊙ (h U + b)`; separate input and recurrent biases | — |
| Bidirectional GRU encoder | 2014 | Forward and backward GRU states concatenated as annotations for attention | [RNNsearch](bahdanau-attention.md) |
| ConvGRU | 2015 | Convolutions instead of matrix products for video and spatio-temporal data | [ConvLSTM](convlstm.md) |
| Minimal gated unit | 2016 | Forget gate shared as reset and update gate | — |
| Light GRU | 2018 | No reset gate, ReLU candidate and batch norm, for speech recognition | — |
| minGRU | 2024 | Gates depend only on the input, so training runs as a parallel scan | [minGRU / minLSTM](min-rnn.md) |

## Lineage

- **Predecessors:** [LSTM](lstm.md) (gating, additive state update), [Simple recurrent
  network](elman-rnn.md).
- **Successors:** [Seq2seq](seq2seq.md) and [RNNsearch](bahdanau-attention.md) encoders and
  decoders, [ConvLSTM](convlstm.md) (ConvGRU), [DCRNN](dcrnn.md), [SRU](sru.md),
  [minGRU / minLSTM](min-rnn.md), [Gated Graph Neural Network](gated-graph-neural-network.md),
  the gated linear recurrences of [HGRN](hgrn.md) and [Griffin](griffin.md).

## Strengths and weaknesses

### Strengths

- Fewer parameters and faster steps than an [LSTM](lstm.md) of the same width, with similar
  accuracy on many tasks.
- Simple equations; the update gate gives a direct path for gradients over long lags.
- Constant memory per step and true streaming, unlike attention.

### Weaknesses

- Strictly sequential over time; no parallel training over the sequence like a
  [Transformer](transformer.md) or linear recurrences ([Mamba](mamba.md)).
- No separate cell and output gate: on some tasks (long counting, large language models)
  [LSTMs](lstm.md) are more accurate.
- Two common formulations (reset before or after `U`) give different results; weights do not
  transfer between them.

## SiNND

```sinnd
import std.nn

layer GRULayer(x: [N, T, I]; hidden: int) -> (ys: [N, T, hidden]) {
    """Reset gate r, update gate z and candidate state; the reset gate acts before `U h`."""
    param input_weight: [I, 3hidden]
    param gate_weight: [hidden, 2hidden]
    param candidate_weight: [hidden, hidden]
    param bias: [3hidden]
    h = zeros([N, hidden])
    ys = scan xt in x, axis=1 {
        (wr, wz, wn) = Split(xt * input_weight .+ bias, (hidden, hidden, hidden), axis=-1)
        (ur, uz) = Split(h * gate_weight, (hidden, hidden), axis=-1)
        r = sigmoid(wr + ur)
        z = sigmoid(wz + uz)
        candidate = tanh(wn + (r .* h) * candidate_weight)
        h = z .* h + (1 - z) .* candidate
        yield h
    }
}

model GatedRecurrentUnit(@dtype(:int64) tokens: [N, T];
                         vocab: int = 15000, dim: int = 100, hidden: int = 1000)
    -> (summary: [N, hidden]) {
    """RNN encoder of Cho et al. (2014): GRU over word embeddings, summary `c = tanh(V h_T)`."""
    hs = GRULayer(Embedding(tokens; num=vocab, dim); hidden)
    summary = tanh(Linear(hs[:, -1, :], out=hidden, use_bias=false))
}
```

- **Fidelity:** simplified: the encoder half of the RNN encoder-decoder of Cho et al. with the
  original GRU (reset gate before the recurrent product, update gate on the old state); 5,803,000
  parameters. The decoder with its conditioning on `c` and the maxout output layer are left out
  (see [Seq2seq](seq2seq.md)). The paper's appendix states 500-dimensional embeddings, its
  experiment section rank-100 input matrices; the block uses 100.
- **Std ops:** `Embedding`, `Linear`, `Split`, `zeros`, `sigmoid`, `tanh`.
- **Local layers:** `GRULayer`, written out to show the gates; the std op `GRU(x, hidden=hidden)`
  is the cuDNN form (`linear_before_reset=1`) and exports as the ONNX `GRU` op.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime); the `scan`
  becomes an ONNX `Scan`.

## References

- **Paper:** Kyunghyun Cho, Bart van Merriënboer, Caglar Gulcehre, Dzmitry Bahdanau, Fethi
  Bougares, Holger Schwenk, Yoshua Bengio, "Learning phrase representations using RNN
  encoder-decoder for statistical machine translation", EMNLP 2014.
  <https://arxiv.org/abs/1406.1078>
- **Code:** GroundHog (Theano, LISA lab) <https://github.com/lisa-groundhog/GroundHog>
- **Reference implementation:** PyTorch `torch.nn.GRU`
  <https://pytorch.org/docs/stable/generated/torch.nn.GRU.html>
- **Further reading:** Chung, Gulcehre, Cho, Bengio, "Empirical evaluation of gated recurrent
  neural networks on sequence modeling", 2014, <https://arxiv.org/abs/1412.3555>; Jozefowicz,
  Zaremba, Sutskever, "An empirical exploration of recurrent network architectures", ICML 2015,
  <https://proceedings.mlr.press/v37/jozefowicz15.html>; Zhou et al., "Minimal gated unit for
  recurrent neural networks", 2016, <https://arxiv.org/abs/1603.09420>; Ravanelli et al., "Light
  gated recurrent units for speech recognition", 2018, <https://arxiv.org/abs/1803.10225>
