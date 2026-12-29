---
name: Quasi-Recurrent Neural Network
aliases: [QRNN, Quasi-Recurrent Neural Networks, quasi-recurrent network]
authors: [James Bradbury, Stephen Merity, Caiming Xiong, Richard Socher]
organization: [Salesforce Research]
published: 2016-11-05
venue: ICLR 2017
field: language
fields: [sequence]
tags: [convolution, masked-convolution, elementwise-recurrence, pooling, language-model, char-level, nmt, sentiment, parallel-scan]
parameters:
  PTB medium language model (2 x 640): 17.7M
sinnd: faithful
---

# Quasi-Recurrent Neural Network

A sequence model with no trainable recurrence: each layer runs masked convolutions along the time
axis, which are fully parallel over timesteps, followed by a parameterless elementwise pooling that
carries a state across timesteps, which is fully parallel over channels. The result keeps the order
sensitivity of an RNN and the throughput of a CNN, and stacked QRNNs beat LSTMs of the same hidden
size on language modelling, sentiment classification and character-level translation, while a layer
runs up to 16 times faster.

## Purpose and applications

RNNs have to compute step `t` before step `t + 1`, which leaves the GPU idle on long sequences and
makes very long documents or character sequences expensive; the trainable recurrent matrix is also
where most parameters and most of the serial time go. Convolutions over the time axis remove the
serial dependency, but max and average pooling assume time invariance, so a plain CNN cannot use the
order of the whole sequence. The QRNN splits the layer into a convolutional half, which computes
features for all timesteps at once and is where the weights live, and a tiny recurrent half, which
mixes those features over time channel by channel (§1, §2). In the paper's timings the QRNN part of
a Penn Treebank training step is no longer the bottleneck and the softmax and optimiser dominate
(§3.2, Fig. 4).

The family was used where long sequences and tight training budgets meet: language modelling at word
and character level, document sentiment, and character-level machine translation with no tokenizer.
The AWD-QRNN of the authors' follow-up applied the AWD-LSTM regularisation and reached a test
perplexity of 33.0 on WikiText-103 with one GPU; on characters it was worse than the LSTM. The same
two-part split — parallel feature computation plus a parameterless, channel-wise linear recurrence —
is the shape of the later gated linear recurrences
([Gated Linear Attention](gated-linear-attention.md), [minGRU / minLSTM](min-rnn.md), DeltaNet).

## Key innovations

- **Masked convolutions as the trainable part** (§2, Eq. 1): filter banks `W_z`, `W_f`, `W_o` of
  width `k` run over the time axis with `k - 1` zeros padded on the left, so `z_t` reads
  `x_{t-k+1} … x_t` and nothing from the future. Every timestep is computed in one matrix
  multiplication; `k` sets the n-gram order of the features.
- **A parameterless, channel-wise recurrence** (§2, Eq. 3-5): the pooling is
  `c_t = f_t ⊙ c_{t-1} + (1 - f_t) ⊙ z_t`, optionally with an independent input gate and an output
  gate `h_t = o_t ⊙ c_t`. It has no weights and needs a few multiplications per channel and step,
  and each channel evolves independently.
- **Zoneout on the forget gate** (§2.1, Eq. 6): keeping the previous pool state for a random subset
  of channels is the same as setting those forget gates to 1, so the regulariser is dropout on
  `1 - F` and needs no change to the recurrence.
- **Densely connected QRNN layers** (§2.1): for classification, the embeddings and every layer's
  output are concatenated onto the input of every later layer, as in DenseNet; the last layer alone
  feeds the classifier.
- **Encoder-decoder QRNN** (§2.1, Eq. 7-8): the decoder's convolutions are shifted by a linear
  projection of the final encoder state *before* the gates, so the encoder can change what the
  decoder gates and updates, and dot-product attention over the encoder states is added to the
  ungated decoder state before the output gate.

## Architecture

One layer is a masked convolution plus a pooling (§2). With input `X ∈ R^{T×n}` and `m` hidden
units, the three filter banks of width `k` give `Z = tanh(W_z ∗ X)`, `F = σ(W_f ∗ X)` and
`O = σ(W_o ∗ X)`, each in `R^{T×m}`; with `k = 2` this is the LSTM-like
`z_t = tanh(W_1^z x_{t-1} + W_2^z x_t)` of Eq. 2, and larger `k` computes n-gram features. The
pooling then runs fo-pooling, Eq. 4: `c_t = f_t ⊙ c_{t-1} + (1 - f_t) ⊙ z_t`, `h_t = o_t ⊙ c_t`,
from `c_{-1} = 0`. Two or more layers are stacked. The reference model is the Penn Treebank medium
language model of §3.2: two layers of 640 units, filter width 2, 640-dimensional word embeddings and
a 10,000-word vocabulary.

| Stage | Operation | Output shape |
|---|---|---|
| Input | word ids, 20 examples of 105 timesteps | `[N, T]` |
| Embedding | 640-wide word vectors, dropout 0.5 | `[N, T, 640]` |
| QRNN layer 1 | masked convolution `k = 2` to three 640-wide gate banks, tanh and sigmoid, fo-pooling | `[N, T, 640]` |
| QRNN layer 2 | the same with fresh filters | `[N, T, 640]` |
| Output | linear layer to the vocabulary, softmax over words | `[N, T, 10000]` |

## Features

- Word level or raw character level; the translation model works on 187 Unicode code points with no
  tokenizer, the language model on a 10,000-word vocabulary.
- Causal, so one model serves training (the convolutions of all timesteps in parallel) and
  generation (one step at a time); the released code caches the previous inputs to continue a
  sequence across batches.
- The filter width is a hyper-parameter (`k = 2` in the language model and the best sentiment
  classifier, `k = 6` in the first encoder layer of the translation model); the released
  implementation supports 1 and 2.
- An output gate is optional: f-pooling (Eq. 3) is a dynamic weighted average, fo-pooling (Eq. 4)
  the gated version used by the paper's language model.
- The released layer is unidirectional.

## Compute and data

- **Training data:** the preprocessed Penn Treebank of Mikolov et al. (2010) with 10,000 words; the
  IMDb movie review set, 25,000 training and 25,000 test reviews, average 231 words, with 300-d
  GloVe vectors; the IWSLT German-English spoken translation corpus, 209,772 sentence pairs, 187
  character types, sentences over 300 characters removed.
- **Training cost:** Penn Treebank: SGD, learning rate 1 for six epochs then ×0.95 over 72 epochs,
  gradient norm clipped at 10, L2 2e-4, dropout 0.5, zoneout 0.1 on the forget gates, batches of 20
  × 105. IMDb: RMSprop 0.001, batches of 24, dropout 0.3, L2 4e-6. Translation: Adam 0.001, ten
  epochs, batches of 16, reversed input, gradient magnitude clipped at 5. No hardware beyond one K40
  GPU or total time is given except the per-epoch comparison.
- **Results:** Penn Treebank test perplexity 79.9 and 78.3 with zoneout (validation 82.9 / 82.1)
  against 79.7 (78.9 with 1,000 dropout samples) for the variational LSTM and 82.0 for the authors'
  own LSTM, Table 2; IMDb accuracy 91.4% against 90.9% for a four-layer LSTM, Table 1; IWSLT
  TED.tst2014 19.41 BLEU for the character-level model against 16.53 for an equal-sized LSTM and
  20.2 and 24.0 for two word-level models with attention, at 1.0 against 4.2 hours per training
  epoch. Training is 3.2× faster on IMDb and inference up to 16.9× faster than a cuDNN LSTM at batch
  size 8 and sequence length 512 (Fig. 4).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| f-pooling and ifo-pooling | 2016 | Eq. 3 without the output gate, or Eq. 5 with an independent input gate `c_t = f_t ⊙ c_{t-1} + i_t ⊙ z_t`; one `Split` and one multiply differ | — |
| Densely-connected QRNN classifier | 2016 | §2.1: embeddings and every layer's output concatenated onto every later layer's input; four layers of 256, 91.4% on IMDb | — |
| QRNN encoder-decoder | 2016 | §2.1, Eq. 7-8: gates shifted by a projection of the final encoder state and attention added before the output gate; character-level translation | — |
| AWD-QRNN | 2017 | the recipe of the authors' AWD-LSTM with quasi-recurrent layers | [AWD-LSTM](awd-lstm.md) |
| SRU | 2017 | no convolution over time, gates that also see the old state of their channel, and a highway connection | [SRU](sru.md) |
| minGRU / minLSTM | 2024 | gated linear recurrences with no convolution, trained by a parallel scan of the same `f ⊙ c + (1 - f) ⊙ z` shape | [minGRU / minLSTM](min-rnn.md) |

## Lineage

- **Predecessors:** the strongly-typed recurrent networks T-RNN, T-GRU and T-LSTM of Balduzzi and
  Ghifary (2016), which are similar elementwise recurrences without tanh on the candidate; masked
  convolutions from PixelCNN (van den Oord et al., 2016); the gates of the [LSTM](lstm.md); the
  DenseNet skip-connection pattern for the classifier.
- **Successors:** [SRU](sru.md); AWD-QRNN; recurrences with channel-wise states and gates that
  depend on the input alone, such as [minGRU / minLSTM](min-rnn.md). [ByteNet](bytenet.md) and
  [ConvS2S](convs2s.md) pursue the same parallel-over-time idea without a recurrence.

## Strengths and weaknesses

### Strengths

- Fully parallel over timesteps in the convolutional part and over channels in the pooling, so small
  batches and long sequences see up to a 16× speedup over a cuDNN LSTM.
- Fewer parameters than an LSTM of the same hidden size (18M against 20M on Penn Treebank) and no
  recurrent matrix to regularise.
- Better results than the authors' equally sized LSTMs in the paper's three tasks.
- Channels stay independent across timesteps, which makes the state easier to read and to analyse
  than an LSTM's mixed state (Fig. 3).

### Weaknesses

- A gate sees only the last `k` inputs of its layer, not the state it controls, so what is kept
  cannot depend on what is already stored.
- Channels only interact between layers, so one layer can do less than an LSTM layer; the authors'
  later study needs more layers for the same quality.
- The released implementation is unidirectional only and supports filter widths 1 and 2.
- At generation time the decoder is still autoregressive, one step per timestep, so the parallel
  convolutions do not help there.

## SiNND

```sinnd
import std.nn

layer QuasiRecurrentLayer(x: [N, T, I]; hidden: int, kernel: int) -> (h: [N, T, hidden]) {
    """
    A masked convolution over the last `kernel` steps (Eq. 1), then fo-pooling (Eq. 4): a running
    average without weights of its own, in which every channel is independent of the others.
    """
    filters = Conv(x'; out=3 * hidden, kernel=(kernel,), pad=(kernel - 1, 0))'
    (z, f, o) = Split(filters, (hidden, hidden, hidden), axis=2)
    c = zeros([N, hidden])
    states = scan (z_t, f_t) in (tanh(z), sigmoid(f)), axis=1 {
        c = f_t .* c + (1.0 - f_t) .* z_t
        yield c
    }
    h = sigmoid(o) .* states
}

model QRNN(@dtype(:int64) words: [N, T]; vocab: int = 10000, hidden: int = 640, layers: int = 2,
           kernel: int = 2) -> (prob: [N, T, vocab]) {
    """
    The Penn Treebank language model of section 3.2: `prob[:, t]` is the distribution of the word
    after `words[:, t]`.
    """
    h = Embedding(words; num=vocab, dim=hidden)
    for i in 0:layers {
        h = QuasiRecurrentLayer(h; hidden, kernel)
    }
    prob = Softmax(Linear(h, out=vocab))
}
```

- **Fidelity:** faithful: the Penn Treebank model of §3.2 with fo-pooling and 17,729,040 parameters
  (the paper's 18M): word vectors 6,400,000, 2,459,520 per layer, output layer 6,410,000. The
  equations have no bias; the block has one for every filter, as the official layer. The official
  code writes the pooling as `f z + (1 - f) c`, so its forget gate is one minus the gate of the
  paper, which the block follows. It multiplies that gate by `1 - p` in evaluation if zoneout was
  used in training; the paper does not mention this, and the block leaves it out, like dropout and
  the training. The classifier and the translation model of the paper are not shown.
- **Std ops:** `Conv`, `Split`, `zeros`, `tanh`, `sigmoid`, `Embedding`, `Softmax`, `Linear`.
- **Local layers:** `QuasiRecurrentLayer`.
- **ONNX:** exports with `sinnd-onnx` (30 nodes, one `Scan` per layer). No weights were released.
  With random weights the probabilities agree with a PyTorch transcription of the official layer to
  float precision (6e-9 with 50 words), for windows of 1 and 2, two and three layers and texts of 1
  and 35 words.

## References

- **Paper:** James Bradbury, Stephen Merity, Caiming Xiong, Richard Socher, "Quasi-Recurrent Neural
  Networks", ICLR 2017. <https://arxiv.org/abs/1611.01576>
- **Code:** <https://github.com/salesforce/pytorch-qrnn> (`torchqrnn/qrnn.py`, `forget_mult.py`),
  with the AWD-QRNN training code in <https://github.com/salesforce/awd-lstm-lm>.
- **Reference implementation:** the CPU path (`CPUForgetMult`) of the same repository; the
  experiments of the paper used Chainer.
- **Further reading:** David Balduzzi, Muhammad Ghifary, "Strongly-Typed Recurrent Neural Networks",
  ICML 2016. <https://arxiv.org/abs/1602.02218>; Tao Lei, Yu Zhang, Sida I. Wang, "Simple Recurrent
  Units for Highly Parallelizable Recurrence", EMNLP 2018. <https://arxiv.org/abs/1709.02755>;
  Stephen Merity, Nitish Shirish Keskar, Richard Socher, "An Analysis of Neural Language Modeling at
  Multiple Scales", 2018. <https://arxiv.org/abs/1803.08240>
