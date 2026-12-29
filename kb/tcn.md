---
name: Temporal Convolutional Network
aliases: [TCN, Temporal Convolutional Networks, temporal convolutional network]
authors: [Shaojie Bai, J. Zico Kolter, Vladlen Koltun]
organization: [Carnegie Mellon University, Intel Labs]
published: 2018-03-04
field: sequence
fields: [language, time-series]
tags: [cnn, convolution, dilated-convolution, causal-convolution, residual, sequence-modeling, language-model, time-series, speech, parallel]
parameters:
  Sequential MNIST (8 x 25, k = 7): 66.5K
  Adding problem T = 600 (8 x 24, k = 8): 70K
  Char-level PTB (3 x 450, k = 3): 3M
license: MIT
sinnd: faithful
---

# Temporal Convolutional Network

A generic pure-convolutional sequence model: stacked residual blocks of dilated causal convolutions
compute every timestep in parallel, while an exponentially growing dilation makes the receptive
field cover thousands of steps. On most of the tasks with which recurrent networks were usually
tested, the same lightly tuned architecture beats LSTM, GRU and vanilla RNN of the same size. The
paper made TCN a common convolutional baseline for sequences.

## Purpose and applications

Sequence modelling was synonymous with recurrent networks: step `t` waits for step `t - 1`, memory
is a hidden state, and the gradient has to travel back through every step. Convolutional sequence
models had reached state of the art in audio synthesis ([WaveNet](wavenet.md)) and translation
([ConvS2S](convs2s.md), [ByteNet](bytenet.md)), but nobody knew whether those gains came from the
convolution, the gating, or the domain. The paper asks the generic question — given a new sequence
task, which architecture should one start from? — and answers it by evaluating one fixed, minimally
tuned TCN against equally sized LSTMs, GRUs and RNNs on the tasks that are used to benchmark
recurrent architectures themselves: the adding and copy-memory stress tests, sequential and permuted
MNIST, two polyphonic music corpora, character- and word-level language modelling on Penn Treebank,
text8, Wikitext-103 and LAMBADA (§4).

The result is an empirical one. The same architecture, with only the depth and occasionally the
filter size adapted so that the receptive field covers the context, wins nine of the eleven rows of
Table 1, often by a wide margin, and it keeps a much longer effective memory on the copy task (Fig.
5). The LSTM is better on word-level Penn Treebank, and the GRU is slightly better on the adding
problem.

## Key innovations

- **TCN = 1D fully convolutional network + causal convolutions** (§3.2): every layer keeps the input
  length (zero padding of `kernel - 1`), and an output at time `t` reads only times `t` and earlier,
  so the whole sequence can be trained in parallel and generated left to right. Apart from the
  equal-length padding this is the time delay neural network of Waibel et al. (1989).
- **Exponential receptive field through dilation** (§3.3): the dilated convolution of Eq. 2 reads
  `x_{s-d*i}` with spacing `d`, so one layer has an effective history of `(kernel - 1) * d`; with
  `d = 2^i` at depth `i` the receptive field grows exponentially while the parameter count grows
  linearly, and the schedule guarantees that some filter tap hits every step inside it.
- **A generic residual block instead of a layer** (§3.4, Fig. 1b): two dilated causal convolutions
  with weight normalization, ReLU and channel dropout each, a 1x1 convolution in the skip connection
  when input and output widths differ, and a ReLU after the sum. The shortcut follows
  [ResNet](resnet.md).
- **A comparison of architectures** (§5): one architecture with a fixed dilation schedule against
  tuned recurrent baselines of about the same size, plus studies of filter size, residual
  connections, gating and memory length (§5.4, supplement).

## Architecture

A TCN is a stack of residual blocks (Fig. 1b). Block `i` runs two dilated causal convolutions with
filter size `k`, dilation `2^i`, weight normalization and a bias, applies ReLU and spatial dropout
after each, adds the block input through a 1x1 convolution if the channel count changes, and applies
a final ReLU. The dilation doubles per block, so the receptive field after `n` blocks is
`1 + 2 (k - 1) (2^n - 1)` steps. The reference model is the sequential-MNIST classifier of §5.2 and
Table 2: eight blocks of 25 channels with `k = 7`, dilations 1 to 128, receptive field 3,061 steps,
the 784 pixels of a digit fed one per step and the last timestep classified.

| Stage | Operation | Output shape |
|---|---|---|
| Input | 28x28 MNIST digit, one pixel per step, normalized with mean 0.1307 and std 0.3081 | `[N, 784]` |
| Reshape | channel axis added | `[N, 1, 784]` |
| Block 1 | dilated causal conv `k = 7, d = 1, 25` channels, ReLU, conv again, 1x1 skip, ReLU | `[N, 25, 784]` |
| Blocks 2-8 | the same with dilations 2, 4, 8, 16, 32, 64, 128 and identity skips | `[N, 25, 784]` |
| Output | last timestep, linear layer, softmax | `[N, 10]` |

## Features

- Fully convolutional: arbitrary input lengths, parallel training and evaluation over time, and
  variable-length batches; no hidden state to thread through the batch dimension.
- The memory is the raw input window of the receptive field, not a state, so streaming inference
  keeps `receptive field` samples (3,061 here, longer than the 784 MNIST steps) instead of one
  vector per layer.
- Receptive field, parameter count and cost are set at construction by depth `n`, filter size `k`
  and dilation schedule; the paper varies only `n` and `k` between tasks.
- Weight normalization and channel dropout regularise the block; there are no gates and no
  attention.
- Causal by construction, so one model serves training (all steps at once) and autoregressive
  generation (a sliding window); a non-causal variant is the same convolution without the left-only
  padding.
- Inputs are plain real-valued sequences; the same block is used for pixels, characters, words,
  piano rolls and raw audio.

## Compute and data

- **Training data:** sequential and permuted MNIST (60K training, 10K test digits, 784 steps); the
  synthetic adding and copy-memory tasks; JSB Chorales (382 Bach chorales, 88-key piano rolls) and
  Nottingham (1,200 folk tunes); Penn Treebank (5,059K characters or 888K words with a 10K
  vocabulary), text8 (100M characters, 27 symbols), Wikitext-103 (103M words, 268K vocabulary) and
  LAMBADA (2,662 novels, 93K vocabulary).
- **Training cost:** Adam at 2e-3 for the TCN (RMSprop at 5e-4 for one task), gradient norm clipped
  to a value between 0.3 and 1 in the larger tasks; the recurrent baselines were tuned by grid
  search over optimizer, dropout, learning rate, clipping and forget-gate bias. The paper reports no
  hardware or wall-clock time.
- **Results (Table 1):** sequential MNIST accuracy 99.0% against 96.2% for a GRU and 87.2% for an
  LSTM, permuted MNIST 97.2% against 87.3% for a GRU; adding problem loss 5.8e-5 against 5.3e-5 for
  a GRU, copy memory 3.5e-5 against 0.0197; JSB Chorales NLL 8.10 and Nottingham 3.07;
  character-level Penn Treebank 1.31 and text8 1.45 bits per character against 1.36 and 1.50 for the
  LSTM; perplexity on word-level Penn Treebank 88.68 against 78.93, on Wikitext-103 45.19 against
  48.4 and on LAMBADA 1279 against 4186 for the LSTM.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Permuted MNIST | 2018 | the same model on a fixed random permutation of the 784 steps, one extra input permutation, 97.2% | — |
| Adding problem | 2018 | `T` = 200/400/600 with `k` = 6/7/8 and 7-8 blocks of 24-27 channels, 70K parameters, loss 5.8e-5 at `T` = 600 | — |
| Copy memory | 2018 | 9 blocks of 10 channels `k = 6` or 8 of 10 `k = 8`, loss 3.5e-5 at `T` = 1000 and 100% on the last ten outputs up to `T` = 2000 | — |
| Music models | 2018 | JSB Chorales: 2 blocks of 150 channels `k = 3`; Nottingham: 4 blocks of 150 `k = 6` | — |
| Character-level models | 2018 | 3 blocks of 450 channels `k = 3` on Penn Treebank, 5 of 520 `k = 2` on text8 | — |
| Word-level models | 2018 | 4 blocks of 600 `k = 3` on PTB, 5 of 1000 `k = 3` on Wikitext-103, 5 of 500 `k = 4` on LAMBADA | — |
| GLU-TCN | 2018 | Table 5: gated linear units (`a .* sigmoid(b)`) with twice the convolutions; gains on PTB only | — |
| WaveNet | 2016 | dilated causal convolutions for raw audio with gated units, skip connections across layers and conditioning | [WaveNet](wavenet.md) |
| ByteNet | 2016 | dilated convolutions with a masked target network for translation | [ByteNet](bytenet.md) |
| ConvS2S | 2017 | GLU convolutions for translation with an encoder-decoder layout | [ConvS2S](convs2s.md) |
| QRNN | 2016 | convolution over the time axis plus a parameterless elementwise recurrence, not a pure convolution | [QRNN](qrnn.md) |

## Lineage

- **Predecessors:** the time delay neural network (Waibel et al., 1989), which is the same causal
  convolution stack without the equal-length padding; the fully convolutional network (Long et al.,
  2015) for the same-length output; dilated convolutions (Yu & Koltun, 2016) and
  [WaveNet](wavenet.md) (van den Oord et al., 2016) for the exponentially growing receptive field;
  [ResNet](resnet.md) (He et al., 2016) for the residual block; weight normalization (Salimans &
  Kingma, 2016).
- **Successors:** later models for long sequences with other parallel forms, such as [S4](s4.md) and
  [Hyena](hyena.md); [SCINet](scinet.md), which splits a series instead of dilating the filters.

## Strengths and weaknesses

### Strengths

- Parallel over time in training and evaluation, unlike the sequential recurrence of an RNN;
  convolutions share their filters across timesteps.
- Receptive field, cost and parameter count are independent knobs (depth, filter size, dilation
  schedule), tuned per task without changing the architecture.
- Stable gradients: the backpropagation path follows network depth, not sequence length, so
  vanishing and exploding gradients over long sequences do not arise in the same way as in RNNs.
- Less training memory than gated RNNs, which store the partial results of every gate.
- Beats equally sized LSTM, GRU and RNN models on nine of the eleven tasks of Table 1 with little
  tuning, and keeps an accuracy of 100% on the copy task at all tested lengths.

### Weaknesses

- Evaluation needs the raw input window of the receptive field, not a constant-size state: 3,061
  samples here against one hidden vector per layer for an RNN.
- The receptive field is fixed at construction, so moving to a domain with longer dependencies may
  need more depth or a larger filter.
- Dilation schedule, filter size and depth must be chosen; the paper tunes `n` and `k` per task.
- No gating in the generic block: GLU wins on some language tasks (Table 5), which the paper
  measures but leaves out of the canonical model.
- On several of the tasks the best recurrent models of the time were better than the TCN; the
  comparison is with standard ones of the same size.

## SiNND

```sinnd
import std.nn

layer TemporalBlock(x: [N, C, T]; channels: int, kernel: int, dilation: int)
    -> (y: [N, channels, T]) {
    """
    Residual block of Fig. 1 (b): two causal convolutions whose taps are `dilation` steps apart. A
    1x1 convolution adapts the shortcut where the width changes.
    """
    let reach = (kernel - 1) * dilation
    h = ReLU(Conv(x; out=channels, kernel=(kernel,), dilation=(dilation,), pad=(reach, 0)))
    h = ReLU(Conv(h; out=channels, kernel=(kernel,), dilation=(dilation,), pad=(reach, 0)))
    if C == channels {
        y = ReLU(h + x)
    } else {
        y = ReLU(h + Conv(x; out=channels, kernel=(1,)))
    }
}

layer TemporalConvNet(x: [N, C, T]; channels: int, levels: int, kernel: int)
    -> (y: [N, channels, T]) {
    """Blocks with the dilations 1, 2, 4, ..."""
    for level in 0:levels {
        x = TemporalBlock(x; channels, kernel, dilation=2^level)
    }
    y = x
}

model TCN(pixels: [N, T]; channels: int = 25, levels: int = 8, kernel: int = 7, classes: int = 10)
    -> (prob: [N, classes]) {
    """
    The MNIST classifier of section 5.2, which reads one pixel in the range 0 to 1 per step.
    """
    x = Unsqueeze((pixels - 0.1307) / 0.3081, axis=1)
    h = TemporalConvNet(x; channels, levels, kernel)
    prob = Softmax(Linear(h[:, :, end - 1], out=classes))
}
```

- **Fidelity:** faithful: the MNIST classifier of §5.2 (Table 2) with 66,510 parameters (the paper's
  66K): 4,650 in the first block, 8,800 in each of the seven others, 260 in the output layer. The
  weight normalization is folded into the filters. The official code pads both sides and cuts the
  right end; the block pads only the left. The scaling of the pixels is that of the official data
  loader. The output is the probability, the official one its logarithm. Permuted MNIST is the same
  network on reordered pixels. Left out: dropout and training.
- **Std ops:** `ReLU`, `Conv`, `Unsqueeze`, `Softmax`, `Linear`.
- **Local layers:** `TemporalBlock` and `TemporalConvNet`, named as in the official code.
- **ONNX:** exports with `sinnd-onnx` (65 nodes, 17 of them `Conv`). With random weights the
  probabilities agree within 2e-7 with a PyTorch transcription of the official code, including its
  weight normalization, for 13 and 784 steps.

## References

- **Paper:** Shaojie Bai, J. Zico Kolter, Vladlen Koltun, "An Empirical Evaluation of Generic
  Convolutional and Recurrent Networks for Sequence Modeling", 2018.
  <https://arxiv.org/abs/1803.01271>
- **Code:** <https://github.com/locuslab/TCN> (MIT): `TCN/tcn.py` with `TemporalBlock` and
  `TemporalConvNet`, and one directory per benchmark (`mnist_pixel`, `adding_problem`,
  `copy_memory`, `char_cnn`, `word_cnn`, `poly_music`, `lambada_language`).
- **Reference implementation:** the code is its own reference; no trained weights were published.
- **Further reading:** Aaron van den Oord et al., "WaveNet: A Generative Model for Raw Audio", 2016.
  <https://arxiv.org/abs/1609.03499>; Fisher Yu, Vladlen Koltun, "Multi-Scale Context Aggregation by
  Dilated Convolutions", ICLR 2016. <https://arxiv.org/abs/1511.07122>; Alexander Waibel et al.,
  "Phoneme Recognition Using Time-Delay Neural Networks", IEEE Transactions on Acoustics, Speech,
  and Signal Processing 1989.
