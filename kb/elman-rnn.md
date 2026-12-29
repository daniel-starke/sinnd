---
name: Simple recurrent network
aliases: [SRN, Elman network, Elman RNN, Vanilla RNN, Jordan network]
authors: [Jeffrey L. Elman]
organization: [University of California San Diego]
published: 1990-04
venue: Cognitive Science 1990
field: sequence
fields: [fundamental, language, speech, time-series]
tags: [rnn, recurrent, context-units, sequence, backpropagation-through-time]
parameters:
  Word prediction (1990): 32K
sinnd: faithful
---

# Simple recurrent network

A feed-forward network whose hidden layer also receives a copy of its own previous state through
*context units*, so that its internal representation depends on everything seen so far. Elman's
1990 paper showed that such a network discovers word boundaries and lexical categories from raw
sequences; the same recurrence `h_t = f(x_t W + h_{t-1} U + b)` is today's "vanilla RNN".

## Purpose and applications

Built to represent time implicitly, by its effect on processing, instead of as an extra spatial
dimension of the input (a fixed window of past inputs). Elman used it to study how structure in
language (word boundaries, nouns and verbs, animacy) can be learned from next-element prediction.
The simple RNN was the default sequence model until [LSTM](lstm.md) and [GRU](gru.md) replaced it;
today it serves as a teaching model, a baseline, a small model for short control and signal
processing sequences and the recurrence that reservoir computing and linear recurrent models build
on.

## Key innovations

- **Context units with a fixed copy-back**: the hidden activations are copied one-to-one, with
  fixed weight 1.0, into context units that feed the hidden layer at the next step through
  trainable weights. The network gets a memory of its own past internal states, not of its
  outputs (as in the Jordan network) or of a fixed input window.
- **Prediction as the learning signal**: trained only to predict the next element of an
  unsegmented stream, the hidden states organize into word classes and categories, an early form
  of self-supervised learning and of language modeling with neural networks.

## Architecture

At every time step the input units and the context units activate the hidden units, the hidden
units activate the output units, and the hidden activations are copied into the context units for
the next step. The context starts at 0.5; units use a logistic activation bounded between 0 and
1. Elman trained with plain backpropagation at each step, treating the context as an extra input
(truncated to one step); later work trains the same network with backpropagation through time.
Reference variant: the word prediction network of the paper with 31 localist inputs and outputs
and 150 hidden units.

| Stage | Operation | Output shape |
|---|---|---|
| Input | one 31-bit localist word vector per step | `[N, T, 31]` |
| Hidden | `h_t = σ(x_t W + h_{t-1} U + b)`, `h_0 = 0.5` | `[N, T, 150]` |
| Output | fully connected, logistic | `[N, T, 31]` |

## Features

- Sequence input of any length, one step at a time; constant memory and compute per step, so it
  streams naturally.
- Hidden state size bounds the memory; information fades exponentially with the time lag.
- Supported natively by every framework (`torch.nn.RNN`, Keras `SimpleRNN`) and by ONNX `RNN`
  (with tanh or ReLU instead of the logistic function).

## Compute and data

- **Training data:** synthetic sequences: temporal XOR (3,000 bits), letter sequences from a
  small grammar, and 10,000 two- and three-word sentences from 29 lexical items (27,354 words in
  one unsegmented stream).
- **Training cost:** word prediction: 6 passes through the stream with backpropagation at each
  step.
- **Results:** word prediction: RMS error 0.88 against the actual next words and 0.053 against
  the likelihood vectors of the possible successors; a hierarchical clustering of the hidden
  states separates nouns and verbs, animate and inanimate nouns, and transitive and intransitive
  verbs.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Jordan network | 1986 | Context units are fed from the output layer instead of the hidden layer | — |
| Elman network with BPTT | 1990 | Same network trained with backpropagation through time over the whole sequence (Werbos) | — |
| Tanh / ReLU RNN | — | Activation `tanh` (zero-centered) or ReLU, zero initial state; the PyTorch, Keras and ONNX `RNN` | — |
| Bidirectional RNN | 1997 | A forward and a backward RNN whose states are concatenated (Schuster and Paliwal) | — |
| Stacked (deep) RNN | 2013 | Several recurrent layers, each feeding its states to the next | — |
| IRNN | 2015 | ReLU units with identity-initialized recurrent weights | — |
| Echo state network | 2001 | Fixed random recurrent weights, only the readout is trained | [Echo state network](echo-state-network.md) |
| LSTM | 1997 | Gated memory cells against vanishing gradients | [LSTM](lstm.md) |

## Lineage

- **Predecessors:** [Multilayer perceptron](multilayer-perceptron.md), Jordan network (1986),
  Hopfield networks (recurrent dynamics), time-delay neural networks (fixed input windows).
- **Successors:** [LSTM](lstm.md), [GRU](gru.md), [Echo state network](echo-state-network.md),
  [Clockwork RNN](clockwork-rnn.md), [Unitary RNN](unitary-rnn.md), [IndRNN](indrnn.md),
  [minGRU / minLSTM](min-rnn.md).

## Strengths and weaknesses

### Strengths

- Minimal recurrent model: one weight matrix for the input, one for the recurrence.
- Constant memory per step and true streaming, unlike attention whose cost grows with the
  context.
- Easy to analyze; the standard object of studies on recurrent dynamics.

### Weaknesses

- Vanishing and exploding gradients limit learning to dependencies of about 10 steps;
  [LSTM](lstm.md) and [GRU](gru.md) learn hundreds.
- Strictly sequential over time, so training does not parallelize over the sequence like a
  [Transformer](transformer.md) or a linear recurrence.
- Small, fixed-size memory; long sequences overwrite earlier information.

## SiNND

```sinnd
import std.nn

layer SimpleRecurrentLayer(x: [N, T, I]; hidden: int) -> (ys: [N, T, hidden]) {
    """Hidden units that also see the context units, a copy of the previous hidden state."""
    param input_weight: [I, hidden]
    param context_weight: [hidden, hidden]
    param bias: [hidden]
    context = full([N, hidden], 0.5)
    ys = scan xt in x, axis=1 {
        context = sigmoid(xt * input_weight + context * context_weight .+ bias)
        yield context
    }
}

model SimpleRecurrentNetwork(words: [N, T, 31]; hidden: int = 150) -> (next: [N, T, 31]) {
    """Word prediction network of Elman (1990): 31 localist inputs, 150 hidden units."""
    h = SimpleRecurrentLayer(words; hidden)
    next = Sigmoid(Linear(h, out=31))
}
```

- **Fidelity:** faithful: the word prediction network of the paper (31-150-31, context units
  initialized to 0.5, logistic units); 31,981 parameters. The fixed one-to-one copy into the
  context units is the carried value of the `scan`.
- **Std ops:** `Linear`, `Sigmoid`, `sigmoid`, `full`.
- **Local layers:** `SimpleRecurrentLayer`: the std `RNN` op offers only tanh and ReLU and a zero
  initial state; with those, `RNN(words, hidden=150)` is the modern vanilla RNN.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime); the `scan`
  becomes an ONNX `Scan`.

## References

- **Paper:** Jeffrey L. Elman, "Finding structure in time", Cognitive Science 14(2), 179-211,
  1990. <https://doi.org/10.1207/s15516709cog1402_1>
- **Code:** none published with the paper.
- **Reference implementation:** PyTorch `torch.nn.RNN`
  <https://pytorch.org/docs/stable/generated/torch.nn.RNN.html>
- **Further reading:** Jordan, "Serial order: a parallel distributed processing approach", ICS
  Report 8604, UC San Diego 1986; Werbos, "Backpropagation through time: what it does and how to
  do it", Proc. IEEE 1990, <https://doi.org/10.1109/5.58337>; Schuster and Paliwal,
  "Bidirectional recurrent neural networks", IEEE Trans. Signal Processing 1997,
  <https://doi.org/10.1109/78.650093>; Bengio, Simard, Frasconi, "Learning long-term dependencies
  with gradient descent is difficult", IEEE Trans. Neural Networks 1994,
  <https://doi.org/10.1109/72.279181>
