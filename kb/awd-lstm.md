---
name: AWD-LSTM
aliases: [ASGD Weight-Dropped LSTM, Weight-dropped LSTM]
authors: [Stephen Merity, Nitish Shirish Keskar, Richard Socher]
organization: [Salesforce Research]
published: 2017-08-07
venue: ICLR 2018
field: language
fields: [sequence]
tags: [rnn, lstm, language-model, regularization, weight-drop, dropout, weight-tying, averaged-sgd]
parameters:
  PTB (3 x 1150): 24.2M
  WikiText-2 (3 x 1150): 33M
license: BSD-3-Clause
sinnd: faithful
---

# AWD-LSTM

A three-layer LSTM word-level language model whose training recipe — DropConnect on the recurrent
weights, variational dropout on every non-recurrent connection, embedding dropout, tied word
vectors, activation regularization and a non-monotonically triggered averaged SGD — made a plain
LSTM the state of the art on Penn Treebank and WikiText-2 in 2017. It is the language model that
ULMFiT pre-trains for text classification.

## Purpose and applications

Built for word-level language modeling on the small Penn Treebank and WikiText-2 corpora, where
regularization decides the result: ordinary dropout on the hidden state of a recurrent network
disrupts its long-term memory, and more complex cells had taken the lead over the LSTM. The paper
combines a small set of techniques around an unmodified LSTM and beats these cells. ULMFiT
pre-trains the model on WikiText-103 and fine-tunes it for text classification. The code was reused
for later language models such as the mixture of softmaxes, and extensions at test time (neural
cache, dynamic evaluation) were measured on top of it.

## Key innovations

- **Weight-dropped LSTM**: DropConnect on the hidden-to-hidden weight matrices. One mask is drawn
  per forward and backward pass and applied to the weights before it, so the same weights stay
  dropped at all time steps and an optimized LSTM kernel can run the pass unchanged (§2).
- **NT-ASGD**: averaged SGD that starts averaging when the validation perplexity has not improved
  for `n = 5` epochs, instead of at a tuned step; the learning rate stays constant (§3, Algorithm
  1).
- **A set of regularizers around the LSTM**, known before but combined here: variational dropout
  (one mask for all time steps) on the inputs and outputs of the layers, embedding dropout that
  removes a word at all its positions, tied input and output word vectors, word vectors smaller than
  the hidden state, penalties on large activations (AR) and on large changes of them (TAR), and
  truncated backpropagation over windows of random length (§4).

## Architecture

Every word id is looked up in a table of 400-dimensional word vectors. Two LSTM layers of 1150 cells
and a third one of 400 cells follow, so that the last output has the size of a word vector; its
product with all word vectors plus a bias scores the next word. During training dropout acts on the
word vectors (0.4), between the LSTM layers (0.3), on the last output (0.4), on whole words of the
embedding (0.1) and on the recurrent weights (0.5). At test time a neural cache can be added: the
last output is compared with those of the last `window` positions, and the words that followed the
similar ones get a share of the probability. Reference variant: the Penn Treebank model of Table 1
with 24M parameters.

| Stage | Operation | Output shape |
|---|---|---|
| Input | word ids | `[N, T]` |
| Embedding | 400-dimensional lookup, tied to the output layer | `[N, T, 400]` |
| LSTM 1, 2 | 1150 cells each | `[N, T, 1150]` |
| LSTM 3 | 400 cells | `[N, T, 400]` |
| Output | product with the word vectors, bias | `[N, T, 10000]` |
| Neural cache | `0.1 cache + 0.9 softmax` over the last 2000 positions | `[N, T, 10000]` |

## Features

- Word-level language model over a closed vocabulary: 10,000 words for Penn Treebank, over 30,000
  for WikiText-2.
- Constant memory and cost per word, so it reads and generates text of any length word by word.
- The neural cache needs no training, only three values tuned on the validation set: window 2000,
  share 0.1 and `theta` 1.0 for Penn Treebank; 3785, 0.1279 and 0.662 for WikiText-2.
- The code also supports GRU and [QRNN](qrnn.md) cells; the QRNN trains two or more times as fast
  with equivalent or better perplexity.
- The authors released code only. fastai offers weights of the same architecture trained on
  WikiText-103 (60,000 words) for ULMFiT.

## Compute and data

- **Training data:** Penn Treebank (929k training, 73k validation and 82k test words, 10,000-word
  vocabulary) and WikiText-2, about twice that size.
- **Training cost:** 750 epochs of NT-ASGD with batches of 40 (Penn Treebank) or 80 (WikiText-2),
  learning rate 30, gradient norm of at most 0.25, windows of about 70 steps, then a second run of
  averaged SGD from the result ("fine-tuning"); the current code takes 65 s per epoch of Penn
  Treebank on a Quadro GP100.
- **Results:** perplexity on validation / test: Penn Treebank 60.0 / 57.3, with the neural cache
  53.9 / 52.8; WikiText-2 68.6 / 65.8, with the cache 53.8 / 52.0 (Tables 1 and 2).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| WikiText-2 model | 2017 | Dropout of 0.65 on the word vectors, larger vocabulary, 33M parameters | — |
| Neural cache | 2016 | Continuous cache of Grave et al. on top of a trained model, no training | — |
| AWD-QRNN | 2017 | The same recipe with quasi-recurrent layers | [QRNN](qrnn.md) |
| AWD-LSTM-MoS | 2017 | Mixture of softmaxes as output layer, 22M parameters; 54.44 test perplexity on Penn Treebank | — |
| ULMFiT | 2018 | Pre-training on WikiText-103, then gradual unfreezing, discriminative and slanted triangular learning rates, and a classifier on the pooled states | — |
| Zaremba et al. | 2014 | LSTM with dropout only on the non-recurrent connections; 78.4 test perplexity with 66M parameters | [LSTM](lstm.md) |
| Variational LSTM | 2015 | Variational dropout also on the recurrent state; 75.2 test perplexity with 66M parameters | — |

## Lineage

- **Predecessors:** [LSTM](lstm.md) language models with dropout (Zaremba et al. 2014), variational
  dropout (Gal and Ghahramani 2015), DropConnect (Wan et al. 2013), weight tying (Press and Wolf
  2016; Inan et al. 2016), averaged SGD (Polyak and Juditsky 1992).
- **Successors:** the mixture of softmaxes (2017) and ULMFiT (2018); language modeling then moved to
  the [Transformer](transformer.md) and [Transformer-XL](transformer-xl.md).

## Strengths and weaknesses

### Strengths

- Lower perplexity than recurrent highway networks and the cell found by architecture search with a
  plain LSTM and 24M parameters.
- Constant memory per word, unlike attention over a growing context.
- Almost all hyper-parameters are shared between the two data sets, and the techniques work with
  other recurrent cells.

### Weaknesses

- Strictly sequential in training and inference.
- Five dropout rates, two activation penalties and the settings of NT-ASGD, found by trial and
  error.
- The state forgets words that occurred recently: the neural cache still lowers the perplexity by
  4.5 on Penn Treebank and by 13.8 on WikiText-2.
- The gain lies in the training: at inference it is a standard LSTM language model.

## SiNND

```sinnd
import std.nn

layer Encoder(@dtype(:int64) tokens: [N, T]; vocab: int, embed: int, hidden: int, depth: int,
              dropout_input: float, dropout_hidden: float)
    -> (h: [N, T, embed], vectors: [vocab, embed]) {
    """
    Word vectors and `depth` LSTM layers of `hidden` cells; the last one has the size of the word
    vectors, which the output layer shares (paper §4.4, §4.5).
    """
    param vectors: [vocab, embed]
    h = Dropout(Gather(vectors, tokens); p=dropout_input)
    for i in 0:depth - 1 {
        (h, _, _) = LSTM(h; hidden)
        h = Dropout(h; p=dropout_hidden)
    }
    (h, _, _) = LSTM(h; hidden=embed)
}

model AWDLSTM(@dtype(:int64) tokens: [N, T]; vocab: int = 10000, embed: int = 400,
              hidden: int = 1150, depth: int = 3, dropout_input: float = 0.4,
              dropout_hidden: float = 0.3, dropout_output: float = 0.4)
    -> (logits: [N, T, vocab]) {
    """The Penn Treebank model: `logits[:, t]` scores the word after `tokens[:, t]`."""
    param bias: [vocab]
    (h, vectors) = Encoder(tokens; vocab, embed, hidden, depth, dropout_input, dropout_hidden)
    logits = Dropout(h; p=dropout_output) * vectors' .+ bias
}

model AWDLSTMPointer(@dtype(:int64) tokens: [N, T]; vocab: int = 10000, embed: int = 400,
                     hidden: int = 1150, depth: int = 3, window: int = 2000, theta: float = 1.0,
                     mix: float = 0.1) -> (prob: [N, T, vocab]) {
    """
    Evaluation with the neural cache (paper §7): the state at `t` is compared with the last
    `window` states, and the words that followed the similar ones get a share `mix` of the
    probability. The first `window + 1` positions use the language model alone.
    """
    param bias: [vocab]
    (h, vectors) = Encoder(tokens; vocab, embed, hidden, depth, dropout_input=0.0, dropout_hidden=0.0)
    prob = Softmax(h * vectors' .+ bias)
    # state j is followed by word j + 1, so position t may look at the states before it
    age = Unsqueeze(arange(T), axis=1) .- Unsqueeze(arange(T), axis=0)
    recent = (age .> 0) .& (age .<= window)
    weights = Softmax(Where(recent, theta * (h * h'), -1e30))[:, :, 0:T - 1]
    followed = Where(Unsqueeze(tokens[:, 1:end], axis=2) .== arange(vocab), 1.0, 0.0)
    full_cache = Reshape(arange(T), [T, 1]) .> window
    prob = Where(full_cache, mix * (weights * followed) + (1 - mix) * prob, prob)
}
```

- **Fidelity:** faithful: the Penn Treebank model with 24,221,600 parameters (the paper's 24M): word
  vectors 4,000,000, LSTM layers 7,139,200, 10,589,200 and 2,483,200, output bias 10,000.
  `AWDLSTMPointer` is the evaluation with the neural cache of the released `pointer.py`, which uses
  the language model alone until the window is full. Left out is the training: weight drop,
  embedding dropout, the activation penalties and NT-ASGD; the dropouts of the block draw a mask per
  element, the paper one per sequence. The released code keeps the LSTM states from one window of
  text to the next; the block starts from zero states and reads the text at once.
- **Std ops:** `Dropout`, `Gather`, `LSTM`, `Softmax`, `Unsqueeze`, `arange`, `Where`, `Reshape`.
- **Local layers:** `Encoder`.
- **ONNX:** both models export with `sinnd-onnx` (74 and 118 nodes). With the WikiText-103 weights
  of fastai (60,000 words, 1152 cells, 44,333,280 parameters) the logits of a short text agree with
  PyTorch's `nn.LSTM` within 6e-6 and the probabilities with a transcription of `pointer.py` within
  9e-7; after "new south" the model expects *wales*, *carolina* and *america*. With random weights
  at a small size the two agree within 5e-7.

## References

- **Paper:** Stephen Merity, Nitish Shirish Keskar, Richard Socher, "Regularizing and Optimizing
  LSTM Language Models", ICLR 2018. <https://arxiv.org/abs/1708.02182>
- **Code:** <https://github.com/salesforce/awd-lstm-lm>
- **Reference implementation:** `AWD_LSTM` of fastai, with weights for WikiText-103
  <https://github.com/fastai/fastai>
- **Further reading:** Jeremy Howard, Sebastian Ruder, "Universal Language Model Fine-tuning for
  Text Classification", ACL 2018 <https://arxiv.org/abs/1801.06146>; Edouard Grave, Armand Joulin,
  Nicolas Usunier, "Improving Neural Language Models with a Continuous Cache", 2016
  <https://arxiv.org/abs/1612.04426>; Zhilin Yang, Zihang Dai, Ruslan Salakhutdinov, William W.
  Cohen, "Breaking the Softmax Bottleneck: A High-Rank RNN Language Model", 2017
  <https://arxiv.org/abs/1711.03953>; Yarin Gal, Zoubin Ghahramani, "A Theoretically Grounded
  Application of Dropout in Recurrent Neural Networks", 2015 <https://arxiv.org/abs/1512.05287>;
  Stephen Merity, Nitish Shirish Keskar, Richard Socher, "An Analysis of Neural Language Modeling at
  Multiple Scales", 2018 <https://arxiv.org/abs/1803.08240>
