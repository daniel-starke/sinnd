---
name: ELMo
aliases: [Embeddings from Language Models, biLM]
authors: [Matthew E. Peters, Mark Neumann, Mohit Iyyer, Matt Gardner, Christopher Clark, et al.]
organization: [Allen Institute for AI, University of Washington]
published: 2018-02-15
venue: NAACL 2018
field: language
fields: [language/embedding]
tags: [rnn, lstm, bilstm, language-model, character-cnn, highway, contextual-embeddings, transfer-learning]
parameters:
  ELMo (2 x 4096, 512 projection): 93.6M
  ELMo small (2 x 1024, 128 projection): 13.6M
license: Apache-2.0
sinnd: faithful
---

# ELMo

ELMo turns the internal states of a pre-trained two-layer bidirectional language model into a word
representation that depends on the whole sentence, and learns per task how to mix the three layers.
Adding these vectors to existing task models set the state of the art on all six benchmarks of the
paper.

## Purpose and applications

Word embeddings such as [word2vec](word2vec.md) and GloVe give one vector per word type, so all
senses of "bank" or "play" share a vector. ELMo instead runs a language model over the sentence and
reads its hidden states, so every token gets a vector from its context; because the input is
characters, tokens that never occurred in training get one too. A task model keeps its own
architecture and concatenates the 1024-dimensional ELMo vector with its word vectors, for some tasks
also with the output of its recurrent layers. The weights of the biLM stay fixed while the task
model trains; in most of the paper's tasks the biLM was first fine-tuned as a language model on the
text of the task (paper §3.3, §3.4). The paper applies it to question answering, textual entailment,
semantic role labeling, coreference resolution, named entity recognition and sentiment analysis.

## Key innovations

- **Deep contextual representations**: earlier contextual vectors took only the top layer of a
  language model (TagLM) or of a translation encoder (CoVe). ELMo gives the task all layers, since
  the lower LSTM layer is better at syntax and the higher one at word senses (paper §5.3).
- **Learned layer mixing**: the task model weights the `L + 1` layers with softmax-normalized
  scalars `s` and scales the sum with `gamma` (Eq. 1). The weighted layers beat the top layer alone
  in every comparison of Table 2.
- **Jointly trained bidirectional language model**: the forward and the backward model share the
  token representation and the output softmax but have separate LSTM weights (§3.1).

## Architecture

A token is a sequence of 50 characters (UTF-8 bytes between a start and an end mark, padded), each a
16-dimensional embedding. Convolutions of widths 1 to 7 with 2048 filters in total run over the
characters, a maximum over the positions and a ReLU follow, then two highway layers and a linear
projection to 512 dimensions; this is the context-independent token representation. Two LSTM layers
per direction (4096 cells, output projected to 512 dimensions) read the tokens; the second one adds
its input to its output. Layer `j` of the biLM is `[forward_j; backward_j]` of width 1024. The cells
and the projected outputs are limited to ±3, which also acts at inference: in short sentences more
than a hundred projected values reach the limit. For the language-model loss the top layer of each
direction feeds a softmax over the vocabulary, which ELMo does not need. ELMo returns
`gamma * sum_j s_j h_j` over the token representation (doubled to width 1024), the first and the
second biLSTM layer. Reference variant: the released `2x4096_512_2048cnn_2xhighway` model.

| Stage | Operation | Output shape |
|---|---|---|
| Input | character ids, with a boundary token at both ends of the sentence | `[N, T, 50]` |
| Character embedding | 262 x 16 table | `[N, T, 50, 16]` |
| Character CNN | 7 convolutions of widths 1-7, maximum over the characters, ReLU | `[N·T, 2048]` |
| Highways | 2 highway layers | `[N·T, 2048]` |
| Token representation | linear projection, shared by both directions | `[N, T, 512]` |
| biLSTM 1 | 2 x (4096 cells, 512 projection) | `[N, T, 1024]` |
| biLSTM 2 | same, adds its input | `[N, T, 1024]` |
| Layers | token representation twice, biLSTM 1, biLSTM 2; without boundary tokens | `[N, 3, T - 2, 1024]` |
| ELMo | `gamma * sum_j s_j h_j` | `[N, T - 2, 1024]` |

## Features

- Purely character-based input: no word vocabulary and no unknown-word vector. At most 48 bytes of a
  token are read.
- No limit on the sentence length; the cost grows linearly with it, and both directions need the
  whole sentence.
- The vectors of all layers can be computed once and stored; the task model only learns `s` and
  `gamma`.
- Released sizes for English: 2 x 1024 cells with projection 128 (13.6M parameters), 2 x 2048 with
  256 (28.0M), 2 x 4096 with 512 (93.6M).
- The released TensorFlow code keeps the LSTM states from one batch to the next, so its results
  depend slightly on the text before.

## Compute and data

- **Training data:** the 1 Billion Word Benchmark (Chelba et al. 2014), about 30M sentences.
- **Training cost:** 10 epochs, about two weeks on 3 GTX 1080 GPUs (official repository).
- **Results:** the average of the forward and backward perplexity is 39.7, against 30.0 for the
  forward CNN-BIG-LSTM of twice its dimensions. Test scores without and with ELMo (paper Table 1):
  SQuAD F1 81.1 and 85.8, SNLI accuracy 88.0 and 88.7, OntoNotes semantic role labeling F1 81.4 and
  84.6, coreference average F1 67.2 and 70.4, CoNLL-2003 named entities F1 90.15 and 92.22, SST-5
  accuracy 51.4 and 54.7.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| ELMo small, medium | 2018 | 2 x 1024 cells with projection 128, 2 x 2048 with 256; one highway layer | — |
| Top layer only | 2018 | The vectors of the last biLSTM layer without mixing, as in TagLM; weaker in all three tasks of Table 2 | — |
| ELMoForManyLangs | 2018 | Models for many languages with the same mixing idea | — |
| TagLM | 2017 | Predecessor: top layer of independent forward and backward language models | — |
| CoVe | 2017 | Predecessor: states of the encoder of a supervised translation model | — |
| BERT | 2018 | Transformer encoder trained to fill in masked words, fine-tuned as a whole | [BERT](bert.md) |
| GPT | 2018 | Transformer decoder language model, fine-tuned as a whole | [GPT](gpt.md) |

## Lineage

- **Predecessors:** [word2vec](word2vec.md) and GloVe vectors, the character CNN with highway layers
  of Kim et al. (2015), the large [LSTM](lstm.md) language models of Jozefowicz et al. (2016), and
  the contextual vectors of TagLM (Peters et al. 2017) and CoVe (McCann et al. 2017).
- **Successors:** [GPT](gpt.md) and [BERT](bert.md), which replace the LSTM by a
  [Transformer](transformer.md) and fine-tune the whole pre-trained model.

## Strengths and weaknesses

### Strengths

- Better results on six different tasks with unchanged task architectures, by 0.7 to 4.7 points.
- Separates word senses: in the released model the vectors of "bank" in two sentences about money
  have a cosine similarity of 0.86 in the top layer, against 0.41 for a river bank (own run).
- No unknown words: the character CNN covers any token.
- Easy to add to a model: one vector per token and four trained scalars.

### Weaknesses

- Strictly sequential LSTM layers in both directions, slower than a transformer of the same size on
  parallel hardware.
- The two directions are separate models that meet only in the concatenation; [BERT](bert.md) looks
  at both sides in every layer.
- The task still needs its own model on top of the vectors.
- Overtaken within the year by pre-trained transformers.

## SiNND

```sinnd
import std.nn

layer TokenEncoder(@dtype(:int64) chars: [N, T, C]; num_chars: int, char_dim: int,
                   filters: ((int, int)...), highways: int, out: int) -> (y: [N, T, out]) {
    """
    Token vectors from the `C` characters of each token: convolutions `(width, maps)` with max
    pooling over the characters, highway layers and a projection.
    """
    x = Rearrange(Embedding(chars; num=num_chars, dim=char_dim), [N, T, C, D], [(N, T), D, C])
    pooled = for (width, maps) in filters {
        yield ReLU(Max(Conv(x; out=maps, kernel=(width,)), axes=(2,)))
    }
    x = Concat(pooled...; axis=1)
    let maps = size(x, 1)
    for i in 0:highways {
        carry = sigmoid(Linear(x; out=maps))
        x = carry .* ReLU(Linear(x; out=maps)) + (1 - carry) .* x
    }
    y = Rearrange(Linear(x; out), [(N, T), P], [N, T, P])
}

layer ProjectedLSTM(x: [N, T, D]; hidden: int, reverse: bool = false, clip: float = 3.0)
    -> (y: [N, T, D]) {
    """
    LSTM of `hidden` cells that feeds a `D`-dimensional projection of its output back; the cell
    and the projection are limited to ±`clip`, and the forget gate has a bias of 1.
    """
    h = zeros([N, D])
    c = zeros([N, hidden])
    y = scan token in x, axis=1, reverse=reverse {
        gates = Linear(Concat(token, h; axis=1); out=4hidden)
        (i, g, f, o) = Split(gates, (hidden, hidden, hidden, hidden); axis=1)
        c = max(min(sigmoid(f + 1) .* c + sigmoid(i) .* tanh(g), clip), -clip)
        h = max(min(Linear(sigmoid(o) .* tanh(c); out=D, use_bias=false), clip), -clip)
        yield h
    }
}

layer LanguageModel(x: [N, T, D]; hidden: int, layers: int, reverse: bool) -> (states: [N, layers, T, D]) {
    """One direction of the biLM; every layer after the first adds its input to its output."""
    outputs = for i in 0:layers {
        y = ProjectedLSTM(x; hidden, reverse)
        if i > 0 {
            y = y + x
        }
        x = y
        yield y
    }
    states = Stack(outputs...; axis=1)
}

model ELMo(@dtype(:int64) chars: [N, T, C]; num_chars: int = 262, char_dim: int = 16,
           filters: ((int, int)...) = ((1, 32), (2, 32), (3, 64), (4, 128), (5, 256), (6, 512), (7, 1024)),
           highways: int = 2, hidden: int = 4096, proj: int = 512, layers: int = 2)
    -> (elmo: [N, T - 2, 2proj], states: [N, layers + 1, T - 2, 2proj]) {
    """
    The released 2x4096_512_2048cnn_2xhighway biLM and the mixture of a task (Eq. 1). `chars`
    holds 50 character ids per token and starts and ends with the sentence boundary tokens,
    which the output leaves out.
    """
    param s: [layers + 1]
    param gamma: [1]
    tokens = TokenEncoder(chars; num_chars, char_dim, filters, highways, out=proj)
    forward = LanguageModel(tokens; hidden, layers, reverse=false)
    backward = LanguageModel(tokens; hidden, layers, reverse=true)
    embedded = Unsqueeze(Concat(tokens, tokens; axis=2), axis=1)
    all = Concat(embedded, Concat(forward, backward; axis=3); axis=1)
    states = all[:, :, 1:T - 1]
    weights = Reshape(Softmax(s), [layers + 1, 1, 1])
    elmo = gamma .* Sum(weights .* states, axes=(1,))
}
```

- **Fidelity:** faithful: the released biLM `2x4096_512_2048cnn_2xhighway` and the task mixture of
  Eq. 1. 93,600,868 parameters: the 93,600,848 of the weight file, 16 for the zero row of the
  padding character that the official code adds, and the four task weights `s` and `gamma`.
  `hidden=1024, proj=128, highways=1` gives the small model. The forget bias of 1 and the limits of
  ±3 are those of TensorFlow's `LSTMCell`. Left out: the softmax of the language model, whose
  weights are not in the released file, the masks for sentences of different lengths, the states
  carried between batches, dropout and the optional layer normalization before the mixing.
- **Std ops:** `Rearrange`, `Embedding`, `ReLU`, `Max`, `Conv`, `Concat`, `sigmoid`, `Linear`,
  `zeros`, `Split`, `max`, `min`, `tanh`, `Stack`, `Unsqueeze`, `Reshape`, `Softmax`, `Sum`.
- **Local layers:** `TokenEncoder`, `ProjectedLSTM` (std `LSTM` has no projection), `LanguageModel`.
- **ONNX:** exports with `sinnd-onnx` (97 nodes, four `Scan` loops). With the released weights all
  three layers and the mixture agree with a PyTorch transcription of the official TensorFlow code
  within 4e-6 for sentences of 1 to 13 tokens. Without the limits the vectors would change by up to
  6.5.

## References

- **Paper:** Matthew E. Peters, Mark Neumann, Mohit Iyyer, Matt Gardner, Christopher Clark, Kenton
  Lee, Luke Zettlemoyer, "Deep contextualized word representations", NAACL 2018.
  <https://arxiv.org/abs/1802.05365>
- **Code:** <https://github.com/allenai/bilm-tf>
- **Reference implementation:** `allennlp/modules/elmo.py` of AllenNLP, PyTorch, which loads the
  same released weights <https://github.com/allenai/allennlp>
- **Further reading:** Matthew E. Peters, Waleed Ammar, Chandra Bhagavatula, Russell Power,
  "Semi-supervised sequence tagging with bidirectional language models" (TagLM), 2017
  <https://arxiv.org/abs/1705.00108>; Bryan McCann, James Bradbury, Caiming Xiong, Richard Socher,
  "Learned in Translation: Contextualized Word Vectors" (CoVe), 2017
  <https://arxiv.org/abs/1708.00107>; Rafal Jozefowicz et al., "Exploring the Limits of Language
  Modeling", 2016 <https://arxiv.org/abs/1602.02410>; Yoon Kim et al., "Character-Aware Neural
  Language Models", 2015 <https://arxiv.org/abs/1508.06615>; ELMoForManyLangs
  <https://github.com/HIT-SCIR/ELMoForManyLangs>
