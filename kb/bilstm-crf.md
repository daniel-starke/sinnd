---
name: Bidirectional LSTM-CRF
aliases: [BI-LSTM-CRF, BiLSTM-CRF, Bi-LSTM-CRF, LSTM-CRF, linear-chain CRF tagger]
authors: [Zhiheng Huang, Wei Xu, Kai Yu]
organization: [Baidu Research]
published: 2015-08-09
field: language
fields: [sequence]
tags: [bilstm, crf, lstm, recurrent, sequence-labeling, tagging, ner, pos-tagging, chunking]
parameters:
  CoNLL 2003 NER, 300 hidden: 10.4M
sinnd: faithful
---

# Bidirectional LSTM-CRF

A bidirectional LSTM that emits a score per tag and time step, followed by a linear-chain
conditional random field that decodes the whole tag sequence at once. The recurrent network supplies
past and future context, the CRF layer supplies sentence-level tag consistency, and together they
were the first such combination on the standard NLP tagging benchmarks.

## Purpose and applications

Sequence tagging — part-of-speech tags, chunk tags, named entities — was dominated by linear
statistical models (HMMs, maximum-entropy Markov models and CRFs) that score the whole tag sequence,
and by convolutional taggers such as Collobert et al.'s Conv-CRF, which depend strongly on
pre-trained word embeddings. A per-position classifier over LSTM states loses the tag dependencies;
a CRF over hand-made features loses the learned representation.

The paper stacks the two: every word becomes an embedding, a forward and a backward LSTM read the
sentence, a linear layer gives a score per tag per position, and a position-independent transition
matrix scores tag pairs, so the most likely path is decoded with the Viterbi algorithm. It compares
LSTM, BI-LSTM, CRF, LSTM-CRF and BI-LSTM-CRF on Penn Treebank POS, CoNLL 2000 chunking and CoNLL
2003 named entity recognition, reports state-of-the-art or close results and shows that the
combination depends less on pre-trained embeddings than the convolutional tagger and less on
spelling and context features than a CRF. The structure became a common tagger for entities and
other labels of words.

## Key innovations

- **CRF over recurrent scores**: the LSTM's output is treated as the emission potential of a
  linear-chain CRF with one learned transition matrix, so decoding maximizes the sentence score of
  Eq. 5 instead of picking independent per-position maxima; the paper is the first to apply this
  combination to the NLP tagging benchmarks.
- **Robustness without embeddings or features**: with word features only, BI-LSTM-CRF keeps 96.11 %
  POS accuracy, 94.40 F1 chunking and 84.74 F1 NER, a loss of 1.44, 0.06 and 4.09 points, where the
  CRF baseline loses 3.22, 8.49 and 8.72.
- **Direct feature connections**: spelling and context features are connected directly to the output
  scores instead of being inputs of the LSTM, which speeds up training at very similar accuracy. All
  reported results use this form.

## Architecture

Reference variant: the CoNLL 2003 NER setting, 9 tags in BIO2 notation, 300 hidden units per
direction, SENNA word embeddings of 50 dimensions over a 130K vocabulary, plus spelling and context
features (401K for POS, 76K for chunking and 341K for NER).

| Stage | Operation | Output shape |
|---|---|---|
| Input | word ids and the ids of the spelling and context features of every word | `[N, T]`, `[N, T, F]` |
| Embedding | 50-dimensional SENNA vectors | `[N, T, 50]` |
| Encoder | forward LSTM and backward LSTM, 300 cells each | `[N, T, 300]` × 2 |
| Concat | both directions per step | `[N, T, 600]` |
| Scores | linear projection to the tag set plus the direct weights of the features | `[N, T, 9]` |
| CRF | transition scores between the tags, Viterbi path | `[N, T]` |

Each LSTM cell is the one of Graves and Schmidhuber (2005): input, forget and output gates and a
cell candidate, with peephole weights from the cell state to all three gates; the output gate reads
the new cell state. The CRF layer adds one position-independent transition matrix `A` and scores a
sentence path by the sum of emission scores and transitions (Eq. 5). The sum of Eq. 5 begins with
the transition into the first tag, so there is a start state; there is no transition out of the last
tag. Inference runs the Viterbi recursion `alpha_t[k] = f_t[k] + max_j (alpha_t-1[j] + A[j, k])` and
backtracks the arg-max choices.

## Features

- Any sentence length; a training batch holds sentences with at most 100 words in total.
- One model per tag set: 45 POS tags, 22 chunk tags, 9 NER tags in the reported experiments; tag
  constraints (such as BIO legality) are learned, not hard-coded.
- Word embeddings can be random or SENNA; random ones cost 0.12, 0.33 and 4.57 points on the three
  tasks. Gazetteer features add 1.27 F1 on NER.
- Not suited for streaming: the backward LSTM and the Viterbi path need the whole sentence.
- No weights and no code were released.

## Compute and data

- **Training data:** Penn Treebank POS (39,831 / 1,699 / 2,415 sentences, 45 tags), CoNLL 2000
  chunking (8,936 / — / 2,012, 22 tags), CoNLL 2003 NER (14,987 / 3,466 / 3,684, 9 tags); SENNA
  embeddings of 50 dimensions and a 130K vocabulary.
- **Training cost:** SGD with learning rate 0.1, fewer than 10 epochs and less than a few hours per
  task; the paper reports no hardware.
- **Results:** with SENNA embeddings, BI-LSTM-CRF reaches 97.55 % POS accuracy, 94.46 F1 on CoNLL
  2000 chunking and 88.83 F1 on CoNLL 2003 NER (90.10 with gazetteer features), against 97.29 /
  94.32 / 88.67 (89.59) for Conv-CRF; with random embeddings 97.43 / 94.13 / 84.26 against 96.37 /
  90.33 / 81.47. The NER result is below the best one of the time (90.90).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| LSTM, BI-LSTM | 2015 | the same paper without the CRF layer, tags from independent per-position softmax scores | — |
| LSTM-CRF | 2015 | the same paper with a single forward LSTM before the CRF | — |
| Character-level BiLSTM-CRF | 2016 | Lample et al. replace the spelling features with a character BiLSTM and add start and end tags | — |

## Lineage

- **Predecessors:** the linear-chain conditional random field of Lafferty, McCallum and Pereira
  (2001); [LSTM](lstm.md) and its bidirectional use by Graves and Schmidhuber (2005) and Graves,
  Mohamed and Hinton (2013); Collobert et al.'s Conv-CRF.
- **Successors:** Lample et al.'s character-aware BiLSTM-CRF; the entity tagger of [ELMo](elmo.md)
  also ends with a CRF layer.

## Strengths and weaknesses

### Strengths

- Sentence-level decoding removes the inconsistencies of independent per-position predictions, at
  the cost of one `tags × tags` matrix.
- Past and future context of every word.
- Loses little without pre-trained embeddings (compared with Conv-CRF) or without engineered
  features (compared with a CRF).
- Trains within hours.

### Weaknesses

- Still recurrent, so training and emission computation are sequential in the sentence length.
- A fixed tag set per model; the transition matrix only models first-order dependencies.
- The best reported numbers need the engineered spelling and context features and the gazetteer,
  which later models replace by a character BiLSTM or a pre-trained encoder.
- No released weights, so downstream users retrain or rely on third-party re-implementations.

## SiNND

```sinnd
import std.nn

layer PeepholeLSTM(x: [N, T, I]; hidden: int, reverse: bool = false) -> (states: [N, T, hidden]) {
    """The LSTM of section 2.1: diagonal weights let every gate see the memory cell of its unit."""
    param input_weight: [I, 4 * hidden]
    param recurrent_weight: [hidden, 4 * hidden]
    param bias: [4 * hidden]
    param peephole_i: [hidden]
    param peephole_f: [hidden]
    param peephole_o: [hidden]
    drive = x * input_weight .+ bias
    h = zeros([N, hidden])
    c = zeros([N, hidden])
    states = scan drive_t in drive, axis=1, reverse=reverse {
        (i, f, g, o) = Split(drive_t + h * recurrent_weight, (hidden, hidden, hidden, hidden), axis=1)
        i = sigmoid(i + c .* peephole_i)
        f = sigmoid(f + c .* peephole_f)
        c = f .* c + i .* tanh(g)
        o = sigmoid(o + c .* peephole_o)
        h = o .* tanh(c)
        yield h
    }
}

layer Viterbi(scores: [N, T, K]) -> (tags: [N, T], score: [N]) {
    """
    The CRF layer: finds the tags with the largest sum of network scores and transition scores
    (Eq. 5). `transition[i, j]` scores tag `j` after tag `i`; its last row is the start of the
    sentence.
    """
    param transition: [K + 1, K]
    never = full([N, 1], -inf)
    best = Concat(full([N, K], -inf), zeros([N, 1]), axis=1)
    previous = scan scores_t in scores, axis=1 {
        paths = Unsqueeze(best, axis=2) .+ transition
        best = Concat(Max(paths; axes=(1,)) + scores_t, never, axis=1)
        yield ArgMax(paths; axis=1)
    }
    score = Max(best; axes=(1,))
    tag = ArgMax(best; axis=1, keepdims=true)
    tags = scan previous_t in previous, axis=1, reverse=true {
        yield tag[:, 0]
        tag = GatherElements(previous_t, tag; axis=1)
    }
}

model BiLSTMCRF(@dtype(:int64) words: [N, T], @dtype(:int64) features: [N, T, F];
                vocab: int = 130000, embedding: int = 50, hidden: int = 300,
                feature_count: int = 341000, labels: int = 9)
    -> (tags: [N, T], score: [N]) {
    """
    The named entity tagger for CoNLL 2003 (Fig. 8). `features` lists the spelling and context
    features of every word, filled up with -1; they are connected directly to the tag scores.
    """
    param feature_weight: [feature_count, labels]
    x = Embedding(words; num=vocab, dim=embedding)
    h = Concat(PeepholeLSTM(x; hidden), PeepholeLSTM(x; hidden, reverse=true), axis=2)
    present = Unsqueeze(features, axis=3) .>= 0
    direct = Sum(Where(present, Gather(feature_weight, max(features, 0)), 0.0); axes=(2,))
    (tags, score) = Viterbi(Linear(h, out=labels) + direct)
}
```

- **Fidelity:** faithful: the tagger for CoNLL 2003 with the memory cell of section 2.1, the direct
  feature connections of Fig. 8, with which the paper measured its results, and the CRF of Eq. 5.
  10,418,699 parameters: word vectors 6,500,000, feature weights 3,069,000, LSTMs 844,200, output
  layer 5,409, transitions 90. The paper gives no counts. Its transition into the first tag is
  written as an additional row of the matrix. Left out: the extraction of the features and the
  training; `score` is the score of the best path, not its probability.
- **Std ops:** `zeros`, `Split`, `sigmoid`, `tanh`, `full`, `Concat`, `Unsqueeze`, `Max`, `ArgMax`,
  `GatherElements`, `Embedding`, `Sum`, `Where`, `Gather`, `max`, `Linear`.
- **Local layers:** `PeepholeLSTM` (the std op `LSTM` has no peephole weights) and `Viterbi`.
- **ONNX:** exports with `sinnd-onnx` (42 nodes, four of them `Scan`). With random weights and a
  small model the tags are the best of all possible paths, found by trying each one, for sentences
  of 1, 2 and 6 words; with 300 units, 9 tags and 25 words they equal those of a separate Viterbi
  search. The scores agree within 2e-6.

## References

- **Paper:** Zhiheng Huang, Wei Xu, Kai Yu, "Bidirectional LSTM-CRF Models for Sequence Tagging",
  arXiv preprint, 2015. <https://arxiv.org/abs/1508.01991>
- **Code:** none published with the paper.
- **Reference implementation:** Lample, Ballesteros, Subramanian, Kawakami and Dyer, "Neural
  Architectures for Named Entity Recognition", NAACL 2016, with a character-aware BiLSTM-CRF,
  <https://github.com/glample/tagger>; the reusable CRF layers of
  <https://github.com/kmkurn/pytorch-crf> add start and end transitions.
- **Further reading:** John Lafferty, Andrew McCallum, Fernando Pereira, "Conditional Random Fields:
  Probabilistic Models for Segmenting and Labeling Sequence Data", ICML 2001; Alex Graves, Jürgen
  Schmidhuber, "Framewise Phoneme Classification with Bidirectional LSTM and Other Neural Network
  Architectures", Neural Networks 2005; Ronan Collobert, Jason Weston, Léon Bottou, Michael Karlen,
  Koray Kavukcuoglu, Pavel Kuksa, "Natural Language Processing (Almost) from Scratch", JMLR 2011.
