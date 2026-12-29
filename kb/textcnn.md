---
name: TextCNN
aliases: [CNN for sentence classification, Kim CNN, CNN-rand, CNN-static, CNN-non-static, CNN-multichannel]
authors: [Yoon Kim]
organization: [New York University]
published: 2014-08-25
venue: EMNLP 2014
field: language
tags: [cnn, 1d-convolution, sentence-classification, text-classification, word-embeddings, max-over-time-pooling, sentiment-analysis]
parameters:
  CNN (MR, |V| = 18,765, 300 dims): 5.99M
sinnd: faithful
---

# TextCNN

A single layer of one-dimensional convolutions over pre-trained word vectors, followed by
max-over-time pooling and a softmax classifier. With almost no tuning it improved on the state of
the art in 4 of 7 sentence classification tasks, and its random, static and fine-tuned variants
showed how much of the work the pre-trained vectors do.

## Purpose and applications

Sentence classification (sentiment, subjectivity, question type, opinion polarity) was the field of
bag-of-n-grams classifiers such as NBSVM, of recursive networks that need a parse tree and of
convolutional networks with complex pooling. TextCNN uses the vectors of [word2vec](word2vec.md)
directly: a convolution over word windows picks out phrases, and max-over-time pooling keeps the
strongest response per filter, so a sentence of any length becomes a fixed-size vector. It became a
common baseline for text classification: later work studied its hyper-parameters (Zhang and Wallace
2015) and deepened it (DPCNN).

## Key innovations

- **Pre-trained vectors as the whole input**: the reference models differ only in whether the
  embedding is fixed (CNN-static), fine-tuned (CNN-non-static) or random (CNN-rand); the static
  model alone is competitive, which is the paper's main empirical finding (paper §3.3, §4).
- **Multichannel embeddings**: the same sentence is embedded twice, once with a frozen and once with
  a trainable matrix, and each filter is applied to both channels with the results summed, so one
  copy is fine-tuned while the other keeps the word2vec values; the results are mixed (paper §2,
  §4.1).
- **Several filter widths in parallel**: windows of 3, 4 and 5 words with 100 feature maps each,
  concatenated after pooling, so the penultimate layer holds phrase features of different lengths;
  the paper attributes its gain over the Max-TDNN of Kalchbrenner et al. to this capacity (paper
  §4.3).

## Architecture

The tokens address rows of the embedding matrix `W`, one per word and a zero row for the padding
(`(V + 1) x 300`). Its `[N, L, 300]` output is transposed to `[N, 300, L]` so that the embedding
dimensions are channels and the sentence is the spatial axis. Three independent convolutions with
kernel widths 3, 4 and 5 and 100 filters each produce `[N, 100, L - h + 1]`, a ReLU is applied, and
max-over-time pooling reduces each map to its maximum, giving `[N, 100]` per width. The three
vectors are concatenated to `[N, 300]`, passed through dropout (`p = 0.5`) and a fully connected
layer, and normalized by a softmax. Reference variant: CNN-non-static on MR, `|V|` = 18,765,
300-dimensional word2vec input, sentences padded to 56 words and with 4 zero vectors on each side
(`L` = 64).

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids of one padded sentence | `[N, L]` |
| Embedding | row lookup in `W`, transposed to channels | `[N, 300, L]` |
| Convolution | 3, 4 and 5-wide filters, 100 maps each, ReLU | `[N, 100, L - h + 1]` |
| Pooling | max over time, one value per map | `[N, 100]` |
| Concatenation | the three pooled vectors | `[N, 300]` |
| Dropout | `p = 0.5` on the penultimate layer | `[N, 300]` |
| Classifier | fully connected, softmax | `[N, C]` |

## Features

- Input is a token sequence of any length from 5 (the widest filter) up; max-over-time pooling makes
  the output size independent of `L`.
- A 300-dimensional word2vec embedding is the reference input; whether the matrix is frozen or
  fine-tuned is a training-time choice, not a graph change.
- Small (5.99M parameters for MR, 5.63M of them the embedding) and cheap at inference: three
  convolutions and a linear layer per sentence.
- One hyper-parameter set works across all seven datasets of the paper; no dataset-specific tuning
  beyond early stopping.
- No trained models are released; the official code trains on MR from the released word2vec vectors.

## Compute and data

- **Training data:** MR (10,662 sentences), SST-1 (11,855), SST-2 (9,613), Subj (10,000), TREC
  (5,952), CR (3,775) and MPQA (10,606); the sentence lengths average 3 to 23 tokens and the
  vocabularies have 5,340 to 21,323 words (paper Table 1).
- **Training cost:** 25 epochs per fold with Adadelta and mini-batches of 50; an epoch on MR takes
  220 s on the CPU and 16 s on the GPU of the authors (official code).
- **Results:** sentiment and question classification accuracy: MR 81.5 (CNN-non-static), SST-1 48.0,
  SST-2 87.2, Subj 93.4, TREC 93.6, CR 84.3, MPQA 89.5; the static variant reaches 81.0, 45.5, 86.8,
  93.0, 92.8, 84.7, 89.6 and the random one 76.1, 45.0, 82.7, 89.6, 91.2, 79.8, 83.4 (paper Table
  2).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| CNN-rand | 2014 | All word vectors randomly initialized and trained; no pre-training | — |
| CNN-static | 2014 | word2vec vectors kept fixed, only the other parameters learned | — |
| CNN-non-static | 2014 | word2vec vectors fine-tuned per task | — |
| CNN-multichannel | 2014 | Two embedding channels, filters applied to both and summed; gradients through one | — |
| DCNN | 2014 | Stacked wide convolutions with dynamic k-max pooling instead of one maximum per map | — |
| CharCNN | 2015 | One-hot characters instead of words, 6 convolutional and 3 fully connected layers | — |
| VDCNN | 2016 | Character embeddings and up to 29 convolutional layers with 3-wide filters | — |
| DPCNN | 2017 | Residual blocks of 3-wide convolutions with 250 maps, halving the length before each, on region embeddings | — |
| Contextual encoders | 2018 | [ELMo](elmo.md), [BERT](bert.md) replace the static embedding and the single conv layer | — |

## Lineage

- **Predecessors:** [word2vec](word2vec.md) (the 300-dimensional Google News vectors), the CNN
  sentence model of Collobert et al. (2011) and its max-over-time pooling, the convolutional
  sentence model of Kalchbrenner et al. (2014).
- **Successors:** deep and character-level text CNNs (CharCNN, VDCNN, DPCNN); contextual encoders
  ([ELMo](elmo.md), [BERT](bert.md)) took over the task.

## Strengths and weaknesses

### Strengths

- Fast to train, three convolutions at inference, and no parse tree needed; max-over-time pooling
  absorbs variable sentence length.
- Better than the deep and parse-based sentence models of its time on 4 of 7 tasks; the static
  variant alone is competitive.
- Filters are interpretable `n`-gram detectors: the maximum of a map points at the phrase that
  fired.
- Well matched to ONNX and mobile runtimes: one `Gather`, three `Conv`s, three reductions.

### Weaknesses

- Word order beyond the window (3 to 5 tokens) is lost by max-over-time pooling; long-range
  dependencies and negation scope are invisible.
- One vector per word: no word sense, no subword information, and rare or unseen words need an
  unknown-vector or character model.
- The word embedding holds 94% of the parameters.
- Results vary between runs and depend on the filter widths, the number of maps and the word vectors
  (Zhang and Wallace 2015).
- Superseded on accuracy by contextual encoders ([BERT](bert.md) and successors), which cost far
  more compute per sentence.

## SiNND

```sinnd
import std.nn

layer TextCNNWindow(words: [N, L, D]; filters: int, width: int) -> (pooled: [N, filters]) {
    """One filter width: convolve over word windows, ReLU, then max-over-time pooling (paper §2)."""
    maps = ReLU(Conv(words'; out=filters, kernel=(width,)))
    pooled = Max(maps, axes=(2,))
}

model TextCNN(@dtype(:int64) tokens: [N, L]; vocab: int = 18765, dim: int = 300,
              filters: int = 100, widths: (int...) = (3, 4, 5), classes: int = 2, p: float = 0.5) -> (prob: [N, classes]) {
    """CNN-non-static: windows of 3, 4 and 5 words with 100 feature maps each, dropout, softmax."""
    words = Embedding(tokens; num=vocab + 1, dim)  # row 0 is the padding, a zero vector
    pooled = for width in widths {
        yield TextCNNWindow(words; filters, width)
    }
    prob = Softmax(Linear(Dropout(Concat(pooled...; axis=1); p), out=classes))
}
```

- **Fidelity:** faithful: CNN-non-static of the paper on MR with the padding of the official code;
  5,990,702 parameters (embedding 5,629,800 of which the 300 of the padding row stay zero,
  convolutions 360,300, classifier 602). The random and static variants are the same graph with
  another initialization or a frozen embedding. The multichannel variant adds the responses of the
  same filters on a second embedding, which equals one convolution over the sum of both embeddings.
  Training is left out: Adadelta, an l2 constraint of 3 on the classifier weights, 10-fold
  cross-validation and early stopping on 10% of the training data.
- **Std ops:** `ReLU`, `Conv`, `Max`, `Embedding`, `Softmax`, `Linear`, `Dropout`, `Concat`.
- **Local layers:** `TextCNNWindow`.
- **ONNX:** exports with `sinnd-onnx` (20 nodes). No trained model is released; with random weights
  the probabilities agree with a PyTorch transcription of the official Theano code (one-channel
  images, flipped filters, pooling over the whole map) within 5e-7 for padded sentences of 1, 20 and
  56 words, also with four other filter widths and 6 classes.

## References

- **Paper:** Yoon Kim, "Convolutional Neural Networks for Sentence Classification", EMNLP 2014.
  <https://arxiv.org/abs/1408.5882>
- **Code:** <https://github.com/yoonkim/CNN_sentence> (Theano, MR dataset)
- **Reference implementation:** Denny Britz, TensorFlow
  <https://github.com/dennybritz/cnn-text-classification-tf>; HarvardNLP, Torch
  <https://github.com/harvardnlp/sent-conv-torch>
- **Further reading:** Ye Zhang, Byron Wallace, "A Sensitivity Analysis of (and Practitioners' Guide
  to) Convolutional Neural Networks for Sentence Classification", 2015
  <https://arxiv.org/abs/1510.03820>; Nal Kalchbrenner, Edward Grefenstette, Phil Blunsom, "A
  Convolutional Neural Network for Modelling Sentences" (DCNN), 2014
  <https://arxiv.org/abs/1404.2188>; Xiang Zhang, Junbo Zhao, Yann LeCun, "Character-level
  Convolutional Networks for Text Classification", 2015 <https://arxiv.org/abs/1509.01626>; Alexis
  Conneau, Holger Schwenk, Loïc Barrault, Yann Lecun, "Very Deep Convolutional Networks for Text
  Classification", 2016 <https://arxiv.org/abs/1606.01781>; Rie Johnson, Tong Zhang, "Deep Pyramid
  Convolutional Neural Networks for Text Categorization", ACL 2017
  <https://aclanthology.org/P17-1052/>
