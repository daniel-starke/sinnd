---
name: word2vec
aliases: [CBOW, Continuous Bag-of-Words, Skip-gram, SG, GoogleNews-vectors-negative300]
authors: [Tomas Mikolov, Kai Chen, Greg Corrado, Jeffrey Dean]
organization: [Google]
published: 2013-01-16
venue: ICLR 2013 Workshop
field: language/embedding
tags: [embedding, word-vectors, cbow, skip-gram, negative-sampling, log-linear, distributional-semantics]
parameters:
  GoogleNews-vectors-negative300 (released input matrix): 900M
  GoogleNews training (input and output matrices): 1.8B
license: Apache 2.0 (code)
sinnd: faithful
---

# word2vec

A family of log-linear models that learn one dense vector per word by predicting a word from its
context (continuous bag of words, CBOW) or the context from a word (skip-gram), trained on billions
of words without labels. Its released 300-dimensional Google News vectors showed that word vectors
are semantically linear (*king - man + woman* is close to *queen*) and made pre-trained embeddings a
standard part of NLP.

## Purpose and applications

Many NLP systems before 2013 treated words as atomic units, indices into a vocabulary without any
notion of similarity. LSA keeps linear regularities between words worse than neural vectors do, LDA
is expensive on large data, and neural language models, which learned better vectors, spent most of
their training time in the output layer and the hidden layer. word2vec removes the hidden layer,
keeps one projection matrix shared by all word positions, and replaces the full softmax by a
hierarchical one, so vectors can be learned from 1.6 billion words in less than a day, and the
released vectors came from about 100 billion words. The vectors serve as features or initialization
of classifiers and taggers (the input of [TextCNN](textcnn.md)), for word similarity and for
clustering, and the training was extended to characters (fastText), documents (doc2vec) and items of
a shop (item2vec). Contextual encoders ([ELMo](elmo.md), [BERT](bert.md)) replaced them where a word
needs its sentence.

## Key innovations

- **Remove the non-linear hidden layer**: the projection of the input becomes the representation and
  the model is log-linear, which cuts the cost per example from `N x D + N x D x H + H x V` to
  `N x D + D x log2(V)` (paper §2-3).
- **CBOW and skip-gram**: averaging the vectors of a symmetric context window, or predicting each
  word of the window from the center word; both use the same shared projection matrix for every
  position (paper §3).
- **Hierarchical softmax**: the vocabulary is a Huffman tree over unigram frequencies, so a word
  needs about `log2(unigram perplexity(V))` output evaluations instead of `V` (paper §2.1).
- **Negative sampling and frequent-word subsampling** (Mikolov et al. 2013, second paper): train
  against `k` noise words drawn from the unigram distribution raised to the power 3/4, and drop
  frequent words at random, which trains 2 to 10 times faster and improves the vectors of rare
  words.
- **Analogy test**: relations between words appear as vector offsets, measured on a new set of
  19,544 questions.

## Architecture

CBOW and skip-gram have no hidden layer. In CBOW the ids of the `C` context words address rows of the
input matrix `W` (`V x D`), the `C` vectors are averaged, and the mean is multiplied by the output
matrix `W'` (`D x V`); neither layer has a bias. The training criterion scores the correct center
word against the vocabulary. Skip-gram swaps the roles: the center word's vector is multiplied by
`W'` and scores every word of its window. After training only `W` is used: the vectors are scaled to
unit length, and a word is compared with all others by the dot product; an analogy "`a` is to `b` as
`c` is to ?" looks for the words closest to `b - a + c`. Reference variant: the released Google News
vectors, trained with CBOW, `V` = 3 million words and phrases, `D` = 300; the paper's best CBOW
reads four history and four future words.

| Stage | Operation | Output shape |
|---|---|---|
| Input | ids of the `C` context words | `[N, C]` |
| Embedding | row lookup in the shared input matrix `W` | `[N, C, 300]` |
| Projection | mean over the context positions | `[N, 300]` |
| Output | dot product with the output matrix `W'`, no bias | `[N, 3M]` |
| Training | hierarchical softmax or negative sampling on the scores | — |
| Analogy | cosine similarity of `b - a + c` with all rows of `W`, best 40 | `[N, 40]` |

## Features

- Input is a sequence of vocabulary ids; the result is the embedding matrix with one vector per
  word. The window is at most 5 (CBOW) or 10 (skip-gram) words per side in the authors' advice.
- No labels: trains on raw text; the vocabulary is cut by a minimum count (5 by default in the code)
  and the vectors are saved as a text or binary matrix.
- One fixed vector per word, so all senses of a word share it; the vectors add and subtract
  linearly, which serves analogy queries but also makes them context-blind.
- Cheap at inference (one row lookup); 300 floats per word, 3.6 GB for the 3M-word release.
- Released next to the Google News vectors: 1.4M vectors of Freebase entities (skip-gram, 1000
  dims). The training code is multithreaded C for the CPU.

## Compute and data

- **Training data:** an internal Google News corpus, 6 billion words with the 1M most frequent words
  as vocabulary in the paper's large-scale experiments, and about 100 billion words for the released
  vectors.
- **Training cost:** 300 dims, 783M words, 3 epochs on one CPU: about 1 day for CBOW and 3 days for
  skip-gram; one epoch over twice the data is comparable or better (paper Table 5). 1000 dims, 6B
  words on DistBelief with 50 to 100 replicas and Adagrad: 2 days on 140 cores for CBOW, 2.5 days on
  125 cores for skip-gram (Table 6).
- **Results:** analogy task (8,869 semantic and 10,675 syntactic questions), accuracy in %:
  skip-gram with 300 dims and 783M words 50.0 semantic, 55.9 syntactic, 53.3 total; CBOW, same
  setting: 15.5, 53.1, 36.1; one epoch skip-gram at 600 dims: 56.7, 54.5, 55.5; with 1000 dims and
  6B words skip-gram reaches 65.6 and CBOW 63.7 in total. The released vectors, cut to their 100,000
  most frequent words, answer 76.3% of the 17,887 questions whose words are among these (own run).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| CBOW | 2013 | Mean of the context vectors predicts the center word; best with 4 history and 4 future words | — |
| Skip-gram | 2013 | Center word predicts words in a window `C = 10`, with fewer samples from distant words | — |
| Hierarchical softmax | 2013 | Huffman tree over unigram frequencies; `log2(V)` outputs per word instead of `V` | — |
| Negative sampling | 2013 | Logistic loss against `k` noise words from `U^0.75`; `k` = 2-5 for large and 5-20 for small data | — |
| Frequent-word subsampling | 2013 | Words above a frequency threshold of `t = 1e-5` are dropped at random during training | — |
| Phrase vectors | 2013 | Frequent word pairs become single tokens, so phrases get their own vector | — |
| Paragraph vector (doc2vec) | 2014 | A vector per document joins the context of every prediction in it (averaged or concatenated) | — |
| GloVe | 2014 | Log-bilinear factorization of the word co-occurrence matrix instead of prediction | — |
| fastText | 2016 | Character n-grams of 3 to 6 characters hashed into 2M buckets, summed with the word vector | — |
| item2vec | 2016 | Skip-gram over baskets of items; the same objective on non-text sequences | — |

## Lineage

- **Predecessors:** neural probabilistic language model (Bengio et al. 2003), the log-bilinear model
  (Mnih and Hinton 2007) and its hierarchical version with diagonal weight matrices (2009).
- **Successors:** GloVe, fastText, doc2vec, contextual encoders ([ELMo](elmo.md), [BERT](bert.md))
  and sentence embeddings ([Sentence-BERT](sentence-bert.md)).

## Strengths and weaknesses

### Strengths

- Trains on billions of words without labels and without a hidden layer; a single matrix lookup at
  inference.
- Similarity, nearest neighbours and analogy arithmetic work on the vectors without fine-tuning
  (53.3% on the analogy set for skip-gram with 300 dims and 783M words).
- Portable: the released vectors load in gensim and in any framework with an embedding layer.

### Weaknesses

- One vector per word: no word sense and no context sensitivity, which contextual encoders
  ([ELMo](elmo.md), [BERT](bert.md)) fixed.
- No subword information, so rare and unseen words have no vector and morphology is lost; fastText
  adds character n-grams for that reason.
- A context window of a few words ignores order and long-range syntax, and training sees one window
  at a time instead of the global co-occurrence counts that GloVe is fitted to.
- More data or more dimensions alone give diminishing returns; both have to grow together (paper
  Table 2).

## SiNND

```sinnd
import std.nn

layer CBOW(@dtype(:int64) context: [N, C]; vocab: int, dim: int) -> (scores: [N, vocab]) {
    """Continuous bag of words: the mean of the context vectors scores every word (paper §3.1)."""
    projected = Mean(Embedding(context; num=vocab, dim), axes=(1,))
    scores = Linear(projected, out=vocab, use_bias=false)
}

layer SkipGram(@dtype(:int64) center: [N]; vocab: int, dim: int) -> (scores: [N, vocab]) {
    """The vector of one word scores every word of its context window (paper §3.2)."""
    scores = Linear(Embedding(center; num=vocab, dim), out=vocab, use_bias=false)
}

layer Analogy(@dtype(:int64) words: [N, 3]; vocab: int, dim: int, top: int) -> (similarity: [N, top], indices: [N, top]) {
    """`a` is to `b` as `c` is to ?: the words closest to `b - a + c` in cosine similarity."""
    param vectors: [vocab, dim]
    unit = L2Normalize(vectors)
    question = Gather(unit, words)
    query = L2Normalize(question[:, 1] - question[:, 0] + question[:, 2])
    given = Any(Unsqueeze(words, axis=2) .== arange(vocab), axes=(1,))
    (similarity, indices) = TopK(Where(given, -inf, query * unit'), k=top)
}

model Word2Vec(@dtype(:int64) context: [N, C]; vocab: int = 3000000, dim: int = 300) -> (scores: [N, vocab]) {
    """CBOW: the words around a position score the word in the middle (paper: C = 8, four per side)."""
    scores = CBOW(context; vocab, dim)
}

model Word2VecSkipGram(@dtype(:int64) center: [N]; vocab: int = 3000000, dim: int = 300) -> (scores: [N, vocab]) {
    """Skip-gram: the word in the middle scores the words around it."""
    scores = SkipGram(center; vocab, dim)
}

model Word2VecAnalogy(@dtype(:int64) words: [N, 3]; vocab: int = 3000000, dim: int = 300, top: int = 40) -> (similarity: [N, top], indices: [N, top]) {
    """Use of the trained input matrix: the released `word-analogy` tool, e.g. man, king, woman."""
    (similarity, indices) = Analogy(words; vocab, dim, top)
}
```

- **Fidelity:** faithful: both log-linear architectures of the paper at the size of the released
  vectors (3M words and phrases, 300 dims) with separate input and output matrices and no bias, and
  the use of the trained input matrix as in the released `word-analogy` tool (unit vectors, the
  three given words excluded, best 40). `Word2Vec` and `Word2VecSkipGram` have 1,800,000,000
  parameters, `Word2VecAnalogy` has the 900,000,000 of the release. The released tool drops
  non-positive similarities, the block returns them. Left out is the training: hierarchical softmax
  or negative sampling on the scores, SGD with a linearly decaying learning rate, the random window
  size, subsampling and phrase detection. The hierarchical softmax replaces the output matrix by one
  vector for each of the `V - 1` inner nodes of the tree.
- **Std ops:** `Mean`, `Embedding`, `Linear`, `L2Normalize`, `Gather`, `Any`, `Unsqueeze`, `arange`,
  `TopK`, `Where`.
- **Local layers:** `CBOW`, `SkipGram`, `Analogy`.
- **ONNX:** all three models export with `sinnd-onnx` (4, 2 and 40 nodes). With the first 100,000
  released Google News vectors the similarities agree with a NumPy transcription of the released
  tool within 5e-7 and its best 40 words are the same for 60 random questions; king - man + woman
  gives *queen* (0.7118), *monarch*, *princess*. The scores of CBOW (3 and 8 context words) and
  skip-gram agree with a transcription of `word2vec.c` within 8e-7 for the released input matrix and
  a random output matrix.

## References

- **Paper:** Tomas Mikolov, Kai Chen, Greg Corrado, Jeffrey Dean, "Efficient Estimation of Word
  Representations in Vector Space", ICLR 2013 Workshop. <https://arxiv.org/abs/1301.3781>
- **Paper:** Tomas Mikolov, Ilya Sutskever, Kai Chen, Greg Corrado, Jeffrey Dean, "Distributed
  Representations of Words and Phrases and their Compositionality", NIPS 2013 (negative sampling,
  subsampling, phrases). <https://arxiv.org/abs/1310.4546>
- **Code:** the official C implementation and the released vectors
  <https://code.google.com/archive/p/word2vec/>; git mirror <https://github.com/dav/word2vec>
- **Reference implementation:** gensim `Word2Vec`
  <https://radimrehurek.com/gensim/models/word2vec.html>
- **Further reading:** Yoon Kim, "Convolutional Neural Networks for Sentence Classification", 2014
  (names CBOW as the architecture of the released vectors) <https://arxiv.org/abs/1408.5882>; Quoc
  V. Le, Tomas Mikolov, "Distributed Representations of Sentences and Documents", 2014
  <https://arxiv.org/abs/1405.4053>; Jeffrey Pennington, Richard Socher, Christopher D. Manning,
  "GloVe: Global Vectors for Word Representation", EMNLP 2014 <https://aclanthology.org/D14-1162/>;
  Oren Barkan, Noam Koenigstein, "Item2Vec: Neural Item Embedding for Collaborative Filtering", 2016
  <https://arxiv.org/abs/1603.04259>; Piotr Bojanowski, Edouard Grave, Armand Joulin, Tomas Mikolov,
  "Enriching Word Vectors with Subword Information" (fastText), 2016
  <https://arxiv.org/abs/1607.04606>
