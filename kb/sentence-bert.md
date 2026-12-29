---
name: Sentence-BERT
aliases: [SBERT, Sentence Transformers]
authors: [Nils Reimers, Iryna Gurevych]
organization: [Ubiquitous Knowledge Processing Lab, Technische Universität Darmstadt]
published: 2019-08-27
venue: EMNLP-IJCNLP 2019
field: language/embedding
fields: [language]
tags: [transformer, sentence-embeddings, siamese, metric-learning, triplet-loss, mean-pooling, cosine-similarity, retrieval, natural-language-inference, bi-encoder]
parameters:
  SBERT-NLI-base: 108.9M
  SBERT-NLI-large: 334.1M
license: Apache-2.0
sinnd: faithful
---

# Sentence-BERT

Sentence-BERT fine-tunes [BERT](bert.md) on pairs of sentences so that the mean of its output
vectors is a useful embedding of a sentence: similar sentences get vectors with a high cosine
similarity. Finding the most similar pair among 10,000 sentences takes about 5 seconds instead of
the 65 hours that comparing all pairs with BERT needs.

## Purpose and applications

BERT compares two sentences by reading them together, which is accurate but needs one pass per pair:
about 50 million passes for the most similar pair among 10,000 sentences. Its output vectors for
single sentences are poor embeddings without further training; on the similarity benchmarks they are
worse than averaged GloVe vectors (Table 1). Sentence-BERT computes one vector per sentence, once,
and compares only the vectors. This makes semantic search, clustering and the detection of
duplicates in large collections practical. The library `sentence-transformers`, which grew out of
the paper's code, contains many later models of the same design.

## Key innovations

- **Siamese fine-tuning of BERT**: both sentences go through the same network, and the loss acts on
  their two embeddings. One epoch on natural language inference data is enough (§3.1).
- **Three objectives** (§3): a softmax classifier over `(u, v, |u - v|)` for labeled pairs, the
  squared error of the cosine similarity for similarity scores, and a triplet loss with Euclidean
  distance and a margin of 1. The difference `|u - v|` is the most important part of the classifier
  input.
- **Mean pooling**: the embedding is the mean of the output vectors. For the classification
  objective the maximum and the vector of `[CLS]` are almost as good (79.07 and 79.80 against
  80.78), for the regression objective the maximum is much worse (69.92 against 87.44, Table 6).

## Architecture

Every sentence is tokenized on its own, with `[CLS]` before and `[SEP]` after it, and read by BERT.
The output vectors of its tokens, including these two, are averaged; padding does not count. The
result is the embedding, for which the pooler of BERT is not needed. Two sentences are compared by
the cosine similarity of their embeddings; negative Manhattan and Euclidean distances work about as
well (§4).

For training on inference data (entailment, contradiction, neutral) the embeddings `u` and `v` of
premise and hypothesis are concatenated with `|u - v|` and classified by one linear layer with
softmax. This layer is dropped afterwards. Reference variant: SBERT-NLI-base, released as
`bert-base-nli-mean-tokens`.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids and padding masks of `N` and `M` sentences | `[N, T]`, `[M, U]` |
| Encoder | BERT-Base, 12 layers | `[N, T, 768]`, `[M, U, 768]` |
| Pooling | mean over the tokens of each sentence | `[N, 768]`, `[M, 768]` |
| Similarity | cosine similarity of all pairs | `[N, M]` |
| Classifier (training) | `(u, v, abs(u - v))`, linear, softmax; `N = M` | `[N, 3]` |

## Features

- One vector of 768 values per sentence, which can be computed in advance and searched with an index
  for nearest neighbors.
- The released model of the paper reads at most 128 tokens. Its authors now advise against it, since
  later models of the library give better embeddings.
- Fast: 2,042 sentences per second on a V100 with batches of similar length (Table 7).
- Can be fine-tuned with the objective that fits the data: labels, scores or triplets.
- Works with any encoder; the library offers models for many languages and tasks.

## Compute and data

- **Training data:** SNLI (570,000 sentence pairs) and MultiNLI (430,000 pairs); for some models
  also the STS benchmark, and about 1.8 million triplets from sections of Wikipedia articles.
- **Training cost:** one epoch with batches of 16, Adam with learning rate 2 · 10^-5 and a linear
  warm-up over 10% of the data; less than 20 minutes of fine-tuning are enough for good embeddings
  according to the paper (§1, §3.1).
- **Results:** Spearman correlation with human similarity scores (times 100), average of seven data
  sets without training on them: 74.89 (base) and 76.55 (large), 76.68 for RoBERTa-large, against
  54.81 for averaged BERT vectors, 61.32 for averaged GloVe vectors, 65.01 for InferSent and 71.22
  for the Universal Sentence Encoder (Table 1). On the STS benchmark with training on it 85.35
  (base) and 86.10 (large), against 88.33 and 88.77 for BERT on sentence pairs (Table 2).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| SBERT-NLI-large | 2019 | BERT-Large with embeddings of 1024 values | — |
| SRoBERTa | 2019 | RoBERTa instead of BERT; no significant improvement | — |
| Multilingual distillation | 2020 | A model for more languages learns to give a translation the vector of the English sentence (Reimers and Gurevych) | — |
| LaBSE | 2020 | Dual encoder for 109 languages, trained on translation pairs | — |
| SimCSE | 2021 | Contrastive learning; without labels the same sentence with another dropout mask is the positive example | — |
| all-MiniLM-L6-v2, all-mpnet-base-v2 | 2021 | Contrastive training on more than a billion pairs; 6 layers with embeddings of 384 values (22.7M parameters), and MPNet with 768 | — |
| E5 | 2022 | Contrastive pre-training on text pairs from the web, with the prefixes "query:" and "passage:" | — |
| GTE | 2023 | Contrastive training in several stages on a large mixture of data sets; 110M parameters in the base size | — |
| BGE | 2023 | Embedding models of the C-Pack release for Chinese and English | — |
| ColBERT | 2020 | Keeps a vector for every token and compares them pairwise | [ColBERT](colbert.md) |

## Lineage

- **Predecessors:** [BERT](bert.md) and RoBERTa (the encoder),
  [Siamese networks](siamese-network.md), the triplet loss of [FaceNet](facenet.md), InferSent
  (sentence embeddings from natural language inference), the Universal Sentence Encoder,
  [word2vec](word2vec.md) and GloVe averages as baselines.
- **Successors:** SimCSE, E5, GTE, BGE and the other models of the library; [ColBERT](colbert.md) as
  the design with one vector per token.

## Strengths and weaknesses

### Strengths

- Cost grows with the number of sentences instead of the number of pairs.
- Clearly better than averaged word vectors, plain BERT vectors and earlier sentence encoders on the
  similarity benchmarks.
- Little training: one epoch, one additional layer.
- Simple use: a vector per sentence and a dot product.

### Weaknesses

- Less accurate than BERT on sentence pairs, by about 3 points of the Spearman correlation on the
  STS benchmark and by 6 to 7 on arguments about topics that are not in the training data.
- One vector has to hold everything that could matter for later comparisons.
- The notion of similarity depends on the task: for similar arguments the paper trains the model
  anew on such pairs, and general sentence encoders like InferSent do poorly there (Table 3).
- Text beyond the trained length is cut off, 128 tokens for the released model.

## SiNND

```sinnd
import std.nn

layer EncoderLayer(x: [N, T, D], bias: [N, 1, T, T]; heads: int, hidden: int) -> (y: [N, T, D]) {
    """The block of BERT: self-attention and a feed-forward network, normalized after each residual."""
    x = LayerNorm(x + MultiHeadAttention(x; mask=bias, heads), eps=1e-12)
    y = LayerNorm(x + MLP(x; hidden), eps=1e-12)
}

layer SentenceEncoder(@dtype(:int64) ids: [N, T], @dtype(:int64) mask: [N, T]; vocab: int, dim: int,
                      layers: int, heads: int, hidden: int, positions: int) -> (y: [N, dim]) {
    """
    BERT followed by the mean of its output vectors over the tokens of the sentence (paper §3);
    tokens with `mask` 0 are padding. A single sentence has segment 0.
    """
    x = Embedding(ids; num=vocab, dim) .+ Embedding(arange(T); num=positions, dim) .+ Embedding(zeros_like(ids); num=2, dim)
    x = LayerNorm(x; eps=1e-12)
    bias = Expand(Where(Unsqueeze(Unsqueeze(mask, axis=1), axis=1) .== 0, -inf, 0.0), [N, 1, T, T])
    for i in 0:layers {
        x = EncoderLayer(x, bias; heads, hidden)
    }
    weight = Where(Unsqueeze(mask, axis=2) .== 0, 0.0, 1.0)
    y = Sum(x .* weight; axes=(1,)) ./ Sum(weight; axes=(1,))
}

model SentenceBERT(@dtype(:int64) a: [N, T], @dtype(:int64) a_mask: [N, T], @dtype(:int64) b: [M, U],
                   @dtype(:int64) b_mask: [M, U]; vocab: int = 30522, dim: int = 768,
                   layers: int = 12, heads: int = 12, hidden: int = 3072, positions: int = 512)
    -> (u: [N, dim], v: [M, dim], similarity: [N, M]) {
    """
    SBERT-NLI-base in use (paper, Figure 2): the same encoder embeds the sentences `a` and `b`,
    and `similarity` is the cosine similarity of every `a` with every `b`.
    """
    let encoder = SentenceEncoder(; vocab, dim, layers, heads, hidden, positions)
    u = encoder(a, a_mask)
    v = encoder(b, b_mask)
    similarity = L2Normalize(u) * L2Normalize(v)'
}

model SentenceBERTClassifier(@dtype(:int64) a: [N, T], @dtype(:int64) a_mask: [N, T],
                             @dtype(:int64) b: [N, U], @dtype(:int64) b_mask: [N, U];
                             vocab: int = 30522, dim: int = 768, layers: int = 12,
                             heads: int = 12, hidden: int = 3072, positions: int = 512,
                             classes: int = 3) -> (prob: [N, classes]) {
    """
    The network that is trained on sentence pairs of natural language inference (paper, Figure 1):
    a softmax classifier over the two embeddings and their absolute difference.
    """
    let encoder = SentenceEncoder(; vocab, dim, layers, heads, hidden, positions)
    u = encoder(a, a_mask)
    v = encoder(b, b_mask)
    prob = Softmax(Linear(Concat(u, v, abs(u - v); axis=1); out=classes))
}
```

- **Fidelity:** faithful: SBERT-NLI-base with 108,891,648 parameters, those of BERT-Base without the
  pooler, whose 590,592 values the released file also stores. `SentenceBERTClassifier` adds the
  6,915 of the classifier (108,898,563); it has a bias as in the official code, which the formula of
  the paper leaves out. `layers=24, dim=1024, heads=16, hidden=4096` gives SBERT-NLI-large. The
  embeddings `u` and `v` are not normalized, as in the released model. Left out: the regression and
  triplet losses, dropout and the tokenizer.
- **Std ops:** `LayerNorm`, `MultiHeadAttention`, `MLP`, `Embedding`, `arange`, `zeros_like`,
  `Expand`, `Where`, `Unsqueeze`, `Sum`, `L2Normalize`, `Softmax`, `Linear`, `Concat`, `abs`.
- **Local layers:** `EncoderLayer`, `SentenceEncoder`. The `let` instance `encoder` gives both sides
  the same weights.
- **ONNX:** both models export with `sinnd-onnx` (504 and 495 nodes). With the released weights the
  embeddings agree with `transformers` and a masked mean within 2e-6 for five sentences of different
  length: *"The weather is cold today."* has a similarity of 0.91 to *"It is freezing outside."* and
  of 0.08 to *"A woman is cutting vegetables in the kitchen."* The classifier agrees within 4e-7
  with random weights for its last layer.

## References

- **Paper:** Nils Reimers, Iryna Gurevych, "Sentence-BERT: Sentence Embeddings using Siamese
  BERT-Networks", EMNLP 2019. <https://arxiv.org/abs/1908.10084>
- **Code:** <https://github.com/UKPLab/sentence-transformers>
- **Reference implementation:** `BertModel` in Hugging Face `transformers` with the released weights
  and mean pooling <https://huggingface.co/sentence-transformers/bert-base-nli-mean-tokens>
- **Further reading:** Alexis Conneau et al., "Supervised Learning of Universal Sentence
  Representations from Natural Language Inference Data" (InferSent), 2017
  <https://arxiv.org/abs/1705.02364>; Daniel Cer et al., "Universal Sentence Encoder", 2018
  <https://arxiv.org/abs/1803.11175>; Nils Reimers, Iryna Gurevych, "Making Monolingual Sentence
  Embeddings Multilingual using Knowledge Distillation", 2020 <https://arxiv.org/abs/2004.09813>;
  Fangxiaoyu Feng et al., "Language-agnostic BERT Sentence Embedding" (LaBSE), 2020
  <https://arxiv.org/abs/2007.01852>; Tianyu Gao, Xingcheng Yao, Danqi Chen, "SimCSE: Simple
  Contrastive Learning of Sentence Embeddings", 2021 <https://arxiv.org/abs/2104.08821>; Liang Wang
  et al., "Text Embeddings by Weakly-Supervised Contrastive Pre-training" (E5), 2022
  <https://arxiv.org/abs/2212.03533>; Zehan Li et al., "Towards General Text Embeddings with
  Multi-stage Contrastive Learning" (GTE), 2023 <https://arxiv.org/abs/2308.03281>; Shitao Xiao et
  al., "C-Pack: Packed Resources For General Chinese Embeddings" (BGE), 2023
  <https://arxiv.org/abs/2309.07597>
