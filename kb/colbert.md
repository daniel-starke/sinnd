---
name: ColBERT
aliases: [Contextualized Late Interaction over BERT]
authors: [Omar Khattab, Matei Zaharia]
organization: [Stanford University]
published: 2020-04-27
venue: SIGIR 2020
field: language/embedding
fields: [language]
tags: [transformer, late-interaction, maxsim, retrieval, passage-search, reranking, bi-encoder]
parameters:
  ColBERT (BERT-Base): 109.0M
  ColBERT (BERT-Large): 334.2M
compute:
  ColBERT (BERT-Base): 7 GFLOPs @ re-ranking of 1000 passages with stored embeddings
license: MIT
sinnd: faithful
---

# ColBERT

A retrieval model that represents a text by one vector per token instead of a single one. The score
of a passage is the sum, over the tokens of the query, of the highest similarity to any token of the
passage. The vectors of the passages are computed in advance, so ranking is almost as good as with
[BERT](bert.md) on every query-passage pair and more than 170 times faster.

## Purpose and applications

Ranking models based on BERT read the query and a passage together. This is accurate, but re-ranking
1000 passages takes 1000 passes, 10.7 seconds on a V100. Models with one vector per text, such as
[Sentence-BERT](sentence-bert.md), can compute the passages in advance but lose the comparison of
single words. ColBERT encodes query and passage separately and compares all their token vectors at
the end, which the paper calls *late interaction*. It serves in two ways: to re-rank the results of
a keyword search such as BM25, and to search a whole collection with an index over the token
vectors.

## Key innovations

- **Late interaction with MaxSim** (§3.1, Eq. 3): every query vector finds its most similar passage
  vector, and these maxima are added up. The operation is cheap and has no parameters, and the
  maximum lets an index skip passages that cannot score high.
- **Query augmentation** (§3.2): a query is filled up with `[MASK]` tokens to 32 tokens. BERT gives
  them vectors that depend on the query, which act like additional or re-weighted search words.
  Without them the quality drops noticeably (Figure 5).
- **Search in the whole collection** (§3.6): an index for nearest neighbors finds passages for every
  query vector, and only these candidates are scored completely.

## Architecture

Query and passage go through the same BERT; a marker after `[CLS]` tells them apart, `[Q]` for
queries and `[D]` for documents, for which the code uses two unused entries of the vocabulary. A
linear layer without bias maps every output vector to 128 values, and the result is scaled to length
1, so a dot product is a cosine similarity. A query always has 32 tokens, the last of them `[MASK]`;
in the official code nothing attends to these, but their vectors count in the score. From a passage
the vectors of punctuation marks are dropped, which saves space. The score adds up the maxima of the
similarity matrix over the passage. Reference variant: the model with BERT-Base for MS MARCO.

| Stage | Operation | Output shape |
|---|---|---|
| Input | `N` queries of 32 tokens, `K` passages | `[N, 32]`, `[K, T]` |
| Encoder | BERT-Base, 12 layers, same weights for both | `[N, 32, 768]`, `[K, T, 768]` |
| Projection | linear, normalized to length 1 | `[N, 32, 128]`, `[K, T, 128]` |
| Similarity | dot products of all token vectors | `[N, K, 32, T]` |
| MaxSim | maximum over the tokens of the passage without punctuation and padding, sum over the query | `[N, K]` |

## Features

- Passages are encoded once; for a query only one pass of BERT over 32 tokens is needed.
- The vectors can be smaller: 24 values of 2 bytes instead of 128 values of 4 bytes need 27 GiB
  instead of 286 GiB for the 8.8 million passages of MS MARCO and lose one point of MRR@10 (Table
  4).
- Encoding that collection takes about 3 hours with four GPUs.
- The maxima show which words of the passage match which words of the query.
- Released weights: `colbertv2.0`, trained by the method of ColBERTv2, with the same architecture.
  It was trained with passages of up to 180 tokens.

## Compute and data

- **Training data:** triples of a query, a relevant and an irrelevant passage: MS MARCO Ranking (8.8
  million passages, 1 million queries) and TREC CAR (about 29 million passages of Wikipedia and 3
  million queries made from headings).
- **Training cost:** 200,000 steps with batches of 32 and learning rate 3 · 10^-6 for MS MARCO,
  starting from BERT-Base; 125,000 steps for TREC CAR, starting from a BERT-Large that was
  pre-trained without the test articles. The loss is the cross-entropy between the scores of the two
  passages.
- **Results:** re-ranking the best 1000 passages of BM25 on MS MARCO (dev): MRR@10 34.9 in 61 ms,
  against 36.0 for BERT-Base trained in the same way and 36.5 for BERT-Large, which take 10,700 and
  32,900 ms (Table 1). Search in the whole collection: MRR@10 36.0 and recall@1000 96.8 in 458 ms,
  against 18.7 and 85.7 for BM25 (Table 2). TREC CAR: MAP 31.3, against 31.0 for BERT-Base and 33.5
  for BERT-Large.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| ColBERT with squared distance | 2020 | Negative squared L2 distance instead of the cosine similarity, faster in the index of the paper | — |
| ColBERTv2 | 2021 | Trained with scores of a cross-encoder and harder negatives; stores each vector as its nearest centroid and a residual of 1 or 2 bits per value, 6 to 10 times less space | — |
| ColBERT-X | 2022 | XLM-RoBERTa as encoder, for queries and passages in different languages | — |
| PLAID | 2022 | Search engine for ColBERTv2 that first compares only centroids; up to 7 times faster on a GPU and 45 times on a CPU | — |
| ColPali | 2024 | Late interaction between a query and the image of a document page, encoded by a vision-language model | — |
| Sentence-BERT | 2019 | One vector per text | [Sentence-BERT](sentence-bert.md) |

## Lineage

- **Predecessors:** [BERT](bert.md), its use for re-ranking (Nogueira and Cho 2019), models with one
  vector per text ([Siamese networks](siamese-network.md), [Sentence-BERT](sentence-bert.md)),
  neural ranking models over a matrix of word similarities (KNRM, ConvKNRM).
- **Successors:** ColBERTv2, PLAID, ColBERT-X, ColPali.

## Strengths and weaknesses

### Strengths

- Close to the ranking quality of BERT on pairs, with 170 times less latency and 13,900 times fewer
  FLOPs per query.
- Better than a single vector: in the ablation a model that compares only one vector per text scores
  clearly lower, although this vector has 4096 values (§4.4).
- Works for re-ranking and as the only search stage, which also finds passages that BM25 misses.
- Matching stays visible word by word.

### Weaknesses

- One vector per token makes a large index, 154 GiB for the search of the paper; ColBERTv2 reduces
  it.
- Needs an index and a search engine made for many vectors per text.
- Queries are cut at 32 tokens.
- With 458 ms the search of the paper is slower than BM25 with 62 ms.
- BERT-Large on pairs is still more accurate.

## SiNND

```sinnd
import std.nn

layer EncoderLayer(x: [N, T, D], bias: [N, 1, T, T]; heads: int, hidden: int) -> (y: [N, T, D]) {
    """The block of BERT: self-attention and a feed-forward network, normalized after each residual."""
    x = LayerNorm(x + MultiHeadAttention(x; mask=bias, heads), eps=1e-12)
    y = LayerNorm(x + MLP(x; hidden), eps=1e-12)
}

layer TokenEncoder(@dtype(:int64) ids: [N, T], hidden_tokens: [N, T]; vocab: int, dim: int,
                   layers: int, heads: int, hidden: int, positions: int, out: int)
    -> (y: [N, T, out]) {
    """
    BERT and a linear layer to `out` dimensions for every token, normalized to length 1 (paper
    §3.2). Nothing attends to the `hidden_tokens`, but they get vectors like all others.
    """
    x = Embedding(ids; num=vocab, dim) .+ Embedding(arange(T); num=positions, dim) .+ Embedding(zeros_like(ids); num=2, dim)
    x = LayerNorm(x; eps=1e-12)
    bias = Expand(Where(Unsqueeze(Unsqueeze(hidden_tokens, axis=1), axis=1), -inf, 0.0), [N, 1, T, T])
    for i in 0:layers {
        x = EncoderLayer(x, bias; heads, hidden)
    }
    y = L2Normalize(Linear(x; out, use_bias=false))
}

layer MaxSim(q: [N, S, D], d: [K, T, D], skip: [K, T]) -> (scores: [N, K]) {
    """
    Late interaction (Eq. 3): the similarity of every query token to its most similar token of the
    document, summed over the query. Document tokens marked by `skip` do not count.
    """
    pairs = Rearrange(q, [N, S, D], [(N, S), D]) * Rearrange(d, [K, T, D], [(K, T), D])'
    similarity = Rearrange(pairs, [(N, S), (K, T)], [N, K, S, T])
    best = Max(Where(Unsqueeze(skip, axis=1), -inf, similarity); axes=(3,))
    scores = Sum(best; axes=(2,))
}

model ColBERT(@dtype(:int64) queries: [N, S], @dtype(:int64) documents: [K, T]; vocab: int = 30522,
              dim: int = 768, layers: int = 12, heads: int = 12, hidden: int = 3072,
              positions: int = 512, out: int = 128, pad: int = 0, masked: int = 103,
              punctuation: ((int, int)...) = ((999, 1013), (1024, 1036), (1063, 1066)))
    -> (scores: [N, K]) {
    """
    Scores of `K` passages for `N` queries. A query is [CLS] [Q] and its words, [SEP] and as many
    [MASK] tokens as it takes to get `S` = 32 tokens; a passage is [CLS] [D], its words and [SEP],
    padded with `pad`. `punctuation` holds the first and last ids of the punctuation marks, whose
    vectors are dropped.
    """
    let encoder = TokenEncoder(; vocab, dim, layers, heads, hidden, positions, out)
    q = encoder(queries, queries .== masked)
    padding = documents .== pad
    d = encoder(documents, padding)
    skip = padding
    for (first, last) in punctuation {
        skip = skip .| (documents .>= first) .& (documents .<= last)
    }
    scores = MaxSim(q, d, skip)
}
```

- **Fidelity:** faithful: the model of the paper with the cosine similarity, as in the official
  code. 108,989,952 parameters: BERT-Base without the pooler and 98,304 of the projection; the
  released file also stores the pooler. `layers=24, dim=1024, heads=16, hidden=4096` gives the model
  for TREC CAR. The masks follow from the token ids, as in the official code: `[MASK]` in a query,
  padding and punctuation in a passage. Left out: the tokenizer, the index, training and dropout.
- **Std ops:** `LayerNorm`, `MultiHeadAttention`, `MLP`, `Embedding`, `arange`, `zeros_like`,
  `Expand`, `Where`, `Unsqueeze`, `L2Normalize`, `Linear`, `Rearrange`, `Max`, `Sum`.
- **Local layers:** `EncoderLayer`, `TokenEncoder`, `MaxSim`. The `let` instance `encoder` gives
  queries and passages the same weights.
- **ONNX:** exports with `sinnd-onnx` (525 nodes). With the released weights `colbertv2.0` the
  scores of two queries and four passages of different length agree within 6e-6 with a transcription
  of the official scoring over the BERT of `transformers`. *"how tall is mount everest"* scores 26.6
  for a sentence about the height of the mountain, 18.4 for *"Everest!"* and about 5 for two
  unrelated ones.

## References

- **Paper:** Omar Khattab, Matei Zaharia, "ColBERT: Efficient and Effective Passage Search via
  Contextualized Late Interaction over BERT", SIGIR 2020. <https://arxiv.org/abs/2004.12832>
- **Code:** <https://github.com/stanford-futuredata/ColBERT>
- **Reference implementation:** the official code with the released weights
  <https://huggingface.co/colbert-ir/colbertv2.0>
- **Further reading:** Rodrigo Nogueira, Kyunghyun Cho, "Passage Re-ranking with BERT", 2019
  <https://arxiv.org/abs/1901.04085>; Keshav Santhanam, Omar Khattab, Jon Saad-Falcon, Christopher
  Potts, Matei Zaharia, "ColBERTv2: Effective and Efficient Retrieval via Lightweight Late
  Interaction", 2021 <https://arxiv.org/abs/2112.01488>; Suraj Nair et al., "Transfer Learning
  Approaches for Building Cross-Language Dense Retrieval Models" (ColBERT-X), 2022
  <https://arxiv.org/abs/2201.08471>; Keshav Santhanam, Omar Khattab, Christopher Potts, Matei
  Zaharia, "PLAID: An Efficient Engine for Late Interaction Retrieval", 2022
  <https://arxiv.org/abs/2205.09707>; Manuel Faysse et al., "ColPali: Efficient Document Retrieval
  with Vision Language Models", 2024 <https://arxiv.org/abs/2407.01449>
