---
name: SASRec
aliases: [Self-Attentive Sequential Recommendation, BERT4Rec]
authors: [Wang-Cheng Kang, Julian McAuley]
organization: [University of California San Diego]
published: 2018-08-20
venue: ICDM 2018
field: recommendation
tags: [recommender-system, sequential-recommendation, transformer, self-attention, causal-attention, embeddings, next-item-prediction]
parameters:
  SASRec (MovieLens-1M): 206.9K
  BERT4Rec (MovieLens-1M, 64 values): 339.6K
license: Apache-2.0
sinnd: faithful
---

# SASRec

SASRec recommends the next item from the sequence of items a user has taken so far. It is a small
[Transformer](transformer.md) decoder in which items take the place of words. BERT4Rec does the same
with a network that looks in both directions, as in [BERT](bert.md).

## Purpose and applications

What people do next often depends on what they did just before: after a phone comes a case, after
the first part of a series the second. Models that only look at the last item miss longer patterns.
Recurrent networks see the whole history but need much data and are slow to train, because they work
step by step.

SASRec uses attention. For each step it decides which earlier items matter. On sparse data it mostly
looks at the last few items, on dense data farther back. All steps of a sequence are trained at
once.

It became the standard baseline for sequential recommendation and the starting point of many later
models, also in industry.

## Key innovations

- **Self-attention over items**: each position sees only the items before it and predicts the next
  one.
- **One vector per item**: the same table serves the input and the scores. Separate tables were
  clearly worse.
- **No vector per user**: the user is described by the sequence alone, so new sequences need no
  training. An added user vector brought nothing.
- **Masked items** (BERT4Rec, 2019): random items are hidden and guessed from both sides. This gives
  more training examples per sequence. In use, a mask at the end stands for the next item.

## Architecture

Reference variant: SASRec for MovieLens-1M.

| Stage | Operation | Output shape |
|---|---|---|
| Input | the last 200 films, zeros in front | `[N, T]` |
| Embedding | 50 values per film times √50, plus the vector of the position | `[N, T, 50]` |
| Blocks | 2 times attention to earlier films with one head, and a ReLU network with 50 units | `[N, T, 50]` |
| State | layer norm, last position | `[N, 50]` |
| Scores | dot product with the vectors of all films | `[N, 3416]` |

The paper writes a block as `x + g(LayerNorm(x))`. In the released code the shortcut starts behind
the normalization, and keys and values are not normalized. A later comparison of the usual forms
with this one found them slightly better on most data sets.

**BERT4Rec** has 64 values per item, two layers with two heads and 256 hidden units. As in BERT, the
output passes one more layer before it is compared with the item vectors.

## Features

- **Input:** a sequence of item numbers; no times and no other features.
- **Output:** a score for each item.
- **Length:** 200 items for MovieLens-1M, 50 for the sparser data sets.
- **Search:** the state is compared by dot product, so an index for nearest neighbors can find the
  best items ([two-tower retrieval](two-tower.md)).
- **Checkpoints:** none by the authors; training takes minutes.

## Compute and data

- **Training data:** two categories of Amazon reviews (Beauty, Games), Steam and MovieLens-1M with
  6,040 users and 3,416 films.
- **Training:** Adam with batches of 128. For each step the next item has to beat one random item.
  One round takes 1.7 seconds, over 11 times less than the convolutional Caser.
- **SASRec**, last item among 100 random ones, share in the first 10: 0.4854 on Beauty, 0.7410 on
  Games, 0.8729 on Steam, 0.8245 on MovieLens-1M. The best models before reach 0.4607, 0.6838,
  0.8018 and 0.7886.
- **BERT4Rec**, with popular instead of random items to compare: 0.6970 on MovieLens-1M, SASRec
  0.6629.
- **Later comparison** (Klenitskiy and Vasilev, 2023): if both are trained with the same loss over
  all items, SASRec is clearly better than BERT4Rec and trains faster.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| BERT4Rec | 2019 | looks in both directions, guesses hidden items | — |
| SASRec with a softmax over many items | 2023 | another loss, the same network; much better results | — |
| HSTU | 2024 | attention without softmax, distances in time, a gate instead of the feed-forward network | [HSTU](hstu.md) |
| Deep Interest Network | 2017 | weighs the history by the item in question | [DIN](deep-interest-network.md) |

## Lineage

- **Predecessors:** the [Transformer](transformer.md), Markov chains for recommendation, recurrent
  (GRU4Rec) and convolutional (Caser) models; for BERT4Rec [BERT](bert.md).
- **Successors:** BERT4Rec (2019), [HSTU](hstu.md) (2024).

## Strengths and weaknesses

### Strengths

- Small and quick to train, yet accurate.
- Adapts to sparse and dense data by itself.
- Needs no training for new users.
- One state per user, which can be searched quickly.

### Weaknesses

- New items have no vector until the next training.
- Ignores when something happened and all other features.
- The cost grows with the square of the length.
- Results depend strongly on the loss and on the items used for comparison, so figures from
  different papers can hardly be compared.

## SiNND

```sinnd
import std.nn

layer SASRecBlock(x: [N, T, D], known: [N, T]; heads: int) -> (y: [N, T, D]) {
    """
    Attention to the items before and a feed-forward network. The queries are normalized, the keys and values are
    not, and the shortcuts start behind the normalization, as in the released code.
    """
    q = LayerNorm(x, eps=1e-8)
    before = arange(T) .<= Unsqueeze(arange(T), axis=1)
    allowed = before .& (Unsqueeze(Unsqueeze(known, axis=1), axis=1) .> 0.0)
    mask = Where(allowed, 0.0, -4294967295.0)
    seen = ScaledDotProductAttention(Linear(q, out=D), Linear(x, out=D), Linear(x, out=D), mask; heads)
    h = LayerNorm(q + seen, eps=1e-8)
    y = (h + Linear(ReLU(Linear(h, out=D)), out=D)) .* Unsqueeze(known, axis=2)
}

model SASRec(@dtype(:int64) history: [N, T];
             items: int = 3416, length: int = 200, dim: int = 50, blocks: int = 2, heads: int = 1, k: int = 10)
    -> (best: [N, k], scores: [N, items]) {
    """
    Finds the item a user takes next. `history` holds the numbers 1..items of the last items, oldest first; zeros in
    front fill up shorter histories. The defaults are those for MovieLens-1M.
    """
    let item = Embedding(; num=items + 1, dim)
    known = Where(history .> 0, 1.0, 0.0)
    place = Embedding(arange(T) + (length - T); num=length, dim)
    x = (item(history) * sqrt(dim) .+ place) .* Unsqueeze(known, axis=2)
    for b in 0:blocks {
        x = SASRecBlock(x, known; heads)
    }
    interest = LayerNorm(x, eps=1e-8)[:, T - 1]
    scores = interest * item(arange(items) + 1)'
    (_, found) = TopK(scores; k)
    best = found + 1
}

model BERT4Rec(@dtype(:int64) history: [N, T], @dtype(:int64) count: [N];
               items: int = 3416, length: int = 200, dim: int = 64, layers: int = 2, heads: int = 2, hidden: int = 256,
               mask: int = 3418, k: int = 10)
    -> (best: [N, k], scores: [N, items]) {
    """
    The same with BERT: a mask token takes the place behind the last of `count` items, and the network, which looks in
    both directions, guesses what is under it. Item numbers start at 1, zeros fill up at the end.
    """
    param words: [items + 4, dim]
    param output_bias: [items + 4]
    last = Unsqueeze(count, axis=1)
    x = Gather(words, Where(arange(T) .== last, mask, history))
    x = LayerNorm(x .+ Embedding(full(shape=[1, T], value=0); num=2, dim) .+ Embedding(arange(T); num=length, dim), eps=1e-12)
    hide = Unsqueeze(Unsqueeze(Where(arange(T) .<= last, 0.0, -10000.0), axis=1), axis=1)
    for l in 0:layers {
        x = LayerNorm(x + MultiHeadAttention(x; mask=Expand(hide, [N, 1, T, T]), heads), eps=1e-12)
        x = LayerNorm(x + MLP(x; hidden), eps=1e-12)
    }
    guess = Gather(Rearrange(x, [N, T, D], [(N, T), D]), arange(N) * T + count)
    all = LayerNorm(GELU(Linear(guess, out=dim)), eps=1e-12) * words' .+ output_bias
    scores = all[:, 1:items + 1]
    (_, found) = TopK(scores; k)
    best = found + 1
}
```

- **Fidelity:** faithful to both released codes. No weights were published. We trained our
  transcription of SASRec on the authors' file for MovieLens-1M for 200 rounds. The export agrees
  with it for all 6,040 users within 3e-5 and finds the last film among 100 random ones in the first
  10 for 81.8% (paper: 82.5%), with an NDCG of 0.588 (0.591). BERT4Rec agrees with `BertForMaskedLM`
  of the Transformers library with random weights within 1e-6.
- **Details of the code:** the position is counted from the end, so shorter inputs without zeros in
  front give the same result. The number of the mask token in BERT4Rec depends on the run of the
  authors' script; the block takes 3418.
- **Left out:** dropout and the losses, which only act in training. The authors compare 101 items
  per user; the block scores all.
- **Std ops:** `LayerNorm`, `arange`, `Unsqueeze`, `Where`, `ScaledDotProductAttention`, `Linear`,
  `ReLU`, `Embedding`, `sqrt`, `TopK`, `Gather`, `full`, `MultiHeadAttention`, `Expand`, `MLP`,
  `Rearrange`, `GELU`.
- **Local layers:** `SASRecBlock`.
- **ONNX:** both models export with `sinnd-onnx`: `SASRec` has 206,850 parameters and 98 nodes,
  `BERT4Rec` 339,612 and 92.

## References

- **Paper:** Wang-Cheng Kang, Julian McAuley, "Self-Attentive Sequential Recommendation", ICDM 2018,
  <https://arxiv.org/abs/1808.09781>
- **Paper (BERT4Rec):** Fei Sun, Jun Liu, Jian Wu, Changhua Pei, Xiao Lin, Wenwu Ou, Peng Jiang,
  "BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer",
  CIKM 2019, <https://arxiv.org/abs/1904.06690>
- **Code:** SASRec, <https://github.com/kang205/SASRec>; BERT4Rec,
  <https://github.com/FeiSun/BERT4Rec>
- **Reference implementation:** <https://github.com/pmixer/SASRec.pytorch>, with the comparison of
  the normalizations
- **Further reading:** Anton Klenitskiy, Alexey Vasilev, "Turning Dross Into Gold Loss: is BERT4Rec
  really better than SASRec?", RecSys 2023, <https://arxiv.org/abs/2309.07602>
