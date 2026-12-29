---
name: HSTU
aliases: [Hierarchical Sequential Transduction Unit, Generative Recommender, GR]
authors: [Jiaqi Zhai, Lucy Liao, Xing Liu, Yueming Wang, Rui Li, et al.]
organization: [Meta AI]
published: 2024-02-27
venue: ICML 2024
field: recommendation
tags: [recommender-system, generative-recommender, sequential-recommendation, self-attention, relative-position-bias, gated, scaling-law, retrieval, ranking]
parameters:
  HSTU (MovieLens-1M): 234K
  HSTU-large (MovieLens-1M): 313K
  Largest model in the paper: 1.5T
license: Apache-2.0
sinnd: faithful
---

# HSTU

HSTU is the building block of Meta's generative recommenders. These read everything a user has done
as one long sequence, like a language model reads text, instead of thousands of prepared features.
The block is a self-attention without softmax, with a gate in place of the feed-forward network, and
knows how much time lies between two actions.

## Purpose and applications

Industrial models such as [DLRM](dlrm.md) live on features designed by hand, and they hardly get
better with more computing power. Language models do. The authors therefore turn recommendation into
the continuation of a sequence: item, action, item, action, and so on. Predicting the next item
finds candidates, predicting the next action ranks them.

Three things differ from language. There are billions of items, and new ones appear all the time.
How often a user did something matters, not only that it happened. And every user has a sequence of
their own that may reach 100,000 actions. HSTU was designed for this.

It is in use on several surfaces of a platform with billions of users. The public code also trains
small models that only predict the next film or book; these can be compared with
[SASRec](sasrec.md).

## Key innovations

- **Attention without softmax**: the scores pass SiLU and are summed. Many similar actions then add
  up to a strong signal, whereas a softmax would only show their share. This also copes better with
  an ever-changing set of items.
- **A gate instead of a feed-forward network**: the result of the attention is multiplied with a
  projection of the input. Per layer, this leaves two linear maps instead of six and far less memory
  for training.
- **Time**: a learned number per distance in time is added to the scores, next to one per distance
  in the sequence.
- **Leaving out parts of long histories**: in training, long sequences are often cut to a sample,
  with recent actions preferred. This can remove over 80% of the tokens with little loss.
- **M-FALCON**: in ranking, many candidates are scored in one pass that shares the history. A model
  with 285 times the operations of the DLRM still served 1.5 to 3 times as many requests.
- **Scaling law**: the quality follows a power law of the training operations over three orders of
  magnitude.

## Architecture

Reference variant: HSTU-large for MovieLens-1M.

| Stage | Operation | Output shape |
|---|---|---|
| Input | the last 200 films with their times, the time of the question | `[N, T]`, `[N, T]`, `[N]` |
| Embedding | 50 values per film times √50, plus the vector of the position | `[N, T, 50]` |
| Projections | layer norm, one linear map and SiLU give `u`, `v`, `q`, `k` with 2 heads of 25 values | `[N, T, 200]` |
| Scores | `SiLU(q · k + bias) / 211`, only for earlier films | `[N, 2, T, T]` |
| Output of a block | `x + linear(u ⊙ norm(scores · v))` | `[N, T, 50]` |
| Blocks | 8 of them | `[N, T, 50]` |
| Films | last position and all film vectors, scaled to length 1, dot product; films already seen are left out | `[N, 3952]` |

The time between two films is put into one of 129 classes by the logarithm, whole part of
`ln(seconds) / 0.301`. It runs from the use of the earlier film to the moment for which the next one
is asked, which is known. So the model sees how long ago something was.

The variant without the suffix has the size of SASRec: 2 blocks with one head of 50 values.

## Features

- **Input:** a sequence of items with times; in Meta's systems also actions and further tokens.
- **Output:** a score per item, or the probability of actions on a given item.
- **Search:** as in [two-tower retrieval](two-tower.md), the state can be compared with an index of
  items.
- **Step by step:** `q`, `k` and `v` of earlier actions can be kept.
- **Speed:** at 8,192 tokens 5.3 to 15.2 times faster in training than a Transformer with
  FlashAttention-2, according to the authors, and up to 5.6 times in use.
- **Checkpoints:** none. The public code covers the small data sets, and by now also ranking models
  for benchmarks.

## Compute and data

- **Training data:** MovieLens-1M and 20M, Amazon books; at Meta the actions of users, in one pass
  in the order of time.
- **Training** (MovieLens-1M): AdamW, 101 rounds, 128 wrong films per step, temperature 0.05.
- **MovieLens-1M**, next film among all, share in the first 10: HSTU-large 0.329, HSTU 0.310, SASRec
  with the same loss 0.285.
- **MovieLens-20M:** 0.356, 0.327 and 0.289. **Amazon books:** 0.048, 0.042 and 0.031.
- **At Meta**, ranking: 12.4% more of the main action than the DLRM in use. Finding candidates: 6.2%
  more with HSTU as an additional source.
- **Size:** these models grew to 1.5 trillion parameters and still improved, while DLRMs stopped
  improving at about 200 billion.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| HSTU with softmax | 2024 | the usual attention in the same block; worse in the authors' tests | — |
| SASRec | 2018 | a Transformer without times; the baseline | [SASRec](sasrec.md) |
| Deep Interest Network | 2017 | sums behaviors without softmax too, but once per item in question | [DIN](deep-interest-network.md) |
| DLRM | 2019 | prepared features instead of a sequence | [DLRM](dlrm.md) |

## Lineage

- **Predecessors:** the [Transformer](transformer.md), [SASRec](sasrec.md),
  [DIN](deep-interest-network.md); gated attention units (FLASH, 2022) and the bias for relative
  positions of [T5](t5.md).
- **Successors:** further versions of the block at Meta.

## Strengths and weaknesses

### Strengths

- Gets better with more computing power, unlike earlier recommenders.
- Needs few prepared features.
- Keeps how often and how long ago something happened.
- Less memory and time per layer than a Transformer.

### Weaknesses

- The results at Meta cannot be checked from outside; data and large models are not public.
- Dividing by a fixed length ties the weights to one maximum length.
- The cost still grows with the square of the length.
- Needs very large amounts of actions to beat well-kept features.

## SiNND

```sinnd
import std.nn

layer TimeBucket(@dtype(:float32) seconds: [S...]; buckets: int) -> (bucket: [S...]) {
    """Buckets that grow by a factor of 1.35, so that seconds and years both fit."""
    bucket = min(floor(log(max(abs(seconds), 1.0)) / 0.301), buckets)
}

layer TimeAndPlaceBias(bucket: [N, T, T]; places: int, buckets: int) -> (bias: [N, T, T]) {
    """A learned number per distance in the list and one per distance in time."""
    param by_place: [2places - 1]
    param by_time: [buckets + 1]
    distance = arange(T) .- Unsqueeze(arange(T), axis=1) + (places - 1)
    bias = Gather(by_time, bucket) .+ Gather(by_place, distance)
}

layer TransductionUnit(x: [N, T, D], bucket: [N, T, T];
                       heads: int, dqk: int, dv: int, places: int, buckets: int) -> (y: [N, T, D]) {
    """
    HSTU: attention without softmax, so that many matches count more than one, and a gate `u` in place of the
    feed-forward network (Eq. 1 to 3).
    """
    parts = SiLU(Linear(LayerNorm(x, eps=1e-6, affine=false); out=2heads * (dv + dqk), use_bias=false))
    (u, v, q, k) = Split(parts, (heads * dv, heads * dv, heads * dqk, heads * dqk), axis=2)
    q = Rearrange(q, [N, T, (heads, d)], [N, heads, T, d])
    k = Rearrange(k, [N, T, (heads, d)], [N, heads, T, d])
    v = Rearrange(v, [N, T, (heads, e)], [N, heads, T, e])
    scores = SiLU(q * k' .+ Unsqueeze(TimeAndPlaceBias(bucket; places, buckets), axis=1)) / places
    past = Where(arange(T) .<= Unsqueeze(arange(T), axis=1), 1.0, 0.0)
    seen = Rearrange((scores .* past) * v, [N, H, T, e], [N, T, (H, e)])
    y = x + Linear(u .* LayerNorm(seen, eps=1e-6, affine=false), out=D)
}

model HSTU(@dtype(:int64) history: [N, T], @dtype(:int64) times: [N, T], @dtype(:int64) length: [N], @dtype(:int64) now: [N];
           items: int = 3952, dim: int = 50, blocks: int = 8, heads: int = 2, dqk: int = 25, dv: int = 25,
           places: int = 211, buckets: int = 128, k: int = 10) -> (best: [N, k], scores: [N, items]) {
    """
    HSTU-large for MovieLens-1M. `history` holds the numbers 1..items, oldest first, `times` when each was used, in
    seconds; both are filled up with zeros behind `length` items. `now` is the time of the question. `best` leaves out
    films that are in the history.
    """
    let item = Embedding(; num=items + 1, dim)
    last = Unsqueeze(length - 1, axis=1)
    following = Gather(times, min(arange(T) + 1, T - 1), axis=1)
    until = Where(arange(T) .== last, Unsqueeze(now, axis=1), following)
    bucket = TimeBucket(Unsqueeze(until, axis=2) .- Unsqueeze(times, axis=1); buckets)

    x = item(history) * sqrt(dim) .+ Embedding(arange(T); num=places, dim)
    for b in 0:blocks {
        x = TransductionUnit(x, bucket; heads, dqk, dv, places, buckets)
    }
    user = Gather(Rearrange(x, [N, T, D], [(N, T), D]), arange(N) * T + length - 1)
    scores = L2Normalize(user, eps=1e-6) * L2Normalize(item(arange(items) + 1), eps=1e-6)'
    seen = Any(Unsqueeze(history, axis=2) .== arange(items) + 1, axes=1)
    (_, found) = TopK(Where(seen, -inf, scores); k)
    best = found + 1
}
```

- **Fidelity:** faithful to the public code for the next item (`configs/ml-1m`, HSTU-large). No
  weights were published. We trained our transcription of it on MovieLens-1M for 101 rounds, with a
  softmax over all films. The export agrees with it within 2e-5 and finds the last film among the
  first 10 for 37.8% of the 6,040 users, SASRec in the same setup for 29.8%. With 128 drawn films
  per step, as the authors train, we reach only about 30% (authors: 32.9%), and SASRec about 25%
  (28.5%). Both fall short alike, so the difference lies in our training with drawn films and not in
  the block; we have not found its cause. The order of films rated in the same second, more than
  half of all neighbors, also moves the figures of SASRec by up to two points. The model of the
  paper that ranks with items and actions in turn is not shown.
- **Sizes:** HSTU-large has 313,000 parameters. `blocks=2, heads=1, dqk=50, dv=50` gives HSTU with
  234,400. The tables are for 211 places, since the code reserves 11 more than the 200 films, and
  all scores are divided by 211. Films are numbered up to 3,952, of which 3,706 occur.
- **Left out:** dropout and the loss, which only act in training. The times are compared as 32-bit
  numbers after the subtraction, as in the code.
- **Std ops:** `min`, `floor`, `log`, `max`, `abs`, `arange`, `Unsqueeze`, `Gather`, `SiLU`,
  `Linear`, `LayerNorm`, `Split`, `Rearrange`, `Where`, `Embedding`, `sqrt`, `L2Normalize`, `Any`,
  `TopK`.
- **Local layers:** `TimeBucket`, `TimeAndPlaceBias` and `TransductionUnit`.
- **ONNX:** exports with `sinnd-onnx` to 539 nodes.

## References

- **Paper:** Jiaqi Zhai, Lucy Liao, Xing Liu, Yueming Wang, Rui Li, Xuan Cao, Leon Gao, Zhaojie
  Gong, Fangda Gu, Michael He, Yinghai Lu, Yu Shi, "Actions Speak Louder than Words:
  Trillion-Parameter Sequential Transducers for Generative Recommendations", ICML 2024,
  <https://arxiv.org/abs/2402.17152>
- **Code:** <https://github.com/meta-recsys/generative-recommenders>
