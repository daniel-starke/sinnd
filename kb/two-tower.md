---
name: Two-tower retrieval
aliases: [YouTube DNN, YouTubeNet, Dual encoder, Neural retrieval]
authors: [Paul Covington, Jay Adams, Emre Sargin]
organization: [Google]
published: 2016-09-07
venue: RecSys 2016
field: recommendation
tags: [recommender-system, retrieval, candidate-generation, ranking, embeddings, mlp, dot-product, sampled-softmax, two-tower]
parameters:
  YouTube, all models: about 1B
sinnd: faithful
---

# Two-tower retrieval

Two-tower models find the few hundred items that fit a user among millions. One network turns the
user into a vector, each item has a vector too, and the best items are those with the largest dot
product. YouTube's recommender of 2016 made the scheme popular; three years later both sides became
networks.

## Purpose and applications

YouTube has to recommend from millions of videos to more than a billion users within tens of
milliseconds. New videos are uploaded all the time, and what users really like is only visible
indirectly, from what they watch. No network can score every video for every request.

The answer is a funnel of two networks. **Candidate generation** picks hundreds of videos with
coarse features such as the videos watched and the search terms. **Ranking** then scores these few
with many more features. Only the first network has to be searchable, and this is what the dot
product is for: the vectors of all videos are kept in an index for nearest neighbors, and per
request only the user has to be computed.

The same scheme is now the usual first stage of recommenders, advertising and search. Search for
text passages uses it as well: Dense Passage Retrieval has a [BERT](bert.md) for the question and
one for the passage. [CLIP](clip.md) has one tower for images and one for texts.

## Key innovations

- **Recommendation as classification**: the model predicts which of a million videos is watched
  next, `P(i | user) = exp(v_i · u) / Σ_j exp(v_j · u)`. The weights of the output layer are the
  vectors of the videos.
- **Sampled softmax**: only several thousand other videos are drawn per example, corrected by
  importance weights. This is more than 100 times faster than the full softmax.
- **Averaged lists**: the videos watched and the terms searched have different numbers per user.
  Their embeddings are averaged, which worked better than the sum or the maximum.
- **Age of the example**: a model trained on weeks of data predicts the average popularity of these
  weeks. It therefore learns with the age of each example as input, which is set to 0 in use. In
  tests with users, new videos were then watched much longer.
- **Predict the future**: the label is the next video and the input only what came before it.
  Predicting a random video from the rest of the history was worse with real users.
- **Expected watch time**: the ranking network is a logistic regression in which each watched video
  counts with the time it was watched. Its odds are then close to the expected watch time, which is
  a better goal than clicks.
- **Two real towers** (2019): the videos get a network of their own that reads the features of the
  content, so new videos have a vector at once. The other videos of the batch serve as wrong
  answers, corrected by how often each video occurs.

## Architecture

Reference variant: candidate generation of 2016 with three hidden layers (Figure 3 and section 3.5
of the paper).

| Stage | Operation | Output shape |
|---|---|---|
| Input | up to 50 videos and 50 search terms, region, device, four numbers | `[N, W]`, `[N, S]`, `[N]`, `[N]`, `[N, 4]` |
| Embeddings | 256 values per video and term, averaged over each list | `[N, 256]` twice |
| Concatenation | both averages, region, device, numbers | `[N, 548]` |
| Tower | ReLU layers with 1,024, 512 and 256 units | `[N, 256]` |
| Scores | dot product with the vector of each video | `[N, 1000000]` |
| Output | softmax in training, the best few hundred videos in use | `[N, 300]` |

The four numbers are gender, logged in or not, age and the age of the example, scaled to 0..1.

**Ranking** (Figure 7) has the same kind of tower. Its inputs are the shown video, the videos
watched, languages and numbers such as the time since the last watch. Features of the same kind
share one embedding table, but each has its own place in the input. Every number is replaced by its
quantile and given together with its square and its root. In training, a logistic loss counts
watched videos by watch time; in use, the exponential of the output is the expected watch time.

**The two towers of 2019** read the video being watched and the history on one side, and a possible
next video on the other. Both have ReLU layers with 1,024, 512 and 128 units and share their
embeddings. The results are scaled to length 1 and their dot product is divided by a temperature. In
training, the logarithm of the probability that a video occurs in a batch is subtracted from its
scores.

## Features

- **Input:** ids, lists of ids of any length and numbers; with content features also new items.
- **Output:** a vector per user and per item, and the items with the largest dot products.
- **Serving:** only the tower of the user runs per request. The choice of the search algorithm made
  little difference in tests with users.
- **Mixing:** candidates from other sources can be added before ranking.
- **Checkpoints:** none by the authors. TensorFlow Recommenders provides the two-tower loss, with
  temperature and correction, and a tutorial.

## Compute and data

- **Training data:** hundreds of billions of examples from all videos watched, also outside the
  recommendations. Each user gives the same number of examples, so very active users do not
  dominate. The model of 2019 learns from billions of clicks per day.
- **Size:** the models learn about one billion parameters. The experiments use one million videos,
  one million search terms and 256 values for each.
- **Candidate generation:** the mean average precision grows with each group of features and with
  each layer up to four. Without hidden layers it is about as good as the matrix factorization used
  before.
- **Ranking**, share of watch time ranked wrongly: 41.6% without hidden layers, 34.6% with 1,024,
  512 and 256 units. Without squares and roots it is 0.2% worse, without weights for the watch time
  4.1%.
- **Two towers of 2019**, share of clicked videos among the first 10 of 10 million: 29.6% with the
  correction, 27.3% without, 7.7% with a squared error. With real users the engagement rose by
  0.37%, without the correction by 0.20%.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Matrix factorization with a ranking loss | 2011 | one vector per user and item without a network (WSABIE); used by YouTube before | — |
| YouTube ranking network | 2016 | scores hundreds of candidates with hundreds of features | — |
| Two towers with corrected batch softmax | 2019 | a network for the items too, wrong answers from the batch | — |
| Dense Passage Retrieval | 2020 | two BERT encoders for questions and text passages | — |
| CLIP | 2021 | two encoders for images and texts, loss in both directions | [CLIP](clip.md) |

## Lineage

- **Predecessors:** matrix factorization, WSABIE (2011), the averaged context of
  [word2vec](word2vec.md), networks with two equal halves ([Siamese network](siamese-network.md)),
  and sampled softmax from machine translation (Jean et al., 2014).
- **Successors:** the two-tower model of 2019, Dense Passage Retrieval, [CLIP](clip.md). The ranking
  stage was developed further by [Wide & Deep](wide-and-deep.md), [DIN](deep-interest-network.md),
  [MMoE](mmoe.md) and [DLRM](dlrm.md).

## Strengths and weaknesses

### Strengths

- The cost per request hardly depends on the number of items.
- Vectors of items are computed once and can be used by any search index.
- Takes many kinds of features, not only which user watched what.
- With features of the content, new items can be found at once.

### Weaknesses

- User and item meet only in one dot product, so features of the pair cannot be used. A ranking
  model has to follow.
- One vector per user can hardly stand for several different interests.
- The version of 2016 has one vector per video id and has to learn each new video first.
- Wrong answers from the batch favor rare videos unless they are corrected.

## SiNND

```sinnd
import std.nn

layer Tower(x: [N, I]; widths: (int, int, int)) -> (y: [N, widths[2]]) {
    """ReLU layers, each half as wide as the one before."""
    y = x
    for width in widths {
        y = ReLU(Linear(y; out=width))
    }
}

layer Average(vectors: [N, K, D], ids: [N, K]) -> (y: [N, D]) {
    """The mean of a list of embeddings; the id 0 fills up shorter lists and does not count."""
    known = Where(ids .> 0, 1.0, 0.0)
    total = Sum(vectors .* Unsqueeze(known, axis=2), axes=1)
    y = total ./ max(Sum(known, axes=1, keepdims=true), 1.0)
}

model YouTubeCandidates(@dtype(:int64) watched: [N, W], @dtype(:int64) searched: [N, S],
                        @dtype(:int64) region: [N], @dtype(:int64) device: [N], numbers: [N, 4];
                        videos: int = 1000000, tokens: int = 1000000, regions: int = 250, devices: int = 50,
                        dim: int = 256, small: int = 16, widths: (int, int, int) = (1024, 512, 256), k: int = 300)
    -> (best: [N, k], probability: [N, videos]) {
    """
    Candidate generation (Figure 3): finds the k videos a user most likely watches next. `watched` and `searched`
    hold the last videos and search terms, `numbers` gender, logged in or not, age and the age of the example,
    which is 0 in use.
    """
    history = Average(Embedding(watched; num=videos, dim), watched)
    terms = Average(Embedding(searched; num=tokens, dim), searched)
    place = Embedding(region; num=regions, dim=small)
    user = Tower(Concat(history, terms, place, Embedding(device; num=devices, dim=small), numbers, axis=1); widths)
    scores = Linear(user, out=videos, use_bias=false)
    (_, best) = TopK(scores; k)
    probability = Softmax(scores, axis=1)
}

layer Quantiles(x: [N, F]; steps: int) -> (y: [N, 3F]) {
    """Scales numbers to 0..1 by their rank in the training data, interpolated, and adds squares and roots."""
    state borders: [F, steps + 1]
    low = borders[:, 0:steps]
    part = (Unsqueeze(x, axis=2) .- low) ./ (borders[:, 1:end] - low)
    rank = Mean(min(max(part, 0.0), 1.0), axes=2)
    y = Concat(rank, rank .* rank, sqrt(rank), axis=1)
}

model YouTubeRanking(@dtype(:int64) shown: [N], @dtype(:int64) watched: [N, W],
                     @dtype(:int64) user_language: [N], @dtype(:int64) video_language: [N],
                     numbers: [N, features];
                     features: int = 2, videos: int = 1000000, languages: int = 100, dim: int = 32,
                     small: int = 8, steps: int = 100, widths: (int, int, int) = (1024, 512, 256))
    -> (watch_time: [N]) {
    """
    Ranking of the candidates (Figure 7) by the expected watch time. `numbers` are the time since the last watch and
    the number of earlier impressions; the real network has hundreds of features.
    """
    let video = Embedding(; num=videos, dim)
    let language = Embedding(; num=languages, dim=small)
    x = Concat(video(shown), Average(video(watched), watched), language(user_language),
               language(video_language), Quantiles(numbers; steps), axis=1)
    odds = exp(Linear(Tower(x; widths), out=1))
    watch_time = Rearrange(odds, [N, 1], [N])
}

model TwoTower(@dtype(:int64) watched: [N, W], @dtype(:int64) seed: [N, 2], seed_numbers: [N, numbers],
               @dtype(:int64) item: [M, 2], item_numbers: [M, numbers];
               numbers: int = 2, videos: int = 1000000, channels: int = 100000, dim: int = 64,
               widths: (int, int, int) = (1024, 512, 128), temperature: float = 0.05)
    -> (score: [N, M], query: [N, widths[2]], candidate: [M, widths[2]]) {
    """
    Retrieval with content features in both towers (Yi et al., Figure 2). `seed` is the video a user watches now and
    `item` a possible next one, each as video and channel; the numbers are for example views and likes.
    """
    let video = Embedding(; num=videos, dim)
    let channel = Embedding(; num=channels, dim)
    asked = Concat(Average(video(watched), watched), video(seed[:, 0]), channel(seed[:, 1]), seed_numbers, axis=1)
    offered = Concat(video(item[:, 0]), channel(item[:, 1]), item_numbers, axis=1)
    query = L2Normalize(Tower(asked; widths), axis=1)
    candidate = L2Normalize(Tower(offered; widths), axis=1)
    score = query * candidate' / temperature
}

model CorrectedBatchSoftmax(score: [N, N], chance: [N], reward: [N]) -> (loss: [1]) {
    """
    Training of the two towers (Eq. 4): every query has to find its own video among those of the batch. `chance` is
    how likely a video gets into a batch; without it, popular videos would be punished too often.
    """
    logits = LogSoftmax(score .- log(chance), axis=1)
    own = GatherElements(logits, Unsqueeze(arange(N), axis=1), axis=1)
    loss = -Mean(Rearrange(own, [N, 1], [N]) .* reward, keepdims=true)
}
```

- **Fidelity:** faithful. `YouTubeCandidates` and `YouTubeRanking` are Figures 3 and 7 of the paper
  of 2016, `TwoTower` is Figure 2 of the paper of 2019 and `CorrectedBatchSoftmax` its loss (Eq. 4).
  No weights were published. All four agree up to rounding with references written after the papers,
  which treat one example after the other, with random weights at a reduced size, lists of different
  lengths and empty lists.
- **Own choices:** the papers do not give the sizes of the smaller embeddings, the number of
  regions, devices, languages and channels, or the full list of features. Unknown videos have the id
  0 and do not count in averages. The search is exact and returns 300 videos; YouTube uses an
  approximate index.
- **Parameters:** `YouTubeCandidates` has 769,223,104, of which 768 million are the three tables of
  a million rows. `YouTubeRanking` has 32,746,273 and `TwoTower` 71,914,752.
- **Left out:** the sampled softmax and the estimation of how often a video occurs, which belong to
  training. `CorrectedBatchSoftmax` takes these probabilities as input.
- **Std ops:** `ReLU`, `Linear`, `Where`, `Sum`, `Unsqueeze`, `max`, `Embedding`, `Concat`, `TopK`,
  `Softmax`, `Mean`, `min`, `sqrt`, `exp`, `Rearrange`, `L2Normalize`, `LogSoftmax`, `log`,
  `GatherElements`, `arange`.
- **Local layers:** `Tower` (ReLU layers), `Average` (mean over a list with gaps) and `Quantiles`
  (quantile, square and root of a number).
- **ONNX:** all models export with `sinnd-onnx`: 39 nodes for `YouTubeCandidates`, 48 for
  `YouTubeRanking`, 62 for `TwoTower` and 17 for the loss.

## References

- **Paper:** Paul Covington, Jay Adams, Emre Sargin, "Deep Neural Networks for YouTube
  Recommendations", RecSys 2016,
  <https://research.google/pubs/deep-neural-networks-for-youtube-recommendations/>,
  <https://doi.org/10.1145/2959100.2959190>
- **Paper (two towers):** Xinyang Yi, Ji Yang, Lichan Hong, Derek Zhiyuan Cheng, Lukasz Heldt,
  Aditee Kumthekar, Zhe Zhao, Li Wei, Ed Chi, "Sampling-Bias-Corrected Neural Modeling for Large
  Corpus Item Recommendations", RecSys 2019,
  <https://research.google/pubs/sampling-bias-corrected-neural-modeling-for-large-corpus-item-recommendations/>
- **Reference implementation:** TensorFlow Recommenders,
  <https://github.com/tensorflow/recommenders/blob/main/tensorflow_recommenders/tasks/retrieval.py>;
  tutorial, <https://www.tensorflow.org/recommenders/examples/basic_retrieval>
- **Further reading:** Vladimir Karpukhin et al., "Dense Passage Retrieval for Open-Domain Question
  Answering", EMNLP 2020, <https://arxiv.org/abs/2004.04906>
