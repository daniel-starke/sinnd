---
name: Deep Interest Network
aliases: [DIN, DIEN, Deep Interest Evolution Network]
authors: [Guorui Zhou, Chengru Song, Xiaoqiang Zhu, Ying Fan, Han Zhu, et al.]
organization: [Alibaba Group]
published: 2017-06-21
venue: KDD 2018
field: recommendation
tags: [ctr-prediction, attention, embeddings, user-behavior, activation-function, gru, recommender-system, ranking]
parameters:
  DIN (released code, Amazon Electronics): 4.24M
  DIEN (released code, Amazon Books): 16.5M
sinnd: faithful
---

# Deep Interest Network

The Deep Interest Network (DIN) predicts whether a user clicks an ad. For each ad it looks through
what the user did before and gives more weight to behaviors that fit the ad. The picture of the user
therefore changes with every ad. Its successor DIEN also follows how interests develop over time.

## Purpose and applications

In a shop such as Alibaba's, users look at many different things: a coat, a phone, a handbag. Older
models squeeze the whole history into one vector of fixed length, usually the sum of all embeddings.
Such a vector can hardly hold all interests at once, and a longer one needs too much memory and
overfits.

But for one ad only a part of the history matters. Whether a mother clicks a handbag depends on the
bags she looked at and not on her last phone. DIN computes this part for each ad anew.

It was built for display advertising at Alibaba and served its main traffic. The weighing of the
history by the item in question is found in many later ranking models.

## Key innovations

- **Local activation**: a small network reads a past behavior, the ad and the product of both, and
  returns a weight. The interest is the weighted sum of all behaviors.
- **No softmax**: the weights do not have to add up to 1. A user with many matching behaviors gets a
  larger vector than one with few, so the strength of an interest is kept.
- **Dice**: an activation like PReLU whose bend lies at the mean of the data instead of at 0, with a
  smooth transition.
- **Regularization per batch**: the penalty is only computed for the ids that occur in the batch,
  divided by how often they occur. This makes it affordable for hundreds of millions of ids.
- **Interests over time** (DIEN): a first GRU turns behaviors into interests; an extra loss makes
  each state predict the next behavior. A second GRU has the attention inside its update gate and
  follows only what matters for the ad.

## Architecture

Reference variant: the network in Alibaba's advertising (Figure 2 of the paper).

| Stage | Operation | Output shape |
|---|---|---|
| Input | history, ad, features of user and situation | `[N, T, 3]`, `[N, 3]`, `[N, 10]` |
| Embeddings | 12 values each; article, shop and category side by side | `[N, T, 36]`, `[N, 36]`, `[N, 120]` |
| Activation unit | behavior, product and ad through 36 units with Dice, one weight | `[N, T, 1]` |
| Interest | weighted sum of the history | `[N, 36]` |
| Network | everything side by side, 200 and 80 units with Dice | `[N, 192]`, `[N, 80]` |
| Output | softmax over click and no click | `[N]` |

**The released code** for Amazon Electronics differs. Its attention also gets the difference of both
vectors, has two sigmoid layers with 80 and 40 units and does use a softmax. The interest passes a
normalization and a linear layer, and the network behind it sees interest, article and their
product. A learned popularity per article is added at the end.

**DIEN** has the same kind of attention, between two GRUs with 36 units. The last state of the
second one, the sum of the history and an embedding of the user go into a network with 200 and 80
units.

## Features

- **Input:** a history of any length, the item in question and further ids.
- **Output:** the probability of a click.
- **Per item:** the history has to be read again for every ad. Alibaba scores hundreds of ads per
  visitor in less than 10 ms, at more than a million users per second in peak times.
- **Order:** DIN ignores the order of the history. An LSTM brought the authors nothing; DIEN
  succeeded with it later.
- **Checkpoints:** none. The authors publish their code, training logs and the prepared Amazon data.

## Compute and data

- **Training data:** Amazon Electronics (192,403 users, 63,001 articles), MovieLens with 20 million
  ratings, and 2 billion shown ads of two weeks at Alibaba.
- **Training:** gradient descent with batches of 32 on the public data, Adam with batches of 5,000
  at Alibaba.
- **Alibaba**, area under the ROC curve: 0.6029, base model with a plain sum 0.5970, DeepFM 0.5993.
  With Dice and the regularization 0.6083.
- **With users:** up to 10.0% more clicks and 3.8% more revenue than the base model.
- **Amazon Electronics:** the paper states 0.8818, and 0.8871 with Dice. The authors later found an
  error in their batch normalization and corrected this to 0.8698 and 0.8711; DeepFM reaches 0.8683.
- **DIEN**, in the authors' own comparison: 0.7792 on Electronics and 0.8453 on Books, DIN 0.7603
  and 0.7880 (another preparation of the data). In advertising 20.7% more clicks than the base
  model, DIN 8.9%.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Base model | 2017 | plain sum of the history | — |
| DIN with Dice | 2017 | Dice instead of PReLU or sigmoid | — |
| DIEN | 2018 | two GRUs, the second with attention in its gate | — |
| DeepFM | 2017 | pairs of features, no history | [DeepFM](deepfm.md) |
| SASRec | 2018 | attention among the behaviors, independent of the item | [SASRec](sasrec.md) |
| HSTU | 2024 | attention without softmax over thousands of actions | [HSTU](hstu.md) |

## Lineage

- **Predecessors:** networks on embeddings such as [Wide & Deep](wide-and-deep.md) and the
  [YouTube recommender](two-tower.md), and the
  [attention of machine translation](bahdanau-attention.md).
- **Successors:** DIEN (2018) and further models of long histories; the idea of attention without
  softmax returns in [HSTU](hstu.md).

## Strengths and weaknesses

### Strengths

- Handles users with many different interests without longer vectors.
- Keeps how strong an interest is.
- The weights show which behaviors spoke for an ad.
- Proved itself in one of the largest advertising systems.

### Weaknesses

- The history is read once per ad, which gets expensive for long histories.
- DIN ignores the order and the time of the behaviors.
- Cannot search a large catalog; other models have to select the candidates.
- Paper and released code differ in several points, and the first results on public data were wrong.

## SiNND

```sinnd
import std.nn

layer Dice(x: [B..., D]; moments: enum(:moving, :batch) = :moving) -> (y: [B..., D]) {
    """A PReLU whose bend lies at the mean of the data and is smooth (Eq. 9)."""
    param slope: [D]
    if moments == :moving {
        state mean: [D]
        state variance: [D]
        gate = sigmoid((x .- mean) ./ sqrt(variance + 1e-8))
    } else {
        middle = Mean(x, axes=0, keepdims=true)
        spread = sqrt(Mean((x .- middle) .* (x .- middle) + 1e-9, axes=0, keepdims=true))
        gate = sigmoid((x .- middle) ./ (spread + 1e-9))
    }
    y = gate .* x + (1.0 - gate) .* x .* slope
}

layer Normed(x: [N, D]) -> (y: [N, D]) {
    """The batch normalization of the released code. It is never told that it trains, so mean and variance stay 0 and 1."""
    y = BatchNorm(x; eps=1e-3)
}

# --- the network in Alibaba's advertising (Figure 2) ---

layer ActivationUnit(history: [N, T, D], ad: [N, D], known: [N, T]) -> (interest: [N, D]) {
    """Weighs every past behavior by the shown ad. The weights are not normalized, so many matches count more."""
    shown = Expand(Unsqueeze(ad, axis=1), [N, T, D])
    weight = Linear(Dice(Linear(Concat(history, history .* shown, shown, axis=2), out=36)), out=1)
    interest = Sum(history .* weight .* Unsqueeze(known, axis=2), axes=1)
}

model DeepInterestNetwork(@dtype(:int64) history: [N, T, 3], @dtype(:int64) ad: [N, 3], @dtype(:int64) others: [N, features];
                          features: int = 10, goods: int = 1000000, shops: int = 100000,
                          categories: int = 10000, vocabulary: int = 100000, dim: int = 12)
    -> (click: [N]) {
    """
    The probability that a user clicks an ad. Goods are given as numbers of the article, its shop and its category;
    0 fills up shorter histories. `others` are the features of the user and the situation.
    """
    let article = Embedding(; num=goods, dim)
    let shop = Embedding(; num=shops, dim)
    let category = Embedding(; num=categories, dim)
    past = Concat(article(history[:, :, 0]), shop(history[:, :, 1]), category(history[:, :, 2]), axis=2)
    shown = Concat(article(ad[:, 0]), shop(ad[:, 1]), category(ad[:, 2]), axis=1)
    interest = ActivationUnit(past, shown, Where(history[:, :, 0] .> 0, 1.0, 0.0))
    rest = Rearrange(Embedding(others; num=vocabulary, dim), [N, F, D], [N, (F, D)])
    h = Dice(Linear(Concat(rest, interest, shown, axis=1), out=200))
    h = Dice(Linear(h, out=80))
    click = Softmax(Linear(h, out=2), axis=1)[:, 0]
}

# --- the released code ---

layer Attention(query: [N, D], keys: [N, T, D], known: [N, T]; scale: float = 1.0) -> (weights: [N, T]) {
    """How well each behavior fits the shown article: a small network over both, their difference and their product."""
    q = Expand(Unsqueeze(query, axis=1), [N, T, D])
    h = sigmoid(Linear(Concat(q, keys, q - keys, q .* keys, axis=2), out=80))
    scores = Rearrange(Linear(sigmoid(Linear(h, out=40)), out=1), [N, T, 1], [N, T])
    weights = Softmax(Where(known .> 0.0, scores, -4294967295.0) * scale, axis=1)
}

model DeepInterestAmazon(@dtype(:int64) history: [N, T, 2], @dtype(:int64) length: [N], @dtype(:int64) article: [N, 2];
                         articles: int = 63001, categories: int = 801, dim: int = 64,
                         act: enum(:sigmoid, :dice) = :sigmoid) -> (probability: [N], logit: [N]) {
    """
    The authors' code for Amazon Electronics: will the user review this article next? Articles are given as number
    and category, `length` is the number of articles in the history.
    """
    let item = Embedding(; num=articles, dim)
    let category = Embedding(; num=categories, dim)
    past = Concat(item(history[:, :, 0]), category(history[:, :, 1]), axis=2)
    shown = Concat(item(article[:, 0]), category(article[:, 1]), axis=1)
    known = Where(arange(T) .< Unsqueeze(length, axis=1), 1.0, 0.0)
    weights = Attention(shown, past, known; scale=1.0 / sqrt(2.0 * dim))
    interest = Linear(Normed(Sum(past .* Unsqueeze(weights, axis=2), axes=1)), out=2dim)
    h = Linear(Normed(Concat(interest, shown, interest .* shown, axis=1)), out=80)
    h = Linear(Bend(h; act), out=40)
    popularity = Embedding(article[:, 0]; num=articles, dim=1)
    logit = Rearrange(popularity + Linear(Bend(h; act), out=1), [N, 1], [N])
    probability = sigmoid(logit)
}

layer Bend(x: [N, D]; act: enum(:sigmoid, :dice)) -> (y: [N, D]) {
    """The function of the hidden layers. The released Dice has a learned steepness, 0 at first, and a fixed bend at 0."""
    if act == :dice {
        param slope: [D]
        param steepness: [D]
        gate = sigmoid(x .* steepness / sqrt(1.001))
        y = gate .* x + (1.0 - gate) .* x .* slope
    } else {
        y = sigmoid(x)
    }
}

# --- Deep Interest Evolution Network (2018) ---

layer Recurrence(x: [N, T, D], known: [N, T], attention: [N, T]; hidden: int) -> (ys: [N, T, hidden], h: [N, hidden]) {
    """A GRU whose update gate also depends on the attention; with an attention of 0 it is a normal one."""
    let gates = Linear(; out=2hidden)
    let candidate = Linear(; out=hidden)
    h = zeros([N, hidden])
    ys = scan (xt, valid, a) in (x, known, attention), axis=1 {
        (reset, keep) = Split(sigmoid(gates(Concat(xt, h, axis=1))), (hidden, hidden), axis=1)
        keep = keep .* (1.0 - Unsqueeze(a, axis=1))
        next = keep .* h + (1.0 - keep) .* tanh(candidate(Concat(xt, reset .* h, axis=1)))
        inside = Unsqueeze(valid, axis=1)
        h = inside .* next + (1.0 - inside) .* h
        yield inside .* next
    }
}

model DeepInterestEvolution(@dtype(:int64) user: [N], @dtype(:int64) history: [N, T, 2], @dtype(:int64) length: [N],
                            @dtype(:int64) article: [N, 2];
                            users: int = 543060, articles: int = 367983, categories: int = 1601, dim: int = 18)
    -> (click: [N]) {
    """
    DIEN, the authors' code for Amazon Books. A first GRU turns the behaviors into interests; the second follows only
    those that matter for the shown article.
    """
    let item = Embedding(; num=articles, dim)
    let category = Embedding(; num=categories, dim)
    past = Concat(item(history[:, :, 0]), category(history[:, :, 1]), axis=2)
    shown = Concat(item(article[:, 0]), category(article[:, 1]), axis=1)
    known = Where(arange(T) .< Unsqueeze(length, axis=1), 1.0, 0.0)

    (interests, _) = Recurrence(past, known, zeros([N, T]); hidden=2dim)
    weights = Attention(PReLU(Linear(shown, out=2dim)), interests, known)
    (_, evolved) = Recurrence(interests, known, weights; hidden=2dim)

    total = Sum(past, axes=1)
    x = Concat(Embedding(user; num=users, dim), shown, total, shown .* total, evolved, axis=1)
    h = Dice(Linear(Normed(x), out=200); moments=:batch)
    h = Dice(Linear(h, out=80); moments=:batch)
    click = Softmax(Linear(h, out=2), axis=1)[:, 0]
}
```

- **Fidelity:** faithful. `DeepInterestNetwork` is the network of the paper, `DeepInterestAmazon`
  and `DeepInterestEvolution` are the authors' code for DIN and DIEN. We trained our transcription
  of the released DIN for a short time on the authors' data. The export then ranks the reviewed
  article above a random one for 82.9% of the 192,403 test users, exactly as often as the
  transcription, and agrees with it within 2e-6. The authors' log shows 83.8% after a similar number
  of steps and 87.0% at best. The other two models agree with references written after Figure 2 and
  after the code of DIEN, with random weights, within 6e-7.
- **Quirks of the released code**, kept here: the batch normalization is never told that it trains,
  so its mean stays 0 and its variance 1. In DIN, Dice therefore bends at 0, with a learned
  steepness. In DIEN it uses mean and deviation of the present batch, also in use. The sum of the
  history in DIEN includes the zeros that fill up short histories. And the gate of the second GRU
  works differently from the paper: an attention of 0 gives a normal step, not no step.
- **Own choices:** Alibaba's vocabularies are far larger (0.6 billion articles);
  `DeepInterestNetwork` has a million articles, 100,000 shops and 10,000 categories, and thus
  14,579,119 parameters. The product of behavior and ad is taken value by value.
- **Parameters:** `DeepInterestAmazon` has 4,242,267; the code also creates 24.6 million values for
  users, which it never uses. `DeepInterestEvolution` has 16,509,055.
- **Left out:** the extra loss of DIEN, which only acts in training.
- **Std ops:** `sigmoid`, `sqrt`, `Mean`, `BatchNorm`, `Expand`, `Unsqueeze`, `Linear`, `Concat`,
  `Sum`, `Embedding`, `Where`, `Rearrange`, `Softmax`, `arange`, `zeros`, `Split`, `tanh`, `PReLU`.
- **Local layers:** `Dice`, `Normed`, `ActivationUnit`, `Attention`, `Bend` (sigmoid or the released
  Dice) and `Recurrence` (the GRU with attention).
- **ONNX:** all models export with `sinnd-onnx`: 93 nodes for `DeepInterestNetwork`, 75 for
  `DeepInterestAmazon` and 156 for `DeepInterestEvolution`, loops included.

## References

- **Paper:** Guorui Zhou, Chengru Song, Xiaoqiang Zhu, Ying Fan, Han Zhu, Xiao Ma, Yanghui Yan,
  Junqi Jin, Han Li, Kun Gai, "Deep Interest Network for Click-Through Rate Prediction", KDD 2018,
  <https://arxiv.org/abs/1706.06978>
- **Paper (DIEN):** Guorui Zhou, Na Mou, Ying Fan, Qi Pi, Weijie Bian, Chang Zhou, Xiaoqiang Zhu,
  Kun Gai, "Deep Interest Evolution Network for Click-Through Rate Prediction", AAAI 2019,
  <https://arxiv.org/abs/1809.03672>
- **Code:** DIN, <https://github.com/zhougr1993/DeepInterestNetwork>; DIEN,
  <https://github.com/mouna99/dien>
