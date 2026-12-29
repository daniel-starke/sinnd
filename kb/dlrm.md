---
name: DLRM
aliases: [Deep Learning Recommendation Model, DLRM-DCNv2]
authors: [Maxim Naumov, Dheevatsa Mudigere, Hao-Jun Michael Shi, Jianyu Huang, Narayanan Sundaraman, et al.]
organization: [Facebook]
published: 2019-05-31
field: recommendation
fields: [tabular]
tags: [ctr-prediction, embeddings, feature-interactions, dot-product, mlp, recommender-system, ranking, benchmark, multi-hot]
parameters:
  Criteo Kaggle: 540M
  Criteo Terabyte (released, 64 values per row): 3.1B
  DLRM-DCNv2 (MLPerf): 26.2B
license: MIT (code), CC-BY-NC-2.0 (released weights)
sinnd: faithful
---

# DLRM

DLRM is Facebook's open model for predicting clicks. Numbers go through a small network, categories
through large embedding tables, and the dot products of all pairs of these vectors go into a second
network. It serves above all as a benchmark for the hardware and software of recommenders.

## Purpose and applications

Recommenders spend their resources differently from networks for images or language. Almost all
weights lie in embedding tables, which can be far larger than the memory of one accelerator, while
the layers that compute are small. Reading a few rows from huge tables limits the speed more than
arithmetic does.

Facebook published DLRM so that such models can be studied, compared and used to develop computers
for them. In 2020 the company wrote that models of this kind make up more than half of the training
in its data centers. DLRM is part of the MLPerf benchmarks, since June 2023 in a second version with
26 billion parameters.

## Key innovations

- **Structured pairs**: as in a factorization machine, two features interact only through the dot
  product of their vectors. The second network gets one number per pair instead of all vectors,
  which keeps it small.
- **Numbers as one more vector**: all numbers together pass a network and become a vector of the
  same length as the embeddings. It takes part in the dot products.
- **Split by kind** (system): the embedding tables are spread over devices, each holding some of
  them, while the networks are copied to every device. The vectors are exchanged in between.
- **An open benchmark**: code in PyTorch and Caffe2, with generators for random and artificial data
  that imitate real access patterns.

## Architecture

Reference variant: the model for the Kaggle data of Criteo, with 13 numbers and 26 categories.

| Stage | Operation | Output shape |
|---|---|---|
| Input | numbers, one row number per category | `[N, 13]`, `[N, 26]` |
| Lower network | ReLU layers with 512, 256, 64 and 16 units | `[N, 16]` |
| Embeddings | one table per category, 16 values per row | `[N, 26, 16]` |
| Pairs | dot products of all 27 vectors with each other | `[N, 351]` |
| Joined | output of the lower network and all pairs | `[N, 367]` |
| Upper network | ReLU layers with 512 and 256 units | `[N, 256]` |
| Output | linear unit, sigmoid | `[N]` |

The tables have between 3 and 10,131,227 rows, 33.8 million together. They hold 99.9% of the
weights.

**The second version** (DLRM-DCNv2) has 128 values per row. A category may have several values, up
to 100, whose vectors are added. All vectors side by side pass three cross layers of
[DCN-V2](deep-cross-network.md) with rank 512 instead of the dot products, and then ReLU layers with
1,024, 1,024, 512 and 256 units.

## Features

- **Input:** numbers and categories, also lists of categories.
- **Output:** the probability of a click.
- **Settings:** sizes of all tables and layers, dot products or plain joining, and tables that are
  compressed.
- **Checkpoints:** two models for the Terabyte data of Criteo, with 64 and 128 values per row (12.6
  and 96 GB), not for commercial use.

## Compute and data

- **Training data:** Criteo Kaggle (seven days, about 45 million records) and Criteo Terabyte (24
  days). MLPerf uses the Terabyte data; for the second version, lists were made artificially from
  the single categories.
- **Training:** one pass over the data with gradient descent or Adagrad.
- **Kaggle:** accuracy of about 79%, slightly better than a [DCN](deep-cross-network.md) of the same
  size, both without much tuning.
- **Terabyte:** the released model with 64 values reaches 81.1% accuracy on its test data, according
  to the file.
- **MLPerf:** the second version has to reach an area under the ROC curve of about 0.803.
- **Other authors** (DCN-V2, 2020, Criteo, all models tuned alike): 0.8092, a plain deep network
  0.8098.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| DLRM with 128 values | 2020 | longer vectors, Terabyte data; the first version in MLPerf | — |
| DLRM-DCNv2 | 2023 | cross layers, lists of categories | — |
| Compressed tables | 2019 | several rows share weights, or rare rows get shorter vectors | — |
| DeepFM | 2017 | adds the pairs up, and the deep network sees all vectors | [DeepFM](deepfm.md) |
| Deep & Cross Network | 2017 | cross layers over single values | [DCN](deep-cross-network.md) |
| HSTU | 2024 | reads the actions of a user as a sequence instead of prepared features | [HSTU](hstu.md) |

## Lineage

- **Predecessors:** factorization machines (2010), [Wide & Deep](wide-and-deep.md),
  [Neural Collaborative Filtering](neural-collaborative-filtering.md), [DeepFM](deepfm.md),
  [DCN](deep-cross-network.md).
- **Successors:** DLRM-DCNv2 (2023) and the library TorchRec, which grew around such models.
  [HSTU](hstu.md) wants to replace this kind of model.

## Strengths and weaknesses

### Strengths

- Simple, open and with released weights.
- Shows the load of real recommenders: huge tables, little arithmetic.
- Dot products keep the upper network small.
- Sizes from a laptop to thousands of gigabytes with the same code.

### Weaknesses

- Not more accurate than other models on public data.
- Only pairs are explicit; combinations of three and more are left to the upper network.
- The number of pairs grows with the square of the number of features.
- Ignores the order of past actions; features have to be prepared by hand.

## SiNND

```sinnd
import std.nn

layer HiddenLayers(x: [N, I]; widths: (int...)) -> (y: [N, _]) {
    """Linear layers, each followed by ReLU."""
    y = x
    for width in widths {
        y = ReLU(Linear(y; out=width))
    }
}

layer Click(x: [N, I]) -> (probability: [N]) {
    """The probability of a click."""
    probability = Rearrange(sigmoid(Linear(x; out=1)), [N, 1], [N])
}

model DLRM(numbers: [N, 13], @dtype(:int64) ids: [N, 26];
           sizes: (int...) = (1460, 583, 10131227, 2202608, 305, 24, 12517, 633, 3, 93145, 5683, 8351593, 3194,
                              27, 14992, 5461306, 10, 5652, 2173, 4, 7046547, 18, 15, 286181, 105, 142572),
           bottom: (int...) = (512, 256, 64, 16), top: (int...) = (512, 256), dim: int = 16) -> (probability: [N]) {
    """
    Predicts a click from 13 numbers and 26 categories (Figure 1), here for the Kaggle data of Criteo. Every category
    has a table of its own; `ids` are its rows.
    """
    dense = HiddenLayers(numbers; widths=bottom)
    vectors = for f in 0:26 {
        yield Embedding(ids[:, f]; num=sizes[f], dim)
    }
    all = Stack(dense, vectors..., axis=1)
    products = all * all'
    pairs = for i in 1:27 {
        yield products[:, i, 0:i]
    }
    probability = Click(HiddenLayers(Concat(dense, pairs..., axis=1); widths=top))
}

layer LowRankCross(x0: [N, D], x: [N, D]; rank: int) -> (y: [N, D]) {
    """A cross layer of DCN-V2 whose matrix is a product of two narrow ones."""
    y = x0 .* Linear(Linear(x; out=rank, use_bias=false); out=D) + x
}

model DLRMv2(numbers: [N, 13], @dtype(:int64) ids: [N, sum(lists)];
             sizes: (int...) = (40000000, 39060, 17295, 7424, 20265, 3, 7122, 1543, 63, 40000000, 3067956, 405282, 10,
                                2209, 11938, 155, 4, 976, 14, 40000000, 40000000, 40000000, 590152, 12973, 108, 36),
             lists: (int...) = (3, 2, 1, 2, 6, 1, 1, 1, 1, 7, 3, 8, 1, 6, 9, 5, 1, 1, 1, 12, 100, 27, 10, 3, 1, 1),
             dim: int = 128, bottom: (int...) = (512, 256, 128), top: (int...) = (1024, 1024, 512, 256),
             layers: int = 3, rank: int = 512) -> (probability: [N]) {
    """
    The version of the MLPerf benchmark since 2023: a category may have several values, whose vectors are added, and
    cross layers replace the dot products. `ids` holds the lists of all categories one after the other.
    """
    dense = HiddenLayers(numbers; widths=bottom)
    parts = Split(ids, lists, axis=1)
    vectors = for f in 0:26 {
        yield Sum(Embedding(parts[f]; num=sizes[f], dim), axes=1)
    }
    x0 = Concat(dense, vectors..., axis=1)
    x = x0
    for l in 0:layers {
        x = LowRankCross(x0, x; rank)
    }
    probability = Click(HiddenLayers(x; widths=top))
}
```

- **Fidelity:** faithful. `DLRM` has the sizes of the paper and of the authors' script for the
  Kaggle data. We checked it with the released weights for the Terabyte data
  (`dim=64, bottom=(512, 256, 64), top=(512, 512, 256)`): with all dense layers and the first 500
  rows of each table, 403 random inputs give the same probability as our transcription of the
  authors' code within 4e-7. `DLRMv2` has the sizes of the MLPerf script and agrees with a
  transcription of TorchRec's `DLRM_DCN` with random weights.
- **Parameters:** `DLRM` has 540,677,217, as stated in the paper (540M). The released Terabyte model
  has 3,144,845,185, `DLRMv2` 26,151,671,809.
- **Left out:** the preparation of the data. The authors take the logarithm of each number plus 1
  and number the values of each category.
- **Std ops:** `ReLU`, `Linear`, `Rearrange`, `sigmoid`, `Embedding`, `Stack`, `Concat`, `Split`,
  `Sum`.
- **Local layers:** `HiddenLayers`, `Click` and `LowRankCross`.
- **ONNX:** both models export with `sinnd-onnx`: `DLRM` has 265 nodes, `DLRMv2` 99. At the default
  sizes the weights have to be inputs or lie in a data file.

## References

- **Paper:** Maxim Naumov, Dheevatsa Mudigere, Hao-Jun Michael Shi, Jianyu Huang, Narayanan
  Sundaraman, Jongsoo Park, Xiaodong Wang, Udit Gupta, Carole-Jean Wu, Alisson G. Azzolini, Dmytro
  Dzhulgakov, Andrey Mallevich, Ilia Cherniavskii, Yinghai Lu, Raghuraman Krishnamoorthi, Ansha Yu,
  Volodymyr Kondratenko, Stephanie Pereira, Xianjie Chen, Wenlin Chen, Vijay Rao, Bill Jia, Liang
  Xiong, Misha Smelyanskiy, "Deep Learning Recommendation Model for Personalization and
  Recommendation Systems", arXiv, 2019, <https://arxiv.org/abs/1906.00091>
- **Code and weights:** <https://github.com/facebookresearch/dlrm>
- **Reference implementation:** second version,
  <https://github.com/facebookresearch/dlrm/tree/main/torchrec_dlrm>; TorchRec,
  <https://github.com/pytorch/torchrec/blob/main/torchrec/models/dlrm.py>
- **Further reading:** Maxim Naumov et al., "Deep Learning Training in Facebook Data Centers: Design
  of Scale-up and Scale-out Systems", arXiv, 2020, <https://arxiv.org/abs/2003.09518>
