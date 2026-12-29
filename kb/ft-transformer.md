---
name: FT-Transformer
aliases: [Feature Tokenizer Transformer, FT-T]
authors: [Yury Gorishniy, Ivan Rubachev, Valentin Khrulkov, Artem Babenko]
organization: [Yandex, Moscow Institute of Physics and Technology, Higher School of Economics]
published: 2021-06-22
venue: NeurIPS 2021
field: tabular
tags: [tabular, transformer, feature-tokenizer, attention, cls-token, pre-norm, reglu, resnet, benchmark]
parameters:
  FT-Transformer (default, Adult): 0.92M
  FT-Transformer (tuned, Adult): 3.8M
  ResNet for tables (tuned, Adult): 8.0M
license: Apache-2.0
sinnd: faithful
---

# FT-Transformer

The FT-Transformer turns every column of a table into a token and lets a Transformer work on the
tokens of one row. In a comparison with equal tuning it was the best network on most tables. The
same paper shows that a simple ResNet is a strong baseline.

## Purpose and applications

Many networks for tables had been proposed, each tested on other data and with other settings, so
nobody knew which to use. The authors compared them on eleven public tables with the same
preprocessing and the same effort for tuning. They added two simple models: a ResNet made of linear
layers, and a Transformer.

The FT-Transformer is meant for classification and regression on tables with up to a few hundred
columns. It is a common baseline for new networks for tables. Boosted trees remain the alternative:
the paper finds no model that is best everywhere.

## Key innovations

- **Feature tokenizer**: every column gets a token. A number is multiplied with a learned vector, a
  category picks a row of a table, and each column adds its own bias. Without these biases the
  results get worse on most tables.
- **[CLS] token**: a learned token in front collects what matters. Only its final state is used for
  the prediction.
- **No normalization at the very start**: the layers normalize their input (pre-norm), but the first
  attention does not. The authors found this necessary for good results.
- **A ResNet for tables**: blocks with batch normalization, two linear layers and ReLU next to a
  shortcut. No other earlier network beats it consistently.

## Architecture

Reference variant: the default configuration for the census data (Adult) with 6 numbers and 8
categories.

| Stage | Operation | Output shape |
|---|---|---|
| Input | numbers, categories | `[N, 6]`, `[N, 8]` |
| Tokenizer | one token per column, [CLS] in front | `[N, 15, 192]` |
| 3 blocks | attention with 8 heads, then a gated network with 256 hidden values | `[N, 15, 192]` |
| Output | [CLS] token through layer normalization, ReLU and a linear layer | `[N, 1]` |

The gated network (ReGLU) computes two times 256 values and multiplies one half with the ReLU of the
other. There are no positions: the vectors of the columns already tell them apart.

**TabTransformer** (2020) is the older idea. Only the categories become tokens; an eighth of each
token names the column. Six layers with 32 values and 8 heads work on them. The results are joined
with the normalized numbers and go through a network whose layers have 4 and 2 times as many units
as its input has values.

**The ResNet** gets the numbers and the embeddings of the categories side by side.

## Features

- **Input:** numbers and categories. The authors bring the numbers into the shape of a normal
  distribution first (quantile transformation).
- **Output:** one or several numbers, or classes.
- **Defaults:** 1 to 6 blocks with set widths from 96 to 384. An ensemble with default settings is
  about as good as a tuned one.
- **Importance of columns:** the average attention of the [CLS] token gives a ranking that agrees
  well with much more expensive tests (rank correlation 0.77 to 0.92).
- **Many columns:** the cost of attention grows with the square of the number of columns. For the
  table with 2,000 columns the authors shorten keys and values as in [Linformer](linformer.md).
- **Checkpoints:** none; the model is trained anew for each table.

## Compute and data

- **Data:** eleven tables with 20,640 to 1.2 million rows and 8 to 2,000 columns.
- **Training cost:** 128 seconds for Adult and 12,712 for Yahoo with 699 columns, on one V100. The
  ResNet needs 144 and 923.
- **Average rank among nine networks**, each tuned: FT-Transformer 1.8, ResNet 3.3, NODE 3.9, DCN-V2
  4.7, plain network 4.8, AutoInt 5.7, SNN 6.4, TabNet 7.5.
- **Adult**, accuracy: 0.859 tuned, 0.857 with default settings; ResNet 0.854. An ensemble has
  0.860, tuned CatBoost 0.874.
- **Against boosted trees**, ensembles, both tuned: better on 7 of 11 tables, worse on the other
  four, clearly so on California Housing, Adult and Yahoo.
- **TabTransformer**, area under the ROC curve, average over 15 tables: 82.8%, plain network 81.8%,
  boosted trees 82.9%, TabNet 77.1%.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| AutoInt | 2018 | attention between columns, but no bias per column, no [CLS] token and another kind of layer | — |
| TabTransformer | 2020 | only categories become tokens, normalization after each layer | — |
| SAINT | 2021 | attention between rows as well | — |
| ResNet for tables | 2021 | linear layers with shortcuts, from the same paper | — |
| Embeddings for numbers | 2022 | the same authors turn numbers into tokens with intervals or sine waves | — |
| TabPFN | 2022 | learns from artificial tables once and then reads a new table as context | [TabPFN](tabpfn.md) |

## Lineage

- **Predecessors:** the [Transformer](transformer.md), the [CLS] token of [BERT](bert.md), AutoInt,
  TabTransformer; for the baseline [ResNet](resnet.md).
- **Successors:** better embeddings for numbers (2022) by the same authors, and [TabPFN](tabpfn.md),
  whose second version also gives each group of columns a token.

## Strengths and weaknesses

### Strengths

- Good on very different tables; in the paper's tests it is never far behind the best network.
- Good default settings that need no tuning.
- Treats numbers and categories alike.
- Standard parts that every library has.

### Weaknesses

- Slower to train than a ResNet, on tables with many columns by far.
- Tuned boosted trees are still better on some tables and much cheaper.
- Trained from scratch for each table, so small tables remain hard.
- Rows are seen one by one; the model cannot look up similar rows.

## SiNND

```sinnd
import std.nn

# --- FT-Transformer ---

layer FeatureTokenizer(numbers: [N, K], categories: [N, C]; sizes: (int...), dim: int) -> (tokens: [N, 1 + K + C, dim]) {
    """One token per feature: a number times a vector or a row of a table, plus a bias. [CLS] comes first."""
    param cls: [dim]
    param weight: [K, dim]
    param bias: [K + C, dim]
    looked_up = for i in 0:C {
        yield Embedding(categories[:, i]; num=sizes[i], dim)
    }
    features = Concat(Unsqueeze(numbers; axis=2) .* weight, Stack(looked_up..., axis=1), axis=1) .+ bias
    tokens = Concat(Expand(cls, [N, 1, dim]), features, axis=1)
}

layer Block(x: [N, T, D]; heads: int, hidden: int, first: bool) -> (y: [N, T, D]) {
    """Attention and a gated network, each with the normalization before it. The very first one is left out."""
    if first {
        h = x + MultiHeadAttention(x; heads)
    } else {
        h = x + MultiHeadAttention(LayerNorm(x); heads)
    }
    (value, gate) = Split(Linear(LayerNorm(h); out=2 * hidden), (hidden, hidden), axis=2)
    y = h + Linear(value .* ReLU(gate); out=D)
}

model FTTransformer(numbers: [N, K], @dtype(:int64) categories: [N, C];
                    K: int = 6, sizes: (int...) = (9, 16, 7, 15, 6, 5, 2, 42), C: int = len(sizes), dim: int = 192,
                    heads: int = 8, layers: int = 3, hidden: int = floor(dim * 4 / 3), outputs: int = 1)
    -> (y: [N, outputs]) {
    """The default configuration, for the 6 numbers and 8 categories of the census data (Adult)."""
    x = FeatureTokenizer(numbers, categories; sizes, dim)
    for l in 0:layers {
        x = Block(x; heads, hidden, first=l == 0)
    }
    y = Linear(ReLU(LayerNorm(x[:, 0])); out=outputs)
}

# --- TabTransformer ---

layer ColumnEmbedding(categories: [N, C]; sizes: (int...), dim: int, shared: int) -> (tokens: [N, C, dim]) {
    """The first values name the column, the others the category. Each column has one more row for missing values."""
    param columns: [C, shared]
    values = for i in 0:C {
        yield Embedding(categories[:, i]; num=sizes[i] + 1, dim=dim - shared)
    }
    tokens = Concat(Expand(columns, [N, C, shared]), Stack(values..., axis=1), axis=2)
}

layer PostNormBlock(x: [N, T, D]; heads: int) -> (y: [N, T, D]) {
    """A layer of the original Transformer: the normalization follows each shortcut."""
    h = LayerNorm(x + MultiHeadAttention(x; heads))
    y = LayerNorm(h + MLP(h; act=ReLU))
}

layer SELU(x: [S...]) -> (y: [S...]) {
    """A scaled ELU that keeps mean and variance near 0 and 1."""
    y = 1.0507009873554805 * ELU(x; alpha=1.6732632423543772)
}

model TabTransformer(numbers: [N, K], @dtype(:int64) categories: [N, C];
                     K: int = 6, sizes: (int...) = (9, 16, 7, 15, 6, 5, 2, 42), C: int = len(sizes), dim: int = 32,
                     shared: int = dim ÷ 8, heads: int = 8, layers: int = 6)
    -> (y: [N, 1], contextual: [N, C, dim]) {
    """Attention among the categories only; the numbers join them in front of the last network."""
    x = ColumnEmbedding(categories; sizes, dim, shared)
    for l in 0:layers {
        x = PostNormBlock(x; heads)
    }
    contextual = x
    h = Concat(Rearrange(x, [N, C, D], [N, (C, D)]), LayerNorm(numbers), axis=1)
    let width = C * dim + K
    h = BatchNorm(SELU(Linear(h; out=4 * width)))
    h = BatchNorm(SELU(Linear(h; out=2 * width)))
    y = Linear(h; out=1)
}

# --- ResNet for tables ---

layer ResidualBlock(x: [N, D]; hidden: int) -> (y: [N, D]) {
    """Two linear layers with the normalization in front, next to a shortcut."""
    y = x + Linear(ReLU(Linear(BatchNorm(x); out=hidden)); out=D)
}

model TabularResNet(numbers: [N, K], @dtype(:int64) categories: [N, C];
                    K: int = 6, sizes: (int...) = (9, 16, 7, 15, 6, 5, 2, 42), C: int = len(sizes),
                    embedding: int = 348, dim: int = 339, hidden: int = 1296, layers: int = 8, outputs: int = 1)
    -> (y: [N, outputs]) {
    """The strong baseline of the same paper, with the released sizes for the census data."""
    looked_up = for i in 0:C {
        yield Embedding(categories[:, i]; num=sizes[i], dim=embedding)
    }
    x = Linear(Concat(numbers, looked_up..., axis=1); out=dim)
    for l in 0:layers {
        x = ResidualBlock(x; hidden)
    }
    y = Linear(ReLU(BatchNorm(x)); out=outputs)
}
```

- **Fidelity:** faithful. `FTTransformer` is the default model of the authors' package with 915,265
  parameters. We trained it on the census data with the paper's settings: 85.84% of the 16,281 test
  rows are right (paper: 85.7% for the default model), and the export gives the same outputs within
  5e-6. `TabularResNet` has the 8,030,671 parameters of the authors' tuned model for the same data;
  with random weights it agrees with their package within 3e-7.
- **255 or 256:** the hidden width is 4/3 of 192. In the authors' experiments rounding made this 255
  values, which gives the 929K parameters that the paper states for 100 numbers. Their later package
  has 256, and so has the block.
- **TabTransformer:** no code was released by its authors. The block follows the paper and agrees
  with a reference built from PyTorch's own Transformer layers within 5e-7. The paper does not name
  the activation inside the Transformer; the block takes ReLU. With the columns of the census data
  it has 908,317 parameters.
- **Left out:** dropout, the transformation of the numbers, and the shortened keys and values for
  very wide tables.
- **Std ops:** `Embedding`, `Concat`, `Unsqueeze`, `Stack`, `Expand`, `MultiHeadAttention`,
  `LayerNorm`, `Split`, `Linear`, `ReLU`, `MLP`, `ELU`, `Rearrange`, `BatchNorm`.
- **Local layers:** `FeatureTokenizer`, `Block`, `ColumnEmbedding`, `PostNormBlock`, `SELU` and
  `ResidualBlock`.
- **ONNX:** all models export with `sinnd-onnx`: `FTTransformer` has 118 nodes, `TabTransformer`
  174, `TabularResNet` 96.

## References

- **Paper:** Yury Gorishniy, Ivan Rubachev, Valentin Khrulkov, Artem Babenko, "Revisiting Deep
  Learning Models for Tabular Data", NeurIPS 2021, <https://arxiv.org/abs/2106.11959>
- **Paper (TabTransformer):** Xin Huang, Ashish Khetan, Milan Cvitkovic, Zohar Karnin,
  "TabTransformer: Tabular Data Modeling Using Contextual Embeddings", 2020,
  <https://arxiv.org/abs/2012.06678>
- **Code:** <https://github.com/yandex-research/rtdl-revisiting-models>
- **Reference implementation:** package `rtdl_revisiting_models`,
  <https://github.com/yandex-research/rtdl-revisiting-models/tree/main/package>
- **Further reading:** Weiping Song et al., "AutoInt: Automatic Feature Interaction Learning via
  Self-Attentive Neural Networks", CIKM 2019, <https://arxiv.org/abs/1810.11921>; Yury Gorishniy,
  Ivan Rubachev, Artem Babenko, "On Embeddings for Numerical Features in Tabular Deep Learning",
  NeurIPS 2022, <https://arxiv.org/abs/2203.05556>
