---
name: ELECTRA
aliases: [Efficiently Learning an Encoder that Classifies Token Replacements Accurately]
authors: [Kevin Clark, Minh-Thang Luong, Quoc V. Le, Christopher D. Manning]
organization: [Stanford University, Google Brain]
published: 2020-03-23
venue: ICLR 2020
field: language
fields: [language/embedding]
tags: [transformer, self-attention, encoder, pre-training, replaced-token-detection, discriminator, masked-language-model, wordpiece, sample-efficiency]
parameters:
  ELECTRA-Small: 14M
  ELECTRA-Base: 110M
  ELECTRA-Large: 335M
compute:
  ELECTRA-Small: 3.7 GFLOPs @ 128 tokens
  ELECTRA-Base: 29 GFLOPs @ 128 tokens
license: Apache-2.0
sinnd: faithful
---

# ELECTRA

ELECTRA pre-trains a Transformer encoder to find replaced tokens: a small masked language model
fills masked places with plausible tokens, and the encoder decides for every token whether it is
original. Since it learns from all tokens and not only from the 15% that are masked, the same
training compute gives better representations. A model of 14M parameters, trained for four days on
one GPU, beats [GPT](gpt.md) on GLUE.

## Purpose and applications

A masked language model like [BERT](bert.md) learns only from the 15% of the tokens that it has to
predict; the others are just context. ELECTRA keeps the encoder and the fine-tuning of BERT but
changes the task of the pre-training. A small generator, itself a masked language model, fills the
masked places with samples from its predictions. The discriminator, which is the model that is kept,
reads the resulting text and scores every token as original or replaced. It never sees a `[MASK]`
token, so its inputs look alike in pre-training and fine-tuning.

The setup resembles a [GAN](gan.md), but the generator is trained with maximum likelihood and not to
fool the discriminator, since the gradient cannot pass through sampled tokens. Trained adversarially
with reinforcement learning, the generator predicts masked tokens worse and the result falls behind
(§3.4). The discriminator is fine-tuned like BERT for classification, question answering and
tagging.

## Key innovations

- **Replaced token detection**: a binary decision for every token instead of a prediction over the
  vocabulary for a few. In the ablation of §3.8 a discriminator that learns only from the masked 15%
  of the tokens gets 82.4 on the GLUE dev set instead of 85.0, about as much as BERT with 82.2.
- **A small generator**: a quarter to half of the size of the discriminator works best (§3.2). A
  larger one takes compute, and the paper suspects that its samples make the task too hard.
- **Shared embeddings**: generator and discriminator use the same token and position embeddings,
  since the generator learns them well; sharing raises GLUE from 83.6 to 84.3, and sharing all
  weights, with networks of equal size, only to 84.4.
- **Correct samples count as original**: if the generator draws the original token, it is labeled as
  such, which works better than labeling every sample as fake.

## Architecture

Both networks are encoders of [BERT](bert.md): the sum of token, position and segment embeddings
with layer normalization, then layers of self-attention and a feed-forward network of width `4H`,
each followed by the residual sum and layer normalization. They share the embeddings. The generator
of the base model has 12 layers of width 256 with 4 heads; a linear layer projects the embeddings of
width 768 to it. Its output layer is that of BERT: a linear layer back to 768 with GELU and layer
normalization, then the transposed embedding table with a bias. At the masked places a token is
drawn from its softmax, in the official code by adding Gumbel noise to the scores. The discriminator
has 12 layers of width 768 with 12 heads and an output of two linear layers with GELU in between,
without normalization, which gives one score per token. Reference variant: ELECTRA-Base.

| Stage | Operation | Output shape |
|---|---|---|
| Input | text with `[MASK]` tokens, segment ids, padding mask | `[N, T]` each, `T ≤ 512` |
| Embedding | token + position + segment, layer normalization, shared | `[N, T, 768]` |
| Generator | linear to 256, 12 layers with 4 heads, output layer of BERT | `[N, T, 30522]` |
| Sampling | a token of the softmax at every `[MASK]` | `[N, T]` |
| Embedding | the same embeddings for the filled text | `[N, T, 768]` |
| Discriminator | 12 layers with 12 heads | `[N, T, 768]` |
| Output | linear, GELU, linear | `[N, T]` |

## Features

- After pre-training only the discriminator is kept. It has the size and the cost of a BERT and is
  fine-tuned in the same way with one new output layer.
- An encoder with at most 512 tokens of context (128 for the first small model).
- Released weights in three sizes (14M, 110M and 335M parameters) for uncased English with the
  vocabulary of BERT. They are the models that the paper calls ELECTRA-Small++, ELECTRA-Base++ and
  ELECTRA-1.75M, which were trained longer than those of its comparisons.
- The small model can be pre-trained on a single GPU.

## Compute and data

- **Training data:** Wikipedia and BooksCorpus with 3.3 billion tokens for the small and base
  models, like BERT; the data of XLNet, 33 billion tokens with ClueWeb, CommonCrawl and Gigaword,
  for the large model and the released ones.
- **Training cost:** ELECTRA-Small: 1.4 · 10^18 FLOPs, 4 days on one V100. ELECTRA-Base: 766,000
  steps with batches of 256, 6.4 · 10^19 FLOPs, 4 days on 16 TPUv3, as much as BERT-Base.
  ELECTRA-Large: 7.1 · 10^20 FLOPs for 400,000 steps with batches of 2048, less than a quarter of
  RoBERTa or XLNet, and 3.1 · 10^21 for 1.75M steps.
- **Results:** average on the GLUE dev set: 79.9 (small) against 75.1 for a BERT of the same size
  and 78.8 for GPT; 85.1 (base) against 82.2 for BERT-Base and 84.0 for BERT-Large; 89.0 (large,
  400,000 steps) and 89.5 (1.75M steps) against 88.9 for RoBERTa and 89.1 for XLNet. SQuAD 2.0 test:
  exact match 88.7 and F1 91.4 for the large model, the state of the art at the time.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| ELECTRA-Small | 2020 | 12 layers of width 256 with 4 heads, embeddings of width 128; the released one was trained with a generator of full width | — |
| ELECTRA-Large | 2020 | 24 layers of width 1024 with 16 heads, generator of a quarter of the size, 25% of the tokens masked | — |
| Electric | 2020 | An energy-based model that also scores how likely a token is in its place; generator from two one-directional models | — |
| DeBERTaV3 | 2021 | Replaced token detection for DeBERTa; the discriminator no longer changes the shared embeddings directly | [DeBERTa](deberta.md) |
| BERT | 2018 | Predicts the masked tokens themselves | [BERT](bert.md) |
| XLNet | 2019 | Predicts tokens in random orders | [XLNet](xlnet.md) |

## Lineage

- **Predecessors:** [BERT](bert.md) (architecture, data and fine-tuning), [GAN](gan.md) (generator
  and discriminator), [word2vec](word2vec.md) with negative sampling (telling real words from
  sampled ones), MaskGAN (Fedus et al. 2018; filling in masked text adversarially).
- **Successors:** Electric and DeBERTaV3 (see [DeBERTa](deberta.md)).

## Strengths and weaknesses

### Strengths

- Learns from every token: with the compute of BERT-Base the base model scores higher on GLUE than
  BERT-Large with three times the parameters.
- The large advantage at small compute makes pre-training possible with one GPU.
- No difference between the inputs of pre-training and fine-tuning.
- Drop-in replacement for BERT with the same architecture and vocabulary.

### Weaknesses

- Two networks have to be trained, so a step costs more than for a masked language model of the same
  size.
- The kept model cannot fill in words or score how likely a text is; Electric was made for that.
- More settings to tune: size of the generator, share of masked tokens, weight of the two losses (50
  for the discriminator).
- At most 512 tokens, with quadratic attention.

## SiNND

```sinnd
import std.nn

layer Embeddings(@dtype(:int64) ids: [N, T], @dtype(:int64) types: [N, T], words: [V, E];
                 positions: int) -> (y: [N, T, E]) {
    """The embeddings of the token, its position and its segment, normalized as in BERT."""
    y = Gather(words, ids) .+ Embedding(arange(T); num=positions, dim=E) .+ Embedding(types; num=2, dim=E)
    y = LayerNorm(y, eps=1e-12)
}

layer EncoderLayer(x: [N, T, D], bias: [N, 1, T, T]; heads: int, hidden: int) -> (y: [N, T, D]) {
    """The block of BERT: self-attention and a feed-forward network, normalized after each residual."""
    x = LayerNorm(x + MultiHeadAttention(x; mask=bias, heads), eps=1e-12)
    y = LayerNorm(x + MLP(x; hidden), eps=1e-12)
}

layer Encoder(x: [N, T, E], @dtype(:int64) mask: [N, T]; dim: int, layers: int, heads: int)
    -> (y: [N, T, dim]) {
    """
    Transformer layers with feed-forward networks of width `4 dim`; embeddings of another width
    are projected first. Tokens with `mask` 0 are padding, which nothing attends to.
    """
    if E == dim {
        y = x
    } else {
        y = Linear(x; out=dim)
    }
    bias = Expand(Where(Unsqueeze(Unsqueeze(mask, axis=1), axis=1) .== 0, -inf, 0.0), [N, 1, T, T])
    for i in 0:layers {
        y = EncoderLayer(y, bias; heads, hidden=4dim)
    }
}

layer Discriminator(x: [N, T, E], @dtype(:int64) mask: [N, T]; dim: int, layers: int, heads: int)
    -> (logits: [N, T]) {
    """Scores every token: positive if it looks replaced (paper §2)."""
    y = Encoder(x, mask; dim, layers, heads)
    logits = Linear(GELU(Linear(y, out=dim)), out=1)[:, :, 0]
}

layer Generator(x: [N, T, E], @dtype(:int64) mask: [N, T], words: [V, E]; dim: int, layers: int,
                heads: int) -> (logits: [N, T, V]) {
    """A small masked language model whose output layer is the embedding table."""
    param output_bias: [V]
    y = Encoder(x, mask; dim, layers, heads)
    logits = LayerNorm(GELU(Linear(y, out=E)), eps=1e-12) * words' .+ output_bias
}

model ELECTRA(@dtype(:int64) ids: [N, T], @dtype(:int64) types: [N, T], @dtype(:int64) mask: [N, T];
              vocab: int = 30522, embed: int = 768, dim: int = 768, layers: int = 12,
              heads: int = 12, positions: int = 512) -> (logits: [N, T]) {
    """ELECTRA-Base, the discriminator, which is the network that is fine-tuned and used."""
    param words: [vocab, embed]
    logits = Discriminator(Embeddings(ids, types, words; positions), mask; dim, layers, heads)
}

model ELECTRAPretraining(@dtype(:int64) ids: [N, T], @dtype(:int64) types: [N, T],
                         @dtype(:int64) mask: [N, T]; vocab: int = 30522, embed: int = 768,
                         dim: int = 768, layers: int = 12, heads: int = 12,
                         generator_dim: int = 256, generator_heads: int = 4,
                         positions: int = 512, masked: int = 103)
    -> (mlm: [N, T, vocab], corrupted: [N, T], logits: [N, T]) {
    """
    Replaced token detection (paper, Figure 2): the generator fills the [MASK] tokens of `ids`
    with samples of its distribution, and the discriminator scores the `corrupted` text. Both
    networks read the same embeddings.
    """
    param words: [vocab, embed]
    let embeddings = Embeddings(; positions)
    mlm = Generator(embeddings(ids, types, words), mask, words; dim=generator_dim, layers, heads=generator_heads)
    noise = -log(-log(random_uniform_like(mlm) + 1e-9) + 1e-9)          # Gumbel noise
    corrupted = Where(ids .== masked, ArgMax(mlm + noise, axis=-1), ids)
    logits = Discriminator(embeddings(corrupted, types, words), mask; dim, layers, heads)
}
```

- **Fidelity:** faithful: ELECTRA-Base with its generator and the sampling between them. `ELECTRA`
  has 109,483,009 parameters and `ELECTRAPretraining` 119,386,427, since the generator adds only
  9.9M to the shared embeddings; the released generator file has a copy of the embeddings and of the
  output layer (57,181,498 values). `embed=128, dim=256, heads=4` gives ELECTRA-Small,
  `embed=1024, dim=1024, layers=24, heads=16` ELECTRA-Large. The block computes the generator scores
  for all tokens, the official code only for the masked ones. Left out: the choice of the masked
  tokens, dropout, the losses and the tokenizer.
- **Std ops:** `Gather`, `Embedding`, `arange`, `LayerNorm`, `MultiHeadAttention`, `MLP`, `Linear`,
  `Expand`, `Where`, `Unsqueeze`, `GELU`, `log`, `random_uniform_like`, `ArgMax`.
- **Local layers:** `Embeddings`, `EncoderLayer`, `Encoder`, `Discriminator`, `Generator`.
- **ONNX:** both models export with `sinnd-onnx` (247 and 498 nodes; the noise is a
  `RandomUniformLike`). With the released weights the scores agree with `transformers` within 5e-5
  for up to 128 tokens with padding; in the pre-training model, run with given noise on up to 64
  tokens, those of both networks agree within 7e-5 and the sampled texts are equal. In *"the chef
  [MASK] the meal"* the generator draws words like *"prepared"*, *"provided"* or *"hosts"*.

## References

- **Paper:** Kevin Clark, Minh-Thang Luong, Quoc V. Le, Christopher D. Manning, "ELECTRA:
  Pre-training Text Encoders as Discriminators Rather Than Generators", ICLR 2020.
  <https://arxiv.org/abs/2003.10555>
- **Code:** <https://github.com/google-research/electra>
- **Reference implementation:** `ElectraForPreTraining` and `ElectraForMaskedLM` in Hugging Face
  `transformers` with the released weights
  <https://huggingface.co/google/electra-base-discriminator>
- **Further reading:** Kevin Clark, Minh-Thang Luong, Quoc V. Le, Christopher D. Manning,
  "Pre-Training Transformers as Energy-Based Cloze Models" (Electric), EMNLP 2020
  <https://aclanthology.org/2020.emnlp-main.20/>; Pengcheng He, Jianfeng Gao, Weizhu Chen,
  "DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled
  Embedding Sharing", 2021 <https://arxiv.org/abs/2111.09543>
