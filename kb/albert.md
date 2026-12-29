---
name: ALBERT
aliases: [ALBERT, A Lite BERT]
authors: [Zhenzhong Lan, Mingda Chen, Sebastian Goodman, Kevin Gimpel, Piyush Sharma, et al.]
organization: [Google Research, Toyota Technological Institute at Chicago]
published: 2019-09-26
venue: ICLR 2020
field: language
fields: [language/embedding]
tags: [transformer, self-attention, encoder, pre-training, fine-tuning, parameter-sharing, factorized-embedding, sentence-order-prediction, masked-language-model]
parameters:
  ALBERT-base: 12M
  ALBERT-large: 18M
  ALBERT-xlarge: 60M
  ALBERT-xxlarge: 235M
license: Apache-2.0
sinnd: faithful
---

# ALBERT

A BERT encoder with far fewer parameters: the token embeddings are narrow and all layers share one
set of weights. The base model has 12M parameters instead of 108M, and the largest one with 235M,
70% of [BERT](bert.md)-Large, set the state of the art on GLUE, SQuAD 2.0 and RACE.

## Purpose and applications

Larger pre-trained models give better results, but their parameters no longer fit into the memory of
an accelerator, and exchanging them between the devices slows training down. In [BERT](bert.md) the
embedding table is as wide as the hidden states, so a model of width 4096 would spend 123M
parameters on it, and each further layer adds new weights. ALBERT asks which parameters are needed
at all: token embeddings do not depend on the context and can be narrower than the hidden states,
and the layers can share their weights. The width of the model can then grow without the number of
parameters growing as much. ALBERT is used like BERT: pre-trained once, then fine-tuned for the
classification of sentences and pairs, question answering and reading comprehension.

## Key innovations

- **Factorized embeddings** (§3.1): tokens are embedded in `E = 128` dimensions and projected to the
  hidden width `H`, which takes `V × E + E × H` parameters instead of `V × H`. With 30,000 tokens
  and `H = 768` that is 3.9M instead of 23.0M.
- **Parameters shared across all layers** (§3.1): attention and feed-forward weights are the same in
  every layer. The states change more smoothly from layer to layer than in BERT but do not converge
  to a fixed point. With the parameters of only the attention or of only the feed-forward network
  shared, the paper finds slightly better results for more parameters (Table 4).
- **Sentence-order prediction** (§3.1): the model decides whether two consecutive text segments are
  in their original order or swapped. The next-sentence prediction of BERT can be solved from the
  topic alone. A model trained with it reaches only 52.0% on the order task, a model trained for the
  order 86.5%, and also 78.9% on next-sentence prediction; the average of the downstream tasks
  improves by about 1% (Table 5).

## Architecture

The input is the sum of three learned embeddings of width 128 for the token, its position and its
segment; it is normalized and projected to the hidden width. Then one block of [BERT](bert.md) is
applied `L` times with the same weights: self-attention and a feed-forward network of width `4H`,
each followed by the residual sum and layer normalization. The masked language model head projects
back to 128 dimensions (GELU, layer normalization) and multiplies with the embedding table; the
sentence-order head is a linear layer on the pooled state of `[CLS]`. Reference variant: ALBERT-base
with `L = 12`, `H = 768` and 12 heads.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids, segment ids, padding mask | `[N, T]` each, `T ≤ 512` |
| Embedding | token + position + segment, layer normalization | `[N, T, 128]` |
| Projection | linear | `[N, T, 768]` |
| Encoder x12 | the same block each time: self-attention, feed-forward network 3072 | `[N, T, 768]` |
| Masked language model | linear, GELU, layer normalization, transposed embedding table, bias | `[N, T, 30000]` |
| Sentence order | state of `[CLS]`, linear, `tanh`, linear | `[N, 2]` |

## Features

- An encoder with at most 512 tokens of context, fine-tuned like BERT.
- Saves parameters and memory, not computation: ALBERT-base applies as many layers of the same width
  as BERT-Base.
- Its tokens are 30,000 SentencePiece units, not the word pieces of BERT.
- Released weights in four sizes and two versions: version 1 with the settings of the paper, version
  2 trained without dropout, with additional data and longer (base 10M steps, the others 3M).
  Version 2 is better except for the largest model. Chinese models followed.

## Compute and data

- **Training data:** BookCorpus and the English Wikipedia; for the final models also the additional
  data of XLNet and RoBERTa. Spans of up to three words are masked.
- **Training cost:** 64 to 512 Cloud TPU v3 depending on the size, batches of 4096, LAMB optimizer
  with learning rate 0.00176; 125,000 steps in the comparisons, 1M and 1.5M for the final models. In
  these comparisons ALBERT-base processes its data 5.6 times as fast as BERT-Large (BERT-Base 4.7
  times), ALBERT-xxlarge at a third of the speed (Table 2).
- **Results:** average of the dev scores on SQuAD 1.1 and 2.0, MNLI, SST-2 and RACE after 125,000
  steps: 80.1 (base), 82.4 (large), 85.5 (xlarge) and 88.7 (xxlarge) against 82.3 of BERT-Base and
  85.2 of BERT-Large. Ensembles of the final models reach a GLUE score of 89.4, an F1 of 92.2 on the
  test set of SQuAD 2.0 and an accuracy of 89.4 on RACE; a single model gets 86.5 on RACE.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| ALBERT-large | 2019 | 24 layers, width 1024, 16 heads; 18M parameters | — |
| ALBERT-xlarge | 2019 | 24 layers, width 2048, 16 heads; 60M parameters | — |
| ALBERT-xxlarge | 2019 | 12 layers, width 4096, 64 heads; 235M parameters. 24 layers give similar results | — |
| ALBERT version 2 | 2019 | No dropout, additional data, longer training | — |
| Shared feed-forward or attention only | 2019 | 38M and 64M parameters in the base size with `E = 128` | — |
| Universal Transformer | 2018 | One block applied repeatedly in an encoder-decoder, with an embedding of the step and optional halting | [Universal Transformer](universal-transformer.md) |
| BERT | 2018 | Own weights for every layer, embeddings as wide as the hidden states | [BERT](bert.md) |
| ELECTRA-Small | 2020 | Also has embeddings of width 128, with 14M parameters | [ELECTRA](electra.md) |

## Lineage

- **Predecessors:** [BERT](bert.md) (block, training setup and the losses it changes),
  [Transformer](transformer.md), [Universal Transformer](universal-transformer.md) (one block for
  all layers), RoBERTa and [XLNet](xlnet.md) (additional data, doubts about next-sentence
  prediction), SpanBERT (masked spans).
- **Successors:** [ELECTRA](electra.md), which is compared with it and returns to separate weights
  for each layer; PL-BERT, a model for phonemes with its architecture, is a part of
  [StyleTTS 2](styletts-2.md).

## Strengths and weaknesses

### Strengths

- Nine times fewer parameters than BERT-Base and 18 times fewer than BERT-Large at the same depth
  and width.
- Wider models fit into memory: ALBERT-xxlarge is better than BERT-Large on every task of the
  comparison with 70% of its parameters.
- Better than BERT-Large at equal training time as well: 88.7 against 87.2 on average after 32 and
  34 hours (Table 6).
- The sentence-order loss helps tasks with several sentences.

### Weaknesses

- Inference costs as much as for a BERT of the same width and depth, and ALBERT-xxlarge is more
  expensive than BERT-Large despite its fewer parameters.
- At equal width the shared weights cost quality: ALBERT-base stays 2.2 points behind BERT-Base, and
  ALBERT-large 2.8 points behind BERT-Large.
- More layers stop helping: 24 layers of width 4096 are no better than 12.
- At most 512 tokens, with quadratic attention.

## SiNND

```sinnd
import std.nn

layer EncoderLayer(x: [N, T, D], bias: [N, 1, T, T]; heads: int, hidden: int) -> (y: [N, T, D]) {
    """The block of BERT: self-attention and a feed-forward network, normalized after each residual."""
    x = LayerNorm(x + MultiHeadAttention(x; mask=bias, heads), eps=1e-12)
    y = LayerNorm(x + MLP(x; hidden, act=GELU(; approximate=:tanh)), eps=1e-12)
}

layer Encoder(@dtype(:int64) ids: [N, T], @dtype(:int64) types: [N, T], @dtype(:int64) mask: [N, T],
              words: [V, E]; dim: int, layers: int, heads: int, hidden: int, positions: int)
    -> (y: [N, T, dim]) {
    """
    The embeddings of token, position and segment have the small width `E` and are projected to
    `dim`; then one and the same block is applied `layers` times (paper §3.1). Tokens with `mask`
    0 are padding, which nothing attends to.
    """
    let block = EncoderLayer(; heads, hidden)
    x = Gather(words, ids) .+ Embedding(arange(T); num=positions, dim=E) .+ Embedding(types; num=2, dim=E)
    y = Linear(LayerNorm(x, eps=1e-12), out=dim)
    bias = Expand(Where(Unsqueeze(Unsqueeze(mask, axis=1), axis=1) .== 0, -inf, 0.0), [N, 1, T, T])
    for i in 0:layers {
        y = block(y, bias)
    }
}

model ALBERT(@dtype(:int64) ids: [N, T], @dtype(:int64) types: [N, T], @dtype(:int64) mask: [N, T];
             vocab: int = 30000, embed: int = 128, dim: int = 768, layers: int = 12,
             heads: int = 12, hidden: int = 3072, positions: int = 512)
    -> (mlm: [N, T, vocab], sop: [N, 2]) {
    """
    Pre-training of ALBERT-base: `mlm` scores the original token of every position, `sop` whether
    the two segments are in their original order (class 0) or swapped.
    """
    param words: [vocab, embed]
    param output_bias: [vocab]
    y = Encoder(ids, types, mask, words; dim, layers, heads, hidden, positions)
    mlm = LayerNorm(GELU(Linear(y, out=embed), approximate=:tanh), eps=1e-12) * words' .+ output_bias
    sop = Linear(tanh(Linear(y[:, 0], out=dim)), out=2)
}
```

- **Fidelity:** faithful: ALBERT-base with both pre-training heads. 11,813,810 parameters: the
  11,842,272 stored in the released version 2, without a second copy of the output bias (30,000),
  plus the sentence-order head (1,538), which that file lacks. The shared block has 7,087,872 of
  them. `dim=1024, layers=24, heads=16, hidden=4096` gives ALBERT-large. GELU is the `tanh` form of
  the official code. Left out: the choice of the masked tokens, dropout and the tokenizer.
- **Std ops:** `LayerNorm`, `MultiHeadAttention`, `MLP`, `GELU`, `Gather`, `Embedding`, `arange`,
  `Linear`, `Expand`, `Where`, `Unsqueeze`, `tanh`.
- **Local layers:** `EncoderLayer`, `Encoder`. The `let` instance `block` is what shares the
  weights: a layer called directly in the loop would get new ones in every iteration.
- **ONNX:** exports with `sinnd-onnx` (255 nodes, the shared weights stored once). With the released
  weights, and a random sentence-order head, the logits agree with `transformers` within 3e-4 for up
  to 128 tokens with padding, and the mask in *"the man went to the [MASK] to buy a gallon of
  milk."* is filled with *"store"*.

## References

- **Paper:** Zhenzhong Lan, Mingda Chen, Sebastian Goodman, Kevin Gimpel, Piyush Sharma, Radu
  Soricut, "ALBERT: A Lite BERT for Self-supervised Learning of Language Representations", ICLR
  2020. <https://arxiv.org/abs/1909.11942>
- **Code:** <https://github.com/google-research/albert>
- **Reference implementation:** `AlbertForPreTraining` in Hugging Face `transformers` with the
  released weights <https://huggingface.co/albert/albert-base-v2>
