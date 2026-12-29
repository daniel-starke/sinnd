---
name: BERT
aliases: [Bidirectional Encoder Representations from Transformers]
authors: [Jacob Devlin, Ming-Wei Chang, Kenton Lee, Kristina Toutanova]
organization: [Google AI Language]
published: 2018-10-11
venue: NAACL 2019
field: language
fields: [language/embedding]
tags: [transformer, self-attention, encoder, pre-training, fine-tuning, masked-language-model, next-sentence-prediction, wordpiece, bidirectional]
parameters:
  BERT-Base: 110M
  BERT-Large: 340M
license: Apache-2.0
sinnd: faithful
---

# BERT

BERT pre-trains a deep Transformer encoder on unlabelled text with two self-supervised tasks, a
masked language model and next-sentence prediction, and then fine-tunes the whole encoder per task
with one small output layer. It set the state of the art on eleven tasks and was the starting point
of a family of encoders (RoBERTa, ALBERT, DistilBERT, ELECTRA, DeBERTa, ModernBERT).

## Purpose and applications

Before BERT, pre-trained language models were used in two ways: [ELMo](elmo.md) gives a task model
the states of a forward and a backward LSTM as features, and [GPT](gpt.md) fine-tunes a Transformer
that sees only the words to the left. BERT fine-tunes a model that looks at both sides in every
layer. Such a model cannot be trained to predict the next word, because each word would indirectly
see itself. Therefore 15% of the tokens are chosen at random, most of them are replaced by `[MASK]`,
and the model predicts the original tokens at these places from both sides. A second objective,
next-sentence prediction, trains the representation of the first token `[CLS]` to tell whether two
text segments follow each other in the corpus.

For a task, one small output layer is added and the whole network is fine-tuned: on `[CLS]` for the
classification of sentences and pairs (GLUE), on every token for the start and end of an answer
(SQuAD) or for named entities. Pre-trained BERT encoders also serve as text encoders of other
models, such as [Grounding DINO](grounding-dino.md), [Sentence-BERT](sentence-bert.md) and
[ColBERT](colbert.md).

## Key innovations

- **Masked language model**: the model predicts a random 15% of the tokens from the context on both
  sides. 80% of them are replaced by `[MASK]`, 10% by a random token and 10% stay unchanged, since
  `[MASK]` never occurs in fine-tuning (§3.1).
- **Next-sentence prediction**: a classifier on `[CLS]` decides whether the second segment is the
  next one of the text or a random one (50% each). Without it the results on QNLI, MNLI and SQuAD
  drop (§5.1); later work found it unnecessary.
- **One input format** (§3): WordPiece tokens with `[CLS]` first and `[SEP]` after each segment, and
  the sum of token, segment and position embeddings, for single sentences and pairs alike.
- **Fine-tuning with minimal changes**: the pre-trained and the final architecture differ only in
  the output layer, for a classifier with `K` classes `K × H` weights.

## Architecture

The network is the encoder of the [Transformer](transformer.md) with GELU instead of ReLU: layers of
multi-head self-attention and a feed-forward network of width `4H`, each followed by the residual
sum and layer normalization. Every token attends to all others; only padding is masked. The input is
the sum of three learned embeddings, for the WordPiece token, for its position (at most 512) and for
the segment (A or B), and is normalized before the first layer.

Two heads are trained on top. The masked language model head applies a linear layer with GELU and
layer normalization and then multiplies with the token embedding table, plus a bias per token. For
next-sentence prediction the state of `[CLS]` goes through a linear layer with `tanh` (the *pooler*)
and a linear layer with two outputs. A fine-tuned classifier keeps the pooler and replaces this last
layer. Reference variant: BERT-Base, uncased: 12 layers, width 768, 12 heads, feed-forward width
3072, 30,522 WordPiece tokens.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids, segment ids, padding mask | `[N, T]` each, `T ≤ 512` |
| Embedding | token + position + segment, layer normalization | `[N, T, 768]` |
| Encoder x12 | self-attention with 12 heads, feed-forward network 3072 | `[N, T, 768]` |
| Masked language model | linear, GELU, layer normalization, transposed embedding table, bias | `[N, T, 30522]` |
| Pooler | state of `[CLS]`, linear, `tanh` | `[N, 768]` |
| Next sentence | linear | `[N, 2]` |
| Classifier (fine-tuned) | linear, softmax | `[N, classes]` |

## Features

- An encoder with at most 512 tokens of context, for understanding, tagging, ranking and as a base
  for embeddings, not for generating text.
- One checkpoint for all tasks; fine-tuning takes 2 to 4 epochs, for each result of the paper at
  most one hour on a Cloud TPU or a few hours on a GPU.
- Released weights: base and large, cased and uncased, a multilingual model for 104 languages, a
  Chinese one, large models trained with whole-word masking (2019) and 24 smaller models down to 2
  layers of width 128 (2020).
- The padding mask is part of the input, so sentences of different lengths share a batch.

## Compute and data

- **Training data:** BooksCorpus (800M words) and the text of the English Wikipedia (2,500M words).
- **Training cost:** 1,000,000 steps with batches of 256 sequences, about 40 epochs, 90% of the
  steps with 128 tokens and the rest with 512; four days on 4 Cloud TPUs (16 chips) for BERT-Base
  and on 16 Cloud TPUs (64 chips) for BERT-Large (Appendix A.2).
- **Results:** average of the GLUE test scores 79.6 (base) and 82.1 (large) against 75.1 for GPT;
  MultiNLI accuracy 84.6 and 86.7. SQuAD 1.1 dev F1 88.5 and 90.9, test F1 93.2 with an ensemble and
  additional training on TriviaQA; SQuAD 2.0 F1 81.9 (dev) and 83.1 (test) for the large model; SWAG
  accuracy 86.3.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| BERT-Large | 2018 | 24 layers, width 1024, 16 heads, feed-forward width 4096; 340M parameters | — |
| RoBERTa | 2019 | Same architecture; longer training with larger batches on 160 GB of text, new masks in every epoch, no next-sentence prediction, 50K byte-level BPE tokens | — |
| SpanBERT | 2019 | Masks contiguous spans and predicts them from the tokens at their borders | — |
| DistilBERT | 2019 | 6 layers and 66M parameters, distilled from BERT-Base; 97% of its performance and 60% faster | — |
| ALBERT | 2019 | Narrow embeddings and one set of weights for all layers; 12M parameters in the base size | [ALBERT](albert.md) |
| XLNet | 2019 | Predicts tokens in random orders instead of filling in masks, on the architecture of Transformer-XL | [XLNet](xlnet.md) |
| ELECTRA | 2020 | Learns to find replaced tokens instead of predicting masked ones | [ELECTRA](electra.md) |
| DeBERTa | 2020 | Separate vectors for content and relative position in the attention | [DeBERTa](deberta.md) |
| ModernBERT | 2024 | Rotary positions, GeGLU, local and global attention in turn, 8192 tokens of context | — |

## Lineage

- **Predecessors:** [Transformer](transformer.md) (the encoder), [ELMo](elmo.md) (context from both
  sides, as features), [GPT](gpt.md) (fine-tuning of a pre-trained Transformer, GELU),
  [word2vec](word2vec.md) (pre-trained word vectors), the word pieces of [GNMT](gnmt.md).
- **Successors:** RoBERTa, DistilBERT, [ALBERT](albert.md), [XLNet](xlnet.md),
  [ELECTRA](electra.md), [DeBERTa](deberta.md) and ModernBERT as encoders, [BART](bart.md) and
  [T5](t5.md) with masking objectives for encoder-decoders, [Sentence-BERT](sentence-bert.md) and
  [ColBERT](colbert.md) for retrieval, [LLaDA](llada.md) for generation,
  [ViT](vision-transformer.md) and [BEiT](beit.md) for images.

## Strengths and weaknesses

### Strengths

- Every layer sees both sides of a token. Trained left to right instead, the same architecture loses
  about 11 points of F1 on SQuAD (77.8 against 88.5, Table 5).
- One pre-trained model and one new layer per task beat the specialized architectures of the time on
  eleven tasks.
- Pre-training needs only unlabeled text.
- Small and well supported: 110M parameters, many released variants and languages.

### Weaknesses

- Cannot generate text: it has no left-to-right factorization of the probability of a sentence.
- Only 15% of the tokens contribute to the loss, so pre-training converges slower than that of a
  left-to-right model (Appendix C.1); [ELECTRA](electra.md) learns from all tokens.
- Scoring a pair needs a full pass over both texts, which is too slow for searching large
  collections; [Sentence-BERT](sentence-bert.md) and [ColBERT](colbert.md) address this.
- At most 512 tokens, with quadratic attention; [Longformer](longformer.md) and ModernBERT read
  longer texts.
- Next-sentence prediction does not help in later studies: RoBERTa matches or slightly improves the
  results without it.

## SiNND

```sinnd
import std.nn

layer EncoderLayer(x: [N, T, D], bias: [N, 1, T, T]; heads: int, hidden: int) -> (y: [N, T, D]) {
    """Self-attention over all positions and a feed-forward network, each normalized after its residual."""
    x = LayerNorm(x + MultiHeadAttention(x; mask=bias, heads), eps=1e-12)
    y = LayerNorm(x + MLP(x; hidden), eps=1e-12)
}

layer Encoder(@dtype(:int64) ids: [N, T], @dtype(:int64) types: [N, T], @dtype(:int64) mask: [N, T],
              words: [V, D]; layers: int, heads: int, hidden: int, positions: int)
    -> (y: [N, T, D]) {
    """
    Adds the embeddings of the token, its position and its segment (paper, Figure 2) and applies
    the Transformer layers. Tokens with `mask` 0 are padding, which nothing attends to.
    """
    y = Gather(words, ids) .+ Embedding(arange(T); num=positions, dim=D) .+ Embedding(types; num=2, dim=D)
    y = LayerNorm(y, eps=1e-12)
    bias = Expand(Where(Unsqueeze(Unsqueeze(mask, axis=1), axis=1) .== 0, -inf, 0.0), [N, 1, T, T])
    for i in 0:layers {
        y = EncoderLayer(y, bias; heads, hidden)
    }
}

layer Pooler(x: [N, T, D]) -> (y: [N, D]) {
    """The representation `C` of the whole input: the state of [CLS] through a linear layer and tanh."""
    y = tanh(Linear(x[:, 0], out=D))
}

model BERT(@dtype(:int64) ids: [N, T], @dtype(:int64) types: [N, T], @dtype(:int64) mask: [N, T];
           vocab: int = 30522, dim: int = 768, layers: int = 12, heads: int = 12,
           hidden: int = 3072, positions: int = 512) -> (mlm: [N, T, vocab], nsp: [N, 2]) {
    """
    Pre-training of BERT-base (paper §3.1): `mlm` scores the original token of every position,
    `nsp` whether the second sentence follows the first one (class 0) or is a random one.
    """
    param words: [vocab, dim]
    param output_bias: [vocab]
    y = Encoder(ids, types, mask, words; layers, heads, hidden, positions)
    mlm = LayerNorm(GELU(Linear(y, out=dim)), eps=1e-12) * words' .+ output_bias
    nsp = Linear(Pooler(y), out=2)
}

model BERTClassifier(@dtype(:int64) ids: [N, T], @dtype(:int64) types: [N, T],
                     @dtype(:int64) mask: [N, T]; vocab: int = 30522, dim: int = 768,
                     layers: int = 12, heads: int = 12, hidden: int = 3072,
                     positions: int = 512, classes: int = 2) -> (prob: [N, classes]) {
    """Fine-tuned for the classification of a sentence or a pair: one new linear layer (paper §4.1)."""
    param words: [vocab, dim]
    prob = Softmax(Linear(Pooler(Encoder(ids, types, mask, words; layers, heads, hidden, positions)), out=classes))
}
```

- **Fidelity:** faithful: BERT-Base, uncased, with both pre-training heads, and a fine-tuned
  classifier. 110,106,428 parameters, those of `BertForPreTraining`; encoder and pooler alone have
  109,482,240, the classifier with two classes 109,483,778.
  `layers=24, dim=1024, heads=16, hidden=4096` gives BERT-Large with 336,226,108. GELU is the exact
  form of the first official release, with which the weights were trained; since February 2019 the
  official code computes the `tanh` approximation. The heads for answer spans and for tagging are a
  linear layer on the output of `Encoder`. Left out: the choice of the masked tokens, dropout and
  the tokenizer.
- **Std ops:** `LayerNorm`, `MultiHeadAttention`, `MLP`, `Gather`, `Embedding`, `arange`, `Expand`,
  `Where`, `Unsqueeze`, `tanh`, `Linear`, `GELU`, `Softmax`.
- **Local layers:** `EncoderLayer`, `Encoder`, `Pooler`.
- **ONNX:** both models export with `sinnd-onnx` (253 and 247 nodes). With the released weights the
  logits of `BERT` agree with `transformers` within 2e-4 for up to 128 tokens with padding, and the
  masks in *"the man went to the [MASK] to buy a gallon of milk . he paid at the counter and [MASK]
  home ."* are filled with *"store"* and *"went"*. The classifier agrees within 3e-8 for random
  weights at a small size.

## References

- **Paper:** Jacob Devlin, Ming-Wei Chang, Kenton Lee, Kristina Toutanova, "BERT: Pre-training of
  Deep Bidirectional Transformers for Language Understanding", NAACL 2019.
  <https://arxiv.org/abs/1810.04805>
- **Code:** <https://github.com/google-research/bert>
- **Reference implementation:** `BertForPreTraining` in Hugging Face `transformers` with the
  released weights <https://huggingface.co/google-bert/bert-base-uncased>
- **Further reading:** Yinhan Liu et al., "RoBERTa: A Robustly Optimized BERT Pretraining Approach",
  2019 <https://arxiv.org/abs/1907.11692>; Mandar Joshi et al., "SpanBERT: Improving Pre-training by
  Representing and Predicting Spans", 2019 <https://arxiv.org/abs/1907.10529>; Victor Sanh, Lysandre
  Debut, Julien Chaumond, Thomas Wolf, "DistilBERT, a distilled version of BERT: smaller, faster,
  cheaper and lighter", 2019 <https://arxiv.org/abs/1910.01108>; Iulia Turc, Ming-Wei Chang, Kenton
  Lee, Kristina Toutanova, "Well-Read Students Learn Better: On the Importance of Pre-training
  Compact Models", 2019 <https://arxiv.org/abs/1908.08962>; Benjamin Warner et al., "Smarter,
  Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long
  Context Finetuning and Inference" (ModernBERT), 2024 <https://arxiv.org/abs/2412.13663>
