---
name: DeBERTa
aliases: [Decoding-enhanced BERT with disentangled attention, DeBERTaV3]
authors: [Pengcheng He, Xiaodong Liu, Jianfeng Gao, Weizhu Chen]
organization: [Microsoft Research, Microsoft Dynamics 365 AI]
published: 2020-06-05
venue: ICLR 2021
field: language
fields: [language/embedding]
tags: [transformer, encoder, self-attention, relative-position-encoding, disentangled-attention, pre-training, masked-language-model, replaced-token-detection]
parameters:
  DeBERTa-base: 140M
  DeBERTa-large: 400M
  DeBERTa-v2-XXLarge: 1.5B
  DeBERTaV3-base: 184M
license: MIT
sinnd: faithful
---

# DeBERTa

DeBERTa gives every token two vectors, one for its content and one for its relative position, and
scores a pair of tokens by three products of them instead of one. The absolute positions enter only
in the decoding layer of the pre-training objective. The 1.5-billion-parameter model was the first
to pass the human baseline of SuperGLUE, and DeBERTaV3, which replaces the masked language model by
ELECTRA's replaced-token detection, is still one of the strongest encoders of its size.

## Purpose and applications

BERT adds the position embedding to the word embedding, so one vector carries both and the attention
cannot separate "these two words are related" from "these two words stand next to each other".
DeBERTa keeps them apart: the attention score of a pair is the sum of a content-to-content, a
content-to-position and a position-to-content term, each with its own projection, and the position
part depends only on the distance of the two tokens (§3.1). A relative encoding alone loses the
absolute positions, which the masked language model needs — the two masked words of *"a new store
opened beside the new mall"* have the same neighbours — so DeBERTa adds the absolute positions once,
in the layers that decode the masked words (§3.2).

The result is an encoder that is fine-tuned exactly like BERT and RoBERTa and that reaches their
accuracy with half the pre-training data. DeBERTa models are used where a strong encoder is needed
rather than a generative model: classification, natural language inference, extractive question
answering, named entities, re-ranking and as the backbone of zero-shot classification pipelines;
DeBERTaV3-base and -large are common defaults for fine-tuning today.

## Key innovations

- **Disentangled attention** (§3.1, Equation 4): with the content vectors `H` and the relative
  position vectors `P` the score of the pair `(i, j)` is
  `Q_i^c K_j^c + Q_i^c K_δ(i,j)^r + K_j^c Q_δ(j,i)^r` — content to content, content to position and
  position to content. The position-to-position term is dropped because a relative encoding makes it
  a constant. The scores are divided by `√(3d)` instead of `√d`, which the paper found necessary for
  stable training of large models.
- **One position table for the whole model**: `P` has `2k` rows for the distances in `(-k, k)` and
  is shared by all layers; `K^r` and `Q^r` are two more projections per layer (or the content
  projections themselves from version 2 on), so the attention needs `O(kd)` extra memory rather than
  one position embedding per query (§3.1.1).
- **Enhanced mask decoder** (§3.2): the absolute positions are added to the output of the
  second-to-last layer, and the last layer is applied twice to that sum as queries while the keys
  and values stay the states of the layer before. Only the masked positions need this, so the extra
  cost at pre-training is about 3% for the base model (Appendix A.7).
- **Scale-invariant fine-tuning** (§4): the adversarial perturbation of virtual adversarial training
  is applied to the *normalized* word embeddings, which stabilizes it for models with billions of
  parameters; used for the SuperGLUE submission of DeBERTa-1.5B.
- **Replaced-token detection with gradient-disentangled embedding sharing** (DeBERTaV3, §3): the
  masked language model is replaced by ELECTRA's discriminator, but the gradient of the
  discriminator does not flow into the generator's embedding, which removes the tug-of-war between
  the two objectives that plain embedding sharing creates.

## Architecture

The model is the BERT encoder with the self-attention replaced by the disentangled form and the
absolute positions removed from the input (`position_biased_input = false`): the input is the word
embedding alone, normalized, and every layer is post-norm with a 4× wide GELU feed-forward network.
The relative distance of a pair is clamped to `±k` (version 1) or put into logarithmic buckets like
T5's (version 2 on, `position_buckets = 256` for `k = 512`), and the table of `2k` rows is
normalized by a layer norm of its own in version 2 and 3. Reference variant: DeBERTa-base — 12
layers, width 768, 12 heads, feed-forward 3,072, 50,265 byte-level BPE pieces, `k = 512`, layer-norm
eps 1e-7.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids, padding mask | `[N, T]`, `T ≤ 512` |
| Embedding | word table, layer norm (no positions) | `[N, T, 768]` |
| Encoder ×11 | disentangled attention (12 heads, three score terms), feed-forward 3072, post-norm | `[N, T, 768]` |
| Enhanced mask decoder | the last layer twice: queries are the states plus the absolute positions, keys and values the layer input | `[N, T, 768]` |
| Masked-LM head | `768 → 768`, GELU, layer norm, transposed word table, bias | `[N, T, 50265]` |

DeBERTaV3 keeps this encoder and replaces the head: the state of the first token is added to every
state, and a two-layer head gives one logit per token, the probability that a generator replaced it.

## Features

- Encoders of 12 to 48 layers, 140M to 1.5B parameters, with 50K byte-level BPE (version 1) or 128K
  SentencePiece pieces (version 2 and 3); mDeBERTaV3-base covers 102 languages with 250K pieces.
- Relative positions only, so a checkpoint is not tied to the length it was trained with; a layer
  reaches `2(k - 1)` tokens directly and `(2k - 1) · L` over `L` layers (Appendix A.5), which is why
  the 24-layer model profits from 768 tokens on RACE.
- The pre-training head and the fine-tuning head differ: the enhanced mask decoder and the
  replaced-token discriminator are pre-training only, and a fine-tuned model is the encoder with a
  pooler and a linear layer.
- Deployment is BERT-like, but the attention costs about 30% more than BERT's because of the two
  extra score terms (Appendix A.7).

## Compute and data

- **Training data:** Wikipedia (12 GB), BookCorpus (6 GB), OpenWebText (38 GB) and Stories (31 GB),
  78 GB after deduplication, half of RoBERTa's 160 GB; DeBERTa-1.5B and the V3 models use 160 GB.
- **Training cost:** DeBERTa-base: 1M steps with batches of 2,048 on 64 V100 (4 DGX-2) in 10 days;
  large: 1M steps on 96 V100 (6 DGX-2) in 20 days; 1.5B: 30 days on 16 DGX-2 (Table 8). DeBERTaV3
  trains for 500K steps with batches of 8,192 and a generator half as deep as the discriminator,
  with ELECTRA's loss weight 50.
- **Results:** DeBERTa-base: MNLI-m/mm 88.8/88.5, SQuAD 1.1 F1/EM 93.1/87.2, SQuAD 2.0 86.2/83.1
  against 87.6, 91.5/84.6 and 83.7/80.5 for RoBERTa-base (Table 3). DeBERTa-large: GLUE average
  90.0, MNLI 91.1/91.1, SQuAD 2.0 90.7/88.0, RACE 86.8 (Tables 1 and 2). DeBERTa-1.5B with SiFT:
  SuperGLUE 89.9, the first single model above the human baseline of 89.8; the ensemble reached 90.3
  (Table 5). DeBERTaV3-large: GLUE average 91.37, MNLI 91.8/91.9, SQuAD 2.0 F1 91.5; DeBERTaV3-base:
  MNLI 90.6/90.7 and SQuAD 2.0 88.4/85.4, 1.8 points of MNLI over DeBERTa-base and ELECTRA-base
  (DeBERTaV3 Tables 3 to 5).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| DeBERTa-large | 2020 | 24 layers, width 1024, 16 heads; 400M parameters | — |
| DeBERTa-v2-XLarge / XXLarge | 2021 | 24 or 48 layers of width 1536, a 128K SentencePiece vocabulary, log buckets, shared position and content projections, and a convolution beside the first layer (nGiE) | — |
| DeBERTa-1.5B | 2021 | 48 layers, width 1536, 24 heads, trained on 160 GB; SuperGLUE 89.9 with SiFT | — |
| DeBERTaV3 | 2021 | the same encoder trained as an ELECTRA discriminator with gradient-disentangled embedding sharing; base, large, small (6 layers) and xsmall (384 wide) | — |
| mDeBERTaV3-base | 2021 | DeBERTaV3 on CC100 with 250K pieces for 102 languages; XNLI zero-shot average 79.8 | — |
| ELECTRA | 2020 | the replaced-token-detection objective that V3 adopts, with plain embedding sharing | [ELECTRA](electra.md) |
| T5 | 2019 | log-bucketed relative positions as a bias, without content-to-position and position-to-content terms | [T5](t5.md) |

## Lineage

- **Predecessors:** [BERT](bert.md) (the encoder, the objective and the fine-tuning protocol),
  RoBERTa (the training recipe and the byte-level vocabulary), [Transformer-XL](transformer-xl.md)
  and [XLNet](xlnet.md) (relative positions in the attention score, with the content and position
  terms that DeBERTa separates), [T5](t5.md) (the log buckets of version 2), [ELECTRA](electra.md)
  (the objective of version 3).
- **Successors:** DeBERTaV3 and mDeBERTaV3; the disentangled scores reappear in later encoders and
  rerankers, and the models themselves are still the usual starting point for fine-tuned classifiers
  and rerankers.

## Strengths and weaknesses

### Strengths

- More accurate than BERT, RoBERTa, XLNet and ELECTRA of the same size, and DeBERTa-large matches
  models three times larger (Megatron-1.3B) on several tasks.
- Data-efficient: the base model beats RoBERTa-base with half the pre-training text, and V3 adds
  another 1.8 points of MNLI over V2 at the same size.
- Relative positions make the length a deployment choice; longer inputs help without re-training the
  position table.
- A plain encoder: tokenizer, fine-tuning recipe and inference stack are those of BERT.

### Weaknesses

- The attention costs about 30% more than BERT's and needs two extra projections per layer (version
  1), which the shared projections of version 2 remove at the price of a small accuracy change.
- The enhanced mask decoder is pre-training machinery; a fine-tuned model drops it, so the
  architecture that is trained and the one that is used differ.
- Generation is out of scope, as for every masked-language-model encoder.
- The official code is a research repository with its own training stack; most users take the
  Hugging Face ports, whose V1 implementation differs in where the biases are added.

## SiNND

```sinnd
import std.nn

layer RelativeIndex(; length: int, buckets: int, max_distance: int) -> (y: [length, length]) {
    """
    Row of the position table for query `i` and key `j` by the distance `i - j`. With `buckets`
    (version 2 on) only distances up to `buckets / 2` have a row each, farther ones share rows
    whose ranges grow logarithmically; else every distance below `max_distance` has its own. The
    first and the last row take everything beyond the table.
    """
    let near = max(buckets ÷ 2, 1)
    let span = ifelse(buckets > 0, buckets, max_distance)
    let table = for d in -max_distance:max_distance + 1 {
        let far = near + ceil(log(1.0 * max(abs(d), near) / near) / log((max_distance - 1.0) / near) * (near - 1))
        let bucket = ifelse(buckets == 0 || abs(d) <= near, d, sign(d) * far)
        yield min(max(span + bucket, 0), 2span - 1)
    }
    distance = Unsqueeze(arange(length), axis=1) .- arange(length)
    y = Gather(const(table), min(max(distance, -max_distance), max_distance) + max_distance)
}

layer DisentangledAttention(x: [N, T, D], context: [N, T, D], positions: [R, D],
                            @dtype(:int64) index: [T, T], bias: [N, 1, 1, T]; heads: int, share: bool)
    -> (y: [N, T, D]) {
    """
    Adds three scores (paper, Equation 4): content to content, content to position (the query
    against the embedding of the distance) and position to content (the embedding of the distance
    against the key). `share` projects the positions with the matrices of the contents.
    """
    let W = D / heads
    let query = Linear(; out=D)
    let key = Linear(; out=D, use_bias=share)
    q = Rearrange(query(x), [N, T, (heads, W)], [N, heads, T, W])
    k = Rearrange(key(context), [N, T, (heads, W)], [N, heads, W, T])
    v = Rearrange(Linear(context, out=D), [N, T, (heads, W)], [N, heads, T, W])
    if share {
        rk = key(positions)
        rq = query(positions)
    } else {
        rk = Linear(positions, out=D, use_bias=false)
        rq = Linear(positions, out=D)
    }
    rk = Rearrange(rk, [R, (heads, W)], [heads, W, R])
    rq = Rearrange(rq, [R, (heads, W)], [heads, R, W])
    at = Expand(index, [N, heads, T, T])
    scores = q * k + GatherElements(q * rk, at, axis=-1) + GatherElements(rq * k, at, axis=-2)
    a = Softmax(scores / sqrt(3W) .+ bias) * v
    y = Linear(Rearrange(a, [N, heads, T, W], [N, T, (heads, W)]), out=D)
}

layer Block(x: [N, T, D], context: [N, T, D], positions: [R, D], @dtype(:int64) index: [T, T],
            bias: [N, 1, 1, T]; heads: int, hidden: int, share: bool) -> (y: [N, T, D]) {
    """Disentangled attention and a feed-forward network, each normalized after its residual."""
    x = LayerNorm(x + DisentangledAttention(x, context, positions, index, bias; heads, share), eps=1e-7)
    y = LayerNorm(x + MLP(x; hidden), eps=1e-7)
}

layer Encoder(@dtype(:int64) ids: [N, T], @dtype(:int64) mask: [N, T], words: [V, D]; layers: int,
              heads: int, hidden: int, max_distance: int, buckets: int = 256, share: bool = true)
    -> (y: [N, T, D]) {
    """Versions 2 and 3: log buckets, normalized distance embeddings and shared projections."""
    param distances: [2buckets, D]
    positions = LayerNorm(distances, eps=1e-7)
    index = RelativeIndex(; length=T, buckets, max_distance)()
    bias = Where(Unsqueeze(Unsqueeze(mask, axis=1), axis=1) .== 0, -inf, 0.0)
    y = LayerNorm(Gather(words, ids), eps=1e-7)
    for i in 0:layers {
        y = Block(y, y, positions, index, bias; heads, hidden, share)
    }
}

model DeBERTa(@dtype(:int64) ids: [N, T], @dtype(:int64) mask: [N, T]; vocab: int = 50265,
              dim: int = 768, layers: int = 12, heads: int = 12, hidden: int = 3072,
              max_distance: int = 512) -> (logits: [N, T, vocab]) {
    """
    Masked language model of DeBERTa-base. The words enter without positions; the enhanced mask
    decoder (paper §3.2) adds the absolute positions to the queries of the last layer and applies
    this layer twice to the same keys and values.
    """
    param words: [vocab, dim]
    param distances: [2max_distance, dim]
    param output_bias: [vocab]
    index = RelativeIndex(; length=T, buckets=0, max_distance)()
    bias = Where(Unsqueeze(Unsqueeze(mask, axis=1), axis=1) .== 0, -inf, 0.0)
    y = LayerNorm(Gather(words, ids), eps=1e-7)
    for i in 0:layers - 1 {
        y = Block(y, y, distances, index, bias; heads, hidden, share=false)
    }
    let last = Block(; heads, hidden, share=false)
    decoded = y .+ Embedding(arange(T); num=max_distance, dim)
    for i in 0:2 {
        decoded = last(decoded, y, distances, index, bias)
    }
    logits = LayerNorm(GELU(Linear(decoded, out=dim)), eps=1e-7) * words' .+ output_bias
}

model DeBERTaV3(@dtype(:int64) ids: [N, T], @dtype(:int64) mask: [N, T]; vocab: int = 128100,
                dim: int = 768, layers: int = 12, heads: int = 12, hidden: int = 3072,
                max_distance: int = 512) -> (replaced: [N, T]) {
    """
    Discriminator of DeBERTaV3-base: the logit that a generator has replaced the token, from the
    state of the token and the state of [CLS].
    """
    param words: [vocab, dim]
    y = Encoder(ids, mask, words; layers, heads, hidden, max_distance)
    y = GELU(Linear(LayerNorm(y[:, 0:1] .+ y, eps=1e-7), out=dim))
    replaced = Squeeze(Linear(y, out=1), axis=2)
}

model DeBERTaClassifier(@dtype(:int64) ids: [N, T], @dtype(:int64) mask: [N, T];
                        vocab: int = 128100, dim: int = 768, layers: int = 12, heads: int = 12,
                        hidden: int = 3072, max_distance: int = 512, classes: int = 2)
    -> (prob: [N, classes]) {
    """DeBERTaV3-base fine-tuned for the classification of a sentence or a pair."""
    param words: [vocab, dim]
    y = Encoder(ids, mask, words; layers, heads, hidden, max_distance)
    prob = Softmax(Linear(GELU(Linear(y[:, 0], out=dim)), out=classes))
}
```

- **Fidelity:** faithful to the released `microsoft/deberta-base` with its masked-language-model
  head (139,637,337 parameters, those of the checkpoint) and to `microsoft/deberta-v3-base` with its
  replaced-token head (184,424,449 = the checkpoint's 185,537,893 minus the 393,216 absolute
  position embeddings, which the model does not use with `position_biased_input = false`, minus the
  720,384 of the masked-language-model head, which the discriminator does not use). The classifier
  of `DeBERTaClassifier` has 184,423,682 parameters with two classes.
  `layers=24, dim=1024, heads=16, hidden=4096` gives the large models. Left out: dropout 0.1
  (identity at inference), the tokenizers, the choice of the masked tokens, the generator that
  produces the replacements of version 3, and the convolution beside the first layer of version 2.
- **Disentangled attention:** `DisentangledAttention` adds the three terms of Equation 4 and divides
  by `√(3d)`. The content-to-position scores are computed against all `2k` rows of the position
  table and then picked per pair with `GatherElements`, as in the official
  `disentangled_attention_bias`; the position-to-content scores are picked along the key axis, which
  is why the distance of the pair `(j, i)` is used there. `share` is the setting of version 2 and 3,
  where the position vectors use the content projections (`share_att_key`).
- **Positions:** `RelativeIndex` builds the row of the table for every pair once. Version 1 gives
  every distance up to `max_distance` its own row, version 2 and 3 put the distances beyond
  `buckets / 2` into logarithmic buckets, and the first and the last row take everything beyond the
  table, as `make_log_bucket_position` and the clamped `c2p_pos` of the reference do together. The
  std layer `RelativePositionBuckets` does not fit: T5 folds the two directions into two halves of
  the bucket range and measures the growth against `max_distance / exact`, while DeBERTa keeps the
  sign and measures it against `(max_distance - 1) / (buckets / 2)`.
- **Enhanced mask decoder:** `DeBERTa` applies the last layer twice with the states plus the
  absolute positions as queries and the output of the layer before as keys and values, which is
  `EnhancedMaskDecoder.emd_context_layer` with `n = 2` and shared weights. The official code runs it
  on the masked positions alone; the block runs it on all of them, which gives the same values.
- **Std ops:** `min`, `max`, `Unsqueeze`, `arange`, `Gather`, `const`, `Linear`, `Rearrange`,
  `Expand`, `GatherElements`, `Softmax`, `sqrt`, `LayerNorm`, `MLP`, `Where`, `Embedding`, `GELU`,
  `Squeeze`.
- **Local layers:** `RelativeIndex`, `DisentangledAttention`, `Block` and `Encoder`.
- **ONNX:** the three models export with `sinnd-onnx` at opset 23 / IR 11 (610, 591 and 589 nodes).
  The `transformers` port cannot run the enhanced mask decoder (its V1 attention rejects separate
  queries), so the reference is a transcription of the official `DisentangledSelfAttention` and
  `BertLayer`, which matches the port on the ordinary path within 3.8e-6. Against it the export
  matches within 8.2e-5 on logits of range −18 to 18 at `T` = 24 and 512 with the released base
  weights, same argmax, and the hidden words of *"The Danube flows through [MASK] before it reaches
  the Black [MASK]"* come back as *Romania* and *Sea*. The version 3 discriminator matches
  `DebertaV2Model` with the released weights within 1.1e-5, and a 3-layer, 32-wide copy of all three
  models within 2.5e-6, including a text longer than the position table.

## References

- **Paper:** Pengcheng He, Xiaodong Liu, Jianfeng Gao, Weizhu Chen, "DeBERTa: Decoding-enhanced BERT
  with Disentangled Attention", ICLR 2021. <https://arxiv.org/abs/2006.03654>
- **Paper (V3):** Pengcheng He, Jianfeng Gao, Weizhu Chen, "DeBERTaV3: Improving DeBERTa using
  ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing", ICLR 2023.
  <https://arxiv.org/abs/2111.09543>
- **Code:** <https://github.com/microsoft/DeBERTa> (`DeBERTa/deberta/disentangled_attention.py`,
  `DeBERTa/apps/models/masked_language_model.py`, MIT)
- **Reference implementation:** `DebertaForMaskedLM` and `DebertaV2Model` in Hugging Face
  `transformers` with the released checkpoints <https://huggingface.co/microsoft/deberta-base> and
  <https://huggingface.co/microsoft/deberta-v3-base>
- **Further reading:** Kevin Clark, Minh-Thang Luong, Quoc V. Le, Christopher D. Manning, "ELECTRA:
  Pre-training Text Encoders as Discriminators Rather Than Generators", ICLR 2020,
  <https://arxiv.org/abs/2003.10555>; Peter Shaw, Jakob Uszkoreit, Ashish Vaswani, "Self-Attention
  with Relative Position Representations", NAACL 2018, <https://arxiv.org/abs/1803.02155>
