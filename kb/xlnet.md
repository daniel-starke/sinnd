---
name: XLNet

authors: [Zhilin Yang, Zihang Dai, Yiming Yang, Jaime Carbonell, Ruslan Salakhutdinov, et al.]
organization: [Carnegie Mellon University, Google Brain]
published: 2019-06-19
venue: NeurIPS 2019
field: language
fields: [language/embedding]
tags: [transformer, self-attention, encoder, pre-training, permutation-language-modeling, two-stream-attention, relative-position-encoding, segment-recurrence, autoregressive]
parameters:
  XLNet-Base: 117M
  XLNet-Large: 340M
license: Apache-2.0
sinnd: faithful
---

# XLNet

XLNet is a generalized autoregressive pre-training method that learns bidirectional contexts by
maximizing the expected likelihood over all permutations of the factorization order, with a
two-stream attention that keeps the next-token distribution target-aware. On 32.89B subword pieces
it beat BERT on 20 tasks, and it combines a language-modeling objective with the Transformer-XL
backbone, removing BERT's `[MASK]` symbol and its pre-train/fine-tune discrepancy.

## Purpose and applications

The two successful pre-training objectives of 2018 each had a defect. Autoregressive (AR) language
models factor the likelihood left to right or right to left, so they never see the full context, and
the OpenAI GPT could only be fine-tuned on one direction. BERT's denoising autoencoding reads both
directions, but it trains on `[MASK]` tokens that never occur in real text and it predicts masked
positions independently of one another, so it cannot model the joint distribution of the masked
tokens. XLNet asks for an objective that keeps the AR product rule and the AR use of every token as
a target while still letting each prediction depend on both sides. It permutes the factorization
order rather than the sequence: every token is predicted from all tokens that precede it in a
sampled order, so in expectation every token sees the whole context, and no artificial symbol ever
enters the input. The same model is fine-tuned like BERT for GLUE, SQuAD, RACE and document ranking,
and its relative-position encodings and segment memory carry over to long documents. XLNet
checkpoints are used today where a strong pre-trained bidirectional encoder is needed and, because
the objective is a proper likelihood, for scoring, reranking and likelihood-based evaluation.

## Key innovations

- **Permutation language modeling** (§2.2, Eq. 3): sample a permutation `z` of the token positions,
  keep the sequence in its natural order and factorize `p(x)` along `z`; a token predicts only the
  positions after it in `z`, so it may use elements to its right and to its left. The model
  parameters are shared over all `T!` orders, which removes the unidirectional limitation without a
  `[MASK]` token.
- **Two-stream attention** (§2.3, Eq. 5-7): standard self-attention gives a position the same
  representation whichever position is predicted next, because the target position itself is never
  an input. XLNet splits the computation into a content stream `h` that sees its own token (keys and
  values) and a query stream `g` that knows the token's position but not its content, and predicts
  from `g`. Both streams share the projections, the relative attention and the feed-forward weights,
  so fine-tuning simply drops the query stream.
- **Partial prediction and span sampling** (§2.3, §3.1): only the last `1/K` positions of the
  permutation (those with the longest context) are predicted, which reduces the optimization
  difficulty and saves the query stream of the other positions; at pre-training the target spans
  have length 1 to 5 inside a context of `K·L` tokens, and `K = 6` for XLNet-Large.
- **Relative segment encodings** (§2.5): whether two positions are in the same segment is scored by
  one of two learned vectors per head, a third term of the attention, instead of the absolute
  segment embedding BERT adds to the input. A model can then be fine-tuned on more than two
  segments.
- **Transformer-XL as the backbone** (§2.4): relative positional encodings and the segment
  recurrence mechanism are integrated into the permutation setting, so a segment attends to cached
  content states of earlier segments; the paper's ablation attributes part of the gain over BERT to
  this backbone alone.

## Architecture

XLNet is the Transformer-XL decoder without the causal mask; the factorization order is expressed
entirely by the attention masks. The input is the BERT-style sentence pair
`[A] <sep> [B] <sep> <cls>`, tokenized with SentencePiece. The content stream starts from the token
embeddings, the query stream from a learned vector `w` at every predicted position. Every layer is
post-norm: layer norm after the residual of the relative attention, then layer norm after the
residual of a position-wise feed-forward network of width `4H`. Relative attention scores the
content (`q·k`), the position (`q·r`, the sinusoid encoding of the distance, aligned with the shift
of Transformer-XL) and the segment (`q·s`, one of two learned vectors per head); the streams differ
only in their mask and their queries, and share every projection. The language-model head multiplies
the last query state by the token table and adds a bias. Reference variant: XLNet-Base, cased: 12
layers, width 768, 12 heads of size 64, feed-forward width 3,072, 32,000 SentencePiece pieces.

| Stage | Operation | Output shape |
|---|---|---|
| Input | SentencePiece ids, segment ids, factorization order, predicted positions, memory | `[N, T]`, `[N, T]`, `[N, T]`, `[N, P]`, `[12, N, M, 768]` |
| Embedding | content: 32,000×768 token table; query: the learned vector `w` per predicted position | `[N, T, 768]`, `[N, P, 768]` |
| Encoder ×12 | two-stream relative attention (content, position and segment scores), feed-forward 3,072, post-norm | `[N, T, 768]`, `[N, P, 768]` |
| LM head | query state · token tableᵀ + bias | `[N, P, 32000]` |
| Memory | the layer inputs of this segment | `[12, N, M, 768]` |

## Features

- Encoder-style pre-training with a likelihood: with the query stream dropped the model is the
  content stream, and it can score a sequence autoregressively as well as encode it.
- No `[MASK]` in the input, so fine-tuning sees exactly the pre-training distribution; every
  position carries a well-defined conditional likelihood.
- Relative positions replace the learned position table, and cached segment states extend the
  context beyond one segment (`mem_len`); the released cased checkpoints are configured without
  memory, at 512 tokens per segment.
- Two released sizes in cased form, Base (117M) and Large (340M), plus the paper's
  BooksCorpus/Wikipedia-only runs for fair comparison; the SentencePiece vocabulary has 32,000
  entries.
- Dropout 0.1 on the hidden states and 0.1 on the attention probabilities (the GELU dropout is 0);
  identity at inference, so the exported graph is dense.
- Fine-tuning follows BERT with one classification, span-extraction or multiple-choice head; the
  query stream, the permutation mask and `K` are training-time concepts only.

## Compute and data

- **Training data:** Wikipedia (2.78B), BooksCorpus (1.09B), Giga5 (4.75B), ClueWeb 2012-B (4.30B)
  and Common Crawl (19.97B) subword pieces, 32.89B in total after aggressive filtering of the two
  web corpora.
- **Training cost:** XLNet-Large: 512 TPU v3 chips, 500K steps at batch 8192 and 512 tokens, about
  5.5 days; Adam weight decay, learning rate 4e-4 with 40K warmup steps and linear decay, `K = 6`,
  bidirectional data pipeline with half the batch per direction. The model still underfits at the
  end.
- **Results:** XLNet-Large with full data reaches SQuAD 2.0 dev EM/F1 87.9/90.6, SQuAD 1.1 dev
  89.7/95.1, RACE 85.4 and ClueWeb09-B NDCG@20 31.10; single models on GLUE dev score MNLI 90.8,
  QNLI 94.9, SST-2 97.0, CoLA 69.0 and STS-B 92.5. Trained on BooksCorpus/Wikipedia only with BERT's
  hyper-parameters, XLNet-Large-wikibooks beats the best of three BERT-Large variants on all eleven
  reported metrics (SQuAD 1.1 88.2/94.0 against 86.7/92.8, RACE 77.4 against 75.1). XLNet-Base with
  `K = 6` reaches RACE 66.66 and SQuAD 2.0 78.18 EM against BERT-Base's 64.3 and 73.66 in the
  ablation.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| XLNet-Base | 2019 | 12 layers, width 768, 12 heads, feed-forward 3072, 117M parameters; released in July 2019, trained on the full data | — |
| XLNet-Large | 2019 | 24 layers, width 1024, 16 heads, feed-forward 4096; 340M parameters | — |
| XLNet-Large-wikibooks | 2019 | Pre-trained on BooksCorpus and Wikipedia with BERT's recipe, for the fair comparison | — |
| Transformer-XL | 2019 | The backbone: segment recurrence and relative encodings, with a causal mask | [Transformer-XL](transformer-xl.md) |
| BERT | 2018 | Denoising autoencoding with `[MASK]` instead of permutation language modeling | [BERT](bert.md) |
| RoBERTa | 2019 | BERT with a longer recipe, no NSP and more data; the scaling comparison of the paper | — |
| ALBERT | 2019 | Factorized embeddings and one shared layer, 12M parameters in the base size | [ALBERT](albert.md) |
| DeBERTa | 2020 | Disentangled content and relative-position attention, an enhanced mask decoder | [DeBERTa](deberta.md) |
| ELECTRA | 2020 | Replaced-token detection on all positions, a cheaper pre-training objective | [ELECTRA](electra.md) |

## Lineage

- **Predecessors:** [BERT](bert.md) (the two-segment input format, the fine-tuning protocol and the
  objective it argues against), [Transformer-XL](transformer-xl.md) (the relative encodings and the
  segment recurrence), [Transformer](transformer.md) (the block), GPT (the autoregressive
  formulation) and orderless NADE (permutation-based AR modeling).
- **Successors:** no successor of its own. The permutation objective influenced later
  likelihood-based and retrieval-oriented pre-training, the relative encodings and the memory
  mechanism travel into long-context models, and the encoder line itself continues with RoBERTa,
  [ALBERT](albert.md), [ELECTRA](electra.md), [DeBERTa](deberta.md) and ModernBERT.

## Strengths and weaknesses

### Strengths

- Removes the pre-train/fine-tune discrepancy and the independence assumption of masked language
  modeling while keeping a proper autoregressive likelihood.
- Learns from both sides at every position, and the paper's ablations show the permutation objective
  and the Transformer-XL backbone each contribute over BERT.
- Relative positions and segment memory make long contexts natural; the gain is largest on reading
  comprehension (SQuAD, RACE) and document ranking.
- One checkpoint serves classification, question answering, multiple choice, sequence tagging and
  likelihood scoring, with the same fine-tuning recipe as BERT.

### Weaknesses

- Expensive: 5.5 days on 512 TPU v3 chips for the large model, and the two-stream pre-training pays
  an extra query stream through every layer.
- The release lags the state of the art on GLUE by small margins (RoBERTa and DeBERTa overtook it),
  while needing a more complex objective and mask machinery.
- The released cased checkpoints are configured with `mem_len = 0`, so the long-context benefit of
  the recurrence appears only in the ablations and in re-training.
- The factorization order, the predicted positions and the two streams are pre-training machinery
  that fine-tuning drops, so the model that is used in the end is a plain bidirectional encoder.
- Permutation sampling, partial prediction and the second stream are extra training code that
  fine-tuning no longer uses, and the released tokenizer differs from BERT's, so vocabularies are
  not interchangeable.

## SiNND

```sinnd
import std.nn

layer RelativeAttention(x: [N, Q, D], context: [N, K, D], positions: [R, D], other: [N, T, K],
                        mask: [N, T, K], at: [N, Q, T] = nothing; heads: int) -> (y: [N, Q, D]) {
    """
    Attention of Transformer-XL with a third score for the segments (paper §2.5): `q k + u k`
    compares the contents, `q W r_d + v W r_d` the distance `d` and `q s + b s` whether both tokens
    are of the same segment. `at` places the `Q` queries at tokens of the segment.
    """
    let W = D / heads
    param u: [heads, 1, W]
    param v: [heads, 1, W]
    param b: [heads, 1, W]
    param segment_embedding: [2, heads, W]
    q = Linear(x, out=D, use_bias=false)
    if !isnothing(at) {
        q = at' * q
    }
    q = Rearrange(q, [N, T, (heads, W)], [N, heads, T, W])
    k = Rearrange(Linear(context, out=D, use_bias=false), [N, K, (heads, W)], [N, heads, W, K])
    values = Rearrange(Linear(context, out=D, use_bias=false), [N, K, (heads, W)], [N, heads, K, W])
    r = Rearrange(Linear(positions, out=D, use_bias=false), [R, (heads, W)], [heads, W, R])
    s = (q .+ b) * Rearrange(segment_embedding, [two, heads, W], [heads, W, two])
    scores = (q .+ u) * k + RelativeShift((q .+ v) * r; cols=K)
    scores = scores .+ Where(Unsqueeze(other, axis=1), s[..., 1:2], s[..., 0:1])
    a = Softmax(scores / sqrt(W) .+ Unsqueeze(mask, axis=1)) * values
    a = Rearrange(a, [N, heads, T, W], [N, T, (heads, W)])
    if !isnothing(at) {
        a = at * a
    }
    y = Linear(a, out=D, use_bias=false)
}

layer Block(x: [N, Q, D], context: [N, K, D], positions: [R, D], other: [N, T, K],
            mask: [N, T, K], at: [N, Q, T] = nothing; heads: int, hidden: int) -> (y: [N, Q, D]) {
    """Relative attention and a feed-forward network, each normalized after its residual."""
    x = LayerNorm(x + RelativeAttention(x, context, positions, other, mask, at; heads), eps=1e-12)
    y = LayerNorm(x + MLP(x; hidden, act=GELU(; approximate=:tanh)), eps=1e-12)
}

model XLNet(@dtype(:int64) ids: [N, T], @dtype(:int64) segments: [N, T],
            @dtype(:int64) order: [N, T], @dtype(:int64) targets: [N, P],
            memory: [layers, N, M, dim]; vocab: int = 32000, dim: int = 768, layers: int = 12,
            heads: int = 12, hidden: int = 3072)
    -> (logits: [N, P, vocab], next_memory: [layers, N, M, dim]) {
    """
    Pre-training of XLNet-Base with two streams (paper §2.3). `order` is the factorization order: 0
    for the tokens that are given and 1, 2, ... for the others; `logits[:, p]` scores the token at
    `targets[:, p]` given those before it in this order. `memory` holds the inputs of every layer
    for the `M` tokens before the segment.
    """
    param words: [vocab, dim]
    param query: [1, 1, dim]
    param output_bias: [vocab]
    let K = M + T
    # a token is seen by the tokens after it in the order, and in the content stream by itself
    before = (Unsqueeze(order, axis=1) .== 0) .| (Unsqueeze(order, axis=1) .< Unsqueeze(order, axis=2))
    self = Unsqueeze(arange(T), axis=1) .== arange(T)
    remembered = zeros([N, T, M])
    query_mask = Concat(remembered, Where(before, 0.0, -1e30), axis=2)
    content_mask = Concat(remembered, Where(before .| self, 0.0, -1e30), axis=2)
    keys = Concat(Expand(arange(1), [N, M]), segments, axis=1)              # the memory is segment 0
    other = Unsqueeze(segments, axis=2) .!= Unsqueeze(keys, axis=1)
    positions = SinusoidalPositions(arange(-T, start=K - 1, step=-1.0); dim, order=:sin_cos)
    at = Where(Unsqueeze(targets, axis=2) .== arange(T), 1.0, 0.0)
    h = Gather(words, ids)
    g = Expand(query, [N, P, dim])
    states = for i in 0:layers {
        let block = Block(; heads, hidden)
        context = Concat(memory[i], h, axis=1)
        g = block(g, context, positions, other, query_mask, at)
        h = block(h, context, positions, other, content_mask)
        yield context[:, T:end]
    }
    next_memory = Stack(states..., axis=0)
    logits = g * words' .+ output_bias
}

model XLNetClassifier(@dtype(:int64) ids: [N, T], @dtype(:int64) segments: [N, T],
                      @dtype(:int64) mask: [N, T]; vocab: int = 32000, dim: int = 768,
                      layers: int = 12, heads: int = 12, hidden: int = 3072, classes: int = 2)
    -> (prob: [N, classes]) {
    """
    Fine-tuned for the classification of a sentence or a pair, with the content stream only. The
    last token is <cls>; tokens with `mask` 0 are padding, which stands before the text.
    """
    padding = Unsqueeze(mask, axis=1) .== 0
    self = Unsqueeze(arange(T), axis=1) .== arange(T)
    bias = Where(padding .& !self, -1e30, 0.0)
    other = Unsqueeze(segments, axis=2) .!= Unsqueeze(segments, axis=1)
    positions = SinusoidalPositions(arange(-T, start=T - 1, step=-1.0); dim, order=:sin_cos)
    h = Embedding(ids; num=vocab, dim)
    for i in 0:layers {
        h = Block(h, h, positions, other, bias; heads, hidden)
    }
    prob = Softmax(Linear(tanh(Linear(h[:, -1], out=dim)), out=classes))
}
```

- **Fidelity:** faithful to XLNet-Base, cased (`xlnet/xlnet-base-cased`): 116,750,336 parameters,
  those of the checkpoint (24,576,000 for the token table, 768 for the query vector `w`, 32,000 for
  the head bias and 7,678,464 per layer). `layers=24, dim=1024, heads=16, hidden=4096` gives
  XLNet-Large. The sampling of the factorization order and of the spans, dropout 0.1 and the
  tokenizer stay outside the graph, as BERT's masking does; the released configuration has no memory
  (`M = 0`), which the block allows.
- **Factorization order:** `order` is 0 for the tokens that are given (`<sep>`, `<cls>` and the
  tokens that are not predicted) and 1, 2, ... for the predicted ones. A token sees a token of order
  0 and every token before it in the order, and in the content stream itself; this is the
  `perm_mask` that `data_utils._local_perm` of the official code samples, written as the order
  itself. `targets` holds the positions that are predicted (`target_mapping`), so `logits` has one
  row per prediction. With `targets` empty and every order 0, the content stream alone is the
  fine-tuning path, which `XLNetClassifier` shows.
- **Two streams:** both streams share the projections, the relative positions and the segment
  vectors, which the block expresses as one `let` instance of `Block` applied twice. The query
  stream runs over the `P` predicted positions only, as the official code does with
  `target_mapping`, so its cost grows with the number of predictions, not with the text.
- **GELU:** the official TensorFlow code computes the `tanh` approximation, which is what the
  released weights were trained with, so the block uses `GELU(approximate=:tanh)`. The
  `transformers` port maps the configured `gelu` to the exact form instead.
- **Std ops:** `Linear`, `Rearrange`, `RelativeShift`, `Where`, `Unsqueeze`, `Softmax`, `sqrt`,
  `LayerNorm`, `MLP`, `GELU`, `arange`, `zeros`, `Concat`, `Expand`, `SinusoidalPositions`,
  `Gather`, `Stack`, `Embedding`, `tanh`.
- **Local layers:** `RelativeAttention` (the three score terms and the query-stream placement) and
  `Block` (one post-norm layer).
- **ONNX:** both models export with `sinnd-onnx` at opset 23 / IR 11 (1,320 and 628 nodes). With the
  released weights the pre-training graph matches `XLNetLMHeadModel` within 1.2e-4 on logits of
  range −34 to 12 for `T` = 64 and 256 with memory and random factorization orders, with the same
  argmax, and the cached memory within 4.3e-4 of its states; a 3-layer, 32-wide copy matches within
  2.4e-6, and the classifier (117,309,698 parameters) within 1.8e-7. Asked to fill four hidden
  tokens of a sentence about the Danube in two different factorization orders, the model names
  *Vienna*, *Black* and *Sea* in both.

## References

- **Paper:** Zhilin Yang, Zihang Dai, Yiming Yang, Jaime Carbonell, Ruslan Salakhutdinov, Quoc V.
  Le, "XLNet: Generalized Autoregressive Pretraining for Language Understanding", NeurIPS 2019.
  <https://arxiv.org/abs/1906.08237>
- **Code:** <https://github.com/zihangdai/xlnet> (`modeling.py`, Apache-2.0)
- **Reference implementation:** `XLNetLMHeadModel` in Hugging Face `transformers` with the released
  checkpoint <https://huggingface.co/xlnet/xlnet-base-cased>
- **Further reading:** Zihang Dai et al., "Transformer-XL: Attentive Language Models Beyond a
  Fixed-Length Context", ACL 2019, <https://arxiv.org/abs/1901.02860>; Yinhan Liu et al., "RoBERTa:
  A Robustly Optimized BERT Pretraining Approach", 2019, <https://arxiv.org/abs/1907.11692>; Benigno
  Uria, Marc-Alexandre Côté, Karol Gregor, Iain Murray, Hugo Larochelle, "Neural Autoregressive
  Distribution Estimation", JMLR 2016, <https://arxiv.org/abs/1605.02226>
