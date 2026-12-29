---
name: Longformer
aliases: [Long-Document Transformer]
authors: [Iz Beltagy, Matthew E. Peters, Arman Cohan]
organization: [Allen Institute for AI]
published: 2020-04-10
field: language
fields: [language/embedding]
tags: [transformer, self-attention, sparse-attention, sliding-window, global-attention, long-context, encoder, pre-training, roberta]
parameters:
  Longformer-base-4096: 149M
  Longformer-large-4096: 435M
license: Apache-2.0
sinnd: faithful
---

# Longformer

Longformer replaces the quadratic self-attention of the Transformer encoder with a sliding window of
`w` tokens plus a few tokens with global attention, so that one network reads documents of 4,096
tokens at the compute of RoBERTa on 512 and scales linearly in the sequence length.

## Purpose and applications

BERT-style encoders stop at 512 tokens: beyond that the attention matrix, not the feed-forward
network, sets the cost. Longformer keeps the same block and changes only the attention pattern
(§3.1). Every token attends to the `w/2` tokens on each side; stacking windowed layers grows the
receptive field to `l × w` at the top, and a small, task-chosen set of tokens — `[CLS]` for
classification, all question tokens for question answering — attends to the whole sequence and is
attended by it. Because the number of those tokens does not grow with the input, the cost stays
`O(n × w)`. The released checkpoints start from RoBERTa (the extra position embeddings are copies of
RoBERTa's 512) and continue masked-language-model pre-training on a long-document corpus, so
fine-tuning keeps RoBERTa's recipe and needs no new architecture.

Longformer is the reference point for long-context encoders: BigBird, ETC and LED build on the same
pattern, and the model is still fine-tuned for document classification, long-form QA and
coreference, as well as used as a frozen text encoder.

## Key innovations

- **Sliding window attention**: each token reads the `1/2 w` tokens on each side, a band of the
  attention matrix that costs `O(n × w)` instead of `O(n²)`; the receptive field of `l` stacked
  layers is `l × w`, so global information still reaches every position.
- **Dilated sliding window**: the window can skip every `d`-th token, which grows the receptive
  field to `l × d × w` without more computation; used for autoregressive language modelling, where a
  few heads dilate and the rest stay local (§4.1). The released encoder checkpoints use no dilation
  — adding it to RoBERTa-initialized weights hurt.
- **Global attention**: a few input positions attend to all tokens and are attended by all, which
  gives the task its inductive bias (a `[CLS]` summary, question tokens that can compare themselves
  with the document) at `O(n)` cost.
- **Separate projections for global attention**: the global query, key and value come from their own
  linear projections `Q_g`, `K_g`, `V_g` (Eq. (1)-(2)), so a global token does not have to express
  both its local and its global role with one weight matrix.
- **Copy initialization of the long position table**: the 512 rows of RoBERTa's learned position
  embeddings are tiled to 4,096 rows instead of being re-initialized, which preserves the local
  attention bias and lets continued pre-training converge in few updates (Table 5: BPC 1.957 before
  pre-training, 1.753 after 2K updates and 1.705 after 65K).
- **Chunked computation of the band**: the band is computed on blocks of `w/2` tokens that each
  attend to three blocks, so the memory grows linearly in the length without a sparse kernel
  (`sliding_chunks.py`); the released encoders use this path.

## Architecture

Longformer is RoBERTa's post-norm encoder block with the attention pattern replaced: multi-head
self-attention over a band and the global columns, the output projection and residual, then the
3,072-wide GELU feed-forward network, each in a residual connection followed by a layer norm. The
input embedding sums the 50,265-entry byte-level BPE table, the 4,098-row position table (position
ids start at 2, RoBERTa's `padding_idx + 1`) and a one-row segment table, then applies a layer norm.
Reference variant: Longformer-base-4096 — 12 layers, width 768, 12 heads, window 512, global
attention on the tokens the task chooses.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids, padding mask, positions of the global tokens | `[N, T]`, `[N, T]`, `[N, G]`, `T ≤ 4096` |
| Embedding | word + position + segment tables, layer norm | `[N, T, 768]` |
| Encoder ×12 | local attention (window 512) and the global tokens, GELU 3072, post-norm | `[N, T, 768]` |
| Masked-LM head | `768 → 768`, GELU, layer norm, decoder tied to the table | `[N, T, 50265]` |

Attention per layer: `q = Q x`, `k = K x`, `v = V x` for the local path; a global row uses
`q_g = Q_g x`, `k_g = K_g x`, `v_g = V_g x` over the whole sequence. Local row `i` scores the band
`|i - j| ≤ 256` and the global columns in one softmax, and a global row replaces that output
entirely with its own attention over all positions, which is why a global token can read all 4,096
positions with weights of its own.

## Features

- 4,096 tokens of bidirectional context at the cost of 512 (window 512), linear in the input length;
  RoBERTa-compatible architecture, tokenizer and fine-tuning recipes.
- Global attention is an input (`global_attention_mask` in the reference implementation): `[CLS]`,
  question tokens, or every token of a short document; the number of global tokens is a dimension of
  the graph, not a constant.
- Released `longformer-base-4096` and `longformer-large-4096` checkpoints, plus variants fine-tuned
  on WikiHop, TriviaQA, HotpotQA, IMDB, and LED encoder-decoder checkpoints for summarization.
- The padding mask is an input, so texts of different lengths share a batch; no dropout at
  inference.

## Compute and data

- **Training data:** a long-document corpus compiled by the authors (see Appendix C), initialized
  from RoBERTa.
- **Training cost:** 65K gradient updates with sequences of 4,096 and batch size 64 in fairseq,
  learning rate 3e-5 with 500 warm-up steps — Longformer-base at RoBERTa-base cost, Longformer-large
  at RoBERTa-large cost; the window of 512 makes one 4,096-token sequence cost what 512 tokens cost
  in RoBERTa.
- **Results:** Longformer-base over RoBERTa-base (dev): WikiHop 75.0 / 72.4 acc, TriviaQA 75.2 /
  74.3 F1, HotpotQA 64.4 / 63.5 joint F1, OntoNotes 78.6 / 78.4 avg F1, IMDB 95.7 / 95.3 acc,
  Hyperpartisan 94.8 / 87.4 F1. Longformer-large-4096: WikiHop 81.9, TriviaQA 77.3, HotpotQA 73.2 F1
  on the leaderboards at submission (May 2020); MLM BPC 1.705 on the pre-training corpus after 65K
  updates.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Longformer-large-4096 | 2020 | 24 layers, width 1024, 16 heads, 4096-wide feed-forward; 435M parameters | — |
| Dilated sliding window | 2020 | gaps of size `d` in the window (autoregressive language modeling), receptive field `l × d × w` | — |
| BigBird | 2020 | local window + global tokens + random block attention, 4,096 tokens | — |
| ETC | 2020 | global-local attention with relative position buckets and an auxiliary CPC task | — |
| LED | 2020 | Longformer-Encoder-Decoder for summarization (version 2 of the paper), global attention on the source; `led-base-16384` reads 16,384 tokens | — |
| Sparse Transformer | 2019 | the strided and fixed sparse attention patterns that motivate a band pattern | [Sparse Transformer](sparse-transformer.md) |

## Lineage

- **Predecessors:** [BERT](bert.md) and RoBERTa (the encoder block, the tokenizer and the
  pre-train-then-fine-tune recipe, kept unchanged), [Transformer-XL](transformer-xl.md)
  (long-context attention on documents), Sparse Transformer and Image Transformer (local and strided
  attention patterns).
- **Successors:** BigBird, ETC, LED and the long-context encoder line; the sliding-window pattern is
  now standard in decoder-only models such as [Mistral](mistral.md).

## Strengths and weaknesses

### Strengths

- Linear cost in the sequence length while keeping the Transformer block, so the RoBERTa weights,
  tokenizer and fine-tuning pipeline carry over unchanged.
- Global attention adds task knowledge (a summary token, question tokens) without a task-specific
  architecture.
- Beats RoBERTa consistently on long-document tasks, by 7.4 F1 on Hyperpartisan and 2.6 points on
  WikiHop at base size, and is still competitive on short documents.
- Interpretable pattern: the band and the global columns are explicit, unlike learned sparse
  attention.

### Weaknesses

- The receptive field is local: information travels only `l × w` tokens, so a fact 3,000 tokens away
  needs many layers or a global token; Longformer-large trails a point on HotpotQA, which needs
  multi-paragraph reasoning.
- The global tokens must be chosen per task and are part of the input, so the pattern is not fully
  learned.
- The reference implementation needs the sequence padded to a multiple of the window, and dilated
  attention needs a custom CUDA kernel to be efficient.
- Superseded on long-context benchmarks by later sparse and linear-attention models and by
  long-context decoders.

## SiNND

```sinnd
import std.nn

layer ThreeBlocks(x: [N, H, B, S, E]) -> (y: [N, H, B, 3S, E]) {
    """Every block together with the block before and the block after it (zeros at the ends)."""
    padded = Pad(x, pads=(0, 0, 1, 0, 0, 0, 0, 1, 0, 0))
    y = Concat(padded[:, :, 0:B], padded[:, :, 1:B + 1], padded[:, :, 2:B + 2], axis=3)
}

layer LongformerAttention(x: [N, T, D], visible: [N, T], at: [N, G, T]; heads: int, window: int)
    -> (y: [N, T, D]) {
    """
    Sliding window and global attention (paper §3.1). A token attends to the `window / 2` tokens on
    each side and to the `G` global tokens, a global token to all tokens and with projections of
    its own. The window is computed in blocks of `window / 2` tokens that see three blocks, so the
    cost grows linearly with `T`. `at` selects the global tokens, `visible` is 0 for padding.
    """
    let W = D / heads
    let S = window ÷ 2
    q = Rearrange(Linear(x, out=D) / sqrt(W), [N, (B, S), (heads, W)], [N, heads, B, S, W])
    k = Rearrange(Linear(x, out=D), [N, T, (heads, W)], [N, heads, T, W])
    v = Rearrange(Linear(x, out=D), [N, T, (heads, W)], [N, heads, T, W])
    select = Unsqueeze(at, axis=1)
    is_global = Sum(at, axes=1) .> 0
    group "Global tokens as keys" {
        there = select * Rearrange(visible, [N, T], [N, 1, T, 1])                        # [N, 1, G, 1]
        far = q * Unsqueeze(select * k, axis=2)' .+ Unsqueeze(Where(there .> 0, 0.0, -1e4), axis=2)'
    }
    group "Sliding window" {
        distance = Unsqueeze(arange(S) + S, axis=1) .- arange(3S)
        inside = ThreeBlocks(Rearrange(Where(is_global, 0.0, visible), [N, (B, S)], [N, 1, B, S, 1]))'
        near = q * ThreeBlocks(Rearrange(k, [N, heads, (B, S), W], [N, heads, B, S, W]))'
        near = near .+ Where((inside .> 0) .& (abs(distance) .<= S), 0.0, -1e4)
    }
    a = Softmax(Concat(far, near, axis=4))
    blocks = ThreeBlocks(Rearrange(v, [N, heads, (B, S), W], [N, heads, B, S, W]))
    y = a[..., 0:G] * Unsqueeze(select * v, axis=2) + a[..., G:end] * blocks
    y = Rearrange(y, [N, heads, B, S, W], [N, (B, S), (heads, W)])
    group "Global tokens as queries" {
        qg = Rearrange(Linear(at * x, out=D) / sqrt(W), [N, G, (heads, W)], [N, heads, G, W])
        kg = Rearrange(Linear(x, out=D), [N, T, (heads, W)], [N, heads, W, T])
        vg = Rearrange(Linear(x, out=D), [N, T, (heads, W)], [N, heads, T, W])
        mask = Where(Rearrange(visible, [N, T], [N, 1, 1, T]) .> 0, 0.0, -1e4)
        whole = Rearrange(Softmax(qg * kg .+ mask) * vg, [N, heads, G, W], [N, G, (heads, W)])
        y = Where(Unsqueeze(is_global, axis=2), at' * whole, y)
    }
    y = Linear(y, out=D)
}

layer Encoder(@dtype(:int64) ids: [N, T], @dtype(:int64) mask: [N, T], @dtype(:int64) tokens: [N, G],
              words: [V, D]; layers: int, heads: int, hidden: int, window: int, positions: int)
    -> (y: [N, T, D]) {
    """
    The encoder of RoBERTa with the attention replaced. `mask` is 0 for padding, which fills the
    text up to a multiple of `window / 2` tokens; `tokens` holds the positions of the global tokens.
    """
    visible = Where(mask .== 0, 0.0, 1.0)
    at = Where(Unsqueeze(tokens, axis=2) .== arange(T), 1.0, 0.0)
    # RoBERTa counts the positions from 2 and has a single segment
    y = Gather(words, ids) .+ Embedding(arange(T + 2, start=2); num=positions, dim=D)
    param segment: [D]
    y = LayerNorm(y .+ segment)
    for i in 0:layers {
        y = LayerNorm(y + LongformerAttention(y, visible, at; heads, window))
        y = LayerNorm(y + MLP(y; hidden))
    }
}

model Longformer(@dtype(:int64) ids: [N, T], @dtype(:int64) mask: [N, T],
                 @dtype(:int64) tokens: [N, G]; vocab: int = 50265, dim: int = 768,
                 layers: int = 12, heads: int = 12, hidden: int = 3072, window: int = 512,
                 positions: int = 4098) -> (logits: [N, T, vocab]) {
    """
    Longformer-base-4096 with the masked language model head: `logits` scores the original token of
    every position. Pre-training uses no global tokens (`G = 0`).
    """
    param words: [vocab, dim]
    param output_bias: [vocab]
    y = Encoder(ids, mask, tokens, words; layers, heads, hidden, window, positions)
    logits = LayerNorm(GELU(Linear(y, out=dim))) * words' .+ output_bias
}

model LongformerClassifier(@dtype(:int64) ids: [N, T], @dtype(:int64) mask: [N, T];
                           vocab: int = 50265, dim: int = 768, layers: int = 12, heads: int = 12,
                           hidden: int = 3072, window: int = 512, positions: int = 4098,
                           classes: int = 2) -> (prob: [N, classes]) {
    """Fine-tuned for the classification of documents, with global attention on the first token <s>."""
    param words: [vocab, dim]
    first = Expand(arange(1), [N, 1])
    y = Encoder(ids, mask, first, words; layers, heads, hidden, window, positions)
    prob = Softmax(Linear(tanh(Linear(y[:, 0], out=dim)), out=classes))
}
```

- **Fidelity:** faithful to Longformer-base-4096 with the masked-language-model head of the released
  `LongformerForMaskedLM`: 148,711,257 parameters = the checkpoint's 187,905,369 minus the stored
  copy of the tied decoder matrix (38,603,520) and the pooler (590,592), which that class does not
  use. `layers=24, dim=1024, heads=16, hidden=4096` gives Longformer-large-4096. Left out: dropout
  0.1 (identity at inference), the dilated window of the language models and the tokenizer. `T` must
  be a multiple of `window / 2`, as in the reference, which pads the input to it; the padding is
  part of `mask`.
- **Local attention:** the band is computed in blocks of `window / 2` tokens, each attending to
  itself, the block before and the block after (`ThreeBlocks`), and masked to `|i - j| ≤ window /
  2`, which is the chunked path of `sliding_chunks.py`. The cost is therefore linear in `T`, not
  quadratic as a masked dense attention would be.
- **Global attention:** `tokens` holds the positions that attend to everything and that everything
  attends to. Their columns are concatenated to the band before one softmax, and their own rows are
  computed with the second set of projections (`query_global`, `key_global`, `value_global`) and
  written over the local result. An unused slot of `tokens` may point at a padding position, which
  the mask removes, so a batch may mix numbers of global tokens; `G = 0` is the pre-training
  setting.
- **Masks:** padding and the global columns use `-1e4`, the value of the reference implementation in
  float32, not `-inf`: a row of only masked keys must still give a finite softmax.
- **Std ops:** `Pad`, `Concat`, `Rearrange`, `Linear`, `sqrt`, `Unsqueeze`, `Sum`, `Where`,
  `arange`, `abs`, `Softmax`, `Gather`, `Embedding`, `LayerNorm`, `MLP`, `GELU`, `Expand`, `tanh`.
- **Local layers:** `ThreeBlocks` (a block with its neighbours), `LongformerAttention` (band, global
  columns and global rows) and `Encoder` (embeddings and the stack).
- **ONNX:** both models export with `sinnd-onnx` at opset 23 / IR 11 (1,374 and 1,378 nodes). With
  the released `allenai/longformer-base-4096` weights the masked-language-model graph matches
  `LongformerForMaskedLM` in onnxruntime within 1.5e-4 at `T` = 512 without global tokens and within
  4e-3 at 1,024 and 4,096 with them (mean 1.2e-5, logits of range −22 to 32), with the same argmax
  everywhere. A 3-layer, 32-wide copy matches within 3.2e-6 for five geometries, including one with
  a global slot on padding, and the classifier (148,660,994 parameters) within 3.0e-7. Asked for the
  masked words of *"The Danube flows through [MASK] before it reaches the Black [MASK]"*, it answers
  *Vienna* and *Sea*.

## References

- **Paper:** Iz Beltagy, Matthew E. Peters, Arman Cohan, "Longformer: The Long-Document
  Transformer", 2020. <https://arxiv.org/abs/2004.05150>
- **Code:** <https://github.com/allenai/longformer> (`longformer/longformer.py`,
  `longformer/sliding_chunks.py`, Apache-2.0)
- **Reference implementation:** `LongformerForMaskedLM` in Hugging Face `transformers` with the
  released checkpoint <https://huggingface.co/allenai/longformer-base-4096>
- **Further reading:** Manzil Zaheer et al., "Big Bird: Transformers for Longer Sequences", NeurIPS
  2020, <https://arxiv.org/abs/2007.14062>; Joshua Ainslie et al., "ETC: Encoding Long and
  Structured Inputs in Transformers", EMNLP 2020, <https://arxiv.org/abs/2004.08483>; Rewon Child,
  Scott Gray, Alec Radford, Ilya Sutskever, "Generating Long Sequences with Sparse Transformers",
  2019, <https://arxiv.org/abs/1904.10509>
