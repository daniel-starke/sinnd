---
name: BART
aliases: [Bidirectional and Auto-Regressive Transformers]
authors: [Mike Lewis, Yinhan Liu, Naman Goyal, Marjan Ghazvininejad, Abdelrahman Mohamed, et al.]
organization: [Facebook AI]
published: 2019-10-29
venue: ACL 2020
field: language
fields: [sequence]
tags: [transformer, encoder-decoder, pre-training, denoising, text-infilling, sentence-permutation, learned-position-embeddings, post-norm, summarization, sequence-to-sequence]
parameters:
  BART-base: 139M
  BART-large: 406M
license: MIT
sinnd: faithful
---

# BART

A [Transformer](transformer.md) encoder-decoder that is pre-trained to restore corrupted text: a
bidirectional encoder reads a document with masked spans and shuffled sentences, and a decoder
writes the original from left to right. It matches RoBERTa on GLUE and SQuAD and set the state of
the art in abstractive summarization.

## Purpose and applications

[BERT](bert.md) reads text in both directions but predicts the masked tokens independently of each
other, which makes it a poor generator; [GPT](gpt.md) generates text but sees only the words to the
left. BART combines both in one sequence-to-sequence model: a corrupted document goes into the
encoder and the decoder learns to write the original one. Since input and output are separate
sequences, the corruption can be of any kind and may change the length of the text.

After pre-training, BART is fine-tuned for generation, with the input in the encoder and the output
in the decoder: summarization, dialogue, answering questions with long texts. For classification the
same text goes into encoder and decoder, and the state of a final end token feeds a classifier. For
translation into English a new encoder for the source language is trained in front of the whole
model (§3). The released `bart-large-cnn` is a common summarization model.

## Key innovations

- **Denoising with arbitrary corruption**: the paper compares token masking, token deletion, text
  infilling, sentence permutation and document rotation with one model and one data set (§2.2, §4).
  Rotation and permutation alone work poorly; masking, deletion and infilling work well.
- **Text infilling**: spans with lengths from a Poisson distribution (`λ = 3`) are each replaced by
  a single mask token, so the model must also find out how many tokens are missing. A span of length
  0 inserts a mask token.
- **One pre-trained model for understanding and generation**: a sequence-to-sequence model that
  gives up little in classification and question answering and generates well.
- **Translation with a pre-trained English model**: a new encoder maps foreign words to inputs that
  BART can turn into English, trained first with most of BART frozen (§3.4).

## Architecture

The encoder-decoder follows the [Transformer](transformer.md), with GELU instead of ReLU: encoder
layers of self-attention and a feed-forward network, decoder layers of causal self-attention,
attention over the encoder output and a feed-forward network, each followed by the residual sum and
layer normalization. Encoder and decoder share the token embeddings, which are also the output
layer, and each has its own learned position embeddings; the sum is normalized before the first
layer. Unlike [BERT](bert.md) there is no additional layer before the prediction of the words. The
decoder starts with the end token `</s>`. Reference variant: BART-base with 6 + 6 layers, width 768,
12 heads and feed-forward width 3072.

| Stage | Operation | Output shape |
|---|---|---|
| Input | corrupted text with padding mask; `</s>` and the original text | `[N, T]`, `[N, L]` |
| Embedding | token + position, layer normalization | `[N, T, 768]`, `[N, L, 768]` |
| Encoder x6 | self-attention, feed-forward network | `[N, T, 768]` |
| Decoder x6 | causal self-attention, attention over the encoder output, feed-forward network | `[N, L, 768]` |
| Output | product with the transposed embedding table | `[N, L, 50265]` |
| Summary (BART-large) | beam search with 4 hypotheses | `[N, 141]` |

## Features

- At most 1024 tokens on each side, the byte-pair encoding of GPT-2 with 50,265 entries (50,264 in
  some fine-tuned models).
- Generation token by token; the summarization search enforces a minimum length and forbids repeated
  trigrams.
- Can fill masks with several words, since one mask stands for a whole span.
- Released weights: base and large, and large models fine-tuned on MNLI, CNN/Daily Mail and XSum.
- Fine-tuning the large model for summarization takes about 5 hours on 8 V100 according to the
  official repository.

## Compute and data

- **Training data:** for the large model 160 GB of news, books, stories and web text, as for
  RoBERTa; books and Wikipedia for the comparison of the corruptions.
- **Training cost:** BART-large was trained for 500,000 steps with a batch size of 8000, with 30% of
  the tokens masked by infilling and all sentences permuted, and without dropout in the last 10% of
  the steps (§5.1); hardware is not reported.
- **Results** (BART-large): SQuAD 1.1 F1 94.6 and 2.0 F1 89.2, MNLI 89.9, SST-2 96.6, close to
  RoBERTa (94.6, 89.4, 90.2, 96.4). ROUGE-1, ROUGE-2 and ROUGE-L: CNN/Daily Mail 44.16, 21.28 and
  40.90, XSum 45.14, 22.27 and 37.25, about 6 points more than the best earlier system; ELI5 30.6,
  6.2 and 24.3. WMT16 Romanian to English 37.96 BLEU against 36.80 of a Transformer with
  back-translated data.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| BART-large | 2019 | 12 + 12 layers, width 1024, 16 heads, feed-forward width 4096; 406M parameters | — |
| mBART | 2020 | Pre-trained on 25 languages for translation, with a token for the language | — |
| mBART-50 | 2020 | Extended to 50 languages, fine-tuned for many translation directions at once | — |
| PLBART | 2021 | Pre-trained on Java and Python functions and their descriptions | — |
| BARTpho | 2021 | The large architecture for Vietnamese, with syllables or words as units | — |
| T5 | 2019 | Encoder-decoder with relative positions that predicts only the missing spans | [T5](t5.md) |

## Lineage

- **Predecessors:** [Transformer](transformer.md) (architecture), [BERT](bert.md) (masking,
  encoder), [GPT](gpt.md) (decoder, GELU), RoBERTa (data and training scale), SpanBERT (masked
  spans), MASS (masked sequence-to-sequence pre-training), [XLNet](xlnet.md) and UniLM as compared
  objectives.
- **Successors:** mBART, mBART-50, PLBART, BARTpho; the text decoder of [Donut](donut.md).

## Strengths and weaknesses

### Strengths

- One pre-trained model for classification, question answering and generation.
- Large gains in abstractive summarization, about 6 ROUGE points on XSum over a system based on
  [BERT](bert.md).
- The corruption can be exchanged without changing the model.
- Only about 10% more parameters than a BERT of the same size (§2.1).

### Weaknesses

- For classification the text passes through encoder and decoder.
- Predicts the whole document in pre-training, also the parts that are not corrupted; [T5](t5.md)
  shortens the targets to the missing spans.
- Worse than a plain language model on ELI5 among the pre-training objectives, where the input says
  little about the output (Table 1).
- At most 1024 tokens with quadratic attention, so long documents are cut off.
- Summaries can contain claims that the text does not support; the paper shows an example (§6).

## SiNND

```sinnd
import std.nn

layer Embed(@dtype(:int64) tokens: [N, L], words: [V, D]; positions: int) -> (y: [N, L, D]) {
    """Word vectors plus learned vectors of the positions (the first two rows are unused), normalized."""
    y = LayerNorm(Gather(words, tokens) .+ Embedding(arange(L + 2, start=2); num=positions + 2, dim=D))
}

layer Encoder(@dtype(:int64) source: [N, T], @dtype(:int64) mask: [N, T], words: [V, D]; layers: int,
              heads: int, hidden: int, positions: int) -> (memory: [N, T, D], bias: [N, 1, 1, T]) {
    """
    Reads the corrupted text in both directions; tokens with `mask` 0 are padding. Every residual
    sum is normalized, as in the original Transformer.
    """
    bias = Where(Unsqueeze(Unsqueeze(mask, axis=1), axis=1) .== 0, -inf, 0.0)
    x = Embed(source, words; positions)
    for i in 0:layers {
        x = LayerNorm(x + MultiHeadAttention(x; mask=Expand(bias, [N, 1, T, T]), heads))
        x = LayerNorm(x + MLP(x; hidden))
    }
    memory = x
}

layer Decoder(@dtype(:int64) tokens: [N, L], memory: [N, T, D], bias: [N, 1, 1, T], words: [V, D];
              layers: int, heads: int, hidden: int, positions: int) -> (y: [N, L, D]) {
    """
    Writes the original text from left to right: causal self-attention, attention over the output
    of the encoder and a feed-forward network.
    """
    y = Embed(tokens, words; positions)
    for i in 0:layers {
        y = LayerNorm(y + MultiHeadAttention(y; heads, causal=true))
        y = LayerNorm(y + MultiHeadAttention(y, memory, Expand(bias, [N, 1, L, T]); heads))
        y = LayerNorm(y + MLP(y; hidden))
    }
}

model BART(@dtype(:int64) source: [N, T], @dtype(:int64) mask: [N, T], @dtype(:int64) target: [N, L];
           vocab: int = 50265, dim: int = 768, layers: int = 6, heads: int = 12,
           hidden: int = 3072, positions: int = 1024) -> (logits: [N, L, vocab]) {
    """
    BART-base: `source` is the corrupted text, `target` is </s> followed by the original one, and
    `logits[:, t]` scores the token after `target[:, t]`.
    """
    param words: [vocab, dim]
    (memory, bias) = Encoder(source, mask, words; layers, heads, hidden, positions)
    logits = Decoder(target, memory, bias, words; layers, heads, hidden, positions) * words'
}

model BARTSummarize(@dtype(:int64) source: [N, T], @dtype(:int64) mask: [N, T];
                    vocab: int = 50264, dim: int = 1024, layers: int = 12, heads: int = 16,
                    hidden: int = 4096, positions: int = 1024, beam: int = 4,
                    penalty: float = 2.0, min_len: int = 55, max_len: int = 140, bos: int = 0,
                    pad: int = 1, eos: int = 2) -> (summary: [N, max_len + 1], score: [N]) {
    """
    BART-large fine-tuned on CNN/Daily Mail with the beam search of the official code: summaries
    start with <s>, have at least `min_len` tokens before </s> and no trigram twice. Of the 2
    `beam` best continuations, those among the first `beam` that end are finished summaries and
    the best `beam` others go on, until `beam` summaries are finished. `score` is the log
    probability divided by `length^penalty`.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, heads, hidden, positions)
    (memory, bias) = Encoder(source, mask, words; layers, heads, hidden, positions)
    sentence = FloorDiv(arange(N * beam), beam)
    memory = Gather(memory, sentence)
    bias = Gather(bias, sentence)
    tokens = Expand(arange(eos + 1, start=eos), [N * beam, max_len + 2])  # </s>, then the summary
    summary = Expand(arange(pad + 1, start=pad), [N, max_len + 1])
    score = full([N], -inf)
    finished = Expand(arange(1), [N])                                   # summaries per sentence
    # the hypotheses are equal at the start: only one of them may be extended
    scores = Expand(Where(Unsqueeze(arange(beam), axis=0) .== 0, 0.0, -inf), [N, beam])
    word_ids = arange(vocab)
    step = arange(1)
    length = ones([1])
    while Any(finished .< beam), max=max_len + 1 {
        # the causal decoder reads the whole prefix again instead of keeping its keys and values
        y = Gather(decoder(tokens, memory, bias, words), step[0]; axis=1)
        log_probs = LogSoftmax(y * words')
        # a word is barred if the last two words and it are a trigram of the prefix
        last = Gather(tokens, step[0]; axis=1)
        before = Gather(tokens, max(step - 1, 0)[0]; axis=1)
        seen = (tokens[:, 0:max_len] .== Unsqueeze(before, axis=1)) .& (tokens[:, 1:max_len + 1] .== Unsqueeze(last, axis=1)) .& (arange(max_len) .+ 2 .<= step)
        repeats = Any(Unsqueeze(Where(seen, tokens[:, 2:max_len + 2], -1), axis=2) .== word_ids; axes=(1,))
        is_end = word_ids .== eos
        first = (step .== 0) .& (word_ids .!= bos)
        barred = first .| (word_ids .== pad) .| (is_end .& (step .< min_len)) .| (!is_end .& (step .>= max_len)) .| repeats
        total = Unsqueeze(scores, axis=2) .+ Rearrange(Where(barred, -inf, log_probs), [(N, beam), V], [N, beam, V])
        (best, index) = TopK(Rearrange(total, [N, B, V], [N, (B, V)]); k=2beam)
        row = FloorDiv(index, vocab) .+ Unsqueeze(arange(N) * beam, axis=1)
        word = Mod(index, vocab)
        ends = (word .== eos) .& (best .> -inf)
        # finished summaries: at most `beam` per sentence
        among = ends .& (arange(2beam) .< beam)
        counted = CumSum(Where(among, 1, 0); axis=1) .+ Unsqueeze(finished, axis=1)
        taken = among .& (counted .<= beam)
        (top, at) = TopK(Where(taken, best ./ length.^penalty, -inf); k=1)
        prefix = Gather(tokens, GatherElements(row, at; axis=1)[:, 0])[:, 1:end]
        better = top .> Unsqueeze(score, axis=1)
        ended = Where(arange(max_len + 1) .< step, prefix, Where(arange(max_len + 1) .== step, eos, pad))
        summary = Where(better, ended, summary)
        score = max(score, top[:, 0])
        finished = min(counted[:, -1], beam)
        # the best continuations that go on
        (_, open) = TopK(arange(2beam) .+ Where(ends, 2beam, 0); k=beam, largest=false)
        scores = GatherElements(best, open; axis=1)
        tokens = Gather(tokens, Reshape(GatherElements(row, open; axis=1), [N * beam]))
        step = step + 1
        length = length + 1
        tokens = Where(Unsqueeze(arange(max_len + 2), axis=0) .== step,
                       Reshape(GatherElements(word, open; axis=1), [N * beam, 1]), tokens)
    }
}
```

- **Fidelity:** faithful: `BART` is BART-base with 139,420,416 parameters, exactly the released
  checkpoint; `layers=12, dim=1024, heads=16, hidden=4096` gives BART-large with 406,291,456.
  `BARTSummarize` has the size of the released `bart.large.cnn` (406,290,432) and the search of the
  official `summarize.py`: beam 4, length penalty 2, 55 to 140 tokens, no repeated trigram. For XSum
  it is `beam=6, penalty=1.0, min_len=10, max_len=60`. The search reads the whole prefix again in
  every step instead of keeping keys and values, which gives the same result. Left out: the
  corruption of the text, dropout, the tokenizer and the other fine-tuned heads.
- **Std ops:** `LayerNorm`, `Gather`, `Embedding`, `arange`, `Where`, `Unsqueeze`,
  `MultiHeadAttention`, `Expand`, `MLP`, `FloorDiv`, `full`, `ones`, `Any`, `LogSoftmax`, `max`,
  `Rearrange`, `TopK`, `Mod`, `CumSum`, `GatherElements`, `min`, `Reshape`.
- **Local layers:** `Embed`, `Encoder`, `Decoder`.
- **ONNX:** both models export with `sinnd-onnx` (329 and 289 nodes; the search is a `Loop`). With
  the released weights of BART-base the logits agree with `transformers` within 8e-5 for texts of up
  to 64 tokens with padding. The search returns the same texts as a list-based one written after
  `fairseq` for five settings with small random models (80 texts, scores equal within 3e-6), and
  with the released weights of `bart.large.cnn` the same summary of 73 tokens for a news text of 314
  tokens.

## References

- **Paper:** Mike Lewis, Yinhan Liu, Naman Goyal, Marjan Ghazvininejad, Abdelrahman Mohamed, Omer
  Levy, Ves Stoyanov, Luke Zettlemoyer, "BART: Denoising Sequence-to-Sequence Pre-training for
  Natural Language Generation, Translation, and Comprehension", ACL 2020.
  <https://arxiv.org/abs/1910.13461>
- **Code:** <https://github.com/facebookresearch/fairseq/tree/main/examples/bart>
- **Reference implementation:** `BartForConditionalGeneration` in Hugging Face `transformers` with
  the released weights <https://huggingface.co/facebook/bart-base>
- **Further reading:** Yinhan Liu et al., "Multilingual Denoising Pre-training for Neural Machine
  Translation" (mBART), 2020 <https://arxiv.org/abs/2001.08210>; Yuqing Tang et al., "Multilingual
  Translation with Extensible Multilingual Pretraining and Finetuning" (mBART-50), 2020
  <https://arxiv.org/abs/2008.00401>; Wasi Uddin Ahmad, Saikat Chakraborty, Baishakhi Ray, Kai-Wei
  Chang, "Unified Pre-training for Program Understanding and Generation" (PLBART), 2021
  <https://arxiv.org/abs/2103.06333>; Nguyen Luong Tran, Duong Minh Le, Dat Quoc Nguyen, "BARTpho:
  Pre-trained Sequence-to-Sequence Models for Vietnamese", 2021 <https://arxiv.org/abs/2109.09701>;
  Kaitao Song, Xu Tan, Tao Qin, Jianfeng Lu, Tie-Yan Liu, "MASS: Masked Sequence to Sequence
  Pre-training for Language Generation", 2019 <https://arxiv.org/abs/1905.02450>
