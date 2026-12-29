---
name: Sequence to sequence
aliases: [Seq2seq, Encoder-decoder LSTM, Sequence-to-sequence learning]
authors: [Ilya Sutskever, Oriol Vinyals, Quoc V. Le]
organization: [Google]
published: 2014-09-10
venue: NIPS 2014
field: language
fields: [sequence]
tags: [rnn, lstm, encoder-decoder, machine-translation, teacher-forcing, sequence-to-sequence]
parameters:
  WMT'14 En-Fr (4 x 1000, 160k/80k vocab): 384M
sinnd: faithful
---

# Sequence to sequence

Two deep LSTMs trained end to end on sentence pairs: one reads a source sentence into a single
fixed-size state vector, the other turns that vector into the translation, word by word. An ensemble
of five was the first purely neural translation system reported to beat a phrase-based baseline on a
large-scale task (WMT'14 English to French).

## Purpose and applications

Mapping a sequence to another sequence of a different length with a complicated, non-monotonic
alignment (translation, question answering, speech recognition) does not fit a plain RNN, which
needs the alignment ahead of time. A recurrent encoder followed by a recurrent decoder (Cho et al.
2014) avoids the alignment but is hard to train because of the long-term dependencies between source
and target. This paper showed that two *deep* LSTMs learn the task directly: the encoder compresses
the sentence into a vector `v`, the decoder models `p(y_t | v, y_<t)`, and both are trained on the
log probability of the correct translation. It was applied to WMT'14 English to French, for direct
translation and for rescoring the 1000-best lists of a phrase-based system. The encoder-decoder
shape stayed in the translation models that followed ([GNMT](gnmt.md),
[Transformer](transformer.md)), with attention instead of the single vector.

## Key innovations

- **A fixed-size sentence representation that is trained end to end**: the final hidden and cell
  states of the four encoder layers, 8000 numbers per sentence, are the only channel to the decoder;
  nothing is aligned by hand (paper §2, §3.4).
- **Reversing the source sentence**: reading `c, b, a` for `a, b, c` introduces many short-term
  dependencies between source and target, which cut the test perplexity from 5.8 to 4.7 and raised
  BLEU from 25.9 to 30.6 (paper §3.3). The paper calls this one of its key technical contributions.
- **A deep LSTM trained at this scale**: four layers, each additional one lowering the perplexity by
  nearly 10%, with plain SGD, a bound on the gradient norm and batches of sentences of similar
  length (paper §3.4).

## Architecture

The source sentence is reversed, embedded (1000 dimensions) and read by four stacked LSTM layers of
1000 cells. The final hidden state `h` and cell state `c` of every layer form the representation `v`
of the sentence. The decoder is another four-layer LSTM of the same width; each of its layers starts
from the states of the encoder layer at the same depth, and its input is the embedding of `<EOS>`
followed by the words produced so far, so it never sees the source except through `v`. A linear
layer and a softmax over the 80,000 target words give `p(y_t | v, y_<t)` at every position; `<EOS>`
is a word of the vocabulary and ends a sentence, which makes the output length free. Decoding is a
left-to-right beam search: every step extends the `B` partial translations by all words and keeps
the `B` most likely ones, and a translation that ends with `<EOS>` leaves the beam. Reference
variant: WMT'14 English to French, source vocabulary 160,000, target vocabulary 80,000.

| Stage | Operation | Output shape |
|---|---|---|
| Input | source word ids, read in reverse; `<EOS>` and the target words so far | `[N, T]`, `[N, S]` |
| Embedding | one 1000-dimensional vector per word, separate matrices per language | `[N, T, 1000]` |
| Encoder | four LSTM layers of 1000 cells | `[N, T, 1000]` |
| Sentence vector | last hidden and cell states of all layers | 2 x `[4, N, 1000]` |
| Decoder | four LSTM layers starting from `v` | `[N, S, 1000]` |
| Output | fully connected layer over the target vocabulary, softmax | `[N, S, 80000]` |
| Translation | beam search with 12 hypotheses | `[N, max_len]` |

## Features

- Input is a sequence of words from a fixed vocabulary; out-of-vocabulary words map to `UNK`, and
  both languages have their own embedding matrix and vocabulary.
- The output length is independent of the input length: `<EOS>` is predicted like any other word.
- Inference is one LSTM step per produced word and hypothesis; a beam of 1 already works, and a beam
  of 2 gives most of the benefit.
- 384M parameters: 240M of the two embeddings, 80M of the output layer, 64M of the eight LSTM
  layers. The authors released neither code nor weights; TensorFlow `nmt` and OpenNMT implement the
  model.

## Compute and data

- **Training data:** a 12M-sentence subset of WMT'14 English to French, 348M French and 304M English
  words, with the 160,000/80,000 most frequent words as vocabularies (paper §3.1).
- **Training cost:** about ten days for 7.5 epochs on 8 GPUs (one per layer and four for the shards
  of the softmax), 6,300 words per second at batch 128; 1,700 words per second on a single GPU
  (paper §3.5).
- **Results:** BLEU on the WMT'14 English to French test set (`ntst14`, tokenized, cased): 30.59 for
  a single LSTM with beam 12 (26.17 without reversing the source), 33.00 for an ensemble of five
  with beam 1, 34.81 with beam 12, against 33.30 for the phrase-based baseline; rescoring the
  baseline's 1000-best list with the ensemble reaches 36.5 (paper Tables 1 and 2).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| GRU encoder-decoder | 2014 | GRU cells, and the context vector fed to every decoder step instead of only the initial state | [gru](gru.md) |
| Attention NMT (RNNsearch) | 2014 | An attention distribution over the encoder states replaces the single vector `v` | [bahdanau-attention](bahdanau-attention.md) |
| GNMT | 2016 | Eight layers with residual connections, attention, wordpieces and reinforcement learning | [gnmt](gnmt.md) |
| ConvS2S | 2017 | Convolutional encoder and decoder with attention; no recurrence | [convs2s](convs2s.md) |
| Transformer | 2017 | Self-attention encoder and decoder; sequence order from positions, all steps in parallel | [transformer](transformer.md) |
| Rescoring with an LSTM | 2014 | The same model reranks the 1000-best list of a phrase-based system; its score is averaged with the system's | — |

## Lineage

- **Predecessors:** [LSTM](lstm.md) (the cell and the deep stack), the encoder-decoder of Cho et al.
  (2014) with [GRU](gru.md) cells, and the convolutional sentence encoder of Kalchbrenner and
  Blunsom (2013), the first to map a whole sentence to a vector for translation.
- **Successors:** attention-based translation ([bahdanau-attention](bahdanau-attention.md),
  [GNMT](gnmt.md), [ConvS2S](convs2s.md)) and the [Transformer](transformer.md); the encoder-decoder
  training objective survives in pre-trained models ([T5](t5.md), [BART](bart.md)) and in speech
  recognition ([Whisper](whisper.md)).

## Strengths and weaknesses

### Strengths

- No feature engineering, no phrase tables, no alignment: one differentiable model trained on the
  log probability of the correct translation.
- The sentence vector is sensitive to word order and fairly invariant to active and passive voice
  (the paper's projections of the LSTM states, Figure 2).
- Simple: four LSTM layers per side, two embeddings, one softmax, plain SGD; quality does not drop
  for sentences below 35 words (Figure 3).

### Weaknesses

- The whole source sentence must fit into 8000 numbers whatever its length;
  [attention](bahdanau-attention.md) removed this bottleneck.
- Strictly sequential: neither training nor inference parallelizes over the positions of a sentence.
- The 160,000 and 80,000 word vocabularies hold 320M of the 384M parameters, and words outside them
  become `UNK`; subword units arrived later.
- A single model stays below the phrase-based baseline (30.59 against 33.30 BLEU); 34.81 needs an
  ensemble of five, and no code or weights were released.

## SiNND

```sinnd
import std.nn

layer LSTMStack(x: [N, T, I], h0: [K, N, hidden], c0: [K, N, hidden]; hidden: int)
    -> (y: [N, T, hidden], h: [K, N, hidden], c: [K, N, hidden]) {
    """`K` LSTM layers; the hidden and cell states of all layers are 2K vectors per sentence."""
    (hs, cs) = for k in 0:K {
        (x, hk, ck) = LSTM(x, h0[k], c0[k]; hidden)
        yield (hk, ck)
    }
    y = x
    h = Stack(hs...)
    c = Stack(cs...)
}

layer Encoder(@dtype(:int64) source: [N, T]; vocab: int, dim: int, layers: int)
    -> (h: [layers, N, dim], c: [layers, N, dim]) {
    """Reads the words of the source sentence in reverse order (paper §3.3)."""
    reversed = Gather(source, T - 1 - arange(T); axis=1)
    empty = zeros([layers, N, dim])
    (_, h, c) = LSTMStack(Embedding(reversed; num=vocab, dim), empty, empty; hidden=dim)
}

layer Decoder(@dtype(:int64) words: [N, S], h: [K, N, D], c: [K, N, D]; vocab: int)
    -> (logits: [N, S, vocab], h: [K, N, D], c: [K, N, D]) {
    """An LSTM language model that starts from the states of the encoder."""
    (y, h, c) = LSTMStack(Embedding(words; num=vocab, dim=D), h, c; hidden=D)
    logits = Linear(y, out=vocab)
}

model SequenceToSequence(@dtype(:int64) source: [N, T], @dtype(:int64) words: [N, S];
                         source_vocab: int = 160000, target_vocab: int = 80000,
                         dim: int = 1000, layers: int = 4) -> (prob: [N, S, target_vocab]) {
    """
    The WMT'14 English to French model: `words` is <EOS> followed by the translation, and
    `prob[:, t]` is the distribution of the word after `words[:, t]` (Eq. 1).
    """
    (h, c) = Encoder(source; vocab=source_vocab, dim, layers)
    (logits, _, _) = Decoder(words, h, c; vocab=target_vocab)
    prob = Softmax(logits)
}

layer BeamStep(log_probs: [M, V], scores: [N, B])
    -> (scores: [N, B], parent: [M], word: [N, B]) {
    """
    Extends the `B` partial translations of each of the `N` sentences by all `V` words and keeps
    the `B` most likely ones; `parent` is the row of `log_probs` an extended translation came from.
    """
    total = Unsqueeze(scores, axis=2) .+ Rearrange(log_probs, [(N, B), V], [N, B, V])
    (scores, index) = TopK(Rearrange(total, [N, B, V], [N, (B, V)]), k=B)
    parent = Reshape(FloorDiv(index, V) .+ Unsqueeze(arange(N) * B, axis=1), [M])
    word = Mod(index, V)
}

model SequenceToSequenceTranslate(@dtype(:int64) source: [N, T]; source_vocab: int = 160000,
                                  target_vocab: int = 80000, dim: int = 1000, layers: int = 4,
                                  beam: int = 12, max_len: int = 100, eos: int = 0)
    -> (translation: [N, max_len], log_prob: [N]) {
    """
    Left-to-right beam search (paper §3.2): every step extends the `beam` best partial
    translations by all words; one that ends with <EOS> leaves the beam and competes for the best
    complete translation. Unused places of `translation` hold <EOS>.
    """
    let decoder = Decoder(; vocab=target_vocab)
    (h, c) = Encoder(source; vocab=source_vocab, dim, layers)
    sentence = FloorDiv(arange(N * beam), beam)
    h = Gather(h, sentence; axis=1)
    c = Gather(c, sentence; axis=1)
    start = arange(eos + 1, start=eos)
    words = Expand(start, [N * beam, 1])
    partial = Expand(start, [N * beam, max_len])
    translation = Expand(start, [N, max_len])
    log_prob = full([N], -inf)
    # the hypotheses are equal at the start: only one of them may be extended
    scores = Expand(Where(Unsqueeze(arange(beam), axis=0) .== 0, 0.0, -inf), [N, beam])
    step = arange(1)
    # log probabilities only fall: no partial translation can overtake a better complete one
    while Any(Max(scores, axes=(1,)) .> log_prob), max=max_len {
        (logits, h, c) = decoder(words, h, c)
        (scores, parent, word) = BeamStep(LogSoftmax(logits[:, 0]), scores)
        words = Reshape(word, [N * beam, 1])
        h = Gather(h, parent; axis=1)
        c = Gather(c, parent; axis=1)
        partial = Where(Unsqueeze(arange(max_len), axis=0) .== step, words, Gather(partial, parent))
        # the best of the translations completed in this step against the best so far
        (best, at) = TopK(Where(word .== eos, scores, -inf), k=1)
        candidate = Gather(partial, arange(N) * beam + at[:, 0])
        better = best .> Unsqueeze(log_prob, axis=1)
        translation = Where(better, candidate, translation)
        log_prob = max(log_prob, best[:, 0])
        scores = Where(word .== eos, -inf, scores)
        step = step + 1
    }
}
```

- **Fidelity:** faithful: the English to French model with 384,144,000 parameters (240M embeddings,
  80,080,000 output layer, 64,064,000 LSTM layers; the paper's 384M) and its beam search. The paper
  cites the LSTM of Graves (2013), which has peephole weights from the cell to the gates; the block
  uses the form without them that the same authors write down in "Recurrent Neural Network
  Regularization" (they would add 24,000 weights). The source is read without an end symbol, as in
  Figure 1. The search stops as soon as no partial translation can become better than the best
  complete one, or after `max_len` words, which the paper does not state. Left out: the ensemble of
  five models, `UNK` handling and the training.
- **Std ops:** `LSTM`, `Stack`, `Gather`, `arange`, `zeros`, `Embedding`, `Linear`, `Softmax`,
  `Unsqueeze`, `Rearrange`, `TopK`, `Reshape`, `FloorDiv`, `Mod`, `Expand`, `full`, `Where`, `Any`,
  `Max`, `LogSoftmax`, `max`.
- **Local layers:** `LSTMStack`, `Encoder`, `Decoder`, `BeamStep`.
- **ONNX:** both models export with `sinnd-onnx` (254 and 171 nodes; the search is a `Loop`). No
  weights are released; at 24 cells and vocabularies of 40 and 23 words with random weights, the
  probabilities agree with an own PyTorch version of the paper's equations within 2e-7 for source
  lengths 1 to 12, and the search returns the same translations as a list-based beam search for
  beams 1, 2 and 5 (72 sentences, scores within 3e-6). The source is reversed with `T - 1 -
  arange(T)`, since onnxruntime 1.32 turns `Gather` with a descending `Range` into an empty `Slice`.

## References

- **Paper:** Ilya Sutskever, Oriol Vinyals, Quoc V. Le, "Sequence to Sequence Learning with Neural
  Networks", NIPS 2014. <https://arxiv.org/abs/1409.3215>
- **Code:** none released; the paper mentions an own C++ implementation.
- **Reference implementation:** TensorFlow `nmt` <https://github.com/tensorflow/nmt>; OpenNMT,
  PyTorch <https://github.com/OpenNMT/OpenNMT-py>
- **Further reading:** Kyunghyun Cho et al., "Learning Phrase Representations using RNN
  Encoder-Decoder for Statistical Machine Translation", EMNLP 2014
  <https://arxiv.org/abs/1406.1078>; Wojciech Zaremba, Ilya Sutskever, Oriol Vinyals, "Recurrent
  Neural Network Regularization", 2014 <https://arxiv.org/abs/1409.2329>; Alex Graves, "Generating
  Sequences With Recurrent Neural Networks", 2013 <https://arxiv.org/abs/1308.0850>
