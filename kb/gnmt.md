---
name: GNMT
aliases: [Google NMT, Google's Neural Machine Translation System]
authors: [Yonghui Wu, Mike Schuster, Zhifeng Chen, Quoc V. Le, Mohammad Norouzi, et al.]
organization: [Google]
published: 2016-09-26
field: language
fields: [sequence]
tags: [nmt, lstm, attention, sequence-to-sequence, encoder-decoder, wordpiece, residual]
parameters:
  GNMT 8 layers (tensorflow/nmt, WMT'16 En-De): 294.8M
license: Apache-2.0 (tensorflow/nmt)
sinnd: faithful
---

# GNMT

Google's production neural machine translation system: eight residual LSTM layers for the encoder
and the decoder, a bidirectional bottom encoder layer, a wordpiece vocabulary for rare words, and an
additive attention that is computed once from the bottom decoder layer and shared by all layers. In
human side-by-side evaluations it reduced translation errors by 60% on average compared to Google's
phrase-based production system.

## Purpose and applications

Neural machine translation had come close to phrase-based systems on research benchmarks, but
production translation needed more: handling of rare words, trainable deep recurrent networks,
inference that is fast enough for a service, and decoding that neither favors short sentences nor
skips source words. GNMT combined sub-word units, residual LSTM stacks, quantized inference and a
refined beam search into one system and was built for Google Translate (paper Abstract, §1, §8.7).
Google later released an implementation with trained models for research (`tensorflow/nmt`). The
[Transformer](transformer.md) replaced the recurrence from 2017 on.

## Key innovations

- **Residual connections in deep LSTM stacks**: the output of each layer from the third layer up is
  added to its input, `x_t^i = m_t^i + x_t^{i-1}` (Eq. 6, §3.1). Plain stacks work well up to 4
  layers, barely with 6 and very poorly beyond 8.
- **One bidirectional layer**: only the bottom encoder layer runs in both directions; every other
  layer can start before the layer below has finished, so each runs on its own GPU (§3.2, §3.3).
- **One attention for the whole decoder**: the bottom decoder layer is aligned with the top encoder
  layer, and the resulting context goes to all decoder layers of the next step (Figure 1), so the
  upper layers do not hold up the lower ones.
- **Wordpiece model for translation**: a data-driven segmentation into 8K to 32K units shared by
  both languages (§4.1), so rare words are composed and names can be copied; 32K was the best
  variant.
- **Quantizable training**: during training the LSTM accumulators are clipped to `[-δ, δ]` (δ falls
  from 8 to 1) and the logits to `[-25, 25]`, so that inference with 8-bit weights and 16-bit
  accumulators loses no BLEU (§6, Table 1).
- **Beam search with length normalization and coverage penalty**: the log probability is divided by
  `((5 + |Y|) / 6)^α`, and a penalty is added for source words that got little attention (§7, Eq.
  14).

## Architecture

The source sentence is segmented into sub-word units and embedded. The bottom encoder layer is a
bidirectional LSTM; its forward and backward outputs are concatenated and fed through seven forward
LSTM layers of 1024 cells, each residual from the third layer up. The top output is the memory of
the attention.

The decoder has eight LSTM layers of 1024 cells. The bottom layer reads the embedding of the
previous unit and the last context vector; its output scores the encoder outputs in a feed-forward
network with one hidden layer of 1024 nodes, a softmax over the source positions gives the weights,
and the weighted sum is the next context vector. The layers above read the output of the layer below
together with the context, and the layers from the third up add their input (without the context) to
their output. Every decoder layer starts from the last state of the encoder layer at the same depth
(of the backward direction at the bottom), and a linear layer and a softmax over the vocabulary give
the next unit.

The paper leaves the embedding size and the initial states open. The reference variant is therefore
the 8-layer model that Google released with `tensorflow/nmt`: 1024-dimensional embeddings, a
vocabulary of 36,548 byte-pair units, an attention whose vector `v` is normalized and scaled (with a
bias inside the `tanh`), and upper layers that read the context of the current step at once
(`gnmt_v2`) instead of the previous one as in the paper.

| Stage | Operation | Output shape |
|---|---|---|
| Input | source unit ids; `<s>` and the target units so far | `[N, T]`, `[N, S]` |
| Embedding | 1024-dimensional vectors, one matrix per language | `[N, T, 1024]`, `[N, S, 1024]` |
| Encoder bottom | bidirectional LSTM of 1024 cells per direction, concatenated | `[N, T, 2048]` |
| Encoder stack | seven forward LSTM layers, residual from the third layer | `[N, T, 1024]` |
| Decoder bottom | LSTM over the unit and the last context | `[N, 1024]` per unit |
| Attention | `v · tanh(W₁ y + W₂ x_t + b)`, softmax over `t`, weighted sum | `[N, T]`, `[N, 1024]` |
| Decoder stack | seven LSTM layers over the layer below and the context, residual | `[N, 1024]` per unit |
| Output | linear layer and softmax over the vocabulary | `[N, S, 36548]` |
| Translation | beam search with 10 hypotheses | `[N, 2T]` |

## Features

- Sub-word units for source and target, so any word can be read and written: 32,000 wordpieces
  shared by both languages in the paper, 36,548 byte-pair units in the released model.
- 8 encoder layers (one of them bidirectional) and 8 decoder layers of 1024 LSTM cells.
- Input is the complete source sentence, so the encoder cannot stream; the decoder is sequential
  over the target. The attention weights are available as an alignment.
- The paper keeps 8 to 12 hypotheses and prunes those more than 3.0 below the best; the released
  configuration uses a beam of 10 without pruning.
- Quantized inference on the TPU with the same BLEU as on the CPU (31.21 against 31.20) and 3.4
  times its speed (Table 1).
- The models of the paper were not released; `tensorflow/nmt` has trained models with this
  architecture for English to German (4 and 8 layers) and German to English (4 layers).

## Compute and data

- **Training data:** WMT'14 English to French, 36M sentence pairs, and English to German, 5M pairs;
  newstest2012 and 2013 for development, newstest2014 as the test set (§8.1). Google's production
  corpora are two to three orders of magnitude larger.
- **Training cost:** 12 asynchronous replicas on 96 NVIDIA K80 GPUs, about 6 days for English to
  French: Adam (learning rate 2e-4) for 60k steps, then SGD (0.5, halved every 200k steps after
  1.2M), batches of 128 pairs, gradient norm of at most 5, dropout 0.2 (0.3 for German). The
  refinement by reinforcement learning takes another 400k steps in about 3 days (§8.3).
- **Results:** WMT'14 En-Fr BLEU 38.95 for WPM-32K (average of 8 models, the best 39.37), 39.92
  after the refinement and 41.16 for an ensemble of 8 refined models; En-De 24.67, 24.60 and 26.30
  (Tables 4 to 8). Decoding on a CPU takes 0.21 s per sentence (Table 4). The released 8-layer model
  reaches 24.4 on newstest2014 and 27.6 on newstest2015 (En-De).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| WPM-8K, WPM-16K | 2016 | Smaller wordpiece vocabularies; 38.27 and 37.60 BLEU | — |
| Word, character, mixed word/character models | 2016 | Vocabularies of 212K source and 80K target words with copied unknown words, pure characters, or characters for unknown words; 37.90, 38.01 and 38.39 BLEU | — |
| `gnmt` of tensorflow/nmt | 2017 | All decoder layers read the context of the previous step, as in the paper's Figure 1 | — |
| `gnmt_v2` of tensorflow/nmt | 2017 | The upper decoder layers read the context of the current step; 4 or 8 layers | — |
| RNNsearch | 2014 | One bidirectional and one decoder layer of gated units, additive attention | [Bahdanau attention](bahdanau-attention.md) |
| ConvS2S | 2017 | Convolutional encoder and decoder with attention in every layer, no recurrence | [ConvS2S](convs2s.md) |
| Transformer | 2017 | Self-attention replaces recurrence in both encoder and decoder | [Transformer](transformer.md) |

## Lineage

- **Predecessors:** [sequence to sequence](seq2seq.md) learning with deep [LSTM](lstm.md) networks,
  the additive attention of [Bahdanau attention](bahdanau-attention.md), [residual](resnet.md)
  connections, and the wordpiece model of Schuster and Nakajima (2012), made for Japanese and Korean
  voice search.
- **Successors:** [ConvS2S](convs2s.md) and the [Transformer](transformer.md) took over its place in
  translation; wordpieces became the vocabulary of [BERT](bert.md).

## Strengths and weaknesses

### Strengths

- Handles rare words: sub-word units replace the unknown-word token and its post-processing.
- Eight layers train stably, and the layers of the encoder and of the decoder run on different GPUs
  at the same time.
- The search penalizes skipped source words: normalization and coverage raise the BLEU of the
  development set from 30.3 to 31.4 (Table 2).

### Weaknesses

- Encoder and decoder are sequential over the words; a model needs 96 GPUs for six days, and
  [ConvS2S](convs2s.md) and the [Transformer](transformer.md) dropped the recurrence within a year.
- One alignment per target unit, computed from the bottom decoder layer; the upper layers cannot
  look elsewhere.
- The refinement by reinforcement learning raises BLEU by about one point on English to French but
  not the human ratings (Table 9), and lowers BLEU slightly on English to German.

## SiNND

```sinnd
import std.nn

layer Encoder(@dtype(:int64) source: [N, T]; vocab: int, hidden: int, layers: int)
    -> (memory: [N, T, hidden], h: [layers, N, hidden], c: [layers, N, hidden]) {
    """
    One bidirectional LSTM layer and `layers - 1` forward ones, residual from the third layer up
    (paper §3.1, §3.2). `h` and `c` are the last states; of the bottom layer the backward ones.
    """
    words = Embedding(source; num=vocab, dim=hidden)
    (both, h_both, c_both) = LSTM(words; hidden, direction=:bidirectional)
    (y, h1, c1) = LSTM(both; hidden)
    (hs, cs) = for k in 2:layers {
        (out, hk, ck) = LSTM(y; hidden)
        y = y + out
        yield (hk, ck)
    }
    memory = y
    h = Stack(h_both[:, hidden:end], h1, hs...)
    c = Stack(c_both[:, hidden:end], c1, cs...)
}

layer Attention(query: [N, H], memory: [N, T, C], keys: [N, T, A]; normalized: bool)
    -> (context: [N, C], weights: [N, T]) {
    """Additive attention (Eq. 4); `normalized` scales the unit vector of `v` and adds a bias."""
    param v: [A]
    hidden = keys .+ Unsqueeze(Linear(query, out=A, use_bias=false), axis=1)
    if normalized {
        param g: []
        param b: [A]
        weights = Softmax(tanh(hidden .+ b) * (g .* L2Normalize(v)))
    } else {
        weights = Softmax(tanh(hidden) * v)
    }
    context = Sum(Unsqueeze(weights, axis=-1) .* memory, axes=(1,))
}

layer DecoderStep(word: [N, D], context: [N, C], h: [K, N, H], c: [K, N, H], memory: [N, T, C],
                  keys: [N, T, A]; current: bool, normalized: bool)
    -> (y: [N, H], next: [N, C], weights: [N, T], h: [K, N, H], c: [K, N, H]) {
    """
    One word through `K` LSTM layers, residual from the third layer up. The bottom layer reads
    the word and the last context, and its output makes the next context, which the upper layers
    read one step later (paper, Figure 1) or at once (`current`).
    """
    (h0, c0) = LSTMCell(Concat(word, context; axis=1), h[0], c[0]; hidden=H)
    (next, weights) = Attention(h0, memory, keys; normalized)
    if current {
        context = next
    }
    y = h0
    (hs, cs) = for k in 1:K {
        (hk, ck) = LSTMCell(Concat(y, context; axis=1), h[k], c[k]; hidden=H)
        if k == 1 {
            y = hk
        } else {
            y = y + hk
        }
        yield (hk, ck)
    }
    h = Stack(h0, hs...)
    c = Stack(c0, cs...)
}

model GNMT(@dtype(:int64) source: [N, T], @dtype(:int64) target: [N, S]; vocab: int = 36548,
           hidden: int = 1024, layers: int = 8, current: bool = true, normalized: bool = true)
    -> (prob: [N, S, vocab], alignment: [N, S, T]) {
    """
    The released English to German model: `target` is <s> followed by the translation, and
    `prob[:, t]` is the distribution of the piece after `target[:, t]` (Eq. 2).
    """
    (memory, h, c) = Encoder(source; vocab, hidden, layers)
    keys = Linear(memory, out=hidden, use_bias=false)
    context = zeros([N, hidden])
    (ys, alignment) = scan word in Embedding(target; num=vocab, dim=hidden), axis=1 {
        (y, context, weights, h, c) = DecoderStep(word, context, h, c, memory, keys; current, normalized)
        yield (y, weights)
    }
    prob = Softmax(Linear(ys, out=vocab, use_bias=false))
}

model GNMTTranslate(@dtype(:int64) source: [N, T]; vocab: int = 36548, hidden: int = 1024,
                    layers: int = 8, current: bool = true, normalized: bool = true, beam: int = 10,
                    alpha: float = 1.0, beta: float = 0.0, bos: int = 1, eos: int = 2)
    -> (translation: [N, 2T], score: [N]) {
    """
    Beam search with length normalization and coverage penalty (Eq. 14): a finished translation
    stays in the beam and competes with the open ones, until all `beam` ones are finished or 2T
    pieces are written. `score` is `log P / ((5 + length) / 6)^alpha + beta * coverage`.
    """
    let decoder = DecoderStep(; current, normalized)
    let logits = Linear(; out=vocab, use_bias=false)
    let vectors = Embedding(; num=vocab, dim=hidden)
    (memory, h, c) = Encoder(source; vocab, hidden, layers)
    keys = Linear(memory, out=hidden, use_bias=false)
    sentence = FloorDiv(arange(N * beam), beam)
    memory = Gather(memory, sentence)
    keys = Gather(keys, sentence)
    h = Gather(h, sentence; axis=1)
    c = Gather(c, sentence; axis=1)
    context = zeros([N * beam, hidden])
    word = Expand(arange(bos + 1, start=bos), [N * beam])
    translations = Expand(arange(eos + 1, start=eos), [N * beam, 2T])
    # the hypotheses are equal at the start: all but the first count as finished and impossible
    finished = Expand(Unsqueeze(arange(beam), axis=0) .> 0, [N, beam])
    log_probs = Where(finished, -inf, 0.0)
    scores = log_probs
    lengths = zeros([N, beam])
    covered = zeros([N, beam, T])
    is_end = arange(vocab) .== eos
    step = arange(1)
    while !All(finished) .& (step[0] .< 2T) {
        (y, context, weights, h, c) = decoder(vectors(word), context, h, c, memory, keys)
        # a finished translation goes on with <eos> at no cost
        next = Rearrange(LogSoftmax(logits(y)), [(N, beam), V], [N, beam, V])
        total = Unsqueeze(log_probs, axis=2) .+ Where(Unsqueeze(finished, axis=2), Where(is_end, 0.0, -inf), next)
        growing = !Unsqueeze(finished, axis=2)
        length = Unsqueeze(lengths, axis=2) .+ Where(growing .& !is_end, 1.0, 0.0)
        ranked = total ./ ((5 + length) / 6).^alpha
        if beta > 0 {
            covered = covered + Where(growing, Rearrange(weights, [(N, beam), T], [N, beam, T]), 0.0)
            seen = Sum(log(min(Where(covered .== 0, 1.0, covered), 1.0)), axes=(2,), keepdims=true)
            ranked = ranked .+ beta * Where(growing, 0.0, seen)
        }
        (scores, index) = TopK(Rearrange(ranked, [N, B, V], [N, (B, V)]), k=beam)
        log_probs = GatherElements(Rearrange(total, [N, B, V], [N, (B, V)]), index; axis=1)
        parent = FloorDiv(index, vocab)
        finished = GatherElements(finished, parent; axis=1)
        lengths = GatherElements(lengths, parent; axis=1) + Where(finished, 0.0, 1.0)
        finished = finished .| (Mod(index, vocab) .== eos)
        word = Reshape(Mod(index, vocab), [N * beam])
        row = Reshape(parent .+ Unsqueeze(arange(N) * beam, axis=1), [N * beam])
        h = Gather(h, row; axis=1)
        c = Gather(c, row; axis=1)
        context = Gather(context, row)
        if beta > 0 {
            covered = Reshape(Gather(Reshape(covered, [N * beam, T]), row), [N, beam, T])
        }
        translations = Where(Unsqueeze(arange(2T), axis=0) .== step, Unsqueeze(word, axis=1),
                             Gather(translations, row))
        step = step + 1
    }
    translation = Gather(translations, arange(N) * beam)
    score = scores[:, 0]
}
```

- **Fidelity:** faithful: the 8-layer English to German model released with `tensorflow/nmt`
  (`wmt16_gnmt_8_layer`) and its beam search (beam 10, `alpha` = 1, no coverage penalty, at most 2T
  units). `current=false, normalized=false, vocab=32000` gives the attention of the paper,
  `alpha=0.2, beta=0.2` its search. As in TensorFlow, the end symbol counts for the length and the
  coverage penalty applies only from the step after a translation has ended. 294,868,993 parameters:
  the 294,799,361 of the checkpoint and a second bias vector in each of the 17 LSTM layers of std.
  The forget bias of 1 that TensorFlow adds is part of the bias here. Left out: the masks for
  sentences of different lengths, dropout, quantization, pruning, sub-word segmentation and
  training. The paper's Figure 1 feeds the source in reverse order, the released model does not.
- **Std ops:** `Embedding`, `LSTM`, `Stack`, `Unsqueeze`, `Linear`, `Softmax`, `tanh`,
  `L2Normalize`, `Sum`, `LSTMCell`, `Concat`, `zeros`, `FloorDiv`, `arange`, `Gather`, `Expand`,
  `Where`, `All`, `Rearrange`, `LogSoftmax`, `log`, `min`, `TopK`, `GatherElements`, `Mod`,
  `Reshape`.
- **Local layers:** `Encoder`, `Attention`, `DecoderStep`.
- **ONNX:** both models export with `sinnd-onnx` (225 and 276 nodes; the decoder is a `Scan`, the
  search a `Loop`). With the released weights the export finds the same translations as a PyTorch
  transcription of `tensorflow/nmt` for six sentences of newstest2014 (scores within 3e-5,
  probabilities within 3e-5). With random weights at a small size both agree within 3e-7 for the
  three attention variants, and the search returns the same translations for beams 1, 4 and 7 with
  and without both penalties (192 sentences).

## References

- **Paper:** Yonghui Wu, Mike Schuster, Zhifeng Chen, Quoc V. Le, Mohammad Norouzi, et al.,
  "Google's Neural Machine Translation System: Bridging the Gap between Human and Machine
  Translation", 2016. <https://arxiv.org/abs/1609.08144>
- **Code:** Google's implementation with trained models <https://github.com/tensorflow/nmt>
- **Reference implementation:** `nmt/gnmt_model.py` of the same repository, on the attention wrapper
  and the beam search of TensorFlow 1.x (`tf.contrib.seq2seq`)
