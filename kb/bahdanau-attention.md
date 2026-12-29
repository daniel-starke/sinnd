---
name: Bahdanau attention
aliases: [RNNsearch, Attention NMT, Additive attention]
authors: [Dzmitry Bahdanau, KyungHyun Cho, Yoshua Bengio]
organization: [Jacobs University Bremen, Université de Montréal]
published: 2014-09-01
venue: ICLR 2015
field: language
fields: [sequence]
tags: [attention, additive-attention, nmt, gru, bidirectional, encoder-decoder, sequence-to-sequence]
parameters:
  RNNsearch-50 (official code): 84.3M
license: BSD-3-Clause (code)
sinnd: faithful
---

# Bahdanau attention

Sequence-to-sequence translation in which the decoder does not read one fixed sentence vector but
searches the encoder states for the words it needs at every step: a soft alignment computed with an
additive attention model. It removed the fixed-size bottleneck of the 2014 encoder-decoder and
introduced attention to machine translation.

## Purpose and applications

Neural machine translation compressed a whole source sentence into the last state of a recurrent
encoder, and its quality dropped quickly with the sentence length. This paper lets the decoder
compute a weighted summary of *all* encoder states for each target word, so the information stays
distributed over the sentence and is retrieved where it is needed. Attention between decoder and
encoder became part of the translation systems of the next years ([GNMT](gnmt.md),
[ConvS2S](convs2s.md), the [Transformer](transformer.md)) and of sequence models for speech
([Listen, Attend and Spell](listen-attend-spell.md)); [pointer networks](pointer-network.md) use the
additive score itself as output.

## Key innovations

- **Soft alignment instead of a fixed vector**: the score of source word `j` for target word `i`,
  `e_ij = vᵃᵀ tanh(Wᵃ s_{i-1} + Uᵃ h_j)`, is normalized by a softmax over the source positions and
  weights the annotations `h_j` in a context vector `c_i` (paper §3.1, Eqs. 5 and 6). The weights
  are differentiable, so the alignment is learned together with the translation.
- **Bidirectional annotations**: the states of a forward and a backward recurrent network are
  concatenated per position, `h_j = [→h_j; ←h_j]`, so each annotation summarizes the words before
  *and* after it (paper §3.2, Eq. 7); the two directions share only the word embedding.
- **Length robustness**: BLEU shows no deterioration even for sentences of 50 and more words, where
  the plain encoder-decoder collapses (paper Figure 2), and the soft alignments agree well with
  intuition, including reordered words (paper Figure 3).

## Architecture

The source sentence with an end symbol is embedded with a 620-dimensional matrix shared by both
directions of a bidirectional recurrent encoder of 1000 gated hidden units per direction. The
forward and backward states are concatenated into one 2000-dimensional annotation per source word.
The decoder is a recurrent network of 1000 gated hidden units whose initial state is
`s_0 = tanh(W^s ←h_1)`, computed from the backward state of the first word. For every target word an
additive alignment model of width `n' = 1000` scores the annotations against the last state
`s_{i-1}`, a softmax gives the weights `α_ij`, and the weighted sum of the annotations is the
context `c_i`. A deep output computes `2l = 1000` values from `s_{i-1}`, the vector of the previous
word and the context, takes the maximum of each pair (maxout, `l = 500`), and a linear layer maps
them to a softmax over the vocabulary. The new state reads the word, the old state and the context.
Reference variant: RNNsearch-50, trained on sentences up to 50 words, `n = 1000`, `m = 620`,
`n' = 1000`, `l = 500`.

The official code differs from the equations of the paper's appendix in three places, and the block
follows the code: the state `s_i` reads the word `y_i` that was just produced (the paper writes
`y_{i-1}`), the word scores are factorized through 620 dimensions (the paper has one matrix `W_o`),
and the previous word adds nothing to the output of the first step, so there is no start symbol.

| Stage | Operation | Output shape |
|---|---|---|
| Input | source word ids with end symbol; target word ids | `[N, T]`, `[N, S]` |
| Embedding | 620-dimensional vectors, one matrix per language | `[N, T, 620]`, `[N, S, 620]` |
| Encoder | gated units, 1000 per direction | 2 x `[N, T, 1000]` |
| Annotations | concatenate forward and backward states | `[N, T, 2000]` |
| Decoder start | `s_0 = tanh(W^s ←h_1)` | `[N, 1000]` |
| Alignment | `vᵃᵀ tanh(Wᵃ s_{i-1} + Uᵃ h_j)`, softmax over `j` | `[N, T]` per word |
| Context | weighted sum of the annotations | `[N, 2000]` per word |
| Deep output | maxout over 500 pairs, linear to the vocabulary, softmax | `[N, 30001]` per word |
| Decoder | gated units over word, state and context | `[N, 1000]` per word |
| Translation | beam search | `[N, 3T]` |

## Features

- Input is a word sequence with a shortlist of the 30,000 most frequent words per language; words
  outside it become `[UNK]`, and there is no lowercasing or stemming (paper §4.1).
- The output length is free: the translation is generated word by word until the end symbol, with a
  beam search that the released code limits to three times the source length.
- The alignment weights are an output and show which source words a target word was made from.
- The encoder is bidirectional, so the model needs the whole source before it starts and cannot
  stream; the decoder is sequential over the target.
- 84.3M parameters: 37.2M in the two word embeddings, 18.9M in the output layer and 28.2M in the
  recurrent, attention and maxout layers. The code (GroundHog, Theano) is public, trained weights
  are not.

## Compute and data

- **Training data:** the WMT'14 English-French parallel corpora (Europarl, news commentary, UN and
  two crawled corpora, 850M words), reduced to 348M words with the data selection of Axelrod et al.
  (2011); news-test-2012 and 2013 form the development set, news-test-2014 (3003 sentences) the test
  set (paper §4.1).
- **Training cost:** Adadelta (`ε = 1e-6`, `ρ = 0.95`) with 80 sentences per update and a gradient
  norm of at most 1; about five days per model, for RNNsearch-50 2.88 × 10⁵ updates in 111 hours on
  one Quadro K-6000 (2.2 epochs), for RNNsearch-50⋆ 6.67 × 10⁵ updates in 252 hours (paper §4.2,
  Appendix B, Table 2).
- **Results:** BLEU 26.75 on all of WMT'14 En-Fr and 34.16 on the sentences without unknown words,
  against 17.82 / 26.71 for the plain encoder-decoder RNNencdec-50 and 33.30 / 35.63 for the
  phrase-based Moses baseline; trained longer, RNNsearch-50⋆ reaches 28.45 / 36.15 (paper Table 1).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| RNNsearch-30 | 2014 | Same model trained on sentences up to 30 words; BLEU 21.50 | — |
| RNNsearch-50⋆ | 2014 | Trained until the development score stopped improving (6.67 × 10⁵ updates); BLEU 28.45 | — |
| Luong attention | 2015 | Multiplicative and dot-product scores, global, local and input-feeding attention variants | — |
| Pointer network | 2015 | Attention weights used directly as the output distribution over input positions | [Pointer Network](pointer-network.md) |
| GNMT | 2016 | Eight-layer residual LSTM encoder and decoder, wordpieces and reinforcement learning | [GNMT](gnmt.md) |
| ConvS2S | 2017 | Convolutional encoder and decoder with attention, no recurrence | [ConvS2S](convs2s.md) |
| Transformer | 2017 | Multi-head self-attention replaces recurrence in both encoder and decoder | [Transformer](transformer.md) |

## Lineage

- **Predecessors:** the encoder-decoder of Cho et al. (2014) with [GRU](gru.md) cells and the
  [sequence to sequence](seq2seq.md) model, the bidirectional RNN of Schuster and Paliwal (1997),
  and the monotonic soft alignment of Graves (2013) for handwriting synthesis.
- **Successors:** [GNMT](gnmt.md) and [ConvS2S](convs2s.md), [pointer networks](pointer-network.md)
  with the additive score, and the [Transformer](transformer.md) with scaled dot-product attention.

## Strengths and weaknesses

### Strengths

- Removes the fixed-length bottleneck: BLEU 26.75 against 17.82 of the encoder-decoder trained on
  the same sentences, and no drop on long ones.
- On sentences without unknown words RNNsearch-50⋆ (36.15) is on a par with the phrase-based Moses
  (35.63), which uses an additional monolingual corpus.
- The alignment can be inspected; it is learned without supervision.

### Weaknesses

- The recurrence over source and target keeps training and inference sequential; the
  [Transformer](transformer.md) removed it in 2017.
- Every target word is scored against every source position, `Tx × Ty` evaluations of the alignment
  model per sentence.
- The word vocabulary is small: with unknown words in the text, BLEU (28.45) stays below Moses
  (33.30), and the embeddings and the output layer still hold two thirds of the parameters.

## SiNND

```sinnd
import std.nn

layer WordVectors(@dtype(:int64) words: [S...]; vocab: int, dim: int) -> (vectors: [S..., dim]) {
    """The vectors `E y` of one language."""
    param bias: [dim]
    vectors = Embedding(words; num=vocab, dim) .+ bias
}

layer GatedUnit(word: [N, D], s: [N, H], context: [N, C] = nothing) -> (next: [N, H]) {
    """
    Gated hidden unit (paper §A.1.1): `z` is the share of the new state (std `GRU`: of the old
    one), and `r` acts on the state before the matrix product. The encoder has no context.
    """
    z = Linear(word, out=H, use_bias=false) + Linear(s, out=H, use_bias=false)
    r = Linear(word, out=H, use_bias=false) + Linear(s, out=H, use_bias=false)
    if !isnothing(context) {
        z = z + Linear(context, out=H, use_bias=false)
        r = r + Linear(context, out=H, use_bias=false)
    }
    proposal = Linear(word, out=H) + Linear(sigmoid(r) .* s, out=H, use_bias=false)
    if !isnothing(context) {
        proposal = proposal + Linear(context, out=H, use_bias=false)
    }
    z = sigmoid(z)
    next = z .* tanh(proposal) + (1 - z) .* s
}

layer Encoder(@dtype(:int64) source: [N, T]; vocab: int, dim: int, hidden: int)
    -> (annotations: [N, T, 2hidden], s0: [N, hidden]) {
    """
    Bidirectional encoder (paper §3.2): the annotation of a word joins the states of both
    directions; the decoder starts from the backward state of the first word.
    """
    words = WordVectors(source; vocab, dim)
    ahead = zeros([N, hidden])
    forward = scan word in words, axis=1 {
        ahead = GatedUnit(word, ahead)
        yield ahead
    }
    back = zeros([N, hidden])
    backward = scan word in words, axis=1, reverse=true {
        back = GatedUnit(word, back)
        yield back
    }
    annotations = Concat(forward, backward; axis=-1)
    s0 = tanh(Linear(backward[:, 0], out=hidden))
}

layer Attention(s: [N, H], annotations: [N, T, C], keys: [N, T, A])
    -> (context: [N, C], weights: [N, T]) {
    """Additive attention: `weights` is the soft alignment to the source words (Eqs. 5, 6)."""
    query = Linear(s, out=A, use_bias=false)
    energy = Linear(tanh(keys .+ Unsqueeze(query, axis=1)), out=1, use_bias=false)
    weights = Softmax(energy[:, :, 0])
    context = Sum(Unsqueeze(weights, axis=-1) .* annotations, axes=(1,))
}

layer DeepOutput(s: [N, H], word: [N, D], context: [N, C]; vocab: int, maxout: int)
    -> (log_probs: [N, vocab]) {
    """Maxout over pairs, then the word scores through a `D`-dimensional factorization."""
    pairs = Linear(s, out=2maxout) + Linear(word, out=2maxout, use_bias=false) + Linear(context, out=2maxout, use_bias=false)
    t = Max(Reshape(pairs, [N, maxout, 2]), axes=(2,))
    log_probs = LogSoftmax(Linear(Linear(t, out=D, use_bias=false), out=vocab))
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

model BahdanauAttention(@dtype(:int64) source: [N, T], @dtype(:int64) target: [N, S];
                        source_vocab: int = 30001, target_vocab: int = 30001, dim: int = 620,
                        hidden: int = 1000, align: int = 1000, maxout: int = 500)
    -> (prob: [N, S, target_vocab], alignment: [N, S, T]) {
    """
    RNNsearch-50: `prob[:, t]` is the distribution of the word `target[:, t]` given the words
    before it and the source sentence, `alignment[:, t]` the source words it looks at.
    """
    (annotations, s) = Encoder(source; vocab=source_vocab, dim, hidden)
    keys = Linear(annotations, out=align, use_bias=false)
    previous = zeros([N, dim])                                          # no word before the first
    (log_probs, alignment) = scan word in WordVectors(target; vocab=target_vocab, dim), axis=1 {
        (context, weights) = Attention(s, annotations, keys)
        output = DeepOutput(s, previous, context; vocab=target_vocab, maxout)
        s = GatedUnit(word, s, context)
        previous = word
        yield (output, weights)
    }
    prob = exp(log_probs)
}

model BahdanauAttentionTranslate(@dtype(:int64) source: [N, T]; source_vocab: int = 30001,
                                 target_vocab: int = 30001, dim: int = 620, hidden: int = 1000,
                                 align: int = 1000, maxout: int = 500, beam: int = 10,
                                 eos: int = 30000, normalize: bool = false)
    -> (translation: [N, 3T], score: [N]) {
    """
    The released beam search: every finished translation leaves the beam and makes it one narrower,
    until `beam` translations are finished or 3T words are read. The first T / 2 words (T counts
    the end symbol of the source) cannot end the translation. `score` is the log probability of
    the best finished translation, divided by its length with `normalize`.
    """
    let vectors = WordVectors(; vocab=target_vocab, dim)
    (annotations, s) = Encoder(source; vocab=source_vocab, dim, hidden)
    keys = Linear(annotations, out=align, use_bias=false)
    sentence = FloorDiv(arange(N * beam), beam)
    annotations = Gather(annotations, sentence)
    keys = Gather(keys, sentence)
    s = Gather(s, sentence)
    previous = zeros([N * beam, dim])                                   # no word before the first
    start = arange(eos + 1, start=eos)
    partial = Expand(start, [N * beam, 3T])
    translation = Expand(start, [N, 3T])
    score = full([N], -inf)
    # the hypotheses are equal at the start: only one of them may be extended
    scores = Expand(Where(Unsqueeze(arange(beam), axis=0) .== 0, 0.0, -inf), [N, beam])
    width = Expand(arange(beam + 1, start=beam), [N, 1])                # hypotheses still open
    step = arange(1)
    while Any(width .> 0) .& (step[0] .< 3T) {
        (context, _) = Attention(s, annotations, keys)
        log_probs = DeepOutput(s, previous, context; vocab=target_vocab, maxout)
        early = (Unsqueeze(arange(target_vocab), axis=0) .== eos) .& (step .< T ÷ 2)
        (scores, parent, word) = BeamStep(Where(early, -inf, log_probs), scores)
        scores = Where(Unsqueeze(arange(beam), axis=0) .< width, scores, -inf)
        partial = Where(Unsqueeze(arange(3T), axis=0) .== step, Reshape(word, [N * beam, 1]),
                        Gather(partial, parent))
        previous = vectors(Reshape(word, [N * beam]))
        s = GatedUnit(previous, Gather(s, parent), Gather(context, parent))
        # the best of the translations finished in this step against the best so far
        ended = (word .== eos) .& (scores .> -inf)
        (best, at) = TopK(Where(ended, scores, -inf), k=1)
        if normalize {
            best = best ./ (step + 1)
        }
        candidate = Gather(partial, arange(N) * beam + at[:, 0])
        translation = Where(best .> Unsqueeze(score, axis=1), candidate, translation)
        score = max(score, best[:, 0])
        scores = Where(ended, -inf, scores)
        width = width - Sum(Where(ended, 1, 0), axes=(1,), keepdims=true)
        step = step + 1
    }
}
```

- **Fidelity:** faithful: RNNsearch-50 as in the configuration `prototype_search_state` of the
  official code, "used to train the RNNsearch-50 model from the paper", with 84,349,101 parameters:
  each vocabulary has 30,000 words and an end symbol, the word vectors have a bias, of the recurrent
  weights only the proposed state has one, and the alignment model has none. The paper's single
  output matrix would give 80.4M. `BahdanauAttentionTranslate` is the beam search of the released
  `sample.py` with the beam of 10 of its test script; the paper does not state its beam. Left out:
  the masks for sentences of different lengths, the repetition of the search with a wider beam when
  no translation ends, the option to forbid `[UNK]`, and the training.
- **Std ops:** `Embedding`, `Linear`, `sigmoid`, `tanh`, `zeros`, `Concat`, `Unsqueeze`, `Softmax`,
  `Sum`, `Max`, `Reshape`, `LogSoftmax`, `Rearrange`, `TopK`, `FloorDiv`, `arange`, `Mod`, `exp`,
  `Gather`, `Expand`, `full`, `Where`, `Any`, `max`.
- **Local layers:** `WordVectors`, `GatedUnit` (std `GRU` has the opposite update gate and applies
  the reset gate after the matrix product), `Encoder`, `Attention`, `DeepOutput`, `BeamStep`.
- **ONNX:** both models export with `sinnd-onnx` (26 and 69 nodes; the recurrences are `Scan`, the
  search is a `Loop`). No weights are released; at small sizes with random weights, probabilities
  and alignments agree with a NumPy transcription of the official Theano code within 2e-7 for
  sentences of 1 to 12 words, and the search finds the same translations as a transcription of its
  beam search for beams 1, 3 and 6, with and without length normalization (180 sentences, scores
  within 1e-6).

## References

- **Paper:** Dzmitry Bahdanau, Kyunghyun Cho, Yoshua Bengio, "Neural Machine Translation by Jointly
  Learning to Align and Translate", ICLR 2015. <https://arxiv.org/abs/1409.0473>
- **Code:** GroundHog, `experiments/nmt`, Theano <https://github.com/lisa-groundhog/GroundHog>
- **Reference implementation:** TensorFlow `nmt` <https://github.com/tensorflow/nmt>
- **Further reading:** Minh-Thang Luong, Hieu Pham, Christopher D. Manning, "Effective Approaches to
  Attention-based Neural Machine Translation", EMNLP 2015 <https://arxiv.org/abs/1508.04025>;
  Kyunghyun Cho et al., "Learning Phrase Representations using RNN Encoder-Decoder for Statistical
  Machine Translation", EMNLP 2014 <https://arxiv.org/abs/1406.1078>
