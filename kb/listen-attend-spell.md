---
name: Listen, Attend and Spell
aliases: [LAS, Listen Attend and Spell]
authors: [William Chan, Navdeep Jaitly, Quoc V. Le, Oriol Vinyals]
organization: [Carnegie Mellon University, Google Brain]
published: 2015-08-05
venue: ICASSP 2016
field: speech
fields: [sequence, language]
tags: [rnn, lstm, bidirectional, pyramidal, encoder-decoder, attention, content-attention, sequence-to-sequence, speech-recognition, beam-search]
parameters:
  LAS (sizes of the paper, attention width 128): 13.0M
sinnd: simplified
---

# Listen, Attend and Spell

Listen, Attend and Spell (LAS) is an end-to-end speech recognizer that transcribes audio directly
into characters with an encoder-decoder RNN. A pyramidal bidirectional LSTM listener compresses the
acoustic frames into a shorter sequence, and an attention-based LSTM speller emits one character at
a time from that sequence. It was among the first attention-based models trained end to end from
audio to characters and, with a language model for rescoring, came within 2.3 points of the word
error rate of Google's best HMM system for voice search.

## Purpose and applications

Speech recognizers were built from separately trained acoustic, pronunciation and language models,
or from end-to-end CTC networks whose outputs are conditionally independent at every frame. LAS
trains one network from filter-bank features to characters with the chain rule
`P(y|x) = Π_i P(y_i | x, y_<i)` (§3, Eq. 1), so the model learns an implicit language model over
character sequences without phonemes, a pronunciation dictionary or an HMM. Rare and
out-of-vocabulary words are spelled from characters, and the same acoustics can yield several
spelling variants, such as “triple a” and “aaa”.

The paper evaluates on Google voice search: about three million training utterances (2,000 hours)
and a 22K-utterance test set of clean and corrupted speech. LAS with 10% sampling reached 14.1% WER
on clean and 16.5% on noisy speech, or 10.3% and 12.0% with language-model rescoring, against 8.0%
and 8.9% for Google's CLDNN-HMM system (§4, Table 1). Later versions of LAS surpassed the
conventional system (Chiu et al., 2017), and [Whisper](whisper.md) is an encoder-decoder with
attention, too.

## Key innovations

- **Pyramidal BLSTM listener** (§3.1, Eqs. 4-5): each pBLSTM layer concatenates the outputs of
  consecutive time steps of the layer below before feeding the next layer, so three pBLSTM layers on
  top of a bottom BLSTM reduce the time resolution by `2^3 = 8`. The shorter annotation sequence
  `h = (h_1, ..., h_U)` lowers the `O(U S)` cost of attention and gives the speller a smaller set of
  higher-level acoustic features. Without the pyramid, the model converged slowly and was worse even
  after a month of training.
- **Content-based attention speller** (§3.2, Eqs. 6-11): at each character step the decoder state
  `s_i` queries the whole annotation sequence with the dot product `e_i,u = <phi(s_i), psi(h_u)>` of
  two MLP projections. A softmax over `u` gives the attention weights `alpha_i,u`, and their
  weighted sum of `h_u` is the context vector `c_i`. The attention learns a sharp, generally
  monotonic alignment without location priors.
- **Character output without CTC independence** (§3.2, Eq. 8): the speller feeds the previous
  character `y_{i-1}` and context `c_{i-1}` into a two-layer LSTM and produces a distribution over
  the next character with a softmax MLP (`CharacterDistribution`). No frame-to-character alignment
  or blank symbol is needed, and the model can assign probability to different spellings of the same
  sound.

## Architecture

Reference variant: the paper's Google voice search LAS (§3.1-3.2, §4): 40-dimensional log-mel
filter-bank frames every 10 ms, a bottom BLSTM followed by 3 pBLSTM layers of 512 nodes (256 nodes
per direction), and a two-layer 512-node LSTM speller with content attention; the block uses 256
nodes per direction for the bottom BLSTM as well, an attention width of 128 and 43 character
classes. The paper does not state the bottom BLSTM width, the widths or activation of the attention
MLPs, the hidden width of `CharacterDistribution`, or whether the previous character is a one-hot
vector or an embedding; those choices are listed under *SiNND* below.

The listener maps the input sequence `x` of length `T` to annotations `h` of length `U = T / 8`:

| Stage | Operation | Output shape |
|---|---|---|
| Input | 40-dimensional log-mel filter-bank frames every 10 ms | `[N, T, 40]` |
| Bottom BLSTM | forward and backward LSTM, 256 nodes per direction, concatenated | `[N, T, 512]` |
| pBLSTM 1 | concatenate consecutive frames (`2 x 512 = 1024` features) and apply a 256-per-direction BLSTM | `[N, T/2, 512]` |
| pBLSTM 2 | same pairing and BLSTM | `[N, T/4, 512]` |
| pBLSTM 3 | same pairing and BLSTM | `[N, T/8, 512]` |
| Listener output | annotations `h_1 ... h_U` | `[N, U, 512]` |
| Speller input | one-hot previous character (43) concatenated with previous context (512) | `[N, 555]` per step |
| Speller LSTM | two stacked LSTM layers of 512 nodes; top state is `s_i` | `[N, 512]` per step |
| Content attention | `phi(s_i)` and `psi(h_u)`: linear 512 -> 128, ReLU; dot product, softmax over `U`, weighted sum of `h_u` | `alpha_i: [N, U]`, `c_i: [N, 512]` |
| Character distribution | `Linear([s_i; c_i])`: 1024 -> 43, bias, softmax | `[N, S, 43]` probabilities |

The speller implements Eqs. 6-11 for each output position `i`:
`s_i = RNN(s_{i-1}, y_{i-1}, c_{i-1})` with a two-layer LSTM, `c_i = AttentionContext(s_i, h)`,
`e_{i,u} = <phi(s_i), psi(h_u)>`, `alpha_{i,u} = softmax_u(e_{i,u})` and
`c_i = sum_u alpha_{i,u} h_u`. The character distribution is
`P(y_i | x, y_<i) = CharacterDistribution(s_i, c_i)`, an MLP with softmax outputs over characters
(Eq. 8). The context is computed from `s_i` and read together with `y_i` in the next step; the first
state and context are zero.

## Features

- **Input:** audio converted outside the graph to 40-dimensional log-mel filter-bank features
  computed every 10 ms. The block takes these features directly as `[N, T, 40]`; it has no waveform
  or spectrogram front end. Because three pyramid layers each halve the time axis, `T` must be a
  multiple of 8, giving `U = T / 8` annotations (80 ms per annotation at a 10 ms hop).
- **Output vocabulary:** lower-case English letters `a`-`z` (26), digits `0`-`9` (10), space, comma,
  period and apostrophe (4), and `<unk>` (1) form 41 character symbols; adding start-of-sentence
  `<sos>` and end-of-sentence `<eos>` gives 43 classes.
- **Decoding:** left to right with beam width 32; hypotheses that emit `<eos>` leave the beam. A
  dictionary can constrain the search (which had no effect on WER). Language-model rescoring of the
  top 32 beams uses a length-normalized score and weight `lambda = 0.008`, giving 10.3% / 12.0% WER
  on clean / noisy test data (Table 1).
- **Lengths and padding:** the block has no padding mask and treats every listener frame as valid;
  attention attends all `U = T / 8` annotations. Padded batches, sequence-length masking and
  bucketing of training utterances by frame length are outside the graph.
- **Streaming:** the bidirectional listener reads the complete utterance, and the speller needs the
  whole annotation sequence before decoding; LAS is not a streaming model. Decoding is
  autoregressive at the character level and recomputes attention over `U` annotations at each step.
- **Pre-trained code and weights:** no official code or checkpoint was released. Third-party
  reimplementations and checkpoints exist, but they change parts of the architecture: TIMIT phoneme
  LAS (`jjery2243542/Listen-Attend-and-Spell-Pytorch`, 36% PER) uses 3 pBLSTM layers without a
  separate bottom BLSTM, a single-layer speller and 39-dimensional MFCCs;
  `cosmoquester/speech-recognition` reports 9.35% dev-clean / 24.53% dev-other WER for its small
  LibriSpeech model; `jackaduma/LAS_Mandarin_PyTorch` provides a model for Mandarin.

## Compute and data

- **Training data:** about three million anonymized, hand-transcribed Google voice search utterances
  representing 2,000 hours of audio; about 10 hours of randomly selected utterances form the
  held-out validation set. A room simulator with noise and reverberation from YouTube and daily
  environmental recordings augmented the audio 20 times. The test set contains 22K utterances
  (approximately 16 hours), with a noisy version corrupted by the same strategy. Text is normalized
  to lower case; digits are kept and all other tokens are mapped to `<unk>`; every utterance is
  padded with `<sos>` and `<eos>`.
- **Training cost:** weights are initialized from `U(-0.1, 0.1)`. Training uses Asynchronous
  Stochastic Gradient Descent (ASGD) with learning rate 0.2 and geometric decay 0.98 per 3M
  utterances (one twentieth of an epoch), DistBelief with 32 replicas and minibatches of 32
  utterances each, and bucketed sequences grouped by frame length. The model trained with
  ground-truth previous characters until validation stopped improving, taking approximately two
  weeks; a second model samples previous characters from the model with probability 10% without a
  schedule.
- **Results:** Table 1 on Google voice search (beam width 32): CLDNN-HMM 8.0% clean / 8.9% noisy
  WER; LAS 16.2% / 19.0%; LAS + LM rescoring 12.6% / 14.7%; LAS + 10% sampling 14.1% / 16.5%; LAS +
  sampling + LM rescoring 10.3% / 12.0%. Rescoring the top 32 beams with an oracle gives 4.3% clean
  / 5.5% noisy WER. Beam search improves WER up to width 16 and then levels off (Figure 3). The
  attention is typically sharp and monotonic without location priors; the paper notes lower recall
  for rare words in general (but “and” has only 80% recall despite 85K training occurrences, and
  “walkerville” with one occurrence 100%) and larger error on both short utterances (mostly
  insertions/substitutions) and long utterances (mostly deletions). Multiple spelling variants
  appear in the top beams, e.g. “triple a” and “aaa” both in the top four beams of Table 2.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Location-aware attention (Chorowski et al.) | 2015 | the attention also reads a convolution of its previous weights: 18.0% instead of 18.7% phoneme error rate on TIMIT, and robust to much longer utterances | [Tacotron 2](tacotron.md) |
| Multi-head LAS (Chiu et al.) | 2017 | word pieces, attention with several heads, training for the expected word errors, unidirectional encoder; voice search WER from 9.2% to 5.6%, conventional system 6.7% | — |
| LAS with SpecAugment (Park et al.) | 2019 | larger network with convolutions below 6 bidirectional LSTM layers, masked blocks of the spectrogram in training; LibriSpeech test-clean / test-other WER 2.8% / 6.8% without a language model | — |

## Lineage

- **Predecessors:** encoder-decoder networks ([Seq2Seq](seq2seq.md)) with attention
  ([Bahdanau attention](bahdanau-attention.md)), first used for phonemes by Chorowski et al.; the
  [Clockwork RNN](clockwork-rnn.md), to which the authors compare the pyramid; [LSTM](lstm.md).
- **Alternatives:** [Deep Speech 2](deepspeech.md) with CTC and the
  [RNN Transducer](rnn-transducer.md).
- **Successors:** LAS with several heads and SpecAugment, recognizers with a
  [Transformer](transformer.md) decoder and [Whisper](whisper.md); [Tacotron 2](tacotron.md) takes
  the opposite way, from characters to speech.

## Strengths and weaknesses

### Strengths

- No conditional independence between output labels: the speller conditions every character on the
  full prefix and learns an implicit language model, unlike CTC.
- Characters as outputs handle out-of-vocabulary words and spelling variants, and need no
  pronunciation dictionary or phoneme lexicon; the same model can be trained end to end from audio
  and transcripts.
- Pyramidal downsampling cuts the annotation length by 8, which makes the attention cheaper and
  easier to learn; content attention learns a mostly monotonic alignment without location priors.
- The beams hold different spellings of the same sound, and rescoring them with an n-gram language
  model lowers the WER on clean voice search from 14.1% to 10.3%.

### Weaknesses

- The bidirectional listener requires the complete utterance, and character-by-character decoding
  with attention recomputation is sequential and costly; it is not a streaming model in this form.
- Long utterances lose words, and the paper suspects that location priors could help; rare words
  have a worse recall.
- It needs very large labeled training sets (2,000 hours plus 20x augmentation) and about two weeks
  of distributed training; no official code or weights exist.
- Teacher-forced training differs from free-running inference (sampling 10% of the characters in
  training improves clean WER by 2.1 points).
- On the paper's benchmark LAS remains behind the CLDNN-HMM system (14.1% vs 8.0% clean WER, 10.3%
  with a language model).

## SiNND

```sinnd
import std.nn

layer Listener(x: [N, T, F]; hidden: int, pyramid: int) -> (h: [N, T / 2^pyramid, 2hidden]) {
    """
    Bidirectional LSTM and `pyramid` pyramidal ones (paper Eq. 4 and 5): each reads the outputs
    of two consecutive steps of the layer below as one vector and so halves the number of steps.
    """
    let two = 2
    h = LSTM(x; hidden, direction=:bidirectional).ys
    for i in 0:pyramid {
        pairs = Rearrange(h, [N, (U, two), D], [N, U, (two, D)])
        h = LSTM(pairs; hidden, direction=:bidirectional).ys
    }
}

layer Attention(s: [N, S], h: [N, U, D], keys: [N, U, A]) -> (context: [N, D]) {
    """
    Content-based attention (paper Eq. 9 to 11): the weight of an output `h_u` of the listener is
    the softmax of `φ(s) · ψ(h_u)`, `keys` holds all `ψ(h_u)`.
    """
    query = ReLU(Linear(s, out=A))
    weights = Softmax(keys * Unsqueeze(query, axis=2), axis=1)                   # [N, U, 1]
    context = (weights' * h)[:, 0]
}

layer SpellerStep(@dtype(:int64) char: [N], context: [N, D], cells: [2, 2, N, H],
                  h: [N, U, D], keys: [N, U, A]; chars: int)
    -> (log_prob: [N, chars], next_context: [N, D], next_cells: [2, 2, N, H]) {
    """
    One step of the speller (paper Eq. 6 to 8): two LSTM layers read the last character and
    context, and the new state gives the new context. `cells` holds the hidden and the cell state
    of both layers.
    """
    onehot = Where(Unsqueeze(char, axis=1) .== arange(chars), 1.0, 0.0)
    (h1, c1) = LSTMCell(Concat(onehot, context, axis=1), cells[0, 0], cells[0, 1]; hidden=H)
    (h2, c2) = LSTMCell(h1, cells[1, 0], cells[1, 1]; hidden=H)
    next_context = Attention(h2, h, keys)
    log_prob = LogSoftmax(Linear(Concat(h2, next_context, axis=1), out=chars))
    next_cells = Stack(Stack(h1, c1), Stack(h2, c2))
}

model ListenAttendSpell(x: [N, T, 40], @dtype(:int64) text: [N, S]; chars: int = 43,
                        hidden: int = 256, pyramid: int = 3, dim: int = 512, keys: int = 128)
    -> (log_prob: [N, S, chars]) {
    """
    Listen, Attend and Spell with the sizes of the paper. `x` holds a log-mel vector for every
    10 ms, their number is a multiple of 8. `text` is <sos> followed by the characters, and
    `log_prob[:, i]` the logarithm of the distribution of the character after `text[:, i]`.

    Args:
        hidden: cells per direction in every layer of the listener.
        dim: cells of the two LSTM layers of the speller.
        keys: width of `φ` and `ψ` (not given in the paper).
    """
    h = Listener(x; hidden, pyramid)
    psi = ReLU(Linear(h, out=keys))
    context = zeros([N, 2hidden])
    cells = zeros([2, 2, N, dim])
    log_prob = scan char in text, axis=1 {
        (scores, context, cells) = SpellerStep(char, context, cells, h, psi; chars)
        yield scores
    }
}

model ListenAttendSpellDecode(x: [N, T, 40]; chars: int = 43, hidden: int = 256,
                              pyramid: int = 3, dim: int = 512, keys: int = 128,
                              beam: int = 32, max_len: int = 200, sos: int = 41, eos: int = 42)
    -> (text: [N, max_len], log_prob: [N]) {
    """
    Left-to-right beam search (paper §3.4): every step extends the `beam` best partial texts by
    all characters; one that ends with <eos> leaves the beam and competes for the best complete
    text. Unused places of `text` hold <eos>.
    """
    let step = SpellerStep(; chars)
    h = Listener(x; hidden, pyramid)
    psi = ReLU(Linear(h, out=keys))
    utterance = FloorDiv(arange(N * beam), beam)
    h = Gather(h, utterance)
    psi = Gather(psi, utterance)
    context = zeros([N * beam, 2hidden])
    cells = zeros([2, 2, N * beam, dim])
    char = Expand(arange(sos + 1, start=sos), [N * beam])
    partial = Expand(arange(eos + 1, start=eos), [N * beam, max_len])
    text = Expand(arange(eos + 1, start=eos), [N, max_len])
    log_prob = full([N], -inf)
    # the hypotheses are equal at the start: only one of them may be extended
    scores = Expand(Where(arange(beam) .== 0, 0.0, -inf), [N, beam])
    place = arange(1)
    # log probabilities only fall: no partial text can overtake a better complete one
    while Any(Max(scores, axes=(1,)) .> log_prob), max=max_len {
        (extension, context, cells) = step(char, context, cells, h, psi)
        total = Unsqueeze(scores, axis=2) .+ Rearrange(extension, [(N, B), C], [N, B, C])
        (scores, index) = TopK(Rearrange(total, [N, B, C], [N, (B, C)]), k=beam)
        parent = Reshape(FloorDiv(index, chars) .+ Unsqueeze(arange(N) * beam, axis=1), [N * beam])
        next = Mod(index, chars)
        char = Reshape(next, [N * beam])
        context = Gather(context, parent)
        cells = Gather(cells, parent, axis=2)
        partial = Where(arange(max_len) .== place, Unsqueeze(char, axis=1), Gather(partial, parent))
        # the best of the texts completed in this step against the best so far
        (best, at) = TopK(Where(next .== eos, scores, -inf), k=1)
        better = best .> Unsqueeze(log_prob, axis=1)
        text = Where(better, Gather(partial, arange(N) * beam + at[:, 0]), text)
        log_prob = max(log_prob, best[:, 0])
        scores = Where(next .== eos, -inf, scores)
        place = place + 1
    }
}
```

- **Fidelity:** simplified: the equations and all published sizes of the paper, but the paper leaves
  open the width of the bottom layer of the listener (here 256 cells per direction, like the
  others), the networks `φ` and `ψ` (one layer of width 128 with ReLU), the network
  `CharacterDistribution` (one linear layer) and how a character enters the speller (one-hot). Left
  out: rescoring with a language model, the dictionary, padding and the training.
- **Decoding:** the search stops when no partial text can overtake the best complete one, or after
  `max_len` characters. The number of frames has to be a multiple of 8.
- **Checked:** no weights are public. With random weights the logarithms of the probabilities differ
  by at most 1.9e-6 (range -5.7 to -2.4) from an own version of the equations with the LSTMs of
  PyTorch, and the beam search gives the same texts as a list-based one for the beams 1, 3 and 32
  (144 utterances of a small model, up to 12 characters).
- **Parameters:** 12,952,875: listener 8,486,912, speller 4,465,963. The paper gives no number.
- **Std ops:** `LSTM`, `Rearrange`, `ReLU`, `Linear`, `Softmax`, `Unsqueeze`, `Where`, `arange`,
  `LSTMCell`, `Concat`, `LogSoftmax`, `Stack`, `zeros`, `FloorDiv`, `Gather`, `Expand`, `full`,
  `Any`, `Max`, `TopK`, `Reshape`, `Mod`, `max`.
- **Local layers:** `Listener`, `Attention` and `SpellerStep`.
- **ONNX:** both models export with `sinnd-onnx`: `ListenAttendSpell` with 286 nodes and a `Scan`,
  `ListenAttendSpellDecode` with 377 and a `Loop`.

## References

- **Paper:** William Chan, Navdeep Jaitly, Quoc V. Le, Oriol Vinyals, "Listen, Attend and Spell",
  2015; at ICASSP 2016 with the subtitle "A Neural Network for Large Vocabulary Conversational
  Speech Recognition". <https://arxiv.org/abs/1508.01211>
- **Code:** none by the authors.
- **Reference implementations:** <https://github.com/jjery2243542/Listen-Attend-and-Spell-Pytorch>,
  <https://github.com/WindQAQ/listen-attend-and-spell>,
  <https://github.com/cosmoquester/speech-recognition> (all with changes)
- **Further reading:** - Jan Chorowski, Dzmitry Bahdanau, Dmitriy Serdyuk, KyungHyun Cho, Yoshua
  Bengio, "Attention-Based Models for Speech Recognition", 2015. <https://arxiv.org/abs/1506.07503>
  - Chung-Cheng Chiu et al., "State-of-the-art Speech Recognition With Sequence-to-Sequence Models",
  ICASSP 2018. <https://arxiv.org/abs/1712.01769> - Daniel S. Park et al., "SpecAugment: A Simple
  Data Augmentation Method for Automatic Speech Recognition", 2019.
  <https://arxiv.org/abs/1904.08779>
