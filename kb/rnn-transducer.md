---
name: RNN Transducer
aliases: [RNN-T, RNN transducer, recurrent neural network transducer]
authors: [Alex Graves]
organization: [University of Toronto]
published: 2012-11-14
venue: ICML 2012 Workshop on Representation Learning
field: speech
fields: [sequence, language]
tags: [rnn, lstm, peephole-lstm, bidirectional, transducer, sequence-transduction, alignment, lattice, forward-backward, speech-recognition, timit, beam-search]
parameters:
  TIMIT phoneme transducer: 261K
sinnd: faithful
---

# RNN Transducer

The RNN transducer (RNN-T) couples a transcription network over the input sequence with a prediction
network over the output prefix and a joint network whose softmax defines a probability for every
label, including a null symbol, at every point of an input-output lattice. Summing the probabilities
of all alignments with a forward-backward recursion gives an exact likelihood for sequences of any
length, so an all-recurrent network can be trained end to end without a predefined alignment or
segmentation.

## Purpose and applications

Sequence transduction maps one sequence to another of unknown length, as in speech recognition,
machine translation or speech synthesis (§1). Recurrent networks model long-range context well, but
conventional RNNs need a known alignment, for example one output per input frame. Connectionist
Temporal Classification (CTC) removes the alignment by summing over alignments inserted with a null
output, yet every output symbol is conditionally independent of the previous outputs, and the output
cannot be longer than the input. The transducer extends CTC with a prediction network that
conditions every output on the output history, and with a lattice whose paths emit any number of
labels at each transcription step before advancing with a null symbol, so the output length is
unrestricted.

The paper evaluates the transducer on phoneme recognition on the TIMIT corpus (§3), compares it with
standalone prediction and CTC networks of the same components, and shows character transcription of
spectrograms as an application (§3.4). The architecture became the basis of streaming speech
recognizers, such as Google's recognizer on Pixel phones. Its prediction network and its loss do not
depend on the kind of the encoder and are also used with transformers (Transformer Transducer),
convolutions (ContextNet) and both ([Conformer](conformer.md)); torchaudio has the loss as
`rnnt_loss`.

## Key innovations

- **Prediction network as an output-side RNN**: a second recurrent network reads the output sequence
  prefixed by the null symbol and produces prediction vectors `g_0 ... g_U` (§2.1), so the
  probability of the next label depends on all earlier labels. It acts as an integrated language
  model and adds output-output dependencies that CTC lacks.
- **Joint network over a lattice of all alignments**: at transcription step `t` and output step `u`
  the unnormalised score of label `k` is `f_t^k + g_u^k`, normalized by a softmax over labels plus
  the null symbol (§2.3, Eqs. 12-13). The null symbol advances the transcription index and a label
  advances the output index, so paths cover every alignment and every output length, including
  outputs longer than the input.
- **Exact forward-backward likelihood and gradients**: the forward recursion of Eq. 16 sums the
  probability of all alignments that emit `y_1 ... y_u` during `f_1 ... f_t`, and
  `Pr(y|x) = alpha(T, U) null(T, U)` (Eq. 17); the backward recursion gives the gradients of the
  log-loss with respect to the joint probabilities and both networks (Eqs. 18-22). Precomputing
  `exp(f_t)` and `exp(g_u)` reduces the exponential evaluations from `O(T U)` to `O(T + U)` (§2.5).
- **Beam search with length normalization over output sequences**: finding the most probable output
  is harder than scoring one because the prediction vectors depend on earlier outputs; Algorithm 1
  runs a fixed-width beam search through the tree of output sequences and scores candidates by
  `log Pr(y) / |y|` (§2.6).

## Architecture

Reference variant: the TIMIT phoneme recognizer of §3.2 and Table 1, with 26 input features, 39
phoneme targets plus the null symbol, 128 hidden units in each LSTM, and 261,328 weights. The
prediction network has one 128-unit peephole LSTM layer, 39 one-hot input units and 40 output units
(`g` in `[0, 39]`). The transcription network has a forward and a backward 128-unit peephole LSTM
layer, 26 input features and 40 output units (`f` in `[0, 39]`); the two directions feed one linear
output layer (`o_t = W->ho h->t + W<-ho h<-t + b_o`, Eq. 11). The wording "two size 128 LSTM hidden
layers" in §3.2 therefore means the two directions of one bidirectional layer: the parameter counts
confirm it (two directions of 79,744 weights and a 10,280-weight output layer give 169,768, exactly
the standalone CTC network; the prediction network with 39 outputs has 91,431 weights and with 40
outputs 91,560).

Each LSTM cell follows Eqs. 4-8, an LSTM with peepholes: input, forget and output gates `alpha`,
`beta`, `gamma`, candidate `s`, and diagonal state-to-gate weights `W_s` from the cell state to the
input, forget and output gates; the output gate reads the new cell state. Each unit has a bias for
the input and for each of the three gates.

| Stage | Operation | Output shape |
|---|---|---|
| Input | 26-dimensional mel-cepstral feature vectors per 10 ms frame | `[N, T, 26]` |
| Transcription network | forward and backward peephole LSTM, 128 hidden units each, concatenated (256) and linearly projected to 40 | `f: [N, T, 40]` |
| Prediction network | target labels prefixed by null (a vector of 39 zeros) as one-hot inputs `[N, U + 1, 39]`, one peephole LSTM of 128 units, linear projection to 40 | `g: [N, U + 1, 40]` |
| Joint distribution | `Pr(k \| t, u) = softmax_k(f_t^k + g_u^k)` over 39 labels and null | `[N, T, U + 1, 40]` |
| Probability of the target | Eq. 16 forward recursion over the `T x (U + 1)` lattice, terminal probability Eq. 17 | `log_likelihood: [N]` |

## Features

- **Input:** acoustic feature sequences of arbitrary length. The paper uses 12 mel-frequency
  cepstral coefficients plus energy (13 values), computed on 25 ms Hamming windows every 10 ms with
  26-channel mel filters and pre-emphasis 0.97, and their delta coefficients to form 26-dimensional
  frames normalized to zero mean and unit variance over the training set. The block takes these
  26-dimensional frames directly; front-end feature extraction is outside the graph.
- **Output:** a sequence over `K` labels plus the null symbol. The paper uses the 39-phoneme set of
  Lee and Hon (1989); in later speech systems `K` is characters or word pieces. Any output length
  `U` is allowed, including lengths greater than `T`.
- **Alignment and length:** the lattice sums over all monotonic alignments that emit labels at
  transcription frames and advance time with null symbols. Each of the `T` frames can emit zero or
  more labels and then one null symbol (Eq. 17); no frame alignment or output segmentation is
  provided during training.
- **Decoding:** the paper uses fixed-width beam search (Algorithm 1) with width 4000 and length
  normalization `log Pr(y) / |y|`; finding the mode of the distribution is harder than scoring a
  known target. The block decodes greedily. A unidirectional transcription network and an
  incrementally updated prediction network make streaming decoding possible, while the paper's
  transcription network is bidirectional and therefore uses both future and past input frames.
- **Training:** online steepest descent with one update per sequence, learning rate `10^-4`,
  momentum 0.9, uniform initialization in `[-0.1, 0.1]` and Gaussian weight noise with standard
  deviation 0.075; stopped at the best validation log-loss, the CTC network at the best phoneme
  error rate (§3.2).
- **Weights and code:** no official code or trained weights were released. The 2012 model has
  261,328 parameters and no normalization or dropout; later RNN-T models change the cells, encoders,
  blank placement and loss implementation (see *Common deviations*).

## Compute and data

- **Training data:** TIMIT core training and test sets, 3,696 training and 192 test utterances, 39
  phoneme targets in the reduced set of Lee and Hon (1989); the validation set is 184 utterances
  drawn randomly from the training set, leaving 3,512 for training, as in §3.1.
- **Training cost:** the paper reports no hardware, batch size or wall-clock training time. It
  trains all networks with online steepest descent (learning rate `10^-4`, momentum 0.9), Gaussian
  weight noise (standard deviation 0.075) and uniform initial weights in `[-0.1, 0.1]`: the
  transducer converges in 76 epochs, the CTC network in 96 and the prediction network in 58. The
  transducer has 261,328 weights; standalone prediction (one fewer output unit) has 91,431 and
  standalone CTC has 169,768.
- **Results (Table 1, TIMIT core test set):** transducer 23.2 % phoneme error rate and 1.0 bit
  log-loss per target phoneme, CTC network 25.5 % and 1.3 bits, prediction network 72.9 % and 4.0
  bits. The error rate of the prediction network is that of guessing the next phoneme from the ones
  before. The paper notes that 23.2 % is among the lowest recorded on TIMIT (the benchmark was 20.5
  %, Dahl et al., 2010) and, as far as the author is aware, the best result with a recurrent
  network. It explains the modest advantage over CTC with the small number of about 150K output
  labels: the loss of the standalone prediction network is close to the 4.6-bit phoneme entropy. It
  suggests pre-training the prediction network on a larger target-only corpus.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| CTC | 2006 | transcription network alone: the outputs of the frames are independent given the input, and there can be no more labels than frames | [CRNN](crnn.md) |
| Streaming RNN-T (Rao et al.) | 2017 | unidirectional LSTM layers, encoder pre-trained with CTC, decoder pre-trained as a language model, word pieces instead of characters | — |
| On-device RNN-T (He et al.) | 2018 | 8 unidirectional LSTM layers with projections and a time reduction, 120M parameters with word pieces, quantized weights; more than 20 % fewer word errors than an embedded CTC model | — |
| Transformer Transducer | 2020 | self-attention encoders for audio and labels; limited left and right context for streaming | — |
| ContextNet | 2020 | convolutional encoder with squeeze-and-excitation; 2.1 % / 4.6 % word error rate on LibriSpeech test-clean / test-other without a language model | — |
| Conformer | 2020 | encoder with self-attention and convolution, one LSTM layer as decoder; 2.1 % / 4.3 % on the same sets | [Conformer](conformer.md) |

## Lineage

- **Predecessors:** [LSTM](lstm.md), bidirectional RNNs (Schuster and Paliwal, 1997), Connectionist
  Temporal Classification (Graves et al., 2006; used in [CRNN](crnn.md)), and conditional random
  fields (Lafferty et al., 2001; see [BiLSTM-CRF](bilstm-crf.md)).
- **Successors:** streaming recognizers with RNN-T (Rao et al., 2017; He et al., 2018), Transformer
  Transducer, ContextNet, [Conformer](conformer.md) and [Fast Conformer](fast-conformer.md).

## Strengths and weaknesses

### Strengths

- Models input-output alignments and output-output dependencies jointly, defines a distribution over
  sequences of all lengths, and allows outputs longer than the input, unlike CTC.
- Exact conditional likelihood and gradients from an `O(T U)` lattice recursion (with the paper's
  `O(T + U)` exponential precomputation); no segmentation or alignment labels needed.
- The prediction network is a compact recurrent language model conditioned on the output history;
  the transcription network can be unidirectional for streaming, and the joint network is a simple
  additive score followed by one softmax.
- At TIMIT sizes the whole model has only 261K weights and reaches 23.2 % phoneme error rate, better
  than the matching standalone CTC network (25.5 %).

### Weaknesses

- Both networks are recurrent, so they do not parallelize over time like a transformer or a
  convolutional sequence model.
- The loss needs the distribution over all `K + 1` symbols at every one of the `T (U + 1)` points of
  the lattice; long utterances and large vocabularies make the training expensive.
- Finding the most likely output is hard: the paper uses a beam search of width 4000 with length
  normalization.
- The prediction network needs many target labels to pay off; on TIMIT it improves CTC by only 2.3
  percentage points.

## SiNND

```sinnd
import std.nn

layer PeepholeLSTMCell(x: [N, I], h: [N, H], c: [N, H]) -> (next_h: [N, H], next_c: [N, H]) {
    """
    LSTM cell with peepholes (paper Eq. 4 to 8): the input and the forget gate also read the old
    cell state, the output gate the new one, each through one weight per cell.
    """
    param weight_ih: [I, 4H]
    param weight_hh: [H, 4H]
    param bias: [4H]
    param peephole: [3, H]
    (i, f, z, o) = Split(x * weight_ih + h * weight_hh .+ bias, (H, H, H, H), axis=1)
    i = Sigmoid(i + peephole[0] .* c)
    f = Sigmoid(f + peephole[1] .* c)
    next_c = f .* c + i .* Tanh(z)
    o = Sigmoid(o + peephole[2] .* next_c)
    next_h = o .* Tanh(next_c)
}

layer TranscriptionNetwork(x: [N, T, I]; hidden: int, out: int) -> (f: [N, T, out]) {
    """Bidirectional LSTM over the frames with one linear output layer (paper §2.2)."""
    h = zeros([N, hidden])
    c = zeros([N, hidden])
    forward = scan frame in x, axis=1 {
        (h, c) = PeepholeLSTMCell(frame, h, c)
        yield h
    }
    h = zeros([N, hidden])
    c = zeros([N, hidden])
    backward = scan frame in x, axis=1, reverse=true {
        (h, c) = PeepholeLSTMCell(frame, h, c)
        yield h
    }
    f = Linear(Concat(forward, backward, axis=2); out)
}

layer PredictionStep(@dtype(:int64) label: [N], h: [N, H], c: [N, H]; labels: int)
    -> (g: [N, labels + 1], next_h: [N, H], next_c: [N, H]) {
    """
    One step of the prediction network (paper §2.1): an LSTM that reads the last label as a
    one-hot vector and gives the prediction vector. The null symbol, the label number `labels`,
    is a vector of zeros.
    """
    onehot = Where(Unsqueeze(label, axis=1) .== arange(labels), 1.0, 0.0)
    (next_h, next_c) = PeepholeLSTMCell(onehot, h, c)
    g = Linear(next_h, out=labels + 1)
}

layer LogLikelihood(f: [N, T, K], g: [N, V, K], @dtype(:int64) target: [N, U])
    -> (y: [N]) {
    """
    Logarithm of the sum of the probabilities of all alignments (paper Eq. 12 to 17). `alpha[u]`
    is the probability of the first `u` labels up to the current frame; every frame ends with the
    null symbol, the last of the `K` outputs.
    """
    joint = LogSoftmax(Unsqueeze(f, axis=2) .+ Unsqueeze(g, axis=1))             # [N, T, V, K]
    null = joint[:, :, :, K - 1]
    next = Expand(Unsqueeze(target, axis=1), [N, T, U])
    emit = GatherElements(joint[:, :, 0:U], Unsqueeze(next, axis=3), axis=3)[:, :, :, 0]
    # before the first frame nothing is emitted; -1e30 is the logarithm of 0
    alpha = Expand(Where(arange(V) .== 0, 0.0, -1e30), [N, V])
    for_all_frames = scan (null_t, emit_t) in (null, emit), axis=1 {
        a = alpha[:, 0]
        rest = scan (stay, label) in (alpha[:, 1:V], emit_t), axis=1 {
            emitted = a + label
            # log(exp(stay) + exp(emitted))
            a = max(stay, emitted) + Softplus(-abs(stay - emitted))
            yield a
        }
        alpha = Concat(alpha[:, 0:1], rest, axis=1) + null_t
        yield alpha[:, V - 1]
    }
    y = for_all_frames[:, T - 1]
}

model RNNTransducer(x: [N, T, 26], @dtype(:int64) target: [N, U]; labels: int = 39,
                    hidden: int = 128)
    -> (log_likelihood: [N], f: [N, T, labels + 1], g: [N, U + 1, labels + 1]) {
    """
    Logarithm of the probability of the phonemes `target` for the feature vectors `x` of an
    utterance, with the transcription vectors `f` and the prediction vectors `g`.
    """
    f = TranscriptionNetwork(x; hidden, out=labels + 1)
    h = zeros([N, hidden])
    c = zeros([N, hidden])
    g = scan label in Pad(target, pads=(0, 1, 0, 0), value=labels), axis=1 {
        (vector, h, c) = PredictionStep(label, h, c; labels)
        yield vector
    }
    log_likelihood = LogLikelihood(f, g, target)
}

model RNNTransducerDecode(x: [N, T, 26]; labels: int = 39, hidden: int = 128,
                          max_labels: int = 128) -> (output: [N, max_labels]) {
    """
    Greedy decoding: takes the most probable output again and again, a label extends the output
    and the null symbol moves on to the next frame. Utterances end after the last frame or
    `max_labels` labels; the places after the labels hold null symbols.
    """
    f = TranscriptionNetwork(x; hidden, out=labels + 1)
    let predict = PredictionStep(; labels)
    output = Expand(arange(labels + 1, start=labels), [N, max_labels])
    (g, h, c) = predict(output[:, 0], zeros([N, hidden]), zeros([N, hidden]))
    frame = Where(output[:, 0] .== labels, 0, 1)                                 # all 0
    count = frame
    active = frame .< T
    while Any(active), max=T + max_labels {
        at = Unsqueeze(Unsqueeze(min(frame, T - 1), axis=1), axis=2)
        now = GatherElements(f, Expand(at, [N, 1, labels + 1]), axis=1)[:, 0]
        best = ArgMax(now + g, axis=1)
        emits = active .& (best .!= labels)
        place = Unsqueeze(emits, axis=1) .& (arange(max_labels) .== Unsqueeze(count, axis=1))
        output = Where(place, Unsqueeze(best, axis=1), output)
        (next_g, next_h, next_c) = predict(best, h, c)
        extended = Unsqueeze(emits, axis=1)
        g = Where(extended, next_g, g)
        h = Where(extended, next_h, h)
        c = Where(extended, next_c, c)
        count = count + Where(emits, 1, 0)
        frame = frame + Where(emits, 0, 1)
        active = (frame .< T) .& (count .< max_labels)
    }
}
```

- **Fidelity:** faithful to the equations and sizes of the phoneme recognizer of §3.2, whose number
  of weights the block has. "Two size 128 LSTM hidden layers" are the two directions of one layer;
  only this gives the 169,768 weights of the CTC network. Left out: the features, the baselines and
  the training.
- **Decoding:** `RNNTransducerDecode` always takes the most probable symbol. Algorithm 1 of the
  paper, a beam search that merges the outputs reached at different frames, is left out, since its
  sets of outputs have no fixed size.
- **Lattice:** the sums of Eq. 16 are computed with logarithms, so long utterances do not underflow.
  An inner `scan` runs over the labels, the outer one over the frames.
- **Checked:** no weights are public. With random weights the transcription and prediction vectors
  differ by at most 6.7e-6 (range -8.8 to 9.1) from an own transcription of Eqs. 2 to 11, and the
  logarithms of the probabilities by 6.1e-5 (values to -349) from `rnnt_loss` of torchaudio. In two
  small cases they are the sum over all enumerated alignments (within 5e-7). The greedy outputs of
  48 utterances of 40 frames with 0 to 128 labels are equal to those of a loop over frames.
- **Parameters:** 261,328, as in the paper: transcription network 169,768, prediction network
  91,560.
- **Std ops:** `Split`, `Sigmoid`, `Tanh`, `zeros`, `Linear`, `Concat`, `Where`, `Unsqueeze`,
  `arange`, `LogSoftmax`, `Expand`, `GatherElements`, `max`, `Softplus`, `abs`, `Pad`, `Any`, `min`,
  `ArgMax`.
- **Local layers:** `PeepholeLSTMCell` (std `LSTMCell` has no peepholes), `TranscriptionNetwork`,
  `PredictionStep` and `LogLikelihood`.
- **ONNX:** both models export with `sinnd-onnx`: `RNNTransducer` with 177 nodes in 5 nested `Scan`
  loops, `RNNTransducerDecode` with 212 and a `Loop`.

## References

- **Paper:** Alex Graves, "Sequence Transduction with Recurrent Neural Networks", ICML 2012 Workshop
  on Representation Learning. <https://arxiv.org/abs/1211.3711>
- **Code:** none by the author.
- **Reference implementation:** the loss in torchaudio,
  <https://docs.pytorch.org/audio/stable/generated/torchaudio.functional.rnnt_loss.html>
- **Further reading:** - Alex Graves, Santiago Fernández, Faustino Gomez, Jürgen Schmidhuber,
  "Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural
  Networks", ICML 2006. <https://doi.org/10.1145/1143844.1143891> - Kanishka Rao, Haşim Sak, Rohit
  Prabhavalkar, "Exploring Architectures, Data and Units For Streaming End-to-End Speech Recognition
  with RNN-Transducer", ASRU 2017. <https://arxiv.org/abs/1801.00841> - Yanzhang He et al.,
  "Streaming End-to-end Speech Recognition For Mobile Devices", 2018.
  <https://arxiv.org/abs/1811.06621> - Qian Zhang et al., "Transformer Transducer: A Streamable
  Speech Recognition Model with Transformer Encoders and RNN-T Loss", ICASSP 2020.
  <https://arxiv.org/abs/2002.02562> - Wei Han et al., "ContextNet: Improving Convolutional Neural
  Networks for Automatic Speech Recognition with Global Context", 2020.
  <https://arxiv.org/abs/2005.03191> - Anmol Gulati et al., "Conformer: Convolution-augmented
  Transformer for Speech Recognition", 2020. <https://arxiv.org/abs/2005.08100>
