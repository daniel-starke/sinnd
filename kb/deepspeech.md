---
name: Deep Speech 2
aliases: [DeepSpeech2, DS2]
authors: [Dario Amodei, Rishita Anubhai, Eric Battenberg, Carl Case, Jared Casper, et al.]
organization: [Baidu Research – Silicon Valley AI Lab]
published: 2015-12-08
venue: ICML 2016
field: speech
fields: [sequence, language]
tags: [cnn, rnn, bidirectional, batch-norm, clipped-relu, ctc, speech-recognition, sortagrad]
parameters:
  Deep Speech 2 (PaddlePaddle, LibriSpeech): 45.0M
  Deep Speech 2 (paper, best English model): 100M
license: Apache 2.0 (PaddlePaddle repository; no separate license file in the model archive)
sinnd: faithful
---

# Deep Speech 2

Deep Speech 2 is an end-to-end speech recognition model that maps spectrogram frames directly to
characters with the CTC loss: a 2D convolutional front end over time and frequency, sequence-wise
BatchNorm, clipped ReLU nonlinearities and stacked bidirectional simple RNN layers. Trained on
thousands of hours of English and Mandarin speech, it cut error rates far below the previous Deep
Speech system and had fewer word errors than human transcribers on three of four test sets of read
speech.

## Purpose and applications

Deep Speech (2014) had shown that a recurrent network trained with CTC on spectrograms can
transcribe speech without a hand-built phonetic pipeline, but a model with a single recurrent layer
cannot exploit thousands of hours of labeled audio (§3). Deep Speech 2 increases depth, adds 2D
convolutions over time and frequency, applies BatchNorm to the recurrent layers and uses the
SortaGrad curriculum so that deep bidirectional networks train stably at that scale. The paper
evaluates English and Mandarin systems on public and internal benchmarks: WSJ, LibriSpeech, VoxForge
and CHiME for English, and Baidu voice-query, read and conversational corpora for Mandarin.

Baidu released an implementation with weights, which lives on in PaddleSpeech. Modern recognizers
generally replace the recurrent layers with transformer or [Conformer](conformer.md) encoders.

## Key innovations

- **Sequence-wise BatchNorm for deep RNNs** (§3.2, Eq. 8): BatchNorm is applied only to the
  input-state projection `W_l h^{l-1}_t` and its statistics are accumulated over all items in the
  minibatch and all time steps, instead of over one time step or a running prefix. This stabilizes
  and speeds training of deep recurrent stacks and improved the deepest 9-layer model by 12%
  relative WER (Table 1); it does not help the shallowest network. The input projection is shared
  between the forward and backward direction, so the normalization is shared too.
- **SortaGrad curriculum** (§3.3): in the first epoch, minibatches are presented in increasing order
  of their longest utterance; after that epoch training returns to random order. Long utterances
  have larger CTC losses and can destabilize early training, so this curriculum improves numerical
  stability and gives better results with and without BatchNorm (dev WER of the 9-layer model with 7
  recurrent layers 9.78 -> 9.52 with BatchNorm and 11.96 -> 10.83 without, Table 2).
- **Row convolution for unidirectional deployment** (§3.7, Eq. 11; §7): bidirectional layers need
  the complete utterance, which prevents online transcription. The deployment model has five
  forward-only RNN layers and one row-convolution layer above them: each output at time `t` is the
  dot product of row-wise weights with a future window `h_{t:t+τ}` (`τ = 19`). With 16-bit matrix
  kernels, batch dispatch and beam pruning, the deployed Mandarin model reaches 6.10% CER against
  5.81% for the research bidirectional model (5% relative) and serves 10 concurrent streams on a
  single Quadro K1200 with median 44 ms and 98th-percentile 70 ms latency.

## Architecture

Reference variant: the released LibriSpeech model of PaddlePaddle (version 1.8), with 2 convolution
layers, 3 bidirectional simple RNN layers of 2048 units, shared input projections and linear
spectrogram features. Its vocabulary has 28 English characters (`<space>`, `a`-`z`, `'`) plus the
CTC blank at index 28, 29 classes in total.

The input is a normalized 161-bin log linear spectrogram `frames: [N, T, 161]` (16 kHz audio, 20 ms
frames, 10 ms hop, mean and standard deviation removed per bin). It is treated as an image with one
channel, the frequency as height and the time as width:

| Stage | Operation | Output shape |
|---|---|---|
| Input | normalized 161-bin log linear spectrogram frames | `[N, T, 161]` |
| Conv 1 | 2D convolution 1 -> 32 channels, kernel 41 x 11 (frequency x time), stride (2, 3), padding (20, 5), no bias; BatchNorm; clipped ReLU `min(max(x, 0), 24)` | `[N, 32, 81, S]`, `S = (T - 1) ÷ 3 + 1` |
| Conv 2 | 2D convolution 32 -> 32 channels, kernel 21 x 11, stride (2, 1), padding (10, 5), no bias; BatchNorm; clipped ReLU | `[N, 32, 41, S]` |
| Flatten | channels and frequencies of a step become 32 x 41 = 1312 features | `[N, S, 1312]` |
| BiRNN | 3 stacked layers; each has a bias-free `Linear` 2048 shared by both directions, sequence-wise `BatchNorm` over batch and time, then a forward and a backward clipped-ReLU simple RNN with separate recurrent weights `W_hh` and biases; outputs concatenated | `[N, S, 4096]` |
| Output | `Linear` 4096 -> 29 | `[N, S, 29]` logits |
| Decoding | most probable class of every step, without repetitions and blanks | `[N, S]` |

Each recurrent step is the simple cell with the BatchNorm of Eq. 8:
`h_t = min(max(BatchNorm(W x_t) + U h_{t-1} + b, 0), 24)`. The first convolution has the temporal
stride 3, so an output step covers 30 ms. The paper's best research model differs in size and
details (11 layers: 3 2D convolutions and 7 bidirectional RNNs, non-overlapping bigram output at
stride 3, clipped ReLU upper bound 20 and summed direction outputs, §6.1); the released model
concatenates the two directions and uses the PaddlePaddle clipped-ReLU bound 24.

## Features

- **Input:** audio converted outside the graph to 16 kHz, 20 ms Hann-windowed frames every 10 ms
  (320 samples per frame, 161 FFT bins), log power `log(spectrogram + 1e-14)` of the linear
  spectrogram, audio dB-normalized to -20 dB, then normalized per bin with training statistics
  `mean_std.npz` (`(feature - mean) / (std + 1e-14)`). The block starts from normalized frames.
- **Output:** per-frame logits over 29 classes:
  `<space>, e, t, a, o, n, i, h, s, r, d, l, u, m, c, w, f, g, y, p, b, v, k, ', x, j, q, z, <blank>`;
  the blank is class 28 in the released v1.8 model. The block also gives the greedy text. The paper
  decodes with a beam search, a Kneser-Ney 5-gram language model and a term for the number of words
  (Eq. 12); beam sizes are 500 for English and 200 for Mandarin.
- **Lengths and batching:** the block treats every input frame as valid. The official code supports
  batches of different lengths by setting the padding to zero after every layer, which the block
  leaves out. For a single full-length utterance the computation is the same.
- **Streaming:** the bidirectional released model needs the whole utterance. The paper's
  unidirectional deployment model uses five forward-only 2560-unit RNN layers, a row convolution
  with future context `τ = 19`, one fully connected layer of 2560 units and 16-bit inference; this
  variant is not in the released checkpoint.
- **Pre-trained checkpoints and code:** PaddlePaddle/DeepSpeech (Apache 2.0) and PaddleSpeech
  provide official model code and released checkpoints: this LibriSpeech v1.8 model (about 45.0M
  trainable parameters), an English one trained on 8,628 hours of Baidu's own data and a Mandarin
  one trained on Aishell.
- **Quantization:** the paper reports that switching deployment to 16-bit half precision does not
  measurably change accuracy; training uses 32-bit floats.

## Compute and data

- **Training data:** paper English set 11,940 h (8 million utterances): WSJ 80 h, Switchboard 300 h,
  Fisher 2,000 h, LibriSpeech 960 h, Baidu read speech 5,000 h and Baidu mixed speech 3,600 h (Table
  9). Mandarin set 9,400 h (11 million utterances) of internal Baidu read and spontaneous speech,
  standard and accented Mandarin. Noise synthesis augments training (§5.2). The released LibriSpeech
  model is trained on LibriSpeech (960 h); its archive reports WER on test-clean.
- **Training cost:** paper models train for 20 epochs with synchronous SGD and Nesterov momentum
  0.99, minibatch 512 utterances, gradient norm clipped to 400 and learning rate selected from
  `[1e-4, 6e-4]` and divided by 1.2 each epoch. Training runs on nodes with 8 Titan X GPUs,
  sustaining 24 single-precision TFLOP/s on one 8-GPU node; one model takes tens of exaFLOPs (3-6
  weeks on a single GPU, 3 to 5 days on 8 or 16). The LibriSpeech recipe in PaddleSpeech uses 50
  epochs, batch size 20, Adam learning rate `1e-3` decaying by 0.83, weight decay `1e-6` and
  gradient clip 5.
- **Results:** paper best English 11-layer model (3 2D convolutions, 7 bidirectional RNNs, bigram
  output stride 3) reaches WER 3.60% (WSJ eval'92), 4.98% (WSJ eval'93), 5.33% (LibriSpeech
  test-clean) and 13.25% (LibriSpeech test-other), against DS1 4.94 / 6.94 / 7.89 / 21.74 and a
  human baseline (the better of two transcriptions) of 5.03 / 8.08 / 5.83 / 12.69 (Table 13). The
  100M English model reaches 7.73% regular dev and 13.06% noisy dev WER (Table 11), and DS2 cuts
  Baidu test WER from 24.01% to 13.59% (Table 12). The Mandarin 9-layer 7-RNN model with BatchNorm
  and 2D convolution (about 80M parameters) reaches 5.81% dev and 7.93% test CER (Table 16); on
  short voice queries it has 3.7% errors against 4.0% of a group of five people (100 utterances),
  and 5.7% against 9.7% of a single person (250 utterances). The released LibriSpeech model has
  6.85% WER on test-clean according to its archive; later training runs in PaddleSpeech reach 7.22%
  and with SpecAugment 6.73%.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Deep Speech | 2014 | 5 layers, of which one is a bidirectional recurrent one, no BatchNorm, unigrams at stride 2; LibriSpeech test-clean WER 7.89% (Deep Speech 2: 5.33%) | — |
| Best model of the paper | 2015 | 11 layers (3 2D convolutions, 7 bidirectional RNNs), clipped ReLU cap 20, direction outputs summed, bigram output at stride 3, 100M parameters | — |
| GRU layers | 2015 | GRU instead of simple recurrent cells: better at 38M parameters (dev WER 8.19% against 9.52% with 7 recurrent layers), slightly worse at 100M (7.78% against 7.73%) | — |
| Deployed Mandarin model | 2015 | five forward-only layers of 2560 units, row convolution `τ = 19`, fully connected layer of 2560 units, 16-bit weights; CER 6.10% against 5.81% | — |
| `deepspeech.pytorch` | 2017 | PyTorch implementation by Sean Narenthiran | — |

## Lineage

- **Predecessors:** Deep Speech (Hannun et al., 2014), Connectionist Temporal Classification (Graves
  et al., 2006), batch normalization of recurrent networks per sequence (Laurent et al., 2015),
  [GRU](gru.md) as an alternative cell.
- **Contemporary alternatives:** [RNN Transducer](rnn-transducer.md) (2012), whose outputs depend on
  each other, and [Listen, Attend and Spell](listen-attend-spell.md) (2015) with attention.
- **Successors:** CTC models with other encoders, such as [wav2vec 2.0](wav2vec-2.md) and
  [HuBERT](hubert.md) (2020 and 2021, pre-trained transformers) and [Conformer](conformer.md).

## Strengths and weaknesses

### Strengths

- Recognizes characters end to end with CTC, without a pronunciation lexicon, phoneme model or
  hand-designed forced alignment; one architecture handles English and Mandarin (about 6000 Mandarin
  characters).
- Sequence-wise BatchNorm makes deep bidirectional RNN stacks trainable and improves generalization
  at scale; clipped ReLU and simple RNN cells keep the recurrent graph inexpensive.
- 2D time-frequency convolutions and strided outputs reduce sequence length and computation; the
  paper's best model has fewer errors than its human baseline on both WSJ sets and LibriSpeech
  test-clean, and 43% fewer errors than Deep Speech on Baidu's test set.
- Official Apache-2.0 PaddlePaddle code and released checkpoints, including LibriSpeech and Mandarin
  models.

### Weaknesses

- The bidirectional model is not streaming: it needs the entire utterance before transcribing, and
  the paper's low-latency variant requires a different architecture and batching scheduler.
- CTC assumes conditionally independent frame labels and a monotonic alignment; long-range language
  context comes from the recurrent layers and an external 5-gram language model with beam search,
  which is not part of the network.
- Quality drops sharply on noisy conversational speech (CHiME real 21.79% WER vs human 11.84%);
  Mandarin needs an output for each of about 6000 characters.
- The best paper models need 8-16 GPUs and thousands of hours; the released LibriSpeech model is
  smaller (2 conv + 3 RNN layers, 45M parameters) and reaches 6.85% test-clean WER, above the
  paper's 5.33%.

## SiNND

```sinnd
import std.nn

layer ClippedReLU(x: [S...]; limit: float) -> (y: [S...]) {
    """`min(max(x, 0), limit)`, the nonlinearity of all layers."""
    y = min(max(x, 0.0), limit)
}

layer RecurrentCell(x: [N, H], h: [N, H]; limit: float) -> (next: [N, H]) {
    """Simple recurrent cell (paper Eq. 8) for an input that is already projected and normalized."""
    param weight: [H, H]
    param bias: [H]
    next = ClippedReLU(x + h * weight .+ bias; limit)
}

layer BidirectionalRNN(x: [N, T, D]; hidden: int, limit: float) -> (y: [N, T, 2hidden]) {
    """
    Bidirectional recurrent layer (paper §3.2): one input projection for both directions, batch
    normalization of the projection with statistics over all steps, and a recurrence in each
    direction.
    """
    u = BatchNorm(Linear(x, out=hidden, use_bias=false)')'
    h = zeros([N, hidden])
    forward = scan step in u, axis=1 {
        h = RecurrentCell(step, h; limit)
        yield h
    }
    h = zeros([N, hidden])
    backward = scan step in u, axis=1, reverse=true {
        h = RecurrentCell(step, h; limit)
        yield h
    }
    y = Concat(forward, backward, axis=2)
}

model DeepSpeech2(frames: [N, T, 161]; classes: int = 29, channels: int = 32, hidden: int = 2048,
                  layers: int = 3, limit: float = 24.0)
    -> (logits: [N, S, classes], text: [N, S]) {
    """
    Deep Speech 2 of PaddlePaddle for LibriSpeech. `frames` holds the normalized logarithmic
    spectrogram, one frame every 10 ms; `logits` scores the 28 characters and the blank (the last
    class) every 30 ms. `text` is the best (greedy) CTC path without repetitions and blanks; the
    places after the characters hold blanks.
    """
    let S = (T - 1) ÷ 3 + 1
    group "Convolutions over frequency and time" {
        x = Unsqueeze(frames', axis=1)                                       # [N, 1, 161, T]
        x = Conv(x, out=channels, kernel=(41, 11), stride=(2, 3), pad=(20, 5), use_bias=false)
        x = ClippedReLU(BatchNorm(x); limit)                                 # [N, C, 81, S]
        x = Conv(x, out=channels, kernel=(21, 11), stride=(2, 1), pad=(10, 5), use_bias=false)
        x = ClippedReLU(BatchNorm(x); limit)                                 # [N, C, 41, S]
    }
    y = Rearrange(x, [N, C, F, S], [N, S, (C, F)])
    for i in 0:layers {
        y = BidirectionalRNN(y; hidden, limit)
    }
    logits = Linear(y, out=classes)
    group "CTC decoding" {
        let blank = classes - 1
        path = ArgMax(logits, axis=2)
        before = Pad(path, pads=(0, 1, 0, 0), value=blank)[:, 0:S]
        kept = (path .!= blank) .& (path .!= before)
        # the n-th kept character goes to place n, all others to an extra place at the end
        place = Where(kept, CumSum(Where(kept, 1, 0), axis=1, exclusive=true), S)
        at = Stack(Expand(Unsqueeze(arange(N), axis=1), [N, S]), place, axis=2)
        blanks = Expand(arange(classes, start=blank), [N, S + 1])
        text = ScatterND(blanks, at, Where(kept, path, blank))[:, 0:S]
    }
}
```

- **Fidelity:** faithful to the released LibriSpeech model of PaddlePaddle, with greedy decoding. It
  differs from the paper's best model in the number of layers, the cap of the ReLU (24 instead of
  20) and the outputs of the two directions, which are concatenated instead of summed. Left out: the
  spectrogram, the lengths of the utterances in a batch, the beam search with the language model and
  the training.
- **Backward cell:** the backward direction has a recurrent cell of its own, as in the converted
  weights and in the code for them (`examples/other/1xt2x`). `BiRNNWithBN` of PaddleSpeech r0.1
  passes the forward cell to both directions.
- **Input:** 20 ms windows of 16 kHz audio (Hann) every 10 ms, scaled to -20 dB: the logarithm of
  the power spectral density plus `1e-14`, normalized with the mean and deviation of `mean_std.npz`.
- **Checked:** with the released weights and spectrograms of LibriSpeech recordings the logits
  differ by at most 3.6e-5 (range -40 to 65) from a transcription of the official code, and the
  greedy texts are equal. On 73 utterances of one speaker of dev-clean the greedy texts, without a
  language model, have 20.5% word errors.
- **Parameters:** 45,024,509, as in the released file, and 12,416 running means and variances.
- **Std ops:** `min`, `max`, `BatchNorm`, `Linear`, `zeros`, `Concat`, `Unsqueeze`, `Conv`,
  `Rearrange`, `ArgMax`, `Pad`, `Where`, `CumSum`, `Stack`, `Expand`, `arange`, `ScatterND`.
- **Local layers:** `ClippedReLU`, `RecurrentCell` and `BidirectionalRNN` (ONNX has no recurrent op
  with a clipped ReLU and a shared input projection in std).
- **ONNX:** exports with `sinnd-onnx`, 95 nodes and a `Scan` for each direction of each layer.

## References

- **Paper:** Dario Amodei et al., "Deep Speech 2: End-to-End Speech Recognition in English and
  Mandarin", ICML 2016. <https://arxiv.org/abs/1512.02595>
- **Code:** <https://github.com/PaddlePaddle/PaddleSpeech> (the model of the block in branch `r0.1`,
  `examples/other/1xt2x`)
- **Reference implementation:** <https://github.com/SeanNaren/deepspeech.pytorch>
- **Further reading:** Awni Hannun et al., "Deep Speech: Scaling up end-to-end speech recognition",
  2014. <https://arxiv.org/abs/1412.5567>
