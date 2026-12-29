---
name: Tacotron 2
aliases: [Tacotron2]
authors: [Jonathan Shen, Ruoming Pang, Ron J. Weiss, Mike Schuster, Navdeep Jaitly, et al.]
organization: [Google, University of California, Berkeley]
published: 2017-12-16
venue: ICASSP 2018
field: speech
fields: [audio, sequence]
tags: [text-to-speech, sequence-to-sequence, encoder-decoder, rnn, lstm, attention, location-sensitive-attention, convolutional, postnet, mel-spectrogram, teacher-forcing]
parameters:
  Tacotron 2 (NVIDIA LJSpeech): 28.2M
license: BSD-3-Clause (NVIDIA/tacotron2); no official code or weights from the paper authors
sinnd: faithful
---

# Tacotron 2

Tacotron 2 is an end-to-end text-to-speech system that predicts an 80-channel mel spectrogram from a
character sequence with a recurrent encoder-decoder and location-sensitive attention, and then turns
that spectrogram into a waveform with a modified WaveNet vocoder. It reached a mean opinion score of
4.53 on a 5-point scale, close to 4.58 for natural speech, and became the reference acoustic model
of neural speech synthesis.

## Purpose and applications

Text-to-speech systems were built from text analysis, acoustic models and separate waveform
vocoders, or trained end to end with regression on hand-engineered acoustic features. The first
Tacotron predicted linear-frequency spectrograms and reconstructed audio with Griffin-Lim phase
estimation, which introduced audible artifacts. Tacotron 2 chooses a compact intermediate
representation, a low-level mel spectrogram, and couples a sequence-to-sequence predictor with a
neural vocoder that consumes it directly (§2.1). The acoustic model learns pronunciation and prosody
from normalized character sequences without a lexicon, while the vocoder can be trained separately
on the predicted spectrograms.

The paper evaluates on an internal 24.6-hour single-speaker US English dataset and reports MOS near
human speech, a comparison on out-of-domain news headlines and ablations for the features, the
post-net and the vocoder depth (§3, Tables 1-4). Tacotron 2 became the baseline of later acoustic
models such as FastSpeech, and vocoders such as WaveGlow and HiFi-GAN were tested with its
spectrograms.

## Key innovations

- **Mel spectrogram as the acoustic intermediate** (§2.1): an 80-channel log-mel spectrogram
  computed from the waveform is smoother than raw samples and invariant to phase within a frame, so
  the acoustic model is easier to train with squared error, and a separate vocoder inverts it. With
  1,025 linear bands instead of 80 mel bands the MOS is about the same (4.510 and 4.526).
- **Location-sensitive attention** (§2.2): the decoder uses additive attention over encoder outputs
  and adds a convolution over the previous and cumulative attention weights as a location feature.
  This encourages the alignment to advance monotonically and prevents skipped or repeated input
  segments, building on the location-aware attention of Chorowski et al. (2015). The paper uses a
  31-wide convolution with 32 filters and 128-dimensional query, memory and location projections.
- **Autoregressive frame predictor with pre-net and stop token** (§2.2): a small two-layer pre-net
  (256 ReLU units, dropout 0.5) is an information bottleneck for the previous frame, which the
  authors found essential for learning the attention. Two 1024-unit LSTM layers with the attention
  context predict one mel frame and a scalar stop logit per step; generation stops at the first
  frame whose sigmoid exceeds 0.5, so the output length is learned rather than fixed.
- **Convolutional post-net** (§2.2, §3.3.3): five 1-D convolutions of width 5 with 512 filters,
  batch normalization and `tanh` predict a residual that is added to the decoder's mel output, using
  future and past context after the frame-by-frame recurrence. Removing it reduces MOS from 4.526 to
  4.429.
- **WaveNet conditioned on mel spectrograms** (§2.3): the vocoder is a 30-layer WaveNet with a
  10-component mixture of logistics output instead of a 256-way μ-law softmax, two upsampling layers
  for the 12.5 ms frame hop and 24 kHz audio. Conditioning on mel frames rather than linguistic
  features, durations and F0 cuts the vocoder size: 12 layers can reach MOS 4.481 and 24 layers
  4.547.

## Architecture

Reference variant: the paper's feature-prediction network, implemented in `NVIDIA/tacotron2` on
LJSpeech at 22.05 kHz: 148-symbol vocabulary (pad, hyphen, punctuation, upper and lower case letters
and 84 ARPAbet symbols prefixed with `@`), 512-dimensional character embeddings, three convolutional
layers of 512 filters and width 5, a bidirectional LSTM with 256 units per direction, a 1024-unit
attention LSTM and a 1024-unit decoder LSTM, a two-layer 256-unit pre-net, location-sensitive
attention of width 128 with 32 filters of width 31, and a five-layer 512-filter post-net. The paper
states 24.6 hours of speech from one professional female speaker and uses a 50 ms window with a 12.5
ms hop and an 80-channel mel filterbank; the NVIDIA configuration uses 22.05 kHz, a 1024-sample
window (46.4 ms), a 256-sample hop (11.6 ms), 80 mel channels from 0 to 8000 Hz and
`log(max(mel, 1e-5))` compression.

| Stage | Operation | Output shape |
|---|---|---|
| Input text | character ids over `vocab = 148` symbols | `[N, T]` |
| Character embedding | learned 512-dimensional vectors | `[N, T, 512]` |
| Encoder convolutions | 3 × 1-D convolution, 512 filters, width 5, BatchNorm, ReLU, dropout 0.5 | `[N, T, 512]` |
| Encoder BLSTM | forward and backward LSTM, 256 units each direction, concatenated | `[N, T, 512]` |
| Decoder pre-net | 2 × Linear(256, ReLU, no bias) with dropout 0.5 on the previous mel frame (zero go frame first) | `[N, 256]` per step |
| Attention RNN | `LSTMCell` on pre-net output and previous context | `[N, 1024]` per step |
| Location-sensitive attention | query and memory Linear to 128, location conv 2 → 32 (width 31) + Linear to 128, `v` Linear to 1, softmax over `T` | context `[N, 512]`, weights `[N, T]` |
| Decoder RNN | `LSTMCell` on attention state and attention context | `[N, 1024]` per step |
| Projection and stop | `Linear([dec_h; context])` to 80 mel values and `Linear` to one stop logit | `[N, S, 80]`, `[N, S]` |
| Post-net | 5 × 1-D convolution, 512 filters, width 5, BatchNorm, `tanh` except last, dropout 0.5, residual added | `[N, S, 80]` |
| Output | spectrogram and attention alignments | `[N, S, 80]`, `[N, S, T]` |

The encoder turns `T` input characters into memory `[N, T, 512]`. The decoder starts with zero
attention and recurrent states, zero previous attention weights and a zero go frame. At each
teacher-forced step it applies the pre-net to the previous ground-truth frame (or the go frame),
concatenates the previous attention context, updates the attention LSTM, computes the new
location-sensitive context over the encoder memory, concatenates context with the attention state
for the decoder LSTM, and projects the concatenation of decoder state and context to a mel frame and
a stop logit. The NVIDIA reference splits the two 1024-unit LSTMs of the paper into an attention
LSTM (768 → 1024, reading pre-net and previous context) and a decoder LSTM (1536 → 1024, reading
attention state and the new context), with attention computed between them; the block follows that
code. The paper describes a stack of two LSTM layers whose input is the concatenation of pre-net
output and the attention context vector.

Training minimizes the summed mean squared error before and after the post-net, in the reference
plus the binary cross-entropy of the stop token. The 1-D convolutions use dropout 0.5 and the LSTM
layers zoneout 0.1 in the paper (the reference applies dropout 0.1 to the two decoder LSTM hidden
states). At inference the predicted frame is fed back instead of the ground-truth frame, and
generation ends when the stop logit's sigmoid exceeds 0.5 or after 1000 frames. The pre-net dropout
stays active at inference, which gives the output some variation.

## Features

- **Input:** normalized character text mapped outside the graph to token ids over a 148-symbol
  vocabulary: `_` pad, `-`, `! ' ( ) , . : ; ?` and space, `A-Z`, `a-z`, and 84 CMU ARPAbet symbols
  prefixed with `@` (the reference text cleaner lowercases, expands numbers and abbreviations and
  transliterates to ASCII).
- **Output:** 80-channel log-mel spectrogram frames and the alignment. The vocoder reads the output
  of the post-net; a WaveNet of this kind is in the sheet [WaveNet](wavenet.md).
- **Length and alignment:** each decoder step predicts one frame (`n_frames_per_step = 1`); the
  encoder memory has the input length `T`. Alignment is learned without an explicit duration
  predictor.
- **Decoding:** autoregressive frame-by-frame generation; the stop token terminates at sigmoid > 0.5
  (maximum 1000 steps in the reference).
- **Pre-trained code and weights:** the paper authors released no code or weights.
  `NVIDIA/tacotron2` (BSD-3-Clause) is the reference implementation; NVIDIA publishes weights
  trained on LJSpeech. `keithito/tacotron` is an independent implementation of the first Tacotron.
- **Multi-speaker conditioning:** the paper's dataset is one speaker; speaker conditioning and
  multi-speaker embeddings are not part of the base Tacotron 2 model.

## Compute and data

- **Training data:** internal US English dataset of 24.6 hours of speech from a single professional
  female speaker (§3.1), with text normalized and digits spelled out (for example "16" as
  "sixteen"). The NVIDIA implementation trains on LJSpeech with the 148-symbol vocabulary; the
  WaveNet vocoder is trained separately on ground-truth-aligned predictions of the feature network.
- **Training cost:** the feature network uses batch size 64 on one GPU, Adam with β1 = 0.9, β2 =
  0.999, ε = 1e-6, learning rate 1e-3 decaying exponentially to 1e-5 after 50,000 iterations, L2
  weight 1e-6 and teacher forcing. The WaveNet vocoder uses batch size 128 across 32 GPUs with
  synchronous updates, Adam β1 = 0.9, β2 = 0.999, ε = 1e-8, fixed learning rate 1e-4, weight
  averaging decay 0.9999 and waveform targets scaled by 127.5. The paper does not report the
  training time. The model has 28,193,153 parameters in the NVIDIA LJSpeech configuration (28.2M).
- **Results:** Table 1 MOS (95% confidence interval): Tacotron 2 4.526 ± 0.066, ground truth 4.582 ±
  0.053, WaveNet with linguistic features 4.341 ± 0.051, concatenative 4.166 ± 0.091, Tacotron with
  Griffin-Lim 4.001 ± 0.087 and parametric 3.492 ± 0.096. A side-by-side test rates synthesized
  speech -0.270 ± 0.155 relative to ground truth, a small but significant preference for real
  speech. On the 100-sentence Deep Voice 3 test set the MOS is 4.354; on 37 news headlines it is
  4.148 ± 0.124 against 4.137 ± 0.128 for linguistic WaveNet. Manual error analysis of 100
  utterances finds 0 repeated words, 6 mispronunciations, 1 skipped word and 23 with unnatural
  prosody; end-point prediction fails once, on the input sentence with the most characters.
- **Ablations:** Table 2 (vocoder trained on predicted / ground-truth mels, synthesized from
  predicted / ground-truth mels): predicted/predicted 4.526 ± 0.066, predicted/ground-truth 4.449 ±
  0.060, ground-truth/predicted 4.362 ± 0.066, ground-truth/ground-truth 4.522 ± 0.055. Table 3: mel
  + WaveNet 4.526 ± 0.066, linear + WaveNet 4.510 ± 0.054, linear + Griffin-Lim 3.944 ± 0.091. Table
  4 (WaveNet layers / cycles / cycle size): 30/3/10 (6,139 samples, 255.8 ms) 4.526 ± 0.066, 24/4/6
  (505 samples, 21.0 ms) 4.547 ± 0.056, 12/2/6 (253 samples, 10.5 ms) 4.481 ± 0.059 and 30/30/1 (61
  samples, 2.5 ms) 3.930 ± 0.076; removing the post-net gives 4.429 ± 0.071.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Tacotron | 2017 | predecessor: encoder and post-processing with CBHG modules (convolution bank, highway network, bidirectional GRU), several frames per step, linear spectrogram and Griffin-Lim; MOS 3.82 | — |
| Tacotron 2 by NVIDIA | 2018 | LJSpeech at 22.05 kHz, 148 symbols with ARPAbet, attention between the two decoder LSTMs, dropout instead of zoneout; often used with the WaveGlow vocoder; the block follows it | — |
| Glow-TTS | 2020 | normalizing flow that generates all frames in parallel, monotonic alignment search instead of attention | — |
| FastSpeech and FastSpeech 2 | 2019, 2020 | transformer that generates all frames in parallel; a duration predictor replaces the attention, FastSpeech 2 adds pitch and energy | [FastSpeech](fastspeech.md) |
| VITS | 2021 | variational autoencoder with a flow and adversarial training from text to waveform | [VITS](vits.md) |

## Lineage

- **Predecessors:** Tacotron, [Seq2Seq](seq2seq.md) and [Bahdanau attention](bahdanau-attention.md)
  with the location features of Chorowski et al. (2015), [LSTM](lstm.md), [WaveNet](wavenet.md) as
  the vocoder.
- **Successors:** [FastSpeech](fastspeech.md), Glow-TTS, [VITS](vits.md) and
  [StyleTTS 2](styletts-2.md); the vocoders WaveGlow and [HiFi-GAN](hifi-gan.md) for the same mel
  spectrograms.

## Strengths and weaknesses

### Strengths

- MOS 4.526 against 4.582 for natural speech on the paper's evaluation, with a compact
  28.2M-parameter acoustic model and a separately trainable vocoder.
- Character-level input with no lexicon or pronunciation dictionary; location-sensitive attention
  rarely skips or repeats input (1 and 0 of 100 sentences).
- The mel representation is low-dimensional, smooth and easier to learn than linear spectrograms;
  the stop token learns the output length and the post-net improves mel quality.
- The design is modular: the acoustic model can be paired with different vocoders.

### Weaknesses

- The decoder is autoregressive over frames: each mel frame needs a full attention pass and two LSTM
  steps, so generation is sequential, unlike that of FastSpeech and flow models.
- The dropout of the pre-net is needed at inference: without it the reference does not find the end
  of the test sentence below.
- The model of the paper is trained on 24.6 hours of a single speaker, an internal dataset, and
  there are no official weights.
- Manual analysis still finds 23 of 100 utterances with unnatural prosody, 6 mispronunciations and
  one failed end-point prediction; pronunciation of names is a recurring error mode.
- The vocoder is a second autoregressive network, a WaveNet with 30 layers, which generates sample
  by sample.

## SiNND

```sinnd
import std.nn

layer ConvNorm(x: [N, C, T]; out: int, kernel: int) -> (y: [N, out, T]) {
    """Convolution over the characters or frames and batch normalization."""
    y = BatchNorm(Conv(x; out, kernel, pad=:same))
}

layer Encoder(@dtype(:int64) text: [N, T]; symbols: int, dim: int, convolutions: int, kernel: int)
    -> (memory: [N, T, dim]) {
    """Character embeddings, convolutions with ReLU and a bidirectional LSTM (paper §2.2)."""
    x = Embedding(text; num=symbols, dim)'
    for i in 0:convolutions {
        x = Dropout(ReLU(ConvNorm(x; out=dim, kernel)), p=0.5)
    }
    memory = LSTM(x', hidden=dim ÷ 2, direction=:bidirectional).ys
}

layer PreNet(frame: [N, M]; width: int, drop: bool) -> (y: [N, width]) {
    """
    Two layers with ReLU before the recurrent layers. Their dropout of one half also works at
    inference, which gives the speech some variation; `drop=false` leaves it out.
    """
    y = frame
    for i in 0:2 {
        y = ReLU(Linear(y, out=width, use_bias=false))
        if drop {
            y = Where(random_uniform_like(y) .< 0.5, 0.0, 2.0 * y)
        }
    }
}

layer LocationSensitiveAttention(s: [N, S], memory: [N, T, D], keys: [N, T, A],
                                 last: [N, T], total: [N, T]; filters: int, kernel: int)
    -> (context: [N, D], weights: [N, T]) {
    """
    Additive attention that also reads the weights of the last step and the sum of all earlier
    ones through a convolution, so that it moves forward through the text.
    """
    location = Conv(Stack(last, total, axis=1); out=filters, kernel, pad=:same, use_bias=false)
    query = Unsqueeze(Linear(s, out=A, use_bias=false), axis=1)
    energy = Tanh(query .+ Linear(location', out=A, use_bias=false) + keys)
    weights = Softmax(Linear(energy, out=1, use_bias=false)[:, :, 0], axis=1)
    context = (Unsqueeze(weights, axis=1) * memory)[:, 0]
}

layer DecoderStep(frame: [N, M], cells: [4, N, H], context: [N, D], last: [N, T], total: [N, T],
                  memory: [N, T, D], keys: [N, T, A]; prenet: int, filters: int, kernel: int,
                  drop: bool)
    -> (next_frame: [N, M], stop: [N], next_cells: [4, N, H], next_context: [N, D],
        weights: [N, T], next_total: [N, T]) {
    """
    One frame of the mel spectrogram from the frame before it: an LSTM whose state asks the
    attention, a second LSTM that reads the new context, and linear layers for the frame and for
    the logit of the stop token. `cells` holds the hidden and the cell state of both.
    """
    x = Concat(PreNet(frame; width=prenet, drop), context, axis=1)
    (h1, c1) = LSTMCell(x, cells[0], cells[1]; hidden=H)
    (next_context, weights) = LocationSensitiveAttention(h1, memory, keys, last, total; filters,
                                                         kernel)
    next_total = total + weights
    (h2, c2) = LSTMCell(Concat(h1, next_context, axis=1), cells[2], cells[3]; hidden=H)
    y = Concat(h2, next_context, axis=1)
    next_frame = Linear(y, out=M)
    stop = Linear(y, out=1)[:, 0]
    next_cells = Stack(h1, c1, h2, c2)
}

layer PostNet(mel: [N, S, M]; width: int, convolutions: int, kernel: int) -> (y: [N, S, M]) {
    """Convolutions with tanh that add a correction to the whole spectrogram."""
    h = mel'
    for i in 0:convolutions - 1 {
        h = Dropout(Tanh(ConvNorm(h; out=width, kernel)), p=0.5)
    }
    y = mel + Dropout(ConvNorm(h; out=M, kernel), p=0.5)'
}

model Tacotron2(@dtype(:int64) text: [N, T], frames: [N, S, 80]; symbols: int = 148,
                dim: int = 512, convolutions: int = 3, kernel: int = 5, prenet: int = 256,
                hidden: int = 1024, keys: int = 128, filters: int = 32,
                attention_kernel: int = 31, postnet: int = 512, post_convolutions: int = 5,
                drop: bool = false)
    -> (mel: [N, S, 80], stop: [N, S], alignment: [N, S, T]) {
    """
    Spectrogram prediction network of Tacotron 2 with the correct last frame at every step
    (teacher forcing). `mel[:, i]` and the logit `stop[:, i]` belong to the frame `frames[:, i]`,
    predicted from the ones before it.
    """
    memory = Encoder(text; symbols, dim, convolutions, kernel)
    k = Linear(memory, out=keys, use_bias=false)
    cells = zeros([4, N, hidden])
    context = zeros([N, dim])
    last = zeros([N, T])
    total = zeros([N, T])
    before = Pad(frames, pads=(0, 1, 0, 0, 0, 0))[:, 0:S]
    (coarse, stop, alignment) = scan frame in before, axis=1 {
        (y, halt, cells, context, last, total) = DecoderStep(frame, cells, context, last, total,
                                                             memory, k; prenet, filters,
                                                             kernel=attention_kernel, drop)
        yield (y, halt, last)
    }
    mel = PostNet(coarse; width=postnet, convolutions=post_convolutions, kernel)
}

model Tacotron2Synthesize(@dtype(:int64) text: [1, T]; symbols: int = 148, dim: int = 512,
                          convolutions: int = 3, kernel: int = 5, prenet: int = 256,
                          hidden: int = 1024, keys: int = 128, filters: int = 32,
                          attention_kernel: int = 31, postnet: int = 512,
                          post_convolutions: int = 5, drop: bool = true,
                          max_frames: int = 1000)
    -> (mel: [1, _, 80], alignment: [1, _, T]) {
    """
    The log-mel spectrogram for one text: every step reads the frame it has just predicted, until
    the probability of the stop token exceeds one half or for `max_frames` frames.
    """
    let step = DecoderStep(; prenet, filters, kernel=attention_kernel, drop)
    memory = Encoder(text; symbols, dim, convolutions, kernel)
    k = Linear(memory, out=keys, use_bias=false)
    cells = zeros([4, 1, hidden])
    context = zeros([1, dim])
    last = zeros([1, T])
    total = zeros([1, T])
    frame = zeros([1, 80])
    halt = zeros([1])
    (coarse, alignment) = while All(halt .<= 0.0), max=max_frames, axis=1 {
        (frame, halt, cells, context, last, total) = step(frame, cells, context, last, total,
                                                          memory, k)
        yield (frame, last)
    }
    mel = PostNet(coarse; width=postnet, convolutions=post_convolutions, kernel)
}
```

- **Fidelity:** faithful to `NVIDIA/tacotron2` with the weights for LJSpeech. The paper feeds the
  output of the pre-net and the context to a stack of two LSTM layers; NVIDIA computes the attention
  from the first layer and gives its context to the second one. Left out: the text normalization,
  the vocoder, padding masks and the training.
- **Dropout:** `Tacotron2Synthesize` draws the masks of the pre-net as the paper asks; `drop=false`
  leaves the dropout out. The other dropout layers do nothing at inference.
- **Checked:** with NVIDIA's weights the spectrograms, stop logits and alignments for given frames
  differ by at most 9.1e-6 (range -8.1 to -2.5 for the spectrogram) from a transcription of the
  official code. Generated spectrograms with the same dropout masks agree within 1e-5 in the
  alignment for the first 50 frames; then the rounding errors grow, since every frame is read again,
  and the number of frames can differ. For a sentence of 64 characters the synthesis stops after
  about 400 frames, and the Deep Speech 2 model of its [sheet](deepspeech.md) understands most of
  its words after Griffin-Lim ("quick brown fox jumps ... near the river bank").
- **Parameters:** 28,193,153, as in the released file: encoder 5,589,504, decoder 18,255,505,
  post-net 4,348,144.
- **Std ops:** `BatchNorm`, `Conv`, `Embedding`, `Dropout`, `ReLU`, `LSTM`, `Linear`, `Where`,
  `random_uniform_like`, `Stack`, `Unsqueeze`, `Tanh`, `Softmax`, `Concat`, `LSTMCell`, `zeros`,
  `Pad`, `All`.
- **Local layers:** `ConvNorm`, `Encoder`, `PreNet`, `LocationSensitiveAttention`, `DecoderStep` and
  `PostNet`.
- **ONNX:** both models export with `sinnd-onnx`: `Tacotron2` with 194 nodes and a `Scan`,
  `Tacotron2Synthesize` with 215 and a `Loop`. onnxruntime 1.32 has no opset 22 kernel for the
  random numbers, so export the synthesis with `--opset 21` or `-D drop=false` to run it there.

## References

- **Paper:** Jonathan Shen, Ruoming Pang, Ron J. Weiss, Mike Schuster, Navdeep Jaitly, Zongheng
  Yang, Zhifeng Chen, Yu Zhang, Yuxuan Wang, RJ Skerry-Ryan, Rif A. Saurous, Yannis
  Agiomyrgiannakis, Yonghui Wu, "Natural TTS Synthesis by Conditioning WaveNet on Mel Spectrogram
  Predictions", ICASSP 2018. <https://arxiv.org/abs/1712.05884>
- **Code:** none by the authors.
- **Reference implementation:** <https://github.com/NVIDIA/tacotron2>
- **Further reading:** - Yuxuan Wang et al., "Tacotron: Towards End-to-End Speech Synthesis", 2017.
  <https://arxiv.org/abs/1703.10135> - Jan Chorowski, Dzmitry Bahdanau, Dmitriy Serdyuk, KyungHyun
  Cho, Yoshua Bengio, "Attention-Based Models for Speech Recognition", 2015.
  <https://arxiv.org/abs/1506.07503> - Yi Ren et al., "FastSpeech: Fast, Robust and Controllable
  Text to Speech", 2019. <https://arxiv.org/abs/1905.09263> - Yi Ren et al., "FastSpeech 2: Fast and
  High-Quality End-to-End Text to Speech", 2020. <https://arxiv.org/abs/2006.04558> - Jaehyeon Kim,
  Sungwon Kim, Jungil Kong, Sungroh Yoon, "Glow-TTS: A Generative Flow for Text-to-Speech via
  Monotonic Alignment Search", 2020. <https://arxiv.org/abs/2005.11129> - Jaehyeon Kim, Jungil Kong,
  Juhee Son, "Conditional Variational Autoencoder with Adversarial Learning for End-to-End
  Text-to-Speech", 2021. <https://arxiv.org/abs/2106.06103>
