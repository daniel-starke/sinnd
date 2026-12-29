---
name: FastSpeech 2
aliases: [FastSpeech2, FastSpeech 2s]
authors: [Yi Ren, Chenxu Hu, Xu Tan, Tao Qin, Sheng Zhao, et al.]
organization: [Zhejiang University, Microsoft Research Asia, Microsoft Azure Speech]
published: 2020-06-08
venue: ICLR 2021
field: speech
fields: [audio, sequence]
tags: [transformer, cnn, text-to-speech, non-autoregressive, duration-predictor, pitch, mel-spectrogram]
parameters:
  FastSpeech 2: 27M
  FastSpeech 2s: 28M
  FastSpeech 2 (fairseq, LJSpeech): 41.2M
license: MIT (fairseq); no code or weights by the authors
sinnd: faithful
---

# FastSpeech 2

FastSpeech 2 turns phonemes into a mel spectrogram, all frames at once. It is trained on recordings
instead of the output of a teacher model and gets the duration, pitch and energy of the speech as
additional inputs, which it predicts itself at inference. It reaches a mean opinion score of 3.83
(recordings: 4.30), trains three times faster than FastSpeech and is 47.8 times faster than an
autoregressive Transformer.

## Purpose and applications

Autoregressive TTS models generate mel spectrograms frame by frame, which makes inference slow and
exposes the one-to-many mapping between text and speech: the same text can be spoken with different
durations, pitch and loudness. FastSpeech shortened inference with parallel prediction but relied on
a complicated teacher-student distillation pipeline, lost target variation in the distilled mel
spectrograms, and took durations from the teacher's attention maps (§1). FastSpeech 2 removes the
teacher: it trains directly on ground-truth mel spectrograms, extracts phoneme durations with
Montreal Forced Alignment, and conditionally adds duration, pitch and energy to the hidden sequence
through a variance adaptor (§2.2 and 2.3). The same inputs make the speech controllable: pitch,
energy and duration can be scaled at inference (Appendix E).

The paper evaluates FastSpeech 2 and its end-to-end variant FastSpeech 2s on LJSpeech (24 hours of
single-speaker English speech) for quality, training time and inference latency (§3). The model
needs a vocoder that turns the spectrogram into sound: Parallel WaveGAN in the paper,
[HiFi-GAN](hifi-gan.md) with the released weights used here. fairseq S², ESPnet and others provide
implementations and trained models.

## Key innovations

- **Variance adaptor with duration, pitch and energy** (§2.3, Figure 1b): three small predictors
  have the same structure, a two-layer 1-D convolutional network with ReLU, layer norm and dropout,
  but own weights. Durations are predicted in log domain and repeated by the length regulator; pitch
  and energy are quantized into 256 bins and added as learned embeddings to the hidden sequence.
  This gives the model the information that the text lacks; without pitch and energy the quality
  drops by 0.37 CMOS (Table 6).
- **Ground-truth training and MFA durations** (§2.2): the model is trained with ground-truth mel
  spectrograms and ground-truth phoneme durations extracted by Montreal Forced Alignment rather than
  teacher outputs, which avoids target information loss and improves duration accuracy (average
  boundary error 12.47 ms against 19.68 ms with the teacher, Table 5).
- **Frame-level pitch and energy conditioning** (§2.3): each mel frame's F0 is quantized on a log
  scale and energy uniformly, both mapped through 256-entry embeddings and added to the expanded
  phoneme hidden sequence. The paper predicts pitch in a CWT pitch-spectrogram domain with inverse
  CWT reconstruction (Appendix C), which beats direct pitch regression by 0.185 / 0.201 CMOS for
  FastSpeech 2 / 2s in the ablation (§3.2.3).
- **FastSpeech 2s waveform decoder** (§2.4): a non-causal dilated convolution decoder with
  transposed-convolution upsampling and adversarial training predicts waveform directly from text,
  at a small MOS cost (3.71 against 3.83 for FastSpeech 2, Table 1).

## Architecture

Reference variant: the model of fairseq S² for LJSpeech, whose weights are public. It has the sizes
of the paper (Appendix A): four feed-forward Transformer blocks in the encoder and four in the
decoder, width 256, 2 attention heads and convolutions with 1,024 channels, and predictors with two
convolutions of width 3 and 256 channels. `T` is the number of phonemes, `S` the number of frames of
256 samples (11.6 ms) at 22.05 kHz.

| Stage | Operation | Output shape |
|---|---|---|
| Input | phonemes of the ARPAbet, `sp` for pauses | `[N, T]` |
| Embedding | learned vectors plus sinusoidal positions with a learned factor | `[N, T, 256]` |
| Encoder | 4 blocks of self-attention and two convolutions over 9 phonemes | `[N, T, 256]` |
| Duration predictor | logarithm of the number of frames plus one | `[N, T]` |
| Pitch and energy | predict one value per phoneme, add the vector of its bin | `[N, T, 256]` |
| Length regulator | repeats every phoneme for its number of frames | `[N, S, 256]` |
| Decoder | positions again, 4 blocks as in the encoder | `[N, S, 256]` |
| Output | linear layer to the normalized log-mel spectrogram | `[N, S, 80]` |

A block normalizes after each residual sum: `LayerNorm(x + Attention(x))`, then
`LayerNorm(x + Conv(ReLU(Conv(x))))`. A predictor consists of two convolutions, each followed by
ReLU, layer norm and dropout, and a linear layer with one output per position. The energy predictor
reads the sequence with the pitch already added.

In the training, durations, pitch and energy of the recording take the place of the predictions,
which are trained with a squared error, while the spectrogram has an absolute error. At inference
the model rounds `exp(d) - 1` to the number of frames.

The implementations differ from the paper in three points. The paper adds pitch and energy per
frame, behind the length regulator; fairseq and FastPitch average both over each phoneme and add
them before it. The paper predicts the pitch contour as a wavelet spectrogram with 10 scales, from
which the inverse transform and a predicted mean and variance give the contour (Appendix C); the
implementations predict it directly, like version 1 of the paper. And the second convolution of a
block has width 1 in the paper but 9 in fairseq, which explains most of the 41.2M parameters.

## Features

- **Input and output:** phonemes, or characters, and an 80-band log-mel spectrogram. The conversion
  from text to phonemes and the vocoder are separate.
- **Parallel:** the whole spectrogram comes from one pass; its length follows from the predicted
  durations.
- **Control:** factors for duration, pitch and energy change the speed, the voice height and the
  loudness; the paper scales the pitch from 0.75 to 1.5 times.
- **No skipped words:** durations replace the attention between text and speech, so words are
  neither left out nor repeated, a known problem of autoregressive models (§1).
- **Weights:** fairseq S² has models for LJSpeech and for 200 speakers of Common Voice;
  `ming024/FastSpeech2` has models for LJSpeech, LibriTTS and AISHELL-3.

## Compute and data

- **Training data:** LJSpeech, 13,100 clips of one speaker (about 24 hours): 12,228 for training,
  349 for validation and 523 for testing, converted to phonemes with an open-source tool. The
  spectrograms have windows of 1,024 and hops of 256 samples at 22.05 kHz.
- **Training cost:** 17.02 hours on one NVIDIA V100: 160k steps with 48 sentences, Adam with
  `β1 = 0.9`, `β2 = 0.98`, `ε = 1e-9` and the learning rate schedule of the Transformer. FastSpeech
  needs 53.12 hours with its teacher, Transformer TTS 38.64. FastSpeech 2s takes 600k steps on two
  V100 with 6 sentences each (92.18 hours).
- **Results:** Table 1 MOS (95% confidence interval): ground truth 4.30 ± 0.07, ground truth mel +
  Parallel WaveGAN 3.92 ± 0.08, Tacotron 2 3.70 ± 0.08, Transformer TTS 3.72 ± 0.07, FastSpeech 3.68
  ± 0.09, FastSpeech 2 3.83 ± 0.08, FastSpeech 2s 3.71 ± 0.09. Table 2: with the vocoder it needs
  0.0195 seconds for a second of speech on a V100, 47.8 times less than Transformer TTS (FastSpeech
  48.5, FastSpeech 2s 51.8 times). Table 3 pitch statistics: ground truth σ 54.4, γ 0.836, K 0.977;
  FastSpeech 2 σ 54.1, γ 0.881, K 0.996, DTW 24.39; FastSpeech σ 50.8, γ 0.724, K -0.041, DTW 24.89.
  Table 4 energy MAE: FastSpeech 0.142, FastSpeech 2 0.131, FastSpeech 2s 0.133. Table 5: MFA
  boundary error 12.47 ms against 19.68 ms from the teacher, +0.195 CMOS for MFA durations. Table 6
  ablations (FastSpeech 2 / 2s CMOS): without energy -0.040 / -0.160, without pitch -0.245 / -1.130,
  without both -0.370 / -1.355; direct pitch regression instead of CWT -0.185 / -0.201; FastSpeech
  2s without the mel decoder in the training -0.285. fairseq S² reports a mel cepstral distortion of
  3.8 for its models of both FastSpeech 2 and Transformer TTS.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| FastSpeech | 2019 | six blocks of width 384 on both sides, durations from the attention of a teacher model and its spectrograms as targets; no pitch and energy | — |
| FastSpeech 2s | 2020 | a WaveNet-like decoder with 30 non-causal layers writes the waveform directly, trained against the discriminator of Parallel WaveGAN; the mel decoder is only used in the training | — |
| ming024/FastSpeech2 | 2020 | pitch and energy per phoneme or per frame, the post-net of Tacotron 2 behind the decoder | — |
| FastPitch | 2020 | concurrent: average pitch per symbol from one predictor, projected and added before the length regulator; durations from Tacotron 2 | — |
| Glow-TTS | 2020 | a normalizing flow makes the spectrogram from noise; finds the durations by itself with monotonic alignment search | — |
| VITS | 2021 | variational autoencoder with a flow and adversarial training, from phonemes to the waveform; random durations | [VITS](vits.md) |

## Lineage

- **Predecessors:** FastSpeech (feed-forward Transformer, duration predictor and length regulator),
  Transformer TTS (its teacher), [Transformer](transformer.md), [Tacotron 2](tacotron.md) (mel
  spectrograms as interface to the vocoder) and [WaveNet](wavenet.md) (waveform decoder of
  FastSpeech 2s).
- **Successors:** [VITS](vits.md) adopts the training on short windows of the latent sequence from
  FastSpeech 2s and is compared with it; [HiFi-GAN](hifi-gan.md) is a common vocoder for its
  spectrograms.

## Strengths and weaknesses

### Strengths

- Better rated than the autoregressive Tacotron 2 (3.70) and Transformer TTS (3.72) with the same
  vocoder (3.83), and 47.8 times faster than the latter.
- No teacher: a third of the training time of FastSpeech, and no loss of detail through the
  spectrograms of another model.
- Pitch, energy and durations are explicit, so the speech can be controlled, and their statistics
  are closer to those of recordings than with FastSpeech (Tables 3 and 4).

### Weaknesses

- The training needs an aligner for the durations and a pitch tracker; Glow-TTS and [VITS](vits.md)
  learn the alignment by themselves.
- The predictions are deterministic: a text is always spoken in the same way.
- Two stages: the vocoder is trained separately, and without the direct training on waveforms the
  quality is limited by it (recordings passed through the same vocoder reach 3.92). FastSpeech 2s
  avoids it at the cost of 0.12 points.
- No code or weights by the authors; the implementations differ in the points named above.

## SiNND

```sinnd
import std.nn

layer FFTBlock(x: [N, T, D], mask: [N, 1, 1, T]; heads: int, hidden: int, kernels: (int, int),
               p: float) -> (y: [N, T, D]) {
    """
    Feed-forward Transformer block of FastSpeech: self-attention and two convolutions over the
    neighboring positions in place of the usual feed-forward network, both normalized after the
    residual sum. `mask` hides the padding.
    """
    h = LayerNorm(x + MultiHeadAttention(x; mask=Expand(mask, [N, 1, T, T]), heads))
    c = Conv(ReLU(Conv(h', out=hidden, kernel=kernels[0], pad=:same)), out=D, kernel=kernels[1],
             pad=:same)
    y = LayerNorm(h + Dropout(c'; p))
}

layer Positions(x: [N, T, D], positions: [T], valid: [N, T]) -> (y: [N, T, D]) {
    """Adds sinusoids, scaled by a learned factor, to everything but the padding."""
    param alpha: [1]
    waves = SinusoidalPositions(positions + 2.0, dim=D, order=:sin_cos, shift=1.0)
    y = x + alpha .* Where(Unsqueeze(valid, axis=2), waves, 0.0)
}

layer VariancePredictor(x: [N, T, D]; hidden: int, kernel: int, p: float) -> (y: [N, T]) {
    """One value per position from two convolutions with ReLU, layer norm and dropout (§2.3)."""
    for i in 0:2 {
        x = Dropout(LayerNorm(ReLU(Conv(x'; kernel, out=hidden, pad=:same))'); p)
    }
    y = Linear(x, out=1)[:, :, 0]
}

layer VarianceEmbedding(x: [N, T, D], target: [N, T] = nothing; factor: float, bins: int,
                        range: (float, float), hidden: int, kernel: int, p: float)
    -> (y: [N, T, D], value: [N, T]) {
    """
    Predicts pitch or energy and adds the learned vector of its bin; the training uses the
    `target` instead of the prediction. `range` holds the first and the last of the equally spaced
    borders between the bins.
    """
    value = factor * VariancePredictor(x; hidden, kernel, p)
    if isnothing(target) {
        known = value
    } else {
        known = target
    }
    let step = (range[1] - range[0]) / (bins - 2)
    borders = range[0] + step * arange(bins - 1, step=1.0)
    bin = Sum(Where(Unsqueeze(known, axis=2) .> borders, 1, 0), axes=(2,))
    y = x + Embedding(bin; num=bins, dim=D)
}

layer LengthRegulator(durations: [N, T]; max_frames: int)
    -> (repeat: [N, _, T], frames: [_], valid: [N, _]) {
    """
    The matrix that repeats the vector of every phoneme for its number of frames. The longest
    speech of the batch gives the number of frames, shorter ones are filled up with zeros.
    """
    ends = CumSum(durations, axis=1)
    frames = Unique(min(arange(max_frames, step=1.0), Max(ends) - 1.0)).values  # 0, 1, 2, ...
    now = Unsqueeze(frames, axis=1)
    spoken = (Unsqueeze(ends - durations, axis=1) .<= now) .& (now .< Unsqueeze(ends, axis=1))
    repeat = Where(spoken, 1.0, 0.0)
    valid = Any(spoken, axes=(2,))
}

layer AcousticModel(@dtype(:int64) text: [N, T], durations: [N, T] = nothing, pitch = nothing,
                    energy = nothing; symbols: int, mels: int, dim: int, layers: int,
                    heads: int, hidden: int, kernels: (int, int), level: enum(:phoneme, :frame),
                    bins: int, pitch_range: (float, float), energy_range: (float, float),
                    pace: float = 1.0, pitch_factor: float = 1.0, energy_factor: float = 1.0,
                    max_frames: int, pad: int, p: float = 0.1, predictor_p: float = 0.5)
    -> (mel: [N, _, mels], log_durations: [N, T], pitches: [N, _],
        energies: [N, _], valid: [N, _]) {
    """
    Encoder, variance adaptor and decoder. What is not given as a target is predicted; `level`
    says whether pitch and energy belong to phonemes or to frames.
    """
    let predictor = VariancePredictor(; hidden=dim, kernel=3, p=predictor_p)
    spoken = text .!= pad
    group "Encoder" {
        x = Positions(Embedding(text; num=symbols, dim), arange(T, step=1.0), spoken)
        mask = Where(Unsqueeze(Unsqueeze(spoken, axis=1), axis=1), 0.0, -inf)
        for i in 0:layers {
            x = FFTBlock(x, mask; heads, hidden, kernels, p)
        }
    }
    group "Variance adaptor" {
        log_durations = predictor(x)
        if isnothing(durations) {
            count = Where(spoken, max(round((exp(log_durations) - 1.0) * pace), 0.0), 0.0)
        } else {
            count = durations
        }
        (repeat, frames, valid) = LengthRegulator(count; max_frames)
        if level == :frame {
            x = repeat * x
        }
        (x, pitches) = VarianceEmbedding(x, pitch; factor=pitch_factor, bins, range=pitch_range,
                                         hidden=dim, kernel=3, p=predictor_p)
        (x, energies) = VarianceEmbedding(x, energy; factor=energy_factor, bins,
                                          range=energy_range, hidden=dim, kernel=3, p=predictor_p)
        if level == :phoneme {
            x = repeat * x
        }
    }
    group "Decoder" {
        x = Positions(x, frames, valid)
        mask = Where(Unsqueeze(Unsqueeze(valid, axis=1), axis=1), 0.0, -inf)
        for i in 0:layers {
            x = FFTBlock(x, mask; heads, hidden, kernels, p)
        }
        mel = Linear(x, out=mels)
    }
}

model FastSpeech2(@dtype(:int64) text: [N, T], durations: [N, T], pitch: [N, T], energy: [N, T];
                  symbols: int = 75, mels: int = 80, dim: int = 256, layers: int = 4,
                  heads: int = 2, hidden: int = 1024, kernels: (int, int) = (9, 9),
                  bins: int = 256,
                  pitch_range: (float, float) = (-4.660287183665281, 5.733940816898645),
                  energy_range: (float, float) = (-4.9544901847839355, 3.2244551181793213),
                  max_frames: int = 4096, pad: int = 1)
    -> (mel: [N, _, mels], log_durations: [N, T], pitches: [N, T],
        energies: [N, T]) {
    """
    FastSpeech 2 in the training: the durations in frames, the pitch and the energy of the
    recording take the place of the predictions, which are learned at the same time.
    """
    (mel, log_durations, pitches, energies, _) = AcousticModel(
        text, durations, pitch, energy; symbols, mels, dim, layers, heads, hidden, kernels,
        level=:phoneme, bins, pitch_range, energy_range, max_frames, pad)
}

model FastSpeech2Synthesize(@dtype(:int64) text: [N, T]; symbols: int = 75, mels: int = 80,
                            dim: int = 256, layers: int = 4, heads: int = 2, hidden: int = 1024,
                            kernels: (int, int) = (9, 9),
                            level: enum(:phoneme, :frame) = :phoneme, bins: int = 256,
                            pitch_range: (float, float) = (-4.660287183665281, 5.733940816898645),
                            energy_range: (float, float) = (-4.9544901847839355, 3.2244551181793213),
                            pace: float = 1.0, pitch_factor: float = 1.0,
                            energy_factor: float = 1.0, max_frames: int = 4096, pad: int = 1)
    -> (mel: [N, _, mels], lengths: [N]) {
    """
    The log-mel spectrograms for phonemes, filled up with the token `pad`; `lengths` counts the
    frames of each. `pace` stretches the durations, the other factors scale pitch and energy.
    """
    state mean: [mels]
    state deviation: [mels]
    """Statistics of the training spectrograms, which the network predicts normalized."""
    (y, _, _, _, valid) = AcousticModel(
        text; symbols, mels, dim, layers, heads, hidden, kernels, level, bins, pitch_range,
        energy_range, pace, pitch_factor, energy_factor, max_frames, pad)
    mel = y .* deviation .+ mean
    lengths = Sum(Where(valid, 1, 0), axes=(1,))
}
```

- **Fidelity:** faithful to the FastSpeech 2 of fairseq v0.12.2 with the weights
  `facebook/fastspeech2-en-ljspeech`. `FastSpeech2` is the network in the training, with the values
  of the recording as inputs; `FastSpeech2Synthesize` predicts them and returns spectrograms that a
  vocoder such as [HiFi-GAN](hifi-gan.md) can read. `level=:frame` and `kernels=(9, 1)` give the
  order and the convolutions of the paper. Left out: its wavelet transform of the pitch, FastSpeech
  2s, the vectors for speakers and the losses.
- **Checked:** with the released weights, the spectrograms differ by at most 1.7e-5 (values from -11
  to 0.8) from a transcription of the fairseq code: for given and for predicted durations, for a
  batch of two texts of different length, with changed factors and with `level=:frame`. The sentence
  "The quick brown fox jumps over the lazy dog near the river bank" gives 329 frames; after HiFi-GAN
  with the weights of the same release, [Whisper](whisper.md) Base understands all words but one
  ("brain" for "brown").
- **Parameters:** 41,228,373, as in the released file: 8 blocks with 4,984,064 each, 3 predictors
  with 395,009, two tables with 65,536 for the bins, 19,200 for 75 symbols, 20,560 for the output
  layer and 2 factors of the positions. With `kernels=(9, 1)` a block has 2,886,912. The 27M of the
  paper cannot be derived from its description.
- **Length:** `LengthRegulator` counts the frames with `Unique`, whose number of results depends on
  the values, so the output is as long as the longest speech of the batch (up to `max_frames`).
- **Std ops:** `LayerNorm`, `MultiHeadAttention`, `Expand`, `Conv`, `ReLU`, `Dropout`,
  `SinusoidalPositions`, `Where`, `Unsqueeze`, `Linear`, `arange`, `Sum`, `Embedding`, `CumSum`,
  `Unique`, `min`, `Max`, `Any`, `max`, `round`, `exp`.
- **Local layers:** `FFTBlock`, `Positions`, `VariancePredictor`, `VarianceEmbedding`,
  `LengthRegulator` and `AcousticModel`.
- **ONNX:** both models export with `sinnd-onnx`: `FastSpeech2` with 307 nodes,
  `FastSpeech2Synthesize` with 317.

## References

- **Paper:** Yi Ren, Chenxu Hu, Xu Tan, Tao Qin, Sheng Zhao, Zhou Zhao, Tie-Yan Liu, "FastSpeech 2:
  Fast and High-Quality End-to-End Text to Speech", ICLR 2021. <https://arxiv.org/abs/2006.04558>
- **Code:** none by the authors; audio samples at <https://speechresearch.github.io/fastspeech2/>
- **Reference implementation:**
  <https://github.com/facebookresearch/fairseq/tree/v0.12.2/examples/speech_synthesis>, weights at
  <https://huggingface.co/facebook/fastspeech2-en-ljspeech>;
  <https://github.com/ming024/FastSpeech2>
- **Further reading:** Yi Ren et al., "FastSpeech: Fast, Robust and Controllable Text to Speech",
  NeurIPS 2019, <https://arxiv.org/abs/1905.09263>; Adrian Łańcucki, "FastPitch: Parallel
  Text-to-speech with Pitch Prediction", ICASSP 2021, <https://arxiv.org/abs/2006.06873>; Changhan
  Wang et al., "fairseq S^2: A Scalable and Integrable Speech Synthesis Toolkit", EMNLP 2021 System
  Demonstrations, <https://arxiv.org/abs/2109.06912>; Jaehyeon Kim et al., "Glow-TTS: A Generative
  Flow for Text-to-Speech via Monotonic Alignment Search", NeurIPS 2020,
  <https://arxiv.org/abs/2005.11129>
