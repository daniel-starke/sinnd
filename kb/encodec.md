---
name: EnCodec
aliases: [Encodec]
authors: [Alexandre Défossez, Jade Copet, Gabriel Synnaeve, Yossi Adi]
organization: [Meta AI]
published: 2022-10-24
field: audio
fields: [speech]
tags: [audio-codec, residual-vector-quantization, cnn, lstm, gan, streaming, transformer, compression]
parameters:
  EnCodec 24 kHz: 19.0M
  EnCodec 48 kHz: 17.0M
  Entropy model 24 kHz: 15.6M
  Entropy model 48 kHz: 9.0M
license: MIT
sinnd: faithful
---

# EnCodec

EnCodec is a neural audio codec: a convolutional encoder turns 24 kHz sound into 75 vectors per
second, residual vector quantization (RVQ) turns every vector into up to 32 indices of 10 bits, and
a decoder turns them back into sound. One model covers 1.5 to 24 kbps, runs about ten times faster
than real time on one CPU thread, and sounds better at 3 kbps than Opus at 12 kbps. Its indices
became the audio tokens of language models such as [VALL-E](vall-e.md) and [MusicGen](musicgen.md).

## Purpose and applications

Classic codecs such as Opus and EVS split the sound with hand-made transforms and drop what
listeners hardly notice; at a few kbps their quality breaks down. SoundStream (2021) learned
encoder, quantizer and decoder together with a discriminator. EnCodec keeps this design and changes
the training: a single kind of discriminator, a balancer for the losses, and an optional small
Transformer that makes the stream smaller still.

The paper evaluates speech, noisy speech and music at 24 kHz with one channel, and music at 48 kHz
with two (§4.1). Besides compression, the discrete indices are used as tokens: a language model
generates them and the decoder acts as the vocoder, for speech ([VALL-E](vall-e.md)), music
([MusicGen](musicgen.md)) and sound effects (AudioGen).

## Key innovations

- **Discriminators on complex spectrograms only** (§3.4): five equal networks see the real and
  imaginary parts of STFTs with windows of 2,048 to 128 samples. They replace the waveform and
  spectrogram discriminators of SoundStream (MUSHRA 77.5 instead of 62.9, Table 2); adding the
  multi-period discriminator of [HiFi-GAN](hifi-gan.md) gains little (79.0).
- **Loss balancer** (§3.4): the gradient of every loss with respect to the output is divided by its
  running norm, so a weight is the share of the loss in the total gradient and no longer depends on
  its scale.
- **Entropy coding with a small Transformer** (§3.3): 5 layers with 200 channels predict the indices
  of a frame from the frames before, all codebooks at once, and an arithmetic coder uses the
  probabilities. That saves 25 to 40% at 24 kHz (3 kbps become 1.9) and is still faster than real
  time.
- **Two variants of one network** (§3.1): causal convolutions with weight normalization for
  streaming, or symmetric padding, normalization over time and chunks of one second for the best
  quality.

Residual vector quantization, the training with a random number of codebooks and the SEANet
architecture come from SoundStream; EnCodec replaces two of its three residual units per block by an
LSTM.

## Architecture

Reference variant: the causal 24 kHz model. `T` is the number of samples, `F = ⌈T / 320⌉` the number
of frames.

| Stage | Operation | Output shape |
|---|---|---|
| Input | sound at 24 kHz | `[N, 1, T]` |
| Input convolution | kernel 7 | `[N, 32, T]` |
| Encoder blocks | 4 x (residual unit, ELU, convolution with stride 2, 4, 5, 8 and twice the channels) | `[N, 64, T/2]` to `[N, 512, F]` |
| Sequence model | 2 LSTM layers, added to their input | `[N, 512, F]` |
| Projection | ELU, convolution with kernel 7 | `[N, 128, F]` |
| Quantizer | up to 32 codebooks of 1,024 vectors, each for the rest of the one before | indices `[N, 32, F]` |
| Decoder | mirror image with transposed convolutions of stride 8, 5, 4, 2 | `[N, 1, 320 F]` |
| Output | cut to the length of the input | `[N, 1, T]` |

A **residual unit** has a convolution of width 3 to half the channels and one of width 1 back, each
after an ELU, next to a 1x1 convolution in place of the identity. (The paper gives both convolutions
the kernel 3; code and weights have 3 and 1.) Strided convolutions are twice as wide as their
stride. Padding mirrors the signal: in the causal model all of it stands before the first sample,
plus what the last window lacks at the end.

The **quantizer** takes the nearest vector of the first codebook, subtracts it, looks up the rest in
the second codebook and so on. The decoder gets the sum of the vectors. Fewer codebooks mean a lower
bitrate: each costs 75 x 10 = 750 bits per second.

The **48 kHz model** has two channels, 16 codebooks and 150 frames per second. It is not causal:
chunks of one second are divided by their loudness (root mean square of the mean of both channels),
coded by themselves and faded into each other over 10 ms. Every convolution is followed by a
normalization over channels and time (the paper calls it layer normalization, the code uses
`GroupNorm` with one group).

The **entropy model** adds the embeddings of the indices of the frame before (or of a special
token), normalizes them, adds sinusoidal positions and applies 5 post-norm Transformer layers with 8
heads, which look back 3.5 seconds; one linear layer per codebook gives the probabilities.

## Features

- **Bitrates:** 1.5, 3, 6, 12 or 24 kbps at 24 kHz with 2, 4, 8, 16 or 32 codebooks, and 3, 6, 12 or
  24 kbps at 48 kHz with 2, 4, 8 or 16. All use the same weights, since the training draws the
  number of codebooks at random.
- **Streaming:** the 24 kHz model gives 320 samples (13 ms) as soon as it got 320; the 48 kHz model
  waits for a second. Entropy coding adds 13 ms, because a frame needs a part of the next one.
- **Any length:** the network has no positions; only the entropy model has.
- **Weights:** both codecs and both entropy models are released with the official code, the codecs
  also on Hugging Face. A third model for 32 kHz music belongs to [MusicGen](musicgen.md).

## Compute and data

- **Training data:** clean speech from the DNS Challenge 4 and Common Voice, general sounds from
  AudioSet and FSD50K, music from Jamendo; the 48 kHz model sees music only. With probability 0.32
  an example is one piece from Jamendo, with 0.32 one from another set, with 0.24 a mixture of two
  and with 0.12 of three; a random gain between -10 and 6 dB and sometimes reverberation are applied
  (§4.1).
- **Training cost:** 300 epochs of 2,000 updates with 64 examples of one second, Adam with a
  learning rate of `3e-4`, `β1 = 0.5` and `β2 = 0.9`, on 8 A100 GPUs. Loss weights: 0.1 for the
  waveform, 1 for mel spectrograms, 3 each for the discriminator and its features (4 at 48 kHz)
  (§4.4).
- **Listening tests at 24 kHz (Table 1, MUSHRA):**

| Codec | Clean speech | Noisy speech | Music 1 | Music 2 |
|---|:--:|:--:|:--:|:--:|
| EnCodec 1.5 kbps | 49.2 | 41.3 | 68.2 | 66.5 |
| EnCodec 3 kbps | 67.0 | 62.5 | 89.6 | 87.8 |
| EnCodec 6 kbps | 83.1 | 69.4 | 92.9 | 91.3 |
| EnCodec 12 kbps | 90.6 | 80.1 | 91.8 | 92.9 |
| Lyra v2 6 kbps | 66.2 | 59.9 | 75.7 | 48.6 |
| EVS 9.6 kbps | 84.4 | 80.0 | 89.9 | 87.7 |
| Opus 12 kbps | 76.5 | 61.9 | 77.8 | 65.4 |
| Recording | 95.5 | 93.9 | 93.2 | 97.1 |

- **Stereo music at 48 kHz (Table 4):** MUSHRA 82.9 at 6 kbps (4.2 with entropy coding), 88.0 at 12
  kbps and 87.5 at 24 kbps, against 82.7 for MP3 at 64 kbps and 17.7 for Opus at 6 kbps.
- **Causal or not (Table 3, 6 kbps):** SI-SNR 6.67 dB and ViSQOL 4.35 for the causal model, 7.46 dB
  and 4.39 without causality.
- **Speed (Table 5, 6 kbps, one thread of a 2019 MacBook Pro):** encoder 9.8 and decoder 10.4 times
  faster than real time, 1.6 with entropy coding; at 48 kHz 6.8 and 5.1, with entropy coding 0.68
  and 0.66, slower than real time.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| SoundStream | 2021 | the predecessor: three residual units with dilations 1, 3 and 9 per block, no LSTM; waveform and STFT discriminators; 3 to 18 kbps | — |
| EnCodec 32 kHz | 2023 | for MusicGen: 64 channels, strides 4, 4, 5, 8 (50 frames per second), 4 codebooks of 2,048 vectors, not causal | [MusicGen](musicgen.md) |
| Improved RVQGAN (DAC) | 2023 | periodic activation `x + sin²(αx) / α`, lookup among normalized vectors with 8 channels, multi-period and multi-band STFT discriminators; 44.1 kHz at 8 kbps with 9 codebooks; 76M parameters | — |
| Vocos | 2023 | a decoder that predicts the spectrum of a frame instead of samples; also trained on EnCodec tokens | [F5-TTS](f5-tts.md) |
| Mimi | 2024 | Transformers around the quantizer, 12.5 frames per second at 1.1 kbps, a first codebook that follows the features of WavLM | [Moshi](moshi.md) |

## Lineage

- **Predecessors:** SoundStream (architecture, residual quantization), SEANet (encoder and decoder),
  [VQ-VAE](vq-vae.md) (learned codebooks), [Demucs](demucs.md) (LSTM between convolutions, by the
  same first author), [HiFi-GAN](hifi-gan.md) and MelGAN (discriminators for sound).
- **Successors:** the improved RVQGAN and Mimi as codecs; [VALL-E](vall-e.md), AudioGen and
  [MusicGen](musicgen.md) as language models over its indices.

## Strengths and weaknesses

### Strengths

- Better than Opus and Lyra v2 at a quarter to a half of their bitrate: averaged over the four test
  sets, 76.7 at 3 kbps against 70.4 for Opus at 12 and 62.6 for Lyra v2 at 6 kbps.
- One set of weights for all bitrates, and few enough computations for one CPU thread.
- Regular tokens at a fixed rate, whose first codebooks matter most, which suits language models.

### Weaknesses

- Speech needs more than music: at 3 kbps clean speech reaches 67.0, music 89.6 and 87.8; EVS at 9.6
  kbps is better on noisy speech than EnCodec at 6 (80.0 against 69.4).
- The entropy model costs most of the speed and saves less at high bitrates, since a small
  Transformer cannot model all codebooks together (§4.5).
- Coder and decoder must compute exactly the same probabilities; the authors round them to `1e-6`
  and leave more tests to practical use (§3.3).
- The training needs discriminators and a balancer. The authors of the improved RVQGAN find unused
  codebook entries and periodicity artifacts in such codecs.

## SiNND

```sinnd
import std.nn

layer PaddedConv(x: [N, C, T]; out: int, kernel: int, stride: int = 1, causal: bool,
                 norm: bool = false) -> (y: [N, out, cdiv(T, stride)]) {
    """
    Convolution whose padding mirrors the signal: all of it before the first step if `causal`,
    else half on each side, and at the end what the last window lacks. A signal that is too short
    to be mirrored is filled up with zeros before. `norm` normalizes each example over all
    channels and steps.
    """
    let total = kernel - stride
    let right = ifelse(causal, 0, total ÷ 2)
    let left = total - right
    let rest = -T % stride
    let zeros = max(0, max(left, right + rest) + 1 - T)
    h = Pad(Pad(x, pads=(0, 0, 0, 0, 0, zeros)), pads=(0, 0, left, 0, 0, right + rest),
            mode=:reflect)
    y = Conv(h[:, :, 0:T + total + rest]; out, kernel, stride)
    if norm {
        y = GroupNorm(y, groups=1)
    }
}

layer Upsample(x: [N, C, T]; out: int, stride: int, causal: bool, norm: bool)
    -> (y: [N, out, stride * T]) {
    """Transposed convolution, cut at the end if `causal`, else on both sides."""
    let left = ifelse(causal, 0, stride - stride ÷ 2)
    h = ConvTranspose(x; out, kernel=2 * stride, stride)
    if norm {
        h = GroupNorm(h, groups=1)
    }
    y = h[:, :, left:left + stride * T]
}

layer ResidualUnit(x: [N, C, T]; causal: bool, norm: bool) -> (y: [N, C, T]) {
    """Two convolutions through half the channels next to a 1x1 convolution."""
    h = PaddedConv(ELU(x), out=C ÷ 2, kernel=3; causal, norm)
    h = PaddedConv(ELU(h), out=C, kernel=1; causal, norm)
    y = PaddedConv(x, out=C, kernel=1; causal, norm) + h
}

layer ResidualLSTM(x: [N, C, T]) -> (y: [N, C, T]) {
    """Two LSTM layers over the steps; the input is added to their output."""
    h = LSTM(x', hidden=C).ys
    y = x + LSTM(h, hidden=C).ys'
}

layer Encoder(x: [N, A, T]; width: int, dim: int, strides: (int...), causal: bool, norm: bool)
    -> (z: [N, dim, _]) {
    """SEANet encoder: every block shortens the signal by its stride and doubles the channels."""
    h = PaddedConv(x, out=width, kernel=7; causal, norm)
    for i in 0:len(strides) {
        let stride = strides[i]
        h = ELU(ResidualUnit(h; causal, norm))
        h = PaddedConv(h, out=width * 2^(i + 1), kernel=2 * stride; stride, causal, norm)
    }
    z = PaddedConv(ELU(ResidualLSTM(h)), out=dim, kernel=7; causal, norm)
}

layer Decoder(z: [N, D, F]; channels: int, width: int, strides: (int...), causal: bool,
              norm: bool) -> (y: [N, channels, prod(strides) * F]) {
    """The mirror image of the encoder with transposed convolutions."""
    let blocks = len(strides)
    h = ResidualLSTM(PaddedConv(z, out=width * 2^blocks, kernel=7; causal, norm))
    for i in 0:blocks {
        let k = blocks - 1 - i
        h = Upsample(ELU(h), out=width * 2^k, stride=strides[k]; causal, norm)
        h = ResidualUnit(h; causal, norm)
    }
    y = PaddedConv(ELU(h), out=channels, kernel=7; causal, norm)
}

layer Codebook(x: [N, F, D]; entries: int) -> (y: [N, F, D], index: [N, F]) {
    """The nearest of `entries` learned vectors for every frame."""
    param table: [entries, D]
    distance = Sum(table .* table, axes=(1,)) .- 2.0 * (x * table')     # without the term of `x`
    index = ArgMin(distance, axis=2)
    y = Gather(table, index)
}

layer ResidualQuantizer(z: [N, D, F]; quantizers: int, entries: int)
    -> (y: [N, D, F], codes: [N, quantizers, F]) {
    """
    Residual vector quantization: every codebook takes the entry nearest to what the codebooks
    before it left over; the result is the sum of the entries.
    """
    rest = z'
    total = zeros_like(rest)
    indices = for i in 0:quantizers {
        (entry, index) = Codebook(rest; entries)
        rest = rest - entry
        total = total + entry
        yield index
    }
    y = total'
    codes = Stack(indices..., axis=1)
}

layer Codec(x: [N, A, T]; width: int, dim: int, strides: (int...), quantizers: int, entries: int,
            causal: bool, norm: bool) -> (y: [N, A, T], codes: [N, quantizers, _]) {
    """Encoder, quantizer and decoder; the output is cut to the length of the input."""
    z = Encoder(x; width, dim, strides, causal, norm)
    (q, codes) = ResidualQuantizer(z; quantizers, entries)
    y = Decoder(q; channels=A, width, strides, causal, norm)[:, :, 0:T]
}

model EnCodec(wave: [N, 1, T]; quantizers: int = 32, entries: int = 1024, width: int = 32,
              dim: int = 128, strides: (int...) = (2, 4, 5, 8))
    -> (y: [N, 1, T], codes: [N, quantizers, _]) {
    """
    The causal model for 24 kHz: 75 frames per second with one index of 10 bits per codebook.

    Args:
        quantizers: codebooks in use; 2, 4, 8, 16 and 32 give 1.5, 3, 6, 12 and 24 kbps.
        strides: steps of the encoder blocks; their product is the number of samples per frame.
    """
    (y, codes) = Codec(wave; width, dim, strides, quantizers, entries, causal=true, norm=false)
}

model EnCodecDecode(@dtype(:int64) codes: [N, quantizers, F]; quantizers: int = 32, entries: int = 1024,
                    width: int = 32, dim: int = 128, strides: (int...) = (2, 4, 5, 8))
    -> (wave: [N, 1, prod(strides) * F]) {
    """The receiver of `EnCodec`, or the vocoder of a language model: indices to 24 kHz sound."""
    z = zeros([N, F, dim])
    for i in 0:quantizers {
        z = z + Embedding(codes[:, i]; num=entries, dim)
    }
    wave = Decoder(z'; channels=1, width, strides, causal=true, norm=false)
}

model EnCodecStereo(wave: [N, 2, samples]; samples: int = 96000, chunk: int = 48000,
                    overlap: int = 480, quantizers: int = 16, entries: int = 1024,
                    width: int = 32, dim: int = 128, strides: (int...) = (2, 4, 5, 8))
    -> (y: [N, 2, samples], codes: [N, quantizers, _], scales: [N, _]) {
    """
    The model for 48 kHz music with two channels, which is not causal: chunks of one second are
    divided by their loudness, coded by themselves and faded into each other.

    Args:
        samples: length of the sound; the number of chunks depends on it.
        quantizers: codebooks in use; 2, 4, 8 and 16 give 3, 6, 12 and 24 kbps.
    """
    let codec = Codec(; width, dim, strides, quantizers, entries, causal=false, norm=true)
    let step = chunk - overlap
    # highest in the middle of a chunk
    fade = 0.5 - abs(arange(chunk + 1, start=1, step=1.0) / (chunk + 1) - 0.5)
    total = zeros([N, 2, samples])
    weight = zeros([samples])
    (codes, scales) = for i in 0:cdiv(samples, step) {
        let start = i * step
        let length = min(chunk, samples - start)
        let after = samples - start - length
        x = wave[:, :, start:start + length]
        mono = Mean(x, axes=(1,), keepdims=true)
        loudness = sqrt(Mean(mono .* mono, axes=(2,), keepdims=true)) + 1e-8
        (part, indices) = codec(x ./ loudness)
        total = total + Pad(part .* loudness .* fade[0:length], pads=(0, 0, start, 0, 0, after))
        weight = weight + Pad(fade[0:length], pads=(start, after))
        yield (indices, loudness[:, :, 0])
    }
    y = total ./ weight
    codes = Concat(codes..., axis=2)
    scales = Concat(scales..., axis=1)
}

model EnCodecEntropy(@dtype(:int64) codes: [N, quantizers, F]; quantizers: int = 32, entries: int = 1024,
                     dim: int = 200, layers: int = 5, heads: int = 8, context: int = 262)
    -> (p: [N, quantizers, F, entries], bits: [N, F]) {
    """
    The small Transformer for the entropy coding: from the frames before, it gives the
    probabilities of the indices of all codebooks at once. `bits` is the size of a frame after
    an ideal arithmetic coder.

    Args:
        context: how many frames a frame looks back, 3.5 seconds.
    """
    x = zeros([N, F, dim])
    for i in 0:quantizers {
        # 0 stands for "nothing before the first frame"
        x = x + Embedding(Pad(codes[:, i, 0:F - 1] + 1, pads=(0, 1, 0, 0)); num=entries + 1, dim)
    }
    x = LayerNorm(x) .+ SinusoidalPositions(arange(F, step=1.0); dim, order=:cos_sin, shift=1.0)
    ago = Unsqueeze(arange(F) + 1, axis=1) .- arange(F + 1)
    mask = Where((ago .>= 0) .& (ago .<= context), 0.0, -inf)
    for i in 0:layers {
        # an additional step of zeros in front, the empty memory of the streaming code
        h = MultiHeadAttention(x, Pad(x, pads=(0, 1, 0, 0, 0, 0)), mask; heads)
        x = LayerNorm(x + h)
        x = LayerNorm(x + MLP(x))
    }
    logits = for i in 0:quantizers {
        yield Linear(x, out=entries)
    }
    scores = Stack(logits..., axis=1)
    p = Softmax(scores)
    chosen = GatherElements(LogSoftmax(scores), Unsqueeze(codes, axis=3), axis=3)
    bits = -Sum(chosen, axes=(1, 3)) / log(2.0)
}

layer SpectrogramDiscriminator(wave: [N, A, T]; fft: int, width: int = 32)
    -> (logits: [N, 1, _, _]) {
    """
    Judges a complex spectrogram as an image of time and frequency, whose channels are the real
    and imaginary parts.
    """
    window = 0.5 - 0.5 * cos(arange(fft, step=1.0) * (2.0 * 3.141592653589793 / fft))   # Hann
    s = STFT(Rearrange(wave, [N, A, T], [(N, A), T, 1]), window; hop=fft ÷ 4)
    s = s ./ sqrt(Sum(window .* window))
    h = Rearrange(s, [(N, A), M, K, P], [N, (P, A), M, K])
    h = LeakyReLU(Conv(h, out=width, kernel=(3, 9), pad=:same), slope=0.2)
    for i in 0:3 {
        h = Conv(h, out=width, kernel=(3, 9), stride=(1, 2), dilation=(2^i, 1), pad=(2^i, 4))
        h = LeakyReLU(h, slope=0.2)
    }
    h = LeakyReLU(Conv(h, out=width, kernel=3, pad=:same), slope=0.2)
    logits = Conv(h, out=1, kernel=3, pad=:same)
}

model EnCodecDiscriminator(wave: [N, 1, T])
    -> (l2048: [N, 1, _, _], l1024: [N, 1, _, _], l512: [N, 1, _, _], l256: [N, 1, _, _],
        l128: [N, 1, _, _]) {
    """The only discriminator of the training: one network for each of five window lengths."""
    l2048 = SpectrogramDiscriminator(wave, fft=2048)
    l1024 = SpectrogramDiscriminator(wave, fft=1024)
    l512 = SpectrogramDiscriminator(wave, fft=512)
    l256 = SpectrogramDiscriminator(wave, fft=256)
    l128 = SpectrogramDiscriminator(wave, fft=128)
}
```

- **Fidelity:** faithful to the official code: `EnCodec` is the causal 24 kHz model, `EnCodecDecode`
  its receiver, `EnCodecStereo` the 48 kHz model with its chunks, `EnCodecEntropy` the Transformer
  for the entropy coding and `EnCodecDiscriminator` the discriminator with the five windows of the
  paper. The weights are those after the weight normalization. Left out: the arithmetic coder and
  the training (loss balancer, moving averages of the codebooks).
- **Length:** any length works, down to a single sample: like the official code, `PaddedConv` fills
  signals that are too short to be mirrored with zeros. `EnCodecStereo` needs the number of samples
  as a hyper-parameter, because it decides the number of chunks.
- **Checked:** against the package `encodec` 0.1.1 with the released weights. `EnCodec` at 24, 6 and
  1.5 kbps on speech, music, noise and pieces of 777, 5 and 1 samples: all indices of the longer
  sounds are equal, the output (within ±1.4) differs by at most 1.4e-4. For the pieces of 5 and 1
  samples the first index differs with the same sound, since the first codebook has several entries
  of zeros. `EnCodecStereo` on 700 to 120,000 samples of a song: equal indices, output within
  2.5e-5. `EnCodecEntropy`: probabilities within 3.8e-5, also against the frame-by-frame evaluation.
  `EnCodecDiscriminator` with random weights: within 8.9e-8.
- **Entropy coding:** by `bits`, a LibriSpeech sentence of 5.9 seconds would need 0.73, 1.68, 3.80,
  8.39 and 17.9 kbps instead of 1.5, 3, 6, 12 and 24.
- **Parameters:** `EnCodec` 19,041,121: encoder 7,423,472, codebooks 4,194,304, decoder 7,423,345.
  The released file has 23.3M numbers, with averages for the training of the codebooks.
  `EnCodecDecode` 11,617,649, `EnCodecStereo` 16,953,446, `EnCodecEntropy` 15,559,768 (8,986,584
  with `quantizers=16, context=525` at 48 kHz), `EnCodecDiscriminator` 471,685.
- **Std ops:** `Pad`, `zeros`, `Conv`, `GroupNorm`, `ConvTranspose`, `ELU`, `LSTM`, `Sum`, `ArgMin`,
  `Gather`, `zeros_like`, `Stack`, `Embedding`, `abs`, `arange`, `Mean`, `sqrt`, `Concat`,
  `LayerNorm`, `SinusoidalPositions`, `Unsqueeze`, `Where`, `MultiHeadAttention`, `MLP`, `Linear`,
  `Softmax`, `GatherElements`, `LogSoftmax`, `log`, `cos`, `STFT`, `Rearrange`, `LeakyReLU`.
- **Local layers:** `PaddedConv`, `Upsample`, `ResidualUnit`, `ResidualLSTM`, `Encoder`, `Decoder`,
  `Codebook`, `ResidualQuantizer`, `Codec` and `SpectrogramDiscriminator`.
- **ONNX:** all models export with `sinnd-onnx`: `EnCodec` with 954 nodes, `EnCodecDecode` with 361,
  `EnCodecStereo` with 1,548, `EnCodecEntropy` with 530, `EnCodecDiscriminator` with 205.

## References

- **Paper:** Alexandre Défossez, Jade Copet, Gabriel Synnaeve, Yossi Adi, "High Fidelity Neural
  Audio Compression", 2022. <https://arxiv.org/abs/2210.13438>
- **Code:** <https://github.com/facebookresearch/encodec>
- **Reference implementation:** `EncodecModel` in Hugging Face transformers,
  <https://huggingface.co/facebook/encodec_24khz>
- **Further reading:** Neil Zeghidour, Alejandro Luebs, Ahmed Omran, Jan Skoglund, Marco
  Tagliasacchi, "SoundStream: An End-to-End Neural Audio Codec", 2021,
  <https://arxiv.org/abs/2107.03312>; Rithesh Kumar, Prem Seetharaman, Alejandro Luebs, Ishaan
  Kumar, Kundan Kumar, "High-Fidelity Audio Compression with Improved RVQGAN", NeurIPS 2023,
  <https://arxiv.org/abs/2306.06546>
