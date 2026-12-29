---
name: StyleTTS 2
authors: [Yinghao Aaron Li, Cong Han, Vinay S. Raghavan, Gavin Mischler, Nima Mesgarani]
organization: [Columbia University]
published: 2023-06-13
venue: NeurIPS 2023
field: speech
fields: [audio]
tags: [text-to-speech, diffusion, style, gan, adaptive-instance-normalization, duration-prediction, lstm, transformer, vocoder, istft, zero-shot]
parameters:
  StyleTTS 2 (LJ Speech, synthesis): 102.7M
  StyleTTS 2 (LibriTTS, synthesis): 134.8M
license: MIT (code), own terms (weights)
sinnd: faithful
---

# StyleTTS 2

StyleTTS 2 turns phonemes into sound without a spectrogram in between. A small diffusion model draws
a single vector that holds the style of the whole sentence, and everything else is computed in one
pass. With a large speech model as a discriminator in the training, American listeners preferred its
speech to the recordings of LJ Speech.

## Purpose and applications

Speech for the same text can sound in many ways. Models that regress a spectrogram average over
them, and models that run diffusion over the whole sound are slow. The predecessor StyleTTS
describes the manner of speaking by a vector taken from a recording. StyleTTS 2 draws this vector to
fit the text, so no recording is needed, and trains all parts together up to the waveform.

It serves for speech synthesis with one or many voices, and for the voice of a speaker from a few
seconds of sound. Kokoro, a small open model, uses its architecture.

## Key innovations

- **Style diffusion** (§3.2.2): a Transformer with 3 layers denoises one vector of 256 numbers per
  sentence, guided by the text. Five noise levels are enough, and the cost does not grow with the
  length of the sound.
- **Speech language model as discriminator** (§3.2.3): WavLM, pre-trained on 94,000 hours and
  frozen, with a small convolutional network on top judges the sound. Since this needs no recording
  of the same text, texts from outside the training data can be used as well.
- **Differentiable durations** (§3.2.4): phonemes are spread over the frames with smooth weights in
  the training, so that the discriminator also teaches the durations. At synthesis every phoneme is
  simply repeated.
- **Training up to the waveform** (§3.2.1): the decoder writes sound directly, with a HiFi-GAN or an
  iSTFTNet as its last part, and separate encoders give the style of the voice and of the prosody.

## Architecture

Reference variant: the model for LJ Speech. `T` is the number of phonemes and `F` the number of
frames of 25 ms.

| Stage | Operation | Output shape |
|---|---|---|
| Text | phonemes in the international alphabet with stress marks and punctuation | `[1, T]` |
| PL-BERT | 12 layers with shared weights, pre-trained on phonemes | `[1, T, 768]` |
| Style | diffusion with 4 steps of a second-order solver, two calls each | `[1, 256]` |
| Durations | 3 bidirectional LSTM layers with adaptive normalization, a fourth one, sum of 50 gates | `[1, T]` |
| Prosody | phonemes repeated for their frames, LSTM, 3 residual blocks each for pitch and energy | `[1, 2F]` twice |
| Acoustic text | 3 convolutions and a bidirectional LSTM on the phonemes, repeated for their frames | `[1, 512, F]` |
| Decoder | 5 residual blocks over text, pitch and energy; the last doubles the length | `[1, 512, 2F]` |
| Vocoder | 2 upsampling blocks (10 and 6 times) with a source of sines at the predicted pitch | `[1, 128, 120F + 1]` |
| Sound | spectrum of 11 bins, inverse Fourier transform with a hop of 5 samples | `[1, 600F]` |

One half of the **style** is used by the decoder and the vocoder (the voice), the other half by the
predictors of durations, pitch and energy (the prosody). It enters every block by adaptive instance
normalization (AdaIN).

The **harmonic source** is a sum of 9 sines at multiples of the pitch for voiced frames and noise
for the others. It is added in every upsampling block of the vocoder, for iSTFTNet as magnitudes and
phases of its spectrum.

The model for **many speakers** (LibriTTS) reads the style of a recording with two convolutional
encoders. The diffusion knows this style, and the program mixes both: 30% of the drawn and 70% of
the read voice, 70% of the drawn and 30% of the read prosody. Its vocoder is a HiFi-GAN with 4
upsampling blocks (10, 5, 3 and 2 times).

## Features

- **Input:** phonemes, 178 symbols in all; for the second model also a recording at 24 kHz.
- **Output:** sound at 24 kHz; every call draws a new style.
- **Control:** the share of the drawn style, the noise steps and guidance, which makes the style
  follow the text more, for example more emotional. Styles of consecutive sentences can be mixed for
  long texts.
- **Speed:** 0.0185 seconds per second of speech, VITS 0.0599 (Table 4).
- **Weights:** for LJ Speech and LibriTTS. Their terms demand that listeners are told that the
  speech is synthetic, unless the speaker has agreed.

## Compute and data

- **Training data:** LJ Speech (13,100 clips, 24 hours, one speaker), VCTK (44,000 clips, 109
  speakers) or LibriTTS (245 hours, 1,151 speakers), at 24 kHz; PL-BERT was trained on the English
  Wikipedia.
- **Training:** the acoustic parts for 100, 50 and 30 epochs, then all together for 60, 40 and 25,
  with batches of 16 on four A40 GPUs (§4.1).
- **Direct comparison (Table 1):** on LJ Speech +0.28 against the recordings (p = 0.021) and +1.07
  against NaturalSpeech; on VCTK -0.02 against the recordings and +0.45 against VITS.
- **Ratings on LJ Speech (Table 2):** 3.83 of 5 (recordings 3.81, JETS 3.57, VITS 3.34); for texts
  of another kind 3.87 (3.70, 3.21, 3.21).
- **Unseen speakers, 3 seconds of sound (Tables 1 and 3):** naturalness 4.15 and similarity 4.03
  (recordings 4.60 and 4.35). Against [VALL-E](vall-e.md), which had 250 times more data, +0.67 for
  naturalness and -0.47 for similarity.
- **What the parts give (Table 5):** without style diffusion -0.46, without the prosodic style
  encoder -0.35, without WavLM -0.32, without the differentiable durations -0.21.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| StyleTTS | 2022 | style only from a recording, a separate vocoder, training in two stages | — |
| StyleTTS 2 for VCTK and LibriTTS | 2023 | style encoders for recordings, HiFi-GAN as the last part | — |
| Kokoro | 2025 | 82M parameters, without diffusion and style encoders: a fixed vector per voice; 54 voices in 8 languages, trained for about 1,000 dollars | — |

## Lineage

- **Predecessors:** StyleTTS (style vectors, decoder and predictors), [HiFi-GAN](hifi-gan.md) and
  iSTFTNet (the vocoders), [StyleGAN](stylegan.md) (AdaIN), [ALBERT](albert.md) (PL-BERT has its
  architecture), [VITS](vits.md) (training from text to sound in one piece), WavLM (a relative of
  [HuBERT](hubert.md)).
- **Successors:** Kokoro.

## Strengths and weaknesses

### Strengths

- Rated as natural as recordings for one speaker and for the 109 speakers of VCTK.
- Diffusion at the cost of one vector: fast, and still varied (Table 4).
- Does not lose quality on texts that are unlike the training data.
- Copies a voice after training on only 245 hours.

### Weaknesses

- Needs a phonemizer, PL-BERT and, for the training, an aligner and a pitch extractor, for each
  language.
- Copies voices less closely than VALL-E, and is less good with thousands of speakers and noisy
  recordings (§6).
- Many parts and losses, which are trained in two stages.
- The advantage over the recordings of LJ Speech may come from these: they are sentences cut out of
  books (§5.1).

## SiNND

```sinnd
import std.nn

layer AlbertLayer(x: [N, T, D]; heads: int, hidden: int) -> (y: [N, T, D]) {
    """Attention and a feed-forward network, each normalized after its residual."""
    x = LayerNorm(x + MultiHeadAttention(x; heads), eps=1e-12)
    y = LayerNorm(x + Linear(GELU(Linear(x, out=hidden), approximate=:tanh), out=D), eps=1e-12)
}

layer PLBERT(@dtype(:int64) text: [N, T]; symbols: int, embed: int = 128, dim: int = 768,
             layers: int = 12, heads: int = 12, hidden: int = 2048, positions: int = 512)
    -> (y: [N, T, dim]) {
    """A language model on phonemes, trained on text alone: ALBERT, whose layers share all weights."""
    param segments: [2, embed]
    x = Embedding(text; num=symbols, dim=embed) .+ Embedding(arange(T); num=positions, dim=embed)
    x = Linear(LayerNorm(x .+ segments[0], eps=1e-12), out=dim)
    let shared = AlbertLayer(; heads, hidden)
    for i in 0:layers {
        x = shared(x)
    }
    y = x
}

layer TextEncoder(@dtype(:int64) text: [N, T]; symbols: int, dim: int, layers: int = 3)
    -> (y: [N, T, dim]) {
    """Acoustic text encoder: what the phonemes sound like, without their prosody."""
    x = Embedding(text; num=symbols, dim)
    for i in 0:layers {
        x = LeakyReLU(LayerNorm(Conv(x', out=dim, kernel=5, pad=:same)'), slope=0.2)
    }
    y = LSTM(x; hidden=dim / 2, direction=:bidirectional).ys
}

layer Hann(; size: int) -> (y: [size]) {
    """Periodic Hann window."""
    y = 0.5 - 0.5 * cos(arange(size, step=1.0) * (2.0 * 3.141592653589793 / size))
}

layer LogMel(wave: [N, W]; mels: int = 80, rate: float = 16000.0, fft: int = 2048,
             length: int = 1200, hop: int = 300) -> (mel: [N, mels, W ÷ hop + 1]) {
    """
    Logarithms of the energies in triangular bands of the mel scale. The official code computes the
    bands for 16 kHz, although the sound has 24 kHz.
    """
    window = Pad(Hann(size=length), pads=((fft - length) / 2, (fft - length) / 2))
    x = Pad(wave, pads=(0, fft / 2, 0, fft / 2), mode=:reflect)
    s = STFT(Unsqueeze(x, axis=2), window; hop)
    power = Sum(s .* s, axes=(3,))
    let top = 2595.0 * log(1.0 + rate / 1400.0) / log(10.0)             # half the rate in mel
    edges = 700.0 * (exp(arange(mels + 2, step=1.0) * (top / (mels + 1) * log(10.0) / 2595.0)) - 1.0)
    f = Unsqueeze(arange(fft / 2 + 1, step=1.0) * (rate / fft), axis=1)
    rise = (f .- edges[0:mels]) ./ (edges[1:mels + 1] - edges[0:mels])
    fall = (edges[2:mels + 2] .- f) ./ (edges[2:mels + 2] - edges[1:mels + 1])
    mel = (log(power * max(min(rise, fall), 0.0) + 1e-5)' + 4.0) / 4.0
}

layer DownBlock(x: [N, C, F, T]; out: int) -> (y: [N, out, _, _]) {
    """Residual block of the style encoder that halves both sides of the spectrogram."""
    h = Conv(LeakyReLU(x, slope=0.2), out=C, kernel=3, pad=:same)
    h = Conv(h, out=C, kernel=3, stride=2, pad=1, groups=C)
    h = Conv(LeakyReLU(h, slope=0.2); out, kernel=3, pad=:same)
    skip = x
    if C != out {
        skip = Conv(x; out, kernel=1, use_bias=false)
    }
    skip = AvgPool(Pad(skip, pads=(0, 0, 0, 0, 0, 0, 0, T % 2), mode=:edge), kernel=2)
    y = (h + skip) / sqrt(2.0)
}

layer StyleEncoder(mel: [N, F, T]; out: int, widths: (int...) = (64, 128, 256, 512, 512))
    -> (y: [N, out]) {
    """The style of a recording as a single vector."""
    x = Conv(Unsqueeze(mel, axis=1), out=widths[0], kernel=3, pad=:same)
    for width in widths[1:end] {
        x = DownBlock(x, out=width)
    }
    x = Conv(LeakyReLU(x, slope=0.2), out=widths[-1], kernel=5)
    y = Linear(LeakyReLU(GlobalAvgPool(x), slope=0.2); out)
}

layer StyleLayerNorm(x: [N, T, D], style: [N, S] = nothing) -> (y: [N, T, D]) {
    """Layer normalization, whose scale and shift come from the style if there is one."""
    if isnothing(style) {
        y = LayerNorm(x)
    } else {
        (scale, shift) = Split(Unsqueeze(Linear(style, out=2D), axis=1), (D, D), axis=2)
        y = (1.0 + scale) .* LayerNorm(x, affine=false) .+ shift
    }
}

layer DiffusionTransformer(x: [N, S], time: [N], text: [N, T, E], voice: [N, S] = nothing;
                           layers: int = 3, heads: int = 8, head_dim: int = 64)
    -> (y: [N, S]) {
    """
    Denoises a style vector. It is a part of every position next to the text; `voice` is the
    style of a recording, for models with many speakers.
    """
    let D = S + E
    let inner = heads * head_dim
    param frequencies: [S / 2]
    angles = Unsqueeze(time, axis=1) .* frequencies * (2.0 * 3.141592653589793)
    m = GELU(Linear(Concat(Unsqueeze(time, axis=1), sin(angles), cos(angles), axis=1), out=D))
    if !isnothing(voice) {
        m = m + GELU(Linear(voice, out=D))
    }
    m = GELU(Linear(GELU(Linear(m, out=D)), out=D))
    h = Concat(Expand(Unsqueeze(x, axis=1), [N, T, S]), text, axis=2)
    for i in 0:layers {
        h = h .+ Unsqueeze(m, axis=1)
        q = Linear(StyleLayerNorm(h, voice), out=inner, use_bias=false)
        c = StyleLayerNorm(h, voice)
        k = Linear(c, out=inner, use_bias=false)
        v = Linear(c, out=inner, use_bias=false)
        h = h + Linear(ScaledDotProductAttention(q, k, v; heads), out=D)
        h = h + Linear(GELU(Linear(h, out=2D)), out=D)
    }
    y = Linear(Mean(h, axes=(1,)), out=S)
}

layer Denoise(x: [N, S], text: [N, T, E], voice: [N, S] = nothing; net: layer, no_text: layer,
              sigma: float, deviation: float, guidance: float) -> (y: [N, S]) {
    """The style without noise as the network guesses it from `x`, which has noise of size `sigma`."""
    let total = sigma^2 + deviation^2
    time = full([N], log(sigma) / 4.0)
    h = net(x / sqrt(total), time, text, voice)
    if guidance != 1.0 {
        free = net(x / sqrt(total), time, Expand(no_text(arange(T)), [N, T, E]), voice)
        h = free + guidance * (h - free)
    }
    y = x * (deviation^2 / total) + h * (sigma * deviation / sqrt(total))
}

layer StyleDiffusion(text: [N, T, E], voice: [N, style] = nothing; style: int, steps: int,
                     guidance: float, deviation: float, low: float = 0.0001, high: float = 3.0,
                     rho: float = 9.0, positions: int = 512) -> (x: [N, style]) {
    """
    Draws a style that fits the text: starts from noise and removes it in `steps - 1` steps of the
    ancestral solver ADPM2, which calls the network twice, at the noise levels of Karras et al.
    """
    let net = DiffusionTransformer(; layers=3)
    let no_text = Embedding(; num=positions, dim=E)
    x = random_normal([N, style]) * high
    for i in 0:steps - 1 {
        let a = high^(1.0 / rho)
        let b = low^(1.0 / rho)
        let now = (a + i / (steps - 1.0) * (b - a))^rho
        let next = (a + (i + 1) / (steps - 1.0) * (b - a))^rho
        let down = next^2 / now                                         # deterministic part
        let up = sqrt(next^2 - down^2)                                  # new noise
        let middle = (now + down) / 2.0
        clean = Denoise(x, text, voice; net, no_text, sigma=now, deviation, guidance)
        half = x + (x - clean) * ((middle - now) / now)
        clean = Denoise(half, text, voice; net, no_text, sigma=middle, deviation, guidance)
        x = x + (half - clean) * ((down - now) / middle) + random_normal_like(x) * up
    }
}

layer DurationPredictor(text: [N, T, D], style: [N, S]; longest: int, layers: int = 3)
    -> (y: [N, T, D + S], durations: [N, T]) {
    """Prosodic text encoder and the number of frames of every phoneme, the sum of `longest` gates."""
    s = Expand(Unsqueeze(style, axis=1), [N, T, S])
    y = Concat(text, s, axis=2)
    for i in 0:layers {
        h = LSTM(y; hidden=D / 2, direction=:bidirectional).ys
        y = Concat(StyleLayerNorm(h, style), s, axis=2)
    }
    h = LSTM(y; hidden=D / 2, direction=:bidirectional).ys
    durations = max(round(Sum(sigmoid(Linear(h, out=longest)), axes=(2,))), 1.0)
}

layer Alignment(durations: [N, T]; longest: int) -> (y: [N, _, T]) {
    """The matrix that repeats every phoneme for its number of frames, at most `longest`."""
    ends = CumSum(durations, axis=1)
    frames = Unique(min(arange(longest * T, step=1.0), Max(ends) - 1.0)).values   # 0, 1, 2, ...
    now = Unsqueeze(frames, axis=1)
    y = Where((Unsqueeze(ends - durations, axis=1) .<= now) .& (now .< Unsqueeze(ends, axis=1)), 1.0, 0.0)
}

layer AdaIN(x: [N, C, T], style: [N, S]) -> (y: [N, C, T]) {
    """Instance normalization, whose scale and shift come from the style."""
    (scale, shift) = Split(Unsqueeze(Linear(style, out=2C), axis=2), (C, C), axis=1)
    y = (1.0 + scale) .* InstanceNorm(x, affine=false) .+ shift
}

layer StyleBlock(x: [N, C, T], style: [N, S]; out: int, rate: int = 1) -> (y: [N, out, rate * T]) {
    """Residual block with AdaIN; `rate` 2 doubles the length."""
    h = LeakyReLU(AdaIN(x, style), slope=0.2)
    skip = x
    if rate > 1 {
        h = ConvTranspose(h, out=C, kernel=3, stride=rate, pad=1, out_pad=1, groups=C)
        skip = Resize(x, scale=(rate,))
    }
    h = AdaIN(Conv(h; out, kernel=3, pad=:same), style)
    h = Conv(LeakyReLU(h, slope=0.2); out, kernel=3, pad=:same)
    if C != out {
        skip = Conv(skip; out, kernel=1, use_bias=false)
    }
    y = (h + skip) / sqrt(2.0)
}

layer FrameCurve(x: [N, C, F], style: [N, S]) -> (y: [N, 2F]) {
    """Pitch or energy with two values per frame."""
    x = StyleBlock(x, style, out=C)
    x = StyleBlock(x, style, out=C / 2, rate=2)
    x = StyleBlock(x, style, out=C / 2)
    y = Conv(x, out=1, kernel=1)[:, 0]
}

layer HarmonicSource(pitch: [N, F]; hop: int, harmonics: int = 9, rate: float = 24000.0)
    -> (y: [N, 1, hop * F]) {
    """
    A sound with the given pitch in Hz: sines of the pitch and its multiples for voiced frames
    (above 10 Hz), noise for the others, mixed by a linear layer.
    """
    turns = Unsqueeze(pitch, axis=2) .* arange(harmonics + 1, start=1.0, step=1.0) / rate
    phase = CumSum(turns - floor(turns), axis=1) * (2.0 * 3.141592653589793 * hop)
    sines = 0.1 * sin(Resize(phase', scale=(hop,), mode=:linear))'
    voiced = Where(Resize(Unsqueeze(pitch, axis=1), scale=(hop,))' .> 10.0, 1.0, 0.0)
    noise = random_normal_like(sines)
    sines = voiced .* sines + (voiced * 0.003 + (1.0 - voiced) * (0.1 / 3.0)) .* noise
    y = tanh(Linear(sines, out=1))'
}

layer Snake(x: [N, C, T]) -> (y: [N, C, T]) {
    """Periodic activation with a learned frequency per channel."""
    param frequency: [C, 1]
    wave = sin(frequency .* x)
    y = x + wave .* wave ./ frequency
}

layer ResBlock(x: [N, C, T], style: [N, S]; kernel: int) -> (y: [N, C, T]) {
    """Residual block of HiFi-GAN with AdaIN and Snake activations."""
    for dilation in (1, 3, 5) {
        h = Conv(Snake(AdaIN(x, style)); out=C, kernel, pad=:same, dilation)
        x = x + Conv(Snake(AdaIN(h, style)); out=C, kernel, pad=:same)
    }
    y = x
}

layer Vocoder(x: [N, C, F], style: [N, S], pitch: [N, F]; strides: (int...), fft: int, hop: int)
    -> (wave: [N, _]) {
    """
    Upsampling blocks that add the harmonic source, each followed by the mean of three residual
    blocks. HiFi-GAN writes the samples; with `fft`, iSTFTNet writes spectra after fewer blocks
    and leaves the rest to the inverse Fourier transform.
    """
    source = HarmonicSource(pitch, hop=prod(strides) * hop)
    if fft > 0 {
        s = STFT(Pad(source, pads=(0, 0, fft / 2, 0, 0, fft / 2), mode=:reflect)', Hann(size=fft); hop)
        re = s[:, :, :, 0]
        im = Pad(s[:, :, 1:fft / 2, 1], pads=(0, 0, 1, 0, 0, 1))        # real first and last bin
        source = Concat(sqrt(re .* re + im .* im), atan2(im, re), axis=2)'
    }
    for (i, stride) in enumerate(strides) {
        let out = C / 2^(i + 1)
        let rest = prod(strides[i + 1:end])
        if rest > 1 {
            h = Conv(source; out, kernel=2 * rest, stride=rest, pad=(rest + 1) ÷ 2)
        } else {
            h = Conv(source; out, kernel=1)
        }
        h = ResBlock(h, style, kernel=ifelse(rest > 1, 7, 11))
        x = ifelse(fft > 0, LeakyReLU(; slope=0.1), Snake)(x)
        x = ConvTranspose(x; out, kernel=2 * stride, stride, pad=(stride + 1) ÷ 2, out_pad=stride % 2)
        if fft > 0 && rest == 1 {
            x = Pad(x, pads=(0, 0, 1, 0, 0, 0), mode=:reflect)
        }
        x = x + h
        x = (ResBlock(x, style, kernel=3) + ResBlock(x, style, kernel=7) +
             ResBlock(x, style, kernel=11)) / 3.0
    }
    if fft > 0 {
        h = Conv(LeakyReLU(x, slope=0.01), out=fft + 2, kernel=7, pad=:same)'
        (level, phase) = Split(h, (fft / 2 + 1, fft / 2 + 1), axis=2)
        wave = ISTFT(exp(level) .* cos(sin(phase)), exp(level) .* sin(sin(phase)), Hann(size=fft); hop)
    } else {
        wave = tanh(Conv(Snake(x), out=1, kernel=7, pad=:same))[:, 0]
    }
}

layer Decoder(text: [N, C, F], pitch: [N, 2F], energy: [N, 2F], style: [N, S];
              strides: (int...), fft: int, hop: int) -> (wave: [N, _]) {
    """Phonemes, pitch, energy and acoustic style to sound, without a spectrogram in between."""
    p = Conv(Unsqueeze(pitch, axis=1), out=1, kernel=3, stride=2, pad=1)
    e = Conv(Unsqueeze(energy, axis=1), out=1, kernel=3, stride=2, pad=1)
    x = StyleBlock(Concat(text, p, e, axis=1), style, out=2C)
    h = Conv(text, out=64, kernel=1)
    for i in 0:3 {
        x = StyleBlock(Concat(x, h, p, e, axis=1), style, out=2C)
    }
    x = StyleBlock(Concat(x, h, p, e, axis=1), style, out=C, rate=2)
    wave = Vocoder(x, style, pitch; strides, fft, hop)
}

layer Prosody(frames: [N, F, D], style: [N, S]; hidden: int) -> (pitch: [N, 2F], energy: [N, 2F]) {
    """Pitch and energy from the prosodic text."""
    h = LSTM(frames; hidden=hidden / 2, direction=:bidirectional).ys'
    pitch = FrameCurve(h, style)
    energy = FrameCurve(h, style)
}

layer Delay(x: [N, F, D]) -> (y: [N, F, D]) {
    """Moves everything one frame later and repeats the first one."""
    y = Pad(x, pads=(0, 1, 0, 0, -1, 0), mode=:edge)
}

model StyleTTS2(@dtype(:int64) text: [1, T]; symbols: int = 178, dim: int = 512, style: int = 128,
                steps: int = 5, guidance: float = 1.0, deviation: float = 0.45731624995853165,
                longest: int = 50, strides: (int...) = (10, 6), fft: int = 20, hop: int = 5)
    -> (wave: [1, _]) {
    """
    StyleTTS 2 for the single speaker of LJ Speech: phonemes to sound of 24 kHz. A diffusion model
    draws the style of the sentence, one half for the voice and one for the prosody.

    Args:
        guidance: above 1, the style follows the text more (classifier-free guidance).
        deviation: standard deviation of the style vectors, estimated in training.
        longest: the greatest number of frames of a phoneme.
    """
    context = PLBERT(text; symbols)
    drawn = StyleDiffusion(context; style=2 * style, steps, guidance, deviation)
    (acoustic, prosodic) = Split(drawn, (style, style), axis=1)
    (h, durations) = DurationPredictor(Linear(context, out=dim), prosodic; longest)
    durations = durations .+ Where(arange(T) .== T - 1, 5.0, 0.0)
    repeat = Alignment(durations; longest=longest + 5)
    (pitch, energy) = Prosody(repeat * h, prosodic; hidden=dim)
    sounds = (repeat * TextEncoder(text; symbols, dim))'
    wave = Decoder(sounds, pitch, energy, acoustic; strides, fft, hop)
}

model StyleTTS2MultiSpeaker(@dtype(:int64) text: [1, T], voice: [1, W]; symbols: int = 178,
                            dim: int = 512, style: int = 128, steps: int = 5,
                            guidance: float = 1.0, deviation: float = 0.19926648961191362,
                            alpha: float = 0.3, beta: float = 0.7, longest: int = 50,
                            strides: (int...) = (10, 5, 3, 2)) -> (wave: [1, _]) {
    """
    StyleTTS 2 for LibriTTS: speaks in the voice of the recording `voice` (24 kHz), also one that
    training did not contain.

    Args:
        alpha: share of the drawn voice; the rest is that of the recording.
        beta: share of the drawn prosody.
    """
    mel = LogMel(voice)
    known = Concat(StyleEncoder(mel, out=style), StyleEncoder(mel, out=style), axis=1)
    context = PLBERT(text; symbols)
    drawn = StyleDiffusion(context, known; style=2 * style, steps, guidance, deviation)
    acoustic = alpha * drawn[:, 0:style] + (1.0 - alpha) * known[:, 0:style]
    prosodic = beta * drawn[:, style:end] + (1.0 - beta) * known[:, style:end]
    (h, durations) = DurationPredictor(Linear(context, out=dim), prosodic; longest)
    repeat = Alignment(durations; longest)
    (pitch, energy) = Prosody(Delay(repeat * h), prosodic; hidden=dim)
    sounds = Delay(repeat * TextEncoder(text; symbols, dim))'
    wave = Decoder(sounds, pitch, energy, acoustic; strides, fft=0, hop=1)[:, 0:-50]
}
```

- **Fidelity:** faithful to the official programs for one sentence: `StyleTTS2` for LJ Speech and
  `StyleTTS2MultiSpeaker` for LibriTTS, from the phonemes to the sound. Left out: the phonemizer,
  the removal of silence from the recording, the mixing with the style of the sentence before, and
  everything for the training (aligner, pitch extractor, discriminators).
- **Details of the released code:** the bands of the style encoders are computed for 16 kHz,
  although the sound has 24 kHz. The last phoneme gets 5 more frames (LJ Speech); for LibriTTS the
  phonemes come one frame later and the last 50 samples are cut off. The random starting phase of
  the harmonic source has no effect, since the interpolation after it never reads the sample it
  changes, so the block has none.
- **Checked:** with the released weights and the same noise against a transcription of the official
  code and the `AlbertModel` of `transformers`, for a sentence of 75 symbols. The sounds of 5
  seconds correlate by more than 0.999, with and without guidance; single samples differ by up to
  0.035 (values up to 0.48), because the phases of the spectrum jump between -π and π and the sum of
  the phases loses digits. The durations are equal. [Whisper](whisper.md) Base understands "The
  quick brown fox jumps over the lazy dog near the river bank." from all of them.
- **Parameters:** 102,665,528 and 134,776,131, after joining the factors of the weight
  normalization; guidance needs a table of 393,216 more, which stands for the missing text.
- **Std ops:** `LayerNorm`, `MultiHeadAttention`, `Linear`, `GELU`, `Embedding`, `arange`,
  `LeakyReLU`, `Conv`, `LSTM`, `cos`, `Pad`, `STFT`, `Unsqueeze`, `Sum`, `exp`, `log`, `max`, `min`,
  `AvgPool`, `sqrt`, `GlobalAvgPool`, `Split`, `Concat`, `sin`, `Expand`,
  `ScaledDotProductAttention`, `Mean`, `full`, `random_normal`, `random_normal_like`, `round`,
  `sigmoid`, `CumSum`, `Unique`, `Max`, `Where`, `InstanceNorm`, `ConvTranspose`, `Resize`, `floor`,
  `tanh`, `atan2`, `ISTFT`.
- **Local layers:** `AlbertLayer`, `PLBERT`, `TextEncoder`, `Hann`, `LogMel`, `DownBlock`,
  `StyleEncoder`, `StyleLayerNorm`, `DiffusionTransformer`, `Denoise`, `StyleDiffusion`,
  `DurationPredictor`, `Alignment`, `AdaIN`, `StyleBlock`, `FrameCurve`, `HarmonicSource`, `Snake`,
  `ResBlock`, `Vocoder`, `Decoder`, `Prosody` and `Delay`.
- **ONNX:** exports with `sinnd-onnx`, 3,169 and 5,137 nodes. onnxruntime can compute the
  `ScatterND` of `ISTFT` wrongly on several threads: run the first model with one.

## References

- **Paper:** Yinghao Aaron Li, Cong Han, Vinay S. Raghavan, Gavin Mischler, Nima Mesgarani,
  "StyleTTS 2: Towards Human-Level Text-to-Speech through Style Diffusion and Adversarial Training
  with Large Speech Language Models", NeurIPS 2023. <https://arxiv.org/abs/2306.07691>
- **Code:** <https://github.com/yl4579/StyleTTS2>
- **Reference implementation:** the official code with the weights at
  <https://huggingface.co/yl4579/StyleTTS2-LJSpeech> and
  <https://huggingface.co/yl4579/StyleTTS2-LibriTTS>
- **Further reading:** Yinghao Aaron Li, Cong Han, Nima Mesgarani, "StyleTTS: A Style-Based
  Generative Model for Natural and Diverse Text-to-Speech Synthesis", 2022,
  <https://arxiv.org/abs/2205.15439>; Takuhiro Kaneko et al., "iSTFTNet: Fast and Lightweight
  Mel-Spectrogram Vocoder Incorporating Inverse Short-Time Fourier Transform", 2022,
  <https://arxiv.org/abs/2203.02395>; Kokoro, <https://huggingface.co/hexgrad/Kokoro-82M>
