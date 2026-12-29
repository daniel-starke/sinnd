---
name: F5-TTS
aliases: [F5TTS]
authors: [Yushen Chen, Zhikang Niu, Ziyang Ma, Keqi Deng, Chunhui Wang, et al.]
organization: [Shanghai Jiao Tong University, University of Cambridge, Geely Automobile Research Institute]
published: 2024-10-09
venue: ACL 2025
field: speech
fields: [audio]
tags: [text-to-speech, zero-shot, voice-cloning, flow-matching, diffusion-transformer, non-autoregressive, classifier-free-guidance, vocoder]
parameters:
  F5-TTS Base: 337.1M
  F5-TTS Small: 158M
  Vocos (vocoder): 13.5M
license: MIT (code), CC-BY-NC 4.0 (weights)
sinnd: faithful
---

# F5-TTS

F5-TTS speaks any text in the voice of a short recording. A Diffusion Transformer trained with flow
matching turns noise into a mel spectrogram, next to that of the recording; the text is a row of
characters, filled up to the length of the speech. There are no phonemes, no predicted durations and
no alignment. It reaches 2.42% word error rate on LibriSpeech-PC test-clean and needs 0.15 seconds
per second of speech with 16 steps on an RTX 3090.

## Purpose and applications

Speech models that write all frames at once are fast, but they have to know which frame belongs to
which sound, and used phoneme durations or an alignment for it. E2 TTS dropped both: it fills the
characters up with a filler token to the number of frames and lets the network find the alignment.
In the authors' reproduction it learns slowly and fails on 7% of a Mandarin test set in spite of
repeated attempts (§5.1). F5-TTS keeps the simple input and makes the training robust with a small
network for the text and another backbone.

It is used for speech in the voice of a recording, in English and Chinese, also mixed within a
sentence, and for changing words in a recording, since the training task is to fill gaps.

## Key innovations

- **A network for the text before the fusion** (§3.2): four [ConvNeXt](convnext.md) V2 blocks refine
  the filled-up characters before they join the spectrograms. Without them the same Transformer does
  not learn the alignment (§5.1); in E2 TTS they do harm (17.94% instead of 9.48% WER with the true
  length, Table 4).
- **Diffusion Transformer for speech** (§3.2): blocks with adaLN-Zero as in
  [DiT](diffusion-transformer.md) replace the Transformer with U-Net connections of Voicebox and E2
  TTS. A small model needs 173 instead of 293 GFLOPs (Table 3).
- **Sway sampling** (§3.2, Eq. 7): the solver takes the times `u + s (cos(πu/2) - 1 + u)` for
  uniform `u`. With `s = -1` the steps near the noise are shorter, where the content of the speech
  is decided. This needs no training: with 32 steps the WER on LibriSpeech-PC falls from 2.84% to
  2.41% and for E2 TTS from 2.95% to 2.84% (Table 5).

## Architecture

Reference variant: F5-TTS Base. `P` is the number of frames of the recording, `S` that of recording
and new speech together, 93.75 per second (256 samples at 24 kHz).

| Stage | Operation | Output shape |
|---|---|---|
| Recording | log-mel spectrogram, 100 bands, filled up with zeros | `[N, S, 100]` |
| Text | characters of recording and new sentence, filled up; embedding, positions, 4 ConvNeXt V2 blocks | `[N, S, 512]` |
| Input | noise or current state, recording and text side by side, linear layer | `[N, S, 1024]` |
| Positions | two grouped convolutions of width 31 with Mish, added | `[N, S, 1024]` |
| Transformer | 22 x (attention with 16 heads, feed-forward network with 2,048 channels), steered by the time | `[N, S, 1024]` |
| Output | normalization, linear layer: direction of the flow | `[N, S, 100]` |
| Solver | 32 Euler steps with two passes each | `[N, S, 100]` |
| Vocoder | Vocos on the new frames | `[N, 256 (S - P)]` |

**Training:** with noise `x₀`, a spectrogram `x₁` and a time `t`, the network sees
`(1 - t) x₀ + t x₁`, the spectrogram with a gap of 70 to 100% of the frames, and the whole text. It
learns `x₁ - x₀` in the gap.

**Blocks:** the time gives shift, scale and gate for attention and feed-forward network. In the
version of the paper only the first of the 16 heads has rotary positions, and the text network
treats fillers like characters; version 1 (2025) uses rotary positions in all heads and hides the
fillers. The number of parameters is the same.

**Synthesis:** the number of frames is estimated from the length of the recording and the numbers of
characters. The direction is `v + 2 (v - v₀)`, where `v₀` comes from a pass without text and
recording (classifier-free guidance). **Vocos**, a pre-trained vocoder of eight ConvNeXt blocks,
predicts magnitude and phase of a spectrum, which the inverse Fourier transform turns into sound.

## Features

- **Input:** a recording with its text, and the new text: letters for English, pinyin syllables for
  Chinese; 2,545 symbols and the filler.
- **Speed control:** the number of frames is an input, so speech can be faster or slower.
- **Steps:** 32 in the released program, with guidance 2 and `s = -1`; 16 are twice as fast with a
  WER of 2.53 instead of 2.42%. The current code has selected time steps for 5 to 16 steps.
- **Weights:** Base (1.2M updates), version 1 (1.25M updates, March 2025) and a Base for the vocoder
  BigVGAN; not for commercial use because of the training data.

## Compute and data

- **Training data:** Emilia, about 95,000 hours of English and Chinese speech from the internet
  after a filter. The small models of the ablations use 945 hours of Mandarin (WenetSpeech4TTS
  Premium).
- **Training cost:** 1.2M updates with 307,200 frames (0.91 hours) each, over a week on 8 A100 GPUs
  with 80 GB; AdamW with a peak learning rate of `7.5e-5`. The recording is dropped with probability
  0.3, and recording and text with 0.2 (§4).
- **LibriSpeech-PC test-clean (Table 1):**

| Model | WER | Speaker similarity | Seconds per second |
|---|:--:|:--:|:--:|
| CosyVoice | 3.59% | 0.66 | 0.92 |
| FireRedTTS | 2.69% | 0.47 | 0.84 |
| E2 TTS, 32 steps | 2.95% | 0.69 | 0.68 |
| F5-TTS, 16 steps | 2.53% | 0.66 | 0.15 |
| F5-TTS, 32 steps | 2.42% | 0.66 | 0.31 |
| Recording | 2.23% | 0.69 | — |

- **Seed-TTS test sets (Table 2, 32 steps):** English 1.83% WER, similarity 0.67, similarity by
  listeners 3.89 of 5 (recordings: 2.06%, 0.73, 3.91); Chinese 1.56%, 0.76 and 3.83 (1.26%, 0.76,
  3.72).
- **Hard sentences of ELLA-V (Table 7):** 4.40% WER, StyleTTS 2 4.83%, E2 TTS 8.58%.
- **Vocoder (Table 8, 32 steps):** with BigVGAN instead of Vocos the WER falls to 2.11%, 1.62% and
  1.53%.
- **Little data (Table 9):** the 158M model reaches 2.20% WER with 585 hours of LibriTTS; with the
  24 hours of LJSpeech it is best after 200,000 updates (2.93%) and then gets worse.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| E2 TTS | 2024 | the predecessor: Transformer with U-Net connections, characters without a network of their own | — |
| F5-TTS Small | 2024 | 18 layers of width 768 with 12 heads, 158M parameters | — |
| F5-TTS v1 Base | 2025 | rotary positions in all heads, fillers hidden from the text network, 1.25M updates | — |

## Lineage

- **Predecessors:** E2 TTS and Voicebox (speech by filling gaps with flow matching),
  [Diffusion Transformer](diffusion-transformer.md) (backbone), [ConvNeXt](convnext.md) (text
  network and vocoder), [VALL-E](vall-e.md) (a voice from a short prompt).
- **Successors:** F5-TTS v1 (2025).

## Strengths and weaknesses

### Strengths

- A very simple path from text to speech: characters, one network, a vocoder.
- Fast for a diffusion model: 0.15 seconds per second of speech with 16 steps.
- Fewer errors than CosyVoice and E2 TTS on all three test sets.
- Sway sampling also helps other flow models, without training.

### Weaknesses

- Needs the text of the recording and an estimate of the length; the speed of the recording decides
  that of the new speech.
- Skips words when a sentence repeats them: 2.40% deletions on the hard sentences (B.5).
- The voice is no closer to the recording than with E2 TTS (0.66 against 0.69).
- No control over emotion and other details of the voice (*Limitations*).
- Two passes per step, and every step computes all frames, also those of the recording.

## SiNND

```sinnd
import std.nn

layer LogMel(wave: [N, W]; mels: int, rate: float = 24000.0, fft: int = 1024, hop: int = 256)
    -> (mel: [N, W ÷ hop + 1, mels]) {
    """Logarithms of the magnitudes of a spectrum in `mels` triangular bands of the mel scale."""
    window = 0.5 - 0.5 * cos(arange(fft, step=1.0) * (2.0 * 3.141592653589793 / fft))   # Hann
    x = Pad(wave, pads=(0, fft ÷ 2, 0, fft ÷ 2), mode=:reflect)
    s = STFT(Unsqueeze(x, axis=2), window; hop)
    magnitude = sqrt(Sum(s .* s, axes=(3,)))
    let top = 2595.0 * log(1.0 + rate / 1400.0) / log(10.0)             # half the rate in mel
    edges = 700.0 * (exp(arange(mels + 2, step=1.0) * (top / (mels + 1) * log(10.0) / 2595.0)) - 1.0)
    f = Unsqueeze(arange(fft ÷ 2 + 1, step=1.0) * (rate / fft), axis=1)
    rise = (f .- edges[0:mels]) ./ (edges[1:mels + 1] - edges[0:mels])
    fall = (edges[2:mels + 2] .- f) ./ (edges[2:mels + 2] - edges[1:mels + 1])
    mel = log(max(magnitude * max(min(rise, fall), 0.0), 1e-5))
}

layer ResponseNorm(x: [N, S, D]) -> (y: [N, S, D]) {
    """Global response normalization: scales a channel by its share of the energy over time."""
    param gamma: [D]
    param beta: [D]
    energy = sqrt(Sum(x .* x, axes=(1,), keepdims=true))
    share = energy ./ (Mean(energy, axes=(2,), keepdims=true) + 1e-6)
    y = x + x .* share .* gamma .+ beta
}

layer TextEncoder(@dtype(:int64) ids: [N, S], padding: [N, S]; symbols: int, dim: int,
                  layers: int, masked: bool) -> (y: [N, S, dim]) {
    """
    Characters with positions, refined by ConvNeXt V2 blocks. `ids` 0 is the filler token;
    `masked` sets the places with `padding` 1 to zero after every block.
    """
    x = Embedding(ids; num=symbols + 1, dim)
    x = x .+ SinusoidalPositions(arange(S, step=1.0); dim, order=:cos_sin)
    keep = 1.0 - Unsqueeze(padding, axis=2)
    if masked {
        x = x .* keep
    }
    for i in 0:layers {
        h = LayerNorm(Conv(x', out=dim, kernel=7, groups=dim, pad=:same)', eps=1e-6)
        x = x + Linear(ResponseNorm(GELU(Linear(h, out=2 * dim))), out=dim)
        if masked {
            x = x .* keep
        }
    }
    y = x
}

layer RotateHeads(x: [N, S, D], c: [N, S, R], s: [N, S, R]; heads: int, rotated: int)
    -> (y: [N, S, D]) {
    """Rotary positions for the first `rotated` heads."""
    if rotated == heads {
        y = RotaryEmbedding(x, c, s; heads, interleaved=true)
    } else {
        let part = D / heads * rotated
        (a, b) = Split(x, (part, D - part), axis=2)
        y = Concat(RotaryEmbedding(a, c, s, heads=rotated, interleaved=true), b, axis=2)
    }
}

layer VelocityModel(x: [N, S, M], prompt: [N, S, M], text: [N, S, C], t: [N]; dim: int, layers: int,
                    heads: int, rotated: int) -> (v: [N, S, M]) {
    """
    Diffusion Transformer: predicts how the mel spectrogram `x` moves at the time `t`. The time
    gives the shift, the scale and the gate of both parts of a block (adaLN-Zero).
    """
    time = TimestepEmbedding(1000.0 * t, dim=256, order=:sin_cos, shift=1.0)
    time = Linear(SiLU(Linear(time, out=dim)), out=dim)
    x = Linear(Concat(x, prompt, text, axis=2), out=dim)
    h = Mish(Conv(x', out=dim, kernel=31, groups=16, pad=:same))
    x = x + Mish(Conv(h, out=dim, kernel=31, groups=16, pad=:same))'
    (c, s) = RotaryCache(Expand(arange(S, step=1.0), [N, S]), dim=dim / heads)
    for i in 0:layers {
        m = Modulation(time; dim, chunks=6)
        h = Modulate(LayerNorm(x, eps=1e-6, affine=false), m[:, 0], m[:, 1])
        q = RotateHeads(Linear(h, out=dim), c, s; heads, rotated)
        k = RotateHeads(Linear(h, out=dim), c, s; heads, rotated)
        h = Linear(ScaledDotProductAttention(q, k, Linear(h, out=dim); heads), out=dim)
        x = x + m[:, 2:3] .* h
        h = Modulate(LayerNorm(x, eps=1e-6, affine=false), m[:, 3], m[:, 4])
        h = Linear(GELU(Linear(h, out=2 * dim), approximate=:tanh), out=dim)
        x = x + m[:, 5:6] .* h
    }
    m = Modulation(time; dim, chunks=2)
    v = Linear(Modulate(LayerNorm(x, eps=1e-6, affine=false), m[:, 1], m[:, 0]), out=M)
}

layer Vocos(mel: [N, S, M]; dim: int = 512, layers: int = 8, fft: int = 1024, hop: int = 256)
    -> (wave: [N, _]) {
    """The vocoder: ConvNeXt blocks give a spectrum, whose inverse transform is the sound."""
    window = 0.5 - 0.5 * cos(arange(fft, step=1.0) * (2.0 * 3.141592653589793 / fft))   # Hann
    x = LayerNorm(Conv(mel', out=dim, kernel=7, pad=:same)', eps=1e-6)
    for i in 0:layers {
        x = x + ConvNeXtBlock(x)
    }
    x = Linear(LayerNorm(x, eps=1e-6), out=fft + 2)
    (level, phase) = Split(x, (fft ÷ 2 + 1, fft ÷ 2 + 1), axis=2)
    magnitude = min(exp(level), 100.0)
    wave = ISTFT(magnitude .* cos(phase), magnitude .* sin(phase), window; hop)
}

layer ConvNeXtBlock(x: [N, S, D]) -> (y: [N, S, D]) {
    """Depthwise convolution over time and two linear layers, scaled per channel."""
    param scale: [D]
    h = LayerNorm(Conv(x', out=D, kernel=7, groups=D, pad=:same)', eps=1e-6)
    y = Linear(GELU(Linear(h, out=3D)), out=D) .* scale
}

model F5TTS(prompt: [N, W], @dtype(:int64) text: [N, L], noise: [N, S, mels]; mels: int = 100,
            symbols: int = 2545, text_dim: int = 512, text_layers: int = 4, dim: int = 1024,
            layers: int = 22, heads: int = 16, rotated: int = 1, masked: bool = false,
            steps: int = 32, guidance: float = 2.0, sway: float = -1.0) -> (wave: [N, _]) {
    """
    F5-TTS Base: speaks in the voice of the recording `prompt` (24 kHz). `text` holds the
    characters of the recording and then those of the new sentence, filled up with -1, and
    `noise` normal random numbers for the recording and the new speech, 256 samples per frame:
    its length decides how fast the speech is.

    Args:
        rotated: heads with rotary positions; all in version 1.
        masked: whether the text encoder hides the filler tokens; true in version 1.
        steps: Euler steps from the noise to the speech.
        sway: below 0, the steps are shorter at the beginning (sway sampling, Eq. 7).
    """
    known = LogMel(prompt; mels)
    let P = size(known, 1)
    ids = Pad(text + 1, pads=(0, 0, 0, S - L))
    padding = Where(ids .== 0, 1.0, 0.0)
    # the second half of the batch sees neither the recording nor the text
    characters = TextEncoder(Concat(ids, zeros_like(ids), axis=0), Concat(padding, padding, axis=0);
                             symbols, dim=text_dim, layers=text_layers, masked)
    condition = Pad(known, pads=(0, 0, 0, N, S - P, 0))
    let net = VelocityModel(; dim, layers, heads, rotated)
    u = arange(steps + 1, step=1.0) / steps
    times = u + sway * (cos(u * (3.141592653589793 / 2.0)) - 1.0 + u)
    x = noise
    scan (now, next) in (times[0:steps], times[1:steps + 1]) {
        v = net(Concat(x, x, axis=0), condition, characters, Expand(now, [2N]))
        (with, without) = Split(v, (N, N), axis=0)
        x = x + (with + guidance * (with - without)) .* (next - now)
    }
    speech = Concat(known, x[:, P:end], axis=1)
    wave = Vocos(speech[:, P - 1:end])                                  # without the recording
}
```

- **Fidelity:** faithful to the official inference for one sentence: `F5TTS` computes the log-mel
  spectrogram of the recording, solves the flow with guidance and sway sampling and calls Vocos on
  the new frames. The defaults are F5-TTS Base; version 1 needs `rotated=16, masked=true`. Left out:
  the conversion of text to symbols, the estimate of the length, the scaling of quiet recordings to
  an RMS of 0.1 and the splitting of long texts. The examples of a batch have recordings of the same
  length and the same number of frames.
- **Without text:** as in the official code, the pass without text hides the places of the fillers
  of the real text in version 1.
- **Checked:** against the packages `f5-tts` 1.2.1 and `vocos` 0.1.0 with the released weights and
  the same noise, for a recording of 5.9 seconds and a new sentence (933 frames, 32 steps): version
  1 agrees within 5.5e-4 (samples up to 0.40), Base within 0.017 (up to 0.66), since rounding errors
  grow over the 32 steps. Small models with random weights agree within 3.3e-5 for both versions,
  also as a batch. [Whisper](whisper.md) Base understands "The quick brown fox jumps over the lazy
  dog near the riverbank." from both.
- **Parameters:** 350,628,454: the Transformer with the text network 337,096,804, Vocos 13,531,650.
  The paper gives 335.8M, which is the first number without the table of the characters (1,303,552).
- **Std ops:** `cos`, `arange`, `Pad`, `STFT`, `Unsqueeze`, `sqrt`, `Sum`, `exp`, `log`, `max`,
  `min`, `Mean`, `Embedding`, `SinusoidalPositions`, `LayerNorm`, `Conv`, `Linear`, `GELU`,
  `RotaryEmbedding`, `Split`, `Concat`, `TimestepEmbedding`, `SiLU`, `Mish`, `RotaryCache`,
  `Expand`, `Modulation`, `Modulate`, `ScaledDotProductAttention`, `ISTFT`, `sin`, `Where`,
  `zeros_like`.
- **Local layers:** `LogMel`, `ResponseNorm`, `TextEncoder`, `RotateHeads`, `VelocityModel`, `Vocos`
  and `ConvNeXtBlock`.
- **ONNX:** exports with `sinnd-onnx`, 383 nodes with a `Scan` over the steps.

## References

- **Paper:** Yushen Chen, Zhikang Niu, Ziyang Ma, Keqi Deng, Chunhui Wang, Jian Zhao, Kai Yu, Xie
  Chen, "F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching", ACL 2025.
  <https://arxiv.org/abs/2410.06885>
- **Code:** <https://github.com/SWivid/F5-TTS>
- **Reference implementation:** the official code with the weights at
  <https://huggingface.co/SWivid/F5-TTS>
- **Further reading:** Sefik Emre Eskimez et al., "E2 TTS: Embarrassingly Easy Fully
  Non-Autoregressive Zero-Shot TTS", SLT 2024, <https://arxiv.org/abs/2406.18009>; Hubert Siuzdak,
  "Vocos: Closing the gap between time-domain and Fourier-based neural vocoders for high-quality
  audio synthesis", 2023, <https://arxiv.org/abs/2306.00814>; Sanghyun Woo et al., "ConvNeXt V2:
  Co-designing and Scaling ConvNets with Masked Autoencoders", 2023,
  <https://arxiv.org/abs/2301.00808>
