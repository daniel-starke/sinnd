---
name: VITS
authors: [Jaehyeon Kim, Jungil Kong, Juhee Son]
organization: [Kakao Enterprise, KAIST]
published: 2021-06-11
venue: ICML 2021
field: speech
fields: [audio]
tags: [vae, normalizing-flow, gan, transformer, text-to-speech, voice-conversion, duration-predictor, relative-position]
parameters:
  VITS (LJ Speech, synthesis): 28.3M
  VITS (LJ Speech, with the parts for training): 36.3M
  VITS (VCTK, synthesis): 30.1M
  Discriminator: 46.7M
license: MIT
sinnd: faithful
---

# VITS

VITS turns phonemes directly into a waveform at 22.05 kHz, all samples at once. It is a variational
autoencoder whose prior depends on the text through a normalizing flow and whose decoder is trained
like a GAN vocoder. It reaches a mean opinion score of 4.43 against 4.46 for ground-truth speech on
LJSpeech and runs 67.12x faster than real time on a V100 GPU.

## Purpose and applications

Two-stage TTS pipelines first predict a mel spectrogram and then run a separately trained vocoder;
sequential training or fine-tuning is needed for top quality, and the fixed intermediate
representation limits what the model can learn (§1). Parallel end-to-end models such as FastSpeech
2s and EATS avoid the spectrogram, but were not as good as two-stage systems. VITS connects the text
encoder and the HiFi-GAN waveform generator through latent variables of a conditional VAE: a
posterior encoder sees linear spectrograms during training, a normalizing flow makes the prior more
expressive, and a least-squares GAN discriminator trains the waveform directly. A stochastic
duration predictor adds variation in pronunciation length so the same text can have different
pitches and rhythms (§1, §2.2.2).

The paper evaluates single-speaker synthesis on LJSpeech, multi-speaker synthesis on VCTK and
synthesis speed on a V100 (§4). Later systems build on it: YourTTS for unseen speakers, VITS2, and
Meta's MMS with one VITS model for each of 1,107 languages. A model with several speakers can also
change the voice of a recording (Appendix D).

## Key innovations

- **Conditional VAE with a flow prior and waveform decoder** (§2.1, §2.5): the training posterior
  encoder maps a 513-bin linear spectrogram to latents; the prior encoder maps phonemes to a
  Gaussian, and a flow of four volume-preserving affine coupling layers with WaveNet residual blocks
  connects both. The decoder is the HiFi-GAN V1 generator and the reconstruction loss is an L1 loss
  between mel spectrograms of the generated and ground-truth waveforms. Removing the prior flow
  drops MOS from 4.50 to 2.98 in the ablation (Table 2), and replacing the linear-scale spectrogram
  posterior input with mel spectrograms costs 0.19 MOS.
- **Stochastic duration predictor (SDP)** (§2.2.2, §2.5.5, Appendix B.3): phoneme durations are
  modeled with neural spline flows over two-channel noise, using dilated and depth-separable
  convolutional residual blocks (DDSConv) as the flow conditioners and coupling layers. The training
  makes the integers continuous and adds a second channel (variational dequantization and data
  augmentation); at inference a noise draw passes through the inverse flows to give a log duration
  per phoneme, so the synthesized rhythm varies between runs. The deterministic duration predictor
  variant (VITS DDP) scores 4.39 MOS against 4.43 and is faster, 90.93 instead of 67.12 times real
  time (Tables 1 and 4).
- **Monotonic alignment search (MAS)** (§2.2.1, adapted from Glow-TTS): with no alignment labels,
  training finds, by dynamic programming, the alignment without skipped phonemes under which the
  latent frames of the recording are most probable.
- **Adversarial and feature-matching training of the end-to-end model** (§2.3–2.4): the generator
  loss combines least-squares adversarial loss, feature matching over discriminator layers, mel
  reconstruction, KL and duration loss. The discriminator is the multi-period one of
  [HiFi-GAN](hifi-gan.md) plus one part for the raw waveform, giving periods 1, 2, 3, 5, 7 and 11
  (Appendix B.2).

## Architecture

Reference variant: the official model for LJ Speech (`ljs_base.json`). `T` is the number of phonemes
with a blank before, between and after them, `S` the number of latent frames of 256 samples.

| Stage | Operation | Output shape |
|---|---|---|
| Input | phonemes in IPA as ids, number of valid ids | `[N, T]`, `[N]` |
| Text encoder | embedding, 6 post-norm Transformer layers with 2 heads and relative positions | `[N, 192, T]` |
| Prior | 1x1 convolution to mean and log deviation per phoneme | 2 x `[N, 192, T]` |
| Duration predictor | noise through the inverse of 3 spline couplings and a scaling | `[N, T]` |
| Length regulator | repeats mean and deviation for `ceil(exp(d))` frames | 2 x `[N, 192, S]` |
| Sampling | mean + 0.667 x deviation x noise | `[N, 192, S]` |
| Flow | inverse of 4 coupling layers, each with 4 WaveNet blocks | `[N, 192, S]` |
| Decoder | HiFi-GAN V1 | `[N, 1, 256 S]` |

The **text encoder** has width 192 and convolutions with 768 channels and width 3 as feed-forward
network. Keys and values of the attention get a learned vector for the distance of two phonemes, for
up to 4 positions in both directions.

The **duration predictor** starts from two rows of noise with a deviation of 0.8. In a coupling, one
row and the text determine a monotonic function for the other row, made of 10 rational-quadratic
pieces on [-5, 5] and the identity outside. The conditions run through dilated depthwise
convolutions. The training uses a fourth coupling, which the official code leaves out at inference
as useless, and a second flow for the posterior.

The **flow** splits the 192 channels into halves; a WaveNet with 192 channels and kernel 5 computes
from one half what is subtracted from the other, and the channels are reversed in between. The
**decoder** is the generator V1 of [HiFi-GAN](hifi-gan.md) with 192 input channels and without a
bias in the last convolution.

In the **training**, a posterior encoder with 16 WaveNet blocks reads the linear spectrogram (513
bins) of the recording and draws the latent frames. The decoder turns windows of 32 frames into
sound, and the flow leads the frames to the simple prior of the text, aligned by monotonic alignment
search.

With **several speakers**, a vector with 256 numbers per speaker is added in all WaveNet blocks, in
front of the duration predictor and in the decoder, but not in the text encoder. For **voice
conversion**, the posterior encoder and the flow with the vector of the source speaker remove the
voice, and the inverse flow and the decoder add that of the target.

## Features

- **Input and output:** phonemes from a separate program (the released models use IPA from espeak)
  and a waveform at 22.05 kHz.
- **One stage:** no spectrogram in between, no separate vocoder, everything in parallel.
- **Variety:** two draws of noise change the rhythm and the sound from call to call; with the scales
  0 the speech is deterministic. A factor stretches the durations.
- **Speakers:** 109 voices with the VCTK model, voice conversion between them.
- **Weights:** official models for LJ Speech and VCTK, also on Hugging Face; MMS-TTS covers over a
  thousand languages with the same network.

## Compute and data

- **Training data:** LJSpeech: 13,100 clips of one speaker, about 24 hours, 16-bit PCM at 22.05 kHz,
  split 12,500 / 100 / 500 (train/validation/test). VCTK: about 44,000 clips of 109 English
  speakers, about 44 hours at 44 kHz, downsampled to 22.05 kHz and split 43,470 / 100 / 500. The
  spectrograms have windows of 1,024 and hops of 256 samples (§3.1 and 3.2).
- **Training cost:** 4 NVIDIA V100 GPUs with mixed precision, batch size 64 per GPU, up to 800k
  steps with AdamW (`β1 = 0.8`, `β2 = 0.99`, weight decay 0.01), learning rate `2e-4` with a decay
  by `0.999^(1/8)` per epoch (§3.3). The models of the ablation are trained for 300k steps.
- **Results (Table 1, LJSpeech MOS ± 95% CI):** ground truth 4.46 ± 0.06, VITS 4.43 ± 0.06, VITS
  (DDP) 4.39 ± 0.06, Glow-TTS + HiFi-GAN fine-tuned 4.32 ± 0.07, Tacotron 2 + HiFi-GAN fine-tuned
  4.25 ± 0.07, Glow-TTS + HiFi-GAN 4.14 ± 0.07, Tacotron 2 + HiFi-GAN 3.77 ± 0.08.
- **Ablations (Table 2, 300k steps):** ground truth 4.50 ± 0.06, baseline 4.50 ± 0.06, without
  normalizing flow 2.98 ± 0.08, with mel-spectrogram posterior input 4.31 ± 0.08.
- **Multi-speaker results (Table 3, VCTK MOS ± 95% CI):** ground truth 4.38 ± 0.07, VITS 4.38 ±
  0.06, Glow-TTS + HiFi-GAN fine-tuned 3.82 ± 0.07, Tacotron 2 + HiFi-GAN fine-tuned 3.19 ± 0.09,
  Glow-TTS + HiFi-GAN 3.76 ± 0.07, Tacotron 2 + HiFi-GAN 3.14 ± 0.09.
- **Side-by-side (Table 5 and Appendix C):** 7-point CMOS against ground truth is -0.106 on
  LJSpeech; the text gives -0.270 for VCTK while Table 5 prints -0.262.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Glow-TTS | 2020 | source of the text encoder, the alignment search and the flow; makes mel spectrograms and needs a vocoder; deterministic durations | — |
| VITS (DDP) | 2021 | the deterministic duration predictor of Glow-TTS; MOS 4.39, 90.93 times faster than real time | — |
| VITS (VCTK) | 2021 | 109 speakers; MOS 4.38, equal to that of the recordings | — |
| YourTTS | 2021 | vectors from a speaker encoder instead of a table, for speakers outside the training data; several languages | — |
| MMS-TTS | 2023 | one model per language for 1,107 languages, trained on readings of the New Testament | — |
| VITS2 | 2023 | durations trained against a discriminator, Transformer blocks in the flow, speaker vector in the text encoder; less dependent on phonemes | — |

## Lineage

- **Predecessors:** Glow-TTS (text encoder, alignment search, flow), [HiFi-GAN](hifi-gan.md)
  (decoder and discriminator), [VAE](vae.md), neural spline flows (durations), [WaveNet](wavenet.md)
  (blocks of flow and posterior encoder), [FastSpeech 2](fastspeech.md) (training on windows, from
  FastSpeech 2s).
- **Successors:** YourTTS, VITS2 and MMS-TTS; [StyleTTS 2](styletts-2.md) is compared with it.

## Strengths and weaknesses

### Strengths

- Close to recordings: MOS 4.43 against 4.46 on LJ Speech and 4.38 against 4.38 on VCTK, better than
  Glow-TTS with a fine-tuned HiFi-GAN (4.32 and 3.82).
- One training for the whole system, and 67.12 times faster than real time on a V100, more than
  twice as fast as the two stages.
- Learns the alignment by itself, so no aligner is needed, unlike with
  [FastSpeech 2](fastspeech.md).
- Natural variety: different lengths and pitches for the same text.

### Weaknesses

- Many losses and parts in the training: a discriminator with 46.7M parameters, the posterior
  encoder and flows that are not used at inference.
- Depends on the conversion to phonemes, and the authors of VITS2 criticize its occasional unnatural
  sounds, the slow training and the blanks between the phonemes.
- Raters still prefer the recordings slightly in direct comparison (-0.106 on LJ Speech, -0.262 on
  VCTK in Table 5, -0.270 in the text).
- New voices need a new training; YourTTS removes this limit.

## SiNND

```sinnd
import std.nn

layer RelativeAttention(x: [N, T, D], mask: [N, 1, 1, T]; heads: int, window: int)
    -> (y: [N, T, D]) {
    """
    Self-attention whose keys and values also depend on the distance of the two phonemes, up to
    `window` positions apart; all heads share the vectors of the distances.
    """
    let d = D / heads
    param key_table: [2 * window + 1, d]
    param value_table: [2 * window + 1, d]
    q = Rearrange(Linear(x, out=D), [N, T, (heads, d)], [N, heads, T, d]) / sqrt(d)
    k = Rearrange(Linear(x, out=D), [N, T, (heads, d)], [N, heads, T, d])
    v = Rearrange(Linear(x, out=D), [N, T, (heads, d)], [N, heads, T, d])
    distance = arange(T) .- Unsqueeze(arange(T), axis=1) + window
    near = Where(Unsqueeze(distance, axis=2) .== arange(2 * window + 1), 1.0, 0.0)
    scores = q * k' + (Unsqueeze(q, axis=3) * (near * key_table)')[:, :, :, 0]
    weights = Softmax(scores .+ mask)
    y = weights * v + (Unsqueeze(weights, axis=3) * (near * value_table))[:, :, :, 0]
    y = Linear(Rearrange(y, [N, heads, T, d], [N, T, (heads, d)]), out=D)
}

layer TextEncoder(@dtype(:int64) text: [N, T], valid: [N, 1, T]; symbols: int, dim: int,
                  hidden: int, layers: int, heads: int, window: int, latent: int)
    -> (h: [N, dim, T], mean: [N, latent, T], logs: [N, latent, T]) {
    """Transformer encoder with convolutions as feed-forward network and the prior per phoneme."""
    x = (Embedding(text; num=symbols, dim) * sqrt(dim)) .* valid'
    mask = Where(Unsqueeze(valid, axis=1) .> 0.0, 0.0, -10000.0)
    for i in 0:layers {
        x = LayerNorm(x + RelativeAttention(x, mask; heads, window))
        f = ReLU(Conv(x' .* valid, out=hidden, kernel=3, pad=:same)) .* valid
        x = LayerNorm(x + (Conv(f, out=dim, kernel=3, pad=:same) .* valid)')
    }
    h = x' .* valid
    (mean, logs) = Split(Conv(h, out=2 * latent, kernel=1) .* valid, (latent, latent), axis=1)
}

layer SeparableConvs(x: [N, C, T], valid: [N, 1, T]; kernel: int = 3, layers: int = 3)
    -> (y: [N, C, T]) {
    """Residual depthwise convolutions, each `kernel` times wider than the last, and 1x1 ones."""
    y = x
    for i in 0:layers {
        h = Conv(y .* valid; kernel, out=C, groups=C, dilation=kernel^i, pad=:same)
        h = Conv(GELU(LayerNorm(h'))', out=C, kernel=1)
        y = y + GELU(LayerNorm(h'))'
    }
    y = y .* valid
}

layer Pick(values: [N, T, B], @dtype(:int64) index: [N, T, 1]) -> (y: [N, T]) {
    """The value with the number `index` for every phoneme."""
    y = GatherElements(values, index, axis=2)[:, :, 0]
}

layer InverseSpline(y: [N, T], widths: [N, T, B], heights: [N, T, B], slopes: [N, T, I];
                    bound: float = 5.0, least: float = 0.001) -> (x: [N, T]) {
    """
    Solves `f(x) = y` for the monotonic function `f` that maps [-bound, bound] to itself with `B`
    rational-quadratic pieces and is the identity outside (neural spline flows). `slopes` are the
    derivatives at the inner borders of the pieces.
    """
    let edge = log(exp(1.0 - least) - 1.0)
    w = 2.0 * bound * (least + (1.0 - least * B) * Softmax(widths))
    h = 2.0 * bound * (least + (1.0 - least * B) * Softmax(heights))
    left = CumSum(w, axis=2, exclusive=true) - bound
    low = CumSum(h, axis=2, exclusive=true) - bound
    d = least + Softplus(Pad(slopes, pads=(0, 0, 1, 0, 0, 1), value=edge))
    piece = max(Sum(Where(Unsqueeze(y, axis=2) .>= low, 1, 0), axes=(2,), keepdims=true) - 1, 0)
    s = Pick(h, piece) ./ Pick(w, piece)
    d0 = Pick(d[:, :, 0:B], piece)
    d1 = Pick(d[:, :, 1:B + 1], piece)
    rise = y - Pick(low, piece)
    bend = d0 + d1 - 2.0 * s
    a = Pick(h, piece) .* (s - d0) + rise .* bend
    b = Pick(h, piece) .* d0 - rise .* bend
    c = -s .* rise
    part = 2.0 * c ./ (-b - sqrt(max(b .* b - 4.0 * a .* c, 0.0)))
    x = Where(abs(y) .<= bound, part .* Pick(w, piece) + Pick(left, piece), y)
}

layer DurationPredictor(h: [N, D, T], valid: [N, 1, T], speaker: [N, G, 1] = nothing;
                        noise: float, flows: int = 3, bins: int = 10)
    -> (log_durations: [N, 1, T]) {
    """
    Stochastic duration predictor at inference (paper §2.2.2): two rows of noise pass backwards
    through spline couplings, in which one row and the text bend the other one; the last flow
    scales and shifts the row that becomes the logarithm of the durations.
    """
    param shift: [2]
    param log_scale: [2]
    c = Conv(h, out=D, kernel=1)
    if !isnothing(speaker) {
        c = c .+ Conv(speaker, out=D, kernel=1)
    }
    c = Conv(SeparableConvs(c, valid), out=D, kernel=1) .* valid
    (z, other) = Split(random_normal_like(h[:, 0:2], scale=noise), (1, 1), axis=1)
    for i in 0:flows {
        g = SeparableConvs(Conv(other, out=D, kernel=1) + c, valid)
        g = (Conv(g, out=3 * bins - 1, kernel=1) .* valid)'
        (widths, heights, slopes) = Split(g, (bins, bins, bins - 1), axis=2)
        bent = InverseSpline(z[:, 0], widths / sqrt(D), heights / sqrt(D), slopes)
        (z, other) = (other .* valid, Unsqueeze(bent, axis=1) .* valid)
    }
    log_durations = (other .- shift[0]) .* exp(-log_scale[0]) .* valid
}

layer LengthRegulator(durations: [N, T]; max_frames: int)
    -> (repeat: [N, _, T], valid: [N, 1, _]) {
    """
    The matrix that repeats every phoneme for its number of frames. The longest speech of the
    batch gives the number of frames.
    """
    ends = CumSum(durations, axis=1)
    longest = max(Max(ends), 1.0)
    frames = Unique(min(arange(max_frames, step=1.0), longest - 1.0)).values   # 0, 1, 2, ...
    now = Unsqueeze(frames, axis=1)
    spoken = (Unsqueeze(ends - durations, axis=1) .<= now) .& (now .< Unsqueeze(ends, axis=1))
    repeat = Where(spoken, 1.0, 0.0)
    valid = Sum(repeat, axes=(2,), keepdims=true)'
}

layer WaveNet(x: [N, C, S], valid: [N, 1, S], speaker: [N, G, 1] = nothing; layers: int,
              kernel: int = 5) -> (y: [N, C, S]) {
    """Non-causal gated convolutions with skip connections, steered by the speaker."""
    y = zeros_like(x)
    for i in 0:layers {
        h = Conv(x; kernel, out=2C, pad=:same)
        if !isnothing(speaker) {
            h = h .+ Conv(speaker, out=2C, kernel=1)
        }
        (a, b) = Split(h, (C, C), axis=1)
        h = Tanh(a) .* Sigmoid(b)
        if i < layers - 1 {
            (residual, skip) = Split(Conv(h, out=2C, kernel=1), (C, C), axis=1)
            x = (x + residual) .* valid
            y = y + skip
        } else {
            y = y + Conv(h, out=C, kernel=1)
        }
    }
    y = y .* valid
}

layer PosteriorEncoder(spectrogram: [N, F, S], valid: [N, 1, S], speaker: [N, G, 1] = nothing;
                       hidden: int, latent: int, layers: int = 16) -> (z: [N, latent, S]) {
    """Draws the latent frames of a recording from its linear spectrogram."""
    h = WaveNet(Conv(spectrogram, out=hidden, kernel=1) .* valid, valid, speaker; layers)
    (mean, logs) = Split(Conv(h, out=2 * latent, kernel=1) .* valid, (latent, latent), axis=1)
    z = (mean + random_normal_like(mean) .* exp(logs)) .* valid
}

layer CouplingShift(x: [N, H, S], valid: [N, 1, S], speaker: [N, G, 1] = nothing; hidden: int,
                    layers: int = 4) -> (shift: [N, H, S]) {
    """How far a coupling layer moves one half of the channels, computed from the other half."""
    h = WaveNet(Conv(x, out=hidden, kernel=1) .* valid, valid, speaker; layers)
    shift = Conv(h, out=H, kernel=1) .* valid
}

layer PriorFlow(z: [N, C, S], valid: [N, 1, S], speaker: [N, G, 1] = nothing,
                source: [N, G, 1] = nothing; hidden: int, flows: int = 4) -> (y: [N, C, S]) {
    """
    Volume-preserving coupling layers, between which the channels are reversed. Backwards they
    turn samples of the simple prior into latent frames of the voice `speaker`; for frames of the
    voice `source` they run forwards first, which removes that voice.
    """
    let shifts = for i in 0:flows {
        yield CouplingShift(; hidden)
    }
    let half = C / 2
    reversed = (C - 1) .- arange(C)
    if !isnothing(source) {
        for i in 0:flows {
            (a, b) = Split(z, (half, half), axis=1)
            z = Gather(Concat(a, b + shifts[i](a, valid, source), axis=1), reversed, axis=1)
        }
    }
    for i in 0:flows {
        (a, b) = Split(Gather(z, reversed, axis=1), (half, half), axis=1)
        z = Concat(a, b - shifts[flows - 1 - i](a, valid, speaker), axis=1)
    }
    y = z .* valid
}

layer ResBlock(x: [N, C, T]; kernel: int, dilations: (int...) = (1, 3, 5)) -> (y: [N, C, T]) {
    """Dilated convolutions, each followed by one without dilation, with residuals (HiFi-GAN).    """
    y = x
    for dilation in dilations {
        h = Conv(LeakyReLU(y, slope=0.1); out=C, kernel, dilation, pad=:same)
        h = Conv(LeakyReLU(h, slope=0.1); out=C, kernel, pad=:same)
        y = y + h
    }
}

layer MultiReceptiveFieldFusion(x: [N, C, T]) -> (y: [N, C, T]) {
    """Mean of residual blocks that see patterns of different lengths (HiFi-GAN)."""
    y = (ResBlock(x, kernel=3) + ResBlock(x, kernel=7) + ResBlock(x, kernel=11)) / 3.0
}

layer Decoder(z: [N, C, S], speaker: [N, G, 1] = nothing; channels: int = 512,
              rates: (int...) = (8, 8, 2, 2), kernels: (int...) = (16, 16, 4, 4))
    -> (wave: [N, 1, _]) {
    """Generator V1 of HiFi-GAN for latent frames instead of a mel spectrogram."""
    x = Conv(z, out=channels, kernel=7, pad=:same)
    if !isnothing(speaker) {
        x = x .+ Conv(speaker, out=channels, kernel=1)
    }
    for i in 0:len(rates) {
        x = ConvTranspose(LeakyReLU(x, slope=0.1), out=channels ÷ 2^(i + 1), kernel=kernels[i],
                          stride=rates[i], pad=(kernels[i] - rates[i]) ÷ 2)
        x = MultiReceptiveFieldFusion(x)
    }
    wave = Tanh(Conv(LeakyReLU(x, slope=0.01), out=1, kernel=7, pad=:same, use_bias=false))
}

layer Synthesizer(@dtype(:int64) text: [N, T], @dtype(:int64) lengths: [N],
                  speaker: [N, G, 1] = nothing; symbols: int, dim: int, hidden: int, layers: int,
                  heads: int, window: int, latent: int, noise: float, duration_noise: float,
                  pace: float, max_frames: int) -> (wave: [N, 1, _], samples: [N]) {
    """Text to waveform: prior, durations, flow and decoder (paper, Figure 1b)."""
    valid = Unsqueeze(Where(arange(T) .< Unsqueeze(lengths, axis=1), 1.0, 0.0), axis=1)
    (h, mean, logs) = TextEncoder(text, valid; symbols, dim, hidden, layers, heads, window, latent)
    log_durations = DurationPredictor(h, valid, speaker; noise=duration_noise)
    durations = ceil(exp(log_durations) .* valid * pace)[:, 0]
    (repeat, frames) = LengthRegulator(durations; max_frames)
    mean = (repeat * mean')'
    z = mean + random_normal_like(mean) .* exp((repeat * logs')') * noise
    wave = Decoder(PriorFlow(z, frames, speaker; hidden=dim), speaker)
    samples = 256.0 * Sum(frames, axes=(1, 2))
}

layer PeriodDiscriminator(wave: [N, 1, T]; period: int) -> (logits: [N, _]) {
    """
    Judges the samples that lie `period` apart: the waveform becomes an image with `period`
    columns, and the kernels are one column wide (paper §2.3).
    """
    let missing = (period - T % period) % period
    h = Reshape(Pad(wave, pads=(0, 0, 0, 0, 0, missing), mode=:reflect), [N, 1, _, period])
    for (out, stride) in ((32, 3), (128, 3), (512, 3), (1024, 3), (1024, 1)) {
        h = LeakyReLU(Conv(h; out, kernel=(5, 1), stride=(stride, 1), pad=(2, 0)), slope=0.1)
    }
    logits = Flatten(Conv(h, out=1, kernel=(3, 1), pad=:same))
}

layer WaveDiscriminator(wave: [N, 1, T]) -> (logits: [N, _]) {
    """Judges the waveform itself with strided, grouped convolutions."""
    h = LeakyReLU(Conv(wave, out=16, kernel=15, pad=:same), slope=0.1)
    for (out, groups) in ((64, 4), (256, 16), (1024, 64), (1024, 256)) {
        h = LeakyReLU(Conv(h; out, kernel=41, stride=4, groups, pad=20), slope=0.1)
    }
    h = LeakyReLU(Conv(h, out=1024, kernel=5, pad=:same), slope=0.1)
    logits = Flatten(Conv(h, out=1, kernel=3, pad=:same))
}

model VITS(@dtype(:int64) text: [N, T], @dtype(:int64) lengths: [N]; symbols: int = 178,
           dim: int = 192, hidden: int = 768, layers: int = 6, heads: int = 2, window: int = 4,
           latent: int = 192, noise: float = 0.667, duration_noise: float = 0.8,
           pace: float = 1.0, max_frames: int = 4096) -> (wave: [N, 1, _], samples: [N]) {
    """
    VITS for one voice (LJ Speech): phonemes with a blank between them, of which the first
    `lengths` count, to speech at 22.05 kHz with `samples` samples each. Two draws of noise vary
    the rhythm and the sound; `pace` stretches the durations.
    """
    (wave, samples) = Synthesizer(text, lengths; symbols, dim, hidden, layers, heads, window,
                                  latent, noise, duration_noise, pace, max_frames)
}

model VITSMultiSpeaker(@dtype(:int64) text: [N, T], @dtype(:int64) lengths: [N],
                       @dtype(:int64) speaker: [N]; speakers: int = 109, voice: int = 256,
                       symbols: int = 178, dim: int = 192, hidden: int = 768, layers: int = 6,
                       heads: int = 2, window: int = 4, latent: int = 192, noise: float = 0.667,
                       duration_noise: float = 0.8, pace: float = 1.0, max_frames: int = 4096)
    -> (wave: [N, 1, _], samples: [N]) {
    """VITS for the 109 voices of VCTK: the same network, steered by a vector per speaker."""
    g = Unsqueeze(Embedding(speaker; num=speakers, dim=voice), axis=2)
    (wave, samples) = Synthesizer(text, lengths, g; symbols, dim, hidden, layers, heads, window,
                                  latent, noise, duration_noise, pace, max_frames)
}

model VITSVoiceConversion(spectrogram: [N, 513, S], @dtype(:int64) lengths: [N],
                          @dtype(:int64) source: [N], @dtype(:int64) target: [N];
                          speakers: int = 109, voice: int = 256, dim: int = 192,
                          latent: int = 192) -> (wave: [N, 1, _]) {
    """
    Says a recording of the speaker `source` in the voice of `target` (Appendix D): the flow
    removes one voice from the latent frames and adds the other. `lengths` counts the frames.
    """
    let voices = Embedding(; num=speakers, dim=voice)
    valid = Unsqueeze(Where(arange(S) .< Unsqueeze(lengths, axis=1), 1.0, 0.0), axis=1)
    from = Unsqueeze(voices(source), axis=2)
    to = Unsqueeze(voices(target), axis=2)
    z = PosteriorEncoder(spectrogram, valid, from; hidden=dim, latent)
    wave = Decoder(PriorFlow(z, valid, to, from; hidden=dim), to)
}

model VITSDiscriminator(wave: [N, 1, T])
    -> (p1: [N, _], p2: [N, _], p3: [N, _], p5: [N, _], p7: [N, _], p11: [N, _]) {
    """Discriminator of the training: the samples in a row and with five periods."""
    p1 = WaveDiscriminator(wave)
    p2 = PeriodDiscriminator(wave, period=2)
    p3 = PeriodDiscriminator(wave, period=3)
    p5 = PeriodDiscriminator(wave, period=5)
    p7 = PeriodDiscriminator(wave, period=7)
    p11 = PeriodDiscriminator(wave, period=11)
}
```

- **Fidelity:** faithful to the official code for LJ Speech (`VITS`) and VCTK (`VITSMultiSpeaker`,
  `VITSVoiceConversion`) and its discriminator (`VITSDiscriminator`). The weights are those after
  the weight normalization. Left out: the conversion to phonemes, the alignment search and the
  losses of the training, the fourth spline coupling and the posterior of the duration predictor,
  and the deterministic duration predictor.
- **Length:** `LengthRegulator` counts the frames with `Unique`, whose number of results depends on
  the values; the output is as long as the longest speech of the batch (up to `max_frames`), and
  `samples` gives the length of each.
- **Checked:** against transformers with the released weights and the same noise. `VITS`: the
  samples (within ±0.5) differ by at most 9.8e-5 for texts with 149 and 29 ids and for both as a
  batch; `VITSMultiSpeaker`: 2.8e-5 (within ±0.8). The voice conversion agrees with one put together
  from the modules of transformers, whose weights include the posterior encoder, within 2.2e-5, the
  discriminator with a transcription of the official code and random weights within 7.1e-6.
  [Whisper](whisper.md) Base understands "The quick brown fox jumps over the lazy dog near the river
  bank" from `VITS` without an error, and with one wrong word each from `VITSMultiSpeaker` ("brand")
  and after its conversion to another voice ("chants" for "jumps").
- **Parameters:** `VITS` 28,299,931: text encoder 6,326,784, duration predictor 555,163, flow
  7,090,560, decoder 14,327,424. `VITSMultiSpeaker` 30,087,771, `VITSVoiceConversion` 31,961,408,
  discriminator 46,730,118. The released file for LJ Speech holds 36,311,472 numbers, with the parts
  for the training and scales of the weight normalization.
- **Std ops:** `Rearrange`, `Linear`, `sqrt`, `arange`, `Unsqueeze`, `Where`, `Softmax`,
  `Embedding`, `LayerNorm`, `ReLU`, `Conv`, `Split`, `GELU`, `GatherElements`, `CumSum`, `Softplus`,
  `Pad`, `max`, `Sum`, `abs`, `random_normal_like`, `exp`, `Max`, `Unique`, `min`, `zeros_like`,
  `Tanh`, `Sigmoid`, `Gather`, `Concat`, `LeakyReLU`, `ConvTranspose`, `ceil`, `Reshape`, `Flatten`.
- **Local layers:** `RelativeAttention`, `TextEncoder`, `SeparableConvs`, `Pick`, `InverseSpline`,
  `DurationPredictor`, `LengthRegulator`, `WaveNet`, `PosteriorEncoder`, `CouplingShift`,
  `PriorFlow`, `ResBlock`, `MultiReceptiveFieldFusion`, `Decoder`, `Synthesizer`,
  `PeriodDiscriminator` and `WaveDiscriminator`.
- **ONNX:** all models export with `sinnd-onnx`: `VITS` with 1,281 nodes, `VITSMultiSpeaker` with
  1,319, `VITSVoiceConversion` with 883, `VITSDiscriminator` with 131. onnxruntime 1.32 has no opset
  22 kernel for the random numbers, so export with `--opset 21` to run it there.

## References

- **Paper:** Jaehyeon Kim, Jungil Kong, Juhee Son, "Conditional Variational Autoencoder with
  Adversarial Learning for End-to-End Text-to-Speech", ICML 2021. <https://arxiv.org/abs/2106.06103>
- **Code:** <https://github.com/jaywalnut310/vits>, audio samples at
  <https://jaywalnut310.github.io/vits-demo/index.html>
- **Reference implementation:** `VitsModel` in Hugging Face transformers,
  <https://huggingface.co/kakao-enterprise/vits-ljs> and
  <https://huggingface.co/kakao-enterprise/vits-vctk>
- **Further reading:** Jaehyeon Kim, Sungwon Kim, Jungil Kong, Sungroh Yoon, "Glow-TTS: A Generative
  Flow for Text-to-Speech via Monotonic Alignment Search", NeurIPS 2020,
  <https://arxiv.org/abs/2005.11129>; Conor Durkan, Artur Bekasov, Iain Murray, George Papamakarios,
  "Neural Spline Flows", NeurIPS 2019, <https://arxiv.org/abs/1906.04032>; Edresson Casanova et al.,
  "YourTTS: Towards Zero-Shot Multi-Speaker TTS and Zero-Shot Voice Conversion for everyone", ICML
  2022, <https://arxiv.org/abs/2112.02418>; Vineel Pratap et al., "Scaling Speech Technology to
  1,000+ Languages", 2023, <https://arxiv.org/abs/2305.13516>; Jungil Kong et al., "VITS2: Improving
  Quality and Efficiency of Single-Stage Text-to-Speech with Adversarial Learning and Architecture
  Design", Interspeech 2023, <https://arxiv.org/abs/2307.16430>
