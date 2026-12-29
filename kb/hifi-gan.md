---
name: HiFi-GAN
aliases: [HiFiGAN]
authors: [Jungil Kong, Jaehyeon Kim, Jaekyoung Bae]
organization: [Kakao Enterprise]
published: 2020-10-12
venue: NeurIPS 2020
field: speech
fields: [audio]
tags: [gan, cnn, vocoder, mel-spectrogram, text-to-speech, dilated-convolution, transposed-convolution]
parameters:
  HiFi-GAN V1: 13.92M
  HiFi-GAN V2: 0.92M
  HiFi-GAN V3: 1.46M
  Multi-period discriminator: 41.1M
  Multi-scale discriminator: 29.6M
license: MIT
sinnd: faithful
---

# HiFi-GAN

HiFi-GAN is a generative adversarial vocoder that converts an 80-band mel spectrogram into a 22.05
kHz waveform in one parallel convolutional pass. It reaches a mean opinion score of 4.36, close to
the 4.45 of ground-truth speech, thanks to a multi-period discriminator that looks at the periodic
structure of speech and a multi-receptive field fusion module in the generator; its smallest
versions run about ten times faster than real time on a CPU.

## Purpose and applications

Neural speech synthesis is usually a two-stage pipeline: a text-to-mel model predicts a low-rate mel
spectrogram, and a vocoder turns that spectrogram back into raw audio samples (§1). Earlier vocoders
were autoregressive (WaveNet, which needs one network pass per sample) or flow-based (WaveGlow, with
over 90 layers and many parameters). GAN vocoders such as MelGAN were compact and fast, but their
quality trailed that of autoregressive and flow models. HiFi-GAN closes that gap by modeling the
periodic patterns that make up speech: the generator combines residual blocks with several kernel
and dilation sizes, and the discriminator judges equally spaced samples of the waveform separately.

The paper evaluates mel-spectrogram inversion on LJSpeech, generalization to unseen speakers on
VCTK, and end-to-end synthesis with Tacotron 2 (§4). It is the vocoder of the released
[FastSpeech 2](fastspeech.md) models of fairseq and `ming024/FastSpeech2`, and its generator and
period discriminator are parts of [VITS](vits.md).

## Key innovations

- **Multi-period discriminator (MPD)** (§2.3): a waveform of `T` samples is reshaped to 2-D data of
  height `T/p` and width `p` and processed by a sub-discriminator whose convolutions have kernel
  width 1, so each sub-discriminator sees only equally spaced samples. The periods
  `[2, 3, 5, 7, 11]` are primes so that they overlap as little as possible; since the waveform is
  reshaped and not sampled, gradients reach every sample. Without it the MOS of V3 drops from 4.10
  to 2.28, more than without any other component (Table 2).
- **Multi-receptive field fusion (MRF)** (§2.2): after each upsampling stage the generator sums the
  outputs of three residual blocks with kernel sizes 3, 7 and 11, each holding residual pairs with
  dilations 1, 3 and 5, so patterns of several lengths are observed in parallel.
- **Mel-spectrogram loss and least-squares GAN objective** (§2.4): the generator minimizes the L1
  distance between the mel spectrograms of the generated and ground-truth waveforms, plus the
  least-squares adversarial loss and a feature-matching loss over discriminator intermediate
  features (`λ_fm = 2`, `λ_mel = 45`). The mel loss stabilizes early GAN training; removing it drops
  MOS from 4.10 to 3.25.
- **One set of discriminators for all generators** (§5): the three generators, from 13.92M to 0.92M
  parameters, are trained with the same discriminators and settings, so the size can be chosen by
  the target device.

## Architecture

Reference variant: HiFi-GAN V1 of `config_v1.json` in the official code. The generator takes an
80-band log-mel spectrogram `[N, 80, T]` (FFT and window 1024, hop 256, which is 11.6 ms at 22.05
kHz) and produces `256 T` waveform samples in `[-1, 1]`. A 7-wide convolution maps 80 input channels
to `h = 512` channels. Four transposed-convolution upsampling stages (rates 8, 8, 2, 2; kernels 16,
16, 4, 4; padding `(k - u) / 2`) each halve the channel count (512 → 256 → 128 → 64 → 32). Each
stage is followed by an MRF module: three residual blocks with kernels 3, 7 and 11, each block
having three residual pairs of a dilated convolution (dilations 1, 3, 5) and a unit-dilation
convolution, both of the same kernel width, with LeakyReLU (slope 0.1) before each convolution; the
paper adds the three block outputs, the code averages them. After the last stage, the code applies
LeakyReLU with slope 0.01 (0.1 everywhere else), a 7-wide convolution to one channel and tanh. There
is no noise input and no recurrence, so the model is fully parallel over the output samples.

The two discriminators are used only during training. The multi-period discriminator has five
sub-discriminators with periods 2, 3, 5, 7 and 11. Each pads the waveform by reflection to a
multiple of its period, reshapes it to `[N, 1, T/p, p]`, applies four strided 2-D convolutions of
kernel `(5, 1)` with stride `(3, 1)` (channels 32, 128, 512, 1024), a unit-stride `(5, 1)`
convolution (1024), a `(3, 1)` output convolution (1), LeakyReLU (slope 0.1) after every feature
convolution, and flattens the result. The multi-scale discriminator from MelGAN has three
sub-discriminators on the waveform, the 4-wide average-pooled waveform (stride 2, padding 2) and its
average pooling again; each sub-discriminator has seven convolutions (the first kernel 15, channels
128; then kernel 41 with strides 2, 2, 4, 4 and 1 and grouped convolutions of 4 and 16 groups; then
a kernel-5 convolution) and a kernel-3 output convolution, with LeakyReLU (slope 0.1). Weight
normalization is applied to the generator and MPD, and to two MSD sub-discriminators; the first MSD
sub-discriminator uses spectral normalization. All normalizations are removed at inference, where
the weights act as plain convolutions.

| Stage | Operation | Output shape |
|---|---|---|
| Input | 80-band log-mel spectrogram | `[N, 80, T]` |
| Input convolution | Conv 7, 80 → 512, bias | `[N, 512, T]` |
| Upsample 1 | LeakyReLU 0.1, ConvTranspose 8 / kernel 16, 512 → 256; MRF | `[N, 256, 8T]` |
| Upsample 2 | LeakyReLU 0.1, ConvTranspose 8 / kernel 16, 256 → 128; MRF | `[N, 128, 64T]` |
| Upsample 3 | LeakyReLU 0.1, ConvTranspose 2 / kernel 4, 128 → 64; MRF | `[N, 64, 128T]` |
| Upsample 4 | LeakyReLU 0.1, ConvTranspose 2 / kernel 4, 64 → 32; MRF | `[N, 32, 256T]` |
| MRF | 3 residual blocks (kernels 3, 7, 11; dilations 1, 3, 5 paired with 1), averaged | same shape |
| Output | LeakyReLU 0.01, Conv 7, 32 → 1, tanh | `[N, 1, 256T]` |

## Features

- **Input:** 80-band log-mel spectrogram of 22.05 kHz audio with FFT 1024, window 1024 and hop 256
  and frequencies up to 8 kHz. The mel filters and the logarithm (of values of at least 1e-5) are
  outside the network and have to agree with those of the training.
- **Output:** a waveform in `[-1, 1]` with 256 samples per frame. The generator is fully
  convolutional, so any number of frames works, and all samples are computed in parallel.
- **Deterministic:** no noise input; one pass gives the speech.
- **Weights:** the official repository links all three generators for LJSpeech, for LJSpeech after
  fine-tuning on Tacotron 2 spectrograms and for VCTK, and a universal V1 with its discriminators as
  a base for transfer learning.
- **Sizes:** V2 has a quarter of the channels of V1 (128) and the same receptive fields; V3 has 256
  channels, three stages and simpler residual blocks.

## Compute and data

- **Training data:** LJSpeech: 13,100 short clips of one speaker, about 24 hours, 16-bit PCM at 22
  kHz, used without modification; VCTK: about 44,200 clips from 109 English speakers, about 44 hours
  at 44 kHz, reduced to 22 kHz, without nine speakers for the test with unseen speakers.
- **Training cost:** hardware and time are not reported; the models of the comparison with unseen
  speakers are trained for 2.5M steps, those of the ablation for 500k. AdamW with `β1 = 0.8`,
  `β2 = 0.99`, weight decay 0.01, initial learning rate `2e-4` and a decay by 0.999 per epoch; the
  released configuration has batches of 16 segments with 8,192 samples.
- **Results (Table 1):** MOS 4.36 ± 0.07 for V1, 4.23 ± 0.07 for V2 and 4.05 ± 0.08 for V3 on
  LJSpeech spectrogram inversion, against 4.45 ± 0.06 for ground truth, 4.02 for MoL WaveNet, 3.81
  for WaveGlow and 3.79 for MelGAN. Speed: V1 3,701 kHz on a V100 GPU (167.86× real time) and 31.74
  kHz on an Intel i7 CPU (1.43×); V2 16,863 kHz (764.80×) and 214.97 kHz (9.74×); V3 26,169 kHz
  (1,186.80×) and 296.38 kHz (13.44×).
- **Unseen speakers (Table 3):** MOS 3.77 ± 0.07 for V1, 3.69 for V2, 3.61 for V3 on VCTK speakers
  held out from training, against 3.79 for ground truth and 3.52 for WaveNet/WaveGlow and 3.50 for
  MelGAN.
- **End-to-end TTS (Table 4):** with Tacotron 2 mel spectrograms, fine-tuned V1 reaches MOS 4.18 ±
  0.08 (4.12 V2, 4.02 V3), against 4.23 ground truth and 3.66 for fine-tuned WaveGlow; without
  fine-tuning V1 reaches 3.91.
- **Ablations (Table 2, V3):** 4.10 baseline, 2.28 without MPD, 3.74 without MSD, 3.92 without MRF,
  3.25 without mel-spectrogram loss; replacing the prime periods with `[2, 4, 8, 16, 32]` gives
  3.90, and MelGAN improves from 2.88 to 3.35 with MPD.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| MelGAN | 2019 | generator with transposed convolutions and residual stacks in a row instead of side by side, multi-scale discriminator only; 4.26M parameters, MOS 3.79 | — |
| Parallel WaveGAN | 2019 | non-causal WaveNet that turns noise into speech, trained with a loss on spectrograms of several resolutions and one discriminator | — |
| HiFi-GAN V1, V2 | 2020 | 512 or 128 channels, rates 8, 8, 2, 2, residual kernels 3, 7, 11 with dilations 1, 3, 5, each followed by a convolution without dilation | — |
| HiFi-GAN V3 | 2020 | 256 channels, rates 8, 8, 4, residual kernels 3, 5, 7 with dilations (1, 2), (2, 6), (3, 12), one convolution per residual connection | — |
| VITS decoder | 2021 | V1 for 192 latent channels, without bias in the last convolution; of the multi-scale discriminator only a part for the full signal is left | [VITS](vits.md) |
| BigVGAN | 2022 | the periodic activation `x + sin²(αx) / α` with a learned `α` per channel, computed at twice the rate between low-pass filters; a discriminator on spectrograms of several resolutions replaces the multi-scale one; trained on LibriTTS at 24 kHz; 14M parameters (base, sizes of V1) or 112M (1,536 channels) | — |
| BigVGAN-v2 | 2024 | discriminator on constant-Q transforms, loss on mel spectrograms of several scales and training data with other languages, noises and instruments; up to 44 kHz and 512 samples per frame | — |

## Lineage

- **Predecessors:** MelGAN (generator with transposed convolutions, multi-scale discriminator and
  feature matching), Parallel WaveGAN (loss on spectrograms next to the adversarial one),
  [WaveNet](wavenet.md) and WaveGlow (the vocoders it is compared with), [Tacotron 2](tacotron.md)
  (source of the spectrograms).
- **Successors:** BigVGAN; [VITS](vits.md), which contains the generator and the period
  discriminator; [StyleTTS 2](styletts-2.md) and [CosyVoice](cosyvoice.md), whose last parts build
  on it; it is also the vocoder of many [FastSpeech 2](fastspeech.md) models.

## Strengths and weaknesses

### Strengths

- Better rated than WaveNet (4.02), WaveGlow (3.81) and MelGAN (3.79) in all three sizes, V1 with
  4.36 close to recordings (4.45), while it runs 167.86 times faster than real time on a V100.
- Small versions for devices without a GPU: V2 with 0.92M parameters runs 9.74 times faster than
  real time on a laptop CPU, V3 13.44 times.
- Generalizes to speakers that are not in the training data (3.77 against 3.79 for recordings) and
  adapts to the spectrograms of a text-to-speech model with 100k steps of fine-tuning.

### Weaknesses

- The discriminators have five times as many parameters as V1 (70.7M against 13.9M), and the
  training has to balance three kinds of losses.
- The generator only fits the spectrograms it was trained for; without fine-tuning on predicted
  ones, the MOS with Tacotron 2 is 3.91 instead of 4.18.
- Conditions outside the training data are harder: BigVGAN was developed for unseen languages,
  recording environments, singing and music, and is rated better there.
- Frequencies above 8 kHz are missing in the input and have to be guessed.

## SiNND

```sinnd
import std.nn

layer ResBlock(x: [N, C, T]; kernel: int, dilations: (int...), paired: bool) -> (y: [N, C, T]) {
    """
    Residual dilated convolutions behind leaky ReLU. In V1 and V2 a second convolution without
    dilation follows each of them (`paired`), V3 leaves it out.
    """
    y = x
    for dilation in dilations {
        h = Conv(LeakyReLU(y, slope=0.1); out=C, kernel, dilation, pad=:same)
        if paired {
            h = Conv(LeakyReLU(h, slope=0.1); out=C, kernel, pad=:same)
        }
        y = y + h
    }
}

layer MultiReceptiveFieldFusion(x: [N, C, T]; kernels: (int...), dilations: ((int...)...),
                                paired: bool) -> (y: [N, C, T]) {
    """Mean of residual blocks that see patterns of different lengths (paper §2.2)."""
    total = ResBlock(x; kernel=kernels[0], dilations=dilations[0], paired)
    for i in 1:len(kernels) {
        total = total + ResBlock(x; kernel=kernels[i], dilations=dilations[i], paired)
    }
    y = total / len(kernels)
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

layer ScaleDiscriminator(wave: [N, 1, T]) -> (logits: [N, _]) {
    """Judges the smoothed waveform with strided, grouped convolutions, as in MelGAN."""
    h = LeakyReLU(Conv(wave, out=128, kernel=15, pad=:same), slope=0.1)
    for (out, stride, groups) in ((128, 2, 4), (256, 2, 16), (512, 4, 16), (1024, 4, 16), (1024, 1, 16)) {
        h = LeakyReLU(Conv(h; out, kernel=41, stride, groups, pad=20), slope=0.1)
    }
    h = LeakyReLU(Conv(h, out=1024, kernel=5, pad=:same), slope=0.1)
    logits = Flatten(Conv(h, out=1, kernel=3, pad=:same))
}

model HiFiGAN(mel: [N, 80, T]; channels: int = 512, rates: (int...) = (8, 8, 2, 2),
              up_kernels: (int...) = (16, 16, 4, 4), kernels: (int...) = (3, 7, 11),
              dilations: ((int...)...) = ((1, 3, 5), (1, 3, 5), (1, 3, 5)), paired: bool = true)
    -> (wave: [N, 1, _]) {
    """
    Generator V1: the waveform in [-1, 1] of a log-mel spectrogram. Every stage repeats the
    signal `rates[i]` times finer with half of the channels, 256 samples per frame in total. V2
    has 128 channels; V3 has 256, `rates=(8, 8, 4)`, `up_kernels=(16, 16, 8)`,
    `kernels=(3, 5, 7)`, `dilations=((1, 2), (2, 6), (3, 12))` and `paired=false`.
    """
    x = Conv(mel, out=channels, kernel=7, pad=:same)
    for i in 0:len(rates) {
        x = ConvTranspose(LeakyReLU(x, slope=0.1), out=channels ÷ 2^(i + 1), kernel=up_kernels[i],
                          stride=rates[i], pad=(up_kernels[i] - rates[i]) ÷ 2)
        x = MultiReceptiveFieldFusion(x; kernels, dilations, paired)
    }
    wave = Tanh(Conv(LeakyReLU(x, slope=0.01), out=1, kernel=7, pad=:same))
}

model HiFiGANPeriodDiscriminators(wave: [N, 1, T])
    -> (p2: [N, _], p3: [N, _], p5: [N, _], p7: [N, _], p11: [N, _]) {
    """
    Multi-period discriminator of the training: scores near 1 for recordings and near 0 for
    generated speech, one for every patch of each of the five images.
    """
    p2 = PeriodDiscriminator(wave, period=2)
    p3 = PeriodDiscriminator(wave, period=3)
    p5 = PeriodDiscriminator(wave, period=5)
    p7 = PeriodDiscriminator(wave, period=7)
    p11 = PeriodDiscriminator(wave, period=11)
}

model HiFiGANScaleDiscriminators(wave: [N, 1, T]) -> (s1: [N, _], s2: [N, _], s3: [N, _]) {
    """Multi-scale discriminator of the training: the waveform and two smoothed versions of it."""
    half = AvgPool(wave, kernel=4, stride=2, pad=2, count_pad=true)
    quarter = AvgPool(half, kernel=4, stride=2, pad=2, count_pad=true)
    s1 = ScaleDiscriminator(wave)
    s2 = ScaleDiscriminator(half)
    s3 = ScaleDiscriminator(quarter)
}
```

- **Fidelity:** faithful to the official code; the defaults are V1, the other sizes are in the
  docstring of `HiFiGAN`. The weights are those after weight and spectral normalization, as at
  inference. Left out: the mel filters, the losses and the intermediate features of the
  discriminators that the feature matching compares.
- **Checked:** against a transcription of the official `models.py` with released weights. Generator
  V1: at most 3.3e-5 (values within ±0.41) for real speech with the universal model, 1.4e-6 for
  random input, also with the LJSpeech weights of fairseq; V2 and V3 with random weights 4.9e-5.
  Both discriminators with the weights of the universal model: 4.1e-6. The scale discriminators
  score a recording with 0.86 to 0.94 on average and its copy made by the generator with 0.39 to
  0.48. [Whisper](whisper.md) Base writes the same text for the copy of a LibriSpeech recording as
  for the original.
- **Parameters:** 13,926,017 for V1, 925,985 for V2 and 1,462,273 for V3, as in the paper (13.92M,
  0.92M, 1.46M); the released files hold 10,113 more for the weight normalization. The period
  discriminators have 41,092,165, the scale discriminators 29,610,627.
- **Std ops:** `Conv`, `LeakyReLU`, `Reshape`, `Pad`, `Flatten`, `ConvTranspose`, `Tanh`, `AvgPool`.
- **Local layers:** `ResBlock`, `MultiReceptiveFieldFusion`, `PeriodDiscriminator` and
  `ScaleDiscriminator`.
- **ONNX:** all models export with `sinnd-onnx`: `HiFiGAN` with 205 nodes,
  `HiFiGANPeriodDiscriminators` with 117, `HiFiGANScaleDiscriminators` with 50.

## References

- **Paper:** Jungil Kong, Jaehyeon Kim, Jaekyoung Bae, "HiFi-GAN: Generative Adversarial Networks
  for Efficient and High Fidelity Speech Synthesis", NeurIPS 2020.
  <https://arxiv.org/abs/2010.05646>
- **Code:** <https://github.com/jik876/hifi-gan>, audio samples at
  <https://jik876.github.io/hifi-gan-demo/>
- **Reference implementation:** `SpeechT5HifiGan` in Hugging Face transformers,
  <https://huggingface.co/docs/transformers/model_doc/speecht5>
- **Further reading:** Kundan Kumar et al., "MelGAN: Generative Adversarial Networks for Conditional
  Waveform Synthesis", NeurIPS 2019, <https://arxiv.org/abs/1910.06711>; Ryuichi Yamamoto, Eunwoo
  Song, Jae-Min Kim, "Parallel WaveGAN: A fast waveform generation model based on generative
  adversarial networks with multi-resolution spectrogram", ICASSP 2020,
  <https://arxiv.org/abs/1910.11480>; Ryan Prenger, Rafael Valle, Bryan Catanzaro, "WaveGlow: A
  Flow-based Generative Network for Speech Synthesis", ICASSP 2019,
  <https://arxiv.org/abs/1811.00002>; Sang-gil Lee, Wei Ping, Boris Ginsburg, Bryan Catanzaro,
  Sungroh Yoon, "BigVGAN: A Universal Neural Vocoder with Large-Scale Training", ICLR 2023,
  <https://arxiv.org/abs/2206.04658>, code at <https://github.com/NVIDIA/BigVGAN>
