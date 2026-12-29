---
name: WaveNet
aliases: [WaveNet vocoder]
authors: [Aaron van den Oord, Sander Dieleman, Heiga Zen, Karen Simonyan, Oriol Vinyals, et al.]
organization: [Google DeepMind]
published: 2016-09-12
field: speech
fields: [audio, sequence]
tags: [cnn, dilated-convolution, causal-convolution, autoregressive, audio-generation, text-to-speech, waveform, mu-law, softmax]
parameters:
  WaveNet (chaconne model of pytorch-wavenet): 1.8M
  WaveNet vocoder (LJSpeech model of wavenet_vocoder): 24.7M
compute:
  WaveNet (chaconne model of pytorch-wavenet): 28.8 GMACs per second of audio @ 16 kHz
license: MIT (reference implementations and their checkpoints); no official code or weights
sinnd: faithful
---

# WaveNet

WaveNet is a deep generative model of raw audio waveforms: it models the next 16-bit audio sample as
a categorical distribution over 256 μ-law-companded values, conditioned on the earlier samples
through a stack of causal dilated convolutions. In the paper its speech was rated more natural than
that of the best parametric and concatenative TTS systems of Google (MOS above 4.0).

## Purpose and applications

Audio generation had been done with parametric vocoders or concatenative units built from
hand-designed acoustic features; those systems separate the waveform from the model and lose quality
at the vocoder. WaveNet models the raw waveform directly as a product of conditional probabilities
(`p(x) = Π p(x_t | x_<t)`, §2), so the likelihood is tractable, training is parallel over all
timesteps, and generation can condition on speaker identity or text-derived features without
changing the network. The paper uses it for multi-speaker speech generation on VCTK, text-to-speech
in North American English and Mandarin, music modeling on MagnaTagATune and solo piano, and phoneme
recognition on TIMIT; for longer contexts it proposes smaller context stacks that condition the main
network (§2.6). The architecture became the basis of neural vocoders: [Tacotron 2](tacotron.md)
conditions a WaveNet on mel spectrograms, and Parallel WaveNet, WaveRNN and WaveGlow were developed
to make the generation faster.

## Key innovations

- **Dilated causal convolutions** (§2.1): a causal convolution pads only the left, so position `t`
  sees `x_1 ... x_t` and never the future. Dilations double every layer up to 512 and then repeat
  (1, 2, 4, ..., 512, 1, 2, ..., 512, ...), so the receptive field grows exponentially with depth
  while every layer keeps the input resolution and costs the same as a width-2 convolution.
- **Softmax over μ-law-companded samples** (§2.2): the raw signal is compressed with
  `f(x) = sign(x) ln(1 + μ|x|) / ln(1 + μ)` (`μ = 255`) and quantized to 256 values, which turns the
  waveform into a 256-way categorical distribution. The softmax is tractable and models arbitrary
  sample distributions without a Gaussian or mixture assumption.
- **Gated activation units** (§2.3, Eq. 2): `z = tanh(W_f,k * x) ⊙ σ(W_g,k * x)`, taken from the
  gated PixelCNN, with separate causal dilated filter and gate convolutions. The paper observed it
  worked significantly better than a ReLU for audio.
- **Residual and parameterized skip connections** (§2.4): every block adds a 1x1 residual projection
  back to its input and a 1x1 skip projection into a sum that feeds the output head, which speeds up
  the convergence and allows much deeper models.
- **Global and local conditioning** (§2.5): global conditioning adds a learned projection of a
  single vector (e.g. a speaker one-hot) as a bias in every gated unit; local conditioning adds a
  1x1 projection of a time series at audio resolution (learned upsampling of linguistic features and
  log F0), letting one architecture drive TTS and multi-speaker generation.

## Architecture

Reference variant: the released `chaconne` model of `vincentherrmann/pytorch-wavenet`: 3 stacks of
10 dilated layers, dilations 1, 2, 4, 8, 16, 32, 64, 128, 256, 512 repeated three times, filter
width 2, 32 residual channels, 32 dilation channels for each of the filter and gate branches, 1024
skip channels, 512 end channels, 256 μ-law classes and biases in every convolution. The initial
layer is a 1x1 convolution from the 256-channel one-hot input to 32 residual channels; the paper's
Figure 4 labels this input stage a causal convolution and the TensorFlow reference implementation
uses a width-2 causal convolution there. The model has 1,834,592 parameters and a receptive field of
`1 + 3 * (1 + 2 + ... + 512) = 3070` samples, 192 ms at 16 kHz. The paper's TTS experiments report a
240 ms receptive field and its multi-speaker experiments about 300 ms; it does not specify the
channel widths.

The second variant is the vocoder of `r9y9/wavenet_vocoder` for LJSpeech at 22.05 kHz, a public
model with the changes of Parallel WaveNet and Tacotron 2: it reads real samples instead of one-hot
codes, has filter width 3, 4 cycles of 6 layers (dilations 1 to 32, a receptive field of 505 samples
or 23 ms), 512 residual, 2 x 256 gate and 256 skip channels, and gives a mixture of 10 logistic
distributions for 16-bit samples. An 80-band mel spectrogram with one frame for every 256 samples is
upsampled by four transposed convolutions and added to filter and gate of every block (§2.5).
Residual sums and the running sum of the skip connections are multiplied by `√0.5`.

Each of the 30 residual blocks of the chaconne model has two causal dilated convolutions of kernel 2
with the same dilation `d` (left zero padding of `d`, no right padding), producing `tanh` filter and
`sigmoid` gate activations, multiplied elementwise. A 1x1 convolution maps the gated output back to
the 32 residual channels and is added to the block input; another 1x1 convolution maps it to the
1024 skip channels and is added to the skip sum. After all blocks the skip sum is passed through two
ReLU + 1x1 convolution stages (1024 -> 512 -> 256) and transposed to logits.

| Stage | Operation | Output shape |
|---|---|---|
| Input | μ-law quantized waveform samples as class ids, one-hot encoded | `[N, T]`, `[N, 256, T]` |
| Initial convolution | 1x1 convolution with bias, 256 -> 32 channels | `[N, 32, T]` |
| Dilated stack | 3 stacks x 10 blocks; dilations 1, 2, 4, 8, 16, 32, 64, 128, 256, 512; causal filter and gate convolutions (kernel 2), `tanh(filter) .* sigmoid(gate)`, 1x1 residual 32 -> 32 added to input, 1x1 skip 32 -> 1024 added to skip sum | `[N, 32, T]`, `[N, 1024, T]` |
| Output | sum of skips, ReLU, 1x1 convolution 1024 -> 512, ReLU, 1x1 convolution 512 -> 256 | `[N, 256, T]` |
| Logits | transposed; softmax gives a distribution over the next sample, `logits[t]` predicting the sample after `codes[t]` | `[N, T, 256]` |

## Features

- **Input:** raw audio waveform; in the paper 16-bit PCM at 16 kHz is μ-law companded and quantized
  to 8 bits (256 values, `μ = 255`) for the softmax. The block takes the class ids and builds the
  one-hot input in the graph; companding is preprocessing. The vocoder reads and gives real samples
  in [-1, 1].
- **Causality and resolution:** every operation is causal and keeps the temporal resolution, so
  training runs in parallel over all `T` positions while generation feeds one predicted sample back
  at a time. The receptive field is finite: 3070 samples (192 ms at 16 kHz) for the released 3 x 10
  configuration; the paper reports 240 ms for TTS and about 300 ms for VCTK.
- **Conditioning:** global conditioning with a speaker one-hot (a learned bias added to filter and
  gate pre-activations) and local conditioning with a time-aligned feature sequence (1x1 projection
  in each gated unit, after learned transposed-convolution upsampling). The chaconne model is
  unconditional, the vocoder has local conditioning.
- **Generation:** one sample is drawn from the softmax and fed back at a time; the reference
  repository adds a temperature and fast incremental generation by caching each layer's queue (no
  change to the function), as in the block.
- **Checkpoints and code:** DeepMind did not release official code or weights. The MIT-licensed
  `vincentherrmann/pytorch-wavenet` repository contains a 7.8 MB chaconne music snapshot (the 3 x 10
  configuration above), `r9y9/wavenet_vocoder` (MIT) links to vocoders for LJSpeech and CMU ARCTIC,
  and `ibab/tensorflow-wavenet` (MIT) is a TensorFlow port with a width-2 causal input convolution
  and 5 x 10 layers by default.

## Compute and data

- **Training data:** VCTK English multi-speaker corpus (44 hours, 109 speakers; §3.1); Google's
  North American English (24.6 hours) and Mandarin Chinese (34.8 hours) single-female TTS datasets
  (§3.2); MagnaTagATune (about 200 hours, 29-second clips, 188 tags) and a YouTube solo-piano set
  (about 60 hours, §3.3); TIMIT for phoneme recognition (§3.4).
- **Training cost:** the paper does not report hardware, batch size, optimizer, learning rate or
  training time. It notes that the predictions for all timesteps are made in parallel during
  training, while generation is sequential.
- **Results:** TTS mean opinion score (5-point scale, Table 1, North American English / Mandarin):
  WaveNet (linguistic features + log F0) 4.21 ± 0.081 / 4.08 ± 0.085, against LSTM-RNN parametric
  3.67 / 3.79, HMM concatenative 3.86 / 3.47, natural 8-bit μ-law 4.46 / 4.25 and natural 16-bit PCM
  4.55 / 4.21. The gap to natural speech fell from 0.69 to 0.34 (51%) in English and from 0.42 to
  0.13 (69%) in Mandarin. In paired comparisons WaveNet with log F0 was preferred over the best
  baseline in both languages; without log F0 it sometimes stressed the wrong words. On TIMIT WaveNet
  reached 18.8% phone error rate with 160x mean-pooling to 10 ms frames, to the authors' knowledge
  the best score of a model trained directly on raw audio (§3.4). Music samples were evaluated
  subjectively: enlarging the receptive field was crucial, and even with several seconds genre,
  instrumentation and volume varied from second to second.
- **Reference compute:** 1,800,192 MACs per output sample, or 28.8 GMACs per second of 16 kHz audio
  (analytic count for the released 3 x 10 model, one pass per sample).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Global conditioning | 2016 | speaker one-hot projected to a bias in every gated unit; one model for 109 VCTK speakers, receptive field about 300 ms | — |
| Local conditioning | 2016 | linguistic features and log F0, upsampled and projected into each gated unit; receptive field 240 ms, MOS 4.21 / 4.08 | — |
| `ibab/tensorflow-wavenet` | 2016 | TensorFlow port with a width-2 initial causal convolution, 5 x 10 layers and 512 skip channels | — |
| Parallel WaveNet | 2017 | a trained WaveNet (24 kHz, 16-bit samples, mixture of logistics) is distilled into an inverse autoregressive flow that generates all samples in parallel: over 500,000 samples per second instead of 172 on a P100, MOS 4.41 for both | — |
| WaveNet of Tacotron 2 | 2017 | conditioned on mel spectrograms, 30 layers in 3 cycles, mixture of 10 logistics | [Tacotron 2](tacotron.md) |
| WaveRNN | 2018 | single-layer recurrent network with a dual softmax for the high and the low 8 bits of 16-bit samples; 4 times real time on a P100 | — |
| WaveGlow | 2018 | flow-based vocoder with one network and one loss, no sampling loop: more than 25 times real time on a V100 | — |
| Graph WaveNet | 2019 | its gated layers with graph convolutions between them, for traffic at many sensors | [Graph WaveNet](graph-wavenet.md) |
| HiFi-GAN | 2020 | GAN vocoder with multi-period and multi-scale discriminators; its small version runs 13.4 times faster than real time on a CPU | [HiFi-GAN](hifi-gan.md) |

## Lineage

- **Predecessors:** [PixelCNN](pixelcnn.md) (causal factorization, 256-way softmax and the gated
  activation of its conditional version), dilated convolutions for segmentation (Chen et al.; Yu and
  Koltun), [ResNet](resnet.md) (residual connections).
- **Successors:** [ByteNet](bytenet.md) (dilated convolutions for text, one month later), Parallel
  WaveNet, WaveRNN, WaveGlow and [HiFi-GAN](hifi-gan.md) as vocoders, [Tacotron 2](tacotron.md),
  [TCN](tcn.md) for sequence modelling in general and [Conv-TasNet](conv-tasnet.md) for the
  separation of speakers.

## Strengths and weaknesses

### Strengths

- Models raw audio directly with an exact categorical likelihood and no vocoder; naturalness above
  4.0 MOS on both TTS datasets, at least halving the gap between the best synthetic and natural
  speech.
- One architecture covers multi-speaker generation, TTS, music and discrimination through
  conditioning, and one trained model can switch voices with the speaker identity.
- Training is parallel over all timesteps, unlike an RNN at the same receptive field; the receptive
  field grows exponentially with depth (1024 samples per 10-layer block) while each layer stays a
  width-2 convolution.
- Simple, regular block (two dilated convolutions, gated activation, two 1x1 convolutions) with a
  released small reference checkpoint and straightforward ONNX export.

### Weaknesses

- Generation is sequential: one step per sample, 16,000 for a second of audio. An implementation of
  the authors with cached states reached 172 samples per second on a P100 (Parallel WaveNet paper).
- The finite receptive field (192 ms for the released model; 240-300 ms in the paper) limits
  long-range prosody and musical structure.
- 8-bit μ-law quantization limits the fidelity: natural speech falls from MOS 4.55 to 4.46 in
  English. Parallel WaveNet attributes the rise of its teacher from 4.21 to 4.41 to 24 kHz, 16-bit
  samples.
- No official code, weights, or hyper-parameter table were released for the paper's experiments;
  available checkpoints are from third-party re-implementations with different configs.

## SiNND

```sinnd
import std.nn

layer GatedBlock(x: [N, D, T], past: [N, D, P], c: [N, C, T] = nothing;
                 channels: int, skip: int, dilation: int, scaled: bool)
    -> (y: [N, D, T], to_output: [N, skip, T], next_past: [N, D, P]) {
    """
    Residual block (paper Fig. 4, Eq. 2): a dilated causal convolution for the filter and the
    gate, `tanh(filter) .* sigmoid(gate)`, and one 1x1 convolution each for the residual and the
    skip connection.

    Args:
        past: the inputs of the convolution before `x`; zeros before the first sample.
        c: conditioning at the rate of the samples, added to filter and gate after a 1x1
            convolution (paper §2.5).
        scaled: multiplies the residual sum by `√0.5`.
    """
    text = Concat(past, x, axis=2)
    h = Conv(text; out=2channels, kernel=P ÷ dilation + 1, dilation)
    if !isnothing(c) {
        h = h + Conv(c, out=2channels, kernel=1)
    }
    (filter, gate) = Split(h, (channels, channels), axis=1)
    z = Tanh(filter) .* Sigmoid(gate)
    y = x + Conv(z, out=D, kernel=1)
    if scaled {
        y = y * sqrt(0.5)
    }
    to_output = Conv(z, out=skip, kernel=1)
    next_past = text[:, :, T:end]
}

layer DilatedStack(x: [N, D, T], history: [N, D, H], c: [N, C, T] = nothing;
                   layers: int, cycles: int, kernel: int, channels: int, skip: int,
                   scaled: bool = false)
    -> (y: [N, skip, T], next_history: [N, D, H]) {
    """
    `cycles` times `layers` blocks with the dilations 1, 2, 4, ..., and the sum of their skip
    connections. `history` holds the past inputs of all blocks one after the other, so that the
    same layer reads a whole signal or continues it sample by sample.
    """
    let reach = (kernel - 1) * (2^layers - 1)
    assert H == cycles * reach, "`history` needs the past of every block"
    y = zeros([N, skip, T])
    pasts = for i in 0:cycles * layers {
        let dilation = 2^(i % layers)
        let from = i ÷ layers * reach + (kernel - 1) * (dilation - 1)
        past = history[:, :, from:from + (kernel - 1) * dilation]
        (x, s, next) = GatedBlock(x, past, c; channels, skip, dilation, scaled)
        y = y + s
        if scaled && i > 0 {
            y = y * sqrt(0.5)
        }
        yield next
    }
    next_history = Concat(pasts..., axis=2)
}

layer SoftmaxWaveNet(@dtype(:int64) codes: [N, T], history: [N, D, H];
                     classes: int, layers: int, cycles: int, kernel: int, channels: int,
                     skip: int, hidden: int)
    -> (logits: [N, T, classes], next_history: [N, D, H]) {
    """One-hot samples, a 1x1 convolution, the stack and two 1x1 convolutions with ReLU."""
    onehot = Where(Unsqueeze(codes, axis=1) .== Unsqueeze(arange(classes), axis=1), 1.0, 0.0)
    x = Conv(onehot, out=D, kernel=1)
    (y, next_history) = DilatedStack(x, history; layers, cycles, kernel, channels, skip)
    y = Conv(ReLU(y), out=hidden, kernel=1)
    logits = Conv(ReLU(y), out=classes, kernel=1)'
}

model WaveNet(@dtype(:int64) codes: [N, T]; classes: int = 256, dim: int = 32,
              channels: int = 32, skip: int = 1024, hidden: int = 512, layers: int = 10,
              cycles: int = 3, kernel: int = 2) -> (logits: [N, T, classes]) {
    """
    WaveNet over audio samples in 8-bit μ-law code (paper §2). `logits[:, t]` scores the sample
    after `codes[:, t]`.
    """
    history = zeros([N, dim, cycles * (kernel - 1) * (2^layers - 1)])
    (logits, _) = SoftmaxWaveNet(codes, history; classes, layers, cycles, kernel, channels, skip,
                                 hidden)
}

model WaveNetGenerate(@dtype(:int64) codes: [N, P]; classes: int = 256, dim: int = 32,
                      channels: int = 32, skip: int = 1024, hidden: int = 512, layers: int = 10,
                      cycles: int = 3, kernel: int = 2, samples: int = 16000,
                      temperature: float = 1.0)
    -> (audio: [N, P + samples]) {
    """
    Continues the signal `codes` by `samples` samples, each drawn from the softmax of the scores
    divided by `temperature`, and decodes the μ-law. Every step computes one sample of every
    convolution and keeps their past inputs.
    """
    let net = SoftmaxWaveNet(; classes, layers, cycles, kernel, channels, skip, hidden)
    history = zeros([N, dim, cycles * (kernel - 1) * (2^layers - 1)])
    (logits, history) = net(codes, history)
    scores = logits[:, P - 1]
    drawn = scan _ in arange(samples) {
        noise = -log(-log(random_uniform_like(scores, low=1.2e-38)))           # Gumbel noise
        code = ArgMax(scores / temperature + noise, axis=-1)
        (next, history) = net(Unsqueeze(code, axis=1), history)
        scores = next[:, 0]
        yield code
    }
    level = arange(classes, step=1.0) * 2.0 / classes - 1.0
    decoded = sign(level) .* (exp(abs(level) * log(classes + 1.0)) - 1.0) / classes
    audio = Gather(decoded, Concat(codes, drawn', axis=1))
}

layer MelWaveNet(x: [N, T], c: [N, M, T], history: [N, D, H];
                 mixtures: int, layers: int, cycles: int, kernel: int, channels: int, skip: int)
    -> (y: [N, T, 3mixtures], next_history: [N, D, H]) {
    """
    The stack with conditioning `c` over real samples in [-1, 1]. It gives the logits, the means
    and the logarithms of the scales of a mixture of logistic distributions.
    """
    h = Conv(Unsqueeze(x, axis=1), out=D, kernel=1)
    (h, next_history) = DilatedStack(h, history, c; layers, cycles, kernel, channels, skip,
                                     scaled=true)
    h = Conv(ReLU(h), out=skip, kernel=1)
    y = Conv(ReLU(h), out=3mixtures, kernel=1)'
}

layer Upsample(mel: [N, M, F]; factors: (int...)) -> (c: [N, M, F * prod(factors)]) {
    """Learned upsampling from frames to samples: transposed convolutions over 3 mel bands."""
    x = Unsqueeze(mel, axis=1)
    for factor in factors {
        x = ReLU(ConvTranspose(x, out=1, kernel=(3, factor), stride=(1, factor), pad=(1, 0)))
    }
    c = Squeeze(x, axis=1)
}

model WaveNetVocoder(mel: [N, 80, F], audio: [N, F * prod(factors)]; dim: int = 512,
                     channels: int = 256, skip: int = 256, layers: int = 6, cycles: int = 4,
                     kernel: int = 3, mixtures: int = 10, factors: (int...) = (4, 4, 4, 4))
    -> (y: [N, F * prod(factors), 3mixtures]) {
    """
    WaveNet that turns a mel spectrogram into 16-bit speech, as in Tacotron 2. `y[:, t]` is the
    distribution of the sample after `audio[:, t]`.
    """
    history = zeros([N, dim, cycles * (kernel - 1) * (2^layers - 1)])
    (y, _) = MelWaveNet(audio, Upsample(mel; factors), history; mixtures, layers, cycles, kernel,
                        channels, skip)
}

model WaveNetVocoderGenerate(mel: [N, 80, F]; dim: int = 512, channels: int = 256,
                             skip: int = 256, layers: int = 6, cycles: int = 4, kernel: int = 3,
                             mixtures: int = 10, factors: (int...) = (4, 4, 4, 4))
    -> (audio: [N, F * prod(factors)]) {
    """
    Speech for a mel spectrogram, sample by sample: a component of the mixture is drawn, then a
    value of its logistic distribution. The first step reads a zero.
    """
    let net = MelWaveNet(; mixtures, layers, cycles, kernel, channels, skip)
    history = zeros([N, dim, cycles * (kernel - 1) * (2^layers - 1)])
    x = zeros([N])
    audio = scan c in Upsample(mel; factors)', axis=1 {
        (y, history) = net(Unsqueeze(x, axis=1), Unsqueeze(c, axis=2), history)
        (scores, means, log_scales) = Split(y[:, 0], (mixtures, mixtures, mixtures), axis=1)
        u = random_uniform_like(y[:, 0, 0:mixtures + 1], low=1e-5, high=1.0 - 1e-5)
        chosen = ArgMax(scores - log(-log(u[:, 0:mixtures])), axis=1, keepdims=true)
        mean = GatherElements(means, chosen, axis=1)[:, 0]
        scale = exp(GatherElements(log_scales, chosen, axis=1)[:, 0])
        v = u[:, mixtures]
        x = min(max(mean + scale .* (log(v) - log(1.0 - v)), -1.0), 1.0)
        yield x
    }
}
```

- **Fidelity:** faithful to two public models: `WaveNet` and `WaveNetGenerate` to the chaconne model
  of `pytorch-wavenet`, `WaveNetVocoder` and `WaveNetVocoderGenerate` to the LJSpeech model of
  `wavenet_vocoder` (commit `2092a64`). Filter and gate are one convolution with twice the channels,
  the same function as two. Left out: global conditioning and context stacks (no public weights),
  the μ-law encoder, the mel spectrogram and the training.
- **Start of the signal:** the past of every convolution starts with zeros, as in the fast
  generation of the references; the training code of `pytorch-wavenet` only uses outputs with the
  whole past of 3,070 samples.
- **μ-law:** the output is decoded as in `pytorch-wavenet`, with `μ = 256` and the levels
  `2 code / 256 - 1`; the paper has `μ = 255`.
- **Checked:** with the released weights the scores of the chaconne model differ by at most 8.6e-5
  (range -89 to 4.4) from a transcription of the reference for all outputs with the whole past, and
  with equal random numbers for all scores 200 generated samples are the same. The mixture
  parameters of the vocoder differ by at most 7.2e-6 (range -5.9 to 9.6), and 256 generated samples
  by 4.4e-7. The music and speech were not judged.
- **Parameters:** 1,834,592 and 24,693,586, as in the released files (without the factors of the
  weight normalization). One output sample of the chaconne model costs 1,800,192 MACs.
- **Std ops:** `Concat`, `Conv`, `Split`, `Tanh`, `Sigmoid`, `sqrt`, `zeros`, `Where`, `Unsqueeze`,
  `arange`, `ReLU`, `log`, `random_uniform_like`, `ArgMax`, `sign`, `exp`, `abs`, `Gather`,
  `ConvTranspose`, `Squeeze`, `GatherElements`, `min`, `max`.
- **Local layers:** `GatedBlock`, `DilatedStack`, `SoftmaxWaveNet`, `MelWaveNet` and `Upsample`.
- **ONNX:** all four models export with `sinnd-onnx`: `WaveNet` with 419 nodes, `WaveNetVocoder`
  with 440, the generators with 829 and 481 in a `Scan`. onnxruntime 1.32 has no opset 22 kernel for
  the random numbers, so export the generators with `--opset 21` to run them there.

## References

- **Paper:** Aaron van den Oord, Sander Dieleman, Heiga Zen, Karen Simonyan, Oriol Vinyals, Alex
  Graves, Nal Kalchbrenner, Andrew Senior, Koray Kavukcuoglu, "WaveNet: A Generative Model for Raw
  Audio", 2016. <https://arxiv.org/abs/1609.03499>
- **Code:** none by the authors.
- **Reference implementations:** <https://github.com/vincentherrmann/pytorch-wavenet> (with the
  chaconne model), <https://github.com/r9y9/wavenet_vocoder> (with links to the vocoders),
  <https://github.com/ibab/tensorflow-wavenet>
- **Further reading:** - Aaron van den Oord et al., "Conditional Image Generation with PixelCNN
  Decoders", 2016. <https://arxiv.org/abs/1606.05328> - Aaron van den Oord et al., "Parallel
  WaveNet: Fast High-Fidelity Speech Synthesis", 2017. <https://arxiv.org/abs/1711.10433> - Nal
  Kalchbrenner et al., "Efficient Neural Audio Synthesis" (WaveRNN), 2018.
  <https://arxiv.org/abs/1802.08435> - Ryan Prenger, Rafael Valle, Bryan Catanzaro, "WaveGlow: A
  Flow-based Generative Network for Speech Synthesis", 2018. <https://arxiv.org/abs/1811.00002> -
  Jungil Kong, Jaehyeon Kim, Jaekyoung Bae, "HiFi-GAN: Generative Adversarial Networks for Efficient
  and High Fidelity Speech Synthesis", 2020. <https://arxiv.org/abs/2010.05646>
