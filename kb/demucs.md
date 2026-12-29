---
name: Demucs
aliases: [Hybrid Demucs, Hybrid Transformer Demucs, HT Demucs]
authors: [Alexandre Défossez, Nicolas Usunier, Léon Bottou, Francis Bach]
organization: [Facebook AI Research, INRIA, École Normale Supérieure]
published: 2019-09-03
field: audio

tags: [source-separation, music, waveform, u-net, encoder-decoder, convolutional, lstm, glu, hybrid, transformer, cross-attention, stft]
parameters:
  Demucs (first paper, 48 channels): 149.5M
  Demucs (first release, 100 channels): 648.5M
  Hybrid Transformer Demucs (paper, 384 dims): 26.9M
  Hybrid Transformer Demucs (htdemucs, 512 dims): 42.0M
license: MIT
sinnd: faithful
---

# Demucs

Demucs is a family of music source separation networks that estimate the drums, bass, other and
vocals stems directly from a stereo mixture waveform. The original 2019 model combined a strided
convolutional encoder, a bidirectional LSTM and a transposed-convolution decoder; subsequent
releases made the architecture hybrid in the time and spectrogram domains (Hybrid Demucs) and
replaced its innermost layers by a cross-domain Transformer (Hybrid Transformer Demucs, HT Demucs),
reaching 9.20 dB SDR on MUSDB18-HQ with extra training data.

## Purpose and applications

Music source separation splits a mixed song into its constituent instruments. Spectrogram methods
predict masks over a fixed STFT and reconstruct with the mixture phase, which ties them to the
analysis window and leaves phase-estimation artifacts; waveform methods model the signal end to end.
Demucs was built to close the gap to spectrogram systems on the MUSDB benchmark: it keeps a large
U-Net waveform encoder-decoder and a recurrent bottleneck, outperforming Wave-U-Net by 1.6 points of
SDR, and adds a semi-supervised remixing scheme that uses unlabeled songs with one silent source
(§1, §4). Its successors won the Sony Music Demixing Challenge of 2021 (Hybrid Demucs) and are used
to extract single instruments or to remove the voice for karaoke.

## Key innovations

- **Waveform U-Net with large stride and synthesis decoder** (2019, §3): a six-layer encoder of
  kernel-8 stride-4 convolutions with ReLU and 1x1 GLU projections, a two-layer bidirectional LSTM
  of 1,536 hidden units, and a symmetric decoder that adds the encoder skip, applies a context
  convolution with GLU and a transposed convolution of kernel 8 and stride 4. The large stride
  shortens the sequence and so allows many channels; the transposed convolution synthesizes the
  waveform instead of filtering an interpolated signal.
- **Unlabeled data remixing** (2019, §4): a classifier finds excerpts where one source is silent;
  mixing such an excerpt with an isolated source from the labeled set gives exact supervision for
  that source and weak sum supervision for the others. This adds about 0.3 dB SDR from 2,000
  unlabeled songs and needs no adversarial loss.
- **Compressed residual branches** (Hybrid Demucs, 2021): every encoder layer has two residual
  branches of a dilated convolution to few channels, normalization, GELU, a gated convolution back
  and LayerScale; the two innermost layers also have an LSTM and local attention in them, which
  replaces the LSTM between encoder and decoder.
- **Hybrid time/spectral bi-U-Net** (Hybrid Demucs, 2021): two parallel U-Nets, one on the waveform
  and one on the complex STFT (real and imaginary parts as channels), have such strides that both
  have the same shape after the fifth layer, where they are summed for a common sixth one. Learned
  embeddings of the frequencies allow the convolutions over them to differ. The waveform output is
  summed with the inverse STFT of the spectral branch.
- **Cross-domain Transformer** (Hybrid Transformer Demucs, 2022, §3): the outermost four encoder and
  decoder layers stay convolutional; the innermost two are replaced by a cross-domain Transformer
  encoder of depth 5 that alternates self-attention within each domain and cross-attention across
  the waveform and spectral representations, with 384-dimensional tokens, 8 heads, a 4× GELU
  feed-forward network, LayerScale initialized at 1e-4, and 1-D and 2-D sinusoidal positional
  encodings. Sparse LSH attention extends the context to 12.2 seconds for the best model.

## Architecture

Reference variant: the paper's 48-channel Demucs (2019): `C_0 = 2` stereo inputs, `C_1 = 48`,
`C_i = 2 C_{i-1}` up to `C_6 = 1,536`, depth 6, kernel 8, stride 4, decoder context 3, and a
two-layer bidirectional LSTM of hidden size 1,536. The model uses no batch normalization (the paper
found it detrimental); all convolutions have bias. The text of the paper concatenates the skip
connections and has two convolutions in every decoder layer; the released code adds them and has
one, and the block follows the code.

| Stage | Operation | Output shape |
|---|---|---|
| Input | stereo mixture waveform at 44.1 kHz | `[N, 2, T]` |
| Encoder 1-6 | Conv1d kernel 8, stride 4, ReLU, then 1x1 Conv and GLU (channels 48, 96, 192, 384, 768, 1,536) | `[N, 1536, L_6]` |
| Bottleneck | two-layer bidirectional LSTM, hidden 1,536, then a linear map 3,072 -> 1,536 | `[N, 1536, L_6]` |
| Decoder 6-1 | center-trimmed skip addition, context Conv1d kernel 3 and GLU, ConvTranspose1d kernel 8 stride 4, ReLU except on the last layer (channels 768 ... 48 -> 8) | `[N, 8, L_out]` |
| Output | pad input to the valid length, center-trim the output back to `T`, reshape into sources and audio channels | `[N, 4, 2, T]` |

The mixture is padded to `4096 k + 5460` samples with the smallest `k` that suffices; then every
layer uses all its input. Without further padding every convolution of the decoder shortens the
signal, so the skip connections and the output are trimmed. The 48-channel model has 149,462,504
parameters: encoder blocks 18,870,384, bidirectional LSTM and projection 99,141,120, decoder blocks
31,451,000.

The second variant is the released `htdemucs`, Hybrid Transformer Demucs, which has two parallel
four-layer branches: a waveform branch on `[N, 2, T]` and a spectral branch on the complex STFT
(2048 frequency bins from a 4096-point Hann STFT at hop 1024, real and imaginary parts in the
channel dimension), each with convolutions of kernel 8 and stride 4 over the time or the
frequencies, two residual branches per layer, also in the decoder, and skip connections; a learned
embedding of the frequencies is added after the first spectral layer. A segment of 7.8 seconds
becomes a map of 8 bands x 336 frames and 1,344 steps with 384 channels each. They are projected to
512 channels, flattened into tokens with sinusoidal positions, pass through a cross-domain
Transformer of 5 layers (self-attention in the layers 1, 3 and 5, cross-attention in 2 and 4), and
return to the two U-Net decoders; the spectral decoder's complex output goes through the inverse
STFT and is added to the waveform decoder output. The cross-domain Transformer uses layer
normalization before attention and the feed-forward block, a normalization over all tokens after
each layer, and weights of its own for each domain.

## Features

- **Input and output:** stereo raw audio at 44.1 kHz; 5-second segments in the training of the first
  model, 7.8 seconds for `htdemucs`, longer tracks at inference in chunks. Four stereo stems (drums,
  bass, other, vocals); `htdemucs_6s` adds guitar and piano.
- **Time-domain vs hybrid:** the original Demucs needs no STFT and learns the analysis and synthesis
  basis; Hybrid/HT Demucs use a fixed 4096-point STFT with 75% overlap and complex-as- channels, and
  combine waveform and spectral estimates at the output.
- **Context and recurrence:** the original bottleneck is a bidirectional LSTM over the downsampled
  frames and is non-causal; HT Demucs uses global self-attention in each domain (or 90%-sparse LSH
  attention over 32 rounds in the sparse model), which extends the effective context to 12.2 seconds
  during training.
- **Inference:** the track is normalized with the mean and standard deviation of its mono mix and
  divided into chunks: of 10 seconds in the first release, of 7.8 seconds with 25% overlap and
  linear transitions for HT Demucs. Optionally the results for several random shifts of the input
  are averaged.
- **Checkpoints and code:** the 2019 code, later v2/v3/v4 code and all weights are MIT-licensed at
  `adefossez/demucs` / `facebookresearch/demucs`. The original `demucs.th` checkpoint is 2.59 GB
  with 100 first channels (648,548,208 parameters); current releases provide `htdemucs`,
  `htdemucs_ft` (one model fine-tuned per source), `hdemucs_mmi` (Hybrid Demucs baseline),
  `htdemucs_6s`, and quantized models. The sparse model is not released.
- **Quantization:** with DiffQ the 64-channel Demucs shrinks from 1014 to 120 MB without loss of
  SDR.

## Compute and data

- **Training data:** MusDB (150 songs: 100 training and 50 test, 44.1 kHz stereo) in the first
  paper, optionally with 100 extra labeled and 2,000 unlabeled songs (§5.1). Hybrid Transformer
  Demucs uses MUSDB18-HQ plus a curated internal set of 800 songs selected from 3,500 by a
  source-activity filter (§4).
- **Training cost:** original Demucs: 400 epochs on 16 V100 GPUs, batch size 128, Adam with learning
  rate 5e-4 decayed by 5 every 160 epochs, L1 waveform loss, 5-second extracts with stride 0.5
  seconds; the silent-source classifier: 4 V100 GPUs, 40 epochs, batch 64. Hybrid Transformer
  Demucs: 8 V100 32 GB GPUs, fp32, 1200 epochs of 800 batches, batch size 32, Adam at 3e-4 with β1 =
  0.9, β2 = 0.999, no weight decay, L1 loss, exponential moving average; per-source fine-tuning for
  50 epochs at 1e-4 with gradient clipping 5 and weight decay 0.05.
- **Results:** original Demucs on MUSDB test (median SDR in dB, Table 1): 4.81 All without extra
  data (drums 5.38, bass 5.07, other 3.01, vocals 5.44), 5.09 with 2,000 unlabeled songs, 5.41 with
  100 labeled songs and 5.67 with both; with the unlabeled songs its bass (6.23 and 6.21) is better
  than that of all models it is compared with; Wave-U-Net 3.17 and MMDenseNet 5.34 without extra
  data. On the Table 2 ablation (simple SDR, 22 kHz): reference 5.09, no remixed data 4.81, no GLU
  4.68, no BiLSTM 4.83, MSE loss 5.04, no weight rescaling 4.68.
- **HT Demucs results** (MUSDB18-HQ test SDR All, Table 1): 7.52 without extra data (Hybrid Demucs
  7.64), 8.49 with 150 extra songs, 8.80 with 800 (Hybrid Demucs 8.34), 9.00 after per-source
  fine-tuning and 9.20 with sparse attention and fine-tuning (drums 10.83, bass 10.47, other 6.41,
  vocals 9.37); Demucs v2 6.79 with 150 extra on non-HQ. Table 2: 26.9M parameters at 5 layers and
  384 dimensions, 1.02 RTF on one Xeon CPU core at 3.4 s segments and 1.49 at 7.8 s; 41.4M at 512
  dimensions, 1.77 RTF and 8.80 SDR at 7.8 s.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| First release | 2019 | 100 channels in the first layer, 648,548,208 parameters | — |
| Demucs ("Music Source Separation in the Waveform Domain") | 2019 | 64 channels, input upsampled to twice the rate, more augmentation: 6.3 dB, 6.8 dB with 150 extra songs; about 266M parameters (1014 MB) | — |
| Hybrid Demucs | 2021 | U-Nets for the waveform and the complex spectrogram with a common innermost layer, compressed residual branches with LSTM and local attention; 7.64 dB on MUSDB-HQ, 8.34 with 800 extra songs | — |
| Hybrid Transformer Demucs | 2022 | cross-domain transformer instead of the innermost layers; 8.80 dB with 800 extra songs, 9.00 with a fine-tuned model per source | — |
| Sparse HT Demucs | 2022 | attention with 90% of the weights removed (32 rounds of locality-sensitive hashing), 7 layers, segments of 12.2 s; 9.20 dB fine-tuned | — |
| `htdemucs_6s` | 2022 | also guitar and piano; the authors report artifacts for the piano | — |

## Lineage

- **Predecessors:** Wave-U-Net (Stoller et al., 2018), a [U-Net](u-net.md) for waveforms that
  interpolates and filters instead of synthesizing; SING (Défossez et al., 2018) for the large
  strides and the [LSTM](lstm.md) between encoder and decoder.
- **Alternatives:** [Conv-TasNet](conv-tasnet.md), which the authors adapted to music: 5.7 dB with
  less than a twentieth of the parameters, but more artifacts.
- **Successors:** Hybrid Demucs and Hybrid Transformer Demucs, with parts of the
  [Transformer](transformer.md); the codec [EnCodec](encodec.md) also has an LSTM between
  convolutions.

## Strengths and weaknesses

### Strengths

- Waveform-first end-to-end separation avoids STFT phase reuse and the fixed analysis window, and
  the LSTM sees a long downsampled context.
- Open MIT code in every generation, with weights for all but the sparse model: 4.81 dB SDR without
  extra data in 2019 (above Wave-U-Net's 3.17 but below MMDenseNet's 5.34), and 9.20 dB with extra
  data for the sparse, fine-tuned HT Demucs.
- Simple architecture of the first model (strided convolution, GLU, bidirectional LSTM, transposed
  convolution).
- Semi-supervised remixing uses arbitrary unlabeled songs and improves SDR without adversarial
  training or extra labeled stems.

### Weaknesses

- The released original model is large: 648.5M parameters and a 2.59 GB checkpoint; the paper's
  48-channel model still has 149.5M. The bidirectional LSTM needs the whole chunk.
- The first model needs long inputs, since every decoder layer cuts off context: a chunk of 10,000
  samples is padded to 21,844.
- The sparse attention of the best model needs custom CUDA code; the Transformer is data hungry
  (7.52 dB on MUSDB only, below Band-Split RNN's 8.24 dB) and benefits strongly from the 800 extra
  songs.
- The model of the first paper with 48 channels was not released, and the four generations have
  different architectures.

## SiNND

```sinnd
import std.nn

layer GLU(x: [N, D, S...]) -> (y: [N, D / 2, S...]) {
    """Gated linear unit: one half of the channels times the sigmoid of the other half."""
    (a, b) = Split(x, (D / 2, D / 2), axis=1)
    y = a .* Sigmoid(b)
}

layer CenterTrim(x: [N, C, T]; length: int) -> (y: [N, C, length]) {
    """The `length` steps in the middle; of an odd rest one more is cut at the end."""
    let start = (T - length) ÷ 2
    y = x[:, :, start:start + length]
}

layer UNet(x: [N, C, T]; out: int, width: int, depth: int, last: bool) -> (y) {
    """
    An encoder layer, the U-Net below it (a bidirectional LSTM below the last of `depth` layers)
    and the decoder layer that gives `out` channels. The network below shortens the signal, so
    the skip connection is cut to its length.
    """
    skip = GLU(Conv(ReLU(Conv(x, out=width, kernel=8, stride=4)), out=2width, kernel=1))
    if depth > 1 {
        h = UNet(skip, out=width, width=2width, depth=depth - 1, last=false)
    } else {
        steps = skip'
        for i in 0:2 {
            steps = LSTM(steps, hidden=width, direction=:bidirectional).ys
        }
        h = Linear(steps, out=width)'
    }
    h = h + CenterTrim(skip, length=size(h, 2))
    h = GLU(Conv(h, out=2width, kernel=3))
    y = ConvTranspose(h; out, kernel=8, stride=4)
    if !last {
        y = ReLU(y)
    }
}

model Demucs(mix: [N, 2, T]; sources: int = 4, width: int = 48, depth: int = 6)
    -> (y: [N, sources, 2, T]) {
    """
    Demucs of the first paper: the waveforms of the drums, the bass, all other instruments and
    the vocals from a stereo mixture at 44.1 kHz. The mixture is padded with zeros to the next
    length that the strides divide without a rest.

    Args:
        width: channels of the first encoder layer, doubled in every further one.
    """
    let rest = (4^(depth + 1) - 4) ÷ 3
    let length = 4^depth * cdiv(T + rest, 4^depth) + rest
    let left = (length - T) ÷ 2
    padded = Pad(mix, pads=(0, 0, left, 0, 0, length - T - left))
    h = UNet(padded; out=2 * sources, width, depth, last=true)
    y = Rearrange(CenterTrim(h, length=T), [N, (sources, C), T], [N, sources, C, T])
}

layer DilatedBranch(x: [N, C, T]; hidden: int, dilation: int) -> (y: [N, C, T]) {
    """
    Residual branch of Hybrid Demucs: a dilated convolution to few channels and a gated 1x1
    convolution back, each with a normalization over all steps, and a learned scale per channel.
    """
    param scale: [C, 1]
    h = Conv(x; out=hidden, kernel=3, pad=:same, dilation)
    h = Conv(GELU(GroupNorm(h, groups=1)), out=2C, kernel=1)
    y = x + GLU(GroupNorm(h, groups=1)) .* scale
}

layer Residual(x: [N, C, S...]; compress: int) -> (y: [N, C, S...]) {
    """Two branches along the time, in a spectrogram for every frequency by itself."""
    if len(S) == 2 {
        h = Rearrange(x, [N, C, F, T], [(N, F), C, T])
    } else {
        h = x
    }
    for i in 0:2 {
        h = DilatedBranch(h, hidden=C ÷ compress, dilation=2^i)
    }
    if len(S) == 2 {
        let F = S[0]
        y = Rearrange(h, [(N, F), C, T], [N, C, F, T])
    } else {
        y = h
    }
}

layer HybridEncoderLayer(x: [N, C, S...]; out: int, compress: int) -> (y) {
    """Quarters the frequencies of a spectrogram or the steps of a waveform."""
    if len(S) == 2 {
        h = Conv(x; out, kernel=(8, 1), stride=(4, 1), pad=(2, 0))
    } else {
        h = Conv(Pad(x, pads=(0, 0, 0, 0, 0, -S[0] % 4)); out, kernel=8, stride=4, pad=2)
    }
    h = Residual(GELU(h); compress)
    y = GLU(Conv(h, out=2 * out, kernel=1))
}

layer HybridDecoderLayer(x: [N, C, R...], skip: [N, C, R...]; out: int, steps: int,
                         compress: int, last: bool)
    -> (y) {
    """The inverse of `HybridEncoderLayer`; a waveform is cut to the `steps` it had there."""
    h = Residual(GLU(Conv(x + skip, out=2C, kernel=3, pad=:same)); compress)
    if len(R) == 2 {
        y = ConvTranspose(h; out, kernel=(8, 1), stride=(4, 1), pad=(2, 0))
    } else {
        y = ConvTranspose(h; out, kernel=8, stride=4, pad=2)[:, :, 0:steps]
    }
    if !last {
        y = GELU(y)
    }
}

layer TransformerLayer(x: [N, T, D], other: [N, S, D] = nothing; heads: int)
    -> (y: [N, T, D]) {
    """
    Pre-norm layer of the cross-domain transformer: attention within the domain, or to the tokens
    of the `other` one, and a feed-forward network, both with a learned scale per channel. The
    last normalization is over all tokens together.
    """
    param attention_scale: [D]
    param feed_forward_scale: [D]
    q = LayerNorm(x)
    if isnothing(other) {
        h = MultiHeadAttention(q; heads)
    } else {
        h = MultiHeadAttention(q, LayerNorm(other); heads)
    }
    x = x + h .* attention_scale
    h = Linear(GELU(Linear(LayerNorm(x), out=4D)), out=D)
    x = x + h .* feed_forward_scale
    y = GroupNorm(x', groups=1)'
}

layer CrossDomainTransformer(z: [N, D, F, M], x: [N, D, T]; layers: int, heads: int)
    -> (next_z: [N, D, F, M], next_x: [N, D, T]) {
    """
    Tokens of the spectrogram `z` and of the waveform `x` with sinusoidal positions. Layers with
    attention within a domain and with attention to the other domain take turns.
    """
    frame = Unsqueeze(SinusoidalPositions(arange(M), dim=D / 2), axis=1)
    band = SinusoidalPositions(arange(F), dim=D / 2)
    at = Concat(Expand(frame, [M, F, D / 2]), Expand(band, [M, F, D / 2]), axis=2)
    a = LayerNorm(Rearrange(z, [N, D, F, M], [N, (M, F), D]))
    a = a .+ Rearrange(at, [M, F, H], [(M, F), H])
    b = LayerNorm(x') .+ SinusoidalPositions(arange(T), dim=D, order=:cos_sin, shift=1.0)
    for i in 0:layers {
        if i % 2 == 0 {
            a = TransformerLayer(a; heads)
            b = TransformerLayer(b; heads)
        } else {
            before = a
            a = TransformerLayer(a, b; heads)
            b = TransformerLayer(b, before; heads)
        }
    }
    next_z = Rearrange(a, [N, (M, F), D], [N, D, F, M])
    next_x = b'
}

layer Normalize(x: [N, S...]) -> (y: [N, S...], mean, std) {
    """Zero mean and unit variance of every example."""
    let axes = for i in 0:len(S) {
        yield i + 1
    }
    mean = Mean(x; axes, keepdims=true)
    std = sqrt(Sum((x .- mean).^2.0; axes, keepdims=true) / (prod(S) - 1))
    y = (x .- mean) ./ (std + 1e-5)
}

model HTDemucs(mix: [N, 2, T]; sources: int = 4, width: int = 48, depth: int = 4,
               compress: int = 8, dim: int = 512, layers: int = 5, heads: int = 8,
               segment: int = 343980, fft: int = 4096)
    -> (y: [N, sources, 2, T]) {
    """
    Hybrid Transformer Demucs: a U-Net over the complex spectrogram and one over the waveform,
    joined by the cross-domain transformer. Their outputs are added.

    Args:
        width: channels of the first encoder layers, doubled in every further one.
        compress: channels per hidden channel in the residual branches.
        segment: samples the model was trained with (7.8 s); shorter mixtures are filled up with
            zeros.
    """
    let hop = fft ÷ 4
    let frames = cdiv(segment, hop)
    let edge = 3 * hop ÷ 2
    window = 0.5 - 0.5 * cos(arange(fft, step=1.0) * (2.0 * 3.141592653589793 / fft))  # Hann
    wave = Pad(mix, pads=(0, 0, 0, 0, 0, segment - T))
    group "Spectrogram" {
        s = Rearrange(wave, [N, C, L], [(N, C), L])
        s = Pad(s, pads=(0, edge, 0, edge + frames * hop - segment), mode=:reflect)
        s = Pad(s, pads=(0, 2hop, 0, 2hop), mode=:reflect)
        s = STFT(Unsqueeze(s, axis=2), window; hop) / sqrt(1.0 * fft)
        # without the highest frequency and the two frames at each end
        s = s[:, 2:frames + 2, 0:fft ÷ 2]
        s = Rearrange(s, [(N, C), M, F, P], [N, (C, P), F, M])
    }
    (z, z_mean, z_std) = Normalize(s)
    (x, x_mean, x_std) = Normalize(wave)
    param frequencies: [fft ÷ 8, width]
    (z_skips, x_skips) = for i in 0:depth {
        let out = width * 2^i
        z = HybridEncoderLayer(z; out, compress)
        x = HybridEncoderLayer(x; out, compress)
        if i == 0 {
            z = z .+ 2.0 * Unsqueeze(frequencies', axis=2)
        }
        yield (z, x)
    }
    let inner = width * 2^(depth - 1)
    (z, x) = CrossDomainTransformer(Conv(z, out=dim, kernel=1), Conv(x, out=dim, kernel=1); layers,
                                    heads)
    z = Conv(z, out=inner, kernel=1)
    x = Conv(x, out=inner, kernel=1)
    for i in 0:depth {
        let k = depth - 1 - i
        let out = ifelse(k == 0, 2 * sources, width * 2^k ÷ 2)
        let steps = cdiv(segment, 4^k)
        z = HybridDecoderLayer(z, z_skips[k]; out=ifelse(k == 0, 2 * out, out), steps, compress,
                               last=k == 0)
        x = HybridDecoderLayer(x, x_skips[k]; out, steps, compress, last=k == 0)
    }
    group "Waveform of the spectrogram" {
        z = Pad(z .* z_std .+ z_mean, pads=(0, 0, 0, 2, 0, 0, 1, 2))
        z = Rearrange(z, [N, (sources, C, P), K, V], [P, (N, sources, C), V, K])
        s = ISTFT(z[0], z[1], window; hop) * sqrt(1.0 * fft)
        s = Rearrange(s[:, edge:edge + T], [(N, sources, C), T], [N, sources, C, T])
    }
    x = (x .* x_std .+ x_mean)[:, :, 0:T]
    y = s + Rearrange(x, [N, (sources, C), T], [N, sources, C, T])
}
```

- **Fidelity:** faithful to the released code: `Demucs` to the first release with the 48 channels of
  the paper (`-D width=100` for the released weights) and `HTDemucs` to the released `htdemucs`.
  Left out: the normalization of the track for the first model, the chunks and shifts for whole
  songs, and the training with its detector of silent sources.
- **Padding:** the padded length of the first model has a closed form, `4^6 k + 5460`, instead of
  the loops of the code. `HTDemucs` fills up shorter mixtures to the 343,980 samples of its
  training, as the code does, and cannot take longer ones.
- **Checked:** with the released weights both models agree with transcriptions of the official code
  on music: `Demucs` within 7.1e-6 (3 s, range -4.3 to 4.6, normalized) and `HTDemucs` within 5.6e-5
  (7.8 s, range -0.73 to 0.66) and 8.7e-5 for two shorter mixtures. The sum of the four estimates is
  the mixture with an error of -33 and -34 dB. With random weights `Demucs` agrees within 5.6e-5 for
  the 48 channels (range -18 to 21).
- **Parameters:** 149,462,504: encoder 18,870,384, LSTM and projection 99,141,120, decoder
  31,451,000; with 100 channels 648,548,208 and `HTDemucs` 41,984,456, as in the released files.
- **Std ops:** `Split`, `Sigmoid`, `Conv`, `ReLU`, `LSTM`, `Linear`, `ConvTranspose`, `Pad`,
  `Rearrange`, `GELU`, `GroupNorm`, `LayerNorm`, `MultiHeadAttention`, `Unsqueeze`,
  `SinusoidalPositions`, `arange`, `Concat`, `Expand`, `Mean`, `sqrt`, `Sum`, `cos`, `STFT`,
  `ISTFT`.
- **Local layers:** `GLU`, `CenterTrim`, `UNet` (recursive), `DilatedBranch`, `Residual`,
  `HybridEncoderLayer`, `HybridDecoderLayer`, `TransformerLayer`, `CrossDomainTransformer` and
  `Normalize`.
- **ONNX:** both models export with `sinnd-onnx`, with 286 and 929 nodes. onnxruntime 1.32 adds the
  overlapping frames of `ISTFT` (`ScatterND` with `add`) wrongly on several threads: run `HTDemucs`
  with `intra_op_num_threads = 1`.

## References

- **Paper:** Alexandre Défossez, Nicolas Usunier, Léon Bottou, Francis Bach, "Demucs: Deep Extractor
  for Music Sources with extra unlabeled data remixed", 2019. <https://arxiv.org/abs/1909.01174>
- **Second version:** the same authors, "Music Source Separation in the Waveform Domain", 2019.
  <https://arxiv.org/abs/1911.13254>
- **Hybrid Demucs:** Alexandre Défossez, "Hybrid Spectrogram and Waveform Source Separation", ISMIR
  2021 MDX Workshop. <https://arxiv.org/abs/2111.03600>
- **Hybrid Transformer Demucs:** Simon Rouard, Francisco Massa, Alexandre Défossez, "Hybrid
  Transformers for Music Source Separation", 2022. <https://arxiv.org/abs/2211.08553>
- **Code:** <https://github.com/adefossez/demucs>, before
  <https://github.com/facebookresearch/demucs> (first release in the branch `v1`)
- **Reference implementation:** Hybrid Demucs in torchaudio,
  <https://docs.pytorch.org/audio/stable/generated/torchaudio.models.HDemucs.html>
- **Further reading:** Daniel Stoller, Sebastian Ewert, Simon Dixon, "Wave-U-Net: A Multi-Scale
  Neural Network for End-to-End Audio Source Separation", ISMIR 2018.
  <https://arxiv.org/abs/1806.03185>
