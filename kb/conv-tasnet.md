---
name: Conv-TasNet
aliases: [ConvTasNet, Conv TasNet]
authors: [Yi Luo, Nima Mesgarani]
organization: [Columbia University]
published: 2018-09-20
venue: IEEE/ACM TASLP 2019
field: speech
fields: [audio, sequence]
tags: [speech-separation, time-domain, convolutional, dilated-convolution, depthwise-separable, encoder-decoder, mask-estimation, tcn, real-time]
parameters:
  Conv-TasNet-gLN: 5.1M
  Conv-TasNet-cLN: 5.1M
license: CC BY-NC-SA 3.0 US (official code); no official weights
sinnd: faithful
---

# Conv-TasNet

Conv-TasNet is a fully convolutional time-domain audio separation network: a learned linear encoder
maps a raw waveform to a feature representation, a temporal convolutional network of dilated
depthwise blocks predicts one mask per speaker, and a transposed-convolution decoder reconstructs
the separated waveforms. With 5.1M parameters it surpasses ideal time-frequency magnitude masks on
two-speaker speech separation, and its causal version runs in real time on a CPU.

## Purpose and applications

Single-channel speaker-independent speech separation was formulated mainly in the time-frequency
domain: an STFT splits the mixture into magnitude and phase, a network predicts a mask or a
magnitude spectrogram for each speaker, and the phases of the mixture are reused for reconstruction.
This keeps the phase estimation error, depends on a fixed hand-designed representation and needs a
long analysis window, which limits real-time use and low latency (§I). TasNet (Luo and Mesgarani,
2018) replaced the STFT with a learned encoder and decoder in the time domain and an LSTM mask
estimator; Conv-TasNet replaces the LSTM with a dilated convolutional separation module, which
reduces the model size, computes all frames in parallel and allows frames of 2 ms.

The paper evaluates on WSJ0-2mix and WSJ0-3mix and compares with ideal binary, ratio and
Wiener-filter masks and with earlier spectrogram-based systems (§IV). Later separation networks such
as DPRNN and SepFormer keep its encoder, masks and decoder, and it was applied to music as a
baseline of [Demucs](demucs.md).

## Key innovations

- **Learned time-domain encoder and decoder** (§II-A, §II-B): a 1-D convolution with 50 % overlap
  replaces the STFT and its transpose convolution reconstructs the sources directly from the masked
  encoder features, summing the overlapping segments. No phase/magnitude decomposition is needed;
  the basis functions are learned end to end for separation.
- **Temporal convolutional separation module** (§II-D, Fig. 1): 1-D dilated convolutional blocks
  replace the recurrent separation network. Dilations 1, 2, 4, ..., 2^(X-1) are repeated in `R`
  stacks, so a small model has a receptive field of 1,531 encoder frames (1.53 s at 8 kHz) and
  computes every frame in parallel.
- **Depthwise separable dilated blocks with residual and skip paths** (§II-D): each block has a
  pointwise `B -> H` convolution, a depthwise dilated `P`-wide convolution with `H` channels, PReLU
  activations and normalization, followed by 1×1 residual and skip convolutions. The skip
  connections of all blocks are summed for mask prediction.
- **Global and cumulative layer normalization** (§II-D, Eqs. 9-14): a non-causal global layer norm
  normalizes over channels and the whole utterance; the causal variant uses the mean and variance of
  all frames up to the current one. Applied to the encoder output, either makes the separator
  invariant to the input scale.
- **Sigmoid masks on a linear encoder** (§IV-A, Table III): removing the ReLU on the encoder output
  and predicting masks with a sigmoid (no unit-sum constraint) is slightly better than the other
  combinations, while a pseudo-inverse encoder is clearly worse.

## Architecture

Reference variant: non-causal Conv-TasNet-gLN of Table II (the best WSJ0-2mix configuration):
`N = 512` encoder filters of length `L = 16` samples (2 ms at 8 kHz) with stride `L/2 = 8`,
`B = 128` bottleneck and residual channels, `H = 512` block channels, `Sc = 128` skip channels,
kernel `P = 3`, `X = 8` blocks per stack, `R = 3` stacks and a sigmoid mask. The encoder and decoder
are linear without bias; every block convolution and the two projection convolutions have bias; the
layer normalizations use `eps = 1e-8`; PReLU uses one trainable slope shared by all channels (Eq.
8). The official code fills the mixture up with zeros to whole frames and adds half a frame of zeros
at both ends, and the block does the same.

| Stage | Operation | Output shape |
|---|---|---|
| Input | 8 kHz mixture waveform | `[N, T]` |
| Encoder | 1-D convolution 1 → 512, kernel 16, stride 8, no bias | `[N, 512, M]`, about 1000 frames per second |
| Input normalization | global layer norm (one group over channels and time) | `[N, 512, M]` |
| Bottleneck | 1×1 convolution 512 → 128 | `[N, 128, M]` |
| 1-D convolutional blocks | 3 stacks × 8 blocks, dilations 1 ... 128: 1×1 conv 128 → 512, PReLU, gLN, depthwise 3-wide dilated conv, PReLU, gLN; 1×1 residual 512 → 128, 1×1 skip 512 → 128 | residual `[N, 128, M]`, sum of skips `[N, 128, M]` |
| Mask prediction | PReLU, 1×1 convolution 128 → 1024, sigmoid | `[N, 2, 512, M]` |
| Masking | encoder features multiplied by each mask | `[N, 2, 512, M]` |
| Decoder | transposed 1-D convolution 512 → 1, kernel 16, stride 8, no bias, per source | `[N, 2, 1, T]` |
| Output | separated waveforms | `[N, 2, T]` |

The receptive field is `1 + R (P - 1) Σ 2^i` for `i = 0 ... X-1`: 1 + 3 × 2 × 255 = 1,531 frames,
1.53 s at the 8 kHz sample rate and stride 8. The model has 5,050,545 parameters (5.1M as reported):
encoder and decoder 2 × 512 × 16 = 16,384, input gLN 1,024, bottleneck 512 × 128 + 128 = 65,664, 24
blocks of 201,474 each (first 1×1 66,048, depthwise 512 × 3 + 512 = 2,048, residual 65,664, skip
65,664, two layer norms 2,048, two scalar PReLU slopes 2) = 4,835,376, and output PReLU plus 128 →
1024 projection 132,097.

## Features

- **Input:** a single-channel raw waveform, 8 kHz in the paper (16 kHz in the reference code
  default), 4-second segments during training, any length for separation. No spectrogram front end;
  the analysis window is learned.
- **Output:** one waveform per source; WSJ0-2mix and WSJ0-3mix experiments use 2 and 3 sources. The
  source order is learned by utterance-level permutation invariant training (uPIT).
- **Streaming and latency:** the non-causal gLN variant needs the whole utterance (global
  normalization over time); the causal cLN variant pads convolutions on the left only and normalizes
  over past frames, so its latency is one frame of 2 ms and the computation (Table VIII: 0.4 ms per
  frame on one CPU and 0.02 ms on an Nvidia Titan Xp, against 4.3 ms and 0.2 ms for LSTM-TasNet).
- **Model size:** 5.1M parameters (20.2 MB in float32), compared with 23.6M for BLSTM-TasNet and
  92.7M for uPIT-BLSTM.
- **Checkpoints:** the authors release the PyTorch model code but no trained weights; `torchaudio`
  and Asteroid contain implementations, and there are third-party weights, such as those of Joris
  Cosentino for LibriMix.

## Compute and data

- **Training data:** WSJ0 speech mixed at random signal-to-noise ratios between -5 dB and 5 dB,
  resampled at 8 kHz: 30 hours of training and 10 hours of validation for WSJ0-2mix, and 5 hours of
  evaluation from 16 unseen speakers (§III-A).
- **Training:** 100 epochs on 4-second segments, Adam with initial learning rate 1e-3, halved after
  3 epochs without validation improvement, gradient clipping at L2 norm 5, and uPIT with the
  scale-invariant SNR loss (Eq. 15). The paper does not report hardware or wall-clock time.
- **Results:** Conv-TasNet-gLN (5.1M, non-causal) on WSJ0-2mix: SI-SNRi 15.3 dB, SDRi 15.6 dB, above
  ideal masks WFM 13.4/13.8, IBM 13.0/13.5 and IRM 12.2/12.6 (Table IV). On WSJ0-3mix: SI-SNRi 12.7
  dB, SDRi 13.1 dB (Table V: above IRM 12.5/13.0 and all listed spectrogram baselines, below WFM
  13.6/14.0 and IBM 13.2/13.6 in SI-SNRi). The causal cLN variant reaches 10.6/11.0 dB on 2mix and
  7.8/8.2 dB on 3mix.
- **Listening and PESQ:** in the subjective test on 25 WSJ0-2mix utterances with 40 listeners,
  Conv-TasNet-gLN reaches MOS 4.03 against 3.51 for IRM and 4.23 for clean speech (Table VII); PESQ
  is lower than IRM, 3.24 against 3.74 on 2mix and 2.61 against 3.52 on 3mix (Table VI).
- **Ablations (Table II):** `L = 16` gives 15.3 dB SI-SNRi against 14.7 dB at `L = 32`, 14.5 dB at
  `L = 40`; at equal model size a larger receptive field helps (`L = 40`: `X = 8, R = 3` 14.5 dB,
  `X = 4, R = 6` 13.9 dB); more filters (`N` from 128 to 512) improve 13.0 to 13.3 dB.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| TasNet | 2017 | predecessor: the same learned encoder and decoder with an LSTM as separator; BLSTM-TasNet 23.6M and 13.2 dB, causal LSTM-TasNet 32.0M and 10.8 dB SI-SNRi on WSJ0-2mix | — |
| Conv-TasNet-cLN | 2018 | causal: convolutions padded on the left and cumulative layer normalization, 10.6 dB | — |
| `conv_tasnet_base` of torchaudio | 2021 | masks with ReLU instead of sigmoid; no residual convolution in the last block, whose result is not used | — |
| DPRNN-TasNet | 2019 | recurrent networks along and across chunks of the frames as separator, 2.6M parameters, 18.8 dB with a window of 2 samples | — |
| SepFormer | 2020 | transformers within and across chunks as separator, 26M parameters, 20.4 dB, with augmented data 22.3 dB | — |
| Conv-TasNet for music | 2019 | stereo at 44.1 kHz with larger sizes; the baseline of Demucs | [Demucs](demucs.md) |

## Lineage

- **Predecessors:** TasNet (Luo and Mesgarani, 2017) for the encoder, masks and decoder;
  [TCN](tcn.md) for the separator with dilated convolutions, [WaveNet](wavenet.md) for blocks with a
  residual and a skip path; depthwise separable convolutions ([Xception](xception.md),
  [MobileNet](mobilenet.md)).
- **Successors:** DPRNN-TasNet and SepFormer with other separators.

## Strengths and weaknesses

### Strengths

- Outperforms ideal time-frequency magnitude masks on WSJ0-2mix with only 5.1M parameters and needs
  no hand-designed STFT; the learned filters encode the phase, too.
- Fully convolutional and parallel over time during training, unlike the recurrent LSTM-TasNet, and
  the causal configuration runs in real time (0.4 ms per 2 ms frame on a CPU).
- Works for two and three speakers and as a causal or non-causal model with the same sizes.

### Weaknesses

- Global layer normalization uses the whole utterance, so the standard non-causal model cannot
  stream; the causal variant loses 4.7 dB SI-SNRi on WSJ0-2mix.
- Evaluated only on clean synthetic mixtures; the authors leave noise and reverberation open.
- The receptive field of 1.53 s limits the tracking of a speaker over longer pauses.
- PESQ rates it below the ideal ratio mask, although listeners prefer it, and the authors release no
  weights.

## SiNND

```sinnd
import std.nn

layer ScalarPReLU(x: [S...]) -> (y: [S...]) {
    """PReLU with one learned slope for all channels (paper Eq. 8)."""
    param slope: []
    y = Where(x .>= 0.0, x, slope .* x)
}

layer CumulativeLayerNorm(x: [N, C, T]; eps: float = 1e-8) -> (y: [N, C, T]) {
    """
    Normalizes every frame with the mean and the variance of all channels of this and of all
    earlier frames (cLN, paper Eq. 12 to 14).
    """
    param scale: [C, 1]
    param bias: [C, 1]
    count = C * arange(T + 1.0, start=1.0, step=1.0)
    mean = CumSum(Sum(x, axes=1); axis=1) ./ count
    power = CumSum(Sum(x .* x, axes=1); axis=1) ./ count
    spread = Unsqueeze(sqrt(power - mean .* mean + eps), axis=1)
    y = (x .- Unsqueeze(mean, axis=1)) ./ spread .* scale .+ bias
}

layer Norm(x: [N, C, T]; causal: bool) -> (y: [N, C, T]) {
    """Normalization over all channels and frames (gLN, paper Eq. 9 to 11), or its causal form."""
    if causal {
        y = CumulativeLayerNorm(x)
    } else {
        y = GroupNorm(x, groups=1, eps=1e-8)
    }
}

layer ConvBlock(x: [N, B, T]; hidden: int, skip: int, kernel: int, dilation: int, causal: bool)
    -> (y: [N, B, T], to_output: [N, skip, T]) {
    """
    One-dimensional convolutional block (paper Fig. 1C): a 1x1 convolution to more channels, a
    dilated depthwise convolution, and one 1x1 convolution each for the residual path and the
    skip connection.
    """
    let reach = (kernel - 1) * dilation
    let pad = ifelse(causal, (reach, 0), (reach ÷ 2, reach ÷ 2))
    h = Norm(ScalarPReLU(Conv(x, out=hidden, kernel=1)); causal)
    h = Conv(h; out=hidden, kernel, pad, dilation, groups=hidden)
    h = Norm(ScalarPReLU(h); causal)
    y = x + Conv(h, out=B, kernel=1)
    to_output = Conv(h, out=skip, kernel=1)
}

model ConvTasNet(mix: [N, T]; speakers: int = 2, filters: int = 512, length: int = 16,
                 bottleneck: int = 128, hidden: int = 512, skip: int = 128, kernel: int = 3,
                 blocks: int = 8, repeats: int = 3, causal: bool = false,
                 mask: layer = Sigmoid) -> (y: [N, speakers, T]) {
    """
    Conv-TasNet with the best sizes of the paper (Table II): the waveform of every speaker from
    a mixture at 8 kHz of any length.

    Args:
        filters: basis functions of the learned encoder and of the decoder.
        length: samples of a basis function; frames overlap by half.
        blocks: blocks with the dilations 1, 2, 4, ... in every one of the `repeats`.
        causal: convolutions and normalizations read no later frames (Conv-TasNet-cLN).
    """
    let stride = length ÷ 2
    # zeros up to a whole number of frames, and half a frame of zeros at both ends
    let rest = length - (stride + T % length) % length
    x = Pad(Unsqueeze(mix, axis=1), pads=(0, 0, stride, 0, 0, rest + stride))
    w = Conv(x; out=filters, kernel=length, stride, use_bias=false)              # [N, filters, F]
    h = Conv(Norm(w; causal), out=bottleneck, kernel=1)
    group "Separation" {
        total = zeros([N, skip, size(h, 2)])
        for i in 0:repeats * blocks {
            (h, s) = ConvBlock(h; hidden, skip, kernel, dilation=2^(i % blocks), causal)
            total = total + s
        }
        m = mask(Conv(ScalarPReLU(total), out=speakers * filters, kernel=1))
    }
    m = Rearrange(m, [N, (speakers, filters), F], [N, speakers, filters, F])
    d = Rearrange(m .* Unsqueeze(w, axis=1), [N, C, K, F], [(N, C), K, F])
    s = ConvTranspose(d; out=1, kernel=length, stride, use_bias=false)
    y = Rearrange(s[:, 0, stride:stride + T], [(N, speakers), T], [N, speakers, T])
}
```

- **Fidelity:** faithful to the official code with the sizes of the paper, at 8 kHz. `causal=true`
  gives Conv-TasNet-cLN. Left out: the training with its loss over all orders of the speakers.
- **PReLU:** the slope is one number for all channels as in the paper and in PyTorch; std `PReLU`
  has one per channel.
- **Last block:** its residual output is not used, but its weights are counted, as in the paper's
  code.
- **Checked:** with random weights both versions differ by at most 1.1e-3 (range -32 to 31, 8,008
  samples) from a transcription of the official code, for lengths from 7 samples, and a change of
  the input reaches no output of the causal version more than 8 samples before it. With third-party
  weights (Asteroid, Libri2Mix, `mask=ReLU`), whose outputs are not scaled, the difference is below
  0.2 % of the largest sample. These weights were trained without the padding; still, the SI-SNR
  improves by 14 dB on average for 13 of 15 mixtures of two LibriSpeech recordings. The other two
  are not separated; one has the same speaker twice.
- **Parameters:** 5,050,545, as in the third-party file: encoder and decoder 16,384, normalization
  1,024, bottleneck 65,664, 24 blocks of 201,474, output 132,097.
- **Std ops:** `Where`, `arange`, `CumSum`, `Sum`, `Unsqueeze`, `sqrt`, `GroupNorm`, `Conv`,
  `Sigmoid`, `Pad`, `zeros`, `Rearrange`, `ConvTranspose`.
- **Local layers:** `ScalarPReLU`, `CumulativeLayerNorm`, `Norm` and `ConvBlock`.
- **ONNX:** exports with `sinnd-onnx`, 393 nodes.

## References

- **Paper:** Yi Luo, Nima Mesgarani, "Conv-TasNet: Surpassing Ideal Time-Frequency Magnitude Masking
  for Speech Separation", IEEE/ACM Transactions on Audio, Speech, and Language Processing 27(8),
  2019. <https://arxiv.org/abs/1809.07454>
- **Code:** <https://github.com/naplab/Conv-TasNet>
- **Reference implementations:**
  <https://github.com/pytorch/audio/blob/main/src/torchaudio/models/conv_tasnet.py>,
  <https://github.com/asteroid-team/asteroid>; weights
  <https://huggingface.co/JorisCos/ConvTasNet_Libri2Mix_sepclean_8k>
- **Further reading:** - Yi Luo, Nima Mesgarani, "TasNet: time-domain audio separation network for
  real-time, single-channel speech separation", ICASSP 2018. <https://arxiv.org/abs/1711.00541> - Yi
  Luo, Zhuo Chen, Takuya Yoshioka, "Dual-path RNN: efficient long sequence modeling for time-domain
  single-channel speech separation", ICASSP 2020. <https://arxiv.org/abs/1910.06379> - Cem Subakan,
  Mirco Ravanelli, Samuele Cornell, Mirko Bronzi, Jianyuan Zhong, "Attention is All You Need in
  Speech Separation", ICASSP 2021. <https://arxiv.org/abs/2010.13154>
