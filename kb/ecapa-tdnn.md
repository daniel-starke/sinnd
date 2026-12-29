---
name: ECAPA-TDNN
aliases: [ECAPA]
authors: [Brecht Desplanques, Jenthe Thienpondt, Kris Demuynck]
organization: [Ghent University, imec]
published: 2020-05-14
venue: Interspeech 2020
field: speech
fields: [audio, sequence]
tags: [cnn, tdnn, speaker-verification, speaker-embedding, squeeze-excitation, res2net, attention-pooling, x-vector]
parameters:
  ECAPA-TDNN (C=512): 6.2M
  ECAPA-TDNN (C=1024): 14.7M
  ECAPA-TDNN (SpeechBrain): 20.8M
license: Apache 2.0 (SpeechBrain code and weights)
sinnd: faithful
---

# ECAPA-TDNN

ECAPA-TDNN is a Time Delay Neural Network speaker embedding extractor that turns a variable-length
utterance into a fixed-length vector for speaker verification. It extends the x-vector with 1-D
squeeze-and-excitation Res2Net frame blocks, multi-layer feature aggregation and channel- and
context-dependent attentive statistics pooling, reaching an equal error rate (EER) of 0.87% on
VoxCeleb1 with 14.7M parameters.

## Purpose and applications

Speaker verification compares two recordings by the cosine distance of speaker embeddings. The
x-vector system built those embeddings with a TDNN and statistics pooling, and later work improved
it with residual connections, dilated convolutions and attention in the pooling layer (§2).
ECAPA-TDNN keeps the TDNN and applies ideas from face verification and computer vision (§1):
squeeze-and-excitation channel attention over the whole recording, multi-scale Res2Net features
inside skip-connected blocks, feature aggregation across frame layers and per-channel frame
attention with global context.

The paper evaluates the embeddings on VoxCeleb1, VoxCeleb1-E, VoxCeleb1-H and the VoxSRC 2019 test
set (§4.3), scoring trials with the cosine distance and adaptive s-norm (§4.2). SpeechBrain has an
implementation with weights, `speechbrain/spkrec-ecapa-voxceleb`, for the verification and
identification of speakers.

## Key innovations

- **Channel- and context-dependent attentive statistics pooling** (§3.1, Eqs. 1-4): each channel
  gets its own softmax attention over time. A shared projection `W ∈ R^{R×C}` with a non-linearity
  feeds a per-channel vector `v_c` and bias `k_c` that produce `e_{t,c}`, softmaxed over all frames
  into weights `α_{t,c}`; the weighted mean and standard deviation form the pooled vector. The input
  is concatenated with the global non-weighted mean and standard deviation repeated over time, so
  the attention can adapt to recording properties such as noise. Attention with one weight per frame
  for all channels raises the EER from 1.01 to 1.12 (A.1), and removing the global context raises it
  to 1.03 (A.2, Table 2).
- **1-D squeeze-and-excitation Res2Net blocks** (§3.2, Eqs. 5-7, Figure 1): a squeeze-and-excitation
  block computes the time-mean descriptor per channel, projects it through a bottleneck
  `C -> R -> C` with a non-linearity and sigmoid, and rescales every channel. The SE block sits
  inside the SE-Res2Block after a 1x1 TDNN block, a dilated Res2Net block of scale `s = 8` and a
  second 1x1 TDNN block, and the whole unit has a skip connection. Removing the SE block raises EER
  from 1.01 to 1.27 (B.1), replacing Res2Net by a plain dilated convolution raises it to 1.07 (B.2,
  Table 2).
- **Multi-layer feature aggregation and summed residuals** (§3.3): the output feature maps of all
  SE-Res2Blocks are concatenated per frame and projected by a dense layer (MFA). In addition the
  paper's final model sums the outputs of all preceding blocks as the residual of each SE-Res2Block
  instead of using only the block input. Removing MFA raises EER from 1.01 to 1.10 (C.1), removing
  the residual connections to 1.08 (C.2). Plain instead of summed residuals also give 1.08, but the
  MinDCF improves from 0.1274 to 0.1217 (C.3, Table 2); the authors kept the sums because of results
  in another challenge.

## Architecture

Reference variant: the released SpeechBrain model `speechbrain/spkrec-ecapa-voxceleb` ("ECAPA big"),
with 80-channel log-mel frames, channels `[1024, 1024, 1024, 1024, 3072]`, kernel sizes
`[5, 3, 3, 3, 1]`, dilations `[1, 2, 3, 4, 1]`, Res2Net scale 8, SE bottleneck 128, attention
channels 128 and a 192-dimensional embedding. It has 20,767,552 parameters. The paper's network has
1,536 instead of 3,072 channels after the feature aggregation: this gives 14,660,416 parameters for
C=1024 and 6,194,048 for C=512, the 14.7M and 6.2M of Table 1. It also sums the residuals
(`aggregated=1536, sum_residuals=true`).

| Stage | Operation | Output shape |
|---|---|---|
| Input | 80-channel log-mel frames (Hamming window of 25 ms every 10 ms); the mean of each channel over the recording is subtracted | `[N, T, 80]` |
| Frame layer 1 | TDNN block: Conv1d 80 -> 1,024, kernel 5, dilation 1, reflect padding 2, ReLU, BatchNorm (eps 1e-5) | `[N, 1024, T]` |
| SE-Res2Net x3 | TDNN block 1x1, Res2Net block (scale 8, 7 dilated 3-wide TDNN blocks, dilations 2, 3, 4), TDNN block 1x1, SE block (1,024 -> 128 -> 1,024) and skip connection | `[N, 1024, T]` each |
| MFA | concatenate outputs of the 3 SE-Res2Blocks (3,072 channels), TDNN block 1x1 3,072 -> 3,072, ReLU, BatchNorm | `[N, 3072, T]` |
| Attentive statistics pooling | concat input with global mean and standard deviation repeated over time (9,216 channels), TDNN block 1x1 -> 128, tanh, 1x1 convolution -> 3,072 attention logits, softmax over time, weighted mean and standard deviation | `[N, 6144]` |
| Output | BatchNorm over 6,144 channels, Linear 6,144 -> 192 | `[N, 192]` |
| Verification | cosine similarity of the embeddings of two recordings | `[N]` |

The released checkpoint follows SpeechBrain's `ECAPA_TDNN.py`: every `TDNNBlock` is a 1-D
convolution with reflect padding of `floor(dilation * (kernel - 1) / 2)` on both sides that keeps
`T`, followed by ReLU and BatchNorm with epsilon 1e-5. A Res2Net block splits the 1,024 channels
into 8 groups of 128; group 0 is passed through unchanged, group 1 is convolved, and every later
group is added to the previous output before its dilated 3-wide convolution, with ReLU and BatchNorm
after each convolution; the groups are concatenated. The SE block takes the time mean of every
channel, applies Linear 1,024 -> 128, ReLU, Linear 128 -> 1,024 and sigmoid, and multiplies the
input channel-wise. Each SE-Res2Block wraps 1x1 TDNN block, Res2Net block, 1x1 TDNN block and SE
block in a residual `x + h`. MFA concatenates the three SE-Res2Block outputs and projects the 3,072
channels through a 1x1 TDNN block, and the pooling layer feeds the concatenated local features and
repeated global statistics through a 1x1 TDNN block of 128 channels, tanh and a 1x1 convolution back
to 3,072 channels. Its attention weights are softmaxed over time and give a weighted mean and a
weighted standard deviation (the variance is at least 1e-12), concatenated to 6,144 values. A
BatchNorm and a linear layer to 192 dimensions complete the model.

The native model takes 16 kHz waveform audio; SpeechBrain computes 80-bin log-mel filterbanks
(`Fbank`: Hamming window of 400 samples, hop of 160 samples, 400-point STFT with constant padding,
power spectrogram with power 2, 80 triangular mel filters from 0 to 8 kHz, `10 log10` with floor
1e-10 and top clipping 80 dB below the utterance maximum) and subtracts the mean of each channel
over the recording.

Parameters per part: initial TDNN block 412,672, three SE-Res2Net blocks 2,713,344 each (8,140,032
total), MFA 9,446,400, attentive statistics pooling 1,576,320, output BatchNorm 12,288 and final
linear layer 1,179,840. The classifier for the 7,205 speakers of the training is a separate file.

## Features

- **Input and output:** 16 kHz mono speech turned into 80-channel log-mel frames at a 10 ms hop (25
  ms window); one 192-dimensional embedding vector per utterance. Speaker verification scores come
  from cosine similarity between embeddings, optionally with adaptive s-norm cohort normalization
  (§4.2).
- **Length:** any; the pooling turns every recording into one vector. The SE blocks and the pooling
  need the whole recording, so the model cannot stream.
- **Checkpoints and tooling:** SpeechBrain releases `speechbrain/spkrec-ecapa-voxceleb` trained on
  VoxCeleb 1+2 with its training recipe.

## Compute and data

- **Training data:** VoxCeleb2 development set, 5,994 speakers, under the fixed-condition VoxSRC
  2019 training restrictions with about 2% of utterances held out for validation (§4.1). Six more
  copies of each utterance: MUSAN babble and noise, reverberation (RIR), faster and slower tempo,
  and opus or aac compression. The SpeechBrain model is trained on VoxCeleb1 and VoxCeleb2. Inputs
  are 80-dimensional MFCCs from a 25 ms window with 10 ms shift, two-second random crops with
  cepstral mean subtraction, no VAD, and SpecAugment with up to 5 masked time frames and 10 masked
  frequency channels.
- **Training cost:** the paper does not report GPU hours. Training uses AAM-softmax with margin 0.2
  and prescaling 30 for four cycles, Adam with a cyclical learning rate from 1e-8 to 1e-3
  (triangular2, 130k iterations per cycle), weight decay 2e-5 (2e-4 on AAM weights) and batch size
  128; the SE bottleneck and attention dimension are 128, Res2Net scale is 8 and the embedding
  dimension is 192.
- **Results:** Table 1 reports VoxCeleb1 EER (%) / MinDCF: ECAPA-TDNN (C=512, 6.2M) 1.01 / 0.1274
  with 1.32% EER on VoxSRC19; ECAPA-TDNN (C=1024, 14.7M) 0.87 / 0.1066 with 1.22% EER on VoxSRC19,
  compared with E-TDNN 6.8M at 1.49 / 0.1604, E-TDNN large 20.4M at 1.26 / 0.1399, ResNet18 13.8M at
  1.47 / 0.1772 and ResNet34 23.9M at 1.19 / 0.1592. The larger ECAPA-TDNN improves EER by 18.7% and
  MinDCF by 12.5% on average over the best baseline per test set. The SpeechBrain model has 0.80%
  EER on the cleaned VoxCeleb1 test set.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| x-vector | 2018 | TDNN with a context of 15 frames and plain mean and standard deviation over time | — |
| Extended TDNN x-vector | 2019 | dilated convolutions between dense layers, residual connections; with attentive statistics pooling the baseline of the paper, 6.8M and 20.4M parameters | — |
| r-vector | 2019 | 2-D ResNet18 or ResNet34 on the spectrogram, 13.8M and 23.9M parameters | [ResNet](resnet.md) |
| ECAPA-TDNN (C=512) | 2020 | 512 channels, 1,536 after the aggregation, 6.2M parameters, 1.01% EER | — |
| ECAPA-TDNN (C=1024) | 2020 | 1,024 channels, 1,536 after the aggregation, 14.7M parameters, 0.87% EER | — |
| ECAPA-TDNN (SpeechBrain) | 2021 | 3,072 channels after the aggregation, plain residuals, log-mel input, 20.8M parameters (the block) | — |

## Lineage

- **Predecessors:** x-vector for the TDNN and the pooling over time; attentive statistics pooling
  (Okabe et al., 2018); [ResNet](resnet.md) for the residual connections, [SENet](senet.md) for the
  squeeze-and-excitation blocks and Res2Net for the convolutions at several scales.
- **Successors:** none with a sheet here; it serves as a baseline and as an encoder of speakers for
  other models.

## Strengths and weaknesses

### Strengths

- Strong verification accuracy per parameter: 0.87% EER / 0.1066 MinDCF on VoxCeleb1 with 14.7M
  parameters in the paper, better than the 20.4M E-TDNN large and 23.9M ResNet34 baselines; the
  SpeechBrain model with 20.8M reports 0.80% on the cleaned trials.
- The components give measurable gains: attentive statistics pooling with global context, SE channel
  scaling and Res2Net multi-scale features and the aggregation of all blocks each improve the EER in
  the ablation study.
- Recordings of any length become one vector of 192 values that a cosine compares.
- Open code, weights and training recipe in SpeechBrain.

### Weaknesses

- The means over the whole recording in the SE blocks and in the pooling rule out streaming.
- The released SpeechBrain configuration differs from the paper in input features (log-mel
  filterbanks with sentence mean subtraction vs 80-dimensional MFCCs with cepstral mean
  subtraction), residual connection (plain skip vs summed residuals), and size (20.8M against 14.7M
  parameters), so its results are not those of the paper.
- The 3,072 x 3,072 MFA layer of the SpeechBrain model holds 9.4M of its 20.8M parameters.
- The results of the paper need a normalization of the scores with 1,000 other speakers (adaptive
  s-norm).

## SiNND

```sinnd
import std.nn

layer TDNNBlock(x: [N, C, T]; out: int, kernel: int = 1, dilation: int = 1) -> (y: [N, out, T]) {
    """Convolution over time with mirrored borders, ReLU and batch normalization."""
    let border = dilation * (kernel - 1) ÷ 2
    if border > 0 {
        x = Pad(x, pads=(0, 0, border, 0, 0, border), mode=:reflect)
    }
    y = BatchNorm(ReLU(Conv(x; out, kernel, dilation)))
}

layer Res2NetBlock(x: [N, C, T]; dilation: int, scale: int) -> (y: [N, C, T]) {
    """
    Convolutions at several scales (Figure 1): the first of `scale` groups of channels stays as it
    is; each other group is convolved after adding the result of the group before.
    """
    let W = C / scale
    h = zeros([N, W, T])
    parts = for i in 1:scale {
        h = TDNNBlock(x[:, i * W:(i + 1) * W] + h; out=W, kernel=3, dilation)
        yield h
    }
    y = Concat(x[:, 0:W], parts..., axis=1)
}

layer SqueezeExcitation(x: [N, C, T]; bottleneck: int) -> (y: [N, C, T]) {
    """Rescales the channels by weights that depend on their means over time (Eqs. 5 to 7)."""
    s = ReLU(Linear(Mean(x, axes=2), out=bottleneck))
    y = x .* Unsqueeze(Sigmoid(Linear(s, out=C)), axis=2)
}

layer SERes2Block(x: [N, C, T]; dilation: int, scale: int, bottleneck: int) -> (y: [N, C, T]) {
    """The branch of a residual block (Figure 1)."""
    h = Res2NetBlock(TDNNBlock(x, out=C); dilation, scale)
    y = SqueezeExcitation(TDNNBlock(h, out=C); bottleneck)
}

layer WeightedStatistics(x: [N, C, T], weights: [N, C, T]) -> (mean: [N, C], deviation: [N, C]) {
    """Mean and standard deviation of each channel over time (Eqs. 3 and 4)."""
    mean = Sum(weights .* x, axes=2)
    offset = x .- Unsqueeze(mean, axis=2)
    deviation = sqrt(max(Sum(weights .* offset .* offset, axes=2), 1e-12))
}

layer AttentiveStatisticsPooling(x: [N, C, T]; bottleneck: int) -> (y: [N, 2C]) {
    """
    Channel- and context-dependent pooling (§3.1): every channel has its own attention over time,
    which also sees the mean and deviation of the whole recording.
    """
    (mean, deviation) = WeightedStatistics(x, ones([N, C, T]) / T)
    context = Expand(Unsqueeze(Concat(mean, deviation, axis=1), axis=2), [N, 2C, T])
    h = Tanh(TDNNBlock(Concat(x, context, axis=1), out=bottleneck))
    (mean, deviation) = WeightedStatistics(x, Softmax(Conv(h, out=C, kernel=1), axis=2))
    y = Concat(mean, deviation, axis=1)
}

layer SpeakerEncoder(features: [N, T, F]; channels: int, aggregated: int, bottleneck: int,
                     scale: int, dim: int, sum_residuals: bool) -> (embedding: [N, dim]) {
    """
    The network of Figure 2 for one recording. With `sum_residuals`, the input of each block is the
    sum of the outputs of all layers before it (§3.3).
    """
    x = TDNNBlock((features .- Mean(features, axes=1, keepdims=true))', out=channels, kernel=5)
    outputs = for i in 0:3 {
        h = x + SERes2Block(x; dilation=i + 2, scale, bottleneck)
        if sum_residuals {
            x = x + h
        } else {
            x = h
        }
        yield h
    }
    h = TDNNBlock(Concat(outputs..., axis=1), out=aggregated)
    embedding = Linear(BatchNorm(AttentiveStatisticsPooling(h; bottleneck)), out=dim)
}

model ECAPATDNN(features: [N, T, 80]; channels: int = 1024, aggregated: int = 3072,
                bottleneck: int = 128, scale: int = 8, dim: int = 192, sum_residuals: bool = false)
    -> (embedding: [N, dim]) {
    """
    ECAPA-TDNN of SpeechBrain. `features` holds a logarithmic mel spectrum with one frame every
    10 ms; recordings of one speaker have embeddings with a small angle between them.
    """
    embedding = SpeakerEncoder(features; channels, aggregated, bottleneck, scale, dim, sum_residuals)
}

model ECAPAVerification(enrolled: [N, T, 80], test: [N, S, 80]; channels: int = 1024,
                        aggregated: int = 3072, bottleneck: int = 128, scale: int = 8,
                        dim: int = 192, sum_residuals: bool = false) -> (score: [N]) {
    """
    Speaker verification (§4.2): the cosine similarity of the embeddings of two recordings, which is
    compared with a threshold.
    """
    let encoder = SpeakerEncoder(; channels, aggregated, bottleneck, scale, dim, sum_residuals)
    score = Sum(L2Normalize(encoder(enrolled)) .* L2Normalize(encoder(test)), axes=1)
}
```

- **Fidelity:** faithful to `speechbrain/spkrec-ecapa-voxceleb`. Left out: the mel spectrum, the
  masks for recordings of different lengths, the normalization of the scores and the training with
  its classifier. The paper does not say how the borders are padded; the block follows SpeechBrain.
- **Verification:** `ECAPAVerification` gives the cosine similarity that SpeechBrain compares with a
  threshold.
- **Checked:** with the released weights the embeddings of LibriSpeech recordings differ by at most
  1.5e-4 (range -78 to 73) from a transcription of SpeechBrain 1.0. The similarity of twelve
  different recordings of one LibriSpeech speaker is 0.73 to 0.92, that with recordings of other
  speakers at most 0.28. The two sizes of the paper with random weights agree to 1.6e-3 (range -283
  to 255).
- **Parameters:** 20,767,552, as in the released file.
- **Std ops:** `Pad`, `BatchNorm`, `ReLU`, `Conv`, `zeros`, `Concat`, `Linear`, `Mean`, `Unsqueeze`,
  `Sigmoid`, `Sum`, `sqrt`, `max`, `ones`, `Expand`, `Tanh`, `Softmax`, `L2Normalize`.
- **Local layers:** `TDNNBlock`, `Res2NetBlock`, `SqueezeExcitation`, `SERes2Block`,
  `WeightedStatistics`, `AttentiveStatisticsPooling` and `SpeakerEncoder`.
- **ONNX:** both models export with `sinnd-onnx`, `ECAPATDNN` with 254 nodes and `ECAPAVerification`
  with 502.

## References

- **Paper:** Brecht Desplanques, Jenthe Thienpondt, Kris Demuynck, "ECAPA-TDNN: Emphasized Channel
  Attention, Propagation and Aggregation in TDNN Based Speaker Verification", Interspeech 2020.
  <https://arxiv.org/abs/2005.07143>
- **Code:** none by the authors.
- **Reference implementation:** SpeechBrain,
  <https://github.com/speechbrain/speechbrain/blob/v1.0.0/speechbrain/lobes/models/ECAPA_TDNN.py>;
  weights <https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb>
- **Further reading:** Koji Okabe, Takafumi Koshinaka, Koichi Shinoda, "Attentive Statistics Pooling
  for Deep Speaker Embedding", Interspeech 2018. <https://arxiv.org/abs/1803.10963>; Shang-Hua Gao
  et al., "Res2Net: A New Multi-scale Backbone Architecture", IEEE TPAMI 2021.
  <https://arxiv.org/abs/1904.01169>; Jie Hu, Li Shen, Samuel Albanie, Gang Sun, Enhua Wu,
  "Squeeze-and-Excitation Networks", CVPR 2018. <https://arxiv.org/abs/1709.01507>
