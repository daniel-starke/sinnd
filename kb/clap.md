---
name: CLAP
aliases: [Contrastive Language-Audio Pretraining, msclap]
authors: [Benjamin Elizalde, Soham Deshmukh, Mahmoud Al Ismail, Huaming Wang]
organization: [Microsoft]
published: 2022-06-09
field: multimodal
fields: [audio]
tags: [contrastive-learning, dual-encoder, zero-shot, audio-text, cnn, transformer, mel-spectrogram, learned-temperature]
parameters:
  CLAP 2022: 194M
license: MIT
sinnd: faithful
---

# CLAP

CLAP brings the recipe of [CLIP](clip.md) to sound: a convolutional network for audio and
[BERT](bert.md) for text learn from 128,010 recordings with descriptions to place both in one space.
Sounds are then classified by comparing them with sentences such as "this is a sound of rain", with
82.6% accuracy on ESC-50 without training on it.

## Purpose and applications

Sound classifiers learn a fixed set of classes from labeled recordings. CLAP learns from
descriptions in natural language, so the classes can be chosen when the model is used. It classifies
sounds without training examples, finds recordings for a text and the reverse, and serves as a
feature extractor. The distance between the vectors of a text and of a sound is also a measure for
generators of sound, for example in the evaluation of [MusicGen](musicgen.md), which uses the
independent model of LAION.

## Key innovations

- **Sound and language in one space** (§2.1): the symmetric contrastive loss of CLIP over pairs of
  recordings and descriptions.
- **Few data suffice** (§3.1): 128,010 pairs from four collections, because both encoders are
  pre-trained.
- **Both encoders are trained further** (§4.3): with frozen encoders the accuracy on ESC-50 is
  55.6%, with both trained 82.6%. Training only the text encoder (76.3%) helps more than training
  only the audio encoder (64.2%).

## Architecture

Reference variant: the released model of 2022. `N` sounds of `W` samples are compared with `M` texts
of `T` tokens.

| Stage | Operation | Output shape |
|---|---|---|
| Sound | 5 seconds at 44.1 kHz | `[N, 220500]` |
| Spectrogram | Hann windows of 1,024 samples every 320, energies in 64 mel bands in decibels | `[N, 690, 64]` |
| Normalization | batch normalization per band | `[N, 1, 690, 64]` |
| CNN14 | 6 blocks of two 3x3 convolutions, 64 to 2,048 channels, average pooling 2x2 between them | `[N, 2048, 21, 2]` |
| Pooling | mean over the bands, maximum plus mean over time, linear layer, ReLU | `[N, 2048]` |
| Text | tokens of BERT (uncased), padded to 100 | `[M, T]` |
| BERT | 12 layers of width 768, state of the first token | `[M, 768]` |
| Projections | one per encoder: linear layer, then GELU and a second one as residual, layer normalization | `[N, 1024]`, `[M, 1024]` |
| Scores | cosine of both vectors times the learned scale | `[N, M]` |

The **audio encoder** is CNN14 of PANNs, pre-trained to recognize the 527 classes of AudioSet. The
stored weights still contain that classifier and the pooling layer of BERT, but CLAP does not use
them. The paper describes the **projections** as linear; the released model has the residual form of
the table. The learned scale is 20.0.

## Features

- **Input:** sound of 44.1 kHz, repeated or cut to 5 seconds by the official program, and texts of
  up to 100 tokens. The network itself accepts other lengths.
- **Output:** vectors of 1,024 numbers for sounds and texts.
- **Sentences for classes:** "this is a sound of [class label]"; emotions, keywords and the number
  of speakers have sentences of their own (§3.3).
- **Weights:** the models of 2022 and 2023 and a captioning model (clapcap) are released.

## Compute and data

- **Training data:** 36,796 pairs from FSD50K, 29,646 from Clotho v2, 44,292 from AudioCaps and
  17,276 from MACS; random pieces of 5 seconds.
- **Training:** 40 epochs with Adam, learning rate 1e-3, divided by ten when the loss stalls, on 8
  to 24 V100 GPUs with 16 GB (§3.2).
- **Zero-shot (Table 1):** ESC-50 82.6% (AudioCLIP 69.4%, humans 81%), UrbanSound8K 73.2%, FSD50K
  0.302 mAP, music or speech 100%, 10 genres of music 25.2%, acoustic scenes 29.6%, emotions 16.0 to
  17.8%, spoken keywords 10.6%.
- **With training on the task (Table 1):** ESC-50 96.7%, UrbanSound8K 88.0%, FSD50K 0.586 mAP,
  genres 91.3%, vocal sounds 98.0%; the best published result on 5 of the 16 tasks.
- **Wording (Table 3):** 78.6% on ESC-50 with "i can hear ...", 81.2% with the label alone, 82.6%
  with "this is a sound of ...".

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Wav2CLIP | 2021 | an audio encoder learns the image vectors of CLIP from videos, without texts | — |
| AudioCLIP | 2021 | CLIP with a third encoder for sound, trained on AudioSet | — |
| LAION-CLAP | 2022 | independent model of the same name: HTS-AT and RoBERTa, 633,526 pairs, sentences made from keywords, fusion of pieces for long sounds | — |
| CLAP 2023 | 2023 | HTS-AT trained on 22 audio tasks and GPT-2, 4.6 million pairs, sounds of 7 seconds | — |

## Lineage

- **Predecessors:** [CLIP](clip.md) (training and classification with sentences), [BERT](bert.md)
  and CNN14 of PANNs (the encoders), AudioCLIP and Wav2CLIP (sound in the space of CLIP).
- **Successors:** CLAP 2023 and the captioning model built on it; [ImageBind](imagebind.md) also
  places sound in a space with text, bound by images.

## Strengths and weaknesses

### Strengths

- Classes are free text; no labeled sounds are needed.
- At its publication the best zero-shot accuracy on ESC-50, UrbanSound8K and FSD50K, from little
  data.
- Built from known encoders, with open code and weights.

### Weaknesses

- Barely better than chance for speech: emotions, keywords and the number of speakers hardly appear
  in the descriptions (§4.2).
- One vector for 5 seconds: no information about when a sound occurs.
- The result depends on the wording, by 4 points on ESC-50.

## SiNND

```sinnd
import std.nn

layer LogMel(wave: [N, W]; mels: int, rate: float, low: float, high: float, fft: int, hop: int)
    -> (mel: [N, W ÷ hop + 1, mels]) {
    """
    Energies in decibels of `mels` triangular bands between `low` and `high`, which lie evenly on
    the mel scale of Slaney: linear below 1000 Hz, logarithmic above.
    """
    window = 0.5 - 0.5 * cos(arange(fft, step=1.0) * (2.0 * 3.141592653589793 / fft))   # Hann
    x = Pad(wave, pads=(0, fft ÷ 2, 0, fft ÷ 2), mode=:reflect)
    s = STFT(Unsqueeze(x, axis=2), window; hop)
    power = Sum(s .* s, axes=(3,))
    let first = low * 3.0 / 200.0
    let last = 15.0 + log(high / 1000.0) * 27.0 / log(6.4)
    m = first + arange(mels + 2, step=1.0) * ((last - first) / (mels + 1))
    edges = Where(m .< 15.0, m * (200.0 / 3.0), 1000.0 * exp((m - 15.0) * (log(6.4) / 27.0)))
    f = Unsqueeze(arange(fft ÷ 2 + 1, step=1.0) * (rate / fft), axis=1)
    rise = (f .- edges[0:mels]) ./ (edges[1:mels + 1] - edges[0:mels])
    fall = (edges[2:mels + 2] .- f) ./ (edges[2:mels + 2] - edges[1:mels + 1])
    bands = max(min(rise, fall), 0.0) .* (2.0 ./ (edges[2:mels + 2] - edges[0:mels]))
    mel = (10.0 / log(10.0)) * log(max(power * bands, 1e-10))
}

layer ConvBlock(x: [N, C, T, F]; out: int) -> (y: [N, out, T, F]) {
    """Two 3x3 convolutions with batch normalization and ReLU."""
    x = ReLU(BatchNorm(Conv(x; out, kernel=3, pad=:same, use_bias=false)))
    y = ReLU(BatchNorm(Conv(x; out, kernel=3, pad=:same, use_bias=false)))
}

layer CNN14(mel: [N, T, F]; widths: (int...), out: int) -> (y: [N, out]) {
    """
    CNN14 of PANNs: the spectrogram as an image, halved between the blocks. The mean over the
    frequencies, then the sum of maximum and mean over time.
    """
    x = Unsqueeze(BatchNorm(mel')', axis=1)
    for (i, width) in enumerate(widths) {
        if i > 0 {
            x = AvgPool(x, kernel=2)
        }
        x = ConvBlock(x, out=width)
    }
    x = Mean(x, axes=(3,))
    y = ReLU(Linear(Max(x, axes=(2,)) + Mean(x, axes=(2,)); out))
}

layer EncoderLayer(x: [N, T, D], bias: [N, 1, T, T]; heads: int, hidden: int) -> (y: [N, T, D]) {
    """Self-attention over all positions and a feed-forward network, each normalized after its residual."""
    x = LayerNorm(x + MultiHeadAttention(x; mask=bias, heads), eps=1e-12)
    y = LayerNorm(x + MLP(x; hidden), eps=1e-12)
}

layer BERT(@dtype(:int64) ids: [N, T], @dtype(:int64) mask: [N, T]; vocab: int, dim: int,
           layers: int, heads: int, hidden: int, positions: int) -> (y: [N, dim]) {
    """
    BERT for a single sentence. The state of the first token, [CLS], stands for the text; tokens
    with `mask` 0 are padding, which nothing attends to.
    """
    param segments: [2, dim]
    x = Embedding(ids; num=vocab, dim) .+ Embedding(arange(T); num=positions, dim) .+ segments[0]
    x = LayerNorm(x, eps=1e-12)
    bias = Expand(Where(Reshape(mask, [N, 1, 1, T]) .== 0, -inf, 0.0), [N, 1, T, T])
    for i in 0:layers {
        x = EncoderLayer(x, bias; heads, hidden)
    }
    y = x[:, 0]
}

layer Projection(x: [N, D]; out: int) -> (y: [N, out]) {
    """Leads an encoder into the common space: a linear layer and a residual one, normalized."""
    a = Linear(x; out, use_bias=false)
    y = LayerNorm(a + Linear(GELU(a); out, use_bias=false))
}

model CLAP(wave: [N, W], @dtype(:int64) ids: [M, T], @dtype(:int64) mask: [M, T];
           embed: int = 1024, rate: float = 32000.0, mels: int = 64, low: float = 50.0,
           high: float = 14000.0, fft: int = 1024, hop: int = 320,
           widths: (int...) = (64, 128, 256, 512, 1024, 2048), vocab: int = 30522, dim: int = 768,
           layers: int = 12, heads: int = 12, hidden: int = 3072, positions: int = 512)
    -> (audio: [N, embed], text: [M, embed], scores: [N, M]) {
    """
    CLAP of 2022: sounds of 5 seconds at 44.1 kHz and texts in one space. A softmax over the
    texts of a row of `scores` is the zero-shot classifier.

    Args:
        rate: sampling rate for which the mel bands are computed. The released weights contain the
            bands for 32 kHz, so that they lie 1.38 times higher in the sound of 44.1 kHz.
    """
    param log_scale: []
    let width = widths[-1]
    a = CNN14(LogMel(wave; mels, rate, low, high, fft, hop); widths, out=width)
    audio = L2Normalize(Projection(a, out=embed))
    b = BERT(ids, mask; vocab, dim, layers, heads, hidden, positions)
    text = L2Normalize(Projection(b, out=embed))
    scores = exp(log_scale) .* (audio * text')
}
```

- **Fidelity:** faithful: the released model of 2022 from the samples and tokens to the scores. Left
  out: the tokenizer, the repetition or random cut to 5 seconds, the segment numbers of BERT (all 0
  for one sentence), the unused classifier of AudioSet and the unused pooling layer of BERT.
- **Mel bands:** the released file contains the bands for a sampling rate of 32 kHz and 50 to 14,000
  Hz, as in the pre-trained CNN14, and the official program loads them, although it feeds sound of
  44.1 kHz. In that sound the bands reach from 69 to 19,294 Hz; the paper states 50 to 8,000 Hz.
  `rate` therefore is 32000.
- **Checked:** with the released weights against a transcription of the official code with the
  filters of the file and the `BertModel` of `transformers`: speech, a song and noise with five
  texts of 100 tokens. The vectors agree within 1e-6, the scores within 3.5e-5 (values up to 10.0),
  also for 2.3 seconds and texts without padding. The model gives "a person speaking" 0.996, "music"
  1.000 and "white noise" 0.586.
- **Parameters:** 193,550,273: the audio encoder 79,673,792, BERT 108,891,648, the projections
  3,147,776 and 1,837,056, the scale. The file has 1,670,415 more in the two unused layers.
- **Std ops:** `cos`, `arange`, `Pad`, `STFT`, `Unsqueeze`, `Sum`, `Where`, `exp`, `log`, `max`,
  `min`, `ReLU`, `BatchNorm`, `Conv`, `AvgPool`, `Mean`, `Linear`, `Max`, `LayerNorm`,
  `MultiHeadAttention`, `MLP`, `Embedding`, `Expand`, `Reshape`, `GELU`, `L2Normalize`.
- **Local layers:** `LogMel` (with the mel scale of Slaney), `ConvBlock`, `CNN14`, `EncoderLayer`,
  `BERT` and `Projection`.
- **ONNX:** exports with `sinnd-onnx`, 390 nodes.

## References

- **Paper:** Benjamin Elizalde, Soham Deshmukh, Mahmoud Al Ismail, Huaming Wang, "CLAP: Learning
  Audio Concepts From Natural Language Supervision", 2022. <https://arxiv.org/abs/2206.04769>
- **Code:** <https://github.com/microsoft/CLAP>
- **Reference implementation:** the official code with the weights at
  <https://huggingface.co/microsoft/msclap>
- **Further reading:** Benjamin Elizalde, Soham Deshmukh, Huaming Wang, "Natural Language
  Supervision for General-Purpose Audio Representations", 2023, <https://arxiv.org/abs/2309.05767>;
  Yusong Wu et al., "Large-scale Contrastive Language-Audio Pretraining with Feature Fusion and
  Keyword-to-Caption Augmentation", 2022, <https://arxiv.org/abs/2211.06687>; Qiuqiang Kong et al.,
  "PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition", 2019,
  <https://arxiv.org/abs/1912.10211>; Andrey Guzhov et al., "AudioCLIP: Extending CLIP to Image,
  Text and Audio", 2021, <https://arxiv.org/abs/2106.13043>; Ho-Hsiang Wu et al., "Wav2CLIP:
  Learning Robust Audio Representations From CLIP", 2021, <https://arxiv.org/abs/2110.11499>
