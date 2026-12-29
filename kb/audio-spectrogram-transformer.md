---
name: Audio Spectrogram Transformer
aliases: [AST]
authors: [Yuan Gong, Yu-An Chung, James Glass]
organization: [MIT Computer Science and Artificial Intelligence Laboratory]
published: 2021-04-05
venue: Interspeech 2021
field: audio
fields: [speech]
tags: [transformer, vit, audio-classification, audio-tagging, mel-spectrogram, transfer-learning]
parameters:
  AST (AudioSet, 527 classes): 86.6M
  AST (Speech Commands V2, 35 classes): 85.4M
license: BSD 3-Clause
sinnd: faithful
---

# Audio Spectrogram Transformer

The Audio Spectrogram Transformer (AST) is the first convolution-free, purely attention-based audio
classification model: it splits a log-mel spectrogram into overlapping 16 × 16 patches, adds the two
class tokens of DeiT and applies its unchanged Transformer encoder, starting from weights for
ImageNet. It was the first in all three benchmarks: 0.485 mAP on AudioSet (ensemble), 95.6% accuracy
on ESC-50 and 98.1% on Speech Commands V2.

## Purpose and applications

Audio classification was dominated by convolutional networks, the best of them with attention on top
(PANNs, PSLA). Transformers need more data than typical audio datasets provide, and ViT had only
been used on fixed-size images. AST adapts an off-the-shelf ImageNet-pretrained DeiT to a
single-channel spectrogram of variable length: the patch embedding averages the three image
channels, positional embeddings are cut and bilinearly interpolated to the spectrogram patch grid,
and the classification head is reinitialized (§2.2). The authors used it later as the audio encoder
of the language model LTU, and self-supervised models such as SSAST and Audio-MAE start from the
same patches of a spectrogram.

## Key innovations

- **Convolution-free pure attention for audio classification** (§2.1): a standard Transformer
  encoder on a spectrogram, with no CNN before it; only the linear projection of the patches can be
  written as a convolution, with kernel 16 and stride 10.
- **Overlapping patch split with positional adaptation** (§2.1, §2.2): 16 × 16 patches that overlap
  by 6 in frequency and time, 12 × 101 for 10.24 seconds. The 24 × 24 position embeddings of DeiT
  are cut to 12 rows and interpolated to the number of columns, so one architecture works for inputs
  of 1, 5 and 10 seconds.
- **ImageNet-to-audio transfer** (§2.2): the weights of the patch projection are averaged over the
  RGB channels (the code adds them up) and the outputs of the two class tokens are averaged. The
  pretraining raises the mAP on AudioSet from 0.366 to 0.459, with the balanced set, about 1% of the
  data, from 0.148 to 0.347 (Table 2).

## Architecture

Reference variant: the released model for AudioSet with the best mAP of a single model (0.459), the
average of the weights after each epoch. It has the sizes of DeiT-Base: width 768, 12 layers and 12
heads.

| Stage | Operation | Output shape |
|---|---|---|
| Input | log-mel filterbank energies with 128 bins, windows of 25 ms every 10 ms, 16 kHz | `[N, 1024, 128]` |
| Normalization | mean of the data set to 0, deviation to 0.5 | `[N, 1024, 128]` |
| Patches | convolution 16 × 16 with stride 10 over frequency and time | `[N, 768, 12, 101]` |
| Tokens | rows one after another, behind the class and the distillation token | `[N, 1214, 768]` |
| Positions | plus one learned vector per token | `[N, 1214, 768]` |
| Encoder | 12 pre-norm blocks: attention with 12 heads, GELU MLP with 3,072 units | `[N, 1214, 768]` |
| Pooling | layer norm, mean of the first two tokens | `[N, 768]` |
| Head | layer norm, linear layer | `[N, 527]` |

A clip of 10.24 seconds gives 12 × 101 = 1,212 patches (the paper rounds to 12 × 100), so the
encoder sees 1,214 tokens. The classes of AudioSet can occur together: the network ends with one
logit per class, trained with binary cross-entropy behind a sigmoid.

## Features

- **Input:** log-mel filterbank energies of 16 kHz audio. The length is chosen for the training
  (1,024 frames for AudioSet, 512 for ESC-50, 128 for Speech Commands), since the positions are a
  table; shorter clips are filled up with zeros.
- **Output:** independent logits for the 527 classes of AudioSet, or one class out of 50 or 35.
- **Weights:** eight models are released, seven for AudioSet with strides from 10 to 16 and one for
  Speech Commands V2; the code can also start from the ImageNet weights of the tiny, small and base
  DeiT.
- **Transfer:** the code adapts the AudioSet model to other lengths and classes by cutting or
  interpolating its positions.

## Compute and data

- **Training data:** AudioSet, over 2 million 10-second clips from YouTube with 527 classes (full
  training set 2M, balanced one 22k, evaluation set 20k); weights of the distilled DeiT-Base for
  ImageNet (384 × 384, 85.2% top-1); ESC-50 (2,000 5-second clips, 50 classes) and Speech Commands
  V2 (105,829 1-second clips, 35 classes). Log-mel features from 16 kHz audio.
- **Training cost:** hours are not reported; 5 epochs on the full AudioSet (30 for the CNN with
  attention of PSLA) with batches of 12, Adam, binary cross-entropy and initial learning rate 1e-5
  halved every epoch after the 2nd (balanced set: 25 epochs, learning rate 5e-5, halved every 5
  epochs after the 10th). Augmentation is mixup 0.5 and SpecAugment time masking up to 192 frames
  and frequency masking up to 48 bins; averaging the weights of all epochs raises the mAP from 0.448
  to 0.459. ESC-50 uses batch 48 for 20 epochs; Speech Commands V2 batch 128, up to 20 epochs,
  frequency/time masking, random noise and mixup.
- **Results:** AudioSet full mAP (Table 1): AST single 0.459 ± 0.000 (weight averaged), Ensemble-S
  0.475 (three seeds), Ensemble-M 0.485 (six models with different patch strides); balanced mAP
  0.347 ± 0.001, 0.363, 0.378. Previous best PANNs: 0.439 full, 0.278 balanced; PSLA single: 0.444
  full, 0.319 balanced. Table 7: ESC-50 AST-P 95.6 ± 0.4% (with AudioSet pretraining), AST-S 88.7 ±
  0.7% (ImageNet only); Speech Commands V2 AST-S 98.11 ± 0.05%, AST-P 97.88 ± 0.03%. Overlap of the
  patches (Table 5): none (512 patches) 0.451, by 2 0.456, by 4 0.455, by 6 (1,212 patches) 0.459.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Larger strides | 2021 | strides of 12, 14 or 16 instead of 10, down to 512 patches; 0.447 to 0.442 mAP without averaged weights | — |
| Other initial weights | 2021 | ViT-Base 0.320, ViT-Large 0.330 (without overlap) and DeiT without distillation 0.330 instead of 0.347 on the balanced set | — |
| SSAST | 2021 | pre-trained without labels on AudioSet and LibriSpeech: finds and reconstructs hidden patches; 60.9% better on average than AST from scratch | — |
| CMKD | 2022 | AST and a CNN teach each other by distillation; the network is unchanged | — |
| Audio-MAE | 2022 | masked autoencoder on patches without overlap, whose decoder attends in local windows | [MAE](mae.md) |
| BEATs | 2022 | predicts the labels that a tokenizer gives to hidden patches, both trained in turns; 0.506 mAP on AudioSet | — |
| LTU | 2023 | AST as the audio encoder of LLaMA with low-rank adapters, answers questions about sounds | — |

## Lineage

- **Predecessors:** [Vision Transformer](vision-transformer.md) and [DeiT](deit.md) for the network
  and its initial weights; PSLA for the training recipe (ImageNet weights, balanced sampling, mixup,
  averaged weights); PANNs, CNNs with 80.8M parameters (CNN14) and 0.431 mAP.
- **Successors:** SSAST, CMKD, Audio-MAE and BEATs; LTU as a language model that listens through it.

## Strengths and weaknesses

### Strengths

- One network for sounds and speech from 1 to 10 seconds, better than the best CNNs with attention
  on all three benchmarks.
- Weights for images are a useful start for spectrograms: 0.459 instead of 0.366 mAP on AudioSet,
  0.347 instead of 0.148 with 1% of the data.
- Needs few epochs (5 on AudioSet), and a standard encoder runs everywhere.

### Weaknesses

- Attention over 1,214 tokens for 10 seconds; the overlap that gives the best results more than
  doubles their number.
- Depends on supervised pre-training on images, which fixes the shape of the patches: from scratch,
  patches of 128 × 2 in the order of time are better than 16 × 16 (0.154 against 0.143 on the
  balanced set), but there are no such weights.
- The length of the input is fixed after the training, and a clip is classified as a whole.

## SiNND

```sinnd
import std.nn

layer TransformerBlock(x: [N, L, D]; heads: int, hidden: int) -> (y: [N, L, D]) {
    """Pre-norm block of ViT and DeiT."""
    h = x + MultiHeadAttention(LayerNorm(x, eps=1e-6); heads)
    y = h + MLP(LayerNorm(h, eps=1e-6); hidden)
}

model AudioSpectrogramTransformer(mel: [N, frames, bins]; classes: int = 527, frames: int = 1024,
                                  bins: int = 128, patch: int = 16, stride: int = 10,
                                  dim: int = 768, layers: int = 12, heads: int = 12,
                                  hidden: int = 3072, mean: float = -4.2677393,
                                  deviation: float = 4.5689974) -> (logits: [N, classes]) {
    """
    AST-Base with the weights for AudioSet: log-mel filterbank energies of 10.24 seconds to a
    logit for each of 527 classes, several of which can be present. `mean` and `deviation` are
    those of the training spectrograms, whose values end up with a deviation of 0.5.
    """
    x = (mel - mean) / (2.0 * deviation)
    let rows = (bins - patch) ÷ stride + 1
    let columns = (frames - patch) ÷ stride + 1
    param class_token: [1, 1, dim]
    param distillation_token: [1, 1, dim]
    param positions: [1, 2 + rows * columns, dim]
    # 12 rows (frequencies) of 101 overlapping patches (time)
    x = Conv(Rearrange(x, [N, T, F], [N, 1, F, T]); stride, out=dim, kernel=patch)
    x = Rearrange(x, [N, D, R, C], [N, (R, C), D])
    x = Concat(Expand(class_token, [N, 1, dim]), Expand(distillation_token, [N, 1, dim]), x,
               axis=1) .+ positions
    for i in 0:layers {
        x = TransformerBlock(x; heads, hidden)
    }
    x = LayerNorm(x, eps=1e-6)
    logits = Linear(LayerNorm((x[:, 0] + x[:, 1]) / 2.0), out=classes)
}
```

- **Fidelity:** faithful to the released model with 0.4593 mAP. The input is the log-mel spectrogram
  before the normalization. Left out: the computation of the filterbank energies (`fbank` of Kaldi,
  as in torchaudio), the sigmoid and the adaptation of the positions to other lengths before a
  training.
- **Norms:** `eps` is that of the official code, 1e-6 in the encoder (timm) and 1e-5 in the head
  (PyTorch's default). The converted model in transformers has 1e-12 everywhere; on real recordings
  the difference does not matter.
- **Checked:** against transformers with the released weights and the `eps` above: the logits (-13
  to -1.5) differ by at most 1.5e-5 for five recordings of speech, a song and random input. "Speech"
  is the most probable class of all speech recordings (0.68 to 0.91), "Music" that of the song
  (0.64). With `frames=128`, `classes=35` and its statistics the block is the released model for
  Speech Commands V2 (at most 1.4e-5 for random input).
- **Parameters:** 86,594,063, as in the released file: 12 blocks with 7,087,872 each, positions
  932,352, patch projection 197,376, head 405,263, class and distillation token 1,536, final layer
  norms 3,072 (1,536 each). The model for Speech Commands has 85,395,491.
- **Std ops:** `MultiHeadAttention`, `LayerNorm`, `MLP`, `Conv`, `Rearrange`, `Concat`, `Expand`,
  `Linear`.
- **Local layers:** `TransformerBlock`.
- **ONNX:** exports with `sinnd-onnx` (251 nodes).

## References

- **Paper:** Yuan Gong, Yu-An Chung, James Glass, "AST: Audio Spectrogram Transformer", Interspeech
  2021. <https://arxiv.org/abs/2104.01778>
- **Code:** <https://github.com/YuanGongND/ast>
- **Reference implementation:** `ASTForAudioClassification` in Hugging Face transformers,
  <https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593>
- **Further reading:** Qiuqiang Kong et al., "PANNs: Large-Scale Pretrained Audio Neural Networks
  for Audio Pattern Recognition", IEEE/ACM TASLP 2020, <https://arxiv.org/abs/1912.10211>; Yuan
  Gong, Yu-An Chung, James Glass, "PSLA: Improving Audio Tagging with Pretraining, Sampling,
  Labeling, and Aggregation", IEEE/ACM TASLP 2021, <https://arxiv.org/abs/2102.01243>; Yuan Gong et
  al., "SSAST: Self-Supervised Audio Spectrogram Transformer", AAAI 2022,
  <https://arxiv.org/abs/2110.09784>; Yuan Gong et al., "CMKD: CNN/Transformer-Based Cross-Model
  Knowledge Distillation for Audio Classification", 2022, <https://arxiv.org/abs/2203.06760>; Po-Yao
  Huang et al., "Masked Autoencoders that Listen", NeurIPS 2022, <https://arxiv.org/abs/2207.06405>;
  Sanyuan Chen et al., "BEATs: Audio Pre-Training with Acoustic Tokenizers", 2022,
  <https://arxiv.org/abs/2212.09058>; Yuan Gong et al., "Listen, Think, and Understand", ICLR 2024,
  <https://arxiv.org/abs/2305.10790>
