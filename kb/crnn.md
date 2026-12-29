---
name: CRNN
aliases: [Convolutional Recurrent Neural Network]
authors: [Baoguang Shi, Xiang Bai, Cong Yao]
organization: [Huazhong University of Science and Technology]
published: 2015-07-21
venue: IEEE TPAMI 2017
field: vision/classification
fields: [sequence]
tags: [cnn, lstm, bidirectional, ctc, text-recognition, ocr, sequence-labeling]
parameters:
  CRNN: 8.3M
compute:
  CRNN: 0.70 GMACs @ 100x32
license: MIT
sinnd: faithful
---

# CRNN

A convolutional recurrent network for image-based sequence recognition: a CNN turns a text line
image into a sequence of column features, a deep bidirectional LSTM labels every column and a CTC
layer turns the per-frame labels into a word, without character segmentation or a fixed lexicon.
CRNN became the standard baseline of scene text recognition and the recognizer of many OCR systems.

## Purpose and applications

Built to recognize words in cropped scene text images end to end, from word-level labels only,
for sequences of any length. Used for scene text and document line recognition (the recognizer
stage after a text detector in OCR pipelines), license plates and
other sequence-like objects; the paper also applies it to optical music recognition.

## Key innovations

- **CNN + RNN + CTC in one network**: convolutional features, a recurrent sequence model and
  Connectionist Temporal Classification trained jointly with one loss from image and label
  sequence; no character bounding boxes and no preprocessing beyond scaling the height.
- **Map-to-sequence**: every column of the final feature map (height 1) is one frame, the feature
  of a vertical image stripe; the receptive fields of neighboring frames overlap.
- **Rectangular pooling**: the last two pooling layers use 1x2 windows (2 high, stride 1 across
  the width), so the feature sequence keeps enough frames for narrow characters such as `i` and `l`.
- **Lexicon-based transcription with a BK-tree**: candidates within an edit distance of the
  lexicon-free result are scored with the CTC probability, which scales to 50k-word lexicons.

## Architecture

Reference variant: the released model as converted to PyTorch by crnn.pytorch (37 classes: CTC
blank, digits and lower-case letters). The 32-pixel high grayscale image in [-1, 1] passes seven
3x3 convolutions (the last 2x2) with 64, 128, 256, 256, 512, 512, 512 channels and ReLU, batch
normalization after the third, fifth and seventh, max pooling after the first two and rectangular
pooling after the fourth and sixth. The `[N, 512, 1, T]` map becomes a sequence of `T` frames of 512
features. Two bidirectional LSTMs with 256 units per direction each concatenate both directions and
project linearly (to 256, then to 37 classes). Transcription takes the best path (the most likely
label per frame), merges repeated labels and removes blanks.

| Stage | Operation | Output shape |
|---|---|---|
| Input | Grayscale word image, height 32, width 100 in training | `[N, 1, 32, 100]` |
| Convolutions | 7 conv (3x3, last 2x2), 3 BN, 2 max pools 2x2, 2 pools 2x2 with stride (2, 1) | `[N, 512, 1, 26]` |
| Map-to-sequence | Columns to frames | `[N, 26, 512]` |
| Recurrent layers | 2 bidirectional LSTMs (256 per direction) with linear projections | `[N, 26, 37]` |
| Transcription | Best path (arg max per frame), then CTC collapse | `[N, 26]` |

## Features

- Variable width: images are scaled to height 32 and proportionally in width (at least 100
  pixels); the sequence has `W/4 + 1` frames.
- Lexicon-free and lexicon-based recognition (small per-image lexicons or a 50k-word lexicon
  searched through a BK-tree).
- Original Torch7 implementation with a released model; crnn.pytorch converts it to PyTorch and
  re-implements training.

## Compute and data

- **Training data:** the synthetic word dataset of Jaderberg et al. (Synth), 8 million training
  images; no fine-tuning on the real benchmarks.
- **Training cost:** ADADELTA (ρ = 0.9), images scaled to 100x32, about 50 hours on one NVIDIA
  Tesla K40; 0.16 s per IC03 test sample without a lexicon.
- **Results:** lexicon-free word accuracy: IIIT5k 78.2%, SVT 80.8%, IC03 89.4%, IC13 86.7%; with
  50-word lexicons IIIT5k 97.6%, SVT 96.4%, IC03 98.7%; 8.3M parameters (Jaderberg et al.'s
  word classifier 490M).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| CRNN (paper, music) | 2015 | Same network trained on synthetic score images for optical music recognition (pitch sequences) | — |
| crnn.pytorch with LeakyReLU | 2017 | Option `leakyRelu` (slope 0.2) and arbitrary alphabets for retraining | — |
| RARE | 2016 | Spatial transformer rectification in front of a CNN-BiLSTM encoder and an attention decoder | — |
| SAR | 2018 | ResNet encoder, LSTM encoder-decoder with 2D attention instead of CTC, for irregular text | — |
| [TrOCR](trocr.md) | 2021 | Transformer encoder-decoder from pre-trained image and text models instead of CNN, LSTM and CTC | [TrOCR](trocr.md) |

## Lineage

- **Predecessors:** [VGG](vgg.md) (convolutional layers), [LSTM](lstm.md) and bidirectional RNNs,
  Connectionist Temporal Classification (Graves et al.), Jaderberg et al.'s synthetic data and word
  classifiers.
- **Successors:** RARE (rectification), attention-based recognizers such as SAR,
  [TrOCR](trocr.md) and other transformer recognizers; CRNN remains a common fast recognizer in OCR
  toolkits.

## Strengths and weaknesses

### Strengths

- Small (8.3M parameters) and fast; trains from word images and transcriptions only.
- Handles sequences of any length and works without or with a lexicon.

### Weaknesses

- CTC assumes monotonic, roughly horizontal text and conditionally independent frame labels;
  curved or rotated text needs rectification, and no language model is built in.
- The fixed 32-pixel height and 4-pixel frame stride limit dense or very long lines; attention and
  transformer recognizers are more accurate on irregular text.

## SiNND

```sinnd
import std.nn

layer ConvReLU(x: [N, C, H, W]; out: int, kernel: int = 3, pad: int = 1, bn: bool = false)
    -> (y) {
    """Convolution with bias, optional batch normalization, ReLU."""
    y = Conv(x; out, kernel, pad)
    if bn {
        y = BatchNorm(y)
    }
    y = ReLU(y)
}

layer BidirectionalLSTM(x: [N, T, I]; hidden: int, out: int) -> (y: [N, T, out]) {
    """
    A forward and a backward LSTM over the frames, their states concatenated and projected by a
    linear layer (deep bidirectional LSTM of the paper).
    """
    y = Linear(LSTM(x; hidden, direction=:bidirectional).ys; out)
}

model CRNN(img: [N, 1, 32, W]; classes: int = 37, hidden: int = 256)
    -> (logits: [N, T, classes], path: [N, T]) {
    """
    CRNN of crnn.pytorch (converted from the original Torch model): a 32-pixel high grayscale
    word image in [-1, 1] to one label distribution per frame (`T = W/4 + 1` columns, 26 at
    width 100) over the blank (class 0) and `0-9a-z`; `path` is the best (greedy) CTC path.
    """
    let T = W ÷ 4 + 1
    group "Convolutional layers" {
        x = MaxPool(ConvReLU(img, out=64), kernel=2, stride=2)              # [N, 64, 16, W/2]
        x = MaxPool(ConvReLU(x, out=128), kernel=2, stride=2)               # [N, 128, 8, W/4]
        x = ConvReLU(ConvReLU(x, out=256, bn=true), out=256)
        x = MaxPool(x, kernel=2, stride=(2, 1), pad=(0, 1))                 # [N, 256, 4, W/4+1]
        x = ConvReLU(ConvReLU(x, out=512, bn=true), out=512)
        x = MaxPool(x, kernel=2, stride=(2, 1), pad=(0, 1))                 # [N, 512, 2, W/4+2]
        x = ConvReLU(x, out=512, kernel=2, pad=0, bn=true)                  # [N, 512, 1, T]
    }
    group "Recurrent layers" {
        frames = Rearrange(x, [N, C, 1, T], [N, T, C])                       # map-to-sequence
        frames = BidirectionalLSTM(frames; hidden, out=hidden)
        logits = BidirectionalLSTM(frames; hidden, out=classes)
    }
    path = ArgMax(logits, axis=2)                                           # transcription
}
```

- **Fidelity:** faithful: the `CRNN(32, 1, 37, 256)` of crnn.pytorch with the released model
  converted from the original Torch7 weights; 8,331,301 parameters without batch normalization
  statistics. The weights (read from the legacy PyTorch tar format) in the export match
  crnn.pytorch within 1e-4 on logits of magnitude up to 134 for its `demo.png` and random input,
  with identical best paths; the demo decodes to `available`. Collapsing repeats and removing
  blanks (CTC decoding of the best path) and lexicon search stay outside the block; `path` is the
  per-frame arg max.
- **Std ops:** `Conv`, `BatchNorm`, `ReLU`, `MaxPool`, `LSTM`, `Linear`, `ArgMax`, `Rearrange`.
- **Local layers:** `ConvReLU`, `BidirectionalLSTM`.
- **ONNX:** exports with `sinnd-onnx` (two bidirectional ONNX `LSTM` nodes).

## References

- **Paper:** Baoguang Shi, Xiang Bai, Cong Yao, "An end-to-end trainable neural network for
  image-based sequence recognition and its application to scene text recognition", IEEE TPAMI 39(11),
  2017, <https://arxiv.org/abs/1507.05717>
- **Code:** <https://github.com/bgshih/crnn>
- **Reference implementation:** crnn.pytorch <https://github.com/meijieru/crnn.pytorch>
- **Further reading:** Alex Graves et al., "Connectionist temporal classification: labelling
  unsegmented sequence data with recurrent neural networks", ICML 2006
