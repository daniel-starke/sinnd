---
name: Conformer
aliases: [Conformer-CTC, Conformer Transducer]
authors: [Anmol Gulati, James Qin, Chung-Cheng Chiu, Niki Parmar, Yu Zhang, et al.]
organization: [Google]
published: 2020-05-16
venue: Interspeech 2020
field: speech
fields: [audio, sequence]
tags: [transformer, cnn, relative-position, depthwise-convolution, glu, macaron, ctc, transducer, speech-recognition]
parameters:
  Conformer (S): 10.3M
  Conformer (M): 30.7M
  Conformer (L): 118.8M
  Conformer-CTC Small (NeMo): 13.2M
  Conformer-CTC Large (NeMo): 121M
license: Apache 2.0 (NeMo code), CC BY 4.0 (NVIDIA weights); no weights by the authors
sinnd: faithful
---

# Conformer

Conformer is a convolution-augmented Transformer encoder for speech recognition that sandwiches a
multi-head self-attention module with relative positional encoding and a depthwise convolution
module between two half-step feed-forward modules in every block. It combines global content-based
attention with local convolution features and reached 2.1%/4.3% WER on LibriSpeech test-clean and
test-other without an external language model in 2020.

## Purpose and applications

Transformers model long-range global context well but are less capable of extracting fine-grained
local patterns; convolutional networks exploit local information but need many layers or parameters
to capture global information (§1). Conformer studies how to combine convolution and self-attention
in one parameter-efficient block: a gated depthwise convolution module sits after self-attention,
and two half-step feed-forward modules surround both (§2). The encoder is used with CTC, attention
and transducer decoders for speech recognition, and ESPnet applied it to speech translation, speech
separation and speech synthesis (Guo et al., 2020).

## Key innovations

- **Convolution module inside the Transformer block** (§2.2): a pointwise convolution expands the
  model dimension by two and a gated linear unit (GLU) gates one half by the other; a single 1-D
  depthwise convolution follows, then BatchNorm, Swish and a pointwise projection back to the model
  dimension. Placing it after multi-head self-attention captures local context that attention alone
  leaves out. In the ablation of §3.4.1 (Table 3), which turns a Conformer step by step into a
  Transformer, removing the convolution raises the WER on LibriSpeech test-other from 4.5 to 4.9
  without a language model. Lightweight convolution, convolution before the attention and both in
  parallel are worse on dev-other (§3.4.2).
- **Macaron-style Conformer block** (§2.4, Eq. 1): two pre-norm feed-forward modules with half-step
  residual weights sandwich the multi-head self-attention and convolution modules, and a final layer
  norm closes the block. The pair of half-steps comes from Macaron-Net, the relative attention from
  Transformer-XL. In Table 3, one feed-forward module instead of the pair costs another 0.1 points
  on test-other, and attention without relative positions another 0.6.

## Architecture

Reference variant: the released NVIDIA NeMo Conformer-CTC small model
(`nvidia/stt_en_conformer_ctc_small`), with 16 layers, model dimension `D = 176`, 4 attention heads
of width 44, feed-forward hidden dimension 704, depthwise convolution kernel 31 and 1,025 output
classes (1,024 SentencePiece unigram tokens plus the CTC blank; the model card says 128 tokens). The
paper's S/M/L models use the same blocks with encoder depths 16/16/17, dimensions 144/256/512, 4/4/8
heads and kernel 32, plus a transducer decoder with one LSTM layer of 320/640/640 units (Table 1).
For `T` input frames, the strided subsampling gives `T_out = (T - 1) ÷ 4 + 1` output frames.

| Stage | Operation | Output shape |
|---|---|---|
| Input | 80-channel log-mel frames, 25 ms window, 10 ms hop | `[N, T, 80]` |
| Subsampling 1 | Conv2d 3x3, stride 2, pad 1, 1 -> 176 channels, ReLU | `[N, 176, (T - 1) ÷ 2 + 1, 40]` |
| Subsampling 2 | Conv2d 3x3, stride 2, pad 1, 176 -> 176 channels, ReLU | `[N, 176, T_out, 20]` |
| Input projection | Rearrange to `[N, T_out, 3520]`, Linear 3,520 -> 176, scale by `sqrt(176)` | `[N, T_out, 176]` |
| Position encoding | interleaved sinusoidal relative table from `T_out - 1` to `-(T_out - 1)`, not added to the input | `[1, 2 T_out - 1, 176]` |
| Conformer block x16 | pre-norm half-step FFN, relative self-attention, convolution module, pre-norm half-step FFN, final LayerNorm | `[N, T_out, 176]` |
| Output projection | Linear 176 -> 1,025 | `[N, T_out, 1025]` |
| Greedy CTC decoding | most probable token per frame without repetitions and blanks | `[N, T_out]` |

The subsampling is the NeMo `striding` front end: two 3x3 convolutions of stride 2 and padding 1
reduce time by four and frequency from 80 to 20, then the 176 x 20 channels and bins are flattened
(3,520 values) and projected to 176. Before the blocks, NeMo scales the input by `sqrt(d_model)`
(`xscaling`). The relative positional encoding is the Transformer-XL scheme: for each output frame
the attention head computes a content score `(q + u) k^T` and a position score `(q + v) p^T`, where
`p` is a bias-free linear projection of the sinusoidal relative table and `u`, `v` are per-head
`[4, 44]` position biases. `RelativeShift` moves these scores so that entry `(i, j)` gets the one
for the distance `i - j`. The scores are scaled by `1 / sqrt(44)`, softmaxed over keys, multiplied
by the values and passed through the output projection.

Each Conformer block applies, in order, pre-norm half-step feed-forward (`Linear 176 -> 704`, SiLU,
dropout, `Linear 704 -> 176`, weight 0.5), pre-norm relative multi-head self-attention, pre-norm
convolution module (pointwise `176 -> 352` with GLU, depthwise convolution of kernel 31 and padding
15 with 176 groups, BatchNorm, SiLU, pointwise `176 -> 176`) and a second pre-norm half-step
feed-forward, and a final LayerNorm; in the training, dropout 0.1 follows every module. LayerNorm
and BatchNorm use epsilon 1e-5. The checkpoint has 13,154,033 parameters: 900,416 in the strided
pre-encoder, 12,072,192 in the 16 blocks (754,512 each) and 181,425 in the output projection. The
running means and variances of the 16 BatchNorm layers are not counted.

## Features

- **Input and output:** 80-channel log-mel filterbanks at 16 kHz (25 ms Hann window, 10 ms hop,
  per-feature normalization, log) and frame-level logits over 1,024 SentencePiece unigram tokens
  plus the CTC blank, at one quarter of the input frame rate.
- **Positions and length:** relative sinusoidal positional encoding with no learned position table;
  the attention uses the same blocks for any utterance length, with `2 T_out - 1` relative positions
  and a bias-free position projection.
- **Not streaming:** the released model attends to the whole utterance and pads the depthwise
  convolution on both sides. NeMo's encoder also has a streaming form with limited context, causal
  convolutions and caches.
- **Checkpoints:** NVIDIA's configuration names four sizes of Conformer-CTC: Small (13M), Medium
  (30M), Large (121M) and XLarge (635M). ESPnet has recipes and models of its own.

## Compute and data

- **Training data:** paper: LibriSpeech 970 hours of labeled speech, and an additional text corpus
  of 800M words for the language model; 80-channel filterbanks computed from a 25 ms window with 10
  ms stride; SpecAugment with frequency mask parameter `F = 27` and ten time masks with maximum
  ratio `p_S = 0.05` (§3.1). NeMo's small model is trained on several thousand hours: LibriSpeech,
  Fisher, Switchboard, WSJ, National Speech Corpus, VCTK, VoxPopuli, Europarl-ASR, Multilingual
  LibriSpeech and Common Voice.
- **Training cost:** the paper does not report GPU hours or hardware. Training uses dropout 0.1 in
  every residual unit, variational noise, L2 weight 1e-6, Adam with `beta_1 = 0.9`, `beta_2 = 0.98`,
  `epsilon = 1e-9`, a Transformer learning-rate schedule with 10k warm-up steps and peak learning
  rate `0.05 / sqrt(d)` (§3.2), implemented in Lingvo.
- **Results:** paper Table 2, LibriSpeech test-clean / test-other WER (%), without LM and with a
  3-layer LSTM LM of width 4,096 (1k WPM, word-level dev perplexity 63.9, shallow fusion): Conformer
  (S) 10.3M: 2.7 / 6.3 without LM, 2.1 / 5.0 with LM; Conformer (M) 30.7M: 2.3 / 5.0, 2.0 / 4.3;
  Conformer (L) 118.8M: 2.1 / 4.3, 1.9 / 3.9. For comparison, the 139M Transformer transducer
  reports 2.4 / 5.6 without LM and 2.0 / 4.6 with LM, and ContextNet (L) 112.7M reports 2.1 / 4.6
  and 1.9 / 4.1. NVIDIA's model card for the small model reports 3.7 / 8.1 with greedy decoding, and
  2.2 / 5.2 with an N-gram language model and a Transformer that scores the candidates again.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Conformer Transducer (S/M/L) | 2020 | models of the paper: 16/16/17 layers, 144/256/512 dimensions, 4/4/8 heads, kernel 32, decoder with one LSTM layer; 10.3M/30.7M/118.8M parameters | [RNN Transducer](rnn-transducer.md) |
| Conformer-CTC (NeMo) | 2021 | linear CTC output instead of the transducer decoder, kernel 31; Small has 16 layers of 176 dimensions (the block), Medium and Large have one or two layers more than in the paper (18) | — |
| ESPnet Conformer | 2020 | Transformer decoder; recipes for speech recognition, translation, separation and synthesis | — |
| Efficient Conformer | 2021 | downsampling in three stages and grouped attention, whose cost falls with the size of the groups; 29 % faster than a Conformer-CTC with 13M parameters | — |
| Squeezeformer | 2022 | U-Net over time, attention or convolution each followed by one feed-forward module instead of the Macaron structure, fewer layer norms, depthwise subsampling | — |
| Branchformer | 2022 | self-attention and an MLP with convolutional gating in parallel branches, whose outputs are merged | — |
| Fast Conformer | 2023 | 8x depthwise separable subsampling, kernel 9, optional attention with limited context; encoder of Parakeet and Canary | [Fast Conformer](fast-conformer.md) |

## Lineage

- **Predecessors:** [Transformer](transformer.md); [Transformer-XL](transformer-xl.md) for the
  relative sinusoidal positions; Macaron-Net for the two half-step feed-forward modules;
  [RNN Transducer](rnn-transducer.md) for the decoder and the loss of the paper's models;
  Transformer Transducer and ContextNet as the models it is compared with.
- **Successors:** [Fast Conformer](fast-conformer.md), Efficient Conformer, Squeezeformer and
  Branchformer.

## Strengths and weaknesses

### Strengths

- Captures local and global dependencies in one block; the depthwise convolution module gives a
  large gain at the same parameter count (removing it raises the WER on LibriSpeech test-other from
  4.5 to 4.9 without a language model).
- Strong parameter efficiency: Conformer (L) beats larger Transformer transducers and ContextNet on
  LibriSpeech with 118.8M parameters (2.1 / 4.3 without LM, 1.9 / 3.9 with LM), and the small model
  with 10.3M beats ContextNet (S) with 10.8M (2.7 / 6.3 against 2.9 / 7.0).
- Relative sinusoidal positions generalize better to other input lengths; there are open
  implementations with weights and training recipes in NeMo and ESPnet.

### Weaknesses

- Self-attention is still quadratic in the subsampled frame count `T_out`; long recordings need
  chunking, local attention or efficiency changes such as FastConformer and Efficient Conformer.
- The best results need an external language model with three LSTM layers of width 4,096.
- Attention and convolution see later frames, so streaming needs another model with limited context
  and causal convolutions.
- The subsampling accounts for over 20 % of the time of a Large Conformer (Rekesh et al., 2023).

## SiNND

```sinnd
import std.nn

layer ConvSubsampling(features: [N, T, F]; dim: int) -> (y: [N, (T - 1) ÷ 4 + 1, dim]) {
    """
    Two convolutions with stride 2 over time and frequency keep every fourth frame; the channels
    and frequencies of a frame are projected to `dim`.
    """
    h = Unsqueeze(features, axis=1)
    h = ReLU(Conv(h, out=dim, kernel=3, stride=2, pad=1))
    h = ReLU(Conv(h, out=dim, kernel=3, stride=2, pad=1))
    y = Linear(Rearrange(h, [N, C, S, B], [N, S, (C, B)]), out=dim)
}

layer RelativeAttention(x: [N, T, D], positions: [P, D]; heads: int) -> (y: [N, T, D]) {
    """
    Self-attention with the relative positions of Transformer-XL (§2.1). The score of
    query `q` for key `k` at the distance `d` is `(q + u) k + (q + v) W r_d` with the learned
    vectors `u` and `v`; `positions` holds `r_d` for the distances `T - 1` to `1 - T`.
    """
    let W = D / heads
    param u: [heads, 1, W]
    param v: [heads, 1, W]
    q = Rearrange(Linear(x, out=D), [N, T, (heads, W)], [N, heads, T, W])
    k = Rearrange(Linear(x, out=D), [N, T, (heads, W)], [N, heads, W, T])
    values = Rearrange(Linear(x, out=D), [N, T, (heads, W)], [N, heads, T, W])
    r = Rearrange(Linear(positions, out=D, use_bias=false), [P, (heads, W)], [heads, W, P])
    scores = ((q .+ u) * k + RelativeShift((q .+ v) * r; cols=T)) / sqrt(W)
    y = Linear(Rearrange(Softmax(scores) * values, [N, heads, T, W], [N, T, (heads, W)]), out=D)
}

layer ConvolutionModule(x: [N, T, D]; kernel: int) -> (y: [N, T, D]) {
    """Convolution module (§2.2): a gated linear unit, a depthwise convolution over time and Swish."""
    (h, gate) = Split(Conv(x', out=2D, kernel=1), (D, D), axis=1)
    h = Conv(h .* Sigmoid(gate); out=D, kernel, pad=:same, groups=D)
    y = Conv(SiLU(BatchNorm(h)), out=D, kernel=1)'
}

layer ConformerBlock(x: [N, T, D], positions: [P, D]; heads: int, hidden: int, kernel: int)
    -> (y: [N, T, D]) {
    """
    Conformer block (§2.4, Eq. 1): attention and convolution between two feed-forward modules that
    count half.
    """
    h = x + 0.5 * MLP(LayerNorm(x); hidden, act=SiLU)
    h = h + RelativeAttention(LayerNorm(h), positions; heads)
    h = h + ConvolutionModule(LayerNorm(h); kernel)
    y = LayerNorm(h + 0.5 * MLP(LayerNorm(h); hidden, act=SiLU))
}

layer GreedyCTC(logits: [N, T, K]; blank: int) -> (text: [N, T]) {
    """
    The most probable token of every frame without repetitions and blanks. The places after the
    last token hold blanks.
    """
    path = ArgMax(logits, axis=2)
    before = Pad(path, pads=(0, 1, 0, 0), value=blank)[:, 0:T]
    kept = (path .!= blank) .& (path .!= before)
    # the n-th kept token goes to place n, all others to an extra place at the end
    place = Where(kept, CumSum(Where(kept, 1, 0), axis=1, exclusive=true), T)
    at = Stack(Expand(Unsqueeze(arange(N), axis=1), [N, T]), place, axis=2)
    blanks = Expand(arange(blank + 1, start=blank), [N, T + 1])
    text = ScatterND(blanks, at, Where(kept, path, blank))[:, 0:T]
}

model Conformer(features: [N, T, 80]; dim: int = 176, layers: int = 16, heads: int = 4,
                kernel: int = 31, tokens: int = 1024)
    -> (logits: [N, S, tokens + 1], text: [N, S]) {
    """
    Conformer-CTC Small of NVIDIA NeMo. `features` holds the normalized logarithmic mel spectrum,
    one frame every 10 ms; `logits` scores the word pieces and the blank (the last class) every
    40 ms and `text` is the best (greedy) CTC path.
    """
    let S = (T - 1) ÷ 4 + 1
    h = ConvSubsampling(features; dim) * sqrt(dim)
    positions = SinusoidalPositions(arange(-S, start=S - 1, step=-1.0); dim)
    for i in 0:layers {
        h = ConformerBlock(h, positions; heads, hidden=4dim, kernel)
    }
    logits = Linear(h, out=tokens + 1)
    text = GreedyCTC(logits; blank=tokens)
}
```

- **Fidelity:** faithful to NVIDIA's `stt_en_conformer_ctc_small`. Left out: the mel spectrum (80
  channels, Hann windows of 25 ms every 10 ms, pre-emphasis 0.97, logarithm, each channel normalized
  over the recording), the mask for recordings of different lengths, the language models and the
  training. The paper's decoder is not public.
- **Decoding:** greedy, as for the first results of the model card; `text` holds numbers of word
  pieces.
- **Checked:** with the released weights the scores of LibriSpeech recordings differ by at most
  1.3e-4 (range -54 to 28) from a transcription of NeMo 1.21, with the same tokens. The greedy text
  of 73 recordings of one speaker has a word error rate of 5.7 %.
- **Parameters:** 13,154,033, as in the released file: subsampling 900,416, 16 blocks of 754,512,
  output 181,425.
- **Std ops:** `Unsqueeze`, `ReLU`, `Conv`, `Linear`, `Rearrange`, `RelativeShift`, `sqrt`,
  `Softmax`, `Split`, `Sigmoid`, `SiLU`, `BatchNorm`, `MLP`, `LayerNorm`, `ArgMax`, `Pad`, `Where`,
  `CumSum`, `Stack`, `Expand`, `arange`, `ScatterND`, `SinusoidalPositions`.
- **Local layers:** `ConvSubsampling`, `RelativeAttention`, `ConvolutionModule`, `ConformerBlock`
  and `GreedyCTC`.
- **ONNX:** exports with `sinnd-onnx`, 1,163 nodes.

## References

- **Paper:** Anmol Gulati, James Qin, Chung-Cheng Chiu, Niki Parmar, Yu Zhang et al., "Conformer:
  Convolution-augmented Transformer for Speech Recognition", Interspeech 2020.
  <https://arxiv.org/abs/2005.08100>
- **Code:** none by the authors, who used Lingvo, <https://github.com/tensorflow/lingvo>.
- **Reference implementation:** NVIDIA NeMo, <https://github.com/NVIDIA/NeMo>; weights
  <https://huggingface.co/nvidia/stt_en_conformer_ctc_small>
- **Further reading:** Yiping Lu et al., "Understanding and Improving Transformer From a
  Multi-Particle Dynamic System Point of View" (Macaron-Net), 2019.
  <https://arxiv.org/abs/1906.02762>; Pengcheng Guo et al., "Recent Developments on ESPnet Toolkit
  Boosted by Conformer", 2020. <https://arxiv.org/abs/2010.13956>; Maxime Burchi, Valentin Vielzeuf,
  "Efficient conformer: Progressive downsampling and grouped attention for automatic speech
  recognition", ASRU 2021. <https://arxiv.org/abs/2109.01163>; Sehoon Kim et al., "Squeezeformer: An
  Efficient Transformer for Automatic Speech Recognition", NeurIPS 2022.
  <https://arxiv.org/abs/2206.00888>; Yifan Peng et al., "Branchformer: Parallel MLP-Attention
  Architectures to Capture Local and Global Context for Speech Recognition and Understanding", ICML
  2022. <https://arxiv.org/abs/2207.02971>; Dima Rekesh et al., "Fast Conformer with Linearly
  Scalable Attention for Efficient Speech Recognition", ASRU 2023.
  <https://arxiv.org/abs/2305.05084>
