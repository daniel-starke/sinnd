---
name: Fast Conformer
aliases: [FastConformer, FC]
authors: [Dima Rekesh, Nithin Rao Koluguri, Samuel Kriman, Somshubra Majumdar, Vahid Noroozi, et al.]
organization: [NVIDIA, University of California, Los Angeles]
published: 2023-05-08
venue: ASRU 2023
field: speech
fields: [audio, sequence]
tags: [transformer, cnn, conformer, depthwise-separable, subsampling, relative-position, local-attention, ctc, transducer, speech-recognition, speech-translation]
parameters:
  Fast Conformer-L (encoder with CTC): 115M
  Parakeet-CTC 0.6B (XL): 608.8M
  Parakeet-CTC 1.1B (XXL): 1.06B
compute:
  Conformer-L (encoder with CTC): 149.2 GMACs @ 30 s of audio
  Fast Conformer-L (encoder with CTC): 51.5 GMACs @ 30 s of audio
license: Apache 2.0 (NeMo code), CC BY 4.0 (Parakeet weights)
sinnd: faithful
---

# Fast Conformer

Fast Conformer is a Conformer encoder redesigned for efficient speech recognition: three
convolutions with stride 2, two of them depthwise separable, turn 10 ms frames into 80 ms frames at
the start of the encoder, and the depthwise convolution inside every block shrinks from kernel 31 to
kernel 9. These changes cut encoder compute by 2.9x and raise inference speed by 2.8x over a
Conformer of the same accuracy (48.7 instead of 143.2 GMACs), and an optional attention with limited
context, introduced after the training, allows 11 hours of audio in one pass. It is the encoder of
NVIDIA's Parakeet and Canary speech models.

## Purpose and applications

Conformer encoders became the dominant end-to-end architecture for speech, but the cost of their
attention grows with the square of the length, and the subsampling alone takes over 20 % of the time
of a Large Conformer (§2.1). Fast Conformer targets that cost directly: more downsampling at the
start of the encoder, cheaper depthwise-separable convolutions instead of full 3x3 convolutions,
fewer subsampling channels and a smaller depthwise kernel in every block. The smaller frame rate
also reduces the number of calls of the autoregressive transducer decoder (§1).

The paper studies Fast Conformer on LibriSpeech, Multicultural LibriSpeech, Common Voice and WSJ for
ASR, on MUST-C for En-De speech translation and on SLURP for spoken language understanding (§3). It
scales the encoder to 1.1B parameters without changing the block (§4), and replaces global attention
with the local attention of Longformer plus a global token to transcribe very long recordings in one
pass (§2.2, §3.4). The released models recognize English (Parakeet) and 25 European languages
(Parakeet-TDT v3, Canary-1B v2) and translate between English and the others (Canary).

## Key innovations

- **8x depthwise-separable subsampling front end** (§2.1): three stride-2 3x3 convolutions reduce
  time by 8 and the 80 mel bins to 10: the first is a full 1-to-256 convolution, the next two are a
  depthwise convolution (256 groups) followed by a 1x1 pointwise convolution. The 256 x 10
  channel-frequency map is flattened to 2,560 values and projected to the model dimension. Half the
  frames of a Conformer cut the compute of every attention layer by 4x. Table 2 adds the changes one
  by one (8x stride, depthwise convolution, 256 instead of 512 channels, kernel 9): the encoder gets
  faster from 169 to 467 samples per second.
- **Kernel 9** (§2.1): the Conformer block stays unchanged except for the kernel of its depthwise
  convolution, which shrinks from 31 to 9. This raises the speed from 397 to 467 samples per second,
  and the WER falls from 5.09 to 4.99 (Table 2).
- **Limited-context attention with a global token** (§2.2, §3.4): after the training with full
  context, the attention is replaced by a window of 128 steps on each side (about 10 seconds),
  computed in overlapping chunks as in Longformer, plus one global token that attends to all tokens
  and that all tokens attend to; 10k steps of fine-tuning follow. On TED-LIUM v3 and Earnings-21 the
  WER is 7.5 and 11.85, against 9.18 and 18.26 of a Conformer on chunks of 20 seconds (Table 8). One
  A100 can process 675 minutes at once with limited context, against 25 with full context and 15
  with a Conformer (Table 3). §2.2 gives the global token its own query, key and value projections,
  §3.4 shares them.

## Architecture

Reference variant: the released NVIDIA NeMo `nvidia/parakeet-ctc-0.6b` checkpoint (Fast Conformer-XL
with a CTC head), 24 blocks of width `D = 1024`, 8 attention heads of width 128, feed-forward hidden
size 4,096, depthwise convolution kernel 9, 256 subsampling channels, 80 input mel bins and 1,025
output classes (1,024 SentencePiece unigram tokens plus the blank). The model has 608,799,745
parameters; the paper's Fast Conformer-L has 17 blocks of width 512 (encoder with 115M parameters
for CTC, 109M for RNNT), XL and XXL have 24 and 42 blocks of width 1,024 (Table 9). For `T` input
frames the subsampling gives `T_out = (T - 1) ÷ 8 + 1` output frames (80 ms per frame instead of
Conformer's 40 ms).

| Stage | Operation | Output shape |
|---|---|---|
| Input | 80-channel log-mel frames, 16 kHz, 25 ms window, 10 ms hop | `[N, T, 80]` |
| Subsampling 1 | Conv2d 3x3, stride 2, pad 1, 1 -> 256 channels, ReLU | `[N, 256, (T - 1) ÷ 2 + 1, 40]` |
| Subsampling 2 | Depthwise conv2d 3x3, stride 2, pad 1, 256 groups, then pointwise conv2d 1x1, ReLU | `[N, 256, (T - 1) ÷ 4 + 1, 20]` |
| Subsampling 3 | Depthwise conv2d 3x3, stride 2, pad 1, 256 groups, then pointwise conv2d 1x1, ReLU | `[N, 256, T_out, 10]` |
| Input projection | Rearrange to `[N, T_out, 2560]`, Linear 2,560 -> 1,024, scale by `sqrt(1024)` | `[N, T_out, 1024]` |
| Position encoding | interleaved sinusoidal relative table from `T_out - 1` to `-(T_out - 1)`, not added to the input | `[1, 2 T_out - 1, 1024]` |
| Fast Conformer block x24 | pre-norm half-step FFN, relative self-attention, convolution module, pre-norm half-step FFN, final LayerNorm | `[N, T_out, 1024]` |
| Output head | Linear 1,024 -> 1,025 | `[N, T_out, 1025]` |
| Greedy CTC decoding | most probable token per frame without repetitions and blanks | `[N, T_out]` |

The subsampling follows NeMo's `dw_striding` front end: the first 3x3 convolution maps the single
mel channel to 256 channels and applies ReLU, each of the next two stages applies a depthwise 3x3
convolution with stride 2 and padding 1 (256 groups), a 1x1 pointwise convolution to 256 channels
and ReLU, and the resulting `[N, 256, T_out, 10]` map is transposed, flattened in channel-major
order to `[N, T_out, 2560]` and linearly projected to 1,024. Like Conformer, the encoder scales the
projected input by `sqrt(1,024)` and builds Transformer-XL relative sinusoidal positions from
`T_out - 1` down to `-(T_out - 1)` with no additive position embedding; the relative position table
passes through a bias-free linear projection and the attention uses learned vectors `u` and `v` per
head. The content and position scores are summed, scaled by `1 / sqrt(128)`, softmaxed over keys,
multiplied by the values and projected back.

Each block is the Conformer Macaron sandwich: pre-norm half-step feed-forward
(`Linear 1024 -> 4096`, SiLU, dropout, `Linear 4096 -> 1024`, weight 0.5), pre-norm relative
multi-head self-attention, pre-norm convolution module (pointwise `1024 -> 2048` with GLU, depthwise
convolution of kernel 9 and padding 4 with 1,024 groups, BatchNorm, SiLU, pointwise `1024 -> 1024`)
and a second pre-norm half-step feed-forward, and a final LayerNorm. LayerNorm and BatchNorm use
epsilon 1e-5. The checkpoint has 608,799,745 trainable parameters: 2,761,728 in the subsampling, 24
x 25,207,808 in the blocks and 1,050,625 in the CTC head; the running means and variances of the 24
BatchNorm layers are not counted.

## Features

- **Input and output:** 80-channel log-mel filterbanks at 16 kHz (25 ms Hann window, 10 ms hop,
  `n_fft = 512`) and frame-level logits over 1,024 word pieces plus the CTC blank, at one eighth of
  the input frame rate (80 ms frames).
- **Positions and length:** Transformer-XL relative sinusoidal encoding with no learned position
  table or fixed context limit; the block is the same at any utterance length. NVIDIA states up to
  24 minutes with full attention and up to 3 hours with local attention for Parakeet-TDT 0.6B v3 on
  an A100 with 80 GB.
- **Released variants:** Parakeet with CTC, RNNT or TDT decoder (0.6B and 1.1B, CC BY 4.0) and
  Canary with a Transformer decoder (Canary-1B under CC BY-NC 4.0, Canary-1B v2 and flash under CC
  BY 4.0).

## Compute and data

- **Training data:** the paper trains on LibriSpeech (960 hours) and on a 25K-hour English ASR set
  composed from LibriSpeech, Mozilla Common Voice, National Singapore Corpus and other public
  datasets; on LibriSpeech it uses 128 word pieces for CTC and 1,024 for RNNT (§3.1). XL and XXL are
  also trained with 40K more hours of internal data (§4.1). The released Parakeet-CTC-0.6B
  checkpoint uses 64K hours of English speech: 40K private hours plus 24K public hours (LibriSpeech
  960, Fisher, Switchboard-1, WSJ-0/1, National Speech Corpus, VCTK, VoxPopuli, Europarl-ASR, MLS
  English 2K, Common Voice v7.0 and People's Speech 12K).
- **Training cost:** 32 GPUs with a global batch of 2,048 and 15k warm-up steps; 80k steps (RNNT)
  and 380k steps (CTC) on LibriSpeech, 300k and 1M steps on the 25K hours. XL and XXL start from an
  encoder pre-trained as in [wav2vec 2.0](wav2vec-2.md) and train for 70k and 100k steps (§4).
- **Results:** the paper's Fast Conformer-L CTC encoder needs 51.5 GMACs and reaches 5.64%
  LibriSpeech test-other WER (Conformer: 149.2 GMACs, 5.74%); the RNNT encoder reaches 4.99% at 48.7
  GMACs against 5.19% at 143.2 GMACs (Table 4), and runs at 467 samples/s against 169 (Table 2). On
  the 25K-hour English set the Fast Conformer-L RNNT model reports 3.79/8.18/5.76/1.42 WER on LS
  test-other, MCV 8, MLS and WSJ-92, and the CTC model 4.19/9.00/6.42/1.59 (Table 5). The released
  Parakeet-CTC-0.6B checkpoint reports greedy WER 1.87% and 3.76% on LibriSpeech
  test-clean/test-other, 16.30% on AMI, 14.14% on Earnings-22, 10.35% on GigaSpeech, 4.11% on SPGI
  Speech, 3.78% on TED-LIUM-v3, 7.00% on Vox Populi and 10.57% on Common Voice 9.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Fast Conformer-L | 2023 | 17 blocks of width 512 with 8 heads; encoder with 115M (CTC) or 109M (RNNT) parameters | — |
| Fast Conformer-XL / XXL | 2023 | 24 or 42 blocks of width 1,024; 600M and 1.1B parameters with an RNNT decoder of two layers | — |
| Limited context | 2023 | attention to 128 frames on each side, optionally one global token, after the training with full context; `context=128` of the block has the window without the token | — |
| Parakeet-CTC 0.6B / 1.1B | 2024 | XL (the block) and XXL with a linear CTC output | — |
| Parakeet-RNNT / TDT | 2024 | transducer decoder; TDT also predicts for how many frames a token lasts; 0.6B TDT v3 recognizes 25 European languages | [RNN Transducer](rnn-transducer.md) |
| Canary-1B / 1B v2 / 1B flash | 2024 | Transformer decoder for recognition and translation with tokens for language and task; 4 languages with 24 encoder and 24 decoder layers, v2 has 25 languages with 32 and 8 layers (978M), flash has 883M parameters | — |

## Lineage

- **Predecessors:** [Conformer](conformer.md) for the block and the relative attention;
  [Longformer](longformer.md) for the local attention with a global token; Efficient Conformer and
  Squeezeformer, which reduce the frames inside the encoder instead of at its start;
  [Xception](xception.md) for depthwise separable convolutions.
- **Successors:** Parakeet (CTC, RNNT and TDT) and Canary (recognition and translation) of NVIDIA.

## Strengths and weaknesses

### Strengths

- 2.8x faster encoder inference and 2.9x fewer multiply-add operations than a Conformer of similar
  WER, because 8x subsampling cuts the attention cost of every block by 4x and depthwise-separable
  convolutions reduce the front-end cost.
- Keeps the Conformer block unchanged, and the encoder scales to 1.1B parameters without changes to
  it.
- Limited-context attention with a global token improves the accuracy on long recordings and allows
  675 minutes of audio at once on one A100.
- Many released models with open code, for recognition and translation.

### Weaknesses

- CTC needs more frames than tokens, so with 80 ms frames characters are no longer possible as
  tokens; Fast Conformer-CTC uses 128 to 1,024 word pieces (§2.1).
- The attention of the released model still grows with the square of the length; the results on long
  recordings need the fine-tuning with limited context.
- With a slow autoregressive Transformer decoder the faster encoder matters less: only 1.1x faster
  on SLURP (Table 7).

## SiNND

```sinnd
import std.nn

layer ConvSubsampling(features: [N, T, F]; dim: int, channels: int)
    -> (y: [N, (T - 1) ÷ 8 + 1, dim]) {
    """
    Subsampling (§2.1): three convolutions with stride 2 over time and frequency keep every eighth
    frame, the last two are depthwise separable. The channels and frequencies of a frame are
    projected to `dim`.
    """
    h = ReLU(Conv(Unsqueeze(features, axis=1), out=channels, kernel=3, stride=2, pad=1))
    for i in 0:2 {
        h = Conv(h, out=channels, kernel=3, stride=2, pad=1, groups=channels)
        h = ReLU(Conv(h, out=channels, kernel=1))
    }
    y = Linear(Rearrange(h, [N, C, S, B], [N, S, (C, B)]), out=dim)
}

layer RelativeAttention(x: [N, T, D], positions: [P, D]; heads: int, context: int) -> (y: [N, T, D]) {
    """
    Self-attention with the relative positions of Transformer-XL (§2.2). The score of
    query `q` for key `k` at the distance `d` is `(q + u) k + (q + v) W r_d` with the learned
    vectors `u` and `v`; `positions` holds `r_d` for the distances `T - 1` to `1 - T`.
    With `context`, a frame only attends to the frames up to that distance.
    """
    let W = D / heads
    param u: [heads, 1, W]
    param v: [heads, 1, W]
    q = Rearrange(Linear(x, out=D), [N, T, (heads, W)], [N, heads, T, W])
    k = Rearrange(Linear(x, out=D), [N, T, (heads, W)], [N, heads, W, T])
    values = Rearrange(Linear(x, out=D), [N, T, (heads, W)], [N, heads, T, W])
    r = Rearrange(Linear(positions, out=D, use_bias=false), [P, (heads, W)], [heads, W, P])
    scores = ((q .+ u) * k + RelativeShift((q .+ v) * r; cols=T)) / sqrt(W)
    if !isnothing(context) {
        distance = Unsqueeze(arange(T), axis=1) .- Unsqueeze(arange(T), axis=0)
        scores = Where(abs(distance) .> context, -inf, scores)
    }
    y = Linear(Rearrange(Softmax(scores) * values, [N, heads, T, W], [N, T, (heads, W)]), out=D)
}

layer ConvolutionModule(x: [N, T, D]; kernel: int) -> (y: [N, T, D]) {
    """Convolution module: a gated linear unit, a depthwise convolution over time and Swish."""
    (h, gate) = Split(Conv(x', out=2D, kernel=1), (D, D), axis=1)
    h = Conv(h .* Sigmoid(gate); out=D, kernel, pad=:same, groups=D)
    y = Conv(SiLU(BatchNorm(h)), out=D, kernel=1)'
}

layer ConformerBlock(x: [N, T, D], positions: [P, D]; heads: int, hidden: int, kernel: int,
                     context: int)
    -> (y: [N, T, D]) {
    """
    Block of the Conformer: attention and convolution between two feed-forward modules that count
    half.
    """
    h = x + 0.5 * MLP(LayerNorm(x); hidden, act=SiLU)
    h = h + RelativeAttention(LayerNorm(h), positions; heads, context)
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

model FastConformer(features: [N, T, 80]; dim: int = 1024, layers: int = 24, heads: int = 8,
                    kernel: int = 9, channels: int = 256, tokens: int = 1024,
                    context: int = nothing)
    -> (logits: [N, S, tokens + 1], text: [N, S]) {
    """
    Parakeet-CTC 0.6B, a Fast Conformer XL. `features` holds the normalized logarithmic mel
    spectrum, one frame every 10 ms; `logits` scores the word pieces and the blank (the last class)
    every 80 ms and `text` is the best (greedy) CTC path. `context=128` limits the attention to
    about 10 s on each side.
    """
    let S = (T - 1) ÷ 8 + 1
    h = ConvSubsampling(features; dim, channels) * sqrt(dim)
    positions = SinusoidalPositions(arange(-S, start=S - 1, step=-1.0); dim)
    for i in 0:layers {
        h = ConformerBlock(h, positions; heads, hidden=4dim, kernel, context)
    }
    logits = Linear(h, out=tokens + 1)
    text = GreedyCTC(logits; blank=tokens)
}
```

- **Fidelity:** faithful to NVIDIA's `parakeet-ctc-0.6b`. Left out: the mel spectrum (as for
  [Conformer](conformer.md)), the mask for recordings of different lengths, the global token and the
  training.
- **Limited context:** `context` masks the scores of frames that are too far away. NeMo computes the
  same attention in chunks, without the scores outside the window. The released weights are not
  fine-tuned for it.
- **Decoding:** greedy, as for the results of the model card; `text` holds numbers of word pieces.
- **Checked:** with the released weights the scores of LibriSpeech recordings differ by at most
  2.1e-4 (range -8 to 164) from Transformers, with the same tokens; with `context=20` by 1.4e-4 from
  Transformers with a mask for the frames outside the window. The greedy text of 73 recordings of
  one speaker has a word error rate of 2.7 %.
- **Parameters:** 608,799,745, as in the released file: subsampling 2,761,728, 24 blocks of
  25,207,808, output 1,050,625.
- **Std ops:** `ReLU`, `Conv`, `Unsqueeze`, `Linear`, `Rearrange`, `RelativeShift`, `sqrt`,
  `arange`, `Where`, `abs`, `Softmax`, `Split`, `Sigmoid`, `SiLU`, `BatchNorm`, `MLP`, `LayerNorm`,
  `ArgMax`, `Pad`, `CumSum`, `Stack`, `Expand`, `ScatterND`, `SinusoidalPositions`.
- **Local layers:** `ConvSubsampling`, `RelativeAttention`, `ConvolutionModule`, `ConformerBlock`
  and `GreedyCTC`.
- **ONNX:** exports with `sinnd-onnx`, 1,698 nodes. The weights exceed the 2 GiB of a protobuf file
  and need `--external-data`.

## References

- **Paper:** Dima Rekesh, Nithin Rao Koluguri, Samuel Kriman, Somshubra Majumdar, Vahid Noroozi et
  al., "Fast Conformer with Linearly Scalable Attention for Efficient Speech Recognition", ASRU
  2023. <https://arxiv.org/abs/2305.05084>
- **Code:** <https://github.com/NVIDIA/NeMo>
- **Reference implementation:** `ParakeetForCTC` of Hugging Face Transformers,
  <https://github.com/huggingface/transformers/tree/main/src/transformers/models/parakeet>; weights
  <https://huggingface.co/nvidia/parakeet-ctc-0.6b>
- **Further reading:** Anmol Gulati et al., "Conformer: Convolution-augmented Transformer for Speech
  Recognition", 2020. <https://arxiv.org/abs/2005.08100>; Iz Beltagy, Matthew E. Peters, Arman
  Cohan, "Longformer: The Long-Document Transformer", 2020. <https://arxiv.org/abs/2004.05150>;
  model cards <https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3> and
  <https://huggingface.co/nvidia/canary-1b-v2>
