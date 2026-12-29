---
name: wav2vec 2.0
aliases: [Wav2Vec2]
authors: [Alexei Baevski, Henry Zhou, Abdelrahman Mohamed, Michael Auli]
organization: [Facebook AI]
published: 2020-06-20
venue: NeurIPS 2020
field: speech
fields: [audio, sequence]
tags: [cnn, transformer, self-supervised, contrastive, product-quantization, gumbel-softmax, masking, ctc, speech-recognition, raw-waveform]
parameters:
  Base (fine-tuned with CTC): 94.4M
  Base (pre-training): 95.0M
  Large (fine-tuned with CTC): 315.5M
compute:
  Base (fine-tuned with CTC): 6.9 GMACs @ 1 s of audio
license: MIT (fairseq code), Apache 2.0 (released weights)
sinnd: faithful
---

# wav2vec 2.0

wav2vec 2.0 learns speech representations from raw audio without labels: a convolutional feature
encoder turns the waveform into one vector every 20 ms, spans of these frames are masked, and a
Transformer context network solves a contrastive task over quantized latent targets learned jointly
with a Gumbel softmax. Fine-tuned with CTC on ten minutes of labeled speech after pre-training on
53,200 hours of unlabeled audio, it reaches a WER of 4.8/8.2 on LibriSpeech test-clean and
test-other with a language model; with 960 labeled hours it reaches 1.8/3.3.

## Purpose and applications

Speech recognition required thousands of hours of transcribed speech, which do not exist for the
vast majority of the nearly 7,000 languages. Earlier self-supervised work (vq-wav2vec) learned
discrete audio units first and contextualized them in a second stage, and masked-prediction models
such as BERT operated on text or spectrogram reconstruction. wav2vec 2.0 learns the discrete units
and the contextual representations end to end from unlabeled waveforms (§1, §2). Infants learn
language by listening too, the paper argues, not only from labeled examples.

The paper evaluates it on LibriSpeech and the Libri-light low-resource subsets (960 h, 100 h, 10 h,
1 h and 10 min of labels), on Librispeech with the full 960 h of labels and on TIMIT phoneme
recognition (§4, §5). XLS-R extended it to 128 languages; [HuBERT](hubert.md), WavLM and data2vec
kept the network and changed the task of the pre-training, and [Fast Conformer](fast-conformer.md)
uses the method to pre-train its large encoders.

## Key innovations

- **Masked contrastive pre-training on latent speech frames** (§2, §3.1, §3.2): the feature encoder
  output is masked in latent space (spans of `M = 10` frames starting at a fraction `p = 0.065` of
  the time steps, which hides about 49 % of them, Appendix A), and the context network must identify
  the true quantized latent representation among 100 distractors sampled from other masked steps of
  the same utterance by the cosine similarity (Eq. 3, `κ = 0.1`). Only the targets are quantized,
  not the inputs of the Transformer: continuous inputs with quantized targets reach 7.97 % WER
  against 12.18 % with both quantized and 8.58 % with both continuous (Table 4).
- **Jointly learned product quantization with Gumbel softmax** (§2, §4.2): two codebooks (`G = 2`)
  of `V = 320` entries each (102.4k codewords) produce targets with a straight-through Gumbel
  softmax whose temperature is annealed from 2 to 0.5 for BASE and 0.1 for LARGE; a diversity loss
  (`α = 0.1`) maximizes the entropy of the codebook usage. The codebook entries have width
  `d/G = 128` for BASE and 384 for LARGE.
- **Transformer context network with convolutional relative positions** (§2): instead of absolute
  position embeddings, a grouped 1-D convolution of kernel 128 and 16 groups with weight
  normalization produces relative positions that are added to the projected features, as in
  vq-wav2vec's BERT and earlier work.
- **Fine-tuning with CTC on characters** (§3.3, §4.3): a randomly initialized linear layer over the
  Transformer output predicts characters and is trained with Connectionist Temporal Classification;
  the feature encoder stays frozen and the rest of the model is fine-tuned.

## Architecture

Reference variant: the released `facebook/wav2vec2-base-960h` checkpoint, the Wav2Vec2-BASE encoder
pre-trained on LibriSpeech 960 h and fine-tuned with CTC on the same 960 h. For `T` input samples at
16 kHz the feature encoder produces `T_out = (T - 400) ÷ 320 + 1` frames, one every 20 ms from 25 ms
of sound (49 for one second); the CTC head outputs 32 scores per frame.

| Stage | Operation | Output shape |
|---|---|---|
| Input | raw 16 kHz waveform, normalized to zero mean and unit variance | `[N, T]` |
| Feature encoder | 7 temporal convolutions, 512 channels, kernels (10, 3, 3, 3, 3, 2, 2), strides (5, 2, 2, 2, 2, 2, 2), no bias; group norm (512 groups) and GELU on the first layer, GELU on the others | `[N, 512, T_out]` |
| Feature projection | LayerNorm over 512 channels, Linear 512 -> 768 | `[N, T_out, 768]` |
| Positional embedding | grouped 1-D convolution (kernel 128, 16 groups, weight norm, pad 64 with SamePad crop), GELU, added to the input | `[N, T_out, 768]` |
| Encoder input norm | LayerNorm (eps 1e-5) | `[N, T_out, 768]` |
| Encoder x12 | post-norm Transformer layer: 12-head self-attention (head dim 64, scale `1 / sqrt(64)`), residual, LayerNorm; GELU feed-forward 768 -> 3,072 -> 768, residual, LayerNorm | `[N, T_out, 768]` |
| CTC head | Linear 768 -> 32 | `[N, T_out, 32]` |
| Greedy CTC decoding | most probable token per frame without repetitions and blanks | `[N, T_out]` |

The released checkpoint has 94,395,552 parameters: the feature encoder has 4,200,448 parameters, the
feature projection 395,008, the positional convolution 4,719,488 (weight `4,718,592` stored as
`weight_g [1, 1, 128]` and `weight_v [768, 48, 128]` plus 768 bias values), the encoder input
LayerNorm 1,536, each of the 12 encoder layers 7,087,872 (attention 4 x 590,592, feed-forward
4,722,432, two LayerNorms 3,072) and the CTC head 24,608. The LARGE configuration
(`facebook/wav2vec2-large-960h-lv60-self`) has 24 layers, width 1,024, a 4,096-wide feed-forward and
16 heads, with a layer-norm feature extractor (a LayerNorm on every convolution block), biases on
all convolutions and LayerNorm-first (pre-norm) encoder layers, and 315.5M parameters. The paper
gives BASE 8 heads; the released models have 12.

The pre-training adds a vector for hidden frames, a linear layer that scores the 2 x 320 entries of
the codebooks for each frame from its 512 features, the codebooks (128 values per entry), and two
projections to 256 dimensions, one for the output of the Transformer and one for the two chosen
entries. Both are compared by their cosine similarity. After the training the entry with the highest
score is taken; the Gumbel noise belongs to the training.

## Features

- **Input and output:** 16 kHz mono waveform with zero mean and unit variance, and scores for 32
  vocabulary tokens every 20 ms: blank/pad id 0, three special tokens (ids 1-3), word delimiter `|`
  (id 4), 26 uppercase letters and the apostrophe (ids 5-31).
- **Positions and length:** no learned position table and no fixed context limit; relative positions
  come from a 128-wide grouped convolution. Attention cost is quadratic in `T_out`, so long
  recordings are split into utterances (the paper uses 15.6 s crops for BASE and 20 s crops for
  LARGE pre-training).
- **Released variants:** `facebook/wav2vec2-base-960h` (BASE, 94.4M parameters, CTC fine-tune),
  `facebook/wav2vec2-large-960h` and `facebook/wav2vec2-large-960h-lv60-self` (LARGE, the latter
  with self-training), models without fine-tuning (`facebook/wav2vec2-base` has the quantizer too),
  and the multilingual XLSR-53 and XLS-R.

## Compute and data

- **Training data:** pre-training uses unlabeled audio: either LibriSpeech (LS-960, 960 h) or
  LibriVox (LV-60k, 53.2k h after preprocessing) (§4.1); fine-tuning uses LibriSpeech 960 h, the 100
  h train-clean-100 subset, Libri-light 10 h, 1 h and 10 min subsets, and TIMIT (5 h, 39 phonemes).
- **Training cost:** BASE pre-trains for 400k updates on 64 V100 GPUs for 1.6 days with batches of
  1.6 h of audio; LARGE pre-trains for 250k updates on 128 V100 GPUs over 2.3 days for LibriSpeech
  and 600k updates over 5.2 days for LibriVox with batches of 2.7 h (§4.2). Adam with warmup over
  the first 8 % of updates, peak learning rate 5e-4 (BASE) and 3e-4 (LARGE), then linear decay;
  fine-tuning on 960 h uses 320k updates, the first 10k of them for the output layer only (§4.3,
  Table 6).
- **Results:** Table 2 reports LibriSpeech test-clean/test-other WER with a Transformer language
  model: LARGE pre-trained on LV-60k and fine-tuned on 960 h reaches 1.8/3.3, LARGE on LS-960
  2.0/4.1, BASE on LS-960 2.1/4.8 and LARGE from scratch 2.1/4.6. With only 10 minutes of labeled
  data LARGE LV-60k reaches 4.8/8.2 (2.9/5.8 with 1 h, 2.3/5.0 with 100 h); without any language
  model the 10-minute result is 40.2/38.7 (Table 9). On TIMIT LARGE LS-960 reaches 7.4/8.3 dev/test
  PER without a language model (Table 3). Hugging Face's greedy CTC checkpoints have 3.4/8.6
  test-clean/other WER for `wav2vec2-base-960h` and 1.9/3.9 for `wav2vec2-large-960h-lv60-self`.
- **Compute:** BASE with the CTC head needs 6.9 GMACs for one second and 74.1 GMACs for ten seconds
  of audio (counted: matrix products and convolutions).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| wav2vec 2.0 LARGE | 2020 | 24 layers, width 1,024, feed-forward 4,096, 16 heads; the models pre-trained on LV-60k also normalize every convolution over the channels, give the convolutions biases and normalize before each branch (`large=true`) | — |
| LARGE LV-60k with self-training | 2020 | also trained on texts that a fine-tuned model wrote for unlabeled speech; WER 1.9/3.9 with greedy decoding | — |
| XLSR-53 / XLS-R | 2020 / 2021 | the same task on 56k hours in 53 languages, or 436k hours in 128 languages with 0.3B to 2B parameters | — |
| wav2vec 2.0 Conformer | 2022 | layers of the Conformer with relative or rotary positions instead of Transformer layers | [Conformer](conformer.md) |
| HuBERT | 2021 | predicts clusters of features, found with k-means, instead of the contrastive task | [HuBERT](hubert.md) |
| WavLM | 2021 | task of HuBERT with noise and other speakers in the input; attention with a gated relative position bias | — |
| data2vec | 2022 | predicts the contextual representations of a teacher network that sees the whole input; the same method for speech, images and text | — |

## Lineage

- **Predecessors:** wav2vec (Schneider et al., 2019) for the contrastive task on audio, vq-wav2vec
  (Baevski et al., 2019) for the quantization, [BERT](bert.md) for the masked prediction,
  [Transformer](transformer.md) for the context network.
- **Successors:** [HuBERT](hubert.md), WavLM, XLS-R and data2vec; encoders of
  [Fast Conformer](fast-conformer.md) pre-trained with its method.

## Strengths and weaknesses

### Strengths

- Needs very little labeled data: 4.8/8.2 WER on LibriSpeech test-clean/other after fine-tuning on
  10 minutes, and with 1 hour better than the best earlier result with 100 hours.
- Simple convolutional front end plus a standard Transformer encoder with convolutional relative
  positions; the architecture has no recurrent layers and the same recipe scales from BASE to LARGE
  and to 2B-parameter multilingual XLS-R models.
- Strong results across resource settings: 1.8/3.3 WER on LibriSpeech with 960 h and a language
  model, and a phoneme error rate of 8.3 % on TIMIT without one, 29 % lower than the best before.

### Weaknesses

- Self-supervised pre-training is expensive: 53,200 hours of unlabeled audio, 64 to 128 V100 GPUs
  and 1.6 to 5.2 days per model, and the quantizer needs a schedule for its temperature and an extra
  loss against unused entries.
- Attention over the whole recording grows with the square of its length (50 frames per second), and
  the model cannot stream.
- With few labels it depends on the language model: without one the 10-minute model has a WER of
  40.2/38.7. The paper expects better results with word pieces, since characters do not fit a
  language model over words.
- The best numbers need a beam search with a Transformer language model of 20 layers.

## SiNND

```sinnd
import std.nn

layer FeatureEncoder(waveform: [N, L]; channels: int, large: bool)
    -> (y: [N, (L - 400) ÷ 320 + 1, channels]) {
    """
    Seven convolutions over the waveform give one vector for 25 ms of sound every 20 ms. Only the
    first is normalized, over time; with `large`, each one is over its channels.
    """
    let kernels = (10, 3, 3, 3, 3, 2, 2)
    let strides = (5, 2, 2, 2, 2, 2, 2)
    h = Unsqueeze(waveform, axis=1)
    for i in 0:7 {
        h = Conv(h, out=channels, kernel=kernels[i], stride=strides[i], use_bias=large)
        if large {
            h = LayerNorm(h')'
        } else if i == 0 {
            h = GroupNorm(h, groups=channels)
        }
        h = GELU(h)
    }
    y = LayerNorm(h')
}

layer PositionalConvolution(x: [N, S, D]; kernel: int = 128, groups: int = 16) -> (y: [N, S, D]) {
    """Relative positions: a grouped convolution with weight normalization along the kernel."""
    param g: [1, 1, kernel]
    param v: [D, D / groups, kernel]
    param bias: [D]
    weight = g .* v ./ sqrt(Sum(v .* v, axes=(0, 1), keepdims=true))
    y = GELU(Convolve(x', weight, bias; pad=(kernel ÷ 2, (kernel - 1) ÷ 2), groups))'
}

layer EncoderLayer(x: [N, S, D]; heads: int, hidden: int, norm_first: bool) -> (y: [N, S, D]) {
    """Transformer layer, normalized after each residual or before each branch."""
    if norm_first {
        h = x + MultiHeadAttention(LayerNorm(x); heads)
        y = h + MLP(LayerNorm(h); hidden)
    } else {
        h = LayerNorm(x + MultiHeadAttention(x; heads))
        y = LayerNorm(h + MLP(h; hidden))
    }
}

layer ContextNetwork(x: [N, S, D]; layers: int, heads: int, hidden: int, norm_first: bool)
    -> (y: [N, S, D]) {
    """Transformer over all frames after adding the relative positions."""
    y = x + PositionalConvolution(x)
    if !norm_first {
        y = LayerNorm(y)
    }
    for i in 0:layers {
        y = EncoderLayer(y; heads, hidden, norm_first)
    }
    if norm_first {
        y = LayerNorm(y)
    }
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

model Wav2Vec2(waveform: [N, L]; dim: int = 768, layers: int = 12, heads: int = 12,
               hidden: int = 3072, large: bool = false, classes: int = 32)
    -> (logits: [N, S, classes], text: [N, S]) {
    """
    wav2vec 2.0 Base, fine-tuned for speech recognition. `waveform` is sound at 16 kHz with zero
    mean and unit variance; `logits` scores 32 characters and special tokens every 20 ms, class 0
    is the blank, and `text` is the best (greedy) CTC path. `large` selects the norms of the Large
    models that were pre-trained on LibriVox.
    """
    let S = (L - 400) ÷ 320 + 1
    features = FeatureEncoder(waveform; channels=512, large)
    x = Linear(features, out=dim)
    c = ContextNetwork(x; layers, heads, hidden, norm_first=large)
    logits = Linear(c, out=classes)
    text = GreedyCTC(logits; blank=0)
}

model Wav2Vec2Pretraining(waveform: [N, L], @dtype(:bool) masked: [N, (L - 400) ÷ 320 + 1];
                          dim: int = 768, layers: int = 12, heads: int = 12, hidden: int = 3072,
                          large: bool = false, codebooks: int = 2, entries: int = 320,
                          code_dim: int = 256, temperature: float = 0.1)
    -> (codes: [N, S, codebooks], scores: [N, S, S]) {
    """
    The same network with the contrastive task of the pre-training (§3.2). The frames of `masked`
    are hidden from the Transformer. `codes` holds the entry of each codebook that is chosen for a
    frame. `scores[:, t, s]` compares the output at frame `t` with the quantized features of frame
    `s`: the loss is the cross entropy of `s = t` against 100 other masked frames.
    """
    let S = (L - 400) ÷ 320 + 1
    features = FeatureEncoder(waveform; channels=512, large)
    param mask_embedding: [dim]
    x = Where(Unsqueeze(masked, axis=2), mask_embedding, Linear(features, out=dim))
    c = ContextNetwork(x; layers, heads, hidden, norm_first=large)
    group "Product quantization" {
        param codebook: [codebooks, entries, code_dim / codebooks]
        choice = Linear(features, out=codebooks * entries)
        codes = ArgMax(Rearrange(choice, [N, S, (codebooks, V)], [N, S, codebooks, V]), axis=3)
        parts = for g in 0:codebooks {
            yield Gather(codebook[g], codes[..., g], axis=0)
        }
        q = Concat(parts..., axis=2)
    }
    c = L2Normalize(Linear(c, out=code_dim))
    q = L2Normalize(Linear(q, out=code_dim))
    scores = c * q' / temperature
}
```

- **Fidelity:** faithful to `facebook/wav2vec2-base-960h` (`Wav2Vec2`) and to
  `facebook/wav2vec2-base` (`Wav2Vec2Pretraining`). Left out: the choice of the hidden frames and of
  the 100 other frames, the Gumbel noise, both losses and the masks for recordings of different
  lengths.
- **Input:** `wav2vec2-base-960h` expects a waveform with zero mean and unit variance in
  Transformers; according to §4.2 the models for LibriSpeech were trained without this step.
- **Decoding:** greedy; the results of the paper use beam search with a language model.
- **Checked:** with the released weights the character scores of LibriSpeech recordings differ by at
  most 3e-3 (range -39 to 19) from Transformers, with the same characters. The greedy text of 73
  recordings of one speaker has a word error rate of 5.3 %. In the pre-training model the chosen
  entries are the same and the scores differ by at most 1.2e-4 (range -4.8 to 9.7); with half of the
  frames hidden, the true one scores highest among 101 for 52 % of them.
- **Parameters:** 94,395,552 and 95,044,608, as in the released files.
- **Std ops:** `Unsqueeze`, `Conv`, `LayerNorm`, `GroupNorm`, `GELU`, `sqrt`, `Sum`, `Convolve`,
  `MultiHeadAttention`, `MLP`, `ArgMax`, `Pad`, `Where`, `CumSum`, `Stack`, `Expand`, `arange`,
  `ScatterND`, `Linear`, `Rearrange`, `Gather`, `Concat`, `L2Normalize`.
- **Local layers:** `FeatureEncoder`, `PositionalConvolution`, `EncoderLayer`, `ContextNetwork` and
  `GreedyCTC`.
- **ONNX:** both models export with `sinnd-onnx`, `Wav2Vec2` with 322 nodes and
  `Wav2Vec2Pretraining` with 300.

## References

- **Paper:** Alexei Baevski, Henry Zhou, Abdelrahman Mohamed, Michael Auli, "wav2vec 2.0: A
  Framework for Self-Supervised Learning of Speech Representations", NeurIPS 2020.
  <https://arxiv.org/abs/2006.11477>
- **Code:** <https://github.com/facebookresearch/fairseq/tree/v0.12.2/examples/wav2vec>
- **Reference implementation:** `Wav2Vec2ForCTC` and `Wav2Vec2ForPreTraining` of Hugging Face
  Transformers,
  <https://github.com/huggingface/transformers/tree/main/src/transformers/models/wav2vec2>; weights
  <https://huggingface.co/facebook/wav2vec2-base-960h> and
  <https://huggingface.co/facebook/wav2vec2-base>
- **Further reading:** Steffen Schneider et al., "wav2vec: Unsupervised Pre-training for Speech
  Recognition", 2019. <https://arxiv.org/abs/1904.05862>; Alexei Baevski, Steffen Schneider, Michael
  Auli, "vq-wav2vec: Self-Supervised Learning of Discrete Speech Representations", 2019.
  <https://arxiv.org/abs/1910.05453>; Arun Babu et al., "XLS-R: Self-supervised Cross-lingual Speech
  Representation Learning at Scale", 2021. <https://arxiv.org/abs/2111.09296>; Alexei Baevski et
  al., "data2vec: A General Framework for Self-supervised Learning in Speech, Vision and Language",
  2022. <https://arxiv.org/abs/2202.03555>
