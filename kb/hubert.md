---
name: HuBERT
aliases: [Hidden-Unit BERT]
authors: [Wei-Ning Hsu, Benjamin Bolte, Yao-Hung Hubert Tsai, Kushal Lakhotia, Ruslan Salakhutdinov, et al.]
organization: [Facebook AI]
published: 2021-06-14
venue: IEEE/ACM TASLP 2021
field: speech
fields: [audio, sequence]
tags: [cnn, transformer, self-supervised, masking, clustering, k-means, ctc, speech-recognition, raw-waveform]
parameters:
  Base (pre-training): 94.7M
  Large (fine-tuned with CTC): 315.5M
  X-Large: 964M
compute:
  Large (fine-tuned with CTC): 191.9 GMACs @ 10 s of audio
license: MIT (fairseq), Apache 2.0 (weights on Hugging Face)
sinnd: faithful
---

# HuBERT

HuBERT (Hidden-Unit BERT) learns speech representations from raw audio without labels by masked
prediction of offline clustered hidden units. A convolutional waveform encoder and a BERT-style
Transformer encoder take a masked sequence of continuous frames and predict the k-means cluster
assignment of the masked regions, with the targets refined iteratively from the model's own
intermediate layers. Its LARGE model matches or improves on [wav2vec 2.0](wav2vec-2.md) on
LibriSpeech for most amounts of labeled speech, and WavLM extends it to other speech tasks.

## Purpose and applications

Self-supervised speech pre-training faces three problems: each utterance contains several sound
units, there is no lexicon of those units, and their lengths are unknown (§I). Earlier discrete unit
models (vq-wav2vec, DiscreteBERT) learned units and contextual representations in separate stages or
predicted discrete tokens on the input side; contrastive models such as wav2vec 2.0 learned
quantized targets jointly but need a Gumbel-softmax quantizer, a diversity loss and a careful choice
of negative samples. HuBERT separates acoustic unit discovery from masked prediction: k-means on
MFCC or intermediate features supplies noisy offline labels, and a BERT-like prediction loss over
masked frames forces the encoder to model both acoustics and language (§II).

The paper evaluates the representations on LibriSpeech and the Libri-light low-resource subsets (10
min, 1 h, 10 h, 100 h and 960 h of labels) (§V). The network without fine-tuning is also used as a
feature extractor: the SUPERB benchmark compares such models on recognition, speaker, emotion and
other tasks (Chen et al., 2021), and ESPnet and SpeechBrain use HuBERT for spoken language
understanding (Rekesh et al., 2023).

## Key innovations

- **Masked prediction of offline clustered units** (§II-A, §II-B, Fig. 1): k-means clustering of
  MFCCs (100 clusters on 39-dimensional MFCCs for the first iteration) supplies targets `z_t ∈ [C]`,
  and the model predicts `p_f(c | X~, t)` for every frame from the masked input. The input stays
  continuous; only the targets are discrete, so no quantizer is trained.
- **Loss on masked frames only** (§II-B, Eq. 1-2): the cross-entropy loss is a weighted sum
  `α L_m + (1 - α) L_u` of masked and unmasked frame losses; with `α = 1` the model must infer
  masked targets from the unmasked context. This matters most while the clusters are poor: with 100
  clusters of MFCCs, a loss on all frames gives a WER of 29.57 instead of 17.86 on dev-other (Table
  V).
- **Iterative refinement of cluster assignments** (§II-D): after the first iteration, the next
  iteration's k-means teacher (500 clusters) is fitted on latent features from an intermediate
  Transformer layer of the previous model (layer 6 of the first-iteration BASE model). BASE trains
  two iterations; LARGE and X-LARGE can be seen as a third one, since their targets are clusters of
  layer 9 of the second BASE model.
- **Cluster ensembles** (§II-C): several k-means models with different numbers of clusters or parts
  of the features can give targets together, with one projection `A(k)` each and a sum of their
  losses. This helps (Table VI) but is not used in the released models.

## Architecture

Reference variant: the released `facebook/hubert-base-ls960` encoder, the BASE model pre-trained on
LibriSpeech 960 h in two iterations. For `T` input samples at 16 kHz the convolutional encoder
produces `T_out = (T - 400) ÷ 320 + 1` frames, one every 20 ms from 25 ms of sound. `HuBERTCTC` of
the block is the LARGE model `facebook/hubert-large-ls960-ft`.

| Stage | Operation | Output shape |
|---|---|---|
| Input | 16 kHz waveform (for LARGE with zero mean and unit variance) | `[N, T]` |
| Feature encoder | 7 temporal convolutions, 512 channels, kernels (10, 3, 3, 3, 3, 2, 2), strides (5, 2, 2, 2, 2, 2, 2), no bias; group norm (512 groups) and GELU on the first layer, GELU on the others | `[N, 512, T_out]` |
| Feature projection | LayerNorm over 512 channels, Linear 512 -> 768; a learned vector instead of the hidden frames | `[N, T_out, 768]` |
| Positional embedding | grouped 1-D convolution (kernel 128, 16 groups, weight norm, pad 64 with the last frame cropped, GELU) added to the input | `[N, T_out, 768]` |
| Encoder input norm | LayerNorm (eps 1e-5) | `[N, T_out, 768]` |
| Encoder x12 | post-norm Transformer layer: 12-head self-attention (head dim 64, scale `1 / sqrt(64)`), residual, LayerNorm; GELU feed-forward 768 -> 3,072 -> 768, residual, LayerNorm | `[N, T_out, 768]` |
| Scores of the clusters | Linear 768 -> 256, cosine similarity with 504 embeddings, divided by 0.1 | `[N, T_out, 504]` |
| Fine-tuned instead | Linear to 32 characters and special tokens, greedy CTC decoding | `[N, T_out, 32]`, `[N, T_out]` |

BASE has 94,697,600 parameters: the feature encoder 4,200,448, the feature projection 395,008, the
positional convolution 4,719,488, the encoder input LayerNorm 1,536, each of the 12 layers
7,087,872, the vector for hidden frames 768, the projection 196,864 and the embeddings 129,024. The
released model has 504 embeddings, 500 for the clusters and 4 for special symbols of fairseq's
dictionary. The paper gives BASE 8 heads; the released model has 12.

The network is that of wav2vec 2.0 (§II-E). The projection (256 dimensions for BASE, 768 for LARGE,
1,024 for X-LARGE) and the embeddings of the clusters belong to the pre-training; the fine-tuning
replaces them with a new output layer for CTC and freezes the convolutions.

The positional convolution uses weight normalization over all axes except the kernel axis, and the
padding `(64, 63)` keeps the number of frames. LARGE (24 layers, width 1,024, 16 heads, feed-forward
4,096) also normalizes every convolution of the feature encoder over the channels, gives the
convolutions biases, and normalizes before the attention and the feed-forward network instead of
after them (`large=true`).

## Features

- **Input and output:** 16 kHz mono waveform; one vector every 20 ms (768 values for BASE, 1,024 for
  LARGE, 1,280 for X-LARGE), or scores for 32 characters and special tokens after the fine-tuning.
- **Length:** no position table and no fixed limit; the cost of the attention grows with the square
  of the length.
- **Released models:** BASE pre-trained on LibriSpeech, LARGE and X-LARGE pre-trained on Libri-light
  and also fine-tuned on LibriSpeech, and a k-means model with 500 clusters of layer 9 of BASE,
  which turns speech into discrete units.

## Compute and data

- **Training data:** BASE pre-trains for two iterations on 960 h of LibriSpeech audio; iteration 1
  clusters 39-dimensional MFCC features (13 coefficients plus first and second derivatives) into 100
  clusters, iteration 2 clusters layer-6 features of the iteration-1 model into 500 clusters, with
  k-means on a 10% sample. LARGE and X-LARGE pre-train for one iteration on 60,000 h of Libri-light
  audio using layer-9 labels from the second-iteration BASE model.
- **Training cost:** BASE trains 250k + 400k steps on 32 GPUs with at most 87.5 s of audio per GPU
  (100k steps take about 9.5 h, 400k steps thus about 38 h); LARGE and X-LARGE train 400k steps on
  128 and 256 GPUs with batches of 56.25 and 22.5 s per GPU. Adam with `β = (0.9, 0.98)`, 8% linear
  warmup and peak learning rates `5e-4` / `1.5e-3` / `3e-3`; mask span `l = 10` frames and `p = 8%`
  starts.
- **Results:** Table II reports LibriSpeech test-clean/test-other WER with 10 min of labels: HuBERT
  BASE 9.7/15.3 with a 4-gram LM, HuBERT LARGE 4.7/7.6 and X-LARGE 4.6/6.8 with a Transformer LM;
  with 100 h of labels BASE 3.4/8.1, LARGE 2.1/3.9 and X-LARGE 1.9/3.5. Table III with all 960 h of
  labels: HuBERT LARGE 1.9/3.3 and X-LARGE 1.8/2.9. The LARGE model of the block has 1.9% on
  test-clean according to its model card.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| HuBERT LARGE | 2021 | 24 layers, width 1,024, 16 heads, other norms (`large=true`); one iteration on 60,000 h with the clusters of BASE | — |
| HuBERT X-LARGE | 2021 | 48 layers, width 1,280, feed-forward 5,120, 16 heads; 964M parameters | — |
| WavLM Base / Base+ / Large | 2021 | 20 % of the inputs are mixed with noise or another speaker, the targets are those of the clean speech; attention with a relative position bias (320 buckets up to an offset of 800) that a gate adapts to the content; Base+ and Large use 94,000 h of audio books, podcasts, videos and parliament speeches; 72.0 / 73.4 / 74.6 on SUPERB against 70.9 and 72.2 for HuBERT BASE and LARGE | — |
| data2vec | 2022 | predicts the contextual representations of a teacher network that sees the whole input; the same method for speech, images and text | — |

## Lineage

- **Predecessors:** [wav2vec 2.0](wav2vec-2.md) for the network and the masking; DiscreteBERT, which
  predicts and reads the units of vq-wav2vec; [BERT](bert.md) for the masked prediction; DeepCluster
  for targets from clusters.
- **Successors:** WavLM, whose features the codec of [Moshi](moshi.md) learns from, and data2vec.

## Strengths and weaknesses

### Strengths

- Learns useful speech representations from raw audio with a simple offline clustering teacher and
  no jointly trained quantizer or Gumbel softmax; LARGE has fewer word errors than wav2vec 2.0 LARGE
  with 10 min, 1 h (test-other) and 10 h of labels.
- Iterative refinement turns the model's own intermediate features into better cluster targets; even
  100 clusters of MFCCs are enough to start.
- Uses the network of wav2vec 2.0 unchanged, so its tools for fine-tuning work for both.

### Weaknesses

- Pre-training needs several offline k-means passes and large unlabeled sets (960 h for BASE, 60k h
  for LARGE and X-LARGE); the authors name a procedure with a single phase as future work.
- Attention over the whole recording grows with the square of its length (50 frames per second), and
  the model cannot stream.
- The best results need a beam search with a language model.
- BASE makes more word errors than wav2vec 2.0 BASE on test-clean with 10 min (9.7 against 9.1) and
  1 h (6.1 against 5.5) of labels, and methods that also train on their own transcriptions are
  better with 960 h (Tables II and III).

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

model HuBERT(waveform: [N, L], @dtype(:bool) masked: [N, (L - 400) ÷ 320 + 1]; dim: int = 768,
             layers: int = 12, heads: int = 12, hidden: int = 3072, large: bool = false,
             clusters: int = 504, code_dim: int = 256, temperature: float = 0.1)
    -> (c: [N, S, dim], logits: [N, S, clusters]) {
    """
    HuBERT Base with its pre-training task. `waveform` is sound at 16 kHz; the frames of `masked`
    (none to extract features) are hidden from the Transformer. `c` holds one vector every 20 ms,
    `logits` scores the clusters (hidden units) of each frame (Eq. 3).
    """
    let S = (L - 400) ÷ 320 + 1
    features = FeatureEncoder(waveform; channels=512, large)
    param mask_embedding: [dim]
    x = Where(Unsqueeze(masked, axis=2), mask_embedding, Linear(features, out=dim))
    c = ContextNetwork(x; layers, heads, hidden, norm_first=large)
    param cluster_embedding: [clusters, code_dim]
    logits = L2Normalize(Linear(c, out=code_dim)) * L2Normalize(cluster_embedding)' / temperature
}

model HuBERTCTC(waveform: [N, L]; dim: int = 1024, layers: int = 24, heads: int = 16,
                hidden: int = 4096, large: bool = true, classes: int = 32)
    -> (logits: [N, S, classes], text: [N, S]) {
    """
    HuBERT Large, fine-tuned for speech recognition. `waveform` has zero mean and unit variance;
    `logits` scores 32 characters and special tokens every 20 ms, class 0 is the blank, and `text`
    is the best (greedy) CTC path.
    """
    let S = (L - 400) ÷ 320 + 1
    features = FeatureEncoder(waveform; channels=512, large)
    x = Linear(features, out=dim)
    c = ContextNetwork(x; layers, heads, hidden, norm_first=large)
    logits = Linear(c, out=classes)
    text = GreedyCTC(logits; blank=0)
}
```

- **Fidelity:** faithful to the released BASE model of fairseq (`HuBERT`) and to
  `facebook/hubert-large-ls960-ft` (`HuBERTCTC`). Left out: the k-means clustering, the choice of
  the hidden frames, the loss and the masks for recordings of different lengths.
- **Files:** the BASE model on Hugging Face has the same weights but lacks the projection and the
  embeddings of the clusters, which only the file of fairseq holds.
- **Decoding:** greedy; the results of the paper use beam search with a language model.
- **Checked:** with the released weights the features and the scores of the clusters differ by at
  most 6.9e-5 (range -9.1 to 9.9) from Transformers with the projection and embeddings of fairseq,
  with and without hidden frames. For about 40 % of the hidden frames the most probable cluster is
  the one of the whole recording. The character scores of LARGE differ by at most 2.7e-3 (range -40
  to 21), with the same characters; its greedy text of 73 LibriSpeech recordings of one speaker has
  a word error rate of 3.2 %.
- **Parameters:** 94,697,600 and 315,470,496, as in the released files.
- **Std ops:** `Unsqueeze`, `Conv`, `LayerNorm`, `GroupNorm`, `GELU`, `sqrt`, `Sum`, `Convolve`,
  `MultiHeadAttention`, `MLP`, `ArgMax`, `Pad`, `Where`, `CumSum`, `Stack`, `Expand`, `arange`,
  `ScatterND`, `Linear`, `L2Normalize`.
- **Local layers:** `FeatureEncoder`, `PositionalConvolution`, `EncoderLayer`, `ContextNetwork` (as
  in [wav2vec 2.0](wav2vec-2.md)) and `GreedyCTC`.
- **ONNX:** both models export with `sinnd-onnx`, `HuBERT` with 270 nodes and `HuBERTCTC` with 558.

## References

- **Paper:** Wei-Ning Hsu, Benjamin Bolte, Yao-Hung Hubert Tsai, Kushal Lakhotia, Ruslan
  Salakhutdinov, Abdelrahman Mohamed, "HuBERT: Self-Supervised Speech Representation Learning by
  Masked Prediction of Hidden Units", IEEE/ACM Transactions on Audio, Speech, and Language
  Processing, 2021. <https://arxiv.org/abs/2106.07447>
- **Code:** <https://github.com/facebookresearch/fairseq/tree/v0.12.2/examples/hubert>
- **Reference implementation:** `HubertModel` and `HubertForCTC` of Hugging Face Transformers,
  <https://github.com/huggingface/transformers/tree/main/src/transformers/models/hubert>; weights
  <https://huggingface.co/facebook/hubert-base-ls960> and
  <https://huggingface.co/facebook/hubert-large-ls960-ft>
- **Further reading:** Sanyuan Chen et al., "WavLM: Large-Scale Self-Supervised Pre-Training for
  Full Stack Speech Processing", 2021. <https://arxiv.org/abs/2110.13900>; Alexei Baevski et al.,
  "wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations", NeurIPS 2020.
  <https://arxiv.org/abs/2006.11477>; Alexei Baevski et al., "data2vec: A General Framework for
  Self-supervised Learning in Speech, Vision and Language", 2022. <https://arxiv.org/abs/2202.03555>
