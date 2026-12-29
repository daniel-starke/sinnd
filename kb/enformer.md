---
name: Enformer
authors: [Žiga Avsec, Vikram Agarwal, Daniel Visentin, Joseph R. Ledsam, Agnieszka Grabska-Barwinska, et al.]
organization: [DeepMind, Calico Life Sciences, Google]
published: 2021-04-07
venue: Nature Methods 2021
field: science
tags: [genomics, gene-expression, regulatory-genomics, dna, cnn, transformer, attention, scientific-machine-learning]
parameters:
  Enformer (human and mouse heads): 251.2M
  Enformer (human head only): 246.2M
license: Apache-2.0 (code), CC BY 4.0 (weights)
sinnd: faithful
---

# Enformer

Enformer is a sequence-to-function network that predicts human and mouse genomic coverage tracks
from a 196,608 bp DNA window. It combines a convolutional stem and tower with 11
Transformer-XL-style relative-position attention blocks, extending the receptive field to about 100
kb and improving gene-expression prediction over Basenji2.

## Purpose and applications

Predicting gene expression and chromatin state directly from DNA sequence could explain how
noncoding variants affect regulation without experimental assays. Convolutional models such as
Basenji2 and ExPecto see only about 20 kb around a transcription start site (TSS), missing distal
enhancers, repressors and insulators. Enformer was built to integrate regulatory elements up to 100
kb away: it takes a one-hot encoded 196,608 bp window (A, C, G, T channels, `N` all zeros) and
predicts 5,313 human tracks and 1,643 mouse tracks over 896 bins of 128 bp, covering the central
114,688 bp. The tracks comprise transcription-factor ChIP-seq, histone-modification ChIP-seq,
DNase-seq or ATAC-seq and CAGE experiments. The model is used for gene-expression prediction,
variant-effect prediction (including GTEx eQTL fine-mapping and the CAGI5 saturation-mutagenesis
MPRA challenge), enhancer-gene attribution through attention and gradient maps, and interpretation
of noncoding GWAS loci. The authors released the pretrained model and precomputed effect scores for
common variants in the 1000 Genomes cohort, including 20 principal components per variant.

## Key innovations

- **Transformer trunk after convolutional downsampling:** seven convolutional blocks with pooling
  reduce 196,608 bp to 1,536 positions (128 bp bins); 11 transformer blocks then attend over the
  whole sequence. The paper calls this a five times larger receptive field, reaching elements about
  100 kb away against 20 kb for Basenji2 and ExPecto, which raises the fraction of high-confidence
  enhancer-gene pairs within reach from 47% (<20 kb) to 84% (<100 kb).
- **Relative positional basis for DNA:** attention uses Transformer-XL-style relative encodings with
  192 features built from three basis families — exponential decays whose half-lives are 32 powers
  of two from 8 to 1,536 bins (the exponent runs from 3 to log2(1536)), central masks `2^i - 1`, and
  gamma probability densities with means from 48 to 1,536 bins and standard deviation 24 — each
  followed by its sign-weighted copy. This distinguishes proximal from distal positions and upstream
  from downstream positions.
- **Learned attention (softmax) pooling:** each 2-position pooling window is weighted per channel by
  softmax logits computed from a learned linear map, initialized as `2 * I` to resemble max pooling;
  it replaces max pooling in the stem and every tower stage.
- **Shared-trunk organism heads:** a single trunk feeds linear human and mouse heads with Softplus
  outputs, trained by alternating human and mouse batches rather than using a species input.
- **Efficient long-range sequence-to-track model:** the hybrid CNN-transformer design outperformed
  dilated-convolution variants across model sizes, depths and training-set sizes in the paper's
  ablations.

## Architecture

Reference variant: the paper's full 1,536-channel Enformer with 11 transformer layers, both heads
and 196,608 bp input. Convolutional tensors use `[N, C, L]`; transformer tensors use `[N, T, C]`
with `T = 1,536` bins of 128 bp and `C = 1,536` channels. Every convolutional block is BatchNorm ->
QuickGELU (`sigmoid(1.702 * x) * x`) -> Conv1D with `pad = :same` (kernel 15 pads 7, kernel 5 pads
2, kernel 1 pads 0). BatchNorm and LayerNorm use `eps = 1e-5`.

| Stage | Operation | Output shape |
|---|---|---|
| Input | one-hot DNA, order A, C, G, T; `N` all zeros | `[N, 196608, 4]` |
| Stem | Conv1d `4 -> 768`, kernel 15; residual ConvBlock `768 -> 768`, kernel 1; SoftmaxPool(2) | `[N, 768, 98304]` |
| Conv tower ×6 | widths 768, 896, 1024, 1152, 1280, 1536; each ConvBlock `Cin -> Cout`, kernel 5, residual ConvBlock `Cout -> Cout`, kernel 1, SoftmaxPool(2) | `[N, 1536, 1536]` after lengths 49,152; 24,576; 12,288; 6,144; 3,072; 1,536 |
| Transformer ×11 | LayerNorm -> attention with 8 heads, key/query size 64, value size 192, 192 relative features, residual; LayerNorm -> Linear `1536 -> 3072` -> ReLU -> Linear `3072 -> 1536`, residual | `[N, 1536, 1536]` |
| Center crop | transpose to `[N, 1536, 1536]` (`[N, T, C]`), crop 320 bins on each side | `[N, 896, 1536]` |
| Final pointwise | ConvBlock `1536 -> 3072`, kernel 1, then QuickGELU | `[N, 896, 3072]` |
| Heads | Linear `3072 -> 5313` / `3072 -> 1643`, Softplus | `human [N, 896, 5313]`, `mouse [N, 896, 1643]` |

Each transformer block applies pre-norm attention and a pre-norm MLP with ReLU. Queries are scaled
by `key_size^-0.5 = 1/8`; content logits use a learned `rel_content_bias`, relative logits use a
learned `rel_pos_bias` and projected relative features `to_rel_k(pos_features)`, and the
Transformer-XL relative shift converts the `2T - 1` relative positions to the `T x T` attention
matrix. The center crop removes 320 bins (40,960 bp) on each side, so every output bin has at least
40,960 bp of sequence context on both sides. The output postprocessing is Softplus, and training
uses the Poisson negative log-likelihood loss of Basenji2.

The reference model has 251,221,292 trainable parameters: 1,228,800 in the stem, 49,649,152 in the
convolutional tower, 174,242,816 in the 11 transformer blocks (15,840,256 each), 4,724,736 in the
final pointwise block, 16,326,849 in the human head and 5,048,939 in the mouse head. The count
excludes 29,696 BatchNorm running mean and variance values. Keeping only the human head gives
246,172,353 parameters.

## Features

- **Inputs:** one-hot DNA with channels `A, C, G, T` and an all-zero `N` row, 196,608 bp in the
  trained configuration; no species input. No weight depends on the window length, so the model also
  runs on other lengths: the official usage notebook feeds the TF Hub model 393,216 bp, which gives
  the trunk 3,072 bins and still 896 output bins, and crops the matching input contributions to bins
  1,088 to 1,983.
- **Outputs:** 896 bins of 128 bp covering the central 114,688 bp. The human head predicts 5,313
  tracks (2,131 TF ChIP-seq, 1,860 histone ChIP-seq, 684 DNase-seq/ATAC-seq and 638 CAGE); the mouse
  head predicts 1,643 tracks (308 TF ChIP-seq, 750 histone ChIP-seq, 228 DNase-seq/ATAC-seq and 357
  CAGE). Softplus makes coverage non-negative.
- **Context and resolution:** global self-attention over 1,536 bins reaches elements about 100 kb
  away, about five times the 20 kb that Basenji2 reaches; output resolution is 128 bp, so
  single-base variant effects are summarized through the 128 bp bin and summed effect scores.
- **Model size and inference:** 251.2M parameters for both heads, about 1.0 GB in float32; dense
  attention is `O(1536²)` per layer and 1536 channels; BatchNorm uses fixed running statistics at
  inference and dropout is disabled. Inference is a single fixed-window forward pass, not streaming
  or length-generic.
- **Checkpoints and licensing:** official TensorFlow/Sonnet code is Apache-2.0 and the released
  weights and predictions are CC BY 4.0. The EleutherAI/lucidrains PyTorch port (`enformer-pytorch`)
  reproduces the official weights; MultiMolecule offers a human-only port with a 5-channel DNA
  tokenizer (an extra zero channel for `N`, 246.18M parameters) under AGPL-3.0.

## Compute and data

- **Training data:** human genome (196,608 bp windows extended from Basenji2's 131,072 bp) with
  34,021 training, 2,213 validation and 1,937 test sequences; mouse genome with 29,295 training,
  2,209 validation and 2,017 test sequences. Tracks are 128 bp-binned coverage values from ENCODE,
  FANTOM5 and related experiments; training and evaluation use Poisson negative log-likelihood.
- **Training:** the main 1,536-channel model trained on 64 TPU v3 cores with batch size 64 (one
  example per core), all-reduce gradient aggregation and BatchNorm statistics aggregated across
  replicas with 0.9 momentum. Adam with learning rate 5e-4 (`beta1 = 0.9`, `beta2 = 0.999`,
  `epsilon = 1e-8`), linear warmup over 5,000 steps, global gradient-norm clip 0.2, random shifts of
  up to 3 bp and reverse-complement augmentation. It trained for 150,000 steps, about three days,
  then fine-tuned on human data for 30,000 steps at learning rate 1e-4. Ablation and hyper-parameter
  models used 768 channels (value size 96), 131 kb input, batch size 32 on 32 TPU v3 cores, were not
  fine-tuned on human data and trained for 500,000 steps, keeping the model with the highest
  validation CAGE gene-expression Spearman correlation measured every 1,000 steps; the dilated
  variants used learning rate 0.02 without warmup.
- **Headline results:** mean human CAGE gene-expression Pearson correlation across genes per CAGE
  experiment rose from 0.81 for Basenji2 to 0.85 for Enformer (experimental replicate accuracy
  estimated at 0.94, closing about one third of the gap), with gains across all four track types. On
  fine-mapped GTEx eQTLs, variant-effect classifiers improved mean auROC from 0.729 to 0.747 across
  47 of 48 tissues. On the CAGI5 saturation-mutagenesis MPRA test set (15 loci), lasso-trained
  Enformer had the best average correlation among seven alternative submissions and beat the winning
  Group 3 model (`P = 0.002`, paired one-sided Mann-Whitney U test); without additional training its
  scores performed comparably to the lasso model and still outperformed the other submissions. The
  20-component variant effect scores retained GTEx fine-mapping auROC 0.743 versus 0.747 with all
  5,313 features.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Enformer (reference) | 2021 | 196,608 bp input, 1,536 channels, 11 transformer blocks, human 5,313 and mouse 1,643 track heads; 251.2M parameters with both heads | — |
| Enformer on 393,216 bp | 2021 | The official usage notebook feeds the TF Hub model twice the trained window: 3,072 trunk bins, still 896 output bins, so each prediction sees more context. Same weights (`bins = 3072` in the block below) | — |
| Enformer 768-channel ablation | 2021 | Half-width model (value size 96 in MHA), 131 kb input, batch size 32 on 32 TPU v3 cores, no human fine-tuning; used for architecture ablations | — |
| Enformer dilated ablation | 2021 | Replaces transformer blocks with dilated convolutions (dilation multiplied by 1.5 per layer, learning rate 0.02); attention performed better across model sizes, depths and data sizes | — |
| Basenji2 | 2020 | Predecessor with dilated convolutions, max pooling, 131 kb input and elements reached up to 20 kb away; Enformer replaces its tower with transformer blocks, attention pooling, twice the channels and a 1.5x longer input | — |
| Borzoi | 2025 | Uses the core Enformer architecture with a 524 kb input and 32 bp output bins to predict RNA-seq coverage; preprint 2023 | — |
| AlphaGenome | 2026 | DeepMind successor with a U-Net sequence encoder/decoder, transformer tower and pairwise-interaction blocks at 2,048 bp, 1 Mb input, single-base resolution, about 450M trainable parameters and 11 output modalities (5,930 human and 1,128 mouse tracks); preprint 2025 | — |

## Lineage

- **Predecessors:** Basenji (2018) and Basenji2 (2020), which predicted cross-species genomic tracks
  with dilated convolution towers and max pooling; ExPecto (2018), a 20 kb sequence-to-expression
  model. The relative attention formulation comes from [Transformer-XL](transformer-xl.md) (2019);
  the language-model [Transformer](transformer.md) trunk informed the architecture.
- **Successors:** Borzoi (Calico, preprint 2023, Nature Genetics 2025) keeps the core Enformer
  architecture for 524 kb input and 32 bp RNA-seq coverage; AlphaGenome (DeepMind, preprint 2025,
  Nature 2026) extends the Enformer and Borzoi lineage with a U-Net encoder/decoder, pairwise
  blocks, 1 Mb input, base-pair resolution and 11 modalities. Enformer weights and embeddings are
  widely reused for variant-effect prediction and regulatory interpretation.

## Strengths and weaknesses

### Strengths

- Global self-attention over 1,536 bins integrates distal regulatory elements up to about 100 kb,
  substantially improving gene-expression and variant-effect prediction over Basenji2.
- The hybrid convolution-plus-transformer trunk is simpler than fully attention-based sequence
  models and keeps local DNA motif detection in the convolutional tower.
- Attention maps and gradient-based attribution give direct enhancer-gene and promoter-enhancer
  analyses; the paper demonstrates competitive enhancer-gene prediction against experimental-input
  methods.
- Released official weights, a stable PyTorch port and precomputed 1000 Genomes scores make the
  model broadly usable for follow-up research.

### Weaknesses

- The 128 bp output resolution (896 bins over 114,688 bp) is coarse for single-base effects such as
  splice-site variants; Borzoi and AlphaGenome target longer or base-resolution outputs.
- 251.2M parameters (about 1.0 GB float32) and dense `O(1536²)` attention per block make inference
  and training expensive; the paper used 64 TPU v3 cores for training.
- Predictions are limited to human and mouse and to the assay tracks in the training set; no
  explicit species conditioning, and outputs are coverage estimates rather than causal mechanisms.
- Variants near the window edge or distant from the center lose context, and the attention cost
  grows quadratically with the bin count, so a longer window is expensive.

## SiNND

```sinnd
import std.nn

layer ConvBlock(x: [N, C, L]; out: int, kernel: int = 1) -> (y: [N, out, L]) {
    """BatchNorm -> QuickGELU -> Conv1D, the conv unit of stem, tower and head."""
    y = Conv(QuickGELU(BatchNorm(x)); out, kernel, pad=:same)
}

layer SoftmaxPool(x: [N, C, L]; pool: int = 2) -> (y: [N, C, L / pool]) {
    """Per-channel attention pooling over adjacent bins (softmax over `pool` values)."""
    logits = Conv(x; out=C, kernel=1, use_bias=false)
    xs = Rearrange(x, [N, C, (M, pool)], [N, C, M, pool])
    ls = Rearrange(logits, [N, C, (M, pool)], [N, C, M, pool])
    y = Sum(Softmax(ls, axis=-1) .* xs, axes=-1)
}

layer TowerBlock(x: [N, C, L]; out: int) -> (y: [N, out, L / 2]) {
    """One conv tower stage: 5-wide conv block, 1-wide residual block, attention pool."""
    h = ConvBlock(x; out, kernel=5)
    h = h + ConvBlock(h; out)
    y = SoftmaxPool(h)
}

layer PositionalFeatures(; bins: int, features: int) -> (y: [2 * bins - 1, features]) {
    """
    Relative positional features of the transformer window for the relative positions
    `-(bins - 1) .. bins - 1`. Three families of `features / 6` basis functions --
    exponential half-lives, central masks and gamma densities -- each followed by its
    sign-weighted copy.
    """
    let basis = features / 6
    idx = arange(basis, step=1.0)
    pos = arange(1.0 * bins, start=1.0 - bins)
    ap = Unsqueeze(abs(pos), axis=1)
    # Exponential: half-lives 2^linspace(3, log2(bins), basis), so 8 .. bins.
    let step = (log(1.0 * bins) / log(2.0) - 3.0) / (basis - 1)
    half_life = exp(log(2.0) * (3.0 + step * idx))
    e = exp(-log(2.0) * (ap ./ Reshape(half_life, [1, basis])))
    # Central mask: widths 2^1 - 1 .. 2^basis - 1.
    widths = exp(log(2.0) * (idx + 1.0)) - 1.0
    c = Where(Reshape(widths, [1, basis]) .> ap, 1.0, 0.0)
    # Gamma densities: mean `bins (i + 1) / basis`, standard deviation `bins / (2 basis)`,
    # so the concentration `(2 (i + 1))^2` does not depend on the window length.
    conc = 4.0 * (idx + 1.0) .* (idx + 1.0)
    rate = (4.0 * basis / bins) * (idx + 1.0)
    # lgamma of the concentrations 4, 16, ..., 4 basis^2 (std has no `lgamma`).
    let lg = (1.79175949, 27.899271, 92.1361771, 201.009323, 359.134216, 570.087708,
              836.790771, 1161.71216, 1546.98975, 1994.50928, 2505.95728, 3082.85913,
              3726.60742, 4438.4834, 5219.67334, 6071.28027, 6994.33838, 7989.81641,
              9058.62988, 10201.6445, 11419.6797, 12713.5166, 14083.9004, 15531.542,
              17057.1211, 18661.293, 20344.6855, 22107.9004, 23951.5195, 25876.1055,
              27882.2012, 29970.3301)
    log_norm = const(lg)[0:basis] .- conc .* log(rate)
    logp = (Reshape(conc, [1, basis]) - 1.0) .* log(max(ap, 1.0)) .-
        Reshape(rate, [1, basis]) .* ap .- Reshape(log_norm, [1, basis])
    # The density is zero at distance 0: `xlogy(conc - 1, 0)` of the official code.
    prob = Where(ap .> 0.0, exp(logp), zeros_like(logp)) + 1e-8
    g = prob ./ Max(prob, axes=0, keepdims=true)
    sym = Concat(e, c, g, axis=1)
    y = Concat(sym, Unsqueeze(sign(pos), axis=1) .* sym, axis=1)
}

layer TransformerBlock(x: [N, bins, dim], pos_features: [2 * bins - 1, F];
                       bins: int, dim: int, heads: int = 8,
                       key_size: int = 64) -> (y: [N, bins, dim]) {
    """
    Pre-norm transformer block: Transformer-XL relative-position attention (key and query
    size `key_size`, value size `dim / heads`) followed by a ReLU MLP of width `2 dim`.
    """
    param rel_content_bias: [1, heads, 1, key_size]
    param rel_pos_bias: [1, heads, 1, key_size]
    h = LayerNorm(x)
    q = Linear(h; out=heads * key_size, use_bias=false) / sqrt(1.0 * key_size)
    k = Linear(h; out=heads * key_size, use_bias=false)
    v = Linear(h; out=dim, use_bias=false)
    q = Rearrange(q, [N, T, (heads, K)], [N, heads, T, K])
    k = Rearrange(k, [N, T, (heads, K)], [N, heads, T, K])
    v = Rearrange(v, [N, T, (heads, V)], [N, heads, T, V])
    content = (q .+ rel_content_bias) * k'
    rk = Linear(pos_features; out=heads * key_size, use_bias=false)
    rk = Rearrange(rk, [R, (heads, K)], [heads, R, K])
    rel = (q .+ rel_pos_bias) * Unsqueeze(rk', axis=0)
    # Transformer-XL relative shift: prepend a zero column, then reshape and slice.
    r = Concat(zeros(shape=[N, heads, bins, 1]), rel, axis=3)
    r = Reshape(r, [N, heads, 2 * bins, bins])
    r = Reshape(r[:, :, 1:end, :], [N, heads, bins, 2 * bins - 1])
    attn = Softmax(content + r[:, :, :, 0:bins], axis=-1)
    out = Rearrange(attn * v, [N, heads, T, V], [N, T, (heads, V)])
    x = x + Linear(out; out=dim)
    h = LayerNorm(x)
    y = x + Linear(ReLU(Linear(h; out=2 * dim)); out=dim)
}

model Enformer(sequence: [N, 128 * bins, 4]; channels: int = 1536, bins: int = 1536,
               target: int = 896, depth: int = 11, heads: int = 8, key_size: int = 64,
               human_tracks: int = 5313, mouse_tracks: int = 1643)
    -> (human: [N, target, human_tracks], mouse: [N, target, mouse_tracks]) {
    """
    Reference Enformer: one-hot DNA of 196,608 bp (A, C, G, T channels, `N` all zeros) in,
    5,313 human and 1,643 mouse tracks over 896 bins of 128 bp out (softplus coverage).
    """
    let half = channels / 2
    # Widths of the conv tower: `exponential_linspace_int(half, channels, 6, 128)`.
    let widths = for i in 0:6 {
        yield round(half * exp(log(2.0) * i / 5.0) / 128.0) * 128
    }
    let crop = (bins - target) / 2
    x = Rearrange(sequence, [N, L, C4], [N, C4, L])
    x = Conv(x; out=half, kernel=15, pad=:same)
    x = x + ConvBlock(x; out=half)
    x = SoftmaxPool(x)
    for width in widths {
        x = TowerBlock(x; out=width)
    }
    x = Rearrange(x, [N, D, T], [N, T, D])
    let positions = PositionalFeatures(; bins, features=channels / heads)
    pos = positions()
    for i in 0:depth {
        x = TransformerBlock(x, pos; bins, dim=channels, heads, key_size)
    }
    x = Rearrange(x[:, crop:bins - crop, :], [N, M, D], [N, D, M])
    h = Rearrange(QuickGELU(ConvBlock(x; out=2 * channels)), [N, F, M], [N, M, F])
    human = Softplus(Linear(h; out=human_tracks))
    mouse = Softplus(Linear(h; out=mouse_tracks))
}
```

- **Fidelity:** faithful: the full 1,536-channel Enformer with 11 transformer layers, both the
  5,313-track human and 1,643-track mouse heads, the 196,608 bp one-hot input and the official
  center crop. The input is 4-channel one-hot (`N` an all-zero row), not MultiMolecule's 5-channel
  tokenizer input. `bins` is the window in 128 bp bins; no weight depends on it, so the block also
  runs on the 3,072 bins of the official usage notebook. The widths of the conv tower come out of
  the official `exponential_linspace_int`, and the positional gamma basis is computed in the graph
  from the paper's formula with 32 embedded `lgamma` values of the concentrations (std has no
  `lgamma`); the concentrations do not depend on the window length, the rates do. Layers use
  `eps = 1e-5` for BatchNorm and LayerNorm, QuickGELU rather than exact GELU, and the paper's ReLU
  MLP. Left out are dropout (0.4 in the trunk, 0.05 and 0.01 in the attention), the Poisson negative
  log-likelihood loss and the variant-scoring postprocessing. The block has 251,221,292 parameters
  for both heads (excluding 29,696 BatchNorm running mean and variance values); dropping the mouse
  head gives 246,172,353 parameters.
- **Std ops:** `Conv`, `QuickGELU`, `BatchNorm`, `Rearrange`, `Sum`, `Softmax`, `arange`,
  `Unsqueeze`, `abs`, `exp`, `log`, `Reshape`, `Where`, `const`, `max`, `zeros_like`, `Max`,
  `Concat`, `sign`, `LayerNorm`, `Linear`, `sqrt`, `zeros`, `ReLU`, `round`, `Softplus`.
- **Local layers:** `ConvBlock`, `SoftmaxPool`, `TowerBlock`, `PositionalFeatures`,
  `TransformerBlock`.
- **ONNX:** exports with `sinnd-onnx` at the default opset 23 / IR 11 (`--weights zeros` produces
  about 1.0 GB): 703 nodes and 273 initializers, input `sequence` `[N, 196608, 4]`, outputs `human`
  `[N, 896, 5313]` and `mouse` `[N, 896, 1643]`; runs in onnxruntime. The graph has MatMul 112, Add
  103, Reshape 96, Transpose 81, Mul 48, Concat 26, Slice 24, Conv 22, LayerNormalization 22,
  Softmax 18, Sigmoid 15, BatchNormalization 14, Relu 11 and ReduceSum 7 nodes; the relative shift
  is a `Concat` of a zero column followed by two `Reshape`s and two `Slice`s.
- **Numeric check:** the export filled with the released EleutherAI/enformer-official-rough weights
  (the canonical `_trunk` and `_heads` tensors, which are DeepMind's own weights ported to PyTorch)
  against an own PyTorch transcription of the official Sonnet code, on a deterministic random
  one-hot sequence that contains `N` rows. On the trained window (1,536 bins, 196,608 bp) the
  outputs agree to max absolute 1.86e-4 and mean 1.26e-6 for the human head (values up to 61.0, max
  relative 8.1e-5) and max absolute 1.55e-4, mean 1.07e-6 for the mouse head; on a 256-bin window
  the same weights give 5.6e-4 and 5.8e-4, so the difference is the order of the float32 operations.
  The gamma basis computed in the graph differs from `tf_gammas.pt`, the table of TensorFlow's own
  float32 values shipped with `enformer-pytorch`, by at most 1.95e-3 (mean 3.0e-6) in features whose
  peak is 1.0.

## References

- **Paper:** Žiga Avsec, Vikram Agarwal, Daniel Visentin, Joseph R. Ledsam, Agnieszka
  Grabska-Barwinska, et al., "Effective gene expression prediction from sequence by integrating
  long-range interactions", Nature Methods 18, 1196-1203 (2021).
  <https://doi.org/10.1038/s41592-021-01252-x>; preprint bioRxiv (2021-04-07),
  <https://doi.org/10.1101/2021.04.07.438649>
- **Code:** DeepMind Enformer,
  <https://github.com/google-deepmind/deepmind-research/tree/master/enformer> (Apache-2.0)
- **Reference implementation and weights:** EleutherAI/enformer-official-rough,
  <https://huggingface.co/EleutherAI/enformer-official-rough>; lucidrains/enformer-pytorch,
  <https://github.com/lucidrains/enformer-pytorch>; MultiMolecule/enformer,
  <https://huggingface.co/multimolecule/enformer> (human head, 5-channel tokenizer)
- **Further reading:** Johannes Linder et al., "Predicting RNA-seq coverage from DNA sequence as a
  unifying model of gene regulation", Nature Genetics (2025),
  <https://doi.org/10.1038/s41588-024-02053-6>; Žiga Avsec et al., "Advancing regulatory variant
  effect prediction with AlphaGenome", Nature (2026), <https://doi.org/10.1038/s41586-025-10014-0>,
  preprint <https://doi.org/10.1101/2025.06.25.661532>
