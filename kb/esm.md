---
name: ESM-2 / ESMFold
aliases: [ESM, ESM-2, ESMFold, ESM3, ESM Atlas]
authors: [Zeming Lin, Halil Akin, Roshan Rao, Brian Hie, Zhongkai Zhu, et al.]
organization: [Meta AI (FAIR), New York University, Stanford University, Massachusetts Institute of Technology]
published: 2022-07-20
venue: Science 2023
field: science
fields: [science, language/embedding]
tags: [protein-language-model, masked-language-model, protein-structure-prediction, protein-folding, transformer, rotary-embedding, invariant-point-attention, triangular-attention, scientific-machine-learning, structural-biology]
parameters:
  ESM-2 8M (encoder): 7.4M
  ESM-2 35M (encoder): 33.3M
  ESM-2 150M (encoder): 147.7M
  ESM-2 650M (encoder): 649.4M
  ESM-2 3B (encoder): 2.83B
  ESM-2 15B (encoder): 15.10B
  ESMFold (sheet block): 3.52B
license: MIT (code and parameters), CC BY 4.0 (ESM Metagenomic Atlas structures)
sinnd: simplified
---

# ESM-2 / ESMFold

ESM-2 is a family of protein language models trained with masked language modeling on
evolutionarily diverse sequences, scaling from 8 million to 15 billion parameters. ESMFold
uses the frozen 3-billion-parameter ESM-2 encoder as a single-sequence feature extractor and
pairs it with a simplified Evoformer-style folding trunk and an AlphaFold 2 structure module,
predicting atomic-resolution protein structure without a multiple sequence alignment or
template search.

## Purpose and applications

Structure prediction methods such as AlphaFold 2 and RoseTTAFold rely on multiple sequence
alignments and template searches, so their accuracy depends on the depth of the MSA and their
cost includes expensive database searches. Metagenomic and orphan sequences often lack close
homologues, and folding hundreds of millions of proteins with an MSA search pipeline is
impractical. ESM-2 learns constraints on protein structure directly from sequence evolution
through masked language modeling, so scaling the language model exposes atomic-level
structure in its representations without supervised structure labels. ESMFold turns those
representations into coordinates with a much smaller folding head and no MSA input at
inference. Applications include single-sequence structure prediction for orphan and designed
proteins, protein function and variant analysis through ESM-2 embeddings and contact maps,
and proteome-scale structural annotation: the ESM Metagenomic Atlas contains predictions for
over 617 million MGnify90 sequences. ESM-3 (2024) is a later multimodal generative member of
the family that predicts sequence, structure and function tokens.

## Key innovations

- **Evolutionary-scale protein language modeling:** ESM-2 trains a BERT-style masked language
  model over UniRef50/UniRef90 sequences with rotary position embeddings, exact GELU, no
  dropout and token dropout during pretraining. Scaling from 8M to 15B parameters improves
  validation perplexity and unsupervised contact precision, and structure prediction accuracy
  improves monotonically with language-model scale.
- **Folding from language-model features without an MSA:** ESMFold consumes the ESM-2 hidden
  states as a one-dimensional sequence representation and replaces AlphaFold 2's MSA-axis
  attention with standard sequence self-attention biased by a pairwise representation. No
  templates are used and no MSA database is queried at inference.
- **Triangular folding block:** each of the 48 folding blocks updates the sequence
  representation with pair-biased gated self-attention and a residual MLP, updates the pair
  representation with an outer product and outer difference of the sequence representation,
  then applies outgoing and incoming triangle multiplication, starting- and ending-node
  triangle attention and a pair MLP. The architecture is a simplified Evoformer with the MSA
  removed and the remaining Evoformer operations kept.
- **AlphaFold 2 structure module and confidence:** a weight-shared 8-block structure module
  with Invariant Point Attention refines rigid backbone frames from the folding trunk and
  predicts Cα coordinates, per-residue pLDDT and a symmetric 64-bin distogram. pLDDT is
  calibrated with prediction accuracy and is used to separate high-confidence predictions.
- **Atlas-scale inference:** the absence of MSA search and a smaller folding head make
  ESMFold much faster than alignment-based folding. ESMFold predicts a 384-residue protein
  in 14.2 seconds on one V100 GPU, six times faster than one AlphaFold 2 model, with up to
  60x faster forward passes on shorter sequences; this enabled folding 617 million
  metagenomic proteins in about two weeks on roughly 2,000 GPUs.

## Architecture

Reference variant: ESMFold v1 with the ESM-2 3B encoder (36 layers, embedding dimension
2560, 40 attention heads, 10240-wide feed-forward layers), 48 folding blocks (`c_s = 1024`,
`c_z = 128`, 32 sequence heads, 4 pair heads, 32 relative-position bins) and the shared
8-block structure module (channels 384/128, 12 IPA heads, scalar IPA width 16, 4 query/key
points, 8 value points, one 3-linear transition per block, `trans_scale = 10`). The ESM-2
encoder is frozen during ESMFold training; the folding head has 48 folding blocks, recycling,
a structure module, pTM/LM/contact heads and side-chain angle prediction in the full model,
while the SiNND block keeps the encoder, preprocessing, 48 folding blocks, structure module,
pLDDT head and distogram.

Inputs of the SiNND block are ESM token ids `tokens [B, T]` with `T = L + 2` (leading `<cls>`
id 0, amino acid tokens and trailing `<eos>` id 2; vocabulary size 33 and mask id 32),
AlphaFold residue indices `aa [B, L]` in 0..20 (`A=0` .. `X=20`) and integer
`residue_index [B, L]`. The ESM-2 embedding applies token-dropout zeroing for mask tokens and
rescales unmasked embeddings by `(1 - 0.12) / (1 - observed)`, adds rotary embeddings to
queries and keys (non-interleaved, `theta = 10000`), runs 36 pre-norm transformer blocks with
exact GELU, and combines the initial embedding and all layer outputs (the last layer passed
through its final layer norm) with softmax-normalized trainable `combine` weights. The
leading and trailing special tokens are sliced off, and a residual two-layer MLP plus a
23-row amino-acid embedding produces the folding sequence state `s [B, L, 1024]`. The pair
state starts from a clamped relative-position lookup (`residue_index[j] - residue_index[i]`,
bins 32, shifted by `bins + 1` so index 0 is reserved for padding) plus first-pass recycle
offsets.

Each folding block applies: a pair-to-sequence bias `z -> L, L, 32`; pre-norm gated sequence
attention with fused QKV projection, head-wide `1 / sqrt(d)` scaling, additive pair bias and a
sigmoid gate on the output; a two-layer 4C ReLU sequence MLP; a sequence-to-pair update
forming the outer product and difference of two half-width projections and mixing them with
a linear layer; outgoing and incoming gated triangle multiplication with intermediate width
`c_z`; starting- and ending-node triangle attention with 4 heads, query scaling by
`1 / sqrt(d)` and a sigmoid output gate; and a pair MLP of the same residual form. The
resulting single and pair representations are projected to 384 and 128 channels and passed
through the shared structure module. The structure module starts from identity rotations and
zero translations, applies the same `FoldIteration` eight times (IPA, residual layer norm,
three-linear ReLU transition with residual, layer norm, linear backbone update to six values,
quaternion normalization and conversion to `(1, b, c, d)`, and frame composition
`R_new = R_old R_update`, `t_new = t_old + R_old t_update`), and outputs Cα coordinates as
`trans * 10`. pLDDT is computed by a layer-normed three-linear head with 37 × 50 bins, softmax
over 50 bins, expectation with bin centers `(i + 0.5) / 50`, a mean over the 37 atoms and a
factor of 100. The distogram is a linear projection of the final pair representation to 64
bins, symmetrized by averaging it with its transpose.

| Stage | Operation | Output shape |
|---|---|---|
| Input | ESM token ids `tokens` (`T = L + 2`), AlphaFold residue ids `aa [B, L]`, `residue_index [B, L]` | `[B, T]`, `[B, L]`, `[B, L]` |
| ESM-2 embedding | token embedding `33 -> 2560`, mask zeroing and token-dropout rescale, RoPE cache | `[B, T, 2560]` |
| ESM-2 encoder ×36 | pre-norm attention with 40 heads and RoPE, exact-GELU MLP `2560 -> 10240 -> 2560`; softmax-weighted hidden combination and final layer norm on last layer | `[B, T, 2560]` |
| ESMFold preprocessing | slice interior tokens `[B, L, 2560]`, layer norm, MLP `2560 -> 1024 -> 1024`, add `aa` embedding `23 -> 1024`, add first-pass recycle bias | `s [B, L, 1024]` |
| Pair initialization | relative position table `66 -> 128`, add recycle bias and bin-0 row | `z [B, L, L, 128]` |
| Folding block ×48 | pair-to-sequence bias; gated seq attention (32 heads, bias, gate); seq MLP; outer product/difference to pair; outgoing/incoming triangle multiplication; starting/ending triangle attention (4 heads); pair MLP | `s [B, L, 1024]`, `z [B, L, L, 128]` |
| Structure module | linear `s -> 384`, layer norm `z -> 128`; 8 shared IPA blocks (12 heads, scalar 16, q/k points 4, v points 8; 3-linear transition; backbone frame update) | `rot [B, L, 3, 3]`, `trans [B, L, 3]`, `states [B, L, 384]` |
| Cα output | final translation times `trans_scale = 10` | `ca [B, L, 3]` |
| pLDDT head | layer norm `states`, linear `384 -> 128 -> 128 -> 37 × 50`, softmax over 50 bins, expected bin center × 100 | `plddt [B, L, 37]` |
| Distogram head | linear `z -> 64`, average with its transpose | `distogram [B, L, L, 64]` |

The SiNND block has 3,524,836,285 parameters: 2,832,442,917 in the ESM-2 encoder and its
37 hidden-state combination weights (the encoder itself has 2,832,442,880 parameters), 443,392
in the amino-acid embedding, relative-position table, recycle offsets and single/pair
preprocessing, 686,106,624 in the 48 folding blocks (14,293,888 each), 1,852,702 in the
shared structure module, and 3,990,650 in the ESM-to-folding MLP, pLDDT head and distogram
head. Published ESM-2 encoder sizes (excluding the language-model head) are 7.4M, 33.3M,
147.7M, 649.4M, 2,832.4M and 15,102.9M parameters for the 8M, 35M, 150M, 650M, 3B and 15B
models; the official README lists ESMFold as 48 folding blocks with 690M folding-head
parameters plus a 3B ESM-2 backbone. The full official model also predicts side-chain
angles/atoms, pTM, language-model logits and contacts, and uses multi-pass recycling.

## Features

- **Inputs:** a single protein sequence encoded as ESM vocabulary tokens (`<cls>`, amino
  acids, `<eos>`, mask token), residue indices for the folding pair features, and AlphaFold
  amino-acid indices for the 23-row input embedding; no MSA, templates, evolutionary search
  or external database is needed at inference. The full ESMFold interface accepts batches of
  variable-length sequences with padding masks; the SiNND block handles one contiguous batch.
- **Resolution and size:** residues are represented individually; pair features and IPA
  attention grow as `L²` and ESM sequence attention as `L²` per layer, so time and memory are
  quadratic in protein length. ESM-2 training crops proteins to 1024 tokens, and the Atlas
  folded MGnify90 sequences of length 20-1024; the official inference code supports longer
  proteins with chunked attention (the paper reports a 2,166-residue CASP14 target).
- **Outputs:** the full ESMFold model outputs backbone frames, atom37 coordinates, per-atom
  pLDDT (`37` values per residue in 0-100), mean pLDDT over the atoms a residue has, pTM,
  distogram, predicted contacts and side-chain angles; the SiNND block outputs Cα coordinates
  `[B, L, 3]`, the per-atom pLDDT `[B, L, 37]` in 0-100 and symmetric 64-bin distogram logits
  `[B, L, L, 64]`.
- **Equivariance and frames:** the structure module uses the same rigid-frame IPA mechanism
  as AlphaFold 2, updating rotations by quaternion multiplication and translations in the
  rotated local frame; the sequence and pair trunk itself is not rotation equivariant.
- **Confidence:** pLDDT is a calibrated per-residue lDDT estimate; ESMFold uses pLDDT and pTM
  thresholds for the Atlas confidence categories (good: both > 0.5, high: both > 0.7).
- **Checkpoints and licensing:** official ESM-2 models span 8M to 15B parameters; ESMFold
  weights are released as `esmfold_v0` (paper version) and `esmfold_v1` (recommended), plus
  structure-module-only ablations. Code and parameters are MIT-licensed; predicted structures
  in the ESM Metagenomic Atlas are CC BY 4.0.
- **Inference:** no dropout at inference; the structure module is weight-shared across its
  eight blocks; the 48 folding blocks, 36 ESM-2 layers and all projections have separate
  weights. The official code supports chunked attention and fp16 to reduce memory.

## Compute and data

- **ESM-2 training data:** UniRef50 (September 2021 version) partitioned with 0.5% (~250,000)
  of sequences held out for validation; training sequences matching a validation sequence at
  50% identity are removed with MMseqs2. Artificial sequences (1,027) and hits around 81
  de-novo proteins (58,462 UniRef entries) are filtered out. Each training minibatch samples
  evenly across roughly 43 million UniRef50 training clusters and replaces each sequence by a
  uniform sample from its UniRef90 cluster (~138 million sequences), exposing about 65 million
  unique sequences during training.
- **ESM-2 objective and optimization:** masked language modeling with 15% of positions
  selected (80% replaced by the mask token, 10% random amino acid, 10% kept), giving a 12%
  mask rate, plus token dropout that rescales unmasked embeddings at training time. Adam with
  `beta1 = 0.9`, `beta2 = 0.98`, `epsilon = 1e-8`, L2 weight decay 0.01 (0.1 for 15B), peak
  learning rate 4e-4 warmed up over 2,000 steps and linearly decayed to one tenth over 90% of
  training (1.6e-4 for 15B); batch size 2 million tokens (3.2 million for 15B); long proteins
  cropped to random 1024 tokens; 500K updates for all models except 15B (270K). ESM-2 has no
  dropout; the 3B and 15B models use FSDP and gradient clipping 1.0. At 270K updates
  validation perplexity on ~500K held-out UniRef50 clusters is 10.45 for the 8M model and
  6.37 for the 15B model.
- **ESMFold training data:** PDB chains deposited before 1 May 2020 with resolution at most
  9 Å, length greater than 20 and no amino acid making up more than 20% of the chain,
  clustered at 40% identity into 25,450 clusters covering 325,498 chains (evaluation sets use
  a May 2020 cutoff). AlphaFold 2 predicted structures: 13,477,259 sequences folded with
  MSAs, filtered to mean pLDDT > 70 (removing 1.5% of predictions), and losses ignored on
  residues with pLDDT below 70. Training samples predicted structures 75% of the time and
  real PDB chains 25% of the time, with rejection sampling favoring longer proteins. ESM-2
  language-model weights are frozen and the folding head is trained with AlphaFold-style
  FAPE, distogram, pLDDT and pTM losses: initially 125K steps on 256-residue crops, then
  25K fine-tuning steps on 384-residue crops with structural violation loss.
- **Results:** on the 194-target CAMEO set (April-June 2022) ESMFold achieves mean TM-score
  0.83 versus 0.82 for RoseTTAFold and 0.88 for AlphaFold 2; on the 51 CASP14 targets it
  achieves 0.68 versus 0.81 for RoseTTAFold and 0.85 for AlphaFold 2. CAMEO easy/medium/hard
  TM-scores are 0.90/0.79/0.45 for ESMFold versus 0.93/0.86/0.62 for AlphaFold 2. For
  high-confidence CAMEO predictions (pLDDT > 0.7), LDDT is 0.83 for ESMFold and 0.85 for
  AlphaFold 2; median CAMEO all-atom RMSD95 is 1.91 Å and backbone RMSD95 is 1.33 Å, dropping
  to 1.42 Å and 0.94 Å when pLDDT > 0.9. On 2,978 recent multimeric PDB complexes ESMFold
  reaches the same qualitative DockQ category as AlphaFold-Multimer for 53.2% of chain pairs
  despite not being trained on complexes. Ablations on a CAMEO subset: 8-block trunk 0.74
  LDDT, no folding trunk 0.66, no language model 0.58; one structure block, no recycling, no
  AlphaFold 2 distillation or no triangular updates each cost 0.01-0.04 LDDT.
- **Atlas and ESM-3:** the ESM Metagenomic Atlas folds 617 million MGnify90 sequences of
  length 20-1024 (99% of MGnify90) in two weeks on about 2,000 GPUs, yielding ~365 million
  good-confidence predictions (~59%) and ~225 million high-confidence predictions (~36%);
  ~113 million meet the very-high-confidence threshold, 76.8% of high-confidence predictions
  are separated from UniRef90 at 90% identity, and 12.6% have no match in the PDB. ESM-3
  scales separable multimodal masked generative modeling over sequence, structure and
  function tokens to 1.4B, 7.7B and 98.5B parameters (48/96/216 layers, dimensions
  1536/2560/6144,
  context length 2048) trained on 3.15B sequences (2.78B natural proteins), 236M structures,
  539M function annotations and 771B unique tokens; the 98B model reaches CAMEO LDDT 0.880
  versus 0.861 for ESMFold, and the generated protein esmGFP is 58% identical to known
  fluorescent proteins (36% to Aequorea victoria GFP).
- **Inference cost:** 14.2 seconds for a 384-residue protein on one V100 GPU (6x faster than
  one AlphaFold 2 model, up to 60x faster on shorter proteins, excluding MSA/template search
  and AlphaFold 2's five-model ensemble); an Apple M1 MacBook Pro takes just over 5 minutes
  for the same prediction. Chunked attention, mixed precision and CPU offloading reduce GPU
  memory and allow long sequences at some speed cost.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| ESM-1b | 2021 | 650M-parameter masked language model with learned absolute positions, attention dropout and hidden dropout; predecessor of ESM-2 | — |
| ESM-2 | 2022 | 8M-15B parameter encoder family with RoPE, exact GELU, no dropout, token dropout, UniRef90 cluster sampling and crop-1024 pretraining; the sequence encoder of ESMFold | — |
| ESMFold v0 / v1 | 2022 | Adds 48 folding blocks and an 8-block shared IPA structure module to the frozen 3B ESM-2 encoder; v0 is the paper version and v1 the recommended release; the sheet block follows v1 | — |
| ESMFold structure-module-only | 2022 | Ablation with the folding trunk removed (ESM-2 plus structure module only); lower accuracy (0.66 LDDT in the paper's ablation) | — |
| ESM Metagenomic Atlas | 2022 | Database of 617M ESMFold predictions over MGnify90 with confidence tiers and public sequence/structure search | — |
| ESM3 | 2024 | Multimodal masked generative successor over sequence, structure and function tokens, 1.4B-98B parameters; predicts all-atom structures with a discrete structure decoder | — |

## Lineage

- **Predecessors:** ESM-1b (Rives et al., 2021) and its ESM-1v/MSA Transformer variants for
  protein language modeling; [BERT](bert.md)-style masked language modeling and the
  [Transformer](transformer.md); [AlphaFold 2](alphafold-2.md) for the Evoformer operations,
  triangular updates, Invariant Point Attention, rigid-frame backbone updates, pLDDT head and
  FAPE-based training.
- **Successors:** ESM3 and the ESM3-generated esmGFP protein; ESMFold-based metagenomic
  structure resources and single-sequence folding pipelines; language-model features as an
  alternative to MSAs in structure prediction and protein design; related single-sequence
  folding work (OmegaFold, RoseTTAFold2 single-sequence) and [AlphaFold 3](alphafold-3.md)'s
  pairformer and diffusion architecture.

## Strengths and weaknesses

### Strengths

- Predicts atomic-level protein structure from a single sequence without MSA construction,
  templates or database searches, making orphan and metagenomic proteins accessible.
- Much faster than MSA-based pipelines: 14.2 seconds for 384 residues on one V100 (6x faster
  than one AlphaFold 2 forward pass; up to 60x faster on short proteins), enabling 617M
  predictions in two weeks on ~2,000 GPUs; runs on CPU in minutes for moderate lengths.
- Competitive accuracy when no deep MSA is available and calibrated confidence: pLDDT tracks
  lDDT, high-confidence CAMEO predictions approach AlphaFold 2 (LDDT 0.83 vs 0.85), and
  very-high-confidence predictions reach median backbone RMSD95 0.94 Å.
- ESM-2 representations transfer broadly to contact prediction, variant effect prediction,
  function annotation and protein design; the family provides checkpoints from 8M to 15B
  parameters with permissive MIT licensing for code and parameters.
- The folding trunk is a compact simplification of the Evoformer that still matches
  AlphaFold 2 within 0.05 LDDT on more than half of evaluated proteins.

### Weaknesses

- Lower accuracy than AlphaFold 2 when a deep MSA exists, especially on CASP14 (mean TM-score
  0.68 vs 0.85) and CAMEO medium/hard targets (0.79/0.45 vs 0.86/0.62), where coevolutionary
  signal across many homologues adds information the single sequence lacks.
- The full model is large: a 3B-parameter language model plus ~690M folding-head parameters,
  and pair/sequence attention scales quadratically with protein length, so long proteins need
  chunking or offloading and substantial memory.
- Not trained on protein complexes, nucleic acids, ligands or ions; it can predict components
  of some dimers but does not model multimers jointly (AlphaFold-Multimer comparison reaches
  the same DockQ category on 53.2% of chain pairs). Outputs a single static conformation.
- Single-sequence accuracy depends on the language model's evolutionary coverage; proteins
  with unusual sequences or sequences far outside the training distribution can be poorly
  predicted, and pLDDT reflects local confidence rather than global fold correctness.
- The simplified SiNND block leaves out padding masks, multi-pass recycling (keeping only
  first-pass offsets), side chains/torsion angles, pTM, language-model and contact heads and
  dropout, and gives Cα frames instead of all 37 atom positions; ESM-3 is a separate
  multimodal architecture not covered by the block.

## SiNND

```sinnd
import std.nn

layer ESMAttention(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R];
                   heads: int = 20) -> (y: [N, T, D]) {
    """
    ESM-2 multi-head self-attention: query scaled before non-interleaved RoPE, full
    bidirectional attention and an output projection, all with biases.
    """
    let dh = D / heads
    q = Linear(x, out=D)
    k = Linear(x, out=D)
    v = Linear(x, out=D)
    q = q * (1 / sqrt(dh))
    q = RotaryEmbedding(q, cos_cache, sin_cache; heads)
    k = RotaryEmbedding(k, cos_cache, sin_cache; heads)
    qh = Rearrange(q, [N, T, (heads, dh)], [N, heads, T, dh])
    kh = Rearrange(k, [N, T, (heads, dh)], [N, heads, T, dh])
    vh = Rearrange(v, [N, T, (heads, dh)], [N, heads, T, dh])
    scores = qh * kh'
    attn = Softmax(scores, axis=-1)
    y = Linear(Rearrange(attn * vh, [N, heads, T, dh], [N, T, (heads, dh)]), out=D)
}

layer ESM2Block(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R];
                heads: int = 20, hidden: int = 1280) -> (y: [N, T, D]) {
    """Pre-norm ESM-2 Transformer layer with exact GELU and residual connections."""
    h = LayerNorm(x, eps=1e-5)
    x = x + ESMAttention(h, cos_cache, sin_cache; heads)
    h = LayerNorm(x, eps=1e-5)
    y = x + Linear(GELU(Linear(h, out=hidden)), out=D)
}

layer FoldingRelativePosition(@dtype(:int64) residue_index: [N, L];
                              bins: int = 32, dim: int = 128) -> (y: [N, L, L, dim]) {
    """
    Pairwise clamped relative residue position `residue_index[j] - residue_index[i]`, shifted by
    `bins + 1` so that index 0 stays reserved for masked pairs.
    """
    param embedding: [2 * bins + 2, dim]
    diff = Unsqueeze(residue_index, axis=1) .- Unsqueeze(residue_index, axis=2)
    diff = min(max(diff, -bins), bins)
    y = Gather(embedding, diff .+ (bins + 1))
}

layer FoldingAttention(x: [N, L, D], bias: [N, L, L, H]; heads: int = 32)
    -> (y: [N, L, D]) {
    """
    Gated sequence attention of an ESMFold folding block: fused QKV projection, head-wide
    scaling, pairwise bias from the pair representation and a gate on the attention output.
    """
    let d = D / heads
    t = Reshape(Linear(x, out=3 * D, use_bias=false), [N, L, heads, 3 * d])
    (q, k, v) = Split(t, (d, d, d), axis=-1)
    q = Rearrange(q, [N, L, heads, d], [N, heads, L, d]) * (1 / sqrt(d))
    k = Rearrange(k, [N, L, heads, d], [N, heads, L, d])
    v = Rearrange(v, [N, L, heads, d], [N, heads, L, d])
    scores = q * k' .+ Rearrange(bias, [N, I, J, heads], [N, heads, I, J])
    attn = Softmax(scores, axis=-1)
    o = Rearrange(attn * v, [N, heads, L, d], [N, L, (heads, d)])
    o = o .* Sigmoid(Linear(x, out=D))
    y = Linear(o, out=D)
}

layer SequenceToPair(x: [N, L, D]; pair: int = 128) -> (y: [N, L, L, pair]) {
    """ESMFold sequence-to-pair update: outer product and difference of two projections."""
    let half = pair / 2
    (q, k) = Split(Linear(LayerNorm(x, eps=1e-5), out=pair), (half, half), axis=-1)
    q = Rearrange(q, [N, L, half], [N, 1, L, half])
    k = Rearrange(k, [N, L, half], [N, L, 1, half])
    y = Linear(Concat(q .* k, q .- k, axis=-1), out=pair)
}

layer PairToSequence(z: [N, L, L, C]; heads: int = 32) -> (y: [N, L, L, heads]) {
    """ESMFold pair-to-sequence bias projection without bias."""
    y = Linear(LayerNorm(z, eps=1e-5), out=heads, use_bias=false)
}

layer ResidueMLP(x: [B..., C]) -> (y: [B..., C]) {
    """Pre-norm residual two-layer MLP with 4C hidden units and ReLU."""
    y = x + Linear(ReLU(Linear(LayerNorm(x, eps=1e-5), out=4 * C)), out=C)
}

layer TriangleMultiplication(z: [N, L, L, C]; incoming: bool = false)
    -> (y: [N, L, L, C]) {
    """
    Gated triangle multiplicative update of a folding block (outgoing or incoming), with one
    shared input LayerNorm for both projections and the output gate.
    """
    zn = LayerNorm(z, eps=1e-5)
    a = Linear(zn, out=C) .* Sigmoid(Linear(zn, out=C))
    b = Linear(zn, out=C) .* Sigmoid(Linear(zn, out=C))
    if incoming {
        ap = Rearrange(a, [N, I, J, C], [N, C, J, I])
        bp = Rearrange(b, [N, I, J, C], [N, C, I, J])
    } else {
        ap = Rearrange(a, [N, I, J, C], [N, C, I, J])
        bp = Rearrange(b, [N, I, J, C], [N, C, J, I])
    }
    x = Rearrange(ap * bp, [N, C, I, J], [N, I, J, C])
    y = Linear(LayerNorm(x, eps=1e-5), out=C) .* Sigmoid(Linear(zn, out=C))
}

layer TriangleAttentionCore(z: [N, L, L, C]; heads: int = 4) -> (y: [N, L, L, C]) {
    """
    Triangle attention over the second pair axis with the openfold/ESMFold bias layout:
    the pair bias is projected to heads, moved in front of the row axis and broadcast over
    the fixed first pair axis as in the reference implementation.
    """
    let d = C / heads
    x = LayerNorm(z, eps=1e-5)
    q = Rearrange(Linear(x, out=C, use_bias=false), [N, I, J, (heads, d)],
                  [N, I, heads, J, d]) * (1 / sqrt(d))
    k = Rearrange(Linear(x, out=C, use_bias=false), [N, I, J, (heads, d)],
                  [N, I, heads, J, d])
    v = Rearrange(Linear(x, out=C, use_bias=false), [N, I, J, (heads, d)],
                  [N, I, heads, J, d])
    b = Rearrange(Linear(x, out=heads, use_bias=false), [N, I, J, heads],
                  [N, heads, I, J])
    bias = Unsqueeze(b, axis=1)
    scores = q * k' .+ bias
    attn = Softmax(scores, axis=-1)
    o = attn * v
    o = Rearrange(o, [N, I, heads, J, d], [N, I, J, heads, d])
    gate = Rearrange(Sigmoid(Linear(x, out=C)), [N, I, J, (heads, d)],
                     [N, I, J, heads, d])
    y = Linear(Rearrange(o .* gate, [N, I, J, heads, d], [N, I, J, (heads, d)]), out=C)
}

layer TriangleAttention(z: [N, L, L, C]; heads: int = 4, starting: bool = true)
    -> (y: [N, L, L, C]) {
    """Triangle attention around the starting or ending node."""
    if starting {
        y = TriangleAttentionCore(z; heads)
    } else {
        zt = Rearrange(z, [N, I, J, C], [N, J, I, C])
        yt = TriangleAttentionCore(zt; heads)
        y = Rearrange(yt, [N, J, I, C], [N, I, J, C])
    }
}

layer FoldingBlock(s: [N, L, D], z: [N, L, L, C];
                   seq_heads: int = 32, pair_heads: int = 4)
    -> (s_out: [N, L, D], z_out: [N, L, L, C]) {
    """One ESMFold triangular self-attention folding block (dropout omitted at inference)."""
    bias = PairToSequence(z; heads=seq_heads)
    s = s + FoldingAttention(LayerNorm(s, eps=1e-5), bias; heads=seq_heads)
    s = ResidueMLP(s)
    z = z + SequenceToPair(s; pair=C)
    z = z + TriangleMultiplication(z; incoming=false)
    z = z + TriangleMultiplication(z; incoming=true)
    z = z + TriangleAttention(z; heads=pair_heads, starting=true)
    z = z + TriangleAttention(z; heads=pair_heads, starting=false)
    z = ResidueMLP(z)
    s_out = s
    z_out = z
}

layer PointsToGlobalBatch(points: [B, L, H, P, 3], rot: [B, L, 3, 3],
                          trans: [B, L, 3]) -> (y: [B, L, H, P, 3]) {
    """Rigid transform `R p + t` of row-vector points."""
    let coords = 3
    flat = Rearrange(points, [B, L, H, P, coords], [B, L, (H, P), coords])
    g = flat * rot' .+ Unsqueeze(trans, axis=2)
    y = Rearrange(g, [B, L, (H, P), coords], [B, L, H, P, coords])
}

layer PointsToLocalBatch(points: [B, L, H, P, 3], rot: [B, L, 3, 3],
                         trans: [B, L, 3]) -> (y: [B, L, H, P, 3]) {
    """Inverse rigid transform `R' (p - t)` of row-vector points."""
    let coords = 3
    flat = Rearrange(points, [B, L, H, P, coords], [B, L, (H, P), coords])
    l = (flat .- Unsqueeze(trans, axis=2)) * rot
    y = Rearrange(l, [B, L, (H, P), coords], [B, L, H, P, coords])
}

layer InvariantPointAttention(s: [B, L, C], z: [B, L, L, pair_channel],
                              rot: [B, L, 3, 3], trans: [B, L, 3];
                              seq_channel: int = 384, pair_channel: int = 128,
                              heads: int = 12, ipa_dim: int = 16,
                              qk_points: int = 4, v_points: int = 8,
                              epsilon: float = 1e-8) -> (y: [B, L, C]) {
    """
    ESMFold invariant point attention: scalar attention with pair bias and learned
    per-head weights on squared point distances, followed by local point frames and a pair
    value projection.
    """
    param head_weight: [heads]
    let qk = heads * ipa_dim
    let qp_len = heads * qk_points
    let kvp_len = heads * (qk_points + v_points)
    q = Linear(s, out=qk)
    kv = Linear(s, out=2 * qk)
    q = Rearrange(q, [B, L, (heads, ipa_dim)], [B, L, heads, ipa_dim])
    kv = Reshape(kv, [B, L, heads, 2 * ipa_dim])
    k = kv[:, :, :, 0:ipa_dim]
    v = kv[:, :, :, ipa_dim:2 * ipa_dim]
    q_raw = Linear(s, out=3 * qp_len)
    qx = Reshape(q_raw[:, :, 0:qp_len], [B, L, heads, qk_points])
    qy = Reshape(q_raw[:, :, qp_len:2 * qp_len], [B, L, heads, qk_points])
    qz = Reshape(q_raw[:, :, 2 * qp_len:3 * qp_len], [B, L, heads, qk_points])
    q_pts = PointsToGlobalBatch(Stack(qx, qy, qz, axis=-1), rot, trans)
    kv_raw = Linear(s, out=3 * kvp_len)
    kx = Reshape(kv_raw[:, :, 0:kvp_len], [B, L, heads, qk_points + v_points])
    ky = Reshape(kv_raw[:, :, kvp_len:2 * kvp_len], [B, L, heads, qk_points + v_points])
    kz = Reshape(kv_raw[:, :, 2 * kvp_len:3 * kvp_len], [B, L, heads,
                                                         qk_points + v_points])
    kv_pts = PointsToGlobalBatch(Stack(kx, ky, kz, axis=-1), rot, trans)
    k_pts = kv_pts[:, :, :, 0:qk_points, :]
    v_pts = kv_pts[:, :, :, qk_points:qk_points + v_points, :]
    q_s = Rearrange(q, [B, L, heads, ipa_dim], [B, heads, L, ipa_dim])
    k_s = Rearrange(k, [B, L, heads, ipa_dim], [B, heads, ipa_dim, L])
    v_s = Rearrange(v, [B, L, heads, ipa_dim], [B, heads, L, ipa_dim])
    b = Linear(z, out=heads)
    a = (q_s * k_s) * sqrt(1.0 / (3.0 * ipa_dim)) .+
        sqrt(1.0 / 3.0) * Rearrange(b, [B, I, J, heads], [B, heads, I, J])
    diff = Unsqueeze(q_pts, axis=2) .- Unsqueeze(k_pts, axis=1)
    point_dist = Sum(diff .* diff, axes=-1)  # [B, L, L, heads, qk_points]
    point_weight = Softplus(head_weight) * sqrt(1.0 / (3.0 * qk_points * 4.5)) * -0.5
    point_score = Sum(point_dist, axes=-1) .* Reshape(point_weight, [1, 1, 1, heads])
    a = a .+ Rearrange(point_score, [B, I, J, heads], [B, heads, I, J])
    attn = Softmax(a, axis=-1)
    o = Rearrange(attn * v_s, [B, heads, L, ipa_dim],
                  [B, L, (heads, ipa_dim)])
    let coords = 3
    vrel = Rearrange(v_pts, [B, L, heads, v_points, coords],
                     [B, heads, L, v_points, coords])
    vrel = Reshape(vrel, [B, heads, L, v_points * coords])
    opt = attn * vrel
    opt = Reshape(opt, [B, heads, L, v_points, coords])
    opt = Rearrange(opt, [B, heads, L, v_points, coords],
                    [B, L, heads, v_points, coords])
    opt = PointsToLocalBatch(opt, rot, trans)
    opt_norm = sqrt(Sum(opt .* opt, axes=-1) .+ epsilon)
    xt = Reshape(opt[:, :, :, :, 0], [B, L, heads * v_points])
    yt = Reshape(opt[:, :, :, :, 1], [B, L, heads * v_points])
    zt = Reshape(opt[:, :, :, :, 2], [B, L, heads * v_points])
    norm_flat = Reshape(opt_norm, [B, L, heads * v_points])
    o_pair = Rearrange(attn, [B, heads, I, J], [B, I, heads, J]) * z
    o_pair = Rearrange(o_pair, [B, L, heads, pair_channel], [B, L, (heads, pair_channel)])
    y = Linear(Concat(o, xt, yt, zt, norm_flat, o_pair, axis=-1), out=seq_channel)
}

layer FoldIteration(s: [B, L, C], z: [B, L, L, pair_channel], rot: [B, L, 3, 3],
                    trans: [B, L, 3];
                    seq_channel: int = 384, pair_channel: int = 128,
                    heads: int = 12, ipa_dim: int = 16, qk_points: int = 4,
                    v_points: int = 8, transition_layers: int = 1,
                    epsilon: float = 1e-8)
    -> (out_s: [B, L, C], out_rot: [B, L, 3, 3], out_trans: [B, L, 3]) {
    """
    One ESMFold structure-module block: IPA with residual, LayerNorm, 3-linear transition
    layers with residual and LayerNorm, then the backbone frame update (quaternion from
    `(1, b, c, d)` and rotated translation).
    """
    a = InvariantPointAttention(s, z, rot, trans; seq_channel, pair_channel, heads,
                                ipa_dim, qk_points, v_points, epsilon)
    s = LayerNorm(s .+ a, eps=1e-5)
    for j in 0:transition_layers {
        t = Linear(ReLU(Linear(ReLU(Linear(s, out=C)), out=C)), out=C)
        s = t .+ s
    }
    s = LayerNorm(s, eps=1e-5)
    update = Linear(s, out=6)
    b = update[:, :, 0]
    c = update[:, :, 1]
    d = update[:, :, 2]
    tx = update[:, :, 3]
    ty = update[:, :, 4]
    tz = update[:, :, 5]
    denom = sqrt(1.0 .+ b .* b .+ c .* c .+ d .* d)
    qa = 1.0 ./ denom
    qb = b ./ denom
    qc = c ./ denom
    qd = d ./ denom
    r00 = qa .* qa .+ qb .* qb .- qc .* qc .- qd .* qd
    r01 = 2.0 * (qb .* qc) .- 2.0 * (qa .* qd)
    r02 = 2.0 * (qb .* qd) .+ 2.0 * (qa .* qc)
    r10 = 2.0 * (qb .* qc) .+ 2.0 * (qa .* qd)
    r11 = qa .* qa .- qb .* qb .+ qc .* qc .- qd .* qd
    r12 = 2.0 * (qc .* qd) .- 2.0 * (qa .* qb)
    r20 = 2.0 * (qb .* qd) .- 2.0 * (qa .* qc)
    r21 = 2.0 * (qc .* qd) .+ 2.0 * (qa .* qb)
    r22 = qa .* qa .- qb .* qb .- qc .* qc .+ qd .* qd
    row0 = Stack(r00, r01, r02, axis=-1)
    row1 = Stack(r10, r11, r12, axis=-1)
    row2 = Stack(r20, r21, r22, axis=-1)
    upd_rot = Stack(row0, row1, row2, axis=2)
    t_up = Stack(tx, ty, tz, axis=-1)
    t_global = Squeeze(rot * Unsqueeze(t_up, axis=-1), axis=-1)
    out_s = s
    out_rot = rot * upd_rot
    out_trans = trans .+ t_global
}

layer StructureModule(single: [B, L, seq_channel], pair: [B, L, L, pair_channel];
                      seq_channel: int = 384, pair_channel: int = 128,
                      blocks: int = 8, heads: int = 12, ipa_dim: int = 16,
                      qk_points: int = 4, v_points: int = 8,
                      transition_layers: int = 1, trans_scale: float = 10.0,
                      epsilon: float = 1e-8)
    -> (ca: [B, L, 3], states: [B, L, seq_channel]) {
    """
    Shared-weight ESMFold structure module: initial projection, shared fold iterations and
    scaled frame origins as C-alpha coordinates. Side-chain angles and torsion frames are
    left out; transition layers are repeated `transition_layers` times.
    """
    let fold = FoldIteration(; seq_channel, pair_channel, heads, ipa_dim, qk_points,
                             v_points, transition_layers, epsilon)
    s = Linear(LayerNorm(single, eps=1e-5), out=seq_channel)
    z = LayerNorm(pair, eps=1e-5)
    rot = Expand(const(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))),
                 [B, L, 3, 3])
    trans = zeros(shape=[B, L, 3])
    for i in 0:blocks {
        (s, rot, trans) = fold(s, z, rot, trans)
    }
    ca = trans * trans_scale
    states = s
}

model ESMFold(@dtype(:int64) tokens: [B, T], @dtype(:int64) aa: [B, L],
              @dtype(:int64) residue_index: [B, L];
              vocab: int = 33, dim: int = 2560, esm_layers: int = 36,
              esm_heads: int = 40, esm_hidden: int = 10240,
              mask_token: int = 32, mask_ratio: float = 0.12, theta: float = 10000.0,
              c_s: int = 1024, c_z: int = 128, blocks: int = 48,
              seq_heads: int = 32, pair_heads: int = 4, position_bins: int = 32,
              sm_s: int = 384, sm_z: int = 128, sm_blocks: int = 8,
              ipa_dim: int = 16, ipa_heads: int = 12, qk_points: int = 4,
              v_points: int = 8, transition_layers: int = 1,
              trans_scale: float = 10.0, epsilon: float = 1e-8,
              lddt_hidden: int = 128, lddt_bins: int = 50,
              distogram_bins: int = 64) -> (ca: [B, L, 3], plddt: [B, L, 37],
                                            distogram: [B, L, L, distogram_bins]) {
    """
    ESMFold protein structure prediction model (simplified): the ESM-2-3B language model
    encoder with rotary embeddings and token-dropout scaling, weighted layer combination,
    ESMFold preprocessing (MLP and amino-acid embedding), 48 triangular self-attention
    folding blocks with pairwise relative positions, the shared 8-block IPA structure module
    (backbone frames and C-alpha positions), the pLDDT head (one value in 0..100 per residue
    and per atom of the 37-atom representation, as the official code returns it) and the
    symmetric
    64-bin distogram head.

    `tokens` (`T = L + 2`) are ESM vocabulary ids including the leading `<cls>` (0) and
    trailing `<eos>` (2); `aa` are AlphaFold residue indices 0..20 (A=0 .. X=20).
    Padding masks, multi-pass recycling (the first-pass recycle LayerNorm bias and bin-0
    embedding are kept), side-chain angle predictions, the pTM and language-model heads
    and dropout are left out.
    """
    assert dim % esm_heads == 0, "`esm_heads` must divide `dim`"
    assert c_s % seq_heads == 0, "`seq_heads` must divide `c_s`"
    assert c_z % pair_heads == 0 && c_z % 2 == 0,
        "`pair_heads` must divide `c_z` and `c_z` must be even"
    let esm_dh = dim / esm_heads
    assert esm_dh % 2 == 0, "`dim / esm_heads` must be even"
    param combine: [esm_layers + 1]
    param recycle_s: [c_s]
    param recycle_z: [c_z]
    param recycle_bin0: [c_z]
    # ESM-2 embedding with token-dropout zeroing and unmasked-token rescaling
    h = Embedding(tokens; num=vocab, dim)
    masked = Equal(tokens, mask_token)
    h = Where(Unsqueeze(masked, axis=-1), zeros_like(h), h)
    observed = Mean(Where(masked, 1.0, 0.0), axes=-1)
    scale = (1.0 - mask_ratio) ./ (1.0 - observed)
    h = h .* Reshape(scale, [B, 1, 1])
    positions = Expand(Reshape(arange(T, step=1.0), [1, T]), [B, T])
    (cos_cache, sin_cache) = RotaryCache(positions; dim=esm_dh, theta)
    w = Softmax(combine, axis=0)
    esm_s = w[0:1] .* h
    for i in 0:esm_layers {
        h = ESM2Block(h, cos_cache, sin_cache; heads=esm_heads, hidden=esm_hidden)
        if i == esm_layers - 1 {
            esm_s = esm_s .+ w[i + 1:i + 2] .* LayerNorm(h, eps=1e-5)
        } else {
            esm_s = esm_s .+ w[i + 1:i + 2] .* h
        }
    }
    esm_s = esm_s[:, 1:L + 1, :]
    s = Linear(ReLU(Linear(LayerNorm(esm_s, eps=1e-5), out=c_s)), out=c_s)
    s = s .+ Embedding(aa; num=23, dim=c_s)
    # First trunk pass: recycle LayerNorm of the zero recycle state leaves its bias,
    # and the bin-0 embedding is added to the pair state.
    s = s .+ Reshape(recycle_s, [1, 1, c_s])
    z = FoldingRelativePosition(residue_index; bins=position_bins, dim=c_z)
    z = z .+ Reshape(recycle_z .+ recycle_bin0, [1, 1, 1, c_z])
    for i in 0:blocks {
        (s, z) = FoldingBlock(s, z; seq_heads, pair_heads)
    }
    single = Linear(s, out=sm_s)
    pair = Linear(z, out=sm_z)
    (ca, states) = StructureModule(single, pair; seq_channel=sm_s, pair_channel=sm_z,
                                   blocks=sm_blocks, heads=ipa_heads, ipa_dim,
                                   qk_points, v_points,
                                   transition_layers,
                                   trans_scale, epsilon)
    plddt_logits = Linear(Linear(Linear(LayerNorm(states, eps=1e-5),
                                        out=lddt_hidden), out=lddt_hidden),
                          out=37 * lddt_bins)
    plddt_logits = Reshape(plddt_logits, [B, L, 37, lddt_bins])
    probs = Softmax(plddt_logits, axis=-1)
    let centers = for i in 0:lddt_bins {
        yield (i + 0.5) / lddt_bins
    }
    plddt = Sum(probs .* const(centers), axes=-1) * 100.0
    dlogits = Linear(z, out=distogram_bins)
    distogram = (dlogits .+ Rearrange(dlogits, [B, I, J, C], [B, J, I, C])) * 0.5
}
```

- **Fidelity:** simplified to the ESMFold v1 inference core with the full ESM-2 3B encoder:
  token embedding with token-dropout scaling, 36 rotary transformer layers, weighted hidden
  combination with final layer norm, ESM-to-folding MLP and amino-acid embedding, 48 folding
  blocks, shared 8-block IPA structure module and backbone-frame Cα output, pLDDT head and
  symmetric distogram head. Defaults are the ESMFold v1 configuration: ESM-2 3B (36 layers,
  dimension 2560, 40 heads, hidden 10240), 48 folding blocks (`c_s = 1024`, `c_z = 128`,
  32 sequence heads, 4 pair heads, 32 position bins), structure module (`sm_s = 384`,
  `sm_z = 128`, 8 shared blocks, 12 IPA heads, `ipa_dim = 16`, 4 q/k points, 8 v points, one
  3-linear transition layer, `trans_scale = 10.0`, `epsilon = 1e-8`), pLDDT hidden 128 and
  50 bins, 64 distogram bins, vocabulary 33, mask token 32, mask ratio 0.12, RoPE theta
  10000. Left out: padding masks (contiguous sequences only), multi-pass recycling (the
  first-pass recycle LayerNorm bias and bin-0 embedding are kept as `recycle_s`, `recycle_z`
  and `recycle_bin0`), side-chain angle prediction and torsion frames, pTM, language-model
  and contact heads, dropout (inactive at inference), and the all-atom 37 atom positions
  (only Cα frames are output). The pLDDT output is the official per-atom tensor; averaging it
  per residue needs the `atom37_atom_exists` mask of `residue_constants`, which the block does
  not carry.
- **Code findings:** ESM-2 scales queries by `1 / sqrt(head_dim)` before applying
  non-interleaved RoPE and applies `LayerNorm` only to the final layer output in the weighted
  hidden-state combination; token dropout zeroes embeddings at the mask token and multiplies
  unmasked tokens by `(1 - mask_ratio) / (1 - observed_mask_fraction)` on every forward pass,
  including evaluation with no mask tokens. The relative-position embedding maps
  `diff = residue_index[j] - residue_index[i]`, clamps to `[-bins, bins]` and shifts by
  `bins + 1` into a `[2*bins + 2, c_z]` table, reserving index 0. In the folding trunk, the
  first recycle pass still applies `recycle_s_norm` to a zero state (leaving its bias) and
  adds `recycle_z_norm` bias plus row 0 of `recycle_disto`; the sequence-to-pair update uses
  `q` from the query side and `k` from the key side with outer product `q_j * k_i` and
  difference `q_j - k_i` after splitting one projection; folding attention uses a fused
  `3 * D` QKV projection without bias, per-head chunks, query scaling before attention,
  additive pair bias and a sigmoid gate on the attention output; triangle attention projects
  the pair bias to heads and broadcasts it over the fixed pair axis as in the reference
  implementation, scales queries by `1 / sqrt(d)` and applies a sigmoid gate; structure
  module IPA uses scalar scaling `sqrt(1 / (3 * ipa_dim))`, pair bias scaling `sqrt(1 / 3)`,
  point weights `softplus(head_weight) * sqrt(1 / (3 * qk_points * 4.5)) * -0.5`, and
  concatenates output features in the order scalar output, local x/y/z point coordinates,
  point norms, pair output; backbone updates normalize `(1, b, c, d)`, compose previous
  frames with the update (`R_old R_update`, `t_old + R_old t_update`) and scale final
  translations by `trans_scale`; the pLDDT head is a layer-normed stack of three linear layers
  without activation, uses bin centers `(i + 0.5) / 50` and returns one value per residue and
  atom, which `esmfold.py` scales to 0-100 (`transformers` keeps 0-1); the distogram averages
  logits with their transpose; layer norm uses `eps = 1e-5`, and IPA norm uses
  `epsilon = 1e-8`.
- **Std ops:** `Linear`, `LayerNorm`, `GELU`, `ReLU`, `Sigmoid`, `Softplus`, `Softmax`,
  `Embedding`, `RotaryCache`, `RotaryEmbedding`, `Gather`, `Where`, `Unsqueeze`, `Stack`,
  `Concat`, `Split`, `Squeeze`, `Reshape`, `Rearrange`, `Sum`, `Mean`, `Expand`, `Equal`,
  `arange`, `min`, `max`, `sqrt`, `zeros`, `zeros_like`, `const`, `*` (matmul) and
  broadcasting arithmetic.
- **Local layers:** `ESMAttention`, `ESM2Block`, `FoldingRelativePosition`, `FoldingAttention`,
  `SequenceToPair`, `PairToSequence`, `ResidueMLP`, `TriangleMultiplication`,
  `TriangleAttentionCore`, `TriangleAttention`, `FoldingBlock`, `PointsToGlobalBatch`,
  `PointsToLocalBatch`, `InvariantPointAttention`, `FoldIteration` and `StructureModule`.
- **ONNX:** exports with `sinnd-onnx` at the default opset 23 / IR 11. The full default model
  exported with `--weights inputs` (parameter tensors as graph inputs, so the file is 2.9 MB
  without weights) has 10,918 nodes, 4,479 graph inputs (three data inputs plus 4,476 parameter
  tensors), 3,524,836,285 parameters and the outputs `ca`, `plddt` and `distogram`; ops
  `MatMul` 2465, `Add` 2236, `Transpose` 1517, `Mul` 1071, `Reshape` 1005,
  `LayerNormalization` 621, `Sigmoid` 432, `Unsqueeze` 316, `Softmax` 190, `Slice` 190,
  `Concat` 141, `Sub` 138, `Relu` 113, `Split` 96, `Constant` 93, `Squeeze` 81,
  `RotaryEmbedding` 72, `Gelu` 36, `Div` 33, `ReduceSum` 25, `Sqrt` 16, `Softplus` 8,
  `Gather` 6, `Shape` 3, `ConstantOfShape` 2, `Where` 2, `Expand` 2, `Equal` 1, `ReduceMean` 1,
  `Cast` 1, `Range` 1, `Cos` 1, `Sin` 1, `Max` 1, `Min` 1. ONNX has had `RotaryEmbedding`
  since opset 23, so the export needs no custom op. `onnx.checker` full check accepts it, and a
  reduced-size export imports back through `sinnd-onnx` and passes `sinnd-check`.
- **Numeric check:** the released 3B checkpoint is too large for a run here, so the export was
  checked at reduced size against Hugging Face `EsmForProteinFolding`, which ports the official
  `esmfold/v1` and openfold code. All 258 (274) parameter tensors of the reference map one to
  one onto the export's weight inputs. With random weights (standard deviation 0.3) the outputs
  agree to at most 6.7e-4 on the Cα coordinates (values up to ±17, so about 4e-5 relative),
  8.8e-5 on pLDDT (values 46-56) and 2.1e-4 on the distogram logits (±9) for 2 ESM-2 layers,
  2 folding blocks and 2 structure blocks (seed 0), and to 1.7e-3, 4.3e-4 and 4.3e-4 for
  3 ESM-2 layers, 2 folding blocks and 3 structure blocks (seed 3). The differences are
  float32 accumulation over the trunk; `transformers` returns pLDDT in 0-1, which the check
  scales by 100 as `esmfold.py` does.

## References

- **Paper:** Zeming Lin, Halil Akin, Roshan Rao, Brian Hie, Zhongkai Zhu, et al.,
  "Evolutionary-scale prediction of atomic-level protein structure with a language model",
  Science 379, 1123-1130 (2023), <https://doi.org/10.1126/science.ade2574>; preprint bioRxiv
  2022.07.20.500902 (2022), <https://doi.org/10.1101/2022.07.20.500902>
- **Code:** <https://github.com/facebookresearch/esm> (MIT; model parameters MIT, ESM
  Metagenomic Atlas predicted structures CC BY 4.0)
- **Reference implementation:** Hugging Face Transformers `facebook/esmfold_v1` and
  `EsmForProteinFolding`, <https://huggingface.co/facebook/esmfold_v1>; OpenFold,
  <https://github.com/aqlaboratory/openfold>
- **Further reading:** Alexander Rives et al., "Biological structure and function emerge from
  scaling unsupervised learning to 250 million protein sequences", PNAS 118, e2016239118
  (2021), <https://doi.org/10.1073/pnas.2016239118>; Thomas Hayes et al., "Simulating 500
  million years of evolution with a language model", bioRxiv 2024.07.01.600583 (2024),
  <https://doi.org/10.1101/2024.07.01.600583>; ESM Metagenomic Atlas,
  <https://esmatlas.com>
